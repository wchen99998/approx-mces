//! Provably Exact, High-Performance RDKit Morgan/ECFP Circular Fingerprint Engine in Native Rust.
//!
//! Directly implements the Lean-4-verified algorithms and theorems in:
//! - `ApproxMces/MorganRing.lean`:
//!     * Linear-time `O(V + E)` Tarjan non-bridge ring membership (`edge_in_cycle_iff_not_bridge`,
//!       `atom_in_cycle_iff_nonbridge`, `bridge_iff_unique_cut_edge`, `backedge_endpoints_in_cycle`).
//!     * Degree-`<= 1` leaf shortcut (`leaf_not_in_cycle`, `leaf_edge_is_bridge`).
//!     * Graph-isomorphism invariance (`isInRing_iso_invariant`, `isNonBridge_iso_invariant`).
//! - `ApproxMces/MorganFingerprint.lean`:
//!     * Exact 32-bit `boost::hash_combine` and RDKit `GetConnectivityInvariants` (`hashCombine32`,
//!       `hashPair32`, `rdkitInitInv`).
//!     * Canonical lexicographic neighbor sorting & isomorphism invariance (`sortedHash_perm_invariant`,
//!       `any_sort_hash_eq`, `morgan_iso_invariant`, `tanimoto_morgan_iso_invariant`).
//!     * Zero-allocation `BitVec` bond-mask union (`bondMask_union_exact`, `bondMaskW_exact`)
//!       specialized for `E <= 64` (`u64`), `E <= 128` (`u128`), and general `E > 128` (`Vec<u64>`).
//!     * Dead-atom saturation & monotonicity (`bondBall_monotone`, `deadAtom_stationary_exact`,
//!       `isolated_atom_exact`, `bondMask_collision_propagates`).
//!     * Direct-to-packed `u64` folding, power-of-2 bitmask folding, and direct-to-permuted /
//!       `Fold128` query fusion (`morgan_direct_pack_exact`, `morgan_perm_fusion_exact`,
//!       `morgan_fold_pow2_mask_exact`).

//! - `ApproxMces/MorganProgressive.lean`:
//!     * Progressive Morgan monotonicity & remaining-growth bounds (`packed_diff_exact`,
//!       `morgan_round_monotone`, `isNovelBall_antitone`, `morgan_round_growth_bound`,
//!       `morgan_r0_popcount_le_atoms`, `morgan_popcount_le_radius_atoms`).
//!     * Union-Mask `U_E` progressive Round-0/1 early-abort & popcount/atom-count pruning
//!       (`unionMask_eq_active_union`, `packedUnionMask_exact`, `empty_ref_never_matches_active`,
//!       `empty_active_set_never_matches`, `unionMask_miss_lower_bound`,
//!       `unionMask_inter_upper_bound`, `unionMask_progressive_prune_sound`,
//!       `morgan_unionMask_early_abort_sound`, `popcount_progressive_prune_sound`,
//!       `atomCount_upper_bound_prune_sound`).

use std::cell::RefCell;
use std::collections::HashSet;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use crate::smiles::{
    parse_smiles_into, ParseStatus, ParsedAtom, ParsedBond, ParsedMol, SmilesScratch,
};
use crate::tanimoto::{
    popcount_packed, resolve_backend, resolve_threads, tail_word_mask, words_for_bits, BACKEND_OPT,
};
use crate::tanimoto_pool::{parallel_run, SyncMutPtr};

// ============================================================================
// 1. Exact RDKit 32-Bit `boost::hash_combine` & Connectivity Invariants
// ============================================================================

/// Exact RDKit 32-bit `boost::hash_combine(uint32_t& seed, uint32_t v)`:
/// `seed ^ (v + 0x9e3779b9 + (seed << 6) + (seed >> 2))` in wrapping `u32` arithmetic.
#[inline(always)]
pub fn hc32(seed: u32, v: u32) -> u32 {
    seed ^ v
        .wrapping_add(0x9e37_79b9)
        .wrapping_add(seed << 6)
        .wrapping_add(seed >> 2)
}

/// Exact RDKit 32-bit `boost::hash_value(std::pair<uint32_t, uint32_t>)`:
/// `hc32(hc32(0, a), b)` with `hc32(0, a) == a.wrapping_add(0x9e37_79b9)`.
#[inline(always)]
fn hash_pair_u32(a: u32, b: u32) -> u32 {
    hc32(a.wrapping_add(0x9e37_79b9), b)
}

/// Combine a packed neighbor key `((bond_type as u64) << 32) | (nbr_inv as u64)` into `seed`.
#[inline(always)]
fn hc32_packed_pair(seed: u32, packed: u64) -> u32 {
    let bt = (packed >> 32) as u32;
    let nbr_inv = packed as u32;
    hc32(seed, hash_pair_u32(bt, nbr_inv))
}

/// Exact RDKit `GetConnectivityInvariants(includeRingMembership=true)` for one atom.
///
/// Combines in exact order:
/// 1. `atomic_num as u32`
/// 2. `total_degree as u32` (`GetTotalDegree()`)
/// 3. `total_hs as u32` (`GetTotalNumHs(includeNeighbors=true)`)
/// 4. `(formal_charge as i32) as u32` (two's-complement 32-bit)
/// 5. `(delta_mass as i32) as u32` (C++ truncation-toward-zero isotope delta)
/// 6. `1u32` ONLY if `is_in_ring == true` (omitted when `is_in_ring == false`).
#[inline(always)]
pub fn init_atom_invariant(atom: &ParsedAtom, is_in_ring: bool) -> u32 {
    let mut s = (atom.atomic_num as u32).wrapping_add(0x9e37_79b9); // hc32(0, atomic_num)
    s = hc32(s, atom.total_degree as u32);
    s = hc32(s, atom.total_hs as u32);
    s = hc32(s, (atom.formal_charge as i32) as u32);
    s = hc32(s, (atom.delta_mass as i32) as u32);
    if is_in_ring {
        s = hc32(s, 1u32);
    }
    s
}

/// Compute exact RDKit radius-0 initial connectivity invariants for every atom.
pub fn init_morgan_invariants(atoms: &[ParsedAtom], in_ring: &[bool], out_invs: &mut Vec<u32>) {
    assert_eq!(atoms.len(), in_ring.len());
    out_invs.clear();
    out_invs.reserve(atoms.len());
    for (atom, &ring) in atoms.iter().zip(in_ring.iter()) {
        out_invs.push(init_atom_invariant(atom, ring));
    }
}

// ============================================================================
// 2. Zero-Allocation Steady-State Scratch & Open-Addressing Bond-Mask Sets
// ============================================================================

#[derive(Clone, Copy, Default)]
struct HalfEdge {
    nbr: u16,
    eidx: u16,
    bt: u32,
}

#[derive(Clone, Copy)]
struct TarjanFrame {
    u: u32,
    next_pos: u32,
    parent_edge: u32,
}

#[derive(Clone, Copy)]
struct Cand64 {
    s: u32,
    v: u32,
    nh: u64,
}

#[derive(Clone, Copy)]
struct Cand128 {
    s: u32,
    v: u32,
    nh: u128,
}

#[derive(Clone, Copy)]
struct CandWide {
    s: u32,
    v: u32,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct HalfEdgeSmall {
    nbr: u8,
    eidx: u8,
    bt: u8,
    _pad: u8,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct TarjanFrameSmall {
    u: u8,
    next_pos: u8,
    parent_edge: u8,
    _pad: u8,
}

#[derive(Clone, Copy, Default)]
struct Slot64 {
    key: u64,
    stamp: u32,
    winner_s: u32,
}

/// Generation-stamped L1-resident open-addressing hash-slot tournament table for `u64` bond masks
/// (`E <= 64`). Supports O(1) zero-`memset` clearing between molecules and O(N) zero-sort exact
/// RDKit same-round tie-breaking (`min (s, v)` per distinct bond mask).
struct FastU64Set {
    slots: Vec<Slot64>,
    winner_v: Vec<u32>,
    mask: usize,
    stamp: u32,
    len: usize,
}

impl FastU64Set {
    fn new(initial_cap: usize) -> Self {
        let cap = initial_cap.max(16).next_power_of_two();
        FastU64Set {
            slots: vec![Slot64::default(); cap],
            winner_v: vec![0u32; cap],
            mask: cap - 1,
            stamp: 0,
            len: 0,
        }
    }

    #[inline(always)]
    fn mix(mut x: u64) -> usize {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (x ^ (x >> 27)) as usize
    }

    #[cold]
    fn reset_stamps(&mut self) {
        for s in &mut self.slots {
            s.stamp = 0;
        }
        self.stamp = 0;
    }

    #[inline(always)]
    fn begin_mol(&mut self) -> u32 {
        self.len = 0;
        if self.stamp >= u32::MAX - 16 {
            self.reset_stamps();
        }
        self.stamp += 1;
        self.stamp
    }

    #[inline(always)]
    fn advance_round(&mut self, base_stamp: &mut u32) -> u32 {
        if self.stamp == u32::MAX {
            let b = *base_stamp;
            for s in &mut self.slots {
                s.stamp = if s.stamp >= b { 1 } else { 0 };
            }
            *base_stamp = 1;
            self.stamp = 2;
            return 2;
        }
        self.stamp += 1;
        self.stamp
    }

    #[cold]
    fn grow(&mut self, min_entries: usize, base_stamp: &mut u32) {
        let mut new_cap = (self.slots.len() * 2).max(16);
        while new_cap < min_entries.saturating_mul(2) {
            new_cap *= 2;
        }
        let new_mask = new_cap - 1;
        let mut new_slots = vec![Slot64::default(); new_cap];
        let mut new_winner_v = vec![0u32; new_cap];
        if self.len > 0 {
            let b = *base_stamp;
            for i in 0..self.slots.len() {
                if self.slots[i].stamp >= b {
                    let k = self.slots[i].key;
                    let mut idx = Self::mix(k) & new_mask;
                    while new_slots[idx].stamp != 0 {
                        idx = (idx + 1) & new_mask;
                    }
                    new_slots[idx] = Slot64 {
                        key: k,
                        stamp: 1,
                        winner_s: self.slots[i].winner_s,
                    };
                    new_winner_v[idx] = self.winner_v[i];
                }
            }
            *base_stamp = 1;
            self.stamp = 1;
        } else {
            *base_stamp = 1;
            self.stamp = 1;
        }
        self.slots = new_slots;
        self.winner_v = new_winner_v;
        self.mask = new_mask;
    }

    /// Guarantee capacity for at least `additional` new insertions without rehashing mid-round.
    #[inline(always)]
    fn ensure_room(&mut self, additional: usize, base_stamp: &mut u32) {
        let needed = self.len.saturating_add(additional);
        if needed.saturating_mul(2) > self.slots.len() {
            self.grow(needed, base_stamp);
        }
    }

    /// Insert or tournament-update `(key, s, v)` in the current round `cur_stamp` (where earlier
    /// rounds in this molecule have `base_stamp <= stamp < cur_stamp`).
    ///
    /// Return value:
    /// - `TournamentOutcome::Novel(slot_idx)` — first occurrence of `key` in this molecule.
    /// - `TournamentOutcome::EarlierRound` — `key` already seen in a prior round (`v` becomes dead).
    /// - `TournamentOutcome::SameRoundLost` — `key` collided with an earlier atom in this round
    ///   that has smaller `(s, v)` (`v` becomes dead).
    /// - `TournamentOutcome::SameRoundReplaced(old_v)` — `v` has strictly smaller `s` than `old_v`
    ///   in this round (`old_v` becomes dead, `v` stays alive).
    #[inline(always)]
    fn probe_round(
        &mut self,
        key: u64,
        s: u32,
        v: u32,
        base_stamp: u32,
        cur_stamp: u32,
    ) -> TournamentOutcome {
        let mask = self.mask;
        let mut idx = Self::mix(key) & mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.stamp < base_stamp {
                slot.key = key;
                slot.stamp = cur_stamp;
                slot.winner_s = s;
                self.winner_v[idx] = v;
                self.len += 1;
                return TournamentOutcome::Novel(idx);
            }
            if slot.key == key {
                if slot.stamp < cur_stamp {
                    return TournamentOutcome::EarlierRound;
                }
                if s < slot.winner_s {
                    let old_v = self.winner_v[idx];
                    slot.winner_s = s;
                    self.winner_v[idx] = v;
                    return TournamentOutcome::SameRoundReplaced(old_v);
                }
                return TournamentOutcome::SameRoundLost;
            }
            idx = (idx + 1) & mask;
        }
    }
}

#[derive(Clone, Copy)]
enum TournamentOutcome {
    Novel(usize),
    EarlierRound,
    SameRoundLost,
    SameRoundReplaced(u32),
}

/// Generation-stamped open-addressing hash set for `u128` bond masks (`64 < E <= 128`).
/// Lazily allocated on first `u128` call so the `E <= 64` fast path keeps a tiny L1 footprint.
struct FastU128Set {
    keys: Vec<u128>,
    stamps: Vec<u32>,
    mask: usize,
    stamp: u32,
    len: usize,
}

impl FastU128Set {
    fn new_empty() -> Self {
        FastU128Set {
            keys: Vec::new(),
            stamps: Vec::new(),
            mask: 0,
            stamp: 1,
            len: 0,
        }
    }

    #[inline(always)]
    fn mix(k: u128) -> usize {
        let lo = k as u64;
        let hi = (k >> 64) as u64;
        FastU64Set::mix(lo ^ hi.wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.len = 0;
        if self.keys.is_empty() {
            return;
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.stamps.fill(0);
            self.stamp = 1;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let old_cap = self.keys.len();
        let new_cap = if old_cap == 0 { 512 } else { old_cap * 2 };
        let new_mask = new_cap - 1;
        let mut new_keys = vec![0u128; new_cap];
        let mut new_stamps = vec![0u32; new_cap];
        let old_stamp = self.stamp;
        for i in 0..old_cap {
            if self.stamps[i] == old_stamp {
                let k = self.keys[i];
                let mut idx = Self::mix(k) & new_mask;
                while new_stamps[idx] != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_stamps[idx] = 1;
                new_keys[idx] = k;
            }
        }
        self.keys = new_keys;
        self.stamps = new_stamps;
        self.mask = new_mask;
        self.stamp = 1;
    }

    #[inline(always)]
    fn insert(&mut self, key: u128) -> bool {
        if (self.len + 1) * 2 > self.keys.len() {
            self.grow();
        }
        let mask = self.mask;
        let stamp = self.stamp;
        let mut idx = Self::mix(key) & mask;
        loop {
            if self.stamps[idx] != stamp {
                self.stamps[idx] = stamp;
                self.keys[idx] = key;
                self.len += 1;
                return true;
            }
            if self.keys[idx] == key {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Reusable steady-state zero-allocation scratch workspace for Tarjan ring detection
/// and Morgan/ECFP circular fingerprint generation.
pub struct MorganScratch {
    // CSR adjacency
    adj_off: Vec<u32>,
    adj_cur: Vec<u32>,
    adj: Vec<HalfEdge>,

    // Iterative Tarjan bridge/ring buffers
    disc: Vec<u32>,
    low: Vec<u32>,
    in_ring: Vec<bool>,
    tarjan_stack: Vec<TarjanFrame>,

    // Morgan state buffers
    invs: Vec<u32>,
    round_invs: Vec<u32>,
    dead: Vec<bool>,
    nbr_buf: Vec<u64>,

    // E <= 64 (u64) fast path
    nh64: Vec<u64>,
    round_nh64: Vec<u64>,
    cands64: Vec<Cand64>,
    novel_slots64: Vec<usize>,
    seen64: FastU64Set,

    // 64 < E <= 128 (u128) fast path (lazily grown)
    nh128: Vec<u128>,
    round_nh128: Vec<u128>,
    cands128: Vec<Cand128>,
    seen128: FastU128Set,

    // E > 128 multi-word fallback (lazily grown)
    nh_wide: Vec<u64>,
    round_nh_wide: Vec<u64>,
    cands_wide: Vec<CandWide>,

    // Reusable ParsedMol for `morgan_from_graph_*`
    graph_mol: ParsedMol,
}

impl MorganScratch {
    /// Allocate a reusable `MorganScratch` sized for common drug-like molecules (`<= 128` atoms).
    pub fn new() -> Self {
        MorganScratch {
            adj_off: Vec::with_capacity(129),
            adj_cur: Vec::with_capacity(128),
            adj: Vec::with_capacity(256),
            disc: Vec::with_capacity(128),
            low: Vec::with_capacity(128),
            in_ring: Vec::with_capacity(128),
            tarjan_stack: Vec::with_capacity(128),
            invs: Vec::with_capacity(128),
            round_invs: Vec::with_capacity(128),
            dead: Vec::with_capacity(128),
            nbr_buf: Vec::with_capacity(16),
            nh64: Vec::with_capacity(128),
            round_nh64: Vec::with_capacity(128),
            cands64: Vec::with_capacity(128),
            novel_slots64: Vec::with_capacity(128),
            seen64: FastU64Set::new(256),
            nh128: Vec::new(),
            round_nh128: Vec::new(),
            cands128: Vec::new(),
            seen128: FastU128Set::new_empty(),
            nh_wide: Vec::new(),
            round_nh_wide: Vec::new(),
            cands_wide: Vec::new(),
            graph_mol: ParsedMol::new(),
        }
    }

    /// Build flat CSR adjacency in `self.adj_off` / `self.adj` from `bonds`.
    /// Self-loops (if any, defensively) are marked directly in `self.in_ring` and excluded from CSR.
    /// Returns the number of valid non-self-loop undirected edges actually inserted.
    #[inline]
    fn build_csr(&mut self, n_atoms: usize, bonds: &[ParsedBond]) -> usize {
        self.adj_off.clear();
        self.adj_off.resize(n_atoms + 1, 0);
        self.in_ring.clear();
        self.in_ring.resize(n_atoms, false);

        let mut valid_edges = 0usize;
        for b in bonds {
            let u = b.u as usize;
            let v = b.v as usize;
            if u >= n_atoms || v >= n_atoms {
                continue;
            }
            if u == v {
                self.in_ring[u] = true;
                continue;
            }
            self.adj_off[u + 1] += 1;
            self.adj_off[v + 1] += 1;
            valid_edges += 1;
        }

        let mut acc = 0u32;
        for i in 0..n_atoms {
            acc += self.adj_off[i + 1];
            self.adj_off[i + 1] = acc;
        }

        self.adj_cur.clear();
        self.adj_cur.extend_from_slice(&self.adj_off[..n_atoms]);
        self.adj.resize(acc as usize, HalfEdge::default());

        for (eidx, b) in bonds.iter().enumerate() {
            let u = b.u as usize;
            let v = b.v as usize;
            if u >= n_atoms || v >= n_atoms || u == v {
                continue;
            }
            let bt = b.bond_type as u32;
            let ei = eidx as u16;
            let pu = self.adj_cur[u] as usize;
            self.adj_cur[u] = (pu + 1) as u32;
            self.adj[pu] = HalfEdge {
                nbr: v as u16,
                eidx: ei,
                bt,
            };
            let pv = self.adj_cur[v] as usize;
            self.adj_cur[v] = (pv + 1) as u32;
            self.adj[pv] = HalfEdge {
                nbr: u as u16,
                eidx: ei,
                bt,
            };
        }

        valid_edges
    }
}

impl Default for MorganScratch {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// 3. Linear-Time O(V + E) Tarjan Non-Bridge Ring Detection (`MorganRing.lean`)
// ============================================================================

/// Run iterative Tarjan bridge detection on the CSR already populated in `scratch`,
/// populating `scratch.in_ring[0..n_atoms]`.
///
/// Certified by `ApproxMces/MorganRing.lean`:
/// - `atom_in_cycle_iff_nonbridge`: `in_ring[a] = true` iff `a` has >= 1 incident non-bridge edge.
/// - `bridge_iff_unique_cut_edge`: tree edge `(p, u)` is a bridge iff `low[u] > disc[p]`.
/// - `backedge_endpoints_in_cycle`: every back-edge (and parallel multi-edge) marks both endpoints.
/// - `leaf_not_in_cycle` & `leaf_edge_is_bridge`: degree-`<= 1` vertices are skipped without DFS push.
#[inline]
fn compute_in_ring_from_csr(n_atoms: usize, scratch: &mut MorganScratch, use_leaf_skip: bool) {
    const NO_EDGE: u32 = u32::MAX;

    scratch.disc.clear();
    scratch.disc.resize(n_atoms, 0);
    scratch.low.clear();
    scratch.low.resize(n_atoms, 0);
    scratch.tarjan_stack.clear();

    let adj_off = &scratch.adj_off;
    let adj = &scratch.adj;
    let disc = &mut scratch.disc;
    let low = &mut scratch.low;
    let in_ring = &mut scratch.in_ring;
    let stack = &mut scratch.tarjan_stack;

    let mut timer = 0u32;

    for start in 0..n_atoms {
        if disc[start] != 0 {
            continue;
        }
        let deg = adj_off[start + 1] - adj_off[start];
        if deg < 2 {
            // `leaf_not_in_cycle`: isolated atoms and degree-1 leaves cannot lie on any simple cycle.
            continue;
        }

        timer += 1;
        disc[start] = timer;
        low[start] = timer;
        stack.push(TarjanFrame {
            u: start as u32,
            next_pos: adj_off[start],
            parent_edge: NO_EDGE,
        });

        while let Some(top) = stack.last_mut() {
            let u = top.u as usize;
            let end = adj_off[u + 1];
            if top.next_pos < end {
                let pos = top.next_pos as usize;
                top.next_pos += 1;
                let he = adj[pos];
                let eidx = he.eidx as u32;
                // Track parent by edge index so any parallel multi-edge is cleanly treated as non-bridge.
                if eidx == top.parent_edge {
                    continue;
                }
                let v = he.nbr as usize;
                if disc[v] == 0 {
                    if use_leaf_skip && (adj_off[v + 1] - adj_off[v]) < 2 {
                        // `leaf_edge_is_bridge`: leaf has no other edges, so `(u, v)` is a bridge.
                        disc[v] = u32::MAX;
                        continue;
                    }
                    timer += 1;
                    disc[v] = timer;
                    low[v] = timer;
                    stack.push(TarjanFrame {
                        u: v as u32,
                        next_pos: adj_off[v],
                        parent_edge: eidx,
                    });
                } else if disc[v] < disc[u] {
                    // Upward back-edge (or parallel edge to parent): `backedge_endpoints_in_cycle`.
                    if disc[v] < low[u] {
                        low[u] = disc[v];
                    }
                    in_ring[u] = true;
                    in_ring[v] = true;
                }
            } else {
                let finished = stack.pop().unwrap();
                if let Some(parent) = stack.last() {
                    let p = parent.u as usize;
                    let child = finished.u as usize;
                    let child_low = low[child];
                    if child_low < low[p] {
                        low[p] = child_low;
                    }
                    // `bridge_iff_unique_cut_edge`: tree edge `(p, child)` is non-bridge iff `low[child] <= disc[p]`.
                    if child_low <= disc[p] {
                        in_ring[p] = true;
                        in_ring[child] = true;
                    }
                }
            }
        }
    }
}

/// Compute exact ring membership (`isInRing`) for every atom in `O(V + E)` time via Tarjan
/// non-bridge detection (`atom_in_cycle_iff_nonbridge`, `leaf_not_in_cycle`).
pub fn compute_in_ring(
    n_atoms: usize,
    bonds: &[ParsedBond],
    out_in_ring: &mut Vec<bool>,
    scratch: &mut MorganScratch,
) {
    out_in_ring.clear();
    if n_atoms == 0 {
        return;
    }
    if bonds.is_empty() {
        out_in_ring.resize(n_atoms, false);
        return;
    }
    let valid_edges = scratch.build_csr(n_atoms, bonds);
    if valid_edges > 0 {
        compute_in_ring_from_csr(n_atoms, scratch, true);
    }
    out_in_ring.extend_from_slice(&scratch.in_ring[..n_atoms]);
}

// ============================================================================
// 4. Direct-to-Packed & Direct-to-Permuted Bit Emitters (`MorganFingerprint.lean`)
// ============================================================================

/// Monomorphized zero-overhead bit emission sink (`morgan_direct_pack_exact`,
/// `morgan_perm_fusion_exact`, `morgan_fold_pow2_mask_exact`, `morgan_unionMask_early_abort_sound`).
trait BitEmitter {
    fn emit(&mut self, fid: u32);

    /// Progressive early-abort hook invoked after round `k` (`k = 0` after radius-0 invariants,
    /// `k = 1` after layer 0, ..., `k < radius`). Compiles away to zero instructions for
    /// non-progressive callers.
    #[inline(always)]
    fn check_early_abort(&self, _k: u32, _n_alive_k: u32) -> Option<MorganFilterOutcome> {
        None
    }
}

/// Lean-4-verified Union-Mask (`U_E`) progressive exclusion filter (`MorganProgressive.lean`).
///
/// Built once from a small exclusion set `E`, enabling zero-false-negative early abort at:
/// - Stage 1 SMILES parsing (`min_atoms`, certified by `atomCount_upper_bound_prune_sound`)
/// - Morgan Round 0 (`PrunedR0`, certified by `unionMask_progressive_prune_sound` & `popcount_progressive_prune_sound`)
/// - Morgan Round 1+ (`PrunedR1`, before computing Round 2+)
/// - Complete FP check (`can_prune_final` / `can_prune_fp`).
#[derive(Debug, Clone)]
pub struct UnionExclusionFilter {
    pub n_bits: u32,
    pub w: usize,
    pub radius: u32,
    /// `U_E = OR_{r in E_active} r`, masked by `tail_word_mask(n_bits)`.
    pub union_mask: Vec<u64>,
    /// Minimum popcount over `E_active` (`1` if `E_active` is empty).
    pub b_min_e: u32,
    /// Maximum popcount over `E_active` (`0` if `E_active` is empty).
    pub b_max_e: u32,
    pub has_active_refs: bool,
    /// Sound rational lower bound `p_lo / q_lo <= next_down(tau)` for `f64` (`q_lo = 1 << 52`,
    /// or exact `1 / 1` for `tau == 1.0`), or exact `(p, q)` when `use_rational == true`.
    pub p_lo: u64,
    pub q_lo: u64,
    pub strict: bool,
    pub always_matches: bool,
    pub never_matches: bool,
    /// `0` if inactive; exact `atomCount_upper_bound_prune_sound` minimum atom count otherwise.
    pub min_atoms: usize,
}

/// Outcome of progressive Morgan fingerprint generation against a `UnionExclusionFilter`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MorganFilterOutcome {
    PrunedAtomCount = 0,
    PrunedR0 = 1,
    PrunedR1 = 2,
    /// Full packed Morgan FP written to `out_words[..w]` with exact popcount.
    Complete(u32),
}

impl UnionExclusionFilter {
    /// Construct a `UnionExclusionFilter` from `n_ref` contiguous packed `u64` exclusion
    /// fingerprints (`ref_fps.len() >= n_ref * words_for_bits(n_bits)`).
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        ref_fps: &[u64],
        n_ref: usize,
        n_bits: u32,
        radius: u32,
        tau: f64,
        p: u64,
        q: u64,
        use_rational: bool,
        strict: bool,
    ) -> Self {
        let w = words_for_bits(n_bits);
        assert!(
            ref_fps.len() >= n_ref.saturating_mul(w),
            "ref_fps too small: len {} < required {}",
            ref_fps.len(),
            n_ref.saturating_mul(w)
        );

        let mut union_mask = vec![0u64; w];
        let mut b_min_e = u32::MAX;
        let mut b_max_e = 0u32;
        let mut has_active_refs = false;

        if w > 0 && n_ref > 0 {
            let tail_mask = tail_word_mask(n_bits);
            for i in 0..n_ref {
                let row = &ref_fps[i * w..(i + 1) * w];
                let pc = popcount_packed(row, n_bits);
                if pc == 0 {
                    // `empty_ref_never_matches_active`: empty references never match active thresholds.
                    continue;
                }
                has_active_refs = true;
                if pc < b_min_e {
                    b_min_e = pc;
                }
                if pc > b_max_e {
                    b_max_e = pc;
                }
                for wi in 0..(w - 1) {
                    union_mask[wi] |= row[wi];
                }
                union_mask[w - 1] |= row[w - 1] & tail_mask;
            }
        }
        if !has_active_refs {
            b_min_e = 1;
            b_max_e = 0;
        }

        // Empty exclusion set `E` can never have a matching witness (`exclusion_edge_cases`).
        if n_ref == 0 {
            return UnionExclusionFilter {
                n_bits,
                w,
                radius,
                union_mask,
                b_min_e: 1,
                b_max_e: 0,
                has_active_refs: false,
                p_lo: 1,
                q_lo: 1,
                strict,
                always_matches: false,
                never_matches: true,
                min_atoms: 0,
            };
        }

        // Classify threshold (`MatchSpec::classify` parity, 0-ULP safe for `f64`).
        const Q_F64: u64 = 1u64 << 52;
        let (always_matches, mut never_matches, p_lo, q_lo) = if use_rational {
            if q == 0 {
                (false, true, 1, 1)
            } else if strict {
                if p >= q {
                    (false, true, 1, 1)
                } else {
                    (false, false, p, q)
                }
            } else if p > q {
                (false, true, 1, 1)
            } else if p == 0 {
                (true, false, 0, 1)
            } else {
                (false, false, p, q)
            }
        } else if tau.is_nan() {
            (false, true, 1, 1)
        } else if strict {
            if tau >= 1.0 {
                (false, true, 1, 1)
            } else if tau < 0.0 {
                (true, false, 0, 1)
            } else if tau == 0.0 {
                (false, false, 0, 1)
            } else {
                let tau_lo = f64::from_bits(tau.to_bits().saturating_sub(1));
                let p_est = (tau_lo * (Q_F64 as f64)).floor().clamp(0.0, Q_F64 as f64) as u64;
                (false, false, p_est, Q_F64)
            }
        } else if tau > 1.0 {
            (false, true, 1, 1)
        } else if tau <= 0.0 {
            (true, false, 0, 1)
        } else if tau == 1.0 {
            // For all `u32` fingerprint sizes (`u < 2^33 << 2^52`), `c / u == 1.0` in IEEE-754 iff `c == u`.
            (false, false, 1, 1)
        } else {
            let tau_lo = f64::from_bits(tau.to_bits().saturating_sub(1));
            let p_est = (tau_lo * (Q_F64 as f64)).floor().clamp(0.0, Q_F64 as f64) as u64;
            (false, false, p_est, Q_F64)
        };

        // For an active threshold, if every reference in `E` is empty (`E_active = ∅`), nothing can match
        // (`empty_active_set_never_matches`).
        if !always_matches && !never_matches && !has_active_refs {
            never_matches = true;
        }

        // Exact `atomCount_upper_bound_prune_sound` minimum atom count (`0` if inactive).
        let min_atoms = if always_matches || never_matches {
            0
        } else {
            let p128 = p_lo as u128;
            let q128 = q_lo as u128;
            let bmin128 = b_min_e as u128;
            let a_min = if strict {
                (p128 * bmin128) / q128 + 1
            } else {
                ((p128 * bmin128 + q128 - 1) / q128).max(1)
            };
            let r128 = radius as u128;
            let atoms_min = (a_min + r128) / (r128 + 1);
            atoms_min.min(usize::MAX as u128) as usize
        };

        UnionExclusionFilter {
            n_bits,
            w,
            radius,
            union_mask,
            b_min_e,
            b_max_e,
            has_active_refs,
            p_lo,
            q_lo,
            strict,
            always_matches,
            never_matches,
            min_atoms,
        }
    }

    /// Exact zero-false-negative progressive pruning check after Morgan round `k` (`0 <= k <= radius`),
    /// certified by `unionMask_progressive_prune_sound` and `popcount_progressive_prune_sound`.
    ///
    /// Uses overflow-free `u128` cross-multiplication with zero floating-point division.
    #[inline(always)]
    pub fn can_prune_round(&self, k: u32, pop_k: u32, hit_k: u32, n_alive_k: u32) -> bool {
        if self.never_matches {
            return true;
        }
        if self.always_matches {
            return false;
        }

        let rem_rounds = self.radius.saturating_sub(k);
        let delta = (rem_rounds as u64).saturating_mul(n_alive_k as u64);
        let hit_clamped = hit_k.min(pop_k);
        let miss_k = (pop_k - hit_clamped) as u64;
        let p128 = self.p_lo as u128;
        let q128 = self.q_lo as u128;

        // 1. Popcount upper bound (`popcount_progressive_prune_sound`):
        //    `T(A_R, r) <= b_max_e / pop_k`.
        let lhs_hi = q128 * (self.b_max_e as u128);
        let rhs_hi = p128 * (pop_k as u128);
        if if self.strict { lhs_hi <= rhs_hi } else { lhs_hi < rhs_hi } {
            return true;
        }

        // 2. Popcount lower bound (`popcount_progressive_prune_sound`):
        //    `T(A_R, r) <= (pop_k + delta) / b_min_e`.
        let max_pop_final = (pop_k as u64).saturating_add(delta);
        let lhs_lo = q128 * (max_pop_final as u128);
        let rhs_lo = p128 * (self.b_min_e as u128);
        if if self.strict { lhs_lo <= rhs_lo } else { lhs_lo < rhs_lo } {
            return true;
        }

        // 3. Union-Mask `U_E` intersection upper bound & miss lower bound
        //    (`unionMask_progressive_prune_sound`, tightened with `b_min_e` and `pop_k`):
        //    `c <= c_max = min(b_max_e, hit_k + delta)`, `u >= max(pop_k, max(c_max, b_min_e) + miss_k)`.
        let c_max = (hit_clamped as u64)
            .saturating_add(delta)
            .min(self.b_max_e as u64);
        if c_max == 0 {
            return true;
        }
        let u_lb1 = c_max.max(self.b_min_e as u64).saturating_add(miss_k);
        let u_lb2 = (pop_k as u64).saturating_add((self.b_min_e as u64).saturating_sub(c_max));
        let u_lb = u_lb1.max(u_lb2);
        let lhs_u = q128 * (c_max as u128);
        let rhs_u = p128 * (u_lb as u128);
        if self.strict { lhs_u <= rhs_u } else { lhs_u < rhs_u }
    }

    /// Exact zero-false-negative pruning check on a completed fingerprint with popcount `pop` and
    /// `hit = popcount(fp & union_mask)` (`k = radius, delta = 0`).
    #[inline(always)]
    pub fn can_prune_final(&self, pop: u32, hit: u32) -> bool {
        if self.never_matches {
            return true;
        }
        if self.always_matches {
            return false;
        }
        let hit_clamped = hit.min(pop);
        let c_max = (hit_clamped as u64).min(self.b_max_e as u64);
        if c_max == 0 {
            return true;
        }
        let p128 = self.p_lo as u128;
        let q128 = self.q_lo as u128;

        // Exact final union lower bound: for any `r in E_active`,
        // `u = pop + b - c >= max(pop, pop + b_min_e - c_max)`.
        let u_lb = (pop as u64).saturating_add((self.b_min_e as u64).saturating_sub(c_max));
        let lhs = q128 * (c_max as u128);
        let rhs = p128 * (u_lb as u128);
        if self.strict { lhs <= rhs } else { lhs < rhs }
    }

    /// Convenience check for an already-packed fingerprint (e.g. after `Complete(pop)` or RDKit fallback):
    /// computes `hit = popcount(fp_words & union_mask)` via hardware `POPCNT` and calls `can_prune_final`.
    #[inline]
    pub fn can_prune_fp(&self, fp_words: &[u64], pop: u32) -> bool {
        if self.never_matches {
            return true;
        }
        if self.always_matches {
            return false;
        }
        let len = self.w.min(fp_words.len());
        let mut hit = 0u32;
        for wi in 0..len {
            hit += (fp_words[wi] & self.union_mask[wi]).count_ones();
        }
        self.can_prune_final(pop, hit)
    }
}

/// Unrolled word-level `(popcount(words), popcount(words & union_mask))` (`packed_diff_exact`).
/// Keeps `BitEmitter::emit` 100% branchless with zero random `union_mask` loads in the inner loop!
#[inline]
fn count_pop_and_hit(words: &[u64], union_mask: &[u64]) -> (u32, u32) {
    let n = words.len().min(union_mask.len());
    let mut pop0 = 0u32;
    let mut pop1 = 0u32;
    let mut hit0 = 0u32;
    let mut hit1 = 0u32;
    let mut i = 0usize;
    while i + 4 <= n {
        let w0 = words[i];
        let w1 = words[i + 1];
        let w2 = words[i + 2];
        let w3 = words[i + 3];
        pop0 += w0.count_ones() + w2.count_ones();
        pop1 += w1.count_ones() + w3.count_ones();
        hit0 += (w0 & union_mask[i]).count_ones() + (w2 & union_mask[i + 2]).count_ones();
        hit1 += (w1 & union_mask[i + 1]).count_ones() + (w3 & union_mask[i + 3]).count_ones();
        i += 4;
    }
    let mut pop = pop0 + pop1;
    let mut hit = hit0 + hit1;
    while i < n {
        let wi = words[i];
        pop += wi.count_ones();
        hit += (wi & union_mask[i]).count_ones();
        i += 1;
    }
    (pop, hit)
}

/// Optimized progressive power-of-2 emitter: branchless 1-instruction `emit` + unrolled
/// hardware `POPCNT` word-level `(pop_k, hit_k)` check at round boundaries.
struct ProgressivePow2Emitter<'a> {
    words: &'a mut [u64],
    filter: &'a UnionExclusionFilter,
    mask: u32,
}

impl BitEmitter for ProgressivePow2Emitter<'_> {
    #[inline(always)]
    fn emit(&mut self, fid: u32) {
        let bit = (fid & self.mask) as usize;
        self.words[bit >> 6] |= 1u64 << (bit & 63);
    }

    #[inline(always)]
    fn check_early_abort(&self, k: u32, n_alive_k: u32) -> Option<MorganFilterOutcome> {
        let (pop_k, hit_k) = count_pop_and_hit(self.words, &self.filter.union_mask);
        if self.filter.can_prune_round(k, pop_k, hit_k, n_alive_k) {
            Some(if k == 0 {
                MorganFilterOutcome::PrunedR0
            } else {
                MorganFilterOutcome::PrunedR1
            })
        } else {
            None
        }
    }
}

/// Optimized progressive general-`n_bits` emitter: branchless `emit` + unrolled `POPCNT` checks.
struct ProgressiveGenEmitter<'a> {
    words: &'a mut [u64],
    filter: &'a UnionExclusionFilter,
    n_bits: u32,
}

impl BitEmitter for ProgressiveGenEmitter<'_> {
    #[inline(always)]
    fn emit(&mut self, fid: u32) {
        let bit = (fid % self.n_bits) as usize;
        self.words[bit >> 6] |= 1u64 << (bit & 63);
    }

    #[inline(always)]
    fn check_early_abort(&self, k: u32, n_alive_k: u32) -> Option<MorganFilterOutcome> {
        let (pop_k, hit_k) = count_pop_and_hit(self.words, &self.filter.union_mask);
        if self.filter.can_prune_round(k, pop_k, hit_k, n_alive_k) {
            Some(if k == 0 {
                MorganFilterOutcome::PrunedR0
            } else {
                MorganFilterOutcome::PrunedR1
            })
        } else {
            None
        }
    }
}

/// Pure scalar `BACKEND_ALGO` progressive emitter computing `hit_k` and `pop_k` directly from
/// packed words (`packed_diff_exact` in `MorganProgressive.lean`).
struct ProgressiveAlgoEmitter<'a> {
    words: &'a mut [u64],
    filter: &'a UnionExclusionFilter,
    n_bits: u32,
}

impl BitEmitter for ProgressiveAlgoEmitter<'_> {
    #[inline(always)]
    fn emit(&mut self, fid: u32) {
        let bit = (fid % self.n_bits) as usize;
        self.words[bit >> 6] |= 1u64 << (bit & 63);
    }

    #[inline]
    fn check_early_abort(&self, k: u32, n_alive_k: u32) -> Option<MorganFilterOutcome> {
        let mut pop_k = 0u32;
        let mut hit_k = 0u32;
        for wi in 0..self.words.len() {
            let word = self.words[wi];
            pop_k += word.count_ones();
            hit_k += (word & self.filter.union_mask[wi]).count_ones();
        }
        if self.filter.can_prune_round(k, pop_k, hit_k, n_alive_k) {
            Some(if k == 0 {
                MorganFilterOutcome::PrunedR0
            } else {
                MorganFilterOutcome::PrunedR1
            })
        } else {
            None
        }
    }
}

struct PackedPow2Emitter<'a> {
    words: &'a mut [u64],
    mask: u32,
}

impl BitEmitter for PackedPow2Emitter<'_> {
    #[inline(always)]
    fn emit(&mut self, fid: u32) {
        let bit = (fid & self.mask) as usize;
        self.words[bit >> 6] |= 1u64 << (bit & 63);
    }
}

struct PackedGenEmitter<'a> {
    words: &'a mut [u64],
    n_bits: u32,
}

impl BitEmitter for PackedGenEmitter<'_> {
    #[inline(always)]
    fn emit(&mut self, fid: u32) {
        let bit = (fid % self.n_bits) as usize;
        self.words[bit >> 6] |= 1u64 << (bit & 63);
    }
}

/// Fused metadata returned alongside a directly permuted query fingerprint (`Fold128` + popcount).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PermutedQueryMeta {
    pub popcount: u32,
    pub fold_even: u64,
    pub fold_odd: u64,
    pub fold_slack: u32,
}

struct PermutedPow2Emitter<'a> {
    orig_to_perm: &'a [u32],
    out_perm: &'a mut [u64],
    out_ranks: Option<&'a mut Vec<u32>>,
    mask: u32,
    popcount: u32,
    fold_even: u64,
    fold_odd: u64,
}

impl BitEmitter for PermutedPow2Emitter<'_> {
    #[inline(always)]
    fn emit(&mut self, fid: u32) {
        let orig = (fid & self.mask) as usize;
        let rank = self.orig_to_perm[orig] as usize;
        let wi = rank >> 6;
        let bit = 1u64 << (rank & 63);
        let prev = self.out_perm[wi];
        if (prev & bit) == 0 {
            self.out_perm[wi] = prev | bit;
            if let Some(ranks) = self.out_ranks.as_deref_mut() {
                ranks.push(rank as u32);
            }
            if (wi & 1) == 0 {
                self.fold_even |= bit;
            } else {
                self.fold_odd |= bit;
            }
            self.popcount += 1;
        }
    }
}

struct PermutedGenEmitter<'a> {
    orig_to_perm: &'a [u32],
    out_perm: &'a mut [u64],
    out_ranks: Option<&'a mut Vec<u32>>,
    n_bits: u32,
    popcount: u32,
    fold_even: u64,
    fold_odd: u64,
}

impl BitEmitter for PermutedGenEmitter<'_> {
    #[inline(always)]
    fn emit(&mut self, fid: u32) {
        let orig = (fid % self.n_bits) as usize;
        let rank = self.orig_to_perm[orig] as usize;
        let wi = rank >> 6;
        let bit = 1u64 << (rank & 63);
        let prev = self.out_perm[wi];
        if (prev & bit) == 0 {
            self.out_perm[wi] = prev | bit;
            if let Some(ranks) = self.out_ranks.as_deref_mut() {
                ranks.push(rank as u32);
            }
            if (wi & 1) == 0 {
                self.fold_even |= bit;
            } else {
                self.fold_odd |= bit;
            }
            self.popcount += 1;
        }
    }
}

// ============================================================================
// 5. Branchless Small-Degree Neighbor Sorting & Round Hash Helpers
// ============================================================================

#[inline(always)]
fn cswap_u64(a: &mut u64, b: &mut u64) {
    let lo = (*a).min(*b);
    let hi = (*a).max(*b);
    *a = lo;
    *b = hi;
}

/// Compute exact RDKit circular round hash for atom `v` using branchless sorting networks
/// for degrees `1..=4` (covering >99.9% of organic atoms).
#[inline(always)]
fn hash_neighbors_opt(
    layer: u32,
    center_inv: u32,
    edges: &[HalfEdge],
    invs: &[u32],
    nbr_buf: &mut Vec<u64>,
) -> u32 {
    let mut s = hc32(layer, center_inv);
    match edges.len() {
        1 => {
            let e0 = edges[0];
            s = hc32(s, hash_pair_u32(e0.bt, invs[e0.nbr as usize]));
            s
        }
        2 => {
            let e0 = edges[0];
            let e1 = edges[1];
            let mut k0 = ((e0.bt as u64) << 32) | (invs[e0.nbr as usize] as u64);
            let mut k1 = ((e1.bt as u64) << 32) | (invs[e1.nbr as usize] as u64);
            cswap_u64(&mut k0, &mut k1);
            s = hc32_packed_pair(s, k0);
            s = hc32_packed_pair(s, k1);
            s
        }
        3 => {
            let e0 = edges[0];
            let e1 = edges[1];
            let e2 = edges[2];
            let mut k0 = ((e0.bt as u64) << 32) | (invs[e0.nbr as usize] as u64);
            let mut k1 = ((e1.bt as u64) << 32) | (invs[e1.nbr as usize] as u64);
            let mut k2 = ((e2.bt as u64) << 32) | (invs[e2.nbr as usize] as u64);
            cswap_u64(&mut k0, &mut k1);
            cswap_u64(&mut k1, &mut k2);
            cswap_u64(&mut k0, &mut k1);
            s = hc32_packed_pair(s, k0);
            s = hc32_packed_pair(s, k1);
            s = hc32_packed_pair(s, k2);
            s
        }
        4 => {
            let e0 = edges[0];
            let e1 = edges[1];
            let e2 = edges[2];
            let e3 = edges[3];
            let mut k0 = ((e0.bt as u64) << 32) | (invs[e0.nbr as usize] as u64);
            let mut k1 = ((e1.bt as u64) << 32) | (invs[e1.nbr as usize] as u64);
            let mut k2 = ((e2.bt as u64) << 32) | (invs[e2.nbr as usize] as u64);
            let mut k3 = ((e3.bt as u64) << 32) | (invs[e3.nbr as usize] as u64);
            cswap_u64(&mut k0, &mut k2);
            cswap_u64(&mut k1, &mut k3);
            cswap_u64(&mut k0, &mut k1);
            cswap_u64(&mut k2, &mut k3);
            cswap_u64(&mut k1, &mut k2);
            s = hc32_packed_pair(s, k0);
            s = hc32_packed_pair(s, k1);
            s = hc32_packed_pair(s, k2);
            s = hc32_packed_pair(s, k3);
            s
        }
        deg if deg <= 16 => {
            let mut stack_buf = [0u64; 16];
            for (i, &he) in edges.iter().enumerate() {
                stack_buf[i] = ((he.bt as u64) << 32) | (invs[he.nbr as usize] as u64);
            }
            let slice = &mut stack_buf[..deg];
            slice.sort_unstable();
            for &k in slice.iter() {
                s = hc32_packed_pair(s, k);
            }
            s
        }
        _ => {
            nbr_buf.clear();
            for &he in edges {
                nbr_buf.push(((he.bt as u64) << 32) | (invs[he.nbr as usize] as u64));
            }
            nbr_buf.sort_unstable();
            for &k in nbr_buf.iter() {
                s = hc32_packed_pair(s, k);
            }
            s
        }
    }
}

/// Pure scalar neighbor sort & hash for `BACKEND_ALGO` (directly mirroring `MorganFingerprint.lean`).
#[inline]
fn hash_neighbors_algo(
    layer: u32,
    center_inv: u32,
    edges: &[HalfEdge],
    invs: &[u32],
    nbr_buf: &mut Vec<u64>,
) -> u32 {
    nbr_buf.clear();
    for &he in edges {
        nbr_buf.push(((he.bt as u64) << 32) | (invs[he.nbr as usize] as u64));
    }
    nbr_buf.sort_unstable();
    let mut s = hc32(layer, center_inv);
    for &k in nbr_buf.iter() {
        s = hc32_packed_pair(s, k);
    }
    s
}

// ============================================================================
// 6. Core Circular Morgan Rounds (u64 / u128 / Multi-Word)
// ============================================================================

/// Compute exact RDKit circular round hash for atom `v` on compact 4-byte `HalfEdgeSmall`
/// using branchless sorting networks for degrees `1..=4`.
#[inline(always)]
fn hash_neighbors_small(
    layer: u32,
    center_inv: u32,
    edges: &[HalfEdgeSmall],
    invs: &[u32; 64],
    nbr_buf: &mut Vec<u64>,
) -> u32 {
    let mut s = hc32(layer, center_inv);
    match edges.len() {
        1 => {
            let e0 = edges[0];
            hc32(s, hash_pair_u32(e0.bt as u32, invs[e0.nbr as usize]))
        }
        2 => {
            let e0 = edges[0];
            let e1 = edges[1];
            let mut k0 = ((e0.bt as u64) << 32) | (invs[e0.nbr as usize] as u64);
            let mut k1 = ((e1.bt as u64) << 32) | (invs[e1.nbr as usize] as u64);
            cswap_u64(&mut k0, &mut k1);
            s = hc32_packed_pair(s, k0);
            hc32_packed_pair(s, k1)
        }
        3 => {
            let e0 = edges[0];
            let e1 = edges[1];
            let e2 = edges[2];
            let mut k0 = ((e0.bt as u64) << 32) | (invs[e0.nbr as usize] as u64);
            let mut k1 = ((e1.bt as u64) << 32) | (invs[e1.nbr as usize] as u64);
            let mut k2 = ((e2.bt as u64) << 32) | (invs[e2.nbr as usize] as u64);
            cswap_u64(&mut k0, &mut k1);
            cswap_u64(&mut k1, &mut k2);
            cswap_u64(&mut k0, &mut k1);
            s = hc32_packed_pair(s, k0);
            s = hc32_packed_pair(s, k1);
            hc32_packed_pair(s, k2)
        }
        4 => {
            let e0 = edges[0];
            let e1 = edges[1];
            let e2 = edges[2];
            let e3 = edges[3];
            let mut k0 = ((e0.bt as u64) << 32) | (invs[e0.nbr as usize] as u64);
            let mut k1 = ((e1.bt as u64) << 32) | (invs[e1.nbr as usize] as u64);
            let mut k2 = ((e2.bt as u64) << 32) | (invs[e2.nbr as usize] as u64);
            let mut k3 = ((e3.bt as u64) << 32) | (invs[e3.nbr as usize] as u64);
            cswap_u64(&mut k0, &mut k2);
            cswap_u64(&mut k1, &mut k3);
            cswap_u64(&mut k0, &mut k1);
            cswap_u64(&mut k2, &mut k3);
            cswap_u64(&mut k1, &mut k2);
            s = hc32_packed_pair(s, k0);
            s = hc32_packed_pair(s, k1);
            s = hc32_packed_pair(s, k2);
            hc32_packed_pair(s, k3)
        }
        deg if deg <= 16 => {
            let mut stack_buf = [0u64; 16];
            for (i, &he) in edges.iter().enumerate() {
                stack_buf[i] = ((he.bt as u64) << 32) | (invs[he.nbr as usize] as u64);
            }
            let slice = &mut stack_buf[..deg];
            slice.sort_unstable();
            for &k in slice.iter() {
                s = hc32_packed_pair(s, k);
            }
            s
        }
        _ => {
            nbr_buf.clear();
            for &he in edges {
                nbr_buf.push(((he.bt as u64) << 32) | (invs[he.nbr as usize] as u64));
            }
            nbr_buf.sort_unstable();
            for &k in nbr_buf.iter() {
                s = hc32_packed_pair(s, k);
            }
            s
        }
    }
}

/// Ultra-fast stack-allocated `N <= 64, E <= 64` `BACKEND_OPT` path:
/// - Entire CSR (`adj_off: [u8; 65]`, `adj: [HalfEdgeSmall; 128]`), Tarjan DFS (`disc`/`low: [u8; 64]`),
///   `in_ring_mask`/`dead_mask` (`u64` registers), and round buffers stay in ~2.3 KB of L1 stack.
/// - `O(N)` zero-sort hash-slot tournament replaces `O(N log N)` candidate sorting per round while
///   producing bit-for-bit identical tie-breaking to RDKit for all graphs and all radii.
fn morgan_small64_opt<E: BitEmitter>(
    mol: &ParsedMol,
    radius: u32,
    scratch: &mut MorganScratch,
    emitter: &mut E,
) -> Option<MorganFilterOutcome> {
    let n = mol.atoms.len();
    debug_assert!(n > 0 && n <= 64 && mol.bonds.len() <= 64);

    // 1. Stack-allocated compact CSR construction
    let mut adj_off = [0u8; 65];
    let mut in_ring_mask = 0u64;
    let mut valid_edges = 0u32;

    for b in &mol.bonds {
        let u = b.u as usize;
        let v = b.v as usize;
        if u >= n || v >= n {
            continue;
        }
        if u == v {
            in_ring_mask |= 1u64 << u;
            continue;
        }
        adj_off[u + 1] += 1;
        adj_off[v + 1] += 1;
        valid_edges += 1;
    }

    let mut acc = 0u8;
    for i in 0..n {
        acc += adj_off[i + 1];
        adj_off[i + 1] = acc;
    }

    let mut adj_cur = [0u8; 64];
    adj_cur[..n].copy_from_slice(&adj_off[..n]);
    let mut adj = [HalfEdgeSmall::default(); 128];

    for (eidx, b) in mol.bonds.iter().enumerate() {
        let u = b.u as usize;
        let v = b.v as usize;
        if u >= n || v >= n || u == v {
            continue;
        }
        let ei = eidx as u8;
        let bt = b.bond_type;
        let pu = adj_cur[u] as usize;
        adj_cur[u] = (pu + 1) as u8;
        adj[pu] = HalfEdgeSmall {
            nbr: v as u8,
            eidx: ei,
            bt,
            _pad: 0,
        };
        let pv = adj_cur[v] as usize;
        adj_cur[v] = (pv + 1) as u8;
        adj[pv] = HalfEdgeSmall {
            nbr: u as u8,
            eidx: ei,
            bt,
            _pad: 0,
        };
    }

    // 2. Stack-allocated O(V + E) iterative Tarjan non-bridge ring detection (`MorganRing.lean`)
    if valid_edges > 0 {
        const NO_EDGE: u8 = u8::MAX;
        let mut disc = [0u8; 64];
        let mut low = [0u8; 64];
        let mut stack = [TarjanFrameSmall::default(); 64];
        let mut timer = 0u8;

        for start in 0..n {
            if disc[start] != 0 || (adj_off[start + 1] - adj_off[start]) < 2 {
                continue;
            }
            timer += 1;
            disc[start] = timer;
            low[start] = timer;
            stack[0] = TarjanFrameSmall {
                u: start as u8,
                next_pos: adj_off[start],
                parent_edge: NO_EDGE,
                _pad: 0,
            };
            let mut sp = 1usize;

            while sp > 0 {
                let top = &mut stack[sp - 1];
                let u = top.u as usize;
                let end = adj_off[u + 1];
                if top.next_pos < end {
                    let pos = top.next_pos as usize;
                    top.next_pos += 1;
                    let he = adj[pos];
                    if he.eidx == top.parent_edge {
                        continue;
                    }
                    let v = he.nbr as usize;
                    if disc[v] == 0 {
                        if (adj_off[v + 1] - adj_off[v]) < 2 {
                            disc[v] = u8::MAX;
                            continue;
                        }
                        timer += 1;
                        disc[v] = timer;
                        low[v] = timer;
                        stack[sp] = TarjanFrameSmall {
                            u: v as u8,
                            next_pos: adj_off[v],
                            parent_edge: he.eidx,
                            _pad: 0,
                        };
                        sp += 1;
                    } else if disc[v] < disc[u] {
                        if disc[v] < low[u] {
                            low[u] = disc[v];
                        }
                        in_ring_mask |= (1u64 << u) | (1u64 << v);
                    }
                } else {
                    sp -= 1;
                    if sp > 0 {
                        let p = stack[sp - 1].u as usize;
                        let child_low = low[u];
                        if child_low < low[p] {
                            low[p] = child_low;
                        }
                        if child_low <= disc[p] {
                            in_ring_mask |= (1u64 << p) | (1u64 << u);
                        }
                    }
                }
            }
        }
    }

    // 3. Emit radius-0 connectivity invariants
    let mut invs_a = [0u32; 64];
    let mut n_alive_0 = 0u32;
    for i in 0..n {
        let inv = init_atom_invariant(&mol.atoms[i], ((in_ring_mask >> i) & 1) != 0);
        invs_a[i] = inv;
        emitter.emit(inv);
        n_alive_0 += (adj_off[i + 1] > adj_off[i]) as u32;
    }
    if let Some(ab) = emitter.check_early_abort(0, if radius == 0 { 0 } else { n_alive_0 }) {
        return Some(ab);
    }
    if radius == 0 || valid_edges == 0 {
        return None;
    }

    // 4. O(N) Zero-Sort Hash-Slot Tournament Circular Rounds
    let mut invs_b = [0u32; 64];
    let mut nh_a = [0u64; 64];
    let mut nh_b = [0u64; 64];
    let mut novel_slots = [0usize; 64];
    let mut dead_mask = 0u64;

    let mut base_stamp = scratch.seen64.begin_mol();
    scratch.seen64.ensure_room(n, &mut base_stamp);
    let mut cur_stamp = base_stamp;

    // Layer 0 (specialized: `dead_mask == 0`, `nh == 0`)
    {
        let mut n_novel = 0usize;
        for v in 0..n {
            let start = adj_off[v] as usize;
            let end = adj_off[v + 1] as usize;
            if start == end {
                dead_mask |= 1u64 << v;
                invs_b[v] = 0;
                nh_b[v] = 0;
                continue;
            }
            let edges = &adj[start..end];
            let mut mask = 0u64;
            for &he in edges {
                mask |= 1u64 << he.eidx;
            }
            let s = hash_neighbors_small(0, invs_a[v], edges, &invs_a, &mut scratch.nbr_buf);
            invs_b[v] = s;
            nh_b[v] = mask;
            match scratch
                .seen64
                .probe_round(mask, s, v as u32, base_stamp, cur_stamp)
            {
                TournamentOutcome::Novel(idx) => {
                    novel_slots[n_novel] = idx;
                    n_novel += 1;
                }
                TournamentOutcome::SameRoundReplaced(old_v) => {
                    dead_mask |= 1u64 << old_v;
                }
                TournamentOutcome::SameRoundLost | TournamentOutcome::EarlierRound => {
                    dead_mask |= 1u64 << v;
                }
            }
        }
        for &idx in &novel_slots[..n_novel] {
            emitter.emit(scratch.seen64.slots[idx].winner_s);
        }
        if radius == 1 {
            return None;
        }
        if let Some(ab) = emitter.check_early_abort(1, n_novel as u32) {
            return Some(ab);
        }
        if n_novel == 0 {
            return None;
        }
    }

    let mut cur_invs = &mut invs_b;
    let mut nxt_invs = &mut invs_a;
    let mut cur_nh = &mut nh_b;
    let mut nxt_nh = &mut nh_a;
    let all_atoms_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };

    for layer in 1..radius {
        let is_last = layer + 1 == radius;
        scratch.seen64.ensure_room(n, &mut base_stamp);
        cur_stamp = scratch.seen64.advance_round(&mut base_stamp);
        let mut n_novel = 0usize;

        if is_last {
            // Final round: iterate strictly over live atoms in ascending index order via `tzcnt`
            let mut alive = (!dead_mask) & all_atoms_mask;
            while alive != 0 {
                let v = alive.trailing_zeros() as usize;
                alive &= alive - 1;
                let start = adj_off[v] as usize;
                let end = adj_off[v + 1] as usize;
                let edges = &adj[start..end];
                let prev_nh = cur_nh[v];
                let mut mask = prev_nh;
                for &he in edges {
                    mask |= (1u64 << he.eidx) | cur_nh[he.nbr as usize];
                }
                if mask == prev_nh {
                    continue;
                }
                let s = hash_neighbors_small(
                    layer,
                    cur_invs[v],
                    edges,
                    cur_invs,
                    &mut scratch.nbr_buf,
                );
                if let TournamentOutcome::Novel(idx) =
                    scratch
                        .seen64
                        .probe_round(mask, s, v as u32, base_stamp, cur_stamp)
                {
                    novel_slots[n_novel] = idx;
                    n_novel += 1;
                }
            }
            for &idx in &novel_slots[..n_novel] {
                emitter.emit(scratch.seen64.slots[idx].winner_s);
            }
            return None;
        } else {
            for v in 0..n {
                if ((dead_mask >> v) & 1) != 0 {
                    nxt_invs[v] = 0;
                    nxt_nh[v] = 0;
                    continue;
                }
                let start = adj_off[v] as usize;
                let end = adj_off[v + 1] as usize;
                let edges = &adj[start..end];
                let prev_nh = cur_nh[v];
                let mut mask = prev_nh;
                for &he in edges {
                    mask |= (1u64 << he.eidx) | cur_nh[he.nbr as usize];
                }
                let s = hash_neighbors_small(
                    layer,
                    cur_invs[v],
                    edges,
                    cur_invs,
                    &mut scratch.nbr_buf,
                );
                nxt_invs[v] = s;
                nxt_nh[v] = mask;
                if mask == prev_nh {
                    dead_mask |= 1u64 << v;
                    continue;
                }
                match scratch
                    .seen64
                    .probe_round(mask, s, v as u32, base_stamp, cur_stamp)
                {
                    TournamentOutcome::Novel(idx) => {
                        novel_slots[n_novel] = idx;
                        n_novel += 1;
                    }
                    TournamentOutcome::SameRoundReplaced(old_v) => {
                        dead_mask |= 1u64 << old_v;
                    }
                    TournamentOutcome::SameRoundLost | TournamentOutcome::EarlierRound => {
                        dead_mask |= 1u64 << v;
                    }
                }
            }
            for &idx in &novel_slots[..n_novel] {
                emitter.emit(scratch.seen64.slots[idx].winner_s);
            }
            if let Some(ab) = emitter.check_early_abort(layer + 1, n_novel as u32) {
                return Some(ab);
            }
            if n_novel == 0 {
                return None;
            }
            std::mem::swap(&mut cur_invs, &mut nxt_invs);
            std::mem::swap(&mut cur_nh, &mut nxt_nh);
        }
    }
    None
}

/// Optimized `N > 64, E <= 64` single-`u64` bond-mask circular rounds (`BACKEND_OPT`).
fn morgan_rounds_u64_opt<E: BitEmitter>(
    n: usize,
    radius: u32,
    scratch: &mut MorganScratch,
    emitter: &mut E,
) -> Option<MorganFilterOutcome> {
    scratch.dead.clear();
    scratch.dead.resize(n, false);
    scratch.round_invs.resize(n, 0);
    scratch.nh64.resize(n, 0);
    scratch.round_nh64.resize(n, 0);

    let mut base_stamp = scratch.seen64.begin_mol();
    scratch.seen64.ensure_room(n, &mut base_stamp);
    let mut cur_stamp = base_stamp;

    // Layer 0
    {
        scratch.novel_slots64.clear();
        for v in 0..n {
            let start = scratch.adj_off[v] as usize;
            let end = scratch.adj_off[v + 1] as usize;
            if start == end {
                scratch.dead[v] = true;
                scratch.round_invs[v] = 0;
                scratch.round_nh64[v] = 0;
                continue;
            }
            let edges = &scratch.adj[start..end];
            let mut nh = 0u64;
            for &he in edges {
                nh |= 1u64 << he.eidx;
            }
            let s = hash_neighbors_opt(0, scratch.invs[v], edges, &scratch.invs, &mut scratch.nbr_buf);
            scratch.round_invs[v] = s;
            scratch.round_nh64[v] = nh;
            match scratch
                .seen64
                .probe_round(nh, s, v as u32, base_stamp, cur_stamp)
            {
                TournamentOutcome::Novel(idx) => scratch.novel_slots64.push(idx),
                TournamentOutcome::SameRoundReplaced(old_v) => scratch.dead[old_v as usize] = true,
                TournamentOutcome::SameRoundLost | TournamentOutcome::EarlierRound => {
                    scratch.dead[v] = true
                }
            }
        }
        for &idx in &scratch.novel_slots64 {
            emitter.emit(scratch.seen64.slots[idx].winner_s);
        }
        if radius == 1 {
            return None;
        }
        if let Some(ab) = emitter.check_early_abort(1, scratch.novel_slots64.len() as u32) {
            return Some(ab);
        }
        if scratch.novel_slots64.is_empty() {
            return None;
        }
        std::mem::swap(&mut scratch.invs, &mut scratch.round_invs);
        std::mem::swap(&mut scratch.nh64, &mut scratch.round_nh64);
    }

    // Layers 1..radius
    for layer in 1..radius {
        let is_last = layer + 1 == radius;
        scratch.seen64.ensure_room(n, &mut base_stamp);
        cur_stamp = scratch.seen64.advance_round(&mut base_stamp);
        scratch.novel_slots64.clear();

        for v in 0..n {
            if scratch.dead[v] {
                if !is_last {
                    scratch.round_invs[v] = 0;
                    scratch.round_nh64[v] = 0;
                }
                continue;
            }
            let start = scratch.adj_off[v] as usize;
            let end = scratch.adj_off[v + 1] as usize;
            let edges = &scratch.adj[start..end];
            let prev_nh = scratch.nh64[v];
            let mut nh = prev_nh;
            for &he in edges {
                nh |= (1u64 << he.eidx) | scratch.nh64[he.nbr as usize];
            }
            if nh == prev_nh {
                if is_last {
                    continue;
                }
                let s = hash_neighbors_opt(layer, scratch.invs[v], edges, &scratch.invs, &mut scratch.nbr_buf);
                scratch.round_invs[v] = s;
                scratch.round_nh64[v] = nh;
                scratch.dead[v] = true;
                continue;
            }

            let s = hash_neighbors_opt(layer, scratch.invs[v], edges, &scratch.invs, &mut scratch.nbr_buf);
            if !is_last {
                scratch.round_invs[v] = s;
                scratch.round_nh64[v] = nh;
            }
            match scratch
                .seen64
                .probe_round(nh, s, v as u32, base_stamp, cur_stamp)
            {
                TournamentOutcome::Novel(idx) => scratch.novel_slots64.push(idx),
                TournamentOutcome::SameRoundReplaced(old_v) => {
                    if !is_last {
                        scratch.dead[old_v as usize] = true;
                    }
                }
                TournamentOutcome::SameRoundLost | TournamentOutcome::EarlierRound => {
                    if !is_last {
                        scratch.dead[v] = true;
                    }
                }
            }
        }

        for &idx in &scratch.novel_slots64 {
            emitter.emit(scratch.seen64.slots[idx].winner_s);
        }
        if is_last {
            return None;
        }
        if let Some(ab) = emitter.check_early_abort(layer + 1, scratch.novel_slots64.len() as u32) {
            return Some(ab);
        }
        if scratch.novel_slots64.is_empty() {
            return None;
        }
        std::mem::swap(&mut scratch.invs, &mut scratch.round_invs);
        std::mem::swap(&mut scratch.nh64, &mut scratch.round_nh64);
    }
    None
}

/// Pure scalar `E <= 64` circular rounds (`BACKEND_ALGO`).
fn morgan_rounds_u64_algo<E: BitEmitter>(
    n: usize,
    radius: u32,
    scratch: &mut MorganScratch,
    emitter: &mut E,
) -> Option<MorganFilterOutcome> {
    scratch.dead.clear();
    scratch.dead.resize(n, false);
    scratch.nh64.clear();
    scratch.nh64.resize(n, 0);
    scratch.round_invs.resize(n, 0);
    scratch.round_nh64.resize(n, 0);
    let mut all_nh: HashSet<u64> = HashSet::with_capacity(n.saturating_mul(radius as usize));

    for layer in 0..radius {
        scratch.round_invs[..n].fill(0);
        scratch.round_nh64[..n].fill(0);
        scratch.cands64.clear();

        for v in 0..n {
            if scratch.dead[v] {
                continue;
            }
            let start = scratch.adj_off[v] as usize;
            let end = scratch.adj_off[v + 1] as usize;
            if start == end {
                scratch.dead[v] = true;
                continue;
            }
            let edges = &scratch.adj[start..end];
            let mut nh = scratch.nh64[v];
            for &he in edges {
                nh |= (1u64 << he.eidx) | scratch.nh64[he.nbr as usize];
            }
            let s = hash_neighbors_algo(layer, scratch.invs[v], edges, &scratch.invs, &mut scratch.nbr_buf);
            scratch.round_invs[v] = s;
            scratch.round_nh64[v] = nh;
            scratch.cands64.push(Cand64 { s, v: v as u32, nh });
        }

        if scratch.cands64.is_empty() {
            break;
        }
        let is_last = layer + 1 == radius;
        scratch
            .cands64
            .sort_unstable_by(|a, b| a.s.cmp(&b.s).then_with(|| a.nh.cmp(&b.nh)).then_with(|| a.v.cmp(&b.v)));
        let mut n_inserted = 0u32;
        for c in &scratch.cands64 {
            if all_nh.insert(c.nh) {
                emitter.emit(c.s);
                n_inserted += 1;
            } else {
                scratch.dead[c.v as usize] = true;
            }
        }
        if !is_last {
            if let Some(ab) = emitter.check_early_abort(layer + 1, n_inserted) {
                return Some(ab);
            }
            if n_inserted == 0 {
                return None;
            }
            std::mem::swap(&mut scratch.invs, &mut scratch.round_invs);
            std::mem::swap(&mut scratch.nh64, &mut scratch.round_nh64);
        }
    }
    None
}

/// `64 < E <= 128` `u128` bond-mask circular rounds (`BACKEND_OPT` & `BACKEND_ALGO`).
fn morgan_rounds_u128<E: BitEmitter>(
    n: usize,
    radius: u32,
    use_opt: bool,
    scratch: &mut MorganScratch,
    emitter: &mut E,
) -> Option<MorganFilterOutcome> {
    scratch.dead.clear();
    scratch.dead.resize(n, false);
    scratch.nh128.clear();
    scratch.nh128.resize(n, 0);
    scratch.round_invs.resize(n, 0);
    scratch.round_nh128.resize(n, 0);

    if use_opt {
        scratch.seen128.clear();
    }
    let mut algo_seen: HashSet<u128> = if use_opt {
        HashSet::new()
    } else {
        HashSet::with_capacity(n.saturating_mul(radius as usize))
    };

    for layer in 0..radius {
        let is_last = layer + 1 == radius;
        scratch.cands128.clear();

        for v in 0..n {
            if scratch.dead[v] {
                if !is_last {
                    scratch.round_invs[v] = 0;
                    scratch.round_nh128[v] = 0;
                }
                continue;
            }
            let start = scratch.adj_off[v] as usize;
            let end = scratch.adj_off[v + 1] as usize;
            if start == end {
                scratch.dead[v] = true;
                if !is_last {
                    scratch.round_invs[v] = 0;
                    scratch.round_nh128[v] = 0;
                }
                continue;
            }
            let edges = &scratch.adj[start..end];
            let prev_nh = scratch.nh128[v];
            let mut nh = prev_nh;
            for &he in edges {
                nh |= (1u128 << he.eidx) | scratch.nh128[he.nbr as usize];
            }

            if use_opt && layer > 0 && nh == prev_nh {
                if is_last {
                    continue;
                }
                let s = hash_neighbors_opt(layer, scratch.invs[v], edges, &scratch.invs, &mut scratch.nbr_buf);
                scratch.round_invs[v] = s;
                scratch.round_nh128[v] = nh;
                scratch.dead[v] = true;
                continue;
            }

            let s = if use_opt {
                hash_neighbors_opt(layer, scratch.invs[v], edges, &scratch.invs, &mut scratch.nbr_buf)
            } else {
                hash_neighbors_algo(layer, scratch.invs[v], edges, &scratch.invs, &mut scratch.nbr_buf)
            };
            if !is_last {
                scratch.round_invs[v] = s;
                scratch.round_nh128[v] = nh;
            }
            scratch.cands128.push(Cand128 { s, v: v as u32, nh });
        }

        if scratch.cands128.is_empty() {
            return None;
        }
        if scratch.cands128.len() > 1 {
            scratch
                .cands128
                .sort_unstable_by(|a, b| a.s.cmp(&b.s).then_with(|| a.nh.cmp(&b.nh)).then_with(|| a.v.cmp(&b.v)));
        }
        let mut n_inserted = 0u32;
        for c in &scratch.cands128 {
            let inserted = if use_opt {
                scratch.seen128.insert(c.nh)
            } else {
                algo_seen.insert(c.nh)
            };
            if inserted {
                emitter.emit(c.s);
                n_inserted += 1;
            } else if !is_last {
                scratch.dead[c.v as usize] = true;
            }
        }
        if !is_last {
            if let Some(ab) = emitter.check_early_abort(layer + 1, n_inserted) {
                return Some(ab);
            }
            if n_inserted == 0 {
                return None;
            }
            std::mem::swap(&mut scratch.invs, &mut scratch.round_invs);
            std::mem::swap(&mut scratch.nh128, &mut scratch.round_nh128);
        }
    }
    None
}

/// General `E > 128` multi-word flat bitmask circular rounds (macrocycles & large polymers).
fn morgan_rounds_wide<E: BitEmitter>(
    n: usize,
    max_eidx_plus_one: usize,
    radius: u32,
    use_opt: bool,
    scratch: &mut MorganScratch,
    emitter: &mut E,
) -> Option<MorganFilterOutcome> {
    let bw = (max_eidx_plus_one + 63) / 64;
    let total_words = n * bw;

    scratch.dead.clear();
    scratch.dead.resize(n, false);
    scratch.nh_wide.clear();
    scratch.nh_wide.resize(total_words, 0);
    scratch.round_nh_wide.clear();
    scratch.round_nh_wide.resize(total_words, 0);
    scratch.round_invs.resize(n, 0);

    let mut all_nh: HashSet<Vec<u64>> = HashSet::with_capacity(n.saturating_mul(radius as usize));

    for layer in 0..radius {
        let is_last = layer + 1 == radius;
        scratch.round_invs[..n].fill(0);
        scratch.round_nh_wide[..total_words].fill(0);
        scratch.cands_wide.clear();

        for v in 0..n {
            if scratch.dead[v] {
                continue;
            }
            let start = scratch.adj_off[v] as usize;
            let end = scratch.adj_off[v + 1] as usize;
            if start == end {
                scratch.dead[v] = true;
                continue;
            }
            let edges = &scratch.adj[start..end];
            let v_off = v * bw;
            let dst = &mut scratch.round_nh_wide[v_off..v_off + bw];
            dst.copy_from_slice(&scratch.nh_wide[v_off..v_off + bw]);
            for &he in edges {
                let ei = he.eidx as usize;
                dst[ei >> 6] |= 1u64 << (ei & 63);
                let u_off = (he.nbr as usize) * bw;
                let src = &scratch.nh_wide[u_off..u_off + bw];
                for k in 0..bw {
                    dst[k] |= src[k];
                }
            }

            let s = if use_opt {
                hash_neighbors_opt(layer, scratch.invs[v], edges, &scratch.invs, &mut scratch.nbr_buf)
            } else {
                hash_neighbors_algo(layer, scratch.invs[v], edges, &scratch.invs, &mut scratch.nbr_buf)
            };
            scratch.round_invs[v] = s;
            scratch.cands_wide.push(CandWide { s, v: v as u32 });
        }

        if scratch.cands_wide.is_empty() {
            return None;
        }
        let round_nh = &scratch.round_nh_wide;
        scratch.cands_wide.sort_unstable_by(|a, b| {
            a.s.cmp(&b.s)
                .then_with(|| {
                    let ao = (a.v as usize) * bw;
                    let bo = (b.v as usize) * bw;
                    // Compare big-endian word order (matching integer order on u64/u128).
                    round_nh[ao..ao + bw]
                        .iter()
                        .rev()
                        .cmp(round_nh[bo..bo + bw].iter().rev())
                })
                .then_with(|| a.v.cmp(&b.v))
        });

        let mut n_inserted = 0u32;
        for c in &scratch.cands_wide {
            let vo = (c.v as usize) * bw;
            let key = scratch.round_nh_wide[vo..vo + bw].to_vec();
            if all_nh.insert(key) {
                emitter.emit(c.s);
                n_inserted += 1;
            } else if !is_last {
                scratch.dead[c.v as usize] = true;
            }
        }
        if !is_last {
            if let Some(ab) = emitter.check_early_abort(layer + 1, n_inserted) {
                return Some(ab);
            }
            if n_inserted == 0 {
                return None;
            }
            std::mem::swap(&mut scratch.invs, &mut scratch.round_invs);
            std::mem::swap(&mut scratch.nh_wide, &mut scratch.round_nh_wide);
        }
    }
    None
}

/// Core generic Morgan driver dispatching to the exact bitmask specialization (`E <= 64`,
/// `E <= 128`, `E > 128`) and emitting directly into `emitter`.
/// Returns `Some(early_abort)` if `emitter.check_early_abort` proved no reference can match,
/// or `None` once all `radius` rounds completed.
fn morgan_core_emit<E: BitEmitter>(
    mol: &ParsedMol,
    radius: u32,
    scratch: &mut MorganScratch,
    backend: u32,
    emitter: &mut E,
) -> Option<MorganFilterOutcome> {
    let n = mol.atoms.len();
    if n == 0 {
        return emitter.check_early_abort(0, 0);
    }

    // Fast O(V) path for bondless molecules (single atoms, disconnected ionic salts).
    if mol.bonds.is_empty() {
        for atom in &mol.atoms {
            emitter.emit(init_atom_invariant(atom, false));
        }
        return emitter.check_early_abort(0, 0);
    }

    let eff = resolve_backend(backend);
    let use_opt = eff == BACKEND_OPT;

    // Fast L1-stack path for `N <= 64 && E <= 64` (covers >99% of drug-like molecules).
    if use_opt && n <= 64 && mol.bonds.len() <= 64 {
        return morgan_small64_opt(mol, radius, scratch, emitter);
    }

    let valid_edges = scratch.build_csr(n, &mol.bonds);
    if valid_edges > 0 {
        compute_in_ring_from_csr(n, scratch, use_opt);
    }

    // Emit radius-0 initial connectivity invariants.
    scratch.invs.clear();
    scratch.invs.reserve(n);
    let mut n_alive_0 = 0u32;
    for (i, atom) in mol.atoms.iter().enumerate() {
        let inv = init_atom_invariant(atom, scratch.in_ring[i]);
        scratch.invs.push(inv);
        emitter.emit(inv);
        n_alive_0 += (scratch.adj_off[i + 1] > scratch.adj_off[i]) as u32;
    }

    if let Some(ab) = emitter.check_early_abort(0, if radius == 0 { 0 } else { n_alive_0 }) {
        return Some(ab);
    }
    if radius == 0 || valid_edges == 0 {
        return None;
    }

    // Note: `eidx` stored in `HalfEdge` is the index in `mol.bonds` (`0..mol.bonds.len()`).
    let max_e = mol.bonds.len();
    if max_e <= 64 {
        if use_opt {
            morgan_rounds_u64_opt(n, radius, scratch, emitter)
        } else {
            morgan_rounds_u64_algo(n, radius, scratch, emitter)
        }
    } else if max_e <= 128 {
        morgan_rounds_u128(n, radius, use_opt, scratch, emitter)
    } else {
        morgan_rounds_wide(n, max_e, radius, use_opt, scratch, emitter)
    }
}

// ============================================================================
// 7. Public Safe Rust APIs (Direct-to-Packed, Permuted Fusion, Graph & Batch)
// ============================================================================

/// Generate a packed RDKit Morgan fingerprint with Lean-4-verified progressive Union-Mask (`U_E`)
/// early abort at AtomCount, Round 0 (`PrunedR0`), and Round 1+ (`PrunedR1`), guaranteeing
/// zero false negatives across all references in `E` (`MorganProgressive.lean`).
///
/// When returning `MorganFilterOutcome::Complete(pop)`, `out_words[..filter.w]` contains the exact
/// full packed Morgan fingerprint with exact popcount `pop`. When returning any `Pruned*` variant,
/// the molecule is provably below threshold against every reference in `E` (`out_words` may hold a
/// partial prefix).
pub fn morgan_fp_or_early_reject(
    mol: &ParsedMol,
    filter: &UnionExclusionFilter,
    out_words: &mut [u64],
    scratch: &mut MorganScratch,
    backend: u32,
) -> MorganFilterOutcome {
    if filter.never_matches {
        return MorganFilterOutcome::PrunedAtomCount;
    }
    if filter.min_atoms > 0 && mol.atoms.len() < filter.min_atoms {
        return MorganFilterOutcome::PrunedAtomCount;
    }
    let n_bits = filter.n_bits;
    let w = filter.w;
    if n_bits == 0 {
        return if filter.always_matches {
            MorganFilterOutcome::Complete(0)
        } else {
            MorganFilterOutcome::PrunedAtomCount
        };
    }
    assert!(
        out_words.len() >= w,
        "out_words too small: len {} < required {}",
        out_words.len(),
        w
    );
    out_words[..w].fill(0);

    if mol.atoms.is_empty() {
        return if filter.always_matches {
            MorganFilterOutcome::Complete(0)
        } else {
            MorganFilterOutcome::PrunedAtomCount
        };
    }

    let eff = resolve_backend(backend);
    if eff == BACKEND_OPT {
        if n_bits.is_power_of_two() {
            let mut emitter = ProgressivePow2Emitter {
                words: &mut out_words[..w],
                filter,
                mask: n_bits - 1,
            };
            if let Some(ab) = morgan_core_emit(mol, filter.radius, scratch, eff, &mut emitter) {
                return ab;
            }
            let pop = popcount_packed(&out_words[..w], n_bits);
            MorganFilterOutcome::Complete(pop)
        } else {
            let mut emitter = ProgressiveGenEmitter {
                words: &mut out_words[..w],
                filter,
                n_bits,
            };
            if let Some(ab) = morgan_core_emit(mol, filter.radius, scratch, eff, &mut emitter) {
                return ab;
            }
            let pop = popcount_packed(&out_words[..w], n_bits);
            MorganFilterOutcome::Complete(pop)
        }
    } else {
        let mut emitter = ProgressiveAlgoEmitter {
            words: &mut out_words[..w],
            filter,
            n_bits,
        };
        if let Some(ab) = morgan_core_emit(mol, filter.radius, scratch, eff, &mut emitter) {
            return ab;
        }
        let pop = popcount_packed(&out_words[..w], n_bits);
        MorganFilterOutcome::Complete(pop)
    }
}

/// Generate an exact RDKit Morgan/ECFP circular bit-fingerprint from a parsed molecular graph,
/// writing directly into packed 64-bit little-endian words `out_words[0..words_for_bits(n_bits)]`.
///
/// Certified by `morgan_direct_pack_exact` and `morgan_fold_pow2_mask_exact`.
pub fn morgan_fp_into(
    mol: &ParsedMol,
    radius: u32,
    n_bits: u32,
    out_words: &mut [u64],
    scratch: &mut MorganScratch,
    backend: u32,
) {
    if n_bits == 0 {
        return;
    }
    let w = words_for_bits(n_bits);
    assert!(
        out_words.len() >= w,
        "out_words too small: len {} < required {}",
        out_words.len(),
        w
    );
    out_words[..w].fill(0);

    if mol.atoms.is_empty() {
        return;
    }

    if n_bits.is_power_of_two() {
        let mut emitter = PackedPow2Emitter {
            words: &mut out_words[..w],
            mask: n_bits - 1,
        };
        morgan_core_emit(mol, radius, scratch, backend, &mut emitter);
    } else {
        let mut emitter = PackedGenEmitter {
            words: &mut out_words[..w],
            n_bits,
        };
        morgan_core_emit(mol, radius, scratch, backend, &mut emitter);
    }
}

/// Generate an exact RDKit Morgan/ECFP fingerprint directly into `TanimotoIndex`'s
/// ascending-frequency bit-permuted layout (`out_perm` + optional sorted `out_ranks`),
/// eliminating intermediate unpacked/unpermuted buffers (`morgan_perm_fusion_exact`).
pub fn morgan_fp_permuted_into(
    mol: &ParsedMol,
    radius: u32,
    n_bits: u32,
    orig_to_perm: &[u32],
    out_perm: &mut [u64],
    out_ranks: Option<&mut Vec<u32>>,
    scratch: &mut MorganScratch,
    backend: u32,
) {
    let _ = morgan_fp_permuted_with_meta(
        mol,
        radius,
        n_bits,
        orig_to_perm,
        out_perm,
        out_ranks,
        scratch,
        backend,
    );
}

/// Internal helper that also returns `(popcount, fold_even, fold_odd, fold_slack)` computed on the fly.
fn morgan_fp_permuted_with_meta(
    mol: &ParsedMol,
    radius: u32,
    n_bits: u32,
    orig_to_perm: &[u32],
    out_perm: &mut [u64],
    mut out_ranks: Option<&mut Vec<u32>>,
    scratch: &mut MorganScratch,
    backend: u32,
) -> PermutedQueryMeta {
    if let Some(ranks) = out_ranks.as_deref_mut() {
        ranks.clear();
    }
    if n_bits == 0 {
        return PermutedQueryMeta::default();
    }
    let w = words_for_bits(n_bits);
    assert!(
        out_perm.len() >= w,
        "out_perm too small: len {} < required {}",
        out_perm.len(),
        w
    );
    assert!(
        orig_to_perm.len() >= n_bits as usize,
        "orig_to_perm too small: len {} < n_bits {}",
        orig_to_perm.len(),
        n_bits
    );
    out_perm[..w].fill(0);

    if mol.atoms.is_empty() {
        return PermutedQueryMeta::default();
    }

    let (popcount, fold_even, fold_odd) = if n_bits.is_power_of_two() {
        let mut emitter = PermutedPow2Emitter {
            orig_to_perm,
            out_perm: &mut out_perm[..w],
            out_ranks: out_ranks.as_deref_mut(),
            mask: n_bits - 1,
            popcount: 0,
            fold_even: 0,
            fold_odd: 0,
        };
        morgan_core_emit(mol, radius, scratch, backend, &mut emitter);
        (emitter.popcount, emitter.fold_even, emitter.fold_odd)
    } else {
        let mut emitter = PermutedGenEmitter {
            orig_to_perm,
            out_perm: &mut out_perm[..w],
            out_ranks: out_ranks.as_deref_mut(),
            n_bits,
            popcount: 0,
            fold_even: 0,
            fold_odd: 0,
        };
        morgan_core_emit(mol, radius, scratch, backend, &mut emitter);
        (emitter.popcount, emitter.fold_even, emitter.fold_odd)
    };

    if let Some(ranks) = out_ranks {
        ranks.sort_unstable();
    }
    let fold_pop = fold_even.count_ones() + fold_odd.count_ones();
    PermutedQueryMeta {
        popcount,
        fold_even,
        fold_odd,
        fold_slack: popcount.saturating_sub(fold_pop),
    }
}

/// Fused end-to-end SMILES -> permuted query fingerprint (`out_perm`, sorted `out_ranks`,
/// `Fold128` parity sketch, `popcount`) with zero intermediate allocations (`morgan_perm_fusion_exact`).
pub fn morgan_smiles_to_permuted_query(
    smiles: &[u8],
    radius: u32,
    n_bits: u32,
    orig_to_perm: &[u32],
    out_perm: &mut [u64],
    out_ranks: &mut Vec<u32>,
    mol_buf: &mut ParsedMol,
    smi_scratch: &mut SmilesScratch,
    morgan_scratch: &mut MorganScratch,
    backend: u32,
) -> (ParseStatus, PermutedQueryMeta) {
    let status = parse_smiles_into(smiles, mol_buf, smi_scratch);
    if status != ParseStatus::Ok {
        let w = words_for_bits(n_bits);
        if w > 0 && out_perm.len() >= w {
            out_perm[..w].fill(0);
        }
        out_ranks.clear();
        return (status, PermutedQueryMeta::default());
    }
    let meta = morgan_fp_permuted_with_meta(
        mol_buf,
        radius,
        n_bits,
        orig_to_perm,
        out_perm,
        Some(out_ranks),
        morgan_scratch,
        backend,
    );
    (ParseStatus::Ok, meta)
}

/// Generate an exact RDKit Morgan/ECFP fingerprint directly from raw atom/bond arrays
/// (e.g. `FastMol` or RDKit `Chem.Mol` fallback without re-parsing SMILES).
#[allow(clippy::too_many_arguments)]
pub fn morgan_from_graph_into(
    n_atoms: usize,
    atomic_nums: &[u16],
    total_degrees: &[u8],
    total_hs: &[u8],
    formal_charges: &[i8],
    delta_masses: &[i16],
    bond_u: &[u32],
    bond_v: &[u32],
    bond_types: &[u8],
    radius: u32,
    n_bits: u32,
    out_words: &mut [u64],
    scratch: &mut MorganScratch,
    backend: u32,
) {
    if n_bits == 0 {
        return;
    }
    let w = words_for_bits(n_bits);
    assert!(out_words.len() >= w);
    if n_atoms == 0 {
        out_words[..w].fill(0);
        return;
    }
    assert!(atomic_nums.len() >= n_atoms);
    assert!(total_degrees.len() >= n_atoms);
    assert!(total_hs.len() >= n_atoms);
    assert!(formal_charges.len() >= n_atoms);
    assert!(delta_masses.len() >= n_atoms);
    let n_bonds = bond_u.len().min(bond_v.len()).min(bond_types.len());

    // Populate a temporary `ParsedMol` moved out of `scratch` to avoid double-borrowing `scratch`.
    let mut mol = std::mem::replace(&mut scratch.graph_mol, ParsedMol::new());
    mol.clear();
    mol.atoms.reserve(n_atoms);
    for i in 0..n_atoms {
        mol.atoms.push(ParsedAtom {
            atomic_num: atomic_nums[i],
            total_degree: total_degrees[i],
            total_hs: total_hs[i],
            formal_charge: formal_charges[i],
            delta_mass: delta_masses[i],
            is_aromatic: false,
        });
    }
    mol.bonds.reserve(n_bonds);
    for i in 0..n_bonds {
        let u = bond_u[i] as usize;
        let v = bond_v[i] as usize;
        if u < n_atoms && v < n_atoms && u <= u16::MAX as usize && v <= u16::MAX as usize {
            mol.bonds.push(ParsedBond {
                u: u as u16,
                v: v as u16,
                bond_type: bond_types[i],
            });
        }
    }

    morgan_fp_into(&mol, radius, n_bits, out_words, scratch, backend);
    scratch.graph_mol = mol;
}

// ============================================================================
// 8. Fused Batch SMILES -> Packed Morgan FP Engine (Persistent Thread Pool)
// ============================================================================

struct ThreadLocalMorganState {
    mol: ParsedMol,
    smi_scratch: SmilesScratch,
    morgan_scratch: MorganScratch,
}

impl ThreadLocalMorganState {
    fn new() -> Self {
        ThreadLocalMorganState {
            mol: ParsedMol::new(),
            smi_scratch: SmilesScratch::new(),
            morgan_scratch: MorganScratch::new(),
        }
    }
}

thread_local! {
    static TLS_MORGAN: RefCell<ThreadLocalMorganState> =
        RefCell::new(ThreadLocalMorganState::new());
}

/// Process a contiguous chunk of `count` newline-delimited SMILES in `buf`.
/// Returns the number of molecules in the chunk with `status != ParseStatus::Ok`.
#[allow(clippy::too_many_arguments)]
fn process_smiles_chunk(
    buf: &[u8],
    count: usize,
    radius: u32,
    n_bits: u32,
    w: usize,
    out_fps: &mut [u64],
    out_status: &mut [u8],
    eff_backend: u32,
    state: &mut ThreadLocalMorganState,
) -> usize {
    let mut non_ok = 0usize;
    let mut pos = 0usize;

    for i in 0..count {
        let smi = if i + 1 < count {
            match buf[pos..].iter().position(|&b| b == b'\n') {
                Some(rel) => {
                    let s = &buf[pos..pos + rel];
                    pos += rel + 1;
                    s
                }
                None => {
                    // Remaining buffer belongs to this molecule; subsequent ones are missing -> Invalid.
                    let s = &buf[pos..];
                    let st = parse_smiles_into(s, &mut state.mol, &mut state.smi_scratch);
                    out_status[i] = st as u8;
                    if st == ParseStatus::Ok {
                        if w > 0 {
                            morgan_fp_into(
                                &state.mol,
                                radius,
                                n_bits,
                                &mut out_fps[i * w..(i + 1) * w],
                                &mut state.morgan_scratch,
                                eff_backend,
                            );
                        }
                    } else {
                        if w > 0 {
                            out_fps[i * w..(i + 1) * w].fill(0);
                        }
                        non_ok += 1;
                    }
                    for rem in (i + 1)..count {
                        out_status[rem] = ParseStatus::Invalid as u8;
                        if w > 0 {
                            out_fps[rem * w..(rem + 1) * w].fill(0);
                        }
                        non_ok += 1;
                    }
                    return non_ok;
                }
            }
        } else {
            &buf[pos..]
        };

        let st = parse_smiles_into(smi, &mut state.mol, &mut state.smi_scratch);
        out_status[i] = st as u8;
        if st == ParseStatus::Ok {
            if w > 0 {
                morgan_fp_into(
                    &state.mol,
                    radius,
                    n_bits,
                    &mut out_fps[i * w..(i + 1) * w],
                    &mut state.morgan_scratch,
                    eff_backend,
                );
            }
        } else {
            if w > 0 {
                out_fps[i * w..(i + 1) * w].fill(0);
            }
            non_ok += 1;
        }
    }

    non_ok
}

/// Partition `smiles_buf` (containing `n_mols` SMILES separated by `\n`) into chunks of up to
/// `chunk_size` molecules: `(mol_start, mol_end, byte_start, byte_end)`.
/// Returns `(chunks, present_mols)` where `present_mols <= n_mols` (any molecules `>= present_mols`
/// were missing due to fewer than `n_mols - 1` delimiters).
fn build_smiles_chunks(
    smiles_buf: &[u8],
    n_mols: usize,
    chunk_size: usize,
) -> (Vec<(usize, usize, usize, usize)>, usize) {
    let mut chunks = Vec::with_capacity((n_mols + chunk_size - 1) / chunk_size);
    if n_mols == 0 {
        return (chunks, 0);
    }
    if n_mols == 1 {
        chunks.push((0, 1, 0, smiles_buf.len()));
        return (chunks, 1);
    }

    let target_nls = n_mols - 1;
    let mut cur_mol = 0usize;
    let mut chunk_mol_start = 0usize;
    let mut chunk_byte_start = 0usize;
    let mut pos = 0usize;

    while cur_mol < target_nls {
        let Some(rel) = smiles_buf[pos..].iter().position(|&b| b == b'\n') else {
            break;
        };
        let nl = pos + rel;
        cur_mol += 1;
        if cur_mol - chunk_mol_start == chunk_size {
            chunks.push((chunk_mol_start, cur_mol, chunk_byte_start, nl));
            chunk_mol_start = cur_mol;
            chunk_byte_start = nl + 1;
        }
        pos = nl + 1;
    }

    let present_mols = cur_mol + 1;
    chunks.push((chunk_mol_start, present_mols, chunk_byte_start, smiles_buf.len()));
    (chunks, present_mols)
}

/// Batch-parse `n_mols` `\n`-delimited SMILES from `smiles_buf` and write packed `u64`
/// RDKit-exact Morgan fingerprints into `out_fps[n_mols * words_for_bits(n_bits)]` and
/// per-molecule status bytes (`ParseStatus as u8`) into `out_status[n_mols]`.
///
/// Returns the total count of molecules with `status != ParseStatus::Ok` (`NeedsFallback` or `Invalid`).
/// `BACKEND_ALGO` is strictly pure scalar single-threaded; `BACKEND_OPT` / `BACKEND_AUTO`
/// parallelizes across molecules using `crate::tanimoto_pool` when `threads != 1`.
#[allow(clippy::too_many_arguments)]
pub fn morgan_from_smiles_batch(
    smiles_buf: &[u8],
    n_mols: usize,
    radius: u32,
    n_bits: u32,
    out_fps: &mut [u64],
    out_status: &mut [u8],
    backend: u32,
    threads: u32,
) -> usize {
    if n_mols == 0 {
        return 0;
    }
    let w = words_for_bits(n_bits);
    assert!(out_status.len() >= n_mols);
    assert!(out_fps.len() >= n_mols.saturating_mul(w));

    let eff_backend = resolve_backend(backend);
    let eff_threads = resolve_threads(threads, eff_backend);

    if eff_threads <= 1 || n_mols < 64 {
        return TLS_MORGAN.with(|cell| {
            let mut state = cell.borrow_mut();
            process_smiles_chunk(
                smiles_buf,
                n_mols,
                radius,
                n_bits,
                w,
                out_fps,
                out_status,
                eff_backend,
                &mut state,
            )
        });
    }

    let chunk_size = (n_mols / (eff_threads * 4)).clamp(8, 64);
    let (chunks, present_mols) = build_smiles_chunks(smiles_buf, n_mols, chunk_size);

    let mut missing_non_ok = 0usize;
    if present_mols < n_mols {
        for i in present_mols..n_mols {
            out_status[i] = ParseStatus::Invalid as u8;
            if w > 0 {
                out_fps[i * w..(i + 1) * w].fill(0);
            }
            missing_non_ok += 1;
        }
    }

    let n_chunks = chunks.len();
    let next_chunk = AtomicUsize::new(0);
    let total_non_ok = AtomicUsize::new(missing_non_ok);
    let fp_ptr = SyncMutPtr(out_fps.as_mut_ptr());
    let st_ptr = SyncMutPtr(out_status.as_mut_ptr());
    let chunks_ref = &chunks;

    parallel_run(eff_threads.min(n_chunks), |_tid, _nt| {
        TLS_MORGAN.with(|cell| {
            let mut state = cell.borrow_mut();
            let mut local_non_ok = 0usize;
            loop {
                let c = next_chunk.fetch_add(1, AtomicOrdering::Relaxed);
                if c >= n_chunks {
                    break;
                }
                let (mol_start, mol_end, byte_start, byte_end) = chunks_ref[c];
                let count = mol_end - mol_start;
                // SAFETY: `chunks` partitions `[0..present_mols)` into strictly disjoint index ranges,
                // and each chunk is claimed by at most one thread via atomic `fetch_add`.
                let fp_slice = unsafe { fp_ptr.slice_mut(mol_start * w, count * w) };
                let st_slice = unsafe { st_ptr.slice_mut(mol_start, count) };
                local_non_ok += process_smiles_chunk(
                    &smiles_buf[byte_start..byte_end],
                    count,
                    radius,
                    n_bits,
                    w,
                    fp_slice,
                    st_slice,
                    eff_backend,
                    &mut state,
                );
            }
            if local_non_ok > 0 {
                total_non_ok.fetch_add(local_non_ok, AtomicOrdering::Relaxed);
            }
        });
    });

    total_non_ok.load(AtomicOrdering::Acquire)
}

// ============================================================================
// 9. C-ABI Foreign Function Interfaces (NULL-Safe, Zero Per-Molecule Overhead)
// ============================================================================

/// Batch C-ABI: parse `n_mols` `\n`-delimited UTF-8 SMILES in `data[0..data_len]` and write
/// packed `u64` Morgan fingerprints to `out_fps` and `ParseStatus` bytes to `out_status`.
/// Returns the number of molecules with `status != 0` (`NeedsFallback` or `Invalid`).
#[no_mangle]
pub unsafe extern "C" fn morgan_from_smiles_batch_c(
    data: *const u8,
    data_len: usize,
    n_mols: u32,
    radius: u32,
    n_bits: u32,
    out_fps: *mut u64,
    out_status: *mut u8,
    backend: u32,
    threads: u32,
) -> u32 {
    let n = n_mols as usize;
    if n == 0 {
        return 0;
    }
    let w = words_for_bits(n_bits);
    if out_status.is_null() || (w > 0 && out_fps.is_null()) {
        return n_mols;
    }
    let st_slice = slice::from_raw_parts_mut(out_status, n);
    let fp_slice = if w == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(out_fps, n * w)
    };
    if data.is_null() && data_len > 0 {
        st_slice.fill(ParseStatus::Invalid as u8);
        fp_slice.fill(0);
        return n_mols;
    }
    let smiles_buf = if data_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, data_len)
    };

    morgan_from_smiles_batch(
        smiles_buf,
        n,
        radius,
        n_bits,
        fp_slice,
        st_slice,
        backend,
        threads,
    ) as u32
}

/// Direct molecular graph C-ABI: compute an exact RDKit Morgan fingerprint from raw atom/bond
/// arrays without re-parsing SMILES (for `FastMol` or RDKit `Chem.Mol` fallback).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn morgan_from_graph_c(
    n_atoms: u32,
    atomic_nums: *const u16,
    total_degrees: *const u8,
    total_hs: *const u8,
    formal_charges: *const i8,
    delta_masses: *const i16,
    n_bonds: u32,
    bond_u: *const u32,
    bond_v: *const u32,
    bond_types: *const u8,
    radius: u32,
    n_bits: u32,
    out_fp: *mut u64,
    backend: u32,
) {
    if n_bits == 0 || out_fp.is_null() {
        return;
    }
    let w = words_for_bits(n_bits);
    let out_words = slice::from_raw_parts_mut(out_fp, w);
    let na = n_atoms as usize;
    if na == 0 {
        out_words.fill(0);
        return;
    }
    if atomic_nums.is_null()
        || total_degrees.is_null()
        || total_hs.is_null()
        || formal_charges.is_null()
        || delta_masses.is_null()
    {
        out_words.fill(0);
        return;
    }
    let nb = n_bonds as usize;
    if nb > 0 && (bond_u.is_null() || bond_v.is_null() || bond_types.is_null()) {
        out_words.fill(0);
        return;
    }

    let an = slice::from_raw_parts(atomic_nums, na);
    let td = slice::from_raw_parts(total_degrees, na);
    let th = slice::from_raw_parts(total_hs, na);
    let fc = slice::from_raw_parts(formal_charges, na);
    let dm = slice::from_raw_parts(delta_masses, na);

    let (bu, bv, bt): (&[u32], &[u32], &[u8]) = if nb == 0 {
        (&[], &[], &[])
    } else {
        (
            slice::from_raw_parts(bond_u, nb),
            slice::from_raw_parts(bond_v, nb),
            slice::from_raw_parts(bond_types, nb),
        )
    };

    TLS_MORGAN.with(|cell| {
        let mut state = cell.borrow_mut();
        morgan_from_graph_into(
            na,
            an,
            td,
            th,
            fc,
            dm,
            bu,
            bv,
            bt,
            radius,
            n_bits,
            out_words,
            &mut state.morgan_scratch,
            backend,
        );
    });
}

// ============================================================================
// 10. Comprehensive Unit Tests (Tarjan Rings, RDKit Parity, Iso-Invariance, Fusion)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tanimoto::{BACKEND_ALGO, BACKEND_AUTO};

    fn mk_atom(
        atomic_num: u16,
        total_degree: u8,
        total_hs: u8,
        formal_charge: i8,
        delta_mass: i16,
        is_aromatic: bool,
    ) -> ParsedAtom {
        ParsedAtom {
            atomic_num,
            total_degree,
            total_hs,
            formal_charge,
            delta_mass,
            is_aromatic,
        }
    }

    fn mk_bond(u: u16, v: u16, bond_type: u8) -> ParsedBond {
        ParsedBond { u, v, bond_type }
    }

    fn on_bits(words: &[u64]) -> Vec<usize> {
        let mut bits = Vec::new();
        for (wi, &word) in words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                bits.push(wi * 64 + tz);
                w &= w - 1;
            }
        }
        bits
    }

    fn assert_rdkit_fp(mol: &ParsedMol, radius: u32, n_bits: u32, expected_bits: &[usize]) {
        let w = words_for_bits(n_bits);
        let mut scratch = MorganScratch::new();
        for &backend in &[BACKEND_ALGO, BACKEND_OPT, BACKEND_AUTO] {
            let mut out = vec![0xdead_beef_u64; w];
            morgan_fp_into(mol, radius, n_bits, &mut out, &mut scratch, backend);
            assert_eq!(
                on_bits(&out),
                expected_bits,
                "mismatch for radius={radius}, n_bits={n_bits}, backend={backend}"
            );
        }
    }

    fn permute_mol(mol: &ParsedMol, perm: &[usize], edge_order: &[usize], flip_mask: u64) -> ParsedMol {
        let n = mol.atoms.len();
        let mut inv_perm = vec![0usize; n];
        for (new_idx, &old_idx) in perm.iter().enumerate() {
            inv_perm[old_idx] = new_idx;
        }
        let atoms: Vec<ParsedAtom> = perm.iter().map(|&old| mol.atoms[old]).collect();
        let mut bonds = Vec::with_capacity(mol.bonds.len());
        for (k, &ei) in edge_order.iter().enumerate() {
            let b = mol.bonds[ei];
            let u = inv_perm[b.u as usize] as u16;
            let v = inv_perm[b.v as usize] as u16;
            let flip = ((flip_mask >> (k & 63)) & 1) == 1;
            bonds.push(if flip {
                mk_bond(v, u, b.bond_type)
            } else {
                mk_bond(u, v, b.bond_type)
            });
        }
        ParsedMol { atoms, bonds }
    }

    // ---- Tarjan Non-Bridge Ring Detection Tests (`MorganRing.lean`) ----

    #[test]
    fn test_tarjan_trees_and_chains() {
        let mut scratch = MorganScratch::new();
        let mut ring = Vec::new();

        // Empty graph
        compute_in_ring(0, &[], &mut ring, &mut scratch);
        assert!(ring.is_empty());

        // Single atom & isolated atoms
        compute_in_ring(3, &[], &mut ring, &mut scratch);
        assert_eq!(ring, vec![false, false, false]);

        // Linear chain 0-1-2-3-4
        let chain = vec![mk_bond(0, 1, 1), mk_bond(1, 2, 1), mk_bond(2, 3, 1), mk_bond(3, 4, 1)];
        compute_in_ring(5, &chain, &mut ring, &mut scratch);
        assert_eq!(ring, vec![false; 5]);

        // Branched tree (neopentane-like star + tail)
        let tree = vec![
            mk_bond(0, 1, 1),
            mk_bond(0, 2, 1),
            mk_bond(0, 3, 1),
            mk_bond(0, 4, 1),
            mk_bond(4, 5, 1),
            mk_bond(5, 6, 1),
        ];
        compute_in_ring(7, &tree, &mut ring, &mut scratch);
        assert_eq!(ring, vec![false; 7]);
    }

    #[test]
    fn test_tarjan_biphenyl_diphenylmethane_spiro_fused_bridged() {
        let mut scratch = MorganScratch::new();
        let mut ring = Vec::new();

        // 1. Biphenyl: two 6-rings joined by a single bridge (all 12 atoms in ring)
        let mut biphenyl = Vec::new();
        for i in 0..6u16 {
            biphenyl.push(mk_bond(i, (i + 1) % 6, 12));
            biphenyl.push(mk_bond(6 + i, 6 + (i + 1) % 6, 12));
        }
        biphenyl.push(mk_bond(0, 6, 1));
        compute_in_ring(12, &biphenyl, &mut ring, &mut scratch);
        assert_eq!(ring, vec![true; 12]);

        // 2. Diphenylmethane: two 6-rings joined by -CH2- (atom 6 is degree-2 bridge linker -> NOT in ring!)
        let mut dpm = Vec::new();
        for i in 0..6u16 {
            dpm.push(mk_bond(i, (i + 1) % 6, 12));
            dpm.push(mk_bond(7 + i, 7 + (i + 1) % 6, 12));
        }
        dpm.push(mk_bond(5, 6, 1));
        dpm.push(mk_bond(6, 7, 1));
        compute_in_ring(13, &dpm, &mut ring, &mut scratch);
        let mut expected = vec![true; 13];
        expected[6] = false;
        assert_eq!(ring, expected);

        // 3. Two rings joined by 2-atom linker Ring1 - A - B - Ring2 (A and B NOT in ring!)
        let mut two_link = vec![
            mk_bond(0, 1, 1),
            mk_bond(1, 2, 1),
            mk_bond(2, 0, 1),
            mk_bond(2, 3, 1),
            mk_bond(3, 4, 1),
            mk_bond(4, 5, 1),
            mk_bond(5, 6, 1),
            mk_bond(6, 7, 1),
            mk_bond(7, 5, 1),
        ];
        compute_in_ring(8, &two_link, &mut ring, &mut scratch);
        assert_eq!(ring, vec![true, true, true, false, false, true, true, true]);
        // Also test starting DFS on a leaf attached to the linker
        two_link.push(mk_bond(3, 8, 1));
        compute_in_ring(9, &two_link, &mut ring, &mut scratch);
        assert_eq!(ring, vec![true, true, true, false, false, true, true, true, false]);

        // 4. Spiro[4.4]nonane (atom 0 shared by two 5-rings)
        let spiro = vec![
            mk_bond(0, 1, 1),
            mk_bond(1, 2, 1),
            mk_bond(2, 3, 1),
            mk_bond(3, 4, 1),
            mk_bond(4, 0, 1),
            mk_bond(0, 5, 1),
            mk_bond(5, 6, 1),
            mk_bond(6, 7, 1),
            mk_bond(7, 8, 1),
            mk_bond(8, 0, 1),
        ];
        compute_in_ring(9, &spiro, &mut ring, &mut scratch);
        assert_eq!(ring, vec![true; 9]);

        // 5. Fused naphthalene (10 atoms, 11 bonds) + exocyclic methyl tail
        let naphth = vec![
            mk_bond(0, 1, 12),
            mk_bond(1, 2, 12),
            mk_bond(2, 3, 12),
            mk_bond(3, 4, 12),
            mk_bond(4, 5, 12),
            mk_bond(5, 0, 12),
            mk_bond(3, 6, 12),
            mk_bond(6, 7, 12),
            mk_bond(7, 8, 12),
            mk_bond(8, 9, 12),
            mk_bond(9, 4, 12),
            mk_bond(0, 10, 1),
            mk_bond(10, 11, 1),
        ];
        compute_in_ring(12, &naphth, &mut ring, &mut scratch);
        assert_eq!(
            ring,
            vec![true, true, true, true, true, true, true, true, true, true, false, false]
        );

        // 6. Bridged bicyclic (norbornane: 7 atoms, 8 bonds)
        let norbornane = vec![
            mk_bond(0, 1, 1),
            mk_bond(1, 2, 1),
            mk_bond(2, 3, 1),
            mk_bond(3, 4, 1),
            mk_bond(4, 5, 1),
            mk_bond(5, 0, 1),
            mk_bond(0, 6, 1),
            mk_bond(3, 6, 1),
        ];
        compute_in_ring(7, &norbornane, &mut ring, &mut scratch);
        assert_eq!(ring, vec![true; 7]);

        // 7. Parallel multi-edges (defensive edge-index parent tracking)
        let parallel = vec![mk_bond(0, 1, 1), mk_bond(0, 1, 1), mk_bond(1, 2, 1)];
        compute_in_ring(3, &parallel, &mut ring, &mut scratch);
        assert_eq!(ring, vec![true, true, false]);
    }

    // ---- Exact RDKit 2026.09.3 Reference Vector Tests ----

    #[test]
    fn test_rdkit_exact_reference_vectors() {
        // Empty molecule
        let empty = ParsedMol::new();
        assert_rdkit_fp(&empty, 2, 2048, &[]);

        // Methane: C
        let methane = ParsedMol {
            atoms: vec![mk_atom(6, 4, 4, 0, 0, false)],
            bonds: vec![],
        };
        assert_rdkit_fp(&methane, 0, 2048, &[1264]);
        assert_rdkit_fp(&methane, 1, 2048, &[1264]);
        assert_rdkit_fp(&methane, 2, 2048, &[1264]);

        // Methanol: CO (tests asymmetric 2-atom bond-set tie-breaking!)
        let methanol = ParsedMol {
            atoms: vec![mk_atom(6, 4, 3, 0, 0, false), mk_atom(8, 2, 1, 0, 0, false)],
            bonds: vec![mk_bond(0, 1, 1)],
        };
        assert_rdkit_fp(&methanol, 0, 2048, &[807, 1057]);
        assert_rdkit_fp(&methanol, 1, 2048, &[807, 1057, 1155]);
        assert_rdkit_fp(&methanol, 2, 2048, &[807, 1057, 1155]);

        // Ethanol: CCO across radii 0..=3 and fpSizes 512, 1000 (non-pow2!), 1024, 2048
        let ethanol = ParsedMol {
            atoms: vec![
                mk_atom(6, 4, 3, 0, 0, false),
                mk_atom(6, 4, 2, 0, 0, false),
                mk_atom(8, 2, 1, 0, 0, false),
            ],
            bonds: vec![mk_bond(0, 1, 1), mk_bond(1, 2, 1)],
        };
        assert_rdkit_fp(&ethanol, 0, 512, &[33, 80, 295]);
        assert_rdkit_fp(&ethanol, 0, 1000, &[272, 311, 737]);
        assert_rdkit_fp(&ethanol, 0, 1024, &[33, 80, 807]);
        assert_rdkit_fp(&ethanol, 0, 2048, &[80, 807, 1057]);
        for r in 1..=3 {
            assert_rdkit_fp(&ethanol, r, 512, &[33, 80, 222, 294, 295, 386]);
            assert_rdkit_fp(&ethanol, r, 1000, &[272, 311, 386, 614, 686, 737]);
            assert_rdkit_fp(&ethanol, r, 1024, &[33, 80, 222, 294, 386, 807]);
            assert_rdkit_fp(&ethanol, r, 2048, &[80, 222, 294, 807, 1057, 1410]);
        }

        // Benzene: c1ccccc1
        let benzene = ParsedMol {
            atoms: vec![mk_atom(6, 3, 1, 0, 0, true); 6],
            bonds: vec![
                mk_bond(0, 1, 12),
                mk_bond(1, 2, 12),
                mk_bond(2, 3, 12),
                mk_bond(3, 4, 12),
                mk_bond(4, 5, 12),
                mk_bond(5, 0, 12),
            ],
        };
        assert_rdkit_fp(&benzene, 0, 2048, &[1873]);
        assert_rdkit_fp(&benzene, 1, 2048, &[1088, 1873]);
        assert_rdkit_fp(&benzene, 2, 2048, &[389, 1088, 1873]);
        assert_rdkit_fp(&benzene, 3, 2048, &[389, 1088, 1232, 1873]);

        // Aspirin: CC(=O)Oc1ccccc1C(=O)O across radii 0..=4
        let aspirin = ParsedMol {
            atoms: vec![
                mk_atom(6, 4, 3, 0, 0, false),
                mk_atom(6, 3, 0, 0, 0, false),
                mk_atom(8, 1, 0, 0, 0, false),
                mk_atom(8, 2, 0, 0, 0, false),
                mk_atom(6, 3, 0, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 0, 0, 0, true),
                mk_atom(6, 3, 0, 0, 0, false),
                mk_atom(8, 1, 0, 0, 0, false),
                mk_atom(8, 2, 1, 0, 0, false),
            ],
            bonds: vec![
                mk_bond(0, 1, 1),
                mk_bond(1, 2, 2),
                mk_bond(1, 3, 1),
                mk_bond(3, 4, 1),
                mk_bond(4, 5, 12),
                mk_bond(5, 6, 12),
                mk_bond(6, 7, 12),
                mk_bond(7, 8, 12),
                mk_bond(8, 9, 12),
                mk_bond(9, 10, 1),
                mk_bond(10, 11, 2),
                mk_bond(10, 12, 1),
                mk_bond(9, 4, 12),
            ],
        };
        assert_rdkit_fp(&aspirin, 0, 2048, &[650, 695, 807, 1057, 1380, 1873]);
        assert_rdkit_fp(
            &aspirin,
            1,
            2048,
            &[389, 456, 650, 695, 807, 1017, 1035, 1057, 1088, 1380, 1729, 1750, 1873, 1917, 1970, 1991],
        );
        assert_rdkit_fp(
            &aspirin,
            2,
            2048,
            &[
                389, 456, 650, 695, 807, 909, 1017, 1035, 1047, 1057, 1088, 1199, 1380, 1410,
                1447, 1468, 1616, 1729, 1750, 1775, 1873, 1917, 1970, 1991,
            ],
        );
        assert_rdkit_fp(
            &aspirin,
            3,
            2048,
            &[
                389, 456, 541, 589, 650, 695, 740, 807, 909, 1017, 1027, 1035, 1047, 1057, 1088,
                1106, 1199, 1380, 1410, 1447, 1467, 1468, 1616, 1729, 1750, 1775, 1865, 1873,
                1917, 1970, 1991,
            ],
        );
        assert_rdkit_fp(
            &aspirin,
            4,
            2048,
            &[
                389, 456, 541, 589, 650, 695, 740, 807, 909, 1017, 1027, 1035, 1047, 1057, 1088,
                1106, 1199, 1380, 1410, 1447, 1467, 1468, 1616, 1729, 1750, 1775, 1865, 1873,
                1917, 1970, 1991,
            ],
        );

        // Diphenylmethane: c1ccccc1Cc2ccccc2 (bridge linker C is NOT in ring)
        let dpm = ParsedMol {
            atoms: vec![
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 0, 0, 0, true),
                mk_atom(6, 4, 2, 0, 0, false),
                mk_atom(6, 3, 0, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
            ],
            bonds: vec![
                mk_bond(0, 1, 12),
                mk_bond(1, 2, 12),
                mk_bond(2, 3, 12),
                mk_bond(3, 4, 12),
                mk_bond(4, 5, 12),
                mk_bond(5, 6, 1),
                mk_bond(6, 7, 1),
                mk_bond(7, 8, 12),
                mk_bond(8, 9, 12),
                mk_bond(9, 10, 12),
                mk_bond(10, 11, 12),
                mk_bond(11, 12, 12),
                mk_bond(5, 0, 12),
                mk_bond(12, 7, 12),
            ],
        };
        assert_rdkit_fp(
            &dpm,
            2,
            2048,
            &[80, 389, 1063, 1066, 1088, 1199, 1380, 1430, 1750, 1754, 1843, 1873],
        );

        // Isotopes & explicit deuterium: [2H]C and [14C]O
        let deut_methane = ParsedMol {
            atoms: vec![mk_atom(1, 1, 0, 0, 1, false), mk_atom(6, 4, 4, 0, 0, false)],
            bonds: vec![mk_bond(0, 1, 1)],
        };
        assert_rdkit_fp(&deut_methane, 0, 2048, &[1264, 1643]);
        assert_rdkit_fp(&deut_methane, 1, 2048, &[1250, 1264, 1643]);
        assert_rdkit_fp(&deut_methane, 2, 2048, &[1250, 1264, 1643]);

        let c14_o = ParsedMol {
            atoms: vec![mk_atom(6, 1, 0, 0, 1, false), mk_atom(8, 2, 1, 0, 0, false)],
            bonds: vec![mk_bond(0, 1, 1)],
        };
        assert_rdkit_fp(&c14_o, 2, 2048, &[794, 807, 1036]);

        // Disconnected salt: CCO.[Na+].[Cl-]
        let salt = ParsedMol {
            atoms: vec![
                mk_atom(6, 4, 3, 0, 0, false),
                mk_atom(6, 4, 2, 0, 0, false),
                mk_atom(8, 2, 1, 0, 0, false),
                mk_atom(11, 0, 0, 1, 0, false),
                mk_atom(17, 0, 0, -1, 0, false),
            ],
            bonds: vec![mk_bond(0, 1, 1), mk_bond(1, 2, 1)],
        };
        assert_rdkit_fp(&salt, 2, 2048, &[80, 222, 294, 807, 1057, 1213, 1410, 1866]);

        // Dead-atom zeroing stress test at r=2..5: C12C3C1C23CCCCCC
        let tetra_hexyl = ParsedMol {
            atoms: vec![
                mk_atom(6, 4, 1, 0, 0, false),
                mk_atom(6, 4, 1, 0, 0, false),
                mk_atom(6, 4, 1, 0, 0, false),
                mk_atom(6, 4, 0, 0, 0, false),
                mk_atom(6, 4, 2, 0, 0, false),
                mk_atom(6, 4, 2, 0, 0, false),
                mk_atom(6, 4, 2, 0, 0, false),
                mk_atom(6, 4, 2, 0, 0, false),
                mk_atom(6, 4, 2, 0, 0, false),
                mk_atom(6, 4, 3, 0, 0, false),
            ],
            bonds: vec![
                mk_bond(0, 1, 1),
                mk_bond(1, 2, 1),
                mk_bond(2, 3, 1),
                mk_bond(3, 4, 1),
                mk_bond(4, 5, 1),
                mk_bond(5, 6, 1),
                mk_bond(6, 7, 1),
                mk_bond(7, 8, 1),
                mk_bond(8, 9, 1),
                mk_bond(2, 0, 1),
                mk_bond(3, 0, 1),
                mk_bond(3, 1, 1),
            ],
        };
        assert_rdkit_fp(
            &tetra_hexyl,
            2,
            2048,
            &[80, 294, 411, 484, 591, 794, 795, 880, 1009, 1019, 1057, 1060, 1068, 1143, 1444, 1765, 1911],
        );
        assert_rdkit_fp(
            &tetra_hexyl,
            3,
            2048,
            &[
                80, 294, 411, 484, 591, 636, 794, 795, 880, 1009, 1019, 1057, 1060, 1068, 1143,
                1444, 1488, 1746, 1765, 1911, 1930, 1985,
            ],
        );
        assert_rdkit_fp(
            &tetra_hexyl,
            4,
            2048,
            &[
                80, 134, 230, 294, 411, 484, 591, 636, 794, 795, 880, 1009, 1019, 1057, 1060,
                1068, 1143, 1444, 1488, 1746, 1765, 1778, 1911, 1930, 1985,
            ],
        );
        assert_rdkit_fp(
            &tetra_hexyl,
            5,
            2048,
            &[
                80, 134, 230, 294, 411, 484, 591, 636, 794, 795, 880, 1009, 1019, 1057, 1060,
                1068, 1143, 1444, 1488, 1746, 1765, 1778, 1911, 1930, 1985,
            ],
        );
    }

    #[test]
    fn test_macrocycles_u128_and_wide_paths() {
        // Test exact boundary sizes:
        // - N=64, E=64 (stack small64 upper boundary)
        // - N=70, E=60 (N > 64 && E <= 64 heap u64 tournament path)
        // - E=65 & E=128 (u128 path)
        // - E=130 (multi-word Vec<u64> path)
        for &n_ring in &[64usize, 65usize, 128usize, 130usize] {
            let mut atoms = vec![mk_atom(6, 4, 2, 0, 0, false); n_ring - 1];
            atoms.push(mk_atom(8, 2, 0, 0, 0, false));
            let mut bonds = Vec::with_capacity(n_ring);
            for i in 0..n_ring {
                bonds.push(mk_bond(i as u16, ((i + 1) % n_ring) as u16, 1));
            }
            let mol = ParsedMol { atoms, bonds };
            assert_rdkit_fp(&mol, 2, 2048, &[2, 523, 656, 926, 950, 1028, 1249, 1405, 1564]);
            assert_rdkit_fp(
                &mol,
                3,
                2048,
                &[2, 471, 523, 631, 656, 747, 926, 950, 1028, 1249, 1405, 1564, 1584],
            );
        }

        // N = 70 (> 64), E = 60 (<= 64): macrocycle of 60 atoms + 10 isolated [Na+] ions
        let mut atoms = vec![mk_atom(6, 4, 2, 0, 0, false); 59];
        atoms.push(mk_atom(8, 2, 0, 0, 0, false));
        for _ in 0..10 {
            atoms.push(mk_atom(11, 0, 0, 1, 0, false));
        }
        let mut bonds = Vec::with_capacity(60);
        for i in 0..60usize {
            bonds.push(mk_bond(i as u16, ((i + 1) % 60) as u16, 1));
        }
        let salt_macro = ParsedMol { atoms, bonds };
        assert_rdkit_fp(
            &salt_macro,
            2,
            2048,
            &[2, 523, 656, 926, 950, 1028, 1213, 1249, 1405, 1564],
        );
        assert_rdkit_fp(
            &salt_macro,
            3,
            2048,
            &[2, 471, 523, 631, 656, 747, 926, 950, 1028, 1213, 1249, 1405, 1564, 1584],
        );
    }

    #[test]
    fn test_fast_u64_set_growth_and_wraparound() {
        let mut set = FastU64Set::new(16);
        set.stamp = u32::MAX - 2; // Force wraparound path
        let mut base = set.begin_mol();
        set.ensure_room(100, &mut base);
        let cur = base;
        for i in 0..100u64 {
            match set.probe_round(i + 1, (1000 - i) as u32, i as u32, base, cur) {
                TournamentOutcome::Novel(_) => {}
                _ => panic!("expected Novel for distinct keys"),
            }
        }
        // Same-round tournament tie-break: smaller s replaces winner
        match set.probe_round(1, 50, 200, base, cur) {
            TournamentOutcome::SameRoundReplaced(old_v) => assert_eq!(old_v, 0),
            _ => panic!("expected SameRoundReplaced"),
        }
        // Larger s loses
        match set.probe_round(1, 60, 201, base, cur) {
            TournamentOutcome::SameRoundLost => {}
            _ => panic!("expected SameRoundLost"),
        }
        // Next round: key=1 is now EarlierRound
        let cur2 = set.advance_round(&mut base);
        match set.probe_round(1, 1, 202, base, cur2) {
            TournamentOutcome::EarlierRound => {}
            _ => panic!("expected EarlierRound"),
        }
    }

    #[test]
    fn test_smiles_to_permuted_query_fusion() {
        let m = 2048usize;
        let w = words_for_bits(m as u32);
        let orig_to_perm: Vec<u32> = (0..m).map(|i| ((i * 37 + 13) % m) as u32).collect();
        let mut out_perm = vec![0u64; w];
        let mut out_ranks = Vec::new();
        let mut mol_buf = ParsedMol::new();
        let mut smi_scratch = SmilesScratch::new();
        let mut morgan_scratch = MorganScratch::new();

        let (st, meta) = morgan_smiles_to_permuted_query(
            b"CCO",
            2,
            m as u32,
            &orig_to_perm,
            &mut out_perm,
            &mut out_ranks,
            &mut mol_buf,
            &mut smi_scratch,
            &mut morgan_scratch,
            BACKEND_OPT,
        );
        if st == ParseStatus::Ok {
            let mut raw = vec![0u64; w];
            morgan_fp_into(&mol_buf, 2, m as u32, &mut raw, &mut morgan_scratch, BACKEND_ALGO);
            let mut exp_ranks: Vec<u32> = on_bits(&raw).into_iter().map(|b| orig_to_perm[b]).collect();
            exp_ranks.sort_unstable();
            assert_eq!(out_ranks, exp_ranks);
            assert_eq!(meta.popcount as usize, exp_ranks.len());
            assert_eq!(
                meta.fold_even.count_ones() + meta.fold_odd.count_ones() + meta.fold_slack,
                meta.popcount
            );
        }
    }

    #[test]
    fn test_graph_isomorphism_invariance() {
        // Aspirin under 32 deterministic pseudo-random atom permutations, edge reorderings, and bond flips
        let aspirin = ParsedMol {
            atoms: vec![
                mk_atom(6, 4, 3, 0, 0, false),
                mk_atom(6, 3, 0, 0, 0, false),
                mk_atom(8, 1, 0, 0, 0, false),
                mk_atom(8, 2, 0, 0, 0, false),
                mk_atom(6, 3, 0, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 1, 0, 0, true),
                mk_atom(6, 3, 0, 0, 0, true),
                mk_atom(6, 3, 0, 0, 0, false),
                mk_atom(8, 1, 0, 0, 0, false),
                mk_atom(8, 2, 1, 0, 0, false),
            ],
            bonds: vec![
                mk_bond(0, 1, 1),
                mk_bond(1, 2, 2),
                mk_bond(1, 3, 1),
                mk_bond(3, 4, 1),
                mk_bond(4, 5, 12),
                mk_bond(5, 6, 12),
                mk_bond(6, 7, 12),
                mk_bond(7, 8, 12),
                mk_bond(8, 9, 12),
                mk_bond(9, 10, 1),
                mk_bond(10, 11, 2),
                mk_bond(10, 12, 1),
                mk_bond(9, 4, 12),
            ],
        };

        let mut scratch = MorganScratch::new();
        let w = words_for_bits(2048);
        let mut ref_fp = vec![0u64; w];
        morgan_fp_into(&aspirin, 3, 2048, &mut ref_fp, &mut scratch, BACKEND_ALGO);

        let mut rng = 0x1234_5678_9abc_def0_u64;
        let next_u64 = |st: &mut u64| {
            *st ^= *st << 13;
            *st ^= *st >> 7;
            *st ^= *st << 17;
            *st
        };

        for _ in 0..32 {
            let mut perm: Vec<usize> = (0..aspirin.atoms.len()).collect();
            for i in (1..perm.len()).rev() {
                let j = (next_u64(&mut rng) as usize) % (i + 1);
                perm.swap(i, j);
            }
            let mut eord: Vec<usize> = (0..aspirin.bonds.len()).collect();
            for i in (1..eord.len()).rev() {
                let j = (next_u64(&mut rng) as usize) % (i + 1);
                eord.swap(i, j);
            }
            let flips = next_u64(&mut rng);
            let iso = permute_mol(&aspirin, &perm, &eord, flips);

            let mut fp_algo = vec![0u64; w];
            let mut fp_opt = vec![0u64; w];
            morgan_fp_into(&iso, 3, 2048, &mut fp_algo, &mut scratch, BACKEND_ALGO);
            morgan_fp_into(&iso, 3, 2048, &mut fp_opt, &mut scratch, BACKEND_OPT);
            assert_eq!(fp_algo, ref_fp);
            assert_eq!(fp_opt, ref_fp);
        }
    }

    #[test]
    fn test_permuted_query_fusion_and_fold128() {
        let mol = ParsedMol {
            atoms: vec![
                mk_atom(6, 4, 3, 0, 0, false),
                mk_atom(6, 4, 2, 0, 0, false),
                mk_atom(8, 2, 1, 0, 0, false),
            ],
            bonds: vec![mk_bond(0, 1, 1), mk_bond(1, 2, 1)],
        };

        for &n_bits in &[1000u32, 2048u32] {
            let m = n_bits as usize;
            let w = words_for_bits(n_bits);
            // Deterministic bijective bit permutation: `rank = (orig * 37 + 13) % m` (gcd(37, 1000)=1, gcd(37, 2048)=1)
            let orig_to_perm: Vec<u32> = (0..m).map(|i| ((i * 37 + 13) % m) as u32).collect();

            let mut scratch = MorganScratch::new();
            let mut raw = vec![0u64; w];
            morgan_fp_into(&mol, 2, n_bits, &mut raw, &mut scratch, BACKEND_OPT);

            // Reference: unpack raw -> permute -> sort ranks -> Fold128
            let mut exp_perm = vec![0u64; w];
            let mut exp_ranks = Vec::new();
            for b in on_bits(&raw) {
                let r = orig_to_perm[b] as usize;
                exp_perm[r >> 6] |= 1u64 << (r & 63);
                exp_ranks.push(r as u32);
            }
            exp_ranks.sort_unstable();
            let mut exp_even = 0u64;
            let mut exp_odd = 0u64;
            for wi in 0..w {
                if wi % 2 == 0 {
                    exp_even |= exp_perm[wi];
                } else {
                    exp_odd |= exp_perm[wi];
                }
            }
            let exp_pop = exp_ranks.len() as u32;
            let exp_slack = exp_pop - (exp_even.count_ones() + exp_odd.count_ones());

            let mut got_perm = vec![0u64; w];
            let mut got_ranks = Vec::new();
            let meta = morgan_fp_permuted_with_meta(
                &mol,
                2,
                n_bits,
                &orig_to_perm,
                &mut got_perm,
                Some(&mut got_ranks),
                &mut scratch,
                BACKEND_OPT,
            );
            assert_eq!(got_perm, exp_perm);
            assert_eq!(got_ranks, exp_ranks);
            assert_eq!(meta.popcount, exp_pop);
            assert_eq!(meta.fold_even, exp_even);
            assert_eq!(meta.fold_odd, exp_odd);
            assert_eq!(meta.fold_slack, exp_slack);
        }
    }

    #[test]
    fn test_morgan_from_graph_c_and_null_guards() {
        let atomic_nums: [u16; 3] = [6, 6, 8];
        let total_degrees: [u8; 3] = [4, 4, 2];
        let total_hs: [u8; 3] = [3, 2, 1];
        let formal_charges: [i8; 3] = [0, 0, 0];
        let delta_masses: [i16; 3] = [0, 0, 0];
        let bond_u: [u32; 2] = [0, 1];
        let bond_v: [u32; 2] = [1, 2];
        let bond_types: [u8; 2] = [1, 1];

        let w = words_for_bits(2048);
        let mut out = vec![0u64; w];
        unsafe {
            morgan_from_graph_c(
                3,
                atomic_nums.as_ptr(),
                total_degrees.as_ptr(),
                total_hs.as_ptr(),
                formal_charges.as_ptr(),
                delta_masses.as_ptr(),
                2,
                bond_u.as_ptr(),
                bond_v.as_ptr(),
                bond_types.as_ptr(),
                2,
                2048,
                out.as_mut_ptr(),
                BACKEND_OPT,
            );
        }
        assert_eq!(on_bits(&out), vec![80, 222, 294, 807, 1057, 1410]);

        // NULL pointer / empty guards must not panic or UB
        let mut zero_out = vec![0x5555_u64; w];
        unsafe {
            morgan_from_graph_c(
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                2,
                2048,
                zero_out.as_mut_ptr(),
                BACKEND_OPT,
            );
            assert!(zero_out.iter().all(|&x| x == 0));

            let rc = morgan_from_smiles_batch_c(
                std::ptr::null(),
                0,
                0,
                2,
                2048,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                BACKEND_OPT,
                0,
            );
            assert_eq!(rc, 0);
        }
    }

    #[test]
    fn test_smiles_chunk_splitting() {
        let (chunks, present) = build_smiles_chunks(b"C\nCC\nCCC", 3, 2);
        assert_eq!(present, 3);
        assert_eq!(chunks, vec![(0, 2, 0, 4), (2, 3, 5, 8)]);

        let (chunks, present) = build_smiles_chunks(b"\n\n", 3, 2);
        assert_eq!(present, 3);
        assert_eq!(chunks, vec![(0, 2, 0, 1), (2, 3, 2, 2)]);

        let (chunks, present) = build_smiles_chunks(b"", 1, 8);
        assert_eq!(present, 1);
        assert_eq!(chunks, vec![(0, 1, 0, 0)]);

        let (chunks, present) = build_smiles_chunks(b"C\nCC", 5, 2);
        assert_eq!(present, 2);
        assert_eq!(chunks, vec![(0, 2, 0, 4)]);
    }

    #[test]
    fn test_smiles_batch_1t_and_mt_parity() {
        // Test full batch pipeline (including 1T vs MT parity across >= 128 molecules)
        let sample = ["C", "CO", "CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", ""];
        let mut all = Vec::with_capacity(200);
        for i in 0..200 {
            all.push(sample[i % sample.len()]);
        }
        let joined = all.join("\n");
        let w = words_for_bits(2048);

        let mut fps_algo = vec![0u64; all.len() * w];
        let mut st_algo = vec![255u8; all.len()];
        let n_non_ok_algo = morgan_from_smiles_batch(
            joined.as_bytes(),
            all.len(),
            2,
            2048,
            &mut fps_algo,
            &mut st_algo,
            BACKEND_ALGO,
            1,
        );

        let mut fps_opt_1t = vec![0u64; all.len() * w];
        let mut st_opt_1t = vec![255u8; all.len()];
        let n_non_ok_opt_1t = morgan_from_smiles_batch(
            joined.as_bytes(),
            all.len(),
            2,
            2048,
            &mut fps_opt_1t,
            &mut st_opt_1t,
            BACKEND_OPT,
            1,
        );

        let mut fps_opt_mt = vec![0u64; all.len() * w];
        let mut st_opt_mt = vec![255u8; all.len()];
        let n_non_ok_opt_mt = morgan_from_smiles_batch(
            joined.as_bytes(),
            all.len(),
            2,
            2048,
            &mut fps_opt_mt,
            &mut st_opt_mt,
            BACKEND_OPT,
            4,
        );

        assert_eq!(n_non_ok_algo, n_non_ok_opt_1t);
        assert_eq!(n_non_ok_algo, n_non_ok_opt_mt);
        assert_eq!(st_algo, st_opt_1t);
        assert_eq!(st_algo, st_opt_mt);
        assert_eq!(fps_algo, fps_opt_1t);
        assert_eq!(fps_algo, fps_opt_mt);
    }

    // ---- Wave 4: UnionExclusionFilter & Progressive Early-Abort Tests (`MorganProgressive.lean`) ----

    fn exact_tanimoto_matches(
        a: &[u64],
        b: &[u64],
        n_bits: u32,
        tau: f64,
        p: u64,
        q: u64,
        use_rational: bool,
        strict: bool,
    ) -> bool {
        let w = words_for_bits(n_bits);
        let mask = tail_word_mask(n_bits);
        let mut pa = 0u32;
        let mut pb = 0u32;
        let mut c = 0u32;
        for wi in 0..w {
            let mut wa = a[wi];
            let mut wb = b[wi];
            if wi + 1 == w {
                wa &= mask;
                wb &= mask;
            }
            pa += wa.count_ones();
            pb += wb.count_ones();
            c += (wa & wb).count_ones();
        }
        let u = (pa + pb - c) as u64;
        if use_rational {
            if q == 0 {
                return false;
            }
            if u == 0 {
                return if strict { false } else { p == 0 };
            }
            let lhs = (c as u128) * (q as u128);
            let rhs = (p as u128) * (u as u128);
            if strict { lhs > rhs } else { lhs >= rhs }
        } else {
            if tau.is_nan() {
                return false;
            }
            let sim = if u == 0 { 0.0 } else { (c as f64) / (u as f64) };
            if strict { sim > tau } else { sim >= tau }
        }
    }

    #[test]
    fn test_union_filter_edge_cases() {
        let w = words_for_bits(2048);
        let empty_fp = vec![0u64; w];
        let mut one_fp = vec![0u64; w];
        one_fp[0] = 0x00ff_ffff_u64; // popcount = 24

        // 1. Empty exclusion set E (n_ref == 0) NEVER matches, even at tau <= 0!
        for &(tau, strict) in &[(-1.0, false), (0.0, false), (0.0, true), (0.7, false)] {
            let f = UnionExclusionFilter::build(&[], 0, 2048, 2, tau, 0, 1, false, strict);
            assert!(f.never_matches);
            assert!(!f.always_matches);
            assert!(!f.has_active_refs);
            assert_eq!(f.min_atoms, 0);
            assert!(f.can_prune_round(0, 24, 24, 10));
            assert!(f.can_prune_final(24, 24));
        }

        // 2. Non-empty E containing ONLY empty FP:
        //    - tau = 0.0, !strict -> always_matches (T(A, 0) = 0.0 >= 0.0)
        //    - tau = 0.0, strict  -> never_matches (empty_active_set_never_matches)
        //    - tau = 0.5, !strict -> never_matches (empty_active_set_never_matches)
        let f_always = UnionExclusionFilter::build(&empty_fp, 1, 2048, 2, 0.0, 0, 1, false, false);
        assert!(f_always.always_matches);
        assert!(!f_always.never_matches);
        assert_eq!(f_always.min_atoms, 0);
        assert!(!f_always.can_prune_round(0, 0, 0, 0));

        let f_strict_zero = UnionExclusionFilter::build(&empty_fp, 1, 2048, 2, 0.0, 0, 1, false, true);
        assert!(f_strict_zero.never_matches);
        assert!(!f_strict_zero.always_matches);

        let f_active_empty = UnionExclusionFilter::build(&empty_fp, 1, 2048, 2, 0.5, 0, 1, false, false);
        assert!(f_active_empty.never_matches);

        // 3. Mixed empty + non-empty E: empty ref ignored for b_min_e / U_E
        let mut mixed = Vec::new();
        mixed.extend_from_slice(&empty_fp);
        mixed.extend_from_slice(&one_fp);
        let f_mix = UnionExclusionFilter::build(&mixed, 2, 2048, 2, 0.85, 0, 1, false, false);
        assert!(f_mix.has_active_refs);
        assert!(!f_mix.never_matches);
        assert!(!f_mix.always_matches);
        assert_eq!(f_mix.b_min_e, 24);
        assert_eq!(f_mix.b_max_e, 24);
        // a_min = ceil(0.85 * 24) = 21 -> min_atoms = ceil(21 / 3) = 7
        assert_eq!(f_mix.min_atoms, 7);

        // 4. NaN / out-of-range / rational q=0 / tau=1.0 strict & non-strict
        let f_nan = UnionExclusionFilter::build(&one_fp, 1, 2048, 2, f64::NAN, 0, 1, false, false);
        assert!(f_nan.never_matches);
        let f_gt1 = UnionExclusionFilter::build(&one_fp, 1, 2048, 2, 1.0001, 0, 1, false, false);
        assert!(f_gt1.never_matches);
        let f_eq1_strict = UnionExclusionFilter::build(&one_fp, 1, 2048, 2, 1.0, 0, 1, false, true);
        assert!(f_eq1_strict.never_matches);
        let f_eq1 = UnionExclusionFilter::build(&one_fp, 1, 2048, 2, 1.0, 0, 1, false, false);
        assert!(!f_eq1.never_matches);
        assert_eq!((f_eq1.p_lo, f_eq1.q_lo), (1, 1));
        assert_eq!(f_eq1.min_atoms, 8); // ceil(24 / 3) = 8
        assert!(f_eq1.can_prune_round(0, 10, 9, 10)); // even 1 miss bit prunes at tau=1.0!
        assert!(!f_eq1.can_prune_round(0, 10, 10, 10)); // 0 miss bits + enough room -> keep!

        let f_q0 = UnionExclusionFilter::build(&one_fp, 1, 2048, 2, 0.0, 1, 0, true, false);
        assert!(f_q0.never_matches);
        let f_neg_strict = UnionExclusionFilter::build(&one_fp, 1, 2048, 2, -0.01, 0, 1, false, true);
        assert!(f_neg_strict.always_matches);
    }

    #[test]
    fn test_progressive_zero_false_negatives_and_algo_opt_parity() {
        let mut smi_scratch = SmilesScratch::new();
        let mut morgan_scratch = MorganScratch::new();
        let smis: &[&[u8]] = &[
            b"",
            b"C",
            b"CO",
            b"CCO",
            b"CC(=O)O",
            b"c1ccccc1",
            b"c1ccccc1O",
            b"c1ccccc1C",
            b"c1ccccc1Cc2ccccc2",
            b"CC(=O)Oc1ccccc1C(=O)O",
            b"CC(=O)Nc1ccc(O)cc1",
            b"Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            b"CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            b"CCO.[Na+].[Cl-]",
            b"CCCCCCCCCCCC",
            b"c1ccc2ccccc2c1",
            b"c1ccc2[nH]ccc2c1",
            b"O=C(O)CCCCCCCCCC",
            b"C1CCC2(CC1)CCCC2",
            b"c1ccncc1",
        ];

        let mut mols = Vec::new();
        for &s in smis {
            let mut m = ParsedMol::new();
            let st = parse_smiles_into(s, &mut m, &mut smi_scratch);
            assert_eq!(st, ParseStatus::Ok, "failed to parse {:?}", std::str::from_utf8(s));
            mols.push(m);
        }

        // Test across pow2 (2048) and non-pow2 (1000), radii {0, 1, 2, 3}, f64 & rational, strict & non-strict
        for &(n_bits, radius) in &[(2048u32, 0u32), (2048, 1), (2048, 2), (2048, 3), (1000, 2)] {
            let w = words_for_bits(n_bits);
            let mut all_fps = vec![0u64; mols.len() * w];
            for (i, m) in mols.iter().enumerate() {
                morgan_fp_into(
                    m,
                    radius,
                    n_bits,
                    &mut all_fps[i * w..(i + 1) * w],
                    &mut morgan_scratch,
                    BACKEND_OPT,
                );
            }

            // Build multiple exclusion subsets E (singleton, small cluster, mixed with empty)
            let ref_sets: &[&[usize]] = &[&[9], &[9, 10, 11], &[0, 9, 12], &[5, 6, 7], &[1]];
            let configs: &[(f64, u64, u64, bool, bool)] = &[
                (0.0, 0, 1, false, false),
                (0.0, 0, 1, false, true),
                (0.25, 0, 1, false, false),
                (0.50, 0, 1, false, false),
                (0.50, 0, 1, false, true),
                (0.70, 0, 1, false, false),
                (0.85, 0, 1, false, false),
                (0.85, 0, 1, false, true),
                (1.0, 0, 1, false, false),
                (1.0, 0, 1, false, true),
                (0.0, 3, 4, true, false),
                (0.0, 3, 4, true, true),
            ];

            let mut saw_atom_prune = false;
            let mut saw_r0_prune = false;
            let mut saw_r1_prune = false;

            for &refs in ref_sets {
                let mut ref_buf = Vec::with_capacity(refs.len() * w);
                for &ri in refs {
                    ref_buf.extend_from_slice(&all_fps[ri * w..(ri + 1) * w]);
                }

                for &(tau, p, q, use_rat, strict) in configs {
                    let filter = UnionExclusionFilter::build(
                        &ref_buf,
                        refs.len(),
                        n_bits,
                        radius,
                        tau,
                        p,
                        q,
                        use_rat,
                        strict,
                    );

                    for (ci, cand_mol) in mols.iter().enumerate() {
                        let cand_fp = &all_fps[ci * w..(ci + 1) * w];
                        let true_match = refs.iter().any(|&ri| {
                            exact_tanimoto_matches(
                                cand_fp,
                                &all_fps[ri * w..(ri + 1) * w],
                                n_bits,
                                tau,
                                p,
                                q,
                                use_rat,
                                strict,
                            )
                        });

                        let mut out_algo = vec![0xdead_beef_u64; w];
                        let mut out_opt = vec![0xdead_beef_u64; w];
                        let res_algo = morgan_fp_or_early_reject(
                            cand_mol,
                            &filter,
                            &mut out_algo,
                            &mut morgan_scratch,
                            BACKEND_ALGO,
                        );
                        let res_opt = morgan_fp_or_early_reject(
                            cand_mol,
                            &filter,
                            &mut out_opt,
                            &mut morgan_scratch,
                            BACKEND_OPT,
                        );

                        // ALGO and OPT must make identical progressive decisions!
                        assert_eq!(
                            res_algo, res_opt,
                            "ALGO vs OPT mismatch: ci={ci}, r={radius}, nb={n_bits}, tau={tau}, strict={strict}"
                        );

                        match res_opt {
                            MorganFilterOutcome::PrunedAtomCount => {
                                saw_atom_prune = true;
                                assert!(
                                    !true_match,
                                    "FALSE NEGATIVE (PrunedAtomCount)! ci={ci}, r={radius}, tau={tau}, strict={strict}"
                                );
                            }
                            MorganFilterOutcome::PrunedR0 => {
                                saw_r0_prune = true;
                                assert!(
                                    !true_match,
                                    "FALSE NEGATIVE (PrunedR0)! ci={ci}, r={radius}, tau={tau}, strict={strict}"
                                );
                            }
                            MorganFilterOutcome::PrunedR1 => {
                                saw_r1_prune = true;
                                assert!(
                                    !true_match,
                                    "FALSE NEGATIVE (PrunedR1)! ci={ci}, r={radius}, tau={tau}, strict={strict}"
                                );
                            }
                            MorganFilterOutcome::Complete(pop) => {
                                assert_eq!(out_opt, cand_fp, "Complete FP differs from full Morgan!");
                                assert_eq!(out_algo, cand_fp);
                                assert_eq!(pop, popcount_packed(cand_fp, n_bits));
                                // Also verify `can_prune_fp` has zero false negatives!
                                if filter.can_prune_fp(cand_fp, pop) {
                                    assert!(
                                        !true_match,
                                        "FALSE NEGATIVE (can_prune_fp)! ci={ci}, r={radius}, tau={tau}, strict={strict}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
            if n_bits == 2048 && radius == 2 {
                assert!(saw_atom_prune, "expected at least one PrunedAtomCount");
                assert!(saw_r0_prune, "expected at least one PrunedR0");
                assert!(saw_r1_prune, "expected at least one PrunedR1");
            }
        }
    }

    #[test]
    fn test_progressive_exact_1ulp_boundaries() {
        // Test exact ±1 ULP around every true pairwise Tanimoto value `T(A, B)`!
        let mut smi_scratch = SmilesScratch::new();
        let mut morgan_scratch = MorganScratch::new();
        let mut mol_a = ParsedMol::new();
        let mut mol_b = ParsedMol::new();
        assert_eq!(
            parse_smiles_into(b"CC(=O)Oc1ccccc1C(=O)O", &mut mol_a, &mut smi_scratch),
            ParseStatus::Ok
        );
        assert_eq!(
            parse_smiles_into(b"CC(=O)Nc1ccc(O)cc1", &mut mol_b, &mut smi_scratch),
            ParseStatus::Ok
        );

        let w = words_for_bits(2048);
        let mut fp_a = vec![0u64; w];
        let mut fp_b = vec![0u64; w];
        morgan_fp_into(&mol_a, 2, 2048, &mut fp_a, &mut morgan_scratch, BACKEND_OPT);
        morgan_fp_into(&mol_b, 2, 2048, &mut fp_b, &mut morgan_scratch, BACKEND_OPT);

        let mut c = 0u32;
        let mut pa = 0u32;
        let mut pb = 0u32;
        for wi in 0..w {
            c += (fp_a[wi] & fp_b[wi]).count_ones();
            pa += fp_a[wi].count_ones();
            pb += fp_b[wi].count_ones();
        }
        let u = pa + pb - c;
        let exact_sim = (c as f64) / (u as f64);
        assert!(exact_sim > 0.0 && exact_sim < 1.0);

        let tau_down = f64::from_bits(exact_sim.to_bits() - 1);
        let tau_up = f64::from_bits(exact_sim.to_bits() + 1);

        let mut out = vec![0u64; w];
        for &(tau, strict, must_survive) in &[
            (tau_down, false, true),
            (exact_sim, false, true), // EXACT boundary (non-strict): MUST NOT PRUNE!
            (tau_up, false, false),
            (tau_down, true, true),   // EXACT -1 ULP (strict): `exact_sim > tau_down` MUST NOT PRUNE!
            (exact_sim, true, false), // exact boundary (strict): pruning is allowed
            (tau_up, true, false),
        ] {
            let filter = UnionExclusionFilter::build(&fp_b, 1, 2048, 2, tau, 0, 1, false, strict);
            let res = morgan_fp_or_early_reject(&mol_a, &filter, &mut out, &mut morgan_scratch, BACKEND_OPT);
            if must_survive {
                match res {
                    MorganFilterOutcome::Complete(pop) => {
                        assert_eq!(out, fp_a);
                        assert_eq!(pop, pa);
                        assert!(!filter.can_prune_fp(&out, pop));
                    }
                    other => panic!(
                        "1-ULP FALSE NEGATIVE! tau={tau:?} strict={strict} exact_sim={exact_sim:?} got {other:?}"
                    ),
                }
            }
        }
    }

    #[test]
    fn test_progressive_macrocycles_and_large_n_paths() {
        // Exercises N=70/E=60 (heap u64), E=65 (u128), and E=130 (wide Vec<u64>) progressive paths!
        let mut scratch = MorganScratch::new();
        let w = words_for_bits(2048);

        let make_macro = |n_ring: usize, extra_ions: usize| -> ParsedMol {
            let mut atoms = vec![mk_atom(6, 4, 2, 0, 0, false); n_ring - 1];
            atoms.push(mk_atom(8, 2, 0, 0, 0, false));
            for _ in 0..extra_ions {
                atoms.push(mk_atom(11, 0, 0, 1, 0, false));
            }
            let mut bonds = Vec::with_capacity(n_ring);
            for i in 0..n_ring {
                bonds.push(mk_bond(i as u16, ((i + 1) % n_ring) as u16, 1));
            }
            ParsedMol { atoms, bonds }
        };

        let m_heap64 = make_macro(60, 10); // N=70, E=60
        let m_u128 = make_macro(65, 0);    // N=65, E=65
        let m_wide = make_macro(130, 0);   // N=130, E=130

        // Unrelated reference (aspirin) vs self-match reference
        let mut ref_fp = vec![0u64; w];
        let mut self_fp = vec![0u64; w];
        let mut smi_scratch = SmilesScratch::new();
        let mut aspirin = ParsedMol::new();
        parse_smiles_into(b"CC(=O)Oc1ccccc1C(=O)O", &mut aspirin, &mut smi_scratch);
        morgan_fp_into(&aspirin, 2, 2048, &mut ref_fp, &mut scratch, BACKEND_OPT);
        morgan_fp_into(&m_u128, 2, 2048, &mut self_fp, &mut scratch, BACKEND_OPT);

        let f_unrelated = UnionExclusionFilter::build(&ref_fp, 1, 2048, 2, 0.80, 0, 1, false, false);
        let f_self = UnionExclusionFilter::build(&self_fp, 1, 2048, 2, 0.99, 0, 1, false, false);

        for mol in [&m_heap64, &m_u128, &m_wide] {
            let mut out_a = vec![0u64; w];
            let mut out_o = vec![0u64; w];
            let ra = morgan_fp_or_early_reject(mol, &f_unrelated, &mut out_a, &mut scratch, BACKEND_ALGO);
            let ro = morgan_fp_or_early_reject(mol, &f_unrelated, &mut out_o, &mut scratch, BACKEND_OPT);
            assert_eq!(ra, ro);

            // Against self (u128 and wide have exact same FP bits, heap64 has 1 extra Na+ bit -> T=9/10=0.90)
            let sa = morgan_fp_or_early_reject(mol, &f_self, &mut out_a, &mut scratch, BACKEND_ALGO);
            let so = morgan_fp_or_early_reject(mol, &f_self, &mut out_o, &mut scratch, BACKEND_OPT);
            assert_eq!(sa, so);
        }
        // Self-match on m_u128 and m_wide MUST return Complete with exact FP!
        let mut out = vec![0u64; w];
        assert!(matches!(
            morgan_fp_or_early_reject(&m_u128, &f_self, &mut out, &mut scratch, BACKEND_OPT),
            MorganFilterOutcome::Complete(_)
        ));
        assert_eq!(out, self_fp);
        assert!(matches!(
            morgan_fp_or_early_reject(&m_wide, &f_self, &mut out, &mut scratch, BACKEND_OPT),
            MorganFilterOutcome::Complete(_)
        ));
        assert_eq!(out, self_fp);
    }
}
