//! Native Lean-4-Verified Tanimoto Threshold Exclusion & Greedy Sphere Exclusion.
//!
//! Directly implements the formally verified theorems and invariants in
//! `ApproxMces/TanimotoExclude.lean`:
//! - Unified `≥` (`strict = false`) and `>` (`strict = true`) matching (`minInterMode_iff`,
//!   `strict_popcount_window_necessary`, `strict_universal_min_inter`,
//!   `bitPerm_tanimotoMatches_invariant`).
//! - Cross-set existential witness & first-witness short-circuit equivalence
//!   (`exists_neighbor_above_iff`, `shortCircuit_witness_exact`,
//!   `exclusion_pipeline_exact`, `exclusion_edge_cases`).
//! - Greedy sequential sphere exclusion / RDKit `LeaderPicker` self-exclusion
//!   (`greedySphere_diversity`, `greedySphere_maximal_coverage`, `greedySphere_nodup`,
//!   `greedySphere_pruned_oracle_equiv`, `greedySphere_bitPerm_invariant`).

use std::cell::Cell;
use std::slice;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use super::{
    csa_word_scalar, exact_inter_words, min_inter_f64, min_inter_rational, pivot_prunes,
    pool, popcount_packed, resolve_backend, resolve_threads, simd, tail_word_mask,
    tile_padded_words, verify_hamming_early_stop, with_bulk_scratch, with_scratch, words_for_bits,
    BulkScratch, Fold128, HybridBulkEngine, QueryScratch, TanimotoIndex, BACKEND_NAIVE,
    BACKEND_OPT, TILE_SIZE,
};

const TILE_WORDS: usize = TILE_SIZE / 64; // 64 u64 words = 4096 targets/plane

// ============================================================================
// 1. Unified Exact `≥` and `>` Match Specification (`minInterMode_iff`)
// ============================================================================

/// Exact integer strict minimum overlap `minInterGt(a, b, p, q) = floor(p*(a+b)/(p+q)) + 1`
/// in `u128`. Matches `ApproxMces.minInterGt` (`minInterGt_iff`) with zero overflow.
#[inline(always)]
pub fn min_inter_rational_gt(a: u32, b: u32, p: u64, q: u64) -> u32 {
    let p128 = p as u128;
    let q128 = q as u128;
    let ab128 = (a as u128) + (b as u128);
    let den = p128 + q128;
    if den == 0 {
        return 1;
    }
    let val = (p128 * ab128) / den + 1;
    if val > (u32::MAX as u128) {
        u32::MAX
    } else {
        val as u32
    }
}

/// Exact strict IEEE-754 `f64` boundary for `0.0 <= tau < 1.0`, guaranteeing 0-ULP equivalence:
/// for all `c in 0..=min(a, b)`, `(c as f64) / ((a + b - c) as f64) > tau  <==>  c >= min_inter_f64_gt(a, b, tau)`.
/// Returns `min(a, b) + 1` if no intersection `c <= min(a, b)` satisfies the strict inequality.
#[inline]
pub fn min_inter_f64_gt(a: u32, b: u32, tau: f64) -> u32 {
    let min_ab = a.min(b);
    if min_ab == 0 {
        return 1;
    }
    if tau <= 0.0 {
        return 1;
    }
    let ab = (a as u64) + (b as u64);
    if (min_ab as f64) / ((ab - (min_ab as u64)) as f64) <= tau {
        return min_ab + 1;
    }
    let est = ((tau * (ab as f64)) / (1.0 + tau)).floor() + 1.0;
    let mut c = if est <= 1.0 {
        1u32
    } else if est >= (min_ab as f64) {
        min_ab
    } else {
        est as u32
    };
    while c > 1 && ((c - 1) as f64) / ((ab - ((c - 1) as u64)) as f64) > tau {
        c -= 1;
    }
    while c <= min_ab && (c as f64) / ((ab - (c as u64)) as f64) <= tau {
        c += 1;
    }
    c
}

/// Active threshold specification (after trivial edge cases `NeverMatches` / `AlwaysMatches`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum MatchSpec {
    /// Non-strict rational: `T(A, B) >= p / q`, `0 < p <= q`.
    RationalGe { p: u64, q: u64 },
    /// Strict rational: `T(A, B) > p / q`, `0 <= p < q`.
    RationalGt { p: u64, q: u64 },
    /// Non-strict IEEE-754 f64: `T(A, B) >= tau`, `0.0 < tau <= 1.0`.
    FloatGe { tau: f64, piv_p: u64, piv_q: u64 },
    /// Strict IEEE-754 f64: `T(A, B) > tau`, `0.0 <= tau < 1.0`.
    FloatGt { tau: f64, piv_p: u64, piv_q: u64 },
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum MatchOutcome {
    /// No pair can ever match (e.g., `NaN`, `q == 0`, `tau > 1`, `strict && tau >= 1`).
    NeverMatches,
    /// Every pair matches, including `(∅, ∅)` (e.g., `!strict && tau <= 0`, `strict && tau < 0`).
    AlwaysMatches,
    /// Active threshold requiring `a > 0 && b > 0 && c >= c_min(a, b)` (`minInterMode_iff`).
    Active(MatchSpec),
}

impl MatchSpec {
    #[inline]
    pub(crate) fn classify(
        tau: f64,
        p: u64,
        q: u64,
        use_rational: bool,
        strict: bool,
    ) -> MatchOutcome {
        if use_rational {
            if q == 0 {
                return MatchOutcome::NeverMatches;
            }
            if strict {
                if p >= q {
                    MatchOutcome::NeverMatches
                } else {
                    MatchOutcome::Active(MatchSpec::RationalGt { p, q })
                }
            } else if p > q {
                MatchOutcome::NeverMatches
            } else if p == 0 {
                MatchOutcome::AlwaysMatches
            } else {
                MatchOutcome::Active(MatchSpec::RationalGe { p, q })
            }
        } else {
            if tau.is_nan() {
                return MatchOutcome::NeverMatches;
            }
            if strict {
                if tau >= 1.0 {
                    return MatchOutcome::NeverMatches;
                }
                if tau < 0.0 {
                    return MatchOutcome::AlwaysMatches;
                }
                if tau == 0.0 {
                    return MatchOutcome::Active(MatchSpec::FloatGt {
                        tau: 0.0,
                        piv_p: 0,
                        piv_q: 1,
                    });
                }
                let tau_lo = f64::from_bits(tau.to_bits().saturating_sub(1));
                const Q: u64 = 1u64 << 30;
                let piv_p = (tau_lo * (Q as f64)).floor().clamp(0.0, Q as f64) as u64;
                MatchOutcome::Active(MatchSpec::FloatGt {
                    tau,
                    piv_p,
                    piv_q: Q,
                })
            } else {
                if tau > 1.0 {
                    return MatchOutcome::NeverMatches;
                }
                if tau <= 0.0 {
                    return MatchOutcome::AlwaysMatches;
                }
                let tau_lo = f64::from_bits(tau.to_bits().saturating_sub(1));
                const Q: u64 = 1u64 << 30;
                let piv_p = (tau_lo * (Q as f64)).floor().clamp(0.0, Q as f64) as u64;
                MatchOutcome::Active(MatchSpec::FloatGe {
                    tau,
                    piv_p,
                    piv_q: Q,
                })
            }
        }
    }

    #[inline(always)]
    pub(crate) fn is_strict_zero(&self) -> bool {
        match *self {
            MatchSpec::RationalGt { p: 0, .. } => true,
            MatchSpec::FloatGt { tau, .. } => tau == 0.0,
            _ => false,
        }
    }

    #[inline]
    pub(crate) fn popcount_window(&self, a: u32, max_pop: u32) -> (u32, u32) {
        if a == 0 || max_pop == 0 {
            return (1, 0);
        }
        match *self {
            MatchSpec::RationalGe { p, q } => {
                let a128 = a as u128;
                let p128 = p as u128;
                let q128 = q as u128;
                let b_min = ((p128 * a128 + q128 - 1) / q128).min((max_pop as u128) + 1) as u32;
                let b_max = ((q128 * a128) / p128).min(max_pop as u128) as u32;
                (b_min.max(1), b_max)
            }
            MatchSpec::RationalGt { p, q } => {
                if p == 0 {
                    return (1, max_pop);
                }
                // `strict_popcount_window_necessary`: `(p * a) / q + 1 <= b <= (q * a - 1) / p`
                let a128 = a as u128;
                let p128 = p as u128;
                let q128 = q as u128;
                let b_min = ((p128 * a128) / q128 + 1).min((max_pop as u128) + 1) as u32;
                let b_max = ((q128 * a128 - 1) / p128).min(max_pop as u128) as u32;
                (b_min.max(1), b_max)
            }
            MatchSpec::FloatGe { tau, .. } => {
                let af = a as f64;
                let mut b_min = ((tau * af).floor() as u32).clamp(1, a);
                while b_min > 1 && ((b_min - 1) as f64) / af >= tau {
                    b_min -= 1;
                }
                while b_min <= a && (b_min as f64) / af < tau {
                    b_min += 1;
                }
                let raw_max = (af / tau).ceil();
                let mut b_max = if raw_max >= (max_pop as f64) {
                    max_pop
                } else {
                    (raw_max as u32).max(a)
                };
                while b_max < max_pop && af / ((b_max + 1) as f64) >= tau {
                    b_max += 1;
                }
                while b_max >= a && af / (b_max as f64) < tau {
                    if b_max == 0 {
                        break;
                    }
                    b_max -= 1;
                }
                (b_min, b_max.min(max_pop))
            }
            MatchSpec::FloatGt { tau, .. } => {
                if tau <= 0.0 {
                    return (1, max_pop);
                }
                let af = a as f64;
                let mut b_min = ((tau * af).floor() as u32 + 1).clamp(1, a + 1);
                while b_min > 1 && ((b_min - 1) as f64) / af > tau {
                    b_min -= 1;
                }
                while b_min <= a && (b_min as f64) / af <= tau {
                    b_min += 1;
                }
                let raw_max = (af / tau).floor();
                let mut b_max = if raw_max >= (max_pop as f64) {
                    max_pop
                } else {
                    raw_max as u32
                };
                while b_max < max_pop && af / ((b_max + 1) as f64) > tau {
                    b_max += 1;
                }
                while b_max >= 1 && af / (b_max as f64) <= tau {
                    b_max -= 1;
                }
                (b_min, b_max.min(max_pop))
            }
        }
    }

    #[inline(always)]
    pub(crate) fn c_min(&self, a: u32, b: u32) -> u32 {
        match *self {
            MatchSpec::RationalGe { p, q } => min_inter_rational(a, b, p, q),
            MatchSpec::RationalGt { p, q } => min_inter_rational_gt(a, b, p, q),
            MatchSpec::FloatGe { tau, .. } => min_inter_f64(a, b, tau),
            MatchSpec::FloatGt { tau, .. } => min_inter_f64_gt(a, b, tau),
        }
    }

    #[inline(always)]
    pub(crate) fn matches_counts(&self, a: u32, b: u32, c: u32) -> bool {
        if a == 0 || b == 0 || c == 0 {
            return false;
        }
        let u = a + b - c;
        match *self {
            MatchSpec::RationalGe { p, q } => (c as u128) * (q as u128) >= (p as u128) * (u as u128),
            MatchSpec::RationalGt { p, q } => (c as u128) * (q as u128) > (p as u128) * (u as u128),
            MatchSpec::FloatGe { tau, .. } => (c as f64) / (u as f64) >= tau,
            MatchSpec::FloatGt { tau, .. } => (c as f64) / (u as f64) > tau,
        }
    }

    /// Sound rational lower bound `(p_lo, q_lo)` with `T matches ==> T >= p_lo / q_lo`
    /// for Lipkus multi-pivot pruning (`multi_pivot_threshold_prune_sound`).
    #[inline(always)]
    pub(crate) fn pivot_rational(&self) -> Option<(u64, u64)> {
        match *self {
            MatchSpec::RationalGe { p, q } if p > 0 => Some((p, q)),
            MatchSpec::RationalGt { p, q } if p > 0 => Some((p, q)),
            MatchSpec::FloatGe { piv_p, piv_q, .. } if piv_p > 0 => Some((piv_p, piv_q)),
            MatchSpec::FloatGt { piv_p, piv_q, .. } if piv_p > 0 => Some((piv_p, piv_q)),
            _ => None,
        }
    }

    /// Exact universal minimum overlap `c_low(b)` required by ANY matching partner of a molecule
    /// with popcount `b` (`strict_universal_min_inter` / `popcount_window_necessary`).
    /// Certifies indexing only the first `b - c_low(b) + 1` rarest bits of kept molecule `B`!
    #[inline]
    pub(crate) fn min_c_for_bucket(&self, b: u32, max_pop: u32) -> u32 {
        let (a_min, a_max) = self.popcount_window(b, max_pop);
        if a_min > a_max {
            return b + 1;
        }
        self.c_min(a_min, b)
    }
}

// ============================================================================
// 2. Cross-Set Existential Witness Search (`shortCircuit_witness_exact`)
// ============================================================================

impl HybridBulkEngine {
    /// Tile-by-tile Hybrid Bit-Plane CSA + Sparse Tail existential witness scan with
    /// immediate first-witness early exit (`shortCircuit_witness_exact`).
    pub(crate) fn has_match_scan(
        &self,
        query: &[u64],
        b_min: u32,
        b_max: u32,
        spec: MatchSpec,
        use_simd: bool,
        scratch: &mut BulkScratch,
    ) -> bool {
        let a = self.extract_query_bits(query, scratch);
        if a == 0 || (scratch.active_planes.is_empty() && scratch.active_sparse.is_empty()) {
            return false;
        }
        for t in 0..self.n_tiles {
            let min_pop = self.tile_min_pop[t];
            if min_pop == 0 || min_pop > b_max {
                continue;
            }
            let c_gate = spec.c_min(a, min_pop.max(b_min));
            if c_gate > a {
                continue;
            }
            let t_start = t * TILE_SIZE;
            let t_len = (self.n - t_start).min(TILE_SIZE);
            if use_simd {
                self.eval_tile_counts_opt(t, 0, t_len, scratch);
            } else {
                self.eval_tile_counts_algo(t, t_len, scratch);
            }
            let gate16 = c_gate.min(u16::MAX as u32) as u16;
            if use_simd && simd::filter_gate_u16_opt(&scratch.counts, t_len, gate16, &mut scratch.tile_hits) {
                for &local16 in &scratch.tile_hits {
                    let local = local16 as usize;
                    let b = self.popcounts[t_start + local];
                    if b >= b_min && b <= b_max && spec.matches_counts(a, b, scratch.counts[local] as u32) {
                        return true;
                    }
                }
            } else {
                for local in 0..t_len {
                    let c16 = scratch.counts[local];
                    if c16 >= gate16 {
                        let b = self.popcounts[t_start + local];
                        if b >= b_min && b <= b_max && spec.matches_counts(a, b, c16 as u32) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Tile-by-tile Hybrid Bit-Plane CSA + Sparse Tail scan marking ALL matching library
    /// molecules into a shared `excluded` bitset (`shared_excluded_skip_exact`), skipping
    /// entire 4096-target tiles when already fully excluded and skipping per-target verification
    /// in O(1) when already excluded.
    fn mark_matches_scan<B: ExcludedBitset>(
        &self,
        query: &[u64],
        b_min: u32,
        b_max: u32,
        spec: MatchSpec,
        use_simd: bool,
        scratch: &mut BulkScratch,
        excluded: &B,
    ) {
        let a = self.extract_query_bits(query, scratch);
        if a == 0 || (scratch.active_planes.is_empty() && scratch.active_sparse.is_empty()) {
            return;
        }
        for t in 0..self.n_tiles {
            let min_pop = self.tile_min_pop[t];
            if min_pop == 0 || min_pop > b_max {
                continue;
            }
            let c_gate = spec.c_min(a, min_pop.max(b_min));
            if c_gate > a {
                continue;
            }
            let t_start = t * TILE_SIZE;
            let t_len = (self.n - t_start).min(TILE_SIZE);
            if excluded.is_tile_all_excluded(t_start >> 6, t_len) {
                continue;
            }
            if use_simd {
                self.eval_tile_counts_opt(t, 0, t_len, scratch);
            } else {
                self.eval_tile_counts_algo(t, t_len, scratch);
            }
            let gate16 = c_gate.min(u16::MAX as u32) as u16;
            if use_simd && simd::filter_gate_u16_opt(&scratch.counts, t_len, gate16, &mut scratch.tile_hits) {
                for &local16 in &scratch.tile_hits {
                    let local = local16 as usize;
                    let orig = t_start + local;
                    if excluded.is_excluded(orig) {
                        continue;
                    }
                    let b = self.popcounts[orig];
                    if b >= b_min && b <= b_max && spec.matches_counts(a, b, scratch.counts[local] as u32) {
                        excluded.set_excluded(orig);
                    }
                }
            } else {
                for local in 0..t_len {
                    let c16 = scratch.counts[local];
                    if c16 >= gate16 {
                        let orig = t_start + local;
                        if excluded.is_excluded(orig) {
                            continue;
                        }
                        let b = self.popcounts[orig];
                        if b >= b_min && b <= b_max && spec.matches_counts(a, b, c16 as u32) {
                            excluded.set_excluded(orig);
                        }
                    }
                }
            }
        }
    }
}

/// Zero-cost abstraction over a shared 1-bit-per-molecule `excluded` bitset
/// (`shared_excluded_skip_exact`): non-atomic `Cell<u64>` for 1T, lock-free `AtomicU64` for MT.
trait ExcludedBitset {
    fn is_excluded(&self, orig: usize) -> bool;
    fn set_excluded(&self, orig: usize);
    fn is_tile_all_excluded(&self, start_word: usize, len: usize) -> bool;
}

struct LocalBitset<'a>(&'a [Cell<u64>]);

impl<'a> ExcludedBitset for LocalBitset<'a> {
    #[inline(always)]
    fn is_excluded(&self, orig: usize) -> bool {
        (self.0[orig >> 6].get() & (1u64 << (orig & 63))) != 0
    }

    #[inline(always)]
    fn set_excluded(&self, orig: usize) {
        let cell = &self.0[orig >> 6];
        cell.set(cell.get() | (1u64 << (orig & 63)));
    }

    #[inline]
    fn is_tile_all_excluded(&self, start_word: usize, len: usize) -> bool {
        let full_words = len >> 6;
        for w in 0..full_words {
            if self.0[start_word + w].get() != u64::MAX {
                return false;
            }
        }
        let rem = len & 63;
        if rem > 0 {
            let mask = (1u64 << rem) - 1;
            if (self.0[start_word + full_words].get() & mask) != mask {
                return false;
            }
        }
        true
    }
}

struct AtomicBitset<'a>(&'a [AtomicU64]);

impl<'a> ExcludedBitset for AtomicBitset<'a> {
    #[inline(always)]
    fn is_excluded(&self, orig: usize) -> bool {
        (self.0[orig >> 6].load(AtomicOrdering::Relaxed) & (1u64 << (orig & 63))) != 0
    }

    #[inline(always)]
    fn set_excluded(&self, orig: usize) {
        self.0[orig >> 6].fetch_or(1u64 << (orig & 63), AtomicOrdering::Relaxed);
    }

    #[inline]
    fn is_tile_all_excluded(&self, start_word: usize, len: usize) -> bool {
        let full_words = len >> 6;
        for w in 0..full_words {
            if self.0[start_word + w].load(AtomicOrdering::Relaxed) != u64::MAX {
                return false;
            }
        }
        let rem = len & 63;
        if rem > 0 {
            let mask = (1u64 << rem) - 1;
            if (self.0[start_word + full_words].load(AtomicOrdering::Relaxed) & mask) != mask {
                return false;
            }
        }
        true
    }
}

impl TanimotoIndex {
    /// Exact existential witness search (`exists_neighbor_above_iff`, `shortCircuit_witness_exact`,
    /// `exclusion_pipeline_exact`, `exclusion_edge_cases`).
    /// Returns `true` iff `∃ r ∈ self` such that `T(query, r) >= tau` (or `>` when `strict = true`).
    pub fn has_match_f64(&self, query: &[u64], tau: f64, strict: bool, backend: u32) -> bool {
        let outcome = MatchSpec::classify(tau, 0, 1, false, strict);
        self.has_match_outcome(query, outcome, backend)
    }

    pub fn has_match_rational(
        &self,
        query: &[u64],
        p: u64,
        q: u64,
        strict: bool,
        backend: u32,
    ) -> bool {
        let outcome = MatchSpec::classify(0.0, p, q, true, strict);
        self.has_match_outcome(query, outcome, backend)
    }

    pub(crate) fn has_match_outcome(
        &self,
        query: &[u64],
        outcome: MatchOutcome,
        backend: u32,
    ) -> bool {
        with_scratch(|scratch| self.has_match_with_scratch(query, outcome, backend, scratch))
    }

    pub(crate) fn has_match_with_scratch(
        &self,
        query: &[u64],
        outcome: MatchOutcome,
        backend: u32,
        scratch: &mut QueryScratch,
    ) -> bool {
        if self.n == 0 {
            return false;
        }
        let spec = match outcome {
            MatchOutcome::NeverMatches => return false,
            MatchOutcome::AlwaysMatches => return true,
            MatchOutcome::Active(sp) => sp,
        };

        let eff = resolve_backend(backend);
        let use_simd = eff == BACKEND_OPT;

        if eff == BACKEND_NAIVE {
            let mask = tail_word_mask(self.n_bits);
            let a = popcount_packed(query, self.n_bits);
            if a == 0 {
                return false;
            }
            for j in 0..self.n {
                let b = self.popcounts_orig[j];
                if b == 0 {
                    continue;
                }
                let trow = &self.raw_fps[j * self.w..(j + 1) * self.w];
                let mut c = 0u32;
                for wi in 0..(self.w - 1) {
                    c += (query[wi] & trow[wi]).count_ones();
                }
                c += ((query[self.w - 1] & mask) & trow[self.w - 1]).count_ones();
                if spec.matches_counts(a, b, c) {
                    return true;
                }
            }
            return false;
        }

        // Lean-verified short-circuit exclusion pipeline (`exclusion_pipeline_exact`):
        let (a, q_fold) = self.prepare_query(query, scratch);
        if a == 0 {
            return false;
        }
        let (b_min, b_max) = spec.popcount_window(a, self.max_pop);
        if b_min > b_max {
            return false;
        }

        // Low-selectivity crossover -> tile-by-tile CSA with immediate tile early-exit!
        if self.bulk_engine.supports_tiled_scan() {
            let c_self = spec.c_min(a, a);
            let use_csa = if use_simd {
                c_self <= a && (a - c_self + 1) > 12 && c_self * 4 <= a * 3
            } else {
                c_self <= a && (a - c_self + 1) > 18 && c_self * 3 < a * 2
            };
            if use_csa {
                return self.bulk_engine.has_match_scan(
                    query,
                    b_min,
                    b_max,
                    spec,
                    use_simd,
                    &mut scratch.bulk,
                );
            }
        }

        // Best-First Popcount-Bucket order (`shortCircuit_witness_exact`):
        // Radiates outward from `b = a` by descending `min(a, b) / max(a, b)` so witnesses
        // in nearby popcount buckets short-circuit immediately!
        scratch.bucket_order.clear();
        let start_pos = self.non_empty_buckets.partition_point(|&b| b < b_min);
        for bi in start_pos..self.non_empty_buckets.len() {
            let b = self.non_empty_buckets[bi];
            if b > b_max {
                break;
            }
            scratch.bucket_order.push((b, bi));
        }
        scratch.bucket_order.sort_unstable_by(|&(b1, _), &(b2, _)| {
            let lhs = (a.min(b2) as u64) * (a.max(b1) as u64);
            let rhs = (a.min(b1) as u64) * (a.max(b2) as u64);
            lhs.cmp(&rhs)
                .then_with(|| b1.abs_diff(a).cmp(&b2.abs_diff(a)))
                .then_with(|| b1.cmp(&b2))
        });

        let piv_rat = if self.num_pivots > 0 {
            spec.pivot_rational()
        } else {
            None
        };
        let active_start = scratch.q_ranks.partition_point(|&r| r < self.first_active_rank);

        for bo_idx in 0..scratch.bucket_order.len() {
            let (b, bi) = scratch.bucket_order[bo_idx];
            let c_min = spec.c_min(a, b);
            if c_min > a.min(b) {
                continue;
            }
            let b_start = self.bucket_offsets[b as usize] as usize;
            let b_end = self.bucket_offsets[b as usize + 1] as usize;
            let b_len = b_end - b_start;

            let p_len = (a - c_min + 1) as usize;
            if active_start >= p_len {
                continue;
            }
            let active_prefix = &scratch.q_ranks[active_start..p_len];
            let use_bucket_scan = if b_len <= 16 {
                true
            } else if active_prefix.len() > 16 {
                let mut est = 0usize;
                for &rank in active_prefix {
                    let sl = self.postings_for(rank, bi);
                    if !sl.is_empty() && sl[0].rem >= c_min {
                        est += sl.len();
                        if est > b_len {
                            break;
                        }
                    }
                }
                est > b_len
            } else {
                false
            };

            if use_bucket_scan {
                if let Some((pp, pq)) = piv_rat {
                    self.ensure_query_pivots(a, scratch);
                    let u64_safe = self.n_bits <= 32768 && pq <= (1u64 << 30);
                    for iid in b_start..b_end {
                        if q_fold.upper_bound(&self.fold128[iid]) < c_min {
                            continue;
                        }
                        let base = iid * self.num_pivots;
                        if pivot_prunes(
                            &scratch.q_pivots,
                            &self.pivot_cu[base..base + self.num_pivots],
                            pp,
                            pq,
                            u64_safe,
                        ) {
                            continue;
                        }
                        let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                        let hit = if use_simd {
                            simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                        } else {
                            verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                        };
                        if hit.is_some() {
                            return true;
                        }
                    }
                } else {
                    for iid in b_start..b_end {
                        if q_fold.upper_bound(&self.fold128[iid]) < c_min {
                            continue;
                        }
                        let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                        let hit = if use_simd {
                            simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                        } else {
                            verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                        };
                        if hit.is_some() {
                            return true;
                        }
                    }
                }
            } else {
                let epoch = scratch.next_epoch(b_len);
                for &rank in &scratch.q_ranks[active_start..p_len] {
                    let sl = self.postings_for(rank, bi);
                    for entry in sl {
                        if entry.rem < c_min {
                            break;
                        }
                        let iid = entry.id as usize;
                        let local = iid - b_start;
                        if scratch.seen_epoch[local] == epoch {
                            continue;
                        }
                        scratch.seen_epoch[local] = epoch;

                        if q_fold.upper_bound(&self.fold128[iid]) < c_min {
                            continue;
                        }
                        let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                        let hit = if use_simd {
                            simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                        } else {
                            verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                        };
                        if hit.is_some() {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Mark all library molecules in `self` matching a single exclusion query `query` into
    /// the shared `excluded` bitset, skipping any already-excluded `orig_id` in O(1) before
    /// `Fold128`, pivot, or Hamming verification (`shared_excluded_skip_exact`).
    fn mark_query_matches<B: ExcludedBitset>(
        &self,
        query: &[u64],
        spec: MatchSpec,
        use_simd: bool,
        scratch: &mut QueryScratch,
        excluded: &B,
    ) {
        let (a, q_fold) = self.prepare_query(query, scratch);
        if a == 0 {
            return;
        }
        let (b_min, b_max) = spec.popcount_window(a, self.max_pop);
        if b_min > b_max {
            return;
        }

        // Low-selectivity crossover -> tile-by-tile CSA with shared-bitset skip!
        if self.bulk_engine.supports_tiled_scan() {
            let c_self = spec.c_min(a, a);
            let use_csa = if use_simd {
                c_self <= a && (a - c_self + 1) > 12 && c_self * 4 <= a * 3
            } else {
                c_self <= a && (a - c_self + 1) > 18 && c_self * 3 < a * 2
            };
            if use_csa {
                self.bulk_engine.mark_matches_scan(
                    query,
                    b_min,
                    b_max,
                    spec,
                    use_simd,
                    &mut scratch.bulk,
                    excluded,
                );
                return;
            }
        }

        let start_pos = self.non_empty_buckets.partition_point(|&b| b < b_min);
        let piv_rat = if self.num_pivots > 0 {
            spec.pivot_rational()
        } else {
            None
        };
        let active_start = scratch.q_ranks.partition_point(|&r| r < self.first_active_rank);

        for bi in start_pos..self.non_empty_buckets.len() {
            let b = self.non_empty_buckets[bi];
            if b > b_max {
                break;
            }
            let c_min = spec.c_min(a, b);
            if c_min > a.min(b) {
                continue;
            }
            let b_start = self.bucket_offsets[b as usize] as usize;
            let b_end = self.bucket_offsets[b as usize + 1] as usize;
            let b_len = b_end - b_start;

            let p_len = (a - c_min + 1) as usize;
            if active_start >= p_len {
                continue;
            }
            let active_prefix = &scratch.q_ranks[active_start..p_len];
            let use_bucket_scan = if b_len <= 16 {
                true
            } else if active_prefix.len() > 16 {
                let mut est = 0usize;
                for &rank in active_prefix {
                    let sl = self.postings_for(rank, bi);
                    if !sl.is_empty() && sl[0].rem >= c_min {
                        est += sl.len();
                        if est > b_len {
                            break;
                        }
                    }
                }
                est > b_len
            } else {
                false
            };

            if use_bucket_scan {
                if let Some((pp, pq)) = piv_rat {
                    self.ensure_query_pivots(a, scratch);
                    let u64_safe = self.n_bits <= 32768 && pq <= (1u64 << 30);
                    for iid in b_start..b_end {
                        let orig = self.internal_to_orig[iid] as usize;
                        if excluded.is_excluded(orig) {
                            continue;
                        }
                        if q_fold.upper_bound(&self.fold128[iid]) < c_min {
                            continue;
                        }
                        let base = iid * self.num_pivots;
                        if pivot_prunes(
                            &scratch.q_pivots,
                            &self.pivot_cu[base..base + self.num_pivots],
                            pp,
                            pq,
                            u64_safe,
                        ) {
                            continue;
                        }
                        let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                        let hit = if use_simd {
                            simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                        } else {
                            verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                        };
                        if hit.is_some() {
                            excluded.set_excluded(orig);
                        }
                    }
                } else {
                    for iid in b_start..b_end {
                        let orig = self.internal_to_orig[iid] as usize;
                        if excluded.is_excluded(orig) {
                            continue;
                        }
                        if q_fold.upper_bound(&self.fold128[iid]) < c_min {
                            continue;
                        }
                        let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                        let hit = if use_simd {
                            simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                        } else {
                            verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                        };
                        if hit.is_some() {
                            excluded.set_excluded(orig);
                        }
                    }
                }
            } else {
                let epoch = scratch.next_epoch(b_len);
                for &rank in &scratch.q_ranks[active_start..p_len] {
                    let sl = self.postings_for(rank, bi);
                    for entry in sl {
                        if entry.rem < c_min {
                            break;
                        }
                        let iid = entry.id as usize;
                        let local = iid - b_start;
                        if scratch.seen_epoch[local] == epoch {
                            continue;
                        }
                        scratch.seen_epoch[local] = epoch;

                        let orig = self.internal_to_orig[iid] as usize;
                        if excluded.is_excluded(orig) {
                            continue;
                        }
                        if q_fold.upper_bound(&self.fold128[iid]) < c_min {
                            continue;
                        }
                        let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                        let hit = if use_simd {
                            simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                        } else {
                            verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                        };
                        if hit.is_some() {
                            excluded.set_excluded(orig);
                        }
                    }
                }
            }
        }
    }

    /// Inverted `|L| >> |E|` library exclusion (`shared_excluded_skip_exact`):
    /// Queries this indexed library `L` (`self.n` molecules) with a small exclusion set `E`
    /// (`n_excl` molecules), setting bit `i` in `out_excluded_bits` (`len >= (self.n + 63) / 64`)
    /// iff `∃ r ∈ E` matching `L[i]`. Returns the total number of excluded library molecules.
    #[allow(clippy::too_many_arguments)]
    pub fn filter_library_bitset(
        &self,
        excl_fps: &[u64],
        n_excl: usize,
        tau: f64,
        p: u64,
        q: u64,
        use_rational: bool,
        strict: bool,
        out_excluded_bits: &mut [u64],
        backend: u32,
        threads: u32,
    ) -> usize {
        let n_words_out = (self.n + 63) / 64;
        if n_words_out == 0 {
            return 0;
        }
        let out_slice = &mut out_excluded_bits[..n_words_out];
        out_slice.fill(0);
        if n_excl == 0 {
            return 0;
        }

        let outcome = MatchSpec::classify(tau, p, q, use_rational, strict);
        let spec = match outcome {
            MatchOutcome::NeverMatches => return 0,
            MatchOutcome::AlwaysMatches => {
                let full = self.n >> 6;
                for w in 0..full {
                    out_slice[w] = u64::MAX;
                }
                let rem = self.n & 63;
                if rem > 0 {
                    out_slice[full] = (1u64 << rem) - 1;
                }
                return self.n;
            }
            MatchOutcome::Active(sp) => sp,
        };

        if self.w == 0 {
            return 0;
        }

        let eff = resolve_backend(backend);
        if eff == BACKEND_NAIVE {
            let mask = tail_word_mask(self.n_bits);
            for qi in 0..n_excl {
                let qrow = &excl_fps[qi * self.w..(qi + 1) * self.w];
                let a = popcount_packed(qrow, self.n_bits);
                if a == 0 {
                    continue;
                }
                for j in 0..self.n {
                    if (out_slice[j >> 6] & (1u64 << (j & 63))) != 0 {
                        continue;
                    }
                    let b = self.popcounts_orig[j];
                    if b == 0 {
                        continue;
                    }
                    let trow = &self.raw_fps[j * self.w..(j + 1) * self.w];
                    let mut c = 0u32;
                    for wi in 0..(self.w - 1) {
                        c += (qrow[wi] & trow[wi]).count_ones();
                    }
                    c += ((qrow[self.w - 1] & mask) & trow[self.w - 1]).count_ones();
                    if spec.matches_counts(a, b, c) {
                        out_slice[j >> 6] |= 1u64 << (j & 63);
                    }
                }
            }
            return out_slice.iter().map(|w| w.count_ones() as usize).sum();
        }

        let use_simd = eff == BACKEND_OPT;
        let nt = resolve_threads(threads, eff);
        let eff_nt = pool::effective_threads(nt);

        if eff_nt > 1 && n_excl >= 4 {
            let atomic_bits: Vec<AtomicU64> = (0..n_words_out).map(|_| AtomicU64::new(0)).collect();
            let next_q = AtomicUsize::new(0);
            let ab_ref = AtomicBitset(&atomic_bits);
            pool::parallel_run(eff_nt, |_tid, _cnt_t| {
                let mut local_scratch = QueryScratch::new();
                loop {
                    let qi = next_q.fetch_add(1, AtomicOrdering::Relaxed);
                    if qi >= n_excl {
                        break;
                    }
                    let qrow = &excl_fps[qi * self.w..(qi + 1) * self.w];
                    self.mark_query_matches(qrow, spec, use_simd, &mut local_scratch, &ab_ref);
                }
            });
            let mut total = 0usize;
            for wi in 0..n_words_out {
                let word = atomic_bits[wi].load(AtomicOrdering::Relaxed);
                out_slice[wi] = word;
                total += word.count_ones() as usize;
            }
            return total;
        }

        let cells = Cell::from_mut(out_slice).as_slice_of_cells();
        let lb_ref = LocalBitset(cells);
        with_scratch(|scratch| {
            for qi in 0..n_excl {
                let qrow = &excl_fps[qi * self.w..(qi + 1) * self.w];
                self.mark_query_matches(qrow, spec, use_simd, scratch, &lb_ref);
            }
        });
        out_slice.iter().map(|w| w.count_ones() as usize).sum()
    }
}

// ============================================================================
// 3. Greedy Sequential Sphere Exclusion (`greedySphere_*`, RDKit LeaderPicker)
// ============================================================================

/// Incremental Tile for Hybrid Bit-Plane CSA + Sparse Tail (`tau <= 0.60`).
struct IncCsaTile {
    len: usize,
    min_pop: u32,
    pops_u16: Vec<u16>,
    planes: Vec<u64>,       // `n_planes * TILE_WORDS` (stride = 64 u64 words)
    sparse: Vec<Vec<u16>>,  // `n_sparse` posting lists of tile-local u16 offsets
}

impl IncCsaTile {
    fn new(n_planes: usize, n_sparse: usize) -> Self {
        IncCsaTile {
            len: 0,
            min_pop: u32::MAX,
            pops_u16: Vec::with_capacity(TILE_SIZE),
            planes: vec![0u64; n_planes * TILE_WORDS],
            sparse: (0..n_sparse).map(|_| Vec::new()).collect(),
        }
    }
}

/// Incremental Hybrid Bit-Plane CSA + Sparse Tail Oracle for low/medium-threshold `sphere_exclude`.
struct IncrementalHybridCsa {
    w: usize,
    n_planes: usize,
    n_sparse: usize,
    max_pop: u32,
    orig_to_plane: Vec<u32>,
    orig_to_sparse: Vec<u32>,
    tiles: Vec<IncCsaTile>,
    kept_count: usize,
}

impl IncrementalHybridCsa {
    fn new(freqs: &[u32], n: usize, w: usize, max_pop: u32, use_simd: bool) -> Self {
        let m = freqs.len();
        let mut orig_to_plane = vec![u32::MAX; m];
        let mut orig_to_sparse = vec![u32::MAX; m];
        let mut n_planes = 0usize;
        let mut n_sparse = 0usize;
        let n64 = n as u64;
        // AVX-512 512-bit Harley-Seal CSA processes 8 bit-planes in ~120 ns (~15 ns/plane),
        // beating scalar sparse scatter whenever a bit has >= ~16 hits/tile (`f * 256 >= n`).
        let plane_mul: u64 = if use_simd { 256 } else { 64 };
        for bit in 0..m {
            let f = freqs[bit] as u64;
            if f == 0 {
                continue;
            }
            if f * plane_mul >= n64 {
                orig_to_plane[bit] = n_planes as u32;
                n_planes += 1;
            } else {
                orig_to_sparse[bit] = n_sparse as u32;
                n_sparse += 1;
            }
        }
        IncrementalHybridCsa {
            w,
            n_planes,
            n_sparse,
            max_pop,
            orig_to_plane,
            orig_to_sparse,
            tiles: Vec::new(),
            kept_count: 0,
        }
    }

    #[inline]
    fn append(&mut self, row: &[u64], pop: u32) {
        if pop == 0 {
            return;
        }
        if self.tiles.last().map_or(true, |t| t.len >= TILE_SIZE) {
            self.tiles.push(IncCsaTile::new(self.n_planes, self.n_sparse));
        }
        let tile = self.tiles.last_mut().unwrap();
        let local = tile.len;
        let word_off = local >> 6;
        let bit_mask = 1u64 << (local & 63);
        let local16 = local as u16;
        for wi in 0..self.w {
            let mut word = row[wi];
            let bit_base = wi * 64;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let bit = bit_base + tz;
                let pid = self.orig_to_plane[bit];
                if pid != u32::MAX {
                    tile.planes[(pid as usize) * TILE_WORDS + word_off] |= bit_mask;
                } else {
                    let sid = self.orig_to_sparse[bit];
                    if sid != u32::MAX {
                        tile.sparse[sid as usize].push(local16);
                    }
                }
                word &= word - 1;
            }
        }
        tile.pops_u16.push(pop as u16);
        if pop < tile.min_pop {
            tile.min_pop = pop;
        }
        tile.len += 1;
        self.kept_count += 1;
    }

    #[inline]
    fn has_match(
        &self,
        row: &[u64],
        a: u32,
        spec: MatchSpec,
        use_simd: bool,
        scratch: &mut BulkScratch,
    ) -> bool {
        if a == 0 || self.tiles.is_empty() {
            return false;
        }
        let (b_min, b_max) = spec.popcount_window(a, self.max_pop);
        if b_min > b_max {
            return false;
        }
        scratch.active_planes.clear();
        scratch.active_sparse.clear();
        for wi in 0..self.w {
            let mut word = row[wi];
            let bit_base = wi * 64;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let bit = bit_base + tz;
                let pid = self.orig_to_plane[bit];
                if pid != u32::MAX {
                    scratch.active_planes.push(pid as usize);
                } else {
                    let sid = self.orig_to_sparse[bit];
                    if sid != u32::MAX {
                        scratch.active_sparse.push(sid as usize);
                    }
                }
                word &= word - 1;
            }
        }
        if scratch.active_planes.is_empty() && scratch.active_sparse.is_empty() {
            return false;
        }
        scratch.plane_offsets.clear();
        for &pid in &scratch.active_planes {
            scratch.plane_offsets.push(pid * TILE_WORDS);
        }

        // Scan newest tile first (`shortCircuit_witness_exact`) to catch nearby duplicates fast!
        for tile in self.tiles.iter().rev() {
            let t_len = tile.len;
            if t_len == 0 || tile.min_pop > b_max {
                continue;
            }
            let c_gate = spec.c_min(a, tile.min_pop.max(b_min));
            if c_gate > a {
                continue;
            }
            if !scratch.plane_offsets.is_empty() {
                if use_simd {
                    let tw_pad = tile_padded_words(t_len);
                    simd::csa_tile_opt(&tile.planes, &scratch.plane_offsets, 0, tw_pad, &mut scratch.counts);
                } else {
                    let tw_act = (t_len + 63) / 64;
                    for wi in 0..tw_act {
                        csa_word_scalar(&tile.planes, &scratch.plane_offsets, wi, &mut scratch.counts);
                    }
                }
            } else {
                scratch.counts[..t_len].fill(0);
            }
            if !scratch.active_sparse.is_empty() {
                for &sid in &scratch.active_sparse {
                    for &off in &tile.sparse[sid] {
                        scratch.counts[off as usize] += 1;
                    }
                }
            }
            let gate16 = c_gate.min(u16::MAX as u32) as u16;
            if use_simd && simd::filter_gate_u16_opt(&scratch.counts, t_len, gate16, &mut scratch.tile_hits) {
                for &local16 in &scratch.tile_hits {
                    let local = local16 as usize;
                    let b = tile.pops_u16[local] as u32;
                    if b >= b_min && b <= b_max && spec.matches_counts(a, b, scratch.counts[local] as u32) {
                        return true;
                    }
                }
            } else {
                for local in 0..t_len {
                    let c16 = scratch.counts[local];
                    if c16 >= gate16 {
                        let b = tile.pops_u16[local] as u32;
                        if b >= b_min && b <= b_max && spec.matches_counts(a, b, c16 as u32) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

/// Compact 16-byte global posting entry for `IncrementalPrefixIndex`:
/// packs an inline 64-bit OR-fold (`fold64 = fold128.lo | fold128.hi`, certified by
/// `orFold_collision_slack_bound`) alongside `id`, `rem` (`positional_prefix_filter_complete`),
/// and `pop` (`popcount_window_necessary`). Rejects >99.9% of non-matches in 2 cycles
/// inside the contiguous L1/L2 stream WITHOUT touching `seen_epoch`, `kept_fold128`, or `kept_fps_perm`!
#[derive(Clone, Copy)]
struct IncPosting {
    fold64: u64,
    id: u32,
    rem: u16,
    pop: u16,
}

/// Incremental Global Positional Prefix Index for high-threshold / dense `sphere_exclude`.
/// Directly instantiates `greedySphere_pruned_oracle_equiv`, `greedySphere_bitPerm_invariant`,
/// `strict_universal_min_inter`, `positional_prefix_filter_complete`, `orFold_collision_slack_bound`,
/// and `threshold_prefix_index_complete`.
struct IncrementalPrefixIndex {
    w: usize,
    max_pop: u32,
    spec: MatchSpec,
    orig_to_asc: Vec<u32>,
    kept_fps_perm: Vec<u64>,
    kept_fold128: Vec<Fold128>,
    kept_pops: Vec<u32>,
    kept_count: usize,
    /// Global rare-bit positional prefix postings (`len = m` when enabled, empty when dense/`m > 65535`).
    /// For each `rank`, `rank_postings[rank][..sorted_len[rank]]` is maintained sorted by `rem`
    /// DESCENDING (amortized O(log L) periodic compaction) so queries `break` immediately once
    /// `entry.rem < c_low_q` (`positional_prefix_filter_complete`), plus a tiny unsorted tail!
    use_postings: bool,
    rank_postings: Vec<Vec<IncPosting>>,
    sorted_len: Vec<usize>,
    /// Per-popcount kept ID lists (used when `!use_postings`).
    pop_to_bi: Vec<u32>,
    bucket_kept: Vec<Vec<u32>>,
}

impl IncrementalPrefixIndex {
    fn new(freqs: &[u32], w: usize, max_pop: u32, spec: MatchSpec, use_dense: bool) -> Self {
        let m = freqs.len();
        let mut asc_order: Vec<u32> = (0..m as u32).collect();
        asc_order.sort_unstable_by(|&a, &b| {
            freqs[a as usize]
                .cmp(&freqs[b as usize])
                .then_with(|| a.cmp(&b))
        });
        let mut orig_to_asc = vec![0u32; m];
        for (rank, &orig_bit) in asc_order.iter().enumerate() {
            orig_to_asc[orig_bit as usize] = rank as u32;
        }
        let use_postings = !use_dense && m > 0 && m <= 65535 && max_pop <= 65535;
        let rank_postings = if use_postings {
            (0..m).map(|_| Vec::new()).collect()
        } else {
            Vec::new()
        };
        let sorted_len = if use_postings {
            vec![0usize; m]
        } else {
            Vec::new()
        };
        IncrementalPrefixIndex {
            w,
            max_pop,
            spec,
            orig_to_asc,
            kept_fps_perm: Vec::new(),
            kept_fold128: Vec::new(),
            kept_pops: Vec::new(),
            kept_count: 0,
            use_postings,
            rank_postings,
            sorted_len,
            pop_to_bi: if use_postings {
                Vec::new()
            } else {
                vec![u32::MAX; (max_pop as usize) + 1]
            },
            bucket_kept: Vec::new(),
        }
    }

    #[inline]
    fn permute_raw(&self, row: &[u64], q_perm: &mut Vec<u64>, q_ranks: &mut Vec<u32>) -> Fold128 {
        q_perm.clear();
        q_perm.resize(self.w, 0u64);
        q_ranks.clear();
        for wi in 0..self.w {
            let mut word = row[wi];
            let bit_base = wi * 64;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let rank = self.orig_to_asc[bit_base + tz];
                q_ranks.push(rank);
                let r = rank as usize;
                q_perm[r >> 6] |= 1u64 << (r & 63);
                word &= word - 1;
            }
        }
        q_ranks.sort_unstable();
        Fold128::from_words(q_perm, q_ranks.len() as u32)
    }

    fn append_raw(&mut self, row: &[u64], pop: u32, scratch: &mut QueryScratch) {
        if pop == 0 {
            return;
        }
        let fold = self.permute_raw(row, &mut scratch.q_perm, &mut scratch.q_ranks);
        self.append_precomputed(&scratch.q_perm, &scratch.q_ranks, fold, pop);
    }

    fn append_precomputed(&mut self, q_perm: &[u64], q_ranks: &[u32], fold: Fold128, pop: u32) {
        if pop == 0 {
            return;
        }
        let kept_id = self.kept_count as u32;
        self.kept_fps_perm.extend_from_slice(q_perm);
        self.kept_fold128.push(fold);
        self.kept_pops.push(pop);
        self.kept_count += 1;

        if self.use_postings {
            let c_low = self.spec.min_c_for_bucket(pop, self.max_pop);
            if c_low <= pop {
                let p_max = (pop - c_low + 1) as usize;
                let pop16 = pop as u16;
                let fold64 = fold.even | fold.odd;
                for (j, &rank) in q_ranks.iter().take(p_max).enumerate() {
                    let r = rank as usize;
                    let list = &mut self.rank_postings[r];
                    list.push(IncPosting {
                        fold64,
                        id: kept_id,
                        rem: (pop - (j as u32)) as u16,
                        pop: pop16,
                    });
                    // Amortized periodic compaction: keep `list[..sorted_len[r]]` sorted by `rem` DESCENDING!
                    let sl = self.sorted_len[r];
                    if list.len() - sl >= (sl >> 2).max(24) {
                        list.sort_unstable_by(|x, y| y.rem.cmp(&x.rem));
                        self.sorted_len[r] = list.len();
                    }
                }
            }
        } else {
            let mut bi = self.pop_to_bi[pop as usize] as usize;
            if bi == u32::MAX as usize {
                bi = self.bucket_kept.len();
                self.pop_to_bi[pop as usize] = bi as u32;
                self.bucket_kept.push(Vec::new());
            }
            self.bucket_kept[bi].push(kept_id);
        }
    }

    fn has_match_precomputed(
        &self,
        q_perm: &[u64],
        q_ranks: &[u32],
        q_fold: Fold128,
        a: u32,
        use_simd: bool,
        scratch_buckets: &mut Vec<(u32, usize)>,
        seen_epoch: &mut Vec<u32>,
        epoch_counter: &mut u32,
    ) -> bool {
        if a == 0 || self.kept_count == 0 {
            return false;
        }
        let (b_min, b_max) = self.spec.popcount_window(a, self.max_pop);
        if b_min > b_max {
            return false;
        }

        // Fast direct scan for the first 32 kept molecules (zero posting/epoch overhead):
        if self.kept_count <= 32 {
            for kid in (0..self.kept_count).rev() {
                let b = self.kept_pops[kid];
                if b < b_min || b > b_max {
                    continue;
                }
                let c_min = self.spec.c_min(a, b);
                if c_min > a.min(b) || q_fold.upper_bound(&self.kept_fold128[kid]) < c_min {
                    continue;
                }
                let b_words = &self.kept_fps_perm[kid * self.w..(kid + 1) * self.w];
                let hit = if use_simd {
                    simd::verify_hamming_opt(q_perm, b_words, a, b, c_min)
                } else {
                    verify_hamming_early_stop(q_perm, b_words, a, b, c_min)
                };
                if hit.is_some() {
                    return true;
                }
            }
            return false;
        }

        if self.use_postings {
            // Exact universal query prefix length `p_max = a - c_min(a, b_min) + 1`
            // (`strict_universal_min_inter` + `positional_prefix_filter_complete`):
            let c_low_q = self.spec.c_min(a, b_min);
            if c_low_q > a {
                return false;
            }
            let p_max = (a - c_low_q + 1) as usize;
            let q_fold64 = q_fold.even | q_fold.odd;
            let q_slack64 = a - q_fold64.count_ones();

            // Stack-resident L1 LUTs for `c_min(a, b)` and 64-bit OR-fold threshold
            // `min64(a, b) = c_min(a, b).saturating_sub(q_slack64)` (`orFold_collision_slack_bound`):
            let mut c_lut_stack = [0u16; 256];
            let mut min64_lut_stack = [0u16; 256];
            let use_lut = (b_max as usize) < 256;
            if use_lut {
                for b in b_min..=b_max {
                    let cm = self.spec.c_min(a, b);
                    c_lut_stack[b as usize] = cm.min(u16::MAX as u32) as u16;
                    min64_lut_stack[b as usize] = cm.saturating_sub(q_slack64).min(u16::MAX as u32) as u16;
                }
            }

            let mut epoch_init = false;
            let mut ep = 0u32;
            let b_min16 = b_min as u16;
            let b_max16 = b_max as u16;
            let c_low_q16 = c_low_q.min(u16::MAX as u32) as u16;

            for (i_a, &rank) in q_ranks[..p_max].iter().enumerate() {
                let rem_a = (a - (i_a as u32)) as u16;
                let r = rank as usize;
                let list = &self.rank_postings[r];
                let sl = self.sorted_len[r];

                // 1) Scan tiny unsorted tail newest-first (catches recent cluster duplicates immediately):
                for entry in list[sl..].iter().rev() {
                    if entry.rem < c_low_q16 {
                        continue;
                    }
                    let b16 = entry.pop;
                    if b16 < b_min16 || b16 > b_max16 {
                        continue;
                    }
                    let (c_min16, min64) = if use_lut {
                        (c_lut_stack[b16 as usize], min64_lut_stack[b16 as usize] as u32)
                    } else {
                        let cm = self.spec.c_min(a, b16 as u32);
                        (cm.min(u16::MAX as u32) as u16, cm.saturating_sub(q_slack64))
                    };
                    if rem_a < c_min16 || entry.rem < c_min16 {
                        continue;
                    }
                    let inter64 = (q_fold64 & entry.fold64).count_ones();
                    if inter64 < min64 {
                        continue;
                    }
                    let c_min = c_min16 as u32;
                    let b_slack64 = (b16 as u32) - entry.fold64.count_ones();
                    if inter64 + q_slack64.min(b_slack64) < c_min {
                        continue;
                    }
                    if !epoch_init {
                        if seen_epoch.len() < self.kept_count {
                            seen_epoch.resize(self.kept_count, 0);
                        }
                        *epoch_counter = epoch_counter.wrapping_add(1);
                        if *epoch_counter == 0 {
                            seen_epoch.fill(0);
                            *epoch_counter = 1;
                        }
                        ep = *epoch_counter;
                        epoch_init = true;
                    }
                    let kid = entry.id as usize;
                    if seen_epoch[kid] == ep {
                        continue;
                    }
                    seen_epoch[kid] = ep;
                    if q_fold.upper_bound(&self.kept_fold128[kid]) < c_min {
                        continue;
                    }
                    let b_words = &self.kept_fps_perm[kid * self.w..(kid + 1) * self.w];
                    let hit = if use_simd {
                        simd::verify_hamming_opt(q_perm, b_words, a, b16 as u32, c_min)
                    } else {
                        verify_hamming_early_stop(q_perm, b_words, a, b16 as u32, c_min)
                    };
                    if hit.is_some() {
                        return true;
                    }
                }

                // 2) Scan sorted prefix `list[..sl]` (descending `rem`) with EXACT early `break`!
                for entry in &list[..sl] {
                    if entry.rem < c_low_q16 {
                        break;
                    }
                    let b16 = entry.pop;
                    if b16 < b_min16 || b16 > b_max16 {
                        continue;
                    }
                    let (c_min16, min64) = if use_lut {
                        (c_lut_stack[b16 as usize], min64_lut_stack[b16 as usize] as u32)
                    } else {
                        let cm = self.spec.c_min(a, b16 as u32);
                        (cm.min(u16::MAX as u32) as u16, cm.saturating_sub(q_slack64))
                    };
                    if rem_a < c_min16 || entry.rem < c_min16 {
                        continue;
                    }
                    let inter64 = (q_fold64 & entry.fold64).count_ones();
                    if inter64 < min64 {
                        continue;
                    }
                    let c_min = c_min16 as u32;
                    let b_slack64 = (b16 as u32) - entry.fold64.count_ones();
                    if inter64 + q_slack64.min(b_slack64) < c_min {
                        continue;
                    }
                    if !epoch_init {
                        if seen_epoch.len() < self.kept_count {
                            seen_epoch.resize(self.kept_count, 0);
                        }
                        *epoch_counter = epoch_counter.wrapping_add(1);
                        if *epoch_counter == 0 {
                            seen_epoch.fill(0);
                            *epoch_counter = 1;
                        }
                        ep = *epoch_counter;
                        epoch_init = true;
                    }
                    let kid = entry.id as usize;
                    if seen_epoch[kid] == ep {
                        continue;
                    }
                    seen_epoch[kid] = ep;
                    if q_fold.upper_bound(&self.kept_fold128[kid]) < c_min {
                        continue;
                    }
                    let b_words = &self.kept_fps_perm[kid * self.w..(kid + 1) * self.w];
                    let hit = if use_simd {
                        simd::verify_hamming_opt(q_perm, b_words, a, b16 as u32, c_min)
                    } else {
                        verify_hamming_early_stop(q_perm, b_words, a, b16 as u32, c_min)
                    };
                    if hit.is_some() {
                        return true;
                    }
                }
            }
            return false;
        }

        // Dense / huge-M fallback: Best-First popcount-bucket scan with `fold128` + Hamming early stop
        scratch_buckets.clear();
        for b in b_min..=b_max {
            let bi = self.pop_to_bi[b as usize];
            if bi != u32::MAX {
                scratch_buckets.push((b, bi as usize));
            }
        }
        scratch_buckets.sort_unstable_by(|&(b1, _), &(b2, _)| {
            let lhs = (a.min(b2) as u64) * (a.max(b1) as u64);
            let rhs = (a.min(b1) as u64) * (a.max(b2) as u64);
            lhs.cmp(&rhs)
                .then_with(|| b1.abs_diff(a).cmp(&b2.abs_diff(a)))
                .then_with(|| b1.cmp(&b2))
        });
        for &(b, bi) in scratch_buckets.iter() {
            let c_min = self.spec.c_min(a, b);
            if c_min > a.min(b) {
                continue;
            }
            for &kid_u32 in self.bucket_kept[bi].iter().rev() {
                let kid = kid_u32 as usize;
                if q_fold.upper_bound(&self.kept_fold128[kid]) < c_min {
                    continue;
                }
                let b_words = &self.kept_fps_perm[kid * self.w..(kid + 1) * self.w];
                let hit = if use_simd {
                    simd::verify_hamming_opt(q_perm, b_words, a, b, c_min)
                } else {
                    verify_hamming_early_stop(q_perm, b_words, a, b, c_min)
                };
                if hit.is_some() {
                    return true;
                }
            }
        }
        false
    }
}

/// Exact Greedy Sequential Sphere Exclusion (`greedySphere_diversity`,
/// `greedySphere_maximal_coverage`, `greedySphere_nodup`, `greedySphere_pruned_oracle_equiv`).
///
/// Writes `out_keep_mask[i] = 1` iff molecule `i` is kept (`0` if excluded) and returns `kept_count`.
pub fn sphere_exclude_mt(
    fps: &[u64],
    n: usize,
    n_bits: u32,
    tau: f64,
    p: u64,
    q: u64,
    use_rational: bool,
    strict: bool,
    backend: u32,
    threads: u32,
    out_keep_mask: &mut [u8],
) -> usize {
    if n == 0 {
        return 0;
    }
    let outcome = MatchSpec::classify(tau, p, q, use_rational, strict);
    let spec = match outcome {
        MatchOutcome::NeverMatches => {
            out_keep_mask[..n].fill(1);
            return n;
        }
        MatchOutcome::AlwaysMatches => {
            out_keep_mask[..n].fill(0);
            out_keep_mask[0] = 1;
            return 1;
        }
        MatchOutcome::Active(sp) => sp,
    };

    let w = words_for_bits(n_bits);
    if w == 0 || n_bits == 0 {
        // Every fingerprint is empty (`T = 0.0`), which never matches any Active threshold!
        out_keep_mask[..n].fill(1);
        return n;
    }

    let mask = tail_word_mask(n_bits);
    let eff = resolve_backend(backend);

    // Ultra-fast exact O(N * W) special case for `T > 0.0` (`strict = true, tau == 0` / `p == 0`):
    // Two fingerprints match iff they share >= 1 bit; empty fingerprints are always kept!
    if eff != BACKEND_NAIVE && spec.is_strict_zero() {
        let mut seen_union = vec![0u64; w];
        let mut kept = 0usize;
        for i in 0..n {
            let row = &fps[i * w..(i + 1) * w];
            let mut hit = false;
            let mut any_bit = false;
            for wi in 0..(w - 1) {
                let rw = row[wi];
                if rw != 0 {
                    any_bit = true;
                    if (rw & seen_union[wi]) != 0 {
                        hit = true;
                        break;
                    }
                }
            }
            if !hit {
                let rw = row[w - 1] & mask;
                if rw != 0 {
                    any_bit = true;
                    if (rw & seen_union[w - 1]) != 0 {
                        hit = true;
                    }
                }
            }
            if !any_bit || !hit {
                out_keep_mask[i] = 1;
                kept += 1;
                if any_bit {
                    for wi in 0..(w - 1) {
                        seen_union[wi] |= row[wi];
                    }
                    seen_union[w - 1] |= row[w - 1] & mask;
                }
            } else {
                out_keep_mask[i] = 0;
            }
        }
        return kept;
    }

    // Step 0: Copy & mask raw fingerprints + compute popcounts & global bit frequencies
    // (`greedySphere_bitPerm_invariant`).
    let m = n_bits as usize;
    let mut masked = vec![0u64; n * w];
    let mut pops = Vec::with_capacity(n);
    let mut freqs = if eff == BACKEND_NAIVE {
        Vec::new()
    } else {
        vec![0u32; m]
    };
    let mut max_pop = 0u32;
    let mut total_ones = 0u64;
    let mut n_pos = 0u64;

    for i in 0..n {
        let src = &fps[i * w..(i + 1) * w];
        let dst = &mut masked[i * w..(i + 1) * w];
        let mut pc = 0u32;
        for wi in 0..w {
            let mut word = src[wi];
            if wi + 1 == w {
                word &= mask;
            }
            dst[wi] = word;
            pc += word.count_ones();
            if eff != BACKEND_NAIVE {
                let bit_base = wi * 64;
                let mut tmp = word;
                while tmp != 0 {
                    let tz = tmp.trailing_zeros() as usize;
                    freqs[bit_base + tz] += 1;
                    tmp &= tmp - 1;
                }
            }
        }
        pops.push(pc);
        if pc > 0 {
            total_ones += pc as u64;
            n_pos += 1;
            if pc > max_pop {
                max_pop = pc;
            }
        }
    }

    if n_pos == 0 {
        out_keep_mask[..n].fill(1);
        return n;
    }

    // Naive reference backend (strictly sequential scalar 1T):
    if eff == BACKEND_NAIVE {
        let mut kept_ids: Vec<usize> = Vec::new();
        let mut kept_total = 0usize;
        for i in 0..n {
            let a = pops[i];
            if a == 0 {
                out_keep_mask[i] = 1;
                kept_total += 1;
                continue;
            }
            let ri = &masked[i * w..(i + 1) * w];
            let mut matched = false;
            for &j in &kept_ids {
                let b = pops[j];
                let rj = &masked[j * w..(j + 1) * w];
                let c = exact_inter_words(ri, rj);
                if spec.matches_counts(a, b, c) {
                    matched = true;
                    break;
                }
            }
            if matched {
                out_keep_mask[i] = 0;
            } else {
                out_keep_mask[i] = 1;
                kept_total += 1;
                kept_ids.push(i);
            }
        }
        return kept_total;
    }

    let use_simd = eff == BACKEND_OPT;
    let nt = resolve_threads(threads, eff);
    let eff_nt = if use_simd && n >= 256 {
        pool::effective_threads(nt)
    } else {
        1
    };

    let use_dense = m > 65535 || total_ones * 4 > (n as u64) * (m as u64);
    let mean_pop = ((total_ones / n_pos) as u32).max(1);
    let c_mid = spec.c_min(mean_pop, mean_pop);
    let use_csa = !use_dense
        && n >= 512
        && c_mid <= mean_pop
        && if use_simd {
            (mean_pop - c_mid + 1) > 6 && c_mid * 6 <= mean_pop * 5
        } else {
            (mean_pop - c_mid + 1) > 18 && c_mid * 3 < mean_pop * 2
        };

    // Helper for Phase 2 sequential batch-internal resolution (`new_kept` size <= 128):
    #[inline]
    fn matches_in_batch_kept(
        row_i: &[u64],
        a: u32,
        fold_i: Fold128,
        batch_kept: &[(usize, u32, Fold128)],
        masked: &[u64],
        w: usize,
        b_min: u32,
        b_max: u32,
        spec: MatchSpec,
        use_simd: bool,
    ) -> bool {
        for &(j, b, fold_j) in batch_kept.iter().rev() {
            if b < b_min || b > b_max {
                continue;
            }
            let c_min = spec.c_min(a, b);
            if c_min > a.min(b) || fold_i.upper_bound(&fold_j) < c_min {
                continue;
            }
            let row_j = &masked[j * w..(j + 1) * w];
            let hit = if use_simd {
                simd::verify_hamming_opt(row_i, row_j, a, b, c_min)
            } else {
                verify_hamming_early_stop(row_i, row_j, a, b, c_min)
            };
            if hit.is_some() {
                return true;
            }
        }
        false
    }

    if use_csa {
        let mut engine = IncrementalHybridCsa::new(&freqs, n, w, max_pop, use_simd);
        let mut kept_total = 0usize;

        if eff_nt <= 1 {
            with_bulk_scratch(|scratch| {
                for i in 0..n {
                    let a = pops[i];
                    if a == 0 {
                        out_keep_mask[i] = 1;
                        kept_total += 1;
                        continue;
                    }
                    let row = &masked[i * w..(i + 1) * w];
                    if engine.has_match(row, a, spec, use_simd, scratch) {
                        out_keep_mask[i] = 0;
                    } else {
                        out_keep_mask[i] = 1;
                        kept_total += 1;
                        engine.append(row, a);
                    }
                }
            });
            return kept_total;
        }

        // Exact Speculative Batched Parallel Sphere Exclusion (Hybrid CSA engine):
        // Uses `B = 64` so Phase 2 intra-batch resolution stays tiny (< 5 us) while Phase 1
        // amortizes persistent pool wakeup across 64 multi-tile AVX-512 CSA scans!
        const BATCH_SIZE: usize = 64;
        let mut pre_excl = vec![0u8; BATCH_SIZE];
        let mut batch_kept: Vec<(usize, u32, Fold128)> = Vec::with_capacity(BATCH_SIZE);
        let mut pos = 0usize;
        while pos < n {
            let end = (pos + BATCH_SIZE).min(n);
            let blen = end - pos;

            // Phase 1: parallel read-only pre-filter against existing kept tiles (once >= 1 full tile)
            if engine.kept_count >= 4096 && blen >= 16 {
                let eng_ref = &engine;
                let masked_ref = &masked;
                let pops_ref = &pops;
                let pe_ptr = pool::SyncMutPtr(pre_excl.as_mut_ptr());
                pool::parallel_run(eff_nt, |tid, cnt_t| {
                    let chunk = (blen + cnt_t - 1) / cnt_t;
                    let l0 = (tid * chunk).min(blen);
                    let l1 = (l0 + chunk).min(blen);
                    if l0 >= l1 {
                        return;
                    }
                    // SAFETY: `[l0..l1)` is strictly disjoint across `tid` and within `0..blen`.
                    let pe_slice = unsafe { pe_ptr.slice_mut(l0, l1 - l0) };
                    with_bulk_scratch(|scratch| {
                        for k in 0..(l1 - l0) {
                            let idx = pos + l0 + k;
                            let a = pops_ref[idx];
                            if a == 0 {
                                pe_slice[k] = 0;
                            } else {
                                let row = &masked_ref[idx * w..(idx + 1) * w];
                                pe_slice[k] = u8::from(eng_ref.has_match(row, a, spec, true, scratch));
                            }
                        }
                    });
                });
            } else {
                with_bulk_scratch(|scratch| {
                    for k in 0..blen {
                        let idx = pos + k;
                        let a = pops[idx];
                        if a == 0 || engine.kept_count == 0 {
                            pre_excl[k] = 0;
                        } else {
                            let row = &masked[idx * w..(idx + 1) * w];
                            pre_excl[k] = u8::from(engine.has_match(row, a, spec, true, scratch));
                        }
                    }
                });
            }

            // Phase 2: exact sequential resolution over survivors in ascending order
            batch_kept.clear();
            for k in 0..blen {
                let i = pos + k;
                if pre_excl[k] != 0 {
                    out_keep_mask[i] = 0;
                    continue;
                }
                let a = pops[i];
                if a == 0 {
                    out_keep_mask[i] = 1;
                    kept_total += 1;
                    continue;
                }
                let row = &masked[i * w..(i + 1) * w];
                let fold_i = Fold128::from_words(row, a);
                if !batch_kept.is_empty() {
                    let (b_min, b_max) = spec.popcount_window(a, max_pop);
                    if b_min <= b_max
                        && matches_in_batch_kept(
                            row, a, fold_i, &batch_kept, &masked, w, b_min, b_max, spec, true,
                        )
                    {
                        out_keep_mask[i] = 0;
                        continue;
                    }
                }
                out_keep_mask[i] = 1;
                kept_total += 1;
                batch_kept.push((i, a, fold_i));
            }

            // Phase 3: append newly kept molecules to kept tiles
            for &(i, a, _) in &batch_kept {
                engine.append(&masked[i * w..(i + 1) * w], a);
            }
            pos = end;
        }
        return kept_total;
    }

    // High-threshold / dense engine: Incremental Popcount-Bucketed Positional Prefix Index
    let mut engine = IncrementalPrefixIndex::new(&freqs, w, max_pop, spec, use_dense);
    let mut kept_total = 0usize;

    if eff_nt <= 1 {
        with_scratch(|scratch| {
            for i in 0..n {
                let a = pops[i];
                if a == 0 {
                    out_keep_mask[i] = 1;
                    kept_total += 1;
                    continue;
                }
                let row = &masked[i * w..(i + 1) * w];
                let fold = engine.permute_raw(row, &mut scratch.q_perm, &mut scratch.q_ranks);
                if engine.has_match_precomputed(
                    &scratch.q_perm,
                    &scratch.q_ranks,
                    fold,
                    a,
                    use_simd,
                    &mut scratch.bucket_order,
                    &mut scratch.seen_epoch,
                    &mut scratch.epoch,
                ) {
                    out_keep_mask[i] = 0;
                } else {
                    out_keep_mask[i] = 1;
                    kept_total += 1;
                    engine.append_precomputed(&scratch.q_perm, &scratch.q_ranks, fold, a);
                }
            }
        });
        return kept_total;
    }

    // Exact Speculative Batched Parallel Sphere Exclusion (Global Prefix Index):
    // Uses `B = 48` once `kept_count >= 2048` so intra-batch Phase 2 stays < 3 us while
    // Phase 1 scales across threads for large kept sets!
    const PREFIX_BATCH: usize = 48;
    let mut pre_excl = vec![0u8; PREFIX_BATCH];
    let mut batch_kept: Vec<(usize, u32, Fold128)> = Vec::with_capacity(PREFIX_BATCH);
    let mut pos = 0usize;
    while pos < n {
        if engine.kept_count < 2048 {
            // Fast zero-overhead sequential warmup while kept set is small:
            with_scratch(|scratch| {
                while pos < n && engine.kept_count < 2048 {
                    let i = pos;
                    pos += 1;
                    let a = pops[i];
                    if a == 0 {
                        out_keep_mask[i] = 1;
                        kept_total += 1;
                        continue;
                    }
                    let row = &masked[i * w..(i + 1) * w];
                    let fold = engine.permute_raw(row, &mut scratch.q_perm, &mut scratch.q_ranks);
                    if engine.has_match_precomputed(
                        &scratch.q_perm,
                        &scratch.q_ranks,
                        fold,
                        a,
                        true,
                        &mut scratch.bucket_order,
                        &mut scratch.seen_epoch,
                        &mut scratch.epoch,
                    ) {
                        out_keep_mask[i] = 0;
                    } else {
                        out_keep_mask[i] = 1;
                        kept_total += 1;
                        engine.append_precomputed(&scratch.q_perm, &scratch.q_ranks, fold, a);
                    }
                }
            });
            continue;
        }
        let end = (pos + PREFIX_BATCH).min(n);
        let blen = end - pos;

        if blen >= 16 {
            let eng_ref = &engine;
            let masked_ref = &masked;
            let pops_ref = &pops;
            let pe_ptr = pool::SyncMutPtr(pre_excl.as_mut_ptr());
            pool::parallel_run(eff_nt, |tid, cnt_t| {
                let chunk = (blen + cnt_t - 1) / cnt_t;
                let l0 = (tid * chunk).min(blen);
                let l1 = (l0 + chunk).min(blen);
                if l0 >= l1 {
                    return;
                }
                // SAFETY: `[l0..l1)` is strictly disjoint across `tid` and within `0..blen`.
                let pe_slice = unsafe { pe_ptr.slice_mut(l0, l1 - l0) };
                with_scratch(|scratch| {
                    for k in 0..(l1 - l0) {
                        let idx = pos + l0 + k;
                        let a = pops_ref[idx];
                        if a == 0 {
                            pe_slice[k] = 0;
                        } else {
                            let row = &masked_ref[idx * w..(idx + 1) * w];
                            let fold = eng_ref.permute_raw(row, &mut scratch.q_perm, &mut scratch.q_ranks);
                            pe_slice[k] = u8::from(eng_ref.has_match_precomputed(
                                &scratch.q_perm,
                                &scratch.q_ranks,
                                fold,
                                a,
                                true,
                                &mut scratch.bucket_order,
                                &mut scratch.seen_epoch,
                                &mut scratch.epoch,
                            ));
                        }
                    }
                });
            });
        } else {
            with_scratch(|scratch| {
                for k in 0..blen {
                    let idx = pos + k;
                    let a = pops[idx];
                    if a == 0 || engine.kept_count == 0 {
                        pre_excl[k] = 0;
                    } else {
                        let row = &masked[idx * w..(idx + 1) * w];
                        let fold = engine.permute_raw(row, &mut scratch.q_perm, &mut scratch.q_ranks);
                        pre_excl[k] = u8::from(engine.has_match_precomputed(
                            &scratch.q_perm,
                            &scratch.q_ranks,
                            fold,
                            a,
                            true,
                            &mut scratch.bucket_order,
                            &mut scratch.seen_epoch,
                            &mut scratch.epoch,
                        ));
                    }
                }
            });
        }

        batch_kept.clear();
        for k in 0..blen {
            let i = pos + k;
            if pre_excl[k] != 0 {
                out_keep_mask[i] = 0;
                continue;
            }
            let a = pops[i];
            if a == 0 {
                out_keep_mask[i] = 1;
                kept_total += 1;
                continue;
            }
            let row = &masked[i * w..(i + 1) * w];
            let fold_i = Fold128::from_words(row, a);
            if !batch_kept.is_empty() {
                let (b_min, b_max) = spec.popcount_window(a, max_pop);
                if b_min <= b_max
                    && matches_in_batch_kept(
                        row, a, fold_i, &batch_kept, &masked, w, b_min, b_max, spec, true,
                    )
                {
                    out_keep_mask[i] = 0;
                    continue;
                }
            }
            out_keep_mask[i] = 1;
            kept_total += 1;
            batch_kept.push((i, a, fold_i));
        }

        with_scratch(|scratch| {
            for &(i, a, _) in &batch_kept {
                engine.append_raw(&masked[i * w..(i + 1) * w], a, scratch);
            }
        });
        pos = end;
    }
    kept_total
}

// ============================================================================
// 4. C-ABI Exports (Zero-Copy `ctypes` Interface)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_has_match_c(
    ptr: *const TanimotoIndex,
    query: *const u64,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    strict: u32,
    backend: u32,
    _threads: u32,
) -> u8 {
    if ptr.is_null() {
        return 0;
    }
    let idx = &*ptr;
    if idx.w > 0 && query.is_null() {
        return 0;
    }
    let q = if idx.w == 0 {
        &[]
    } else {
        slice::from_raw_parts(query, idx.w)
    };
    let outcome = MatchSpec::classify(tau, num, den, use_rational != 0, strict != 0);
    u8::from(idx.has_match_outcome(q, outcome, backend))
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_batch_has_match_c(
    ptr: *const TanimotoIndex,
    queries: *const u64,
    n_queries: u32,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    strict: u32,
    out_mask: *mut u8,
    backend: u32,
    threads: u32,
) {
    let nq = n_queries as usize;
    if ptr.is_null() || nq == 0 || out_mask.is_null() {
        return;
    }
    let idx = &*ptr;
    if idx.w > 0 && queries.is_null() {
        slice::from_raw_parts_mut(out_mask, nq).fill(0);
        return;
    }
    let outcome = MatchSpec::classify(tau, num, den, use_rational != 0, strict != 0);
    match outcome {
        MatchOutcome::NeverMatches => {
            slice::from_raw_parts_mut(out_mask, nq).fill(0);
            return;
        }
        MatchOutcome::AlwaysMatches => {
            slice::from_raw_parts_mut(out_mask, nq).fill(u8::from(idx.n > 0));
            return;
        }
        MatchOutcome::Active(_) => {}
    }

    let sq = if idx.w == 0 {
        &[]
    } else {
        slice::from_raw_parts(queries, nq * idx.w)
    };
    let eff = resolve_backend(backend);
    let nt = resolve_threads(threads, eff);
    let eff_nt = pool::effective_threads(nt);

    if eff_nt > 1 && nq >= 4 {
        let mask_ptr = pool::SyncMutPtr(out_mask);
        pool::parallel_run(eff_nt, |tid, cnt_t| {
            let chunk = (nq + cnt_t - 1) / cnt_t;
            let r0 = (tid * chunk).min(nq);
            let r1 = (r0 + chunk).min(nq);
            if r0 >= r1 {
                return;
            }
            // SAFETY: `[r0..r1)` is strictly disjoint across `tid` and within `0..nq`.
            let m_slice = unsafe { mask_ptr.slice_mut(r0, r1 - r0) };
            for local in 0..(r1 - r0) {
                let qi = r0 + local;
                let q = if idx.w == 0 {
                    &[]
                } else {
                    &sq[qi * idx.w..(qi + 1) * idx.w]
                };
                m_slice[local] = u8::from(idx.has_match_outcome(q, outcome, eff));
            }
        });
        return;
    }

    let smask = slice::from_raw_parts_mut(out_mask, nq);
    for qi in 0..nq {
        let q = if idx.w == 0 {
            &[]
        } else {
            &sq[qi * idx.w..(qi + 1) * idx.w]
        };
        smask[qi] = u8::from(idx.has_match_outcome(q, outcome, eff));
    }
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_sphere_exclude_c(
    fps: *const u64,
    n: u32,
    n_bits: u32,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    strict: u32,
    out_keep_mask: *mut u8,
    backend: u32,
    threads: u32,
) -> u32 {
    let nu = n as usize;
    if nu == 0 || out_keep_mask.is_null() {
        return 0;
    }
    let w = words_for_bits(n_bits);
    let smask = slice::from_raw_parts_mut(out_keep_mask, nu);
    if w > 0 && fps.is_null() {
        smask.fill(0);
        return 0;
    }
    let sfps = if w == 0 {
        &[]
    } else {
        slice::from_raw_parts(fps, nu * w)
    };
    sphere_exclude_mt(
        sfps,
        nu,
        n_bits,
        tau,
        num,
        den,
        use_rational != 0,
        strict != 0,
        backend,
        threads,
        smask,
    ) as u32
}

/// Inverted `|L| >> |E|` library exclusion on a pre-indexed library `TanimotoIndex`.
/// Writes a 1-bit-per-molecule `excluded` bitset into `out_excluded_bits[0..(N+63)/64]`
/// (bit `i` = `1` iff library molecule `i` matches ANY molecule in `excl_fps[0..n_excl]`).
/// Returns the total number of excluded library molecules.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn tanimoto_index_filter_library_c(
    ptr: *const TanimotoIndex,
    excl_fps: *const u64,
    n_excl: u32,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    strict: u32,
    out_excluded_bits: *mut u64,
    out_bits_len: usize,
    backend: u32,
    threads: u32,
) -> u32 {
    if ptr.is_null() || out_excluded_bits.is_null() {
        return 0;
    }
    let idx = &*ptr;
    let req_words = (idx.n + 63) / 64;
    if req_words == 0 || out_bits_len < req_words {
        return 0;
    }
    let out_bits = slice::from_raw_parts_mut(out_excluded_bits, req_words);
    let ne = n_excl as usize;
    if ne > 0 && idx.w > 0 && excl_fps.is_null() {
        out_bits.fill(0);
        return 0;
    }
    let sexcl = if ne == 0 || idx.w == 0 {
        &[]
    } else {
        slice::from_raw_parts(excl_fps, ne * idx.w)
    };
    idx.filter_library_bitset(
        sexcl,
        ne,
        tau,
        num,
        den,
        use_rational != 0,
        strict != 0,
        out_bits,
        backend,
        threads,
    ) as u32
}
