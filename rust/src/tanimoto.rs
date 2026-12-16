//! Provably Exact, High-Performance Tanimoto Similarity Engine in Native Rust.
//!
//! Directly implements the Lean-4-verified algorithms and theorems in:
//! - `ApproxMces/TanimotoCore.lean`:
//!     * Exact RDKit semantics (`T(∅, ∅) = 0.0`, `T(∅, B) = T(A, ∅) = 0.0`).
//!     * Division-free cross-multiplication (`tanimoto_cross_mul_iff`, `minInter_iff`,
//!       `minInterGt_iff`, `hamming_budget_minInter_iff`, `tanimoto_order_cross_mul_iff`).
//!     * Arbitrary bit-permutation invariance (`bitPerm_tanimoto_invariant`).
//! - `ApproxMces/TanimotoMetric.lean`:
//!     * Lipkus triangle inequality (`lipkus_triangle_inequality`, `lipkus_reverse_triangle_inequality`).
//!     * Division-free multi-pivot threshold & Top-K pruning (`multi_pivot_threshold_prune_sound`,
//!       `pivot_topk_prune_sound`).
//! - `ApproxMces/TanimotoPruning.lean`:
//!     * Stage 0: Swamidass-Baldi tight popcount window & Best-First Top-K global stop
//!       (`popcount_window_necessary`, `popcount_bucket_topk_stop`).
//!     * Stage 1: Frequency-ordered positional prefix inverted index with descending `rem_B`
//!       early stop (`positional_prefix_filter_complete`, `threshold_prefix_index_complete`).
//!     * Stage 2: OR-Fold collision-slack upper bound (`orFold_collision_slack_bound`,
//!       `orFold_prune_sound`).
//!     * Stage 3: Two-sided Hamming-budget dynamic early stop (`hamming_early_stop_minInter_sound`).
//!     * Stage 4: End-to-end 5-stage soundness & completeness (`unified_threshold_pipeline_exact`).
//! - `ApproxMces/TanimotoBulk.lean`:
//!     * Packed 64-bit word ops & non-zero word projection (`packed_inter_exact`,
//!       `query_nonzero_words_exact`, `word_occupancy_skip_exact`).
//!     * Hardware 128-bit parity OR-fold bound (`packed_orFold128_bound`).
//!     * Word-granular two-sided Hamming early stop (`word_prefix_hamming_early_stop`).
//!     * Vertical CSA 3:2 bit-plane bulk accumulation (`csa_halfAdder_exact`, `csa_fullAdder_exact`,
//!       `csaFullCarryFast_eq`, `bitSliced_addPlane_exact`, `bitSliced_addTwoPlanes_csa_exact`,
//!       `bitPlane_csa_bulk_exact`).
//!     * Executable CSR posting-list scatter & optimal frequency-ordered Hybrid Bit-Plane +
//!       Sparse Tail Bulk / All-Pairs engine (`postingList_accum_exact`,
//!       `hybrid_freq_split_bulk_exact`, `allPairs_symmetry_diag_and_zero`,
//!       `freq_ordered_split_optimal`).

#[path = "tanimoto_simd.rs"]
pub(crate) mod simd;
use crate::tanimoto_pool as pool;
#[path = "tanimoto_exclude.rs"]
mod exclude;

pub use exclude::{
    min_inter_f64_gt, min_inter_rational_gt, sphere_exclude_mt, tanimoto_index_batch_has_match_c,
    tanimoto_index_filter_library_c, tanimoto_index_has_match_c, tanimoto_sphere_exclude_c,
};
pub(crate) use exclude::{MatchOutcome, MatchSpec};

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Mutex, OnceLock};

/// Execution backend selector for apples-to-apples benchmarking & differential verification.
pub const BACKEND_AUTO: u32 = 0;
pub const BACKEND_NAIVE: u32 = 1;
pub const BACKEND_ALGO: u32 = 2;
pub const BACKEND_OPT: u32 = 3;

#[inline(always)]
pub(crate) fn resolve_backend(backend: u32) -> u32 {
    if backend == BACKEND_AUTO {
        BACKEND_OPT
    } else {
        backend
    }
}

static CACHED_PARALLELISM: OnceLock<usize> = OnceLock::new();

#[inline(always)]
pub(crate) fn resolve_threads(threads: u32, eff_backend: u32) -> usize {
    // Keep pure scalar `naive` and `algo` backends strictly single-threaded so pure
    // algorithmic timings are never conflated with multi-threading.
    if eff_backend != BACKEND_OPT || threads == 1 {
        return 1;
    }
    if threads == 0 {
        // Cache `available_parallelism()` once: on Linux it reads `/proc` & `/sys/fs/cgroup`
        // (~15-35 us per call!), which would otherwise dominate sub-50us queries!
        *CACHED_PARALLELISM.get_or_init(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        })
    } else {
        threads as usize
    }
}

/// Pad tile word width to a multiple of 8 `u64` words (512 bits = 1 AVX-512 ZMM register / cache line).
#[inline(always)]
fn tile_padded_words(t_len: usize) -> usize {
    (((t_len + 63) / 64) + 7) & !7usize
}

/// Number of targets per L1-resident tile in the Hybrid Bit-Plane CSA + Sparse Tail engine.
const TILE_SIZE: usize = 4096;

/// Number of Lipkus metric pivots stored per molecule.
const NUM_PIVOTS: usize = 8;

/// 4-bit nibble -> 4 packed `u16` lanes (1 bit per lane) for branchless SWAR bit-slice unpacking.
const LUT4: [u64; 16] = [
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x0000_0000_0001_0000,
    0x0000_0000_0001_0001,
    0x0000_0001_0000_0000,
    0x0000_0001_0000_0001,
    0x0000_0001_0001_0000,
    0x0000_0001_0001_0001,
    0x0001_0000_0000_0000,
    0x0001_0000_0000_0001,
    0x0001_0000_0001_0000,
    0x0001_0000_0001_0001,
    0x0001_0001_0000_0000,
    0x0001_0001_0000_0001,
    0x0001_0001_0001_0000,
    0x0001_0001_0001_0001,
];

/// Mask for the final `u64` word of an `n_bits`-wide packed fingerprint.
#[inline(always)]
pub fn tail_word_mask(n_bits: u32) -> u64 {
    let rem = n_bits & 63;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

/// Number of `u64` words required to store `n_bits` bits.
#[inline(always)]
pub fn words_for_bits(n_bits: u32) -> usize {
    ((n_bits as usize) + 63) / 64
}

/// Exact RDKit Tanimoto formula (`TanimotoCore.lean`):
/// `T(A, B) = 0.0` if `a == 0 || b == 0` (including `T(∅, ∅) = 0.0`),
/// else `(c as f64) / ((a + b - c) as f64)`.
#[inline(always)]
pub fn tanimoto_f64_from_counts(a: u32, b: u32, c: u32) -> f64 {
    if c == 0 {
        0.0
    } else {
        (c as f64) / ((a + b - c) as f64)
    }
}

/// Exact popcount of a packed fingerprint of `n_bits` bits (`packed_popcount_exact`).
#[inline]
pub fn popcount_packed(fp: &[u64], n_bits: u32) -> u32 {
    let w = fp.len();
    if w == 0 || n_bits == 0 {
        return 0;
    }
    let mut s = 0u32;
    for &word in &fp[..w - 1] {
        s += word.count_ones();
    }
    s += (fp[w - 1] & tail_word_mask(n_bits)).count_ones();
    s
}

/// Exact pairwise Tanimoto similarity (scalar reference, `packed_inter_exact`).
#[inline]
pub fn tanimoto_pairwise_scalar(a: &[u64], b: &[u64], n_bits: u32) -> f64 {
    let w = a.len();
    if w == 0 || n_bits == 0 {
        return 0.0;
    }
    let mask = tail_word_mask(n_bits);
    let mut pa = 0u32;
    let mut pb = 0u32;
    let mut pc = 0u32;
    for i in 0..(w - 1) {
        let wa = a[i];
        let wb = b[i];
        pa += wa.count_ones();
        pb += wb.count_ones();
        pc += (wa & wb).count_ones();
    }
    let wa = a[w - 1] & mask;
    let wb = b[w - 1] & mask;
    pa += wa.count_ones();
    pb += wb.count_ones();
    pc += (wa & wb).count_ones();
    tanimoto_f64_from_counts(pa, pb, pc)
}

// ============================================================================
// Exact Integer / Rational & Zero-ULP IEEE-754 Boundary Helpers
// (`TanimotoCore.lean`: `minInter_iff`, `minInterGt_iff`, `popcount_window_necessary`)
// ============================================================================

/// Exact integer ceiling `minInter(a, b, p, q) = ceil(p * (a + b) / (p + q))` in `u128`.
/// Matches `ApproxMces.minInter` (`minInter_iff`) with zero overflow.
#[inline(always)]
pub fn min_inter_rational(a: u32, b: u32, p: u64, q: u64) -> u32 {
    let p128 = p as u128;
    let q128 = q as u128;
    let ab128 = (a as u128) + (b as u128);
    let den = p128 + q128;
    if den == 0 {
        return 0;
    }
    let num = p128 * ab128;
    if num == 0 {
        return 0;
    }
    let val = (num + den - 1) / den;
    if val > (u32::MAX as u128) {
        u32::MAX
    } else {
        val as u32
    }
}

/// Exact `c_min` for IEEE-754 `f64` threshold `0.0 < tau <= 1.0`, guaranteeing 0-ULP equivalence:
/// for all `c in 0..=min(a, b)`, `(c as f64) / ((a + b - c) as f64) >= tau  <==>  c >= c_min_f64(a, b, tau)`.
/// Returns `min(a, b) + 1` if no intersection `c <= min(a, b)` satisfies the threshold.
#[inline]
pub fn min_inter_f64(a: u32, b: u32, tau: f64) -> u32 {
    let min_ab = a.min(b);
    if min_ab == 0 {
        return 1;
    }
    let ab = (a as u64) + (b as u64);
    // Quick check at maximum possible overlap `min_ab`:
    if (min_ab as f64) / ((ab - (min_ab as u64)) as f64) < tau {
        return min_ab + 1;
    }
    // Initial float estimate (within +-1 of exact IEEE-754 boundary):
    let est = ((tau * (ab as f64)) / (1.0 + tau)).ceil();
    let mut c = if est <= 1.0 {
        1u32
    } else if est >= (min_ab as f64) {
        min_ab
    } else {
        est as u32
    };
    // Exact monotone IEEE-754 boundary adjustment:
    while c > 1 && ((c - 1) as f64) / ((ab - ((c - 1) as u64)) as f64) >= tau {
        c -= 1;
    }
    while c <= min_ab && (c as f64) / ((ab - (c as u64)) as f64) < tau {
        c += 1;
    }
    c
}

/// Exact Stage 0 Swamidass-Baldi popcount window `[b_min, b_max]` (`popcount_window_necessary`).
#[derive(Debug, Clone, Copy)]
enum ThresholdSpec {
    /// Exact rational `p / q` with `0 < p <= q`.
    Rational { p: u64, q: u64 },
    /// Exact IEEE-754 `f64` threshold `0.0 < tau <= 1.0`, plus conservative rational `(p_lo, q_lo)`
    /// with `p_lo / q_lo <= next_down(tau)` for provably sound Lipkus pivot pruning.
    Float { tau: f64, piv_p: u64, piv_q: u64 },
}

impl ThresholdSpec {
    #[inline]
    fn from_float(tau: f64) -> Self {
        // Sound rational lower bound for Lipkus pivot pruning:
        // round_f64(c / u) >= tau ==> c / u > next_down(tau) >= piv_p / piv_q.
        let tau_lo = f64::from_bits(tau.to_bits().saturating_sub(1));
        const Q: u64 = 1u64 << 30;
        let piv_p = (tau_lo * (Q as f64)).floor().clamp(0.0, Q as f64) as u64;
        ThresholdSpec::Float {
            tau,
            piv_p,
            piv_q: Q,
        }
    }

    #[inline]
    fn popcount_window(&self, a: u32, max_pop: u32) -> (u32, u32) {
        if a == 0 || max_pop == 0 {
            return (1, 0); // empty window
        }
        match *self {
            ThresholdSpec::Rational { p, q } => {
                let a128 = a as u128;
                let p128 = p as u128;
                let q128 = q as u128;
                let b_min_128 = (p128 * a128 + q128 - 1) / q128;
                let b_max_128 = (q128 * a128) / p128;
                let b_min = b_min_128.min((max_pop as u128) + 1) as u32;
                let b_max = b_max_128.min(max_pop as u128) as u32;
                (b_min.max(1), b_max)
            }
            ThresholdSpec::Float { tau, .. } => {
                // Exact IEEE-754 tightest window:
                // For b <= a: max possible T is (b as f64) / (a as f64) >= tau.
                let af = a as f64;
                let mut b_min = ((tau * af).floor() as u32).clamp(1, a);
                while b_min > 1 && ((b_min - 1) as f64) / af >= tau {
                    b_min -= 1;
                }
                while b_min <= a && (b_min as f64) / af < tau {
                    b_min += 1;
                }
                // For b >= a: max possible T is (a as f64) / (b as f64) >= tau.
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
        }
    }

    #[inline(always)]
    fn c_min(&self, a: u32, b: u32) -> u32 {
        match *self {
            ThresholdSpec::Rational { p, q } => min_inter_rational(a, b, p, q),
            ThresholdSpec::Float { tau, .. } => min_inter_f64(a, b, tau),
        }
    }

    /// Sound rational `(p, q)` with `0 < p <= q` for Lipkus pivot pruning (`multi_pivot_threshold_prune_sound`).
    /// Returns `None` if pivot pruning should be skipped (e.g., `tau < 2^-30`).
    #[inline(always)]
    fn pivot_rational(&self) -> Option<(u64, u64)> {
        match *self {
            ThresholdSpec::Rational { p, q } if p > 0 && p <= q => Some((p, q)),
            ThresholdSpec::Float { piv_p, piv_q, .. } if piv_p > 0 && piv_p <= piv_q => {
                Some((piv_p, piv_q))
            }
            _ => None,
        }
    }
}

/// Exact 128-bit parity OR-fold sketch (`packed_orFold128_bound`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct Fold128 {
    pub(crate) even: u64,
    pub(crate) odd: u64,
    pub(crate) slack: u32,
    pub(crate) _pad: u32,
}

impl Fold128 {
    #[inline]
    pub(crate) fn from_words(words: &[u64], pop: u32) -> Self {
        let mut even = 0u64;
        let mut odd = 0u64;
        let mut i = 0usize;
        let w = words.len();
        while i + 1 < w {
            even |= words[i];
            odd |= words[i + 1];
            i += 2;
        }
        if i < w {
            even |= words[i];
        }
        let fold_pop = even.count_ones() + odd.count_ones();
        Fold128 {
            even,
            odd,
            slack: pop.saturating_sub(fold_pop),
            _pad: 0,
        }
    }

    /// Provably sound upper bound on `|A ∩ B|` (`packed_orFold128_bound`):
    /// `|A ∩ B| <= popcnt(eA & eB) + popcnt(oA & oB) + min(slackA, slackB)`.
    #[inline(always)]
    pub(crate) fn upper_bound(&self, other: &Fold128) -> u32 {
        (self.even & other.even).count_ones()
            + (self.odd & other.odd).count_ones()
            + self.slack.min(other.slack)
    }
}

/// Posting entry in the Positional Popcount-Bucketed Prefix Inverted Index
/// (`positional_prefix_filter_complete`, `threshold_prefix_index_complete`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct Posting {
    pub(crate) rem: u32,
    pub(crate) id: u32,
}

/// Lipkus multi-pivot pruning check (`multi_pivot_threshold_prune_sound`, `pivot_topk_prune_sound`).
/// Returns `true` iff candidate `B` is PROVABLY below threshold `p / q` (safe to reject!).
///
/// Exact integer inequality: `(q - p) * u_AP * u_BP < q * |c_AP * u_BP - c_BP * u_AP|`.
/// Uses fast `u64` path when guaranteed overflow-free (`n_bits <= 32768 && q <= (1 << 30)`),
/// with exact `u128` fallback for arbitrarily large bitsets/denominators.
#[inline(always)]
fn pivot_prunes(
    q_piv: &[(u32, u32)],
    b_piv: &[(u32, u32)],
    p: u64,
    q: u64,
    u64_safe: bool,
) -> bool {
    if u64_safe {
        let qmp = q - p;
        for r in 0..q_piv.len() {
            let (c_ap, u_ap) = q_piv[r];
            let (c_bp, u_bp) = b_piv[r];
            let u_ap64 = u_ap as u64;
            let u_bp64 = u_bp as u64;
            let lhs = qmp * u_ap64 * u_bp64;
            let diff = ((c_ap as u64) * u_bp64).abs_diff((c_bp as u64) * u_ap64);
            if lhs < q * diff {
                return true;
            }
        }
        return false;
    }
    let qmp = (q - p) as u128;
    let q128 = q as u128;
    for r in 0..q_piv.len() {
        let (c_ap, u_ap) = q_piv[r];
        let (c_bp, u_bp) = b_piv[r];
        let lhs = qmp * (u_ap as u128) * (u_bp as u128);
        let t1 = (c_ap as u128) * (u_bp as u128);
        let t2 = (c_bp as u128) * (u_ap as u128);
        let diff = t1.abs_diff(t2);
        if lhs < q128 * diff {
            return true;
        }
    }
    false
}

/// Two-sided Hamming-budget exact verification (`word_prefix_hamming_early_stop`,
/// `hamming_budget_minInter_iff`, `symDiff_add_two_inter`).
///
/// Scans words from `W-1` down to `0` (concentrated high-frequency words first!)
/// accumulating `h += (A[w] ^ B[w]).count_ones()`.
/// Aborts immediately as soon as `h > h_max = a + b - 2 * c_min`.
/// If it survives, returns `Some(c)` where `c = (a + b - h) / 2 >= c_min` exactly!
#[inline]
pub(crate) fn verify_hamming_early_stop(
    a_words: &[u64],
    b_words: &[u64],
    a_pop: u32,
    b_pop: u32,
    c_min: u32,
) -> Option<u32> {
    let ab = a_pop + b_pop;
    let two_c_min = 2u32.saturating_mul(c_min);
    if ab < two_c_min {
        return None;
    }
    let h_max = ab - two_c_min;
    let mut h = 0u32;
    let mut w = a_words.len();
    // Unrolled 2-word early-stop check from high-frequency words downwards:
    while w >= 2 {
        w -= 2;
        h += (a_words[w + 1] ^ b_words[w + 1]).count_ones();
        h += (a_words[w] ^ b_words[w]).count_ones();
        if h > h_max {
            return None;
        }
    }
    if w == 1 {
        h += (a_words[0] ^ b_words[0]).count_ones();
        if h > h_max {
            return None;
        }
    }
    Some((ab - h) >> 1)
}

/// Exact intersection count between two permuted fingerprints (no early stop).
#[inline(always)]
pub(crate) fn exact_inter_words(a_words: &[u64], b_words: &[u64]) -> u32 {
    let mut c = 0u32;
    for i in 0..a_words.len() {
        c += (a_words[i] & b_words[i]).count_ones();
    }
    c
}

// ============================================================================
// Hybrid Bit-Plane CSA + Tiled CSR Sparse Posting Bulk / All-Pairs Engine
// (`TanimotoBulk.lean`: `bitPlane_csa_bulk_exact`, `postingList_accum_exact`,
//  `hybrid_freq_split_bulk_exact`, `freq_ordered_split_optimal`)
// ============================================================================

/// Scalar Half-Adder (`csa_halfAdder_exact`).
#[inline(always)]
fn csa_ha(a: u64, b: u64) -> (u64, u64) {
    (a ^ b, a & b)
}

/// Scalar 5-op Full-Adder (`csa_fullAdder_exact`, `csaFullCarryFast_eq`).
#[inline(always)]
fn csa_fa(a: u64, b: u64, c: u64) -> (u64, u64) {
    let t = a ^ b;
    (t ^ c, (a & b) | (t & c))
}

/// Ripple-add a carry word into bit slices `slices[start..]` (`bitSliced_addPlane_exact`).
#[inline(always)]
fn ripple_add_from(slices: &mut [u64; 16], start: usize, mut carry: u64, depth: &mut usize) {
    let mut d = start;
    while carry != 0 {
        let (s, c) = csa_ha(slices[d], carry);
        slices[d] = s;
        carry = c;
        d += 1;
    }
    if d > *depth {
        *depth = d;
    }
}

/// Pure scalar vertical Harley-Seal CSA 3:2 bit-plane accumulation for a single 64-target word
/// (`csa_fullAdder_exact`, `bitSliced_addTwoPlanes_csa_exact`, `bitPlane_csa_bulk_exact`).
///
/// Accumulates `plane_ptrs.len()` active bit-planes (each pointing to a contiguous slice of
/// `tile_words` `u64` words) at word offset `w_idx`, then unpacks 64 exact intersection counts
/// into `counts[w_idx * 64 .. (w_idx + 1) * 64]`.
#[inline]
fn csa_word_scalar(
    planes_data: &[u64],
    active_plane_offsets: &[usize],
    w_idx: usize,
    counts: &mut [u16; TILE_SIZE],
) {
    let m = active_plane_offsets.len();
    if m == 0 {
        let base = w_idx * 64;
        counts[base..base + 64].fill(0);
        return;
    }

    let mut slices = [0u64; 16];
    let mut depth = 0usize;
    let mut idx = 0usize;

    // Harley-Seal 8-plane blocks: 7 Full-Adders + 1 ripple at bit 3 (< 5 ops per plane!)
    while idx + 8 <= m {
        let p0 = planes_data[active_plane_offsets[idx] + w_idx];
        let p1 = planes_data[active_plane_offsets[idx + 1] + w_idx];
        let p2 = planes_data[active_plane_offsets[idx + 2] + w_idx];
        let p3 = planes_data[active_plane_offsets[idx + 3] + w_idx];
        let p4 = planes_data[active_plane_offsets[idx + 4] + w_idx];
        let p5 = planes_data[active_plane_offsets[idx + 5] + w_idx];
        let p6 = planes_data[active_plane_offsets[idx + 6] + w_idx];
        let p7 = planes_data[active_plane_offsets[idx + 7] + w_idx];

        let (b0, c1a) = csa_fa(slices[0], p0, p1);
        let (b0, c1b) = csa_fa(b0, p2, p3);
        let (b1, c2a) = csa_fa(slices[1], c1a, c1b);

        let (b0, c1c) = csa_fa(b0, p4, p5);
        let (b0, c1d) = csa_fa(b0, p6, p7);
        let (b1, c2b) = csa_fa(b1, c1c, c1d);

        let (b2, c3) = csa_fa(slices[2], c2a, c2b);
        slices[0] = b0;
        slices[1] = b1;
        slices[2] = b2;
        if depth < 3 {
            depth = 3;
        }
        if c3 != 0 {
            ripple_add_from(&mut slices, 3, c3, &mut depth);
        }
        idx += 8;
    }

    // Remaining pairs via `csaAddTwoPlanes` (`bitSliced_addTwoPlanes_csa_exact`):
    while idx + 2 <= m {
        let x = planes_data[active_plane_offsets[idx] + w_idx];
        let y = planes_data[active_plane_offsets[idx + 1] + w_idx];
        let (b0, c1) = csa_fa(slices[0], x, y);
        slices[0] = b0;
        if depth < 1 {
            depth = 1;
        }
        if c1 != 0 {
            ripple_add_from(&mut slices, 1, c1, &mut depth);
        }
        idx += 2;
    }

    // Final odd plane via `rippleAddPlane` (`bitSliced_addPlane_exact`):
    if idx < m {
        let x = planes_data[active_plane_offsets[idx] + w_idx];
        if x != 0 {
            ripple_add_from(&mut slices, 0, x, &mut depth);
        }
    }

    // Branchless 4-lane SWAR nibble unpacking (`laneVal`):
    let base = w_idx * 64;
    if depth == 0 {
        counts[base..base + 64].fill(0);
        return;
    }
    for nib in 0..16 {
        let sh = nib * 4;
        let mut acc = 0u64;
        for d in 0..depth {
            acc |= LUT4[((slices[d] >> sh) & 15) as usize] << d;
        }
        let dst = base + sh;
        counts[dst] = acc as u16;
        counts[dst + 1] = (acc >> 16) as u16;
        counts[dst + 2] = (acc >> 32) as u16;
        counts[dst + 3] = (acc >> 48) as u16;
    }
}

/// Standalone Hybrid Bit-Plane CSA + Tiled CSR Sparse Posting Bulk Engine.
/// Embedded inside `TanimotoIndex` and also constructible on the fly for `all_pairs_tanimoto`.
struct HybridBulkEngine {
    n: usize,
    n_bits: u32,
    w: usize,
    /// When `true`, dataset is dense (or `n_bits > 65535`); fall back to packed word AND+POPCNT.
    use_dense: bool,
    /// Original-order popcounts `popcounts[0..n]`.
    popcounts: Vec<u32>,
    /// Compact `u16` popcounts (populated when `!use_dense`, i.e., `n_bits <= 65535`) for SIMD loads.
    popcounts_u16: Vec<u16>,
    max_pop: u32,
    /// Raw original-order masked fingerprints (used when `use_dense == true`).
    raw_fps: Vec<u64>,
    /// Number of high-frequency bits assigned to transposed bit-planes (`U_plane`).
    _n_planes: usize,
    /// Number of rare active bits assigned to CSR sparse postings (`U_sparse`).
    n_sparse: usize,
    /// Map `orig_bit -> plane_id` (or `u32::MAX` if not a plane bit).
    orig_to_plane: Vec<u32>,
    /// Map `orig_bit -> sparse_id` (or `u32::MAX` if not a sparse bit).
    orig_to_sparse: Vec<u32>,
    /// Number of tiles `ceil(n / TILE_SIZE)`.
    n_tiles: usize,
    /// Minimum positive popcount per tile (0 if all targets in tile are empty).
    tile_min_pop: Vec<u32>,
    /// Tile-major bit-plane storage:
    /// For tile `t`, `tile_words = (tile_len + 63) / 64`, plane `p` is at
    /// `plane_tile_base[t] + p * tile_words .. + tile_words`.
    plane_tile_base: Vec<usize>,
    planes_data: Vec<u64>,
    /// Tile-major CSR sparse postings (when `sparse_tiled == true`), storing tile-local `u16` offsets.
    sparse_tiled: bool,
    sparse_offsets: Vec<u32>,
    sparse_postings_u16: Vec<u16>,
    /// Global CSR sparse postings fallback (when `n_tiles * n_sparse` would be too large).
    sparse_postings_u32: Vec<u32>,
}

impl HybridBulkEngine {
    /// Build the Hybrid Bulk Engine in O(total set bits) time.
    /// Splits bits at frequency cutoff `freq * 64 >= n` (`freq_ordered_split_optimal`).
    fn build(fps: &[u64], n: usize, n_bits: u32, freqs_opt: Option<&[u32]>, pops_opt: Option<&[u32]>) -> Self {
        let w = words_for_bits(n_bits);
        let m = n_bits as usize;
        let mask = tail_word_mask(n_bits);

        let mut popcounts = Vec::with_capacity(n);
        let mut freqs = Vec::new();
        let freqs_slice: &[u32] = if let (Some(f), Some(p)) = (freqs_opt, pops_opt) {
            popcounts.extend_from_slice(p);
            f
        } else {
            freqs.resize(m, 0u32);
            for i in 0..n {
                let row = &fps[i * w..(i + 1) * w];
                let mut pc = 0u32;
                for wi in 0..w {
                    let mut word = row[wi];
                    if wi + 1 == w {
                        word &= mask;
                    }
                    pc += word.count_ones();
                    let bit_base = wi * 64;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        freqs[bit_base + tz] += 1;
                        word &= word - 1;
                    }
                }
                popcounts.push(pc);
            }
            &freqs
        };

        let total_ones: u64 = popcounts.iter().map(|&p| p as u64).sum();
        let max_pop = popcounts.iter().copied().max().unwrap_or(0);
        // Use hybrid bit-plane + sparse when sparse (`mean_popcount * 4 <= n_bits`), `n > 0`, `n_bits <= 65535`:
        let use_dense = n == 0
            || m == 0
            || m > 65535
            || (total_ones * 4 > (n as u64) * (m as u64));

        if use_dense {
            let mut raw_fps = vec![0u64; n * w];
            for i in 0..n {
                let src = &fps[i * w..(i + 1) * w];
                let dst = &mut raw_fps[i * w..(i + 1) * w];
                dst.copy_from_slice(src);
                if w > 0 {
                    dst[w - 1] &= mask;
                }
            }
            return HybridBulkEngine {
                n,
                n_bits,
                w,
                use_dense: true,
                popcounts,
                popcounts_u16: Vec::new(),
                max_pop,
                raw_fps,
                _n_planes: 0,
                n_sparse: 0,
                orig_to_plane: Vec::new(),
                orig_to_sparse: Vec::new(),
                n_tiles: 0,
                tile_min_pop: Vec::new(),
                plane_tile_base: Vec::new(),
                planes_data: Vec::new(),
                sparse_tiled: false,
                sparse_offsets: Vec::new(),
                sparse_postings_u16: Vec::new(),
                sparse_postings_u32: Vec::new(),
            };
        }

        let popcounts_u16: Vec<u16> = popcounts.iter().map(|&p| p as u16).collect();

        // Partition bits by frequency (`freq_ordered_split_optimal`):
        // Bits with `freq * 64 >= n` (>= 1.56% density -> >= 64 hits per 4096-target tile)
        // go to 512-bit-aligned bit-planes; remaining rare active bits go to sparse CSR postings.
        let mut orig_to_plane = vec![u32::MAX; m];
        let mut orig_to_sparse = vec![u32::MAX; m];
        let mut n_planes = 0usize;
        let mut n_sparse = 0usize;
        let n64 = n as u64;
        for bit in 0..m {
            let f = freqs_slice[bit] as u64;
            if f == 0 {
                continue;
            }
            if f * 64 >= n64 {
                orig_to_plane[bit] = n_planes as u32;
                n_planes += 1;
            } else {
                orig_to_sparse[bit] = n_sparse as u32;
                n_sparse += 1;
            }
        }

        let n_tiles = (n + TILE_SIZE - 1) / TILE_SIZE;
        let mut tile_min_pop = Vec::with_capacity(n_tiles);
        let mut plane_tile_base = Vec::with_capacity(n_tiles + 1);
        let mut total_plane_words = 0usize;
        for t in 0..n_tiles {
            plane_tile_base.push(total_plane_words);
            let t_start = t * TILE_SIZE;
            let t_len = (n - t_start).min(TILE_SIZE);
            let mut min_p = u32::MAX;
            for &p in &popcounts[t_start..t_start + t_len] {
                if p > 0 && p < min_p {
                    min_p = p;
                }
            }
            tile_min_pop.push(if min_p == u32::MAX { 0 } else { min_p });
            let tw = tile_padded_words(t_len);
            total_plane_words += n_planes * tw;
        }
        plane_tile_base.push(total_plane_words);

        let mut planes_data = vec![0u64; total_plane_words];

        // Choose tile-major CSR (`u16` local offsets) vs global CSR (`u32`) for sparse bits:
        let sparse_tiled = n_sparse > 0 && n_tiles.saturating_mul(n_sparse) <= 4_000_000;

        let mut sparse_offsets = Vec::new();
        let mut sparse_postings_u16 = Vec::new();
        let mut sparse_postings_u32 = Vec::new();

        if n_sparse > 0 && sparse_tiled {
            let num_cells = n_tiles * n_sparse;
            let mut counts = vec![0u32; num_cells];
            // Pass 1: fill bit-planes AND count sparse postings per (tile, sparse_id):
            for t in 0..n_tiles {
                let t_start = t * TILE_SIZE;
                let t_len = (n - t_start).min(TILE_SIZE);
                let tw = tile_padded_words(t_len);
                let p_base = plane_tile_base[t];
                let s_cell_base = t * n_sparse;
                for local in 0..t_len {
                    let row = &fps[(t_start + local) * w..(t_start + local + 1) * w];
                    let word_off = local >> 6;
                    let bit_mask = 1u64 << (local & 63);
                    for wi in 0..w {
                        let mut word = row[wi];
                        if wi + 1 == w {
                            word &= mask;
                        }
                        let bit_base = wi * 64;
                        while word != 0 {
                            let tz = word.trailing_zeros() as usize;
                            let bit = bit_base + tz;
                            let pid = orig_to_plane[bit];
                            if pid != u32::MAX {
                                planes_data[p_base + (pid as usize) * tw + word_off] |= bit_mask;
                            } else {
                                let sid = orig_to_sparse[bit];
                                if sid != u32::MAX {
                                    counts[s_cell_base + sid as usize] += 1;
                                }
                            }
                            word &= word - 1;
                        }
                    }
                }
            }
            // Prefix sums for CSR offsets:
            sparse_offsets.resize(num_cells + 1, 0u32);
            let mut acc = 0u32;
            for i in 0..num_cells {
                sparse_offsets[i] = acc;
                acc += counts[i];
            }
            sparse_offsets[num_cells] = acc;
            sparse_postings_u16.resize(acc as usize, 0u16);
            let mut cursor = sparse_offsets[..num_cells].to_vec();

            // Pass 2: scatter tile-local `u16` offsets in ascending order:
            for t in 0..n_tiles {
                let t_start = t * TILE_SIZE;
                let t_len = (n - t_start).min(TILE_SIZE);
                let s_cell_base = t * n_sparse;
                for local in 0..t_len {
                    let row = &fps[(t_start + local) * w..(t_start + local + 1) * w];
                    for wi in 0..w {
                        let mut word = row[wi];
                        if wi + 1 == w {
                            word &= mask;
                        }
                        let bit_base = wi * 64;
                        while word != 0 {
                            let tz = word.trailing_zeros() as usize;
                            let sid = orig_to_sparse[bit_base + tz];
                            if sid != u32::MAX {
                                let cell = s_cell_base + sid as usize;
                                let pos = cursor[cell] as usize;
                                sparse_postings_u16[pos] = local as u16;
                                cursor[cell] = (pos + 1) as u32;
                            }
                            word &= word - 1;
                        }
                    }
                }
            }
        } else {
            // Either n_sparse == 0 or global CSR fallback:
            if n_sparse > 0 {
                let mut counts = vec![0u32; n_sparse];
                for bit in 0..m {
                    let sid = orig_to_sparse[bit];
                    if sid != u32::MAX {
                        counts[sid as usize] = freqs_slice[bit];
                    }
                }
                sparse_offsets.resize(n_sparse + 1, 0u32);
                let mut acc = 0u32;
                for i in 0..n_sparse {
                    sparse_offsets[i] = acc;
                    acc += counts[i];
                }
                sparse_offsets[n_sparse] = acc;
                sparse_postings_u32.resize(acc as usize, 0u32);
            }
            let mut cursor = if n_sparse > 0 {
                sparse_offsets[..n_sparse].to_vec()
            } else {
                Vec::new()
            };
            for t in 0..n_tiles {
                let t_start = t * TILE_SIZE;
                let t_len = (n - t_start).min(TILE_SIZE);
                let tw = tile_padded_words(t_len);
                let p_base = plane_tile_base[t];
                for local in 0..t_len {
                    let gid = t_start + local;
                    let row = &fps[gid * w..(gid + 1) * w];
                    let word_off = local >> 6;
                    let bit_mask = 1u64 << (local & 63);
                    for wi in 0..w {
                        let mut word = row[wi];
                        if wi + 1 == w {
                            word &= mask;
                        }
                        let bit_base = wi * 64;
                        while word != 0 {
                            let tz = word.trailing_zeros() as usize;
                            let bit = bit_base + tz;
                            let pid = orig_to_plane[bit];
                            if pid != u32::MAX {
                                planes_data[p_base + (pid as usize) * tw + word_off] |= bit_mask;
                            } else if n_sparse > 0 {
                                let sid = orig_to_sparse[bit];
                                if sid != u32::MAX {
                                    let pos = cursor[sid as usize] as usize;
                                    sparse_postings_u32[pos] = gid as u32;
                                    cursor[sid as usize] = (pos + 1) as u32;
                                }
                            }
                            word &= word - 1;
                        }
                    }
                }
            }
        }

        HybridBulkEngine {
            n,
            n_bits,
            w,
            use_dense: false,
            popcounts,
            popcounts_u16,
            max_pop,
            raw_fps: Vec::new(),
            _n_planes: n_planes,
            n_sparse,
            orig_to_plane,
            orig_to_sparse,
            n_tiles,
            tile_min_pop,
            plane_tile_base,
            planes_data,
            sparse_tiled,
            sparse_offsets,
            sparse_postings_u16,
            sparse_postings_u32,
        }
    }

    /// Exact Bulk 1-to-N Tanimoto for targets `start_target..self.n`, writing into
    /// `out[0 .. self.n - start_target]` (pure scalar algorithm: `bitPlane_csa_bulk_exact`
    /// + `postingList_accum_exact` + `hybrid_freq_split_bulk_exact`).
    fn bulk_range_algo(&self, query: &[u64], start_target: usize, out: &mut [f64], scratch: &mut BulkScratch) {
        let len = self.n.saturating_sub(start_target);
        if len == 0 {
            return;
        }
        let mask = tail_word_mask(self.n_bits);
        let q_pop = popcount_packed(query, self.n_bits);
        if q_pop == 0 {
            out[..len].fill(0.0);
            return;
        }

        if self.use_dense {
            // Lean-certified non-zero word projection (`query_nonzero_words_exact`):
            scratch.nz_words.clear();
            for wi in 0..self.w {
                let mut qw = query[wi];
                if wi + 1 == self.w {
                    qw &= mask;
                }
                if qw != 0 {
                    scratch.nz_words.push((wi, qw));
                }
            }
            for j in start_target..self.n {
                let trow = &self.raw_fps[j * self.w..(j + 1) * self.w];
                let mut c = 0u32;
                for &(wi, qw) in &scratch.nz_words {
                    c += (qw & trow[wi]).count_ones();
                }
                out[j - start_target] = tanimoto_f64_from_counts(q_pop, self.popcounts[j], c);
            }
            return;
        }

        // Partition query set bits into active planes (`U_plane`) and active sparse bits (`U_sparse`):
        scratch.active_planes.clear();
        scratch.active_sparse.clear();
        for wi in 0..self.w {
            let mut word = query[wi];
            if wi + 1 == self.w {
                word &= mask;
            }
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
            out[..len].fill(0.0);
            return;
        }

        let first_tile = start_target / TILE_SIZE;

        if self.sparse_tiled || self.n_sparse == 0 {
            for t in first_tile..self.n_tiles {
                let t_start = t * TILE_SIZE;
                let t_len = (self.n - t_start).min(TILE_SIZE);
                let tw_pad = tile_padded_words(t_len);
                let tw_act = (t_len + 63) / 64;
                let local_start = start_target.saturating_sub(t_start);
                let w_start = local_start >> 6;

                // Stage A: Vertical CSA bit-plane accumulation (`bitPlane_csa_bulk_exact`):
                if !scratch.active_planes.is_empty() {
                    let p_base = self.plane_tile_base[t];
                    scratch.plane_offsets.clear();
                    for &pid in &scratch.active_planes {
                        scratch.plane_offsets.push(p_base + pid * tw_pad);
                    }
                    for wi in w_start..tw_act {
                        csa_word_scalar(&self.planes_data, &scratch.plane_offsets, wi, &mut scratch.counts);
                    }
                } else {
                    scratch.counts[local_start..t_len].fill(0);
                }

                // Stage B: Tile-local L1 CSR posting-list scatter (`postingList_accum_exact`):
                if !scratch.active_sparse.is_empty() {
                    let s_cell_base = t * self.n_sparse;
                    if local_start == 0 {
                        for &sid in &scratch.active_sparse {
                            let cell = s_cell_base + sid;
                            let s0 = self.sparse_offsets[cell] as usize;
                            let s1 = self.sparse_offsets[cell + 1] as usize;
                            for &off in &self.sparse_postings_u16[s0..s1] {
                                scratch.counts[off as usize] += 1;
                            }
                        }
                    } else {
                        let ls16 = local_start as u16;
                        for &sid in &scratch.active_sparse {
                            let cell = s_cell_base + sid;
                            let s0 = self.sparse_offsets[cell] as usize;
                            let s1 = self.sparse_offsets[cell + 1] as usize;
                            let slice = &self.sparse_postings_u16[s0..s1];
                            let pos = slice.partition_point(|&x| x < ls16);
                            for &off in &slice[pos..] {
                                scratch.counts[off as usize] += 1;
                            }
                        }
                    }
                }

                // Stage C: Exact RDKit Tanimoto output (`allPairs_symmetry_diag_and_zero` zero-skip):
                let out_off = t_start + local_start - start_target;
                for local in local_start..t_len {
                    let c = scratch.counts[local] as u32;
                    let target_pop = self.popcounts[t_start + local];
                    out[out_off + (local - local_start)] =
                        tanimoto_f64_from_counts(q_pop, target_pop, c);
                }
            }
        } else {
            // Global CSR sparse fallback (for huge M * n_tiles):
            scratch.global_counts.clear();
            scratch.global_counts.resize(len, 0u32);
            for t in first_tile..self.n_tiles {
                let t_start = t * TILE_SIZE;
                let t_len = (self.n - t_start).min(TILE_SIZE);
                let tw_pad = tile_padded_words(t_len);
                let tw_act = (t_len + 63) / 64;
                let local_start = start_target.saturating_sub(t_start);
                let w_start = local_start >> 6;
                if !scratch.active_planes.is_empty() {
                    let p_base = self.plane_tile_base[t];
                    scratch.plane_offsets.clear();
                    for &pid in &scratch.active_planes {
                        scratch.plane_offsets.push(p_base + pid * tw_pad);
                    }
                    for wi in w_start..tw_act {
                        csa_word_scalar(&self.planes_data, &scratch.plane_offsets, wi, &mut scratch.counts);
                    }
                    let dst_base = t_start + local_start - start_target;
                    for local in local_start..t_len {
                        scratch.global_counts[dst_base + (local - local_start)] =
                            scratch.counts[local] as u32;
                    }
                }
            }
            let st32 = start_target as u32;
            for &sid in &scratch.active_sparse {
                let s0 = self.sparse_offsets[sid] as usize;
                let s1 = self.sparse_offsets[sid + 1] as usize;
                let slice = &self.sparse_postings_u32[s0..s1];
                let pos = if start_target == 0 {
                    0
                } else {
                    slice.partition_point(|&x| x < st32)
                };
                for &gid in &slice[pos..] {
                    scratch.global_counts[(gid as usize) - start_target] += 1;
                }
            }
            for idx in 0..len {
                let c = scratch.global_counts[idx];
                out[idx] = tanimoto_f64_from_counts(q_pop, self.popcounts[start_target + idx], c);
            }
        }
    }

    /// Partition query's active bits into `scratch.active_planes` and `scratch.active_sparse`.
    #[inline]
    fn extract_query_bits(&self, query: &[u64], scratch: &mut BulkScratch) -> u32 {
        let mask = tail_word_mask(self.n_bits);
        scratch.active_planes.clear();
        scratch.active_sparse.clear();
        let mut q_pop = 0u32;
        for wi in 0..self.w {
            let mut word = query[wi];
            if wi + 1 == self.w {
                word &= mask;
            }
            q_pop += word.count_ones();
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
        q_pop
    }

    /// Compute exact intersection counts `scratch.counts[0..t_len]` for tile `t` in L1d (pure scalar).
    #[inline]
    fn eval_tile_counts_algo(&self, t: usize, t_len: usize, scratch: &mut BulkScratch) {
        let tw_pad = tile_padded_words(t_len);
        let tw_act = (t_len + 63) / 64;
        if !scratch.active_planes.is_empty() {
            let p_base = self.plane_tile_base[t];
            scratch.plane_offsets.clear();
            for &pid in &scratch.active_planes {
                scratch.plane_offsets.push(p_base + pid * tw_pad);
            }
            for wi in 0..tw_act {
                csa_word_scalar(&self.planes_data, &scratch.plane_offsets, wi, &mut scratch.counts);
            }
        } else {
            scratch.counts[..t_len].fill(0);
        }
        if !scratch.active_sparse.is_empty() {
            let s_cell_base = t * self.n_sparse;
            for &sid in &scratch.active_sparse {
                let cell = s_cell_base + sid;
                let s0 = self.sparse_offsets[cell] as usize;
                let s1 = self.sparse_offsets[cell + 1] as usize;
                for &off in &self.sparse_postings_u16[s0..s1] {
                    scratch.counts[off as usize] += 1;
                }
            }
        }
    }

    /// Compute exact intersection counts `scratch.counts[local_start..t_len]` for tile `t` using
    /// Phase 3 SIMD (AVX-512 512-bit `vpternlogq` CSA + `_mm512_mask_add_epi16` unpack / AVX2 fallback).
    #[inline]
    fn eval_tile_counts_opt(
        &self,
        t: usize,
        local_start: usize,
        t_len: usize,
        scratch: &mut BulkScratch,
    ) {
        let tw_pad = tile_padded_words(t_len);
        let w_start = local_start >> 6;
        if !scratch.active_planes.is_empty() {
            let p_base = self.plane_tile_base[t];
            scratch.plane_offsets.clear();
            for &pid in &scratch.active_planes {
                scratch.plane_offsets.push(p_base + pid * tw_pad);
            }
            simd::csa_tile_opt(
                &self.planes_data,
                &scratch.plane_offsets,
                w_start,
                tw_pad,
                &mut scratch.counts,
            );
        } else {
            scratch.counts[local_start..t_len].fill(0);
        }
        if !scratch.active_sparse.is_empty() {
            let s_cell_base = t * self.n_sparse;
            if local_start == 0 {
                for &sid in &scratch.active_sparse {
                    let cell = s_cell_base + sid;
                    let s0 = self.sparse_offsets[cell] as usize;
                    let s1 = self.sparse_offsets[cell + 1] as usize;
                    for &off in &self.sparse_postings_u16[s0..s1] {
                        scratch.counts[off as usize] += 1;
                    }
                }
            } else {
                let ls16 = local_start as u16;
                for &sid in &scratch.active_sparse {
                    let cell = s_cell_base + sid;
                    let s0 = self.sparse_offsets[cell] as usize;
                    let s1 = self.sparse_offsets[cell + 1] as usize;
                    let sl = &self.sparse_postings_u16[s0..s1];
                    let pos = sl.partition_point(|&x| x < ls16);
                    for &off in &sl[pos..] {
                        scratch.counts[off as usize] += 1;
                    }
                }
            }
        }
    }

    /// Phase 3 SIMD-optimized Exact Bulk 1-to-N over `start_target..self.n` (single-threaded).
    fn bulk_range_opt(
        &self,
        query: &[u64],
        start_target: usize,
        out: &mut [f64],
        scratch: &mut BulkScratch,
    ) {
        let len = self.n.saturating_sub(start_target);
        if len == 0 {
            return;
        }
        let q_pop = popcount_packed(query, self.n_bits);
        if q_pop == 0 {
            out[..len].fill(0.0);
            return;
        }
        if self.use_dense {
            let targets_slice = &self.raw_fps[start_target * self.w..self.n * self.w];
            simd::bulk_stateless_slice_opt(query, q_pop, targets_slice, self.n_bits, &mut out[..len]);
            return;
        }
        let _ = self.extract_query_bits(query, scratch);
        if scratch.active_planes.is_empty() && scratch.active_sparse.is_empty() {
            out[..len].fill(0.0);
            return;
        }
        if !(self.sparse_tiled || self.n_sparse == 0) {
            self.bulk_range_algo(query, start_target, out, scratch);
            return;
        }
        let first_tile = start_target / TILE_SIZE;
        for t in first_tile..self.n_tiles {
            let t_start = t * TILE_SIZE;
            let t_len = (self.n - t_start).min(TILE_SIZE);
            let local_start = start_target.saturating_sub(t_start);
            self.eval_tile_counts_opt(t, local_start, t_len, scratch);
            let out_off = t_start + local_start - start_target;
            let cnt = t_len - local_start;
            simd::finalize_bulk_tile_opt(
                &scratch.counts,
                &self.popcounts_u16[t_start..t_start + t_len],
                q_pop,
                local_start,
                t_len,
                &mut out[out_off..out_off + cnt],
            );
        }
    }

    /// Phase 3 Multi-Threaded + SIMD Exact Bulk 1-to-N over `0..self.n`.
    fn bulk_all_opt_mt(&self, query: &[u64], out: &mut [f64], n_threads: usize) {
        if self.n == 0 {
            return;
        }
        let eff = pool::effective_threads(n_threads);
        if eff <= 1 || (!self.use_dense && self.n_tiles < 16) || (self.use_dense && self.n < 16_384) {
            with_bulk_scratch(|scratch| self.bulk_range_opt(query, 0, out, scratch));
            return;
        }
        let q_pop = popcount_packed(query, self.n_bits);
        if q_pop == 0 {
            out[..self.n].fill(0.0);
            return;
        }
        if self.use_dense {
            let out_ptr = pool::SyncMutPtr(out.as_mut_ptr());
            let n = self.n;
            let w = self.w;
            pool::parallel_run(eff, |tid, nt| {
                let chunk = (n + nt - 1) / nt;
                let start = (tid * chunk).min(n);
                let end = (start + chunk).min(n);
                if start >= end {
                    return;
                }
                let cnt = end - start;
                let t_slice = &self.raw_fps[start * w..end * w];
                // SAFETY: `[start..end)` is disjoint across `tid` and within `0..n`.
                let out_chunk = unsafe { out_ptr.slice_mut(start, cnt) };
                simd::bulk_stateless_slice_opt(query, q_pop, t_slice, self.n_bits, out_chunk);
            });
            return;
        }
        if !(self.sparse_tiled || self.n_sparse == 0) {
            with_bulk_scratch(|scratch| self.bulk_range_algo(query, 0, out, scratch));
            return;
        }
        let mut active_planes = Vec::with_capacity(128);
        let mut active_sparse = Vec::with_capacity(128);
        let mask = tail_word_mask(self.n_bits);
        for wi in 0..self.w {
            let mut word = query[wi];
            if wi + 1 == self.w {
                word &= mask;
            }
            let bit_base = wi * 64;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let bit = bit_base + tz;
                let pid = self.orig_to_plane[bit];
                if pid != u32::MAX {
                    active_planes.push(pid as usize);
                } else {
                    let sid = self.orig_to_sparse[bit];
                    if sid != u32::MAX {
                        active_sparse.push(sid as usize);
                    }
                }
                word &= word - 1;
            }
        }
        if active_planes.is_empty() && active_sparse.is_empty() {
            out[..self.n].fill(0.0);
            return;
        }

        let ap_ref = &active_planes;
        let as_ref = &active_sparse;
        let out_ptr = pool::SyncMutPtr(out.as_mut_ptr());
        let n_tiles = self.n_tiles;
        pool::parallel_run(eff, |tid, nt| {
            let tiles_per = (n_tiles + nt - 1) / nt;
            let t0 = (tid * tiles_per).min(n_tiles);
            let t1 = (t0 + tiles_per).min(n_tiles);
            if t0 >= t1 {
                return;
            }
            with_bulk_scratch(|scratch| {
                scratch.active_planes.clear();
                scratch.active_planes.extend_from_slice(ap_ref);
                scratch.active_sparse.clear();
                scratch.active_sparse.extend_from_slice(as_ref);
                for t in t0..t1 {
                    let t_start = t * TILE_SIZE;
                    let t_len = (self.n - t_start).min(TILE_SIZE);
                    self.eval_tile_counts_opt(t, 0, t_len, scratch);
                    // SAFETY: tile ranges `[t0..t1)` are strictly disjoint across `tid`.
                    let out_tile = unsafe { out_ptr.slice_mut(t_start, t_len) };
                    simd::finalize_bulk_tile_opt(
                        &scratch.counts,
                        &self.popcounts_u16[t_start..t_start + t_len],
                        q_pop,
                        0,
                        t_len,
                        out_tile,
                    );
                }
            });
        });
    }

    #[inline(always)]
    fn supports_tiled_scan(&self) -> bool {
        !self.use_dense && (self.sparse_tiled || self.n_sparse == 0)
    }

    /// Scan tiles `t0..t1` for exact threshold hits using pre-extracted `scratch.active_planes/sparse`.
    /// Uses tight Lean-sound gate `spec.c_min(a, tile_min_pop.max(b_min))` (`popcount_window_necessary`
    /// + monotonicity of `c_min` in `b`) so tiles containing tiny molecules (`min_pop = 1..2`) still
    /// get the full tight `c_gate` (e.g., `27` instead of `3` for `a = 54, tau = 0.50`)!
    fn threshold_scan_tiles(
        &self,
        a: u32,
        t0: usize,
        t1: usize,
        spec: ThresholdSpec,
        use_simd: bool,
        out_idx: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
        scratch: &mut BulkScratch,
    ) {
        let (b_min, b_max) = spec.popcount_window(a, self.max_pop);
        if b_min > b_max {
            return;
        }
        for t in t0..t1 {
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
                    let gid = t_start + local;
                    let b = self.popcounts[gid];
                    if b < b_min || b > b_max {
                        continue;
                    }
                    let c = scratch.counts[local] as u32;
                    match spec {
                        ThresholdSpec::Float { tau, .. } => {
                            let sc = (c as f64) / ((a + b - c) as f64);
                            if sc >= tau {
                                out_idx.push(gid as u32);
                                out_scores.push(sc);
                            }
                        }
                        ThresholdSpec::Rational { p, q } => {
                            if (c as u128) * (q as u128) >= (p as u128) * ((a + b - c) as u128) {
                                out_idx.push(gid as u32);
                                out_scores.push((c as f64) / ((a + b - c) as f64));
                            }
                        }
                    }
                }
            } else {
                for local in 0..t_len {
                    let c16 = scratch.counts[local];
                    if c16 >= gate16 {
                        let gid = t_start + local;
                        let b = self.popcounts[gid];
                        if b < b_min || b > b_max {
                            continue;
                        }
                        let c = c16 as u32;
                        match spec {
                            ThresholdSpec::Float { tau, .. } => {
                                let sc = (c as f64) / ((a + b - c) as f64);
                                if sc >= tau {
                                    out_idx.push(gid as u32);
                                    out_scores.push(sc);
                                }
                            }
                            ThresholdSpec::Rational { p, q } => {
                                if (c as u128) * (q as u128) >= (p as u128) * ((a + b - c) as u128) {
                                    out_idx.push(gid as u32);
                                    out_scores.push((c as f64) / ((a + b - c) as f64));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Division-Free Hybrid Bit-Plane CSA + Sparse Tail Exact Threshold Scan
    /// (`bitPlane_csa_bulk_exact` + `hybrid_freq_split_bulk_exact` + `minInter_iff`).
    fn threshold_scan(
        &self,
        query: &[u64],
        spec: ThresholdSpec,
        use_simd: bool,
        n_threads: usize,
        out_idx: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
        scratch: &mut BulkScratch,
    ) {
        let a = self.extract_query_bits(query, scratch);
        if a == 0 || (scratch.active_planes.is_empty() && scratch.active_sparse.is_empty()) {
            return;
        }
        let eff = if use_simd && self.n_tiles >= 16 {
            pool::effective_threads(n_threads)
        } else {
            1
        };
        if eff <= 1 {
            self.threshold_scan_tiles(a, 0, self.n_tiles, spec, use_simd, out_idx, out_scores, scratch);
            return;
        }
        let ap_ref = &scratch.active_planes;
        let as_ref = &scratch.active_sparse;
        let partials: Vec<Mutex<(Vec<u32>, Vec<f64>)>> = (0..eff)
            .map(|_| Mutex::new((Vec::new(), Vec::new())))
            .collect();
        let n_tiles = self.n_tiles;
        pool::parallel_run(eff, |tid, nt| {
            let tiles_per = (n_tiles + nt - 1) / nt;
            let t0 = (tid * tiles_per).min(n_tiles);
            let t1 = (t0 + tiles_per).min(n_tiles);
            if t0 >= t1 {
                return;
            }
            let mut l_idx = Vec::new();
            let mut l_sc = Vec::new();
            with_bulk_scratch(|bs| {
                bs.active_planes.clear();
                bs.active_planes.extend_from_slice(ap_ref);
                bs.active_sparse.clear();
                bs.active_sparse.extend_from_slice(as_ref);
                self.threshold_scan_tiles(a, t0, t1, spec, true, &mut l_idx, &mut l_sc, bs);
            });
            let mut g = partials[tid].lock().unwrap_or_else(|e| e.into_inner());
            *g = (l_idx, l_sc);
        });
        for p in partials {
            let (li, ls) = p.into_inner().unwrap_or_else(|e| e.into_inner());
            out_idx.extend_from_slice(&li);
            out_scores.extend_from_slice(&ls);
        }
    }

    /// Scan tiles `t0..t1` updating `heap` with exact Top-K candidates (`use_simd` controls AVX-512).
    fn topk_scan_tiles(
        &self,
        a: u32,
        t0: usize,
        t1: usize,
        k_eff: usize,
        floor_spec: Option<ThresholdSpec>,
        use_simd: bool,
        heap: &mut BinaryHeap<TopKEntry>,
        scratch: &mut BulkScratch,
    ) {
        let floor_win = floor_spec.map(|sp| sp.popcount_window(a, self.max_pop));
        if let Some((fb_min, fb_max)) = floor_win {
            if fb_min > fb_max {
                return;
            }
        }
        // Check `simd::has_avx512_core()` explicitly so non-AVX-512 CPUs never enter the warmup
        // path expecting `filter_topk_tile_i32_opt` (#19 portability audit fix).
        let simd_i32_safe = use_simd && a <= 32767 && self.max_pop <= 32767 && simd::has_avx512_core();
        for t in t0..t1 {
            let min_pop = self.tile_min_pop[t];
            if min_pop == 0 {
                continue;
            }
            let floor_gate = match (floor_spec, floor_win) {
                (Some(sp), Some((fb_min, fb_max))) => {
                    if min_pop > fb_max {
                        continue;
                    }
                    sp.c_min(a, min_pop.max(fb_min))
                }
                _ => 1,
            };
            let mut c_gate = floor_gate;
            if heap.len() == k_eff {
                let w = *heap.peek().unwrap();
                if w.c > 0 {
                    let wc64 = w.c as u64;
                    let wu64 = w.union_count() as u64;
                    // `popcount_window_necessary`: any target with T >= w.c / w.u satisfies
                    // `min_pop <= b <= wu * a / wc` and `b >= ceil(wc * a / wu)`.
                    if (min_pop as u64) * wc64 > wu64 * (a as u64) {
                        continue;
                    }
                    let b_min_w = ((wc64 * (a as u64) + wu64 - 1) / wu64).max(1) as u32;
                    c_gate = c_gate.max(min_inter_rational(
                        a,
                        min_pop.max(b_min_w),
                        wc64,
                        wu64,
                    ));
                }
            }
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

            let pops_tile = &self.popcounts_u16[t_start..t_start + t_len];

            // Fast exact SIMD i32x16 cross-mul filter!
            // Because `topk_scan` clears `heap` before scanning disjoint tiles, every `(t, local)`
            // has a globally unique `orig_id`, so `heap_push_fast` is O(log k) with zero O(k) dedup.
            // On the first tile (`t == t0`) or whenever the heap is not yet full, warm up the
            // threshold in scalar over the first ~512 elements so `w0` converges tightly before
            // invoking the AVX-512 `i32x16` filter on the remainder of the tile!
            let mut local_start = 0usize;
            if simd_i32_safe {
                let need_warmup =
                    heap.len() < k_eff || heap.peek().unwrap().c == 0 || t == t0;
                if need_warmup {
                    let min_warm = 512usize.min(t_len);
                    let mut full_pos = heap.len() == k_eff;
                    let mut wc = if full_pos { heap.peek().unwrap().c as u64 } else { 0 };
                    let mut wab = if full_pos { heap.peek().unwrap().ab as u64 } else { 1 };
                    full_pos = full_pos && wc > 0;
                    let a64 = a as u64;
                    while local_start < t_len && (!full_pos || local_start < min_warm) {
                        let c = scratch.counts[local_start] as u32;
                        let b = pops_tile[local_start] as u32;
                        local_start += 1;
                        if c == 0 || b == 0 {
                            continue;
                        }
                        if full_pos && (c as u64) * wab < wc * (a64 + b as u64) {
                            continue;
                        }
                        if let Some(sp) = floor_spec {
                            if c < sp.c_min(a, b) {
                                continue;
                            }
                        }
                        let cand = TopKEntry {
                            c,
                            ab: a + b,
                            orig_id: (t_start + local_start - 1) as u32,
                        };
                        if heap_push_fast(heap, k_eff, cand) && heap.len() == k_eff {
                            let w = *heap.peek().unwrap();
                            if w.c > 0 {
                                wc = w.c as u64;
                                wab = w.ab as u64;
                                full_pos = true;
                            }
                        }
                    }
                    if local_start >= t_len {
                        continue;
                    }
                }
                let w0 = *heap.peek().unwrap();
                if w0.c > 0
                    && simd::filter_topk_tile_i32_opt(
                        &scratch.counts,
                        pops_tile,
                        local_start,
                        t_len,
                        a,
                        w0.c,
                        w0.ab,
                        &mut scratch.tile_hits,
                    )
                {
                    for &local16 in &scratch.tile_hits {
                        let local = local16 as usize;
                        let b = pops_tile[local] as u32;
                        if b == 0 {
                            continue;
                        }
                        let c = scratch.counts[local] as u32;
                        if let Some(sp) = floor_spec {
                            if c < sp.c_min(a, b) {
                                continue;
                            }
                        }
                        let cand = TopKEntry {
                            c,
                            ab: a + b,
                            orig_id: (t_start + local) as u32,
                        };
                        heap_push_fast(heap, k_eff, cand);
                    }
                    continue;
                }
            }

            // Pure scalar exact cross-mul filter (`algo` backend or non-AVX-512 fallback):
            // Starts at `local_start` so already-processed warmup entries can never be revisited.
            let mut full_pos = heap.len() == k_eff;
            let mut wc = if full_pos { heap.peek().unwrap().c as u64 } else { 0 };
            let mut wab = if full_pos { heap.peek().unwrap().ab as u64 } else { 1 };
            full_pos = full_pos && wc > 0;
            let a64 = a as u64;

            for local in local_start..t_len {
                let c = scratch.counts[local] as u32;
                if c == 0 {
                    continue;
                }
                let b = pops_tile[local] as u32;
                if full_pos && (c as u64) * wab < wc * (a64 + b as u64) {
                    continue;
                }
                if let Some(sp) = floor_spec {
                    if c < sp.c_min(a, b) {
                        continue;
                    }
                }
                let cand = TopKEntry {
                    c,
                    ab: a + b,
                    orig_id: (t_start + local) as u32,
                };
                if heap_push_fast(heap, k_eff, cand) && heap.len() == k_eff {
                    let w = *heap.peek().unwrap();
                    if w.c > 0 {
                        wc = w.c as u64;
                        wab = w.ab as u64;
                        full_pos = true;
                    }
                }
            }
        }
    }

    /// Division-Free Hybrid Bit-Plane CSA + Sparse Tail Exact Top-K Scan
    /// (`bitPlane_csa_bulk_exact` + `hybrid_freq_split_bulk_exact` + `tanimoto_order_cross_mul_iff`).
    fn topk_scan(
        &self,
        query: &[u64],
        k_eff: usize,
        floor_spec: Option<ThresholdSpec>,
        use_simd: bool,
        n_threads: usize,
        heap: &mut BinaryHeap<TopKEntry>,
        scratch: &mut BulkScratch,
    ) {
        // Clear any partial warm-start entries so every scanned `(t, local)` has a globally unique
        // `orig_id` across all tiles and threads (eliminates O(k) duplicate scans completely!).
        heap.clear();
        let a = self.extract_query_bits(query, scratch);
        if a == 0 || (scratch.active_planes.is_empty() && scratch.active_sparse.is_empty()) {
            return;
        }
        let eff = if use_simd && self.n_tiles >= 16 {
            pool::effective_threads(n_threads)
        } else {
            1
        };
        if eff <= 1 {
            self.topk_scan_tiles(a, 0, self.n_tiles, k_eff, floor_spec, use_simd, heap, scratch);
            return;
        }
        let ap_ref = &scratch.active_planes;
        let as_ref = &scratch.active_sparse;
        let partials: Vec<Mutex<Vec<TopKEntry>>> = (0..eff)
            .map(|_| Mutex::new(Vec::new()))
            .collect();
        let n_tiles = self.n_tiles;
        pool::parallel_run(eff, |tid, nt| {
            let tiles_per = (n_tiles + nt - 1) / nt;
            let t0 = (tid * tiles_per).min(n_tiles);
            let t1 = (t0 + tiles_per).min(n_tiles);
            if t0 >= t1 {
                return;
            }
            let mut local_heap: BinaryHeap<TopKEntry> = BinaryHeap::with_capacity(k_eff + 1);
            with_bulk_scratch(|bs| {
                bs.active_planes.clear();
                bs.active_planes.extend_from_slice(ap_ref);
                bs.active_sparse.clear();
                bs.active_sparse.extend_from_slice(as_ref);
                self.topk_scan_tiles(a, t0, t1, k_eff, floor_spec, true, &mut local_heap, bs);
            });
            let mut g = partials[tid].lock().unwrap_or_else(|e| e.into_inner());
            *g = local_heap.into_vec();
        });
        for p in partials {
            let entries = p.into_inner().unwrap_or_else(|e| e.into_inner());
            for cand in entries {
                heap_push_fast(heap, k_eff, cand);
            }
        }
    }
}

struct BulkScratch {
    counts: [u16; TILE_SIZE],
    active_planes: Vec<usize>,
    active_sparse: Vec<usize>,
    plane_offsets: Vec<usize>,
    nz_words: Vec<(usize, u64)>,
    global_counts: Vec<u32>,
    tile_hits: Vec<u16>,
}

impl BulkScratch {
    fn new() -> Self {
        BulkScratch {
            counts: [0u16; TILE_SIZE],
            active_planes: Vec::with_capacity(128),
            active_sparse: Vec::with_capacity(128),
            plane_offsets: Vec::with_capacity(128),
            nz_words: Vec::with_capacity(64),
            global_counts: Vec::new(),
            tile_hits: Vec::with_capacity(256),
        }
    }
}

// ============================================================================
// Top-K Exact Division-Free Min-Heap (`tanimoto_order_cross_mul_iff`)
// ============================================================================

/// Entry in the Top-K min-heap.
/// Uses `BinaryHeap` (a max-heap in Rust) with reversed ordering so `peek()` is the WORST entry:
/// smallest Tanimoto first; on exact Tanimoto tie, LARGEST `orig_id` is worst (canonical tie-break).
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct TopKEntry {
    c: u32,
    ab: u32, // `a + b` for non-empty pairs; `1` when `c == 0`
    orig_id: u32,
}

impl TopKEntry {
    #[inline(always)]
    fn better_than(&self, other: &Self) -> bool {
        let lhs = (self.c as u64) * (other.ab as u64);
        let rhs = (other.c as u64) * (self.ab as u64);
        lhs > rhs || (lhs == rhs && self.orig_id < other.orig_id)
    }

    #[inline(always)]
    fn union_count(&self) -> u32 {
        if self.c == 0 {
            1
        } else {
            self.ab - self.c
        }
    }

    #[inline(always)]
    fn score(&self) -> f64 {
        if self.c == 0 {
            0.0
        } else {
            (self.c as f64) / ((self.ab - self.c) as f64)
        }
    }
}

impl Ord for TopKEntry {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed so `BinaryHeap::peek()` returns the WORST entry (lowest T, then highest orig_id):
        let lhs = (other.c as u64) * (self.ab as u64);
        let rhs = (self.c as u64) * (other.ab as u64);
        lhs.cmp(&rhs).then_with(|| self.orig_id.cmp(&other.orig_id))
    }
}

impl PartialOrd for TopKEntry {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// ============================================================================
// Reusable Per-Thread Query Scratch (Zero-Allocation Steady State)
// ============================================================================

pub(crate) struct QueryScratch {
    q_perm: Vec<u64>,
    q_ranks: Vec<u32>,
    q_pivots: Vec<(u32, u32)>,
    seen_epoch: Vec<u32>,
    epoch: u32,
    bucket_order: Vec<(u32, usize)>, // (popcount b, dense bucket index bi)
    heap: BinaryHeap<TopKEntry>,
    bulk: BulkScratch,
}

impl QueryScratch {
    pub(crate) fn new() -> Self {
        QueryScratch {
            q_perm: Vec::new(),
            q_ranks: Vec::new(),
            q_pivots: Vec::with_capacity(NUM_PIVOTS),
            seen_epoch: Vec::new(),
            epoch: 0,
            bucket_order: Vec::new(),
            heap: BinaryHeap::new(),
            bulk: BulkScratch::new(),
        }
    }

    #[inline]
    fn next_epoch(&mut self, min_len: usize) -> u32 {
        if self.seen_epoch.len() < min_len {
            self.seen_epoch.resize(min_len, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_epoch.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }
}

thread_local! {
    static TLS_SCRATCH: RefCell<QueryScratch> = RefCell::new(QueryScratch::new());
    static TLS_BULK_SCRATCH: RefCell<BulkScratch> = RefCell::new(BulkScratch::new());
}

fn with_scratch<R>(f: impl FnOnce(&mut QueryScratch) -> R) -> R {
    TLS_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut local = QueryScratch::new();
            f(&mut local)
        }
    })
}

fn with_bulk_scratch<R>(f: impl FnOnce(&mut BulkScratch) -> R) -> R {
    TLS_BULK_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut local = BulkScratch::new();
            f(&mut local)
        }
    })
}

// ============================================================================
// Prefix Posting Directory (Flat 2D CSR when compact, Sparse Fallback for huge M)
// ============================================================================

pub(crate) enum PostingDir {
    /// Direct O(1) bucket-major 2D table: `offsets[bi * m + rank] .. offsets[bi * m + rank + 1]`.
    /// Bucket-major layout keeps all postings for a single bucket `bi` contiguous in L2 cache!
    Flat {
        m: usize,
        offsets: Vec<u32>,
    },
    /// Per-rank sorted `(dense_bucket, start, len)` table for huge `M * num_buckets`.
    Sparse {
        rank_offsets: Vec<u32>,
        entries: Vec<(u32, u32, u32)>, // (bi, start, len)
    },
}

// ============================================================================
// Main Pre-Indexed Tanimoto Database (`TanimotoIndex`)
// ============================================================================

/// Pre-indexed fingerprint database implementing ALL Lean-4-verified Tanimoto engines:
/// - Frequency-ordered bit permutation (`bitPerm_tanimoto_invariant`)
/// - Popcount-bucketed storage (`popcount_window_necessary`, `popcount_bucket_topk_stop`)
/// - Positional popcount-bucketed prefix inverted index sorted by `rem_B` descending
///   (`positional_prefix_filter_complete`, `threshold_prefix_index_complete`)
/// - 128-bit parity OR-fold collision-slack sketches (`packed_orFold128_bound`)
/// - Multi-pivot Lipkus metric metadata (`multi_pivot_threshold_prune_sound`, `pivot_topk_prune_sound`)
/// - Hybrid Bit-Plane CSA + Tiled CSR Sparse Posting Bulk / All-Pairs engine
///   (`bitPlane_csa_bulk_exact`, `hybrid_freq_split_bulk_exact`, `freq_ordered_split_optimal`)
pub struct TanimotoIndex {
    pub n: usize,
    pub n_bits: u32,
    pub w: usize,
    max_pop: u32,

    /// Original-order masked packed fingerprints (used by `naive` backend and bulk/all-pairs reference).
    raw_fps: Vec<u64>,
    popcounts_orig: Vec<u32>,

    /// Ascending document-frequency bit permutation (`rank 0` = rarest / inactive, `M-1` = most frequent).
    orig_to_asc: Vec<u32>,
    /// First rank in `0..=M` whose bit has document frequency > 0 (all ranks `< first_active_rank` are empty).
    first_active_rank: u32,

    /// Popcount-bucketed internal layout (`0..n`):
    /// `internal_id` is ordered by ascending popcount `b`, then ascending `orig_id`.
    internal_to_orig: Vec<u32>,
    /// Popcount -> `bucket_offsets[b]..bucket_offsets[b+1]` (`len = max_pop + 2`).
    bucket_offsets: Vec<u32>,
    /// Non-empty positive popcount buckets (`b > 0`), sorted ascending.
    non_empty_buckets: Vec<u32>,

    /// Permuted packed fingerprints in `internal_id` order (`n * w` words).
    fps_perm: Vec<u64>,
    /// 128-bit parity OR-fold sketches in `internal_id` order (`n` entries).
    fold128: Vec<Fold128>,

    /// Multi-pivot Lipkus metric data (`R <= NUM_PIVOTS` non-empty diverse pivots).
    num_pivots: usize,
    pivots_perm: Vec<u64>, // `num_pivots * w`
    pivot_pops: Vec<u32>,  // `num_pivots`
    /// Per-molecule `(c_BP, u_BP)` stored as flat `n * num_pivots` in `internal_id` order.
    pivot_cu: Vec<(u32, u32)>,

    /// Positional Popcount-Bucketed Prefix Inverted Index (sorted by `rem` descending per `(rank, bi)`).
    post_dir: PostingDir,
    postings: Vec<Posting>,

    /// Hybrid Bit-Plane CSA + Tiled CSR Sparse Posting Engine for exact Bulk 1-to-N and All-Pairs.
    bulk_engine: HybridBulkEngine,
}

impl TanimotoIndex {
    /// Construct a `TanimotoIndex` from `n` contiguous packed `u64` fingerprints of `n_bits` bits.
    pub fn build(fps: &[u64], n: usize, n_bits: u32) -> Self {
        let w = words_for_bits(n_bits);
        let m = n_bits as usize;
        let mask = tail_word_mask(n_bits);

        // Step 1: Copy & mask raw fingerprints, compute popcounts & per-bit document frequencies.
        let mut raw_fps = vec![0u64; n * w];
        let mut popcounts_orig = Vec::with_capacity(n);
        let mut freqs = vec![0u32; m];
        let mut max_pop = 0u32;

        for i in 0..n {
            let src = &fps[i * w..(i + 1) * w];
            let dst = &mut raw_fps[i * w..(i + 1) * w];
            let mut pc = 0u32;
            for wi in 0..w {
                let mut word = src[wi];
                if wi + 1 == w {
                    word &= mask;
                }
                dst[wi] = word;
                pc += word.count_ones();
                let bit_base = wi * 64;
                let mut tmp = word;
                while tmp != 0 {
                    let tz = tmp.trailing_zeros() as usize;
                    freqs[bit_base + tz] += 1;
                    tmp &= tmp - 1;
                }
            }
            popcounts_orig.push(pc);
            if pc > max_pop {
                max_pop = pc;
            }
        }

        // Step 2: Ascending document-frequency bit permutation (`bitPerm_tanimoto_invariant`).
        // Inactive bits (`freq == 0`) come FIRST so any inactive query bit consumes a prefix slot for free!
        let mut asc_order: Vec<u32> = (0..m as u32).collect();
        asc_order.sort_unstable_by(|&a, &b| {
            freqs[a as usize]
                .cmp(&freqs[b as usize])
                .then_with(|| a.cmp(&b))
        });
        let mut orig_to_asc = vec![0u32; m];
        let mut first_active_rank = m as u32;
        for (rank, &orig_bit) in asc_order.iter().enumerate() {
            orig_to_asc[orig_bit as usize] = rank as u32;
            if first_active_rank == m as u32 && freqs[orig_bit as usize] > 0 {
                first_active_rank = rank as u32;
            }
        }

        // Step 3: Popcount-bucketed internal ordering (`popcount_window_necessary`).
        let mp = max_pop as usize;
        let mut bucket_counts = vec![0u32; mp + 1];
        for &pc in &popcounts_orig {
            bucket_counts[pc as usize] += 1;
        }
        let mut bucket_offsets = vec![0u32; mp + 2];
        let mut acc = 0u32;
        let mut non_empty_buckets = Vec::new();

        for b in 0..=mp {
            bucket_offsets[b] = acc;
            let cnt = bucket_counts[b];
            if b > 0 && cnt > 0 {
                non_empty_buckets.push(b as u32);
            }
            acc += cnt;
        }
        bucket_offsets[mp + 1] = acc;

        let mut internal_to_orig = vec![0u32; n];
        let mut cursor = bucket_offsets[..=mp].to_vec();
        for orig_id in 0..n {
            let b = popcounts_orig[orig_id] as usize;
            let iid = cursor[b] as usize;
            internal_to_orig[iid] = orig_id as u32;
            cursor[b] = (iid + 1) as u32;
        }

        // Step 4: Permute fingerprints into `fps_perm` (in internal_id order) + compute `Fold128` sketches.
        let mut fps_perm = vec![0u64; n * w];
        let mut fold128 = vec![Fold128::default(); n];
        let mut total_pos_ones = 0usize;

        for iid in 0..n {
            let orig_id = internal_to_orig[iid] as usize;
            let pc = popcounts_orig[orig_id];
            if pc == 0 {
                continue;
            }
            total_pos_ones += pc as usize;
            let src = &raw_fps[orig_id * w..(orig_id + 1) * w];
            let dst = &mut fps_perm[iid * w..(iid + 1) * w];
            for wi in 0..w {
                let mut word = src[wi];
                let bit_base = wi * 64;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let rank = orig_to_asc[bit_base + tz] as usize;
                    dst[rank >> 6] |= 1u64 << (rank & 63);
                    word &= word - 1;
                }
            }
            fold128[iid] = Fold128::from_words(dst, pc);
        }

        // Step 5: Build Positional Popcount-Bucketed Prefix Inverted Index sorted by `rem_B` DESCENDING.
        let num_buckets = non_empty_buckets.len();
        let use_flat = m.saturating_mul(num_buckets) <= 2_000_000;
        let mut postings = vec![Posting { rem: 0, id: 0 }; total_pos_ones];

        let post_dir = if use_flat {
            let cells = m * num_buckets;
            let mut cell_counts = vec![0u32; cells];
            for (bi, &b_u32) in non_empty_buckets.iter().enumerate() {
                let b = b_u32 as usize;
                let s0 = bucket_offsets[b] as usize;
                let s1 = bucket_offsets[b + 1] as usize;
                for iid in s0..s1 {
                    let row = &fps_perm[iid * w..(iid + 1) * w];
                    for wi in 0..w {
                        let mut word = row[wi];
                        let bit_base = wi * 64;
                        while word != 0 {
                            let tz = word.trailing_zeros() as usize;
                            let rank = bit_base + tz;
                            cell_counts[bi * m + rank] += 1;
                            word &= word - 1;
                        }
                    }
                }
            }
            let mut offsets = vec![0u32; cells + 1];
            let mut pos = 0u32;
            for i in 0..cells {
                offsets[i] = pos;
                pos += cell_counts[i];
            }
            offsets[cells] = pos;
            let mut cur = offsets[..cells].to_vec();

            for (bi, &b_u32) in non_empty_buckets.iter().enumerate() {
                let b = b_u32 as usize;
                let s0 = bucket_offsets[b] as usize;
                let s1 = bucket_offsets[b + 1] as usize;
                for iid in s0..s1 {
                    let row = &fps_perm[iid * w..(iid + 1) * w];
                    let mut rem = b_u32;
                    for wi in 0..w {
                        let mut word = row[wi];
                        let bit_base = wi * 64;
                        while word != 0 {
                            let tz = word.trailing_zeros() as usize;
                            let rank = bit_base + tz;
                            let cell = bi * m + rank;
                            let dst_idx = cur[cell] as usize;
                            postings[dst_idx] = Posting {
                                rem,
                                id: iid as u32,
                            };
                            cur[cell] = (dst_idx + 1) as u32;
                            rem -= 1;
                            word &= word - 1;
                        }
                    }
                }
            }

            // Sort every `(rank, bi)` posting slice by `rem` DESCENDING (then `id` ascending):
            for cell in 0..cells {
                let p0 = offsets[cell] as usize;
                let p1 = offsets[cell + 1] as usize;
                if p1 - p0 > 1 {
                    postings[p0..p1].sort_unstable_by(|x, y| {
                        y.rem.cmp(&x.rem).then_with(|| x.id.cmp(&y.id))
                    });
                }
            }

            PostingDir::Flat { m, offsets }
        } else {
            // Sparse directory fallback for huge `M * num_buckets`:
            let mut per_rank: Vec<Vec<(u32, Posting)>> = vec![Vec::new(); m];
            for (bi, &b_u32) in non_empty_buckets.iter().enumerate() {
                let b = b_u32 as usize;
                let s0 = bucket_offsets[b] as usize;
                let s1 = bucket_offsets[b + 1] as usize;
                for iid in s0..s1 {
                    let row = &fps_perm[iid * w..(iid + 1) * w];
                    let mut rem = b_u32;
                    for wi in 0..w {
                        let mut word = row[wi];
                        let bit_base = wi * 64;
                        while word != 0 {
                            let tz = word.trailing_zeros() as usize;
                            let rank = bit_base + tz;
                            per_rank[rank].push((
                                bi as u32,
                                Posting {
                                    rem,
                                    id: iid as u32,
                                },
                            ));
                            rem -= 1;
                            word &= word - 1;
                        }
                    }
                }
            }
            let mut rank_offsets = Vec::with_capacity(m + 1);
            let mut entries = Vec::new();
            let mut write_pos = 0usize;
            for rank in 0..m {
                rank_offsets.push(entries.len() as u32);
                let list = &mut per_rank[rank];
                if list.is_empty() {
                    continue;
                }
                list.sort_unstable_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then_with(|| b.1.rem.cmp(&a.1.rem))
                        .then_with(|| a.1.id.cmp(&b.1.id))
                });
                let mut i = 0usize;
                while i < list.len() {
                    let bi = list[i].0;
                    let start = write_pos as u32;
                    let mut cnt = 0u32;
                    while i < list.len() && list[i].0 == bi {
                        postings[write_pos] = list[i].1;
                        write_pos += 1;
                        cnt += 1;
                        i += 1;
                    }
                    entries.push((bi, start, cnt));
                }
            }
            rank_offsets.push(entries.len() as u32);
            PostingDir::Sparse {
                rank_offsets,
                entries,
            }
        };

        // Step 6: Select up to `NUM_PIVOTS` diverse non-empty pivots via Farthest-First Traversal
        // (`multi_pivot_threshold_prune_sound`, `pivot_topk_prune_sound`).
        let pos_start = if n > 0 { bucket_offsets[1] as usize } else { 0 };
        let n_pos = n.saturating_sub(pos_start);
        let mut pivots_perm = Vec::new();
        let mut pivot_pops = Vec::new();
        let mut pivot_cu = Vec::new();
        let num_pivots;

        if n_pos >= 16 && w > 0 {
            let sample_count = n_pos.min(256);
            let stride = (n_pos / sample_count).max(1);
            let mut sample_iids = Vec::with_capacity(sample_count);
            let mut idx = pos_start;
            while idx < n && sample_iids.len() < sample_count {
                sample_iids.push(idx);
                idx += stride;
            }
            let target_r = NUM_PIVOTS.min(sample_iids.len());
            let mut chosen = Vec::with_capacity(target_r);
            // Seed with median-popcount sample:
            chosen.push(sample_iids[sample_iids.len() / 2]);
            let mut min_dist = vec![f64::INFINITY; sample_iids.len()];

            for _ in 1..target_r {
                let last_p = *chosen.last().unwrap();
                let p_row = &fps_perm[last_p * w..(last_p + 1) * w];
                let p_pop = popcounts_orig[internal_to_orig[last_p] as usize];
                let mut best_s = 0usize;
                let mut best_d = -1.0f64;
                for (si, &cand) in sample_iids.iter().enumerate() {
                    let c_row = &fps_perm[cand * w..(cand + 1) * w];
                    let c_pop = popcounts_orig[internal_to_orig[cand] as usize];
                    let inter = exact_inter_words(p_row, c_row);
                    let d = 1.0 - tanimoto_f64_from_counts(p_pop, c_pop, inter);
                    if d < min_dist[si] {
                        min_dist[si] = d;
                    }
                    if min_dist[si] > best_d {
                        best_d = min_dist[si];
                        best_s = si;
                    }
                }
                if best_d <= 0.0 {
                    break;
                }
                chosen.push(sample_iids[best_s]);
            }

            num_pivots = chosen.len();
            pivots_perm.resize(num_pivots * w, 0u64);
            pivot_pops.reserve(num_pivots);
            for (r, &piid) in chosen.iter().enumerate() {
                pivots_perm[r * w..(r + 1) * w]
                    .copy_from_slice(&fps_perm[piid * w..(piid + 1) * w]);
                pivot_pops.push(popcounts_orig[internal_to_orig[piid] as usize]);
            }

            pivot_cu.resize(n * num_pivots, (0u32, 1u32));
            for iid in 0..n {
                let b_pop = popcounts_orig[internal_to_orig[iid] as usize];
                let b_row = &fps_perm[iid * w..(iid + 1) * w];
                let base = iid * num_pivots;
                for r in 0..num_pivots {
                    let p_row = &pivots_perm[r * w..(r + 1) * w];
                    let c = simd::exact_inter_opt(b_row, p_row);
                    let u = b_pop + pivot_pops[r] - c; // always > 0 since pivot_pops[r] > 0!
                    pivot_cu[base + r] = (c, u);
                }
            }
        } else {
            num_pivots = 0;
        }

        // Step 7: Build Hybrid Bit-Plane CSA + Tiled CSR Sparse Bulk Engine.
        let bulk_engine =
            HybridBulkEngine::build(&raw_fps, n, n_bits, Some(&freqs), Some(&popcounts_orig));

        TanimotoIndex {
            n,
            n_bits,
            w,
            max_pop,
            raw_fps,
            popcounts_orig,
            orig_to_asc,
            first_active_rank,
            internal_to_orig,
            bucket_offsets,
            non_empty_buckets,
            fps_perm,
            fold128,
            num_pivots,
            pivots_perm,
            pivot_pops,
            pivot_cu,
            post_dir,
            postings,
            bulk_engine,
        }
    }

    /// Retrieve posting slice for `(asc_rank, dense_bucket_idx)`.
    #[inline(always)]
    fn postings_for(&self, rank: u32, bi: usize) -> &[Posting] {
        match &self.post_dir {
            PostingDir::Flat { m, offsets } => {
                let cell = bi * (*m) + (rank as usize);
                let s0 = offsets[cell] as usize;
                let s1 = offsets[cell + 1] as usize;
                &self.postings[s0..s1]
            }
            PostingDir::Sparse {
                rank_offsets,
                entries,
            } => {
                let r0 = rank_offsets[rank as usize] as usize;
                let r1 = rank_offsets[rank as usize + 1] as usize;
                let slice = &entries[r0..r1];
                let target = bi as u32;
                match slice.binary_search_by_key(&target, |e| e.0) {
                    Ok(idx) => {
                        let (_, s0, len) = slice[idx];
                        &self.postings[s0 as usize..(s0 + len) as usize]
                    }
                    Err(_) => &[],
                }
            }
        }
    }

    /// Permute a raw query into `scratch.q_perm` + sorted `scratch.q_ranks` + `Fold128`.
    /// Pivot coordinates are computed lazily via `ensure_query_pivots` only when needed.
    #[inline]
    pub(crate) fn prepare_query(&self, query: &[u64], scratch: &mut QueryScratch) -> (u32, Fold128) {
        let mask = tail_word_mask(self.n_bits);
        scratch.q_perm.clear();
        scratch.q_perm.resize(self.w, 0u64);
        scratch.q_ranks.clear();

        for wi in 0..self.w {
            let mut word = query[wi];
            if wi + 1 == self.w {
                word &= mask;
            }
            let bit_base = wi * 64;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let rank = self.orig_to_asc[bit_base + tz];
                scratch.q_ranks.push(rank);
                let r = rank as usize;
                scratch.q_perm[r >> 6] |= 1u64 << (r & 63);
                word &= word - 1;
            }
        }
        scratch.q_ranks.sort_unstable();
        let a = scratch.q_ranks.len() as u32;
        let q_fold = Fold128::from_words(&scratch.q_perm, a);
        scratch.q_pivots.clear();
        (a, q_fold)
    }

    #[inline]
    fn ensure_query_pivots(&self, a: u32, scratch: &mut QueryScratch) {
        if !scratch.q_pivots.is_empty() || self.num_pivots == 0 {
            return;
        }
        for r in 0..self.num_pivots {
            let p_row = &self.pivots_perm[r * self.w..(r + 1) * self.w];
            let c = exact_inter_words(&scratch.q_perm, p_row);
            let u = a + self.pivot_pops[r] - c;
            scratch.q_pivots.push((c, u));
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn max_pop(&self) -> u32 {
        self.max_pop
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn orig_to_asc(&self) -> &[u32] {
        &self.orig_to_asc
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn first_active_rank(&self) -> u32 {
        self.first_active_rank
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn internal_to_orig(&self) -> &[u32] {
        &self.internal_to_orig
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn bucket_offsets(&self) -> &[u32] {
        &self.bucket_offsets
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn non_empty_buckets(&self) -> &[u32] {
        &self.non_empty_buckets
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn fps_perm(&self) -> &[u64] {
        &self.fps_perm
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn fold128(&self) -> &[Fold128] {
        &self.fold128
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn post_dir(&self) -> &PostingDir {
        &self.post_dir
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn postings(&self) -> &[Posting] {
        &self.postings
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn popcounts_orig(&self) -> &[u32] {
        &self.popcounts_orig
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn raw_fps(&self) -> &[u64] {
        &self.raw_fps
    }

    // ------------------------------------------------------------------------
    // 1. Exact Bulk 1-to-N
    // ------------------------------------------------------------------------

    pub fn bulk_similarity(&self, query: &[u64], out: &mut [f64], backend: u32) {
        self.bulk_similarity_mt(query, out, backend, 1);
    }

    pub fn bulk_similarity_mt(&self, query: &[u64], out: &mut [f64], backend: u32, threads: u32) {
        if self.n == 0 {
            return;
        }
        let eff = resolve_backend(backend);
        if eff == BACKEND_NAIVE {
            let mask = tail_word_mask(self.n_bits);
            let q_pop = popcount_packed(query, self.n_bits);
            if q_pop == 0 {
                out[..self.n].fill(0.0);
                return;
            }
            for j in 0..self.n {
                let trow = &self.raw_fps[j * self.w..(j + 1) * self.w];
                let mut c = 0u32;
                for wi in 0..(self.w - 1) {
                    c += (query[wi] & trow[wi]).count_ones();
                }
                c += ((query[self.w - 1] & mask) & trow[self.w - 1]).count_ones();
                out[j] = tanimoto_f64_from_counts(q_pop, self.popcounts_orig[j], c);
            }
            return;
        }
        if eff == BACKEND_OPT {
            let nt = resolve_threads(threads, eff);
            self.bulk_engine.bulk_all_opt_mt(query, out, nt);
            return;
        }
        // Pure scalar Lean-verified Hybrid Bit-Plane CSA + Sparse Tail (`BACKEND_ALGO` / Phase 2):
        with_scratch(|scratch| {
            self.bulk_engine.bulk_range_algo(query, 0, out, &mut scratch.bulk);
        });
    }

    // ------------------------------------------------------------------------
    // 2. Exact All-Pairs N-to-N
    // ------------------------------------------------------------------------

    pub fn all_pairs_similarity(&self, upper_triangle: bool, out: &mut [f64], backend: u32) {
        self.all_pairs_similarity_mt(upper_triangle, out, backend, 1);
    }

    pub fn all_pairs_similarity_mt(
        &self,
        upper_triangle: bool,
        out: &mut [f64],
        backend: u32,
        threads: u32,
    ) {
        let n = self.n;
        if n == 0 {
            return;
        }
        let eff = resolve_backend(backend);
        if eff == BACKEND_NAIVE {
            all_pairs_naive_impl(&self.raw_fps, &self.popcounts_orig, n, self.w, upper_triangle, out);
            return;
        }
        if eff == BACKEND_OPT {
            let nt = resolve_threads(threads, eff);
            all_pairs_hybrid_opt_mt(&self.bulk_engine, &self.raw_fps, upper_triangle, out, nt);
            return;
        }
        all_pairs_hybrid_algo(&self.bulk_engine, &self.raw_fps, upper_triangle, out);
    }

    // ------------------------------------------------------------------------
    // 3. Exact Threshold Search 1-to-N (`unified_threshold_pipeline_exact`)
    // ------------------------------------------------------------------------

    pub fn threshold_search_f64(
        &self,
        query: &[u64],
        tau: f64,
        backend: u32,
        out_idx: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        self.threshold_search_f64_mt(query, tau, backend, 1, out_idx, out_scores);
    }

    pub fn threshold_search_f64_mt(
        &self,
        query: &[u64],
        tau: f64,
        backend: u32,
        threads: u32,
        out_idx: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        out_idx.clear();
        out_scores.clear();
        if self.n == 0 || tau.is_nan() || tau > 1.0 {
            return;
        }
        if tau <= 0.0 {
            // Every target passes `T >= tau` (including empty query / empty targets):
            out_idx.extend(0..(self.n as u32));
            out_scores.resize(self.n, 0.0);
            self.bulk_similarity_mt(query, out_scores, backend, threads);
            return;
        }
        let spec = ThresholdSpec::from_float(tau);
        self.threshold_search_spec(query, spec, backend, threads, out_idx, out_scores);
    }

    pub fn threshold_search_rational(
        &self,
        query: &[u64],
        p: u64,
        q: u64,
        backend: u32,
        out_idx: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        self.threshold_search_rational_mt(query, p, q, backend, 1, out_idx, out_scores);
    }

    pub fn threshold_search_rational_mt(
        &self,
        query: &[u64],
        p: u64,
        q: u64,
        backend: u32,
        threads: u32,
        out_idx: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        out_idx.clear();
        out_scores.clear();
        if self.n == 0 || q == 0 || p > q {
            return;
        }
        if p == 0 {
            out_idx.extend(0..(self.n as u32));
            out_scores.resize(self.n, 0.0);
            self.bulk_similarity_mt(query, out_scores, backend, threads);
            return;
        }
        let spec = ThresholdSpec::Rational { p, q };
        self.threshold_search_spec(query, spec, backend, threads, out_idx, out_scores);
    }

    fn threshold_search_spec(
        &self,
        query: &[u64],
        spec: ThresholdSpec,
        backend: u32,
        threads: u32,
        out_idx: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        let eff = resolve_backend(backend);
        let use_simd = eff == BACKEND_OPT;
        let nt = resolve_threads(threads, eff);
        if eff == BACKEND_NAIVE {
            let mask = tail_word_mask(self.n_bits);
            let a = popcount_packed(query, self.n_bits);
            if a == 0 {
                return;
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
                let c_min = spec.c_min(a, b);
                if c >= c_min {
                    out_idx.push(j as u32);
                    out_scores.push(tanimoto_f64_from_counts(a, b, c));
                }
            }
            return;
        }

        // Lean-verified 5-Stage Pipeline (`unified_threshold_pipeline_exact`):
        with_scratch(|scratch| {
            let (a, q_fold) = self.prepare_query(query, scratch);
            if a == 0 {
                return;
            }
            // Stage 0: Swamidass-Baldi tight popcount window (`popcount_window_necessary`)
            let (b_min, b_max) = spec.popcount_window(a, self.max_pop);
            if b_min > b_max {
                return;
            }
            // Low-selectivity regime check: if threshold is low enough that the division-free
            // L1-tiled Hybrid Bit-Plane CSA + Sparse Tail scan beats prefix posting traversal,
            // run it directly! (AVX-512 CSA is ~6x faster than scalar CSA, so its crossover
            // extends up to `tau <= 0.60`, while `tau >= 0.65` stays on the 5-stage prefix index.)
            if self.bulk_engine.supports_tiled_scan() {
                let c_self = spec.c_min(a, a);
                let use_csa = if use_simd {
                    c_self <= a && (a - c_self + 1) > 12 && c_self * 4 <= a * 3
                } else {
                    c_self <= a && (a - c_self + 1) > 18 && c_self * 3 < a * 2
                };
                if use_csa {
                    self.bulk_engine.threshold_scan(
                        query,
                        spec,
                        use_simd,
                        nt,
                        out_idx,
                        out_scores,
                        &mut scratch.bulk,
                    );
                    return;
                }
            }

            let piv_rat = if self.num_pivots > 0 {
                spec.pivot_rational()
            } else {
                None
            };
            let active_start = scratch.q_ranks.partition_point(|&r| r < self.first_active_rank);

            let start_pos = self.non_empty_buckets.partition_point(|&b| b < b_min);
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

                // Stage 1: Positional Prefix Inverted Index vs Adaptive Bucket Scan
                let p_len = (a - c_min + 1) as usize;
                if active_start >= p_len {
                    // All prefix bits of query `A` are inactive in DB -> zero matches possible!
                    continue;
                }
                let active_prefix = &scratch.q_ranks[active_start..p_len];
                let use_bucket_scan = if active_prefix.len() > 16 {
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
                            let inter = if use_simd {
                                simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                            } else {
                                verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                            };
                            if let Some(c) = inter {
                                out_idx.push(self.internal_to_orig[iid]);
                                out_scores.push(tanimoto_f64_from_counts(a, b, c));
                            }
                        }
                    } else {
                        for iid in b_start..b_end {
                            if q_fold.upper_bound(&self.fold128[iid]) < c_min {
                                continue;
                            }
                            let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                            let inter = if use_simd {
                                simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                            } else {
                                verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                            };
                            if let Some(c) = inter {
                                out_idx.push(self.internal_to_orig[iid]);
                                out_scores.push(tanimoto_f64_from_counts(a, b, c));
                            }
                        }
                    }
                } else {
                    let epoch = scratch.next_epoch(b_len);
                    for &rank in &scratch.q_ranks[active_start..p_len] {
                        let sl = self.postings_for(rank, bi);
                        for entry in sl {
                            // Exact descending-`rem_B` early stop (`positional_prefix_filter_complete`)!
                            if entry.rem < c_min {
                                break;
                            }
                            let iid = entry.id as usize;
                            let local = iid - b_start;
                            if scratch.seen_epoch[local] == epoch {
                                continue;
                            }
                            scratch.seen_epoch[local] = epoch;

                            // Stage 2: 128-bit OR-fold (`packed_orFold128_bound`)
                            if q_fold.upper_bound(&self.fold128[iid]) < c_min {
                                continue;
                            }
                            // Stage 3: Two-sided Hamming-budget early stop (`word_prefix_hamming_early_stop`)
                            let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                            let inter = if use_simd {
                                simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                            } else {
                                verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                            };
                            if let Some(c) = inter {
                                out_idx.push(self.internal_to_orig[iid]);
                                out_scores.push(tanimoto_f64_from_counts(a, b, c));
                            }
                        }
                    }
                }
            }
        });

        // Deterministic canonical order (ascending `orig_id`) matching naive scan:
        if out_idx.len() > 1 {
            let mut pairs: Vec<(u32, f64)> = out_idx
                .iter()
                .copied()
                .zip(out_scores.iter().copied())
                .collect();
            pairs.sort_unstable_by_key(|&(id, _)| id);
            out_idx.clear();
            out_scores.clear();
            for (id, sc) in pairs {
                out_idx.push(id);
                out_scores.push(sc);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 4. Exact All-Pairs Threshold Search (`threshold_prefix_index_complete`)
    // ------------------------------------------------------------------------

    pub fn all_pairs_threshold_f64(
        &self,
        tau: f64,
        upper_triangle: bool,
        backend: u32,
        out_rows: &mut Vec<u32>,
        out_cols: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        self.all_pairs_threshold_f64_mt(tau, upper_triangle, backend, 1, out_rows, out_cols, out_scores);
    }

    pub fn all_pairs_threshold_f64_mt(
        &self,
        tau: f64,
        upper_triangle: bool,
        backend: u32,
        threads: u32,
        out_rows: &mut Vec<u32>,
        out_cols: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        out_rows.clear();
        out_cols.clear();
        out_scores.clear();
        if self.n == 0 || tau.is_nan() || tau > 1.0 {
            return;
        }
        if tau <= 0.0 {
            self.all_pairs_emit_all(upper_triangle, backend, threads, out_rows, out_cols, out_scores);
            return;
        }
        let spec = ThresholdSpec::from_float(tau);
        self.all_pairs_threshold_spec(spec, upper_triangle, backend, threads, out_rows, out_cols, out_scores);
    }

    pub fn all_pairs_threshold_rational(
        &self,
        p: u64,
        q: u64,
        upper_triangle: bool,
        backend: u32,
        out_rows: &mut Vec<u32>,
        out_cols: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        self.all_pairs_threshold_rational_mt(p, q, upper_triangle, backend, 1, out_rows, out_cols, out_scores);
    }

    pub fn all_pairs_threshold_rational_mt(
        &self,
        p: u64,
        q: u64,
        upper_triangle: bool,
        backend: u32,
        threads: u32,
        out_rows: &mut Vec<u32>,
        out_cols: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        out_rows.clear();
        out_cols.clear();
        out_scores.clear();
        if self.n == 0 || q == 0 || p > q {
            return;
        }
        if p == 0 {
            self.all_pairs_emit_all(upper_triangle, backend, threads, out_rows, out_cols, out_scores);
            return;
        }
        let spec = ThresholdSpec::Rational { p, q };
        self.all_pairs_threshold_spec(spec, upper_triangle, backend, threads, out_rows, out_cols, out_scores);
    }

    fn all_pairs_emit_all(
        &self,
        upper_triangle: bool,
        backend: u32,
        threads: u32,
        out_rows: &mut Vec<u32>,
        out_cols: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        let n = self.n;
        if upper_triangle {
            let total = n * n.saturating_sub(1) / 2;
            let mut sims = vec![0.0f64; total];
            self.all_pairs_similarity_mt(true, &mut sims, backend, threads);
            out_rows.reserve(total);
            out_cols.reserve(total);
            out_scores.reserve(total);
            let mut k = 0usize;
            for i in 0..n {
                for j in (i + 1)..n {
                    out_rows.push(i as u32);
                    out_cols.push(j as u32);
                    out_scores.push(sims[k]);
                    k += 1;
                }
            }
        } else {
            let total = n * n;
            let mut sims = vec![0.0f64; total];
            self.all_pairs_similarity_mt(false, &mut sims, backend, threads);
            out_rows.reserve(total);
            out_cols.reserve(total);
            out_scores.reserve(total);
            for i in 0..n {
                for j in 0..n {
                    out_rows.push(i as u32);
                    out_cols.push(j as u32);
                    out_scores.push(sims[i * n + j]);
                }
            }
        }
    }

    /// Process a single internal molecule `(bi_a, a, iid_i)` in All-Pairs Threshold join.
    #[inline]
    fn all_pairs_threshold_one_mol(
        &self,
        bi_a: usize,
        a: u32,
        b_max: u32,
        iid_i: usize,
        spec: ThresholdSpec,
        piv_rat: Option<(u64, u64)>,
        upper_triangle: bool,
        use_simd: bool,
        a_ranks: &mut Vec<u32>,
        scratch: &mut QueryScratch,
        out_rows: &mut Vec<u32>,
        out_cols: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        let orig_i = self.internal_to_orig[iid_i];
        if !upper_triangle {
            out_rows.push(orig_i);
            out_cols.push(orig_i);
            out_scores.push(1.0);
        }
        if b_max < a {
            return;
        }
        let a_words = &self.fps_perm[iid_i * self.w..(iid_i + 1) * self.w];
        let a_fold = self.fold128[iid_i];
        let a_piv_base = iid_i * self.num_pivots;

        a_ranks.clear();
        for wi in 0..self.w {
            let mut word = a_words[wi];
            let bit_base = wi * 64;
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                a_ranks.push((bit_base + tz) as u32);
                word &= word - 1;
            }
        }

        for bi_b in bi_a..self.non_empty_buckets.len() {
            let b = self.non_empty_buckets[bi_b];
            if b > b_max {
                break;
            }
            let c_min = spec.c_min(a, b);
            if c_min > a {
                continue;
            }
            let b_start = self.bucket_offsets[b as usize] as usize;
            let b_end = self.bucket_offsets[b as usize + 1] as usize;
            let b_len = b_end - b_start;
            let same_bucket = bi_b == bi_a;

            let p_len = (a - c_min + 1) as usize;
            let use_bucket_scan = if p_len > 16 {
                let mut est = 0usize;
                for &rank in &a_ranks[..p_len] {
                    let sl = self.postings_for(rank, bi_b);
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
                let j_start = if same_bucket { iid_i + 1 } else { b_start };
                for iid_j in j_start..b_end {
                    if a_fold.upper_bound(&self.fold128[iid_j]) < c_min {
                        continue;
                    }
                    if let Some((pp, pq)) = piv_rat {
                        let j_base = iid_j * self.num_pivots;
                        let u64_safe = self.n_bits <= 32768 && pq <= (1u64 << 30);
                        if pivot_prunes(
                            &self.pivot_cu[a_piv_base..a_piv_base + self.num_pivots],
                            &self.pivot_cu[j_base..j_base + self.num_pivots],
                            pp,
                            pq,
                            u64_safe,
                        ) {
                            continue;
                        }
                    }
                    let b_words = &self.fps_perm[iid_j * self.w..(iid_j + 1) * self.w];
                    let inter = if use_simd {
                        simd::verify_hamming_opt(a_words, b_words, a, b, c_min)
                    } else {
                        verify_hamming_early_stop(a_words, b_words, a, b, c_min)
                    };
                    if let Some(c) = inter {
                        let orig_j = self.internal_to_orig[iid_j];
                        let sc = tanimoto_f64_from_counts(a, b, c);
                        if upper_triangle {
                            let (r, col) = if orig_i < orig_j {
                                (orig_i, orig_j)
                            } else {
                                (orig_j, orig_i)
                            };
                            out_rows.push(r);
                            out_cols.push(col);
                            out_scores.push(sc);
                        } else {
                            out_rows.push(orig_i);
                            out_cols.push(orig_j);
                            out_scores.push(sc);
                            out_rows.push(orig_j);
                            out_cols.push(orig_i);
                            out_scores.push(sc);
                        }
                    }
                }
            } else {
                let epoch = scratch.next_epoch(b_len);
                for &rank in &a_ranks[..p_len] {
                    let sl = self.postings_for(rank, bi_b);
                    for entry in sl {
                        if entry.rem < c_min {
                            break;
                        }
                        let iid_j = entry.id as usize;
                        if same_bucket && iid_j <= iid_i {
                            continue;
                        }
                        let local = iid_j - b_start;
                        if scratch.seen_epoch[local] == epoch {
                            continue;
                        }
                        scratch.seen_epoch[local] = epoch;

                        if a_fold.upper_bound(&self.fold128[iid_j]) < c_min {
                            continue;
                        }
                        let b_words = &self.fps_perm[iid_j * self.w..(iid_j + 1) * self.w];
                        let inter = if use_simd {
                            simd::verify_hamming_opt(a_words, b_words, a, b, c_min)
                        } else {
                            verify_hamming_early_stop(a_words, b_words, a, b, c_min)
                        };
                        if let Some(c) = inter {
                            let orig_j = self.internal_to_orig[iid_j];
                            let sc = tanimoto_f64_from_counts(a, b, c);
                            if upper_triangle {
                                let (r, col) = if orig_i < orig_j {
                                    (orig_i, orig_j)
                                } else {
                                    (orig_j, orig_i)
                                };
                                out_rows.push(r);
                                out_cols.push(col);
                                out_scores.push(sc);
                            } else {
                                out_rows.push(orig_i);
                                out_cols.push(orig_j);
                                out_scores.push(sc);
                                out_rows.push(orig_j);
                                out_cols.push(orig_i);
                                out_scores.push(sc);
                            }
                        }
                    }
                }
            }
        }
    }

    fn all_pairs_threshold_spec(
        &self,
        spec: ThresholdSpec,
        upper_triangle: bool,
        backend: u32,
        threads: u32,
        out_rows: &mut Vec<u32>,
        out_cols: &mut Vec<u32>,
        out_scores: &mut Vec<f64>,
    ) {
        let eff = resolve_backend(backend);
        let use_simd = eff == BACKEND_OPT;
        if eff == BACKEND_NAIVE {
            for i in 0..self.n {
                let a = self.popcounts_orig[i];
                if a == 0 {
                    continue;
                }
                if !upper_triangle {
                    out_rows.push(i as u32);
                    out_cols.push(i as u32);
                    out_scores.push(1.0);
                }
                let row_i = &self.raw_fps[i * self.w..(i + 1) * self.w];
                for j in (i + 1)..self.n {
                    let b = self.popcounts_orig[j];
                    if b == 0 {
                        continue;
                    }
                    let row_j = &self.raw_fps[j * self.w..(j + 1) * self.w];
                    let c = exact_inter_words(row_i, row_j);
                    if c >= spec.c_min(a, b) {
                        let sc = tanimoto_f64_from_counts(a, b, c);
                        out_rows.push(i as u32);
                        out_cols.push(j as u32);
                        out_scores.push(sc);
                        if !upper_triangle {
                            out_rows.push(j as u32);
                            out_cols.push(i as u32);
                            out_scores.push(sc);
                        }
                    }
                }
            }
            if !upper_triangle {
                sort_pair_triples(out_rows, out_cols, out_scores);
            }
            return;
        }

        let piv_rat = if self.num_pivots > 0 {
            spec.pivot_rational()
        } else {
            None
        };
        let n_threads = resolve_threads(threads, eff);
        let eff_nt = pool::effective_threads(n_threads);

        if eff_nt > 1 && self.n >= 256 {
            // Dynamic load-balanced work-stealing across non-empty molecules via persistent pool:
            let pos_start = self.bucket_offsets[1] as usize;
            let total_pos = self.n.saturating_sub(pos_start);
            if total_pos == 0 {
                return;
            }
            // Precompute per-molecule `(bi_a, a, b_max)` lookup for O(1) work-stealing:
            let mut mol_meta: Vec<(usize, u32, u32)> = Vec::with_capacity(total_pos);
            for (bi_a, &a) in self.non_empty_buckets.iter().enumerate() {
                let (_, b_max) = spec.popcount_window(a, self.max_pop);
                let cnt = (self.bucket_offsets[a as usize + 1] - self.bucket_offsets[a as usize]) as usize;
                for _ in 0..cnt {
                    mol_meta.push((bi_a, a, b_max));
                }
            }
            let next_idx = AtomicUsize::new(0);
            let meta_ref = &mol_meta;
            let partials: Vec<Mutex<(Vec<u32>, Vec<u32>, Vec<f64>)>> = (0..eff_nt)
                .map(|_| Mutex::new((Vec::new(), Vec::new(), Vec::new())))
                .collect();

            pool::parallel_run(eff_nt, |tid, _| {
                let mut tr = Vec::new();
                let mut tc = Vec::new();
                let mut ts = Vec::new();
                let mut a_ranks = Vec::with_capacity(self.max_pop as usize);
                with_scratch(|scratch| loop {
                    let start = next_idx.fetch_add(32, AtomicOrdering::Relaxed);
                    if start >= total_pos {
                        break;
                    }
                    let end = (start + 32).min(total_pos);
                    for off in start..end {
                        let (bi_a, a, b_max) = meta_ref[off];
                        let iid_i = pos_start + off;
                        self.all_pairs_threshold_one_mol(
                            bi_a,
                            a,
                            b_max,
                            iid_i,
                            spec,
                            piv_rat,
                            upper_triangle,
                            use_simd,
                            &mut a_ranks,
                            scratch,
                            &mut tr,
                            &mut tc,
                            &mut ts,
                        );
                    }
                });
                let mut g = partials[tid].lock().unwrap_or_else(|e| e.into_inner());
                *g = (tr, tc, ts);
            });
            for p in partials {
                let (tr, tc, ts) = p.into_inner().unwrap_or_else(|e| e.into_inner());
                out_rows.extend_from_slice(&tr);
                out_cols.extend_from_slice(&tc);
                out_scores.extend_from_slice(&ts);
            }
            sort_pair_triples(out_rows, out_cols, out_scores);
            return;
        }

        with_scratch(|scratch| {
            let mut a_ranks = Vec::with_capacity(self.max_pop as usize);
            for (bi_a, &a) in self.non_empty_buckets.iter().enumerate() {
                let (_, b_max) = spec.popcount_window(a, self.max_pop);
                let a_start = self.bucket_offsets[a as usize] as usize;
                let a_end = self.bucket_offsets[a as usize + 1] as usize;
                for iid_i in a_start..a_end {
                    self.all_pairs_threshold_one_mol(
                        bi_a,
                        a,
                        b_max,
                        iid_i,
                        spec,
                        piv_rat,
                        upper_triangle,
                        use_simd,
                        &mut a_ranks,
                        scratch,
                        out_rows,
                        out_cols,
                        out_scores,
                    );
                }
            }
        });

        sort_pair_triples(out_rows, out_cols, out_scores);
    }

    // ------------------------------------------------------------------------
    // 5. Exact Top-K Search (`popcount_bucket_topk_stop`, `tanimoto_order_cross_mul_iff`,
    //    `pivot_topk_prune_sound`)
    // ------------------------------------------------------------------------

    /// Exact Top-K search returning number of hits written to `out_idx[..count]` and `out_scores[..count]`.
    /// Canonical descending similarity order (tie-break by ascending `orig_id`).
    pub fn topk_search(
        &self,
        query: &[u64],
        k: usize,
        min_threshold: f64,
        backend: u32,
        out_idx: &mut [u32],
        out_scores: &mut [f64],
    ) -> usize {
        self.topk_search_mt(query, k, min_threshold, backend, 1, out_idx, out_scores)
    }

    pub fn topk_search_mt(
        &self,
        query: &[u64],
        k: usize,
        min_threshold: f64,
        backend: u32,
        threads: u32,
        out_idx: &mut [u32],
        out_scores: &mut [f64],
    ) -> usize {
        let k_eff = k.min(self.n).min(out_idx.len()).min(out_scores.len());
        if k_eff == 0 || min_threshold.is_nan() || min_threshold > 1.0 {
            return 0;
        }
        let eff = resolve_backend(backend);
        let use_simd = eff == BACKEND_OPT;
        let nt = resolve_threads(threads, eff);

        if eff == BACKEND_NAIVE {
            return self.topk_naive(query, k_eff, min_threshold, out_idx, out_scores);
        }

        // Lean-verified Best-First Popcount-Bucket + Prefix + Fold128 + Pivot Top-K,
        // with adaptive Division-Free Hybrid CSA fallback for diverse/low-`T_k` queries:
        with_scratch(|scratch| {
            let (a, q_fold) = self.prepare_query(query, scratch);
            if a == 0 {
                if min_threshold > 0.0 {
                    return 0;
                }
                for i in 0..k_eff {
                    out_idx[i] = i as u32;
                    out_scores[i] = 0.0;
                }
                return k_eff;
            }

            let floor_spec = if min_threshold > 0.0 {
                Some(ThresholdSpec::from_float(min_threshold))
            } else {
                None
            };
            let (b_lo, b_hi) = match floor_spec {
                Some(spec) => spec.popcount_window(a, self.max_pop),
                None => (1, self.max_pop),
            };
            if b_lo > b_hi {
                if min_threshold <= 0.0 {
                    for i in 0..k_eff {
                        out_idx[i] = i as u32;
                        out_scores[i] = 0.0;
                    }
                    return k_eff;
                }
                return 0;
            }

            // Build exact Best-First bucket ordering by `min(a, b) / max(a, b)` descending:
            scratch.bucket_order.clear();
            let s0 = self.non_empty_buckets.partition_point(|&b| b < b_lo);
            for bi in s0..self.non_empty_buckets.len() {
                let b = self.non_empty_buckets[bi];
                if b > b_hi {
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

            scratch.heap.clear();
            scratch.heap.reserve(k_eff + 1);

            // Two-Phase Adaptive Rare-Bit Warm-Start:
            // Phase A (ultra-cheap, <= 24 probes, ~2-3 us): probe 3 rarest active bits x 2 entries
            // across top 4 closest buckets. Diverse queries fail fast here and jump straight to CSA!
            // Phase B (SAR cluster expansion, <= 384 total probes): ONLY if Phase A found at least
            // 1 high-similarity hit (`T >= 0.40`) and the heap isn't yet saturated above `0.40`,
            // expand across top 24 buckets x 6 rarest active bits x 6 entries to capture the SAR cluster!
            let active_start = scratch.q_ranks.partition_point(|&r| r < self.first_active_rank);
            let n_active = scratch.q_ranks.len().saturating_sub(active_start);
            let n_warm_a = n_active.min(3);
            let warm_buckets_a = scratch.bucket_order.len().min(4);
            let mut warm_probes = 0usize;
            let mut high_sim_hits = 0usize;

            for wi in 0..warm_buckets_a {
                let (b, bi) = scratch.bucket_order[wi];
                if (a.min(b) as u64) * 5 < (a.max(b) as u64) * 2 {
                    break;
                }
                let floor_c = match floor_spec {
                    Some(spec) => spec.c_min(a, b),
                    None => 1,
                };
                if floor_c > a.min(b) {
                    continue;
                }
                let mut cur_c_min = floor_c;
                if scratch.heap.len() == k_eff {
                    let w = *scratch.heap.peek().unwrap();
                    if w.c > 0 {
                        cur_c_min = cur_c_min.max(min_inter_rational(
                            a,
                            b,
                            w.c as u64,
                            w.union_count() as u64,
                        ));
                        if cur_c_min > a.min(b) {
                            continue;
                        }
                    }
                }
                for ri in 0..n_warm_a {
                    let rank = scratch.q_ranks[active_start + ri];
                    let sl = self.postings_for(rank, bi);
                    for entry in sl.iter().take(2) {
                        if entry.rem < cur_c_min {
                            break;
                        }
                        warm_probes += 1;
                        let iid = entry.id as usize;
                        if q_fold.upper_bound(&self.fold128[iid]) < cur_c_min {
                            continue;
                        }
                        let orig_id = self.internal_to_orig[iid];
                        let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                        let inter = if use_simd {
                            simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, cur_c_min)
                        } else {
                            verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, cur_c_min)
                        };
                        if let Some(c) = inter {
                            let ab = a + b;
                            let inserted = heap_try_insert_unique(
                                &mut scratch.heap,
                                k_eff,
                                TopKEntry { c, ab, orig_id },
                            );
                            if inserted {
                                if (c as u64) * 7 >= (ab as u64) * 2 {
                                    high_sim_hits += 1;
                                }
                                if scratch.heap.len() == k_eff {
                                    let w = *scratch.heap.peek().unwrap();
                                    if w.c > 0 {
                                        cur_c_min = floor_c.max(min_inter_rational(
                                            a,
                                            b,
                                            w.c as u64,
                                            w.union_count() as u64,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                if warm_probes >= 24 {
                    break;
                }
            }

            let heap_already_high = scratch.heap.len() == k_eff && {
                let w = *scratch.heap.peek().unwrap();
                w.c > 0 && (w.c as u64) * 5 >= (w.union_count() as u64) * 2
            };

            if !heap_already_high && high_sim_hits >= 1 {
                let n_warm_b = n_active.min(6);
                let warm_buckets_b = scratch.bucket_order.len().min(24);
                for wi in 0..warm_buckets_b {
                    let (b, bi) = scratch.bucket_order[wi];
                    if (a.min(b) as u64) * 5 < (a.max(b) as u64) * 2 {
                        break;
                    }
                    let floor_c = match floor_spec {
                        Some(spec) => spec.c_min(a, b),
                        None => 1,
                    };
                    if floor_c > a.min(b) {
                        continue;
                    }
                    let mut cur_c_min = floor_c;
                    if scratch.heap.len() == k_eff {
                        let w = *scratch.heap.peek().unwrap();
                        if w.c > 0 {
                            cur_c_min = cur_c_min.max(min_inter_rational(
                                a,
                                b,
                                w.c as u64,
                                w.union_count() as u64,
                            ));
                            if cur_c_min > a.min(b) {
                                continue;
                            }
                        }
                    }
                    for ri in 0..n_warm_b {
                        let skip = if wi < warm_buckets_a && ri < n_warm_a { 2 } else { 0 };
                        let rank = scratch.q_ranks[active_start + ri];
                        let sl = self.postings_for(rank, bi);
                        for entry in sl.iter().skip(skip).take(6 - skip) {
                            if entry.rem < cur_c_min {
                                break;
                            }
                            warm_probes += 1;
                            let iid = entry.id as usize;
                            if q_fold.upper_bound(&self.fold128[iid]) < cur_c_min {
                                continue;
                            }
                            let orig_id = self.internal_to_orig[iid];
                            let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                            let inter = if use_simd {
                                simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, cur_c_min)
                            } else {
                                verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, cur_c_min)
                            };
                            if let Some(c) = inter {
                                if heap_try_insert_unique(
                                    &mut scratch.heap,
                                    k_eff,
                                    TopKEntry {
                                        c,
                                        ab: a + b,
                                        orig_id,
                                    },
                                ) && scratch.heap.len() == k_eff
                                {
                                    let w = *scratch.heap.peek().unwrap();
                                    if w.c > 0 {
                                        cur_c_min = floor_c.max(min_inter_rational(
                                            a,
                                            b,
                                            w.c as u64,
                                            w.union_count() as u64,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    if warm_probes >= 384 {
                        break;
                    }
                }
            }

            // Adaptive Regime Switch:
            // If after warm-start `T_k < 0.40` (diverse query or large `k`) and the DB supports
            // tiled Hybrid Bit-Plane CSA scanning, switch directly to the Division-Free Hybrid
            // Bit-Plane CSA + Sparse Tail Top-K scan (`bitPlane_csa_bulk_exact` + `tanimoto_order_cross_mul_iff`)!
            let use_csa_topk = self.bulk_engine.supports_tiled_scan()
                && (scratch.heap.len() < k_eff || {
                    let w = *scratch.heap.peek().unwrap();
                    w.c == 0 || (w.c as u64) * 5 < (w.union_count() as u64) * 2
                });

            if use_csa_topk {
                self.bulk_engine.topk_scan(
                    query,
                    k_eff,
                    floor_spec,
                    use_simd,
                    nt,
                    &mut scratch.heap,
                    &mut scratch.bulk,
                );
            } else {
                // High-Selectivity Regime: Main Best-First Bucket Loop (`popcount_bucket_topk_stop`):
                let u64_safe_base = self.n_bits <= 32768;
                for bi_ord in 0..scratch.bucket_order.len() {
                    let (b, bi) = scratch.bucket_order[bi_ord];

                    // Check Global Stopping Criterion (`popcount_bucket_topk_stop`)!
                    if scratch.heap.len() == k_eff {
                        let worst = *scratch.heap.peek().unwrap();
                        if worst.c > 0 {
                            let worst_u = worst.union_count();
                            if (a.min(b) as u64) * (worst_u as u64)
                                < (worst.c as u64) * (a.max(b) as u64)
                            {
                                break;
                            }
                        }
                    }

                    let floor_c = match floor_spec {
                        Some(spec) => spec.c_min(a, b),
                        None => 1,
                    };
                    let mut c_min = floor_c;
                    let mut piv_c = 0u32;
                    let mut piv_u = 0u32;
                    if scratch.heap.len() == k_eff {
                        let worst = *scratch.heap.peek().unwrap();
                        if worst.c > 0 {
                            piv_c = worst.c;
                            piv_u = worst.union_count();
                            c_min = c_min.max(min_inter_rational(a, b, piv_c as u64, piv_u as u64));
                        }
                    }
                    if c_min > a.min(b) {
                        continue;
                    }

                    let b_start = self.bucket_offsets[b as usize] as usize;
                    let b_end = self.bucket_offsets[b as usize + 1] as usize;
                    let b_len = b_end - b_start;

                    let p_len_init = (a - c_min + 1) as usize;
                    if active_start >= p_len_init {
                        continue;
                    }
                    let active_pref_len = p_len_init - active_start;
                    let use_bucket_scan = if active_pref_len > 16 {
                        let mut est = 0usize;
                        for &rank in &scratch.q_ranks[active_start..p_len_init] {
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
                        if self.num_pivots > 0 && piv_c > 0 {
                            self.ensure_query_pivots(a, scratch);
                        }
                        for iid in b_start..b_end {
                            if q_fold.upper_bound(&self.fold128[iid]) < c_min {
                                continue;
                            }
                            if self.num_pivots > 0 && piv_c > 0 && !scratch.q_pivots.is_empty() {
                                let base = iid * self.num_pivots;
                                if pivot_prunes(
                                    &scratch.q_pivots,
                                    &self.pivot_cu[base..base + self.num_pivots],
                                    piv_c as u64,
                                    piv_u as u64,
                                    u64_safe_base,
                                ) {
                                    continue;
                                }
                            }
                            let b_words = &self.fps_perm[iid * self.w..(iid + 1) * self.w];
                            let inter = if use_simd {
                                simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                            } else {
                                verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                            };
                            if let Some(c) = inter {
                                let entry = TopKEntry {
                                    c,
                                    ab: a + b,
                                    orig_id: self.internal_to_orig[iid],
                                };
                                if heap_try_insert_unique(&mut scratch.heap, k_eff, entry)
                                    && scratch.heap.len() == k_eff
                                {
                                    let worst = *scratch.heap.peek().unwrap();
                                    if worst.c > 0 {
                                        piv_c = worst.c;
                                        piv_u = worst.union_count();
                                        c_min = floor_c.max(min_inter_rational(
                                            a,
                                            b,
                                            piv_c as u64,
                                            piv_u as u64,
                                        ));
                                        if c_min > a.min(b) {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let epoch = scratch.next_epoch(b_len);
                        let mut t = active_start;
                        while t < (a - c_min + 1) as usize {
                            let rank = scratch.q_ranks[t];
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
                                let inter = if use_simd {
                                    simd::verify_hamming_opt(&scratch.q_perm, b_words, a, b, c_min)
                                } else {
                                    verify_hamming_early_stop(&scratch.q_perm, b_words, a, b, c_min)
                                };
                                if let Some(c) = inter {
                                    let cand = TopKEntry {
                                        c,
                                        ab: a + b,
                                        orig_id: self.internal_to_orig[iid],
                                    };
                                    if heap_try_insert_unique(&mut scratch.heap, k_eff, cand)
                                        && scratch.heap.len() == k_eff
                                    {
                                        let worst = *scratch.heap.peek().unwrap();
                                        if worst.c > 0 {
                                            piv_c = worst.c;
                                            piv_u = worst.union_count();
                                            c_min = floor_c.max(min_inter_rational(
                                                a,
                                                b,
                                                piv_c as u64,
                                                piv_u as u64,
                                            ));
                                            if c_min > a.min(b) {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            if c_min > a.min(b) {
                                break;
                            }
                            t += 1;
                        }
                    }
                }
            }

            // Extract & sort in canonical descending Tanimoto, ascending `orig_id`:
            let mut results: Vec<TopKEntry> = scratch.heap.drain().collect();
            // If fewer than `k_eff` positive hits and `min_threshold <= 0.0`, backfill smallest `orig_id`s with 0.0:
            if results.len() < k_eff && min_threshold <= 0.0 {
                let mut id = 0u32;
                let n32 = self.n as u32;
                while results.len() < k_eff && id < n32 {
                    if !results.iter().any(|e| e.orig_id == id) {
                        results.push(TopKEntry {
                            c: 0,
                            ab: 1,
                            orig_id: id,
                        });
                    }
                    id += 1;
                }
            }
            results.sort_unstable_by(|x, y| {
                // Descending Tanimoto, ascending orig_id:
                let lhs = (y.c as u64) * (x.ab as u64);
                let rhs = (x.c as u64) * (y.ab as u64);
                lhs.cmp(&rhs).then_with(|| x.orig_id.cmp(&y.orig_id))
            });
            let cnt = results.len().min(k_eff);
            for i in 0..cnt {
                out_idx[i] = results[i].orig_id;
                out_scores[i] = results[i].score();
            }
            cnt
        })
    }

    fn topk_naive(
        &self,
        query: &[u64],
        k_eff: usize,
        min_threshold: f64,
        out_idx: &mut [u32],
        out_scores: &mut [f64],
    ) -> usize {
        let mask = tail_word_mask(self.n_bits);
        let a = popcount_packed(query, self.n_bits);
        let mut heap: BinaryHeap<TopKEntry> = BinaryHeap::with_capacity(k_eff + 1);
        for j in 0..self.n {
            let b = self.popcounts_orig[j];
            let c = if a == 0 || b == 0 {
                0
            } else {
                let trow = &self.raw_fps[j * self.w..(j + 1) * self.w];
                let mut inter = 0u32;
                for wi in 0..(self.w - 1) {
                    inter += (query[wi] & trow[wi]).count_ones();
                }
                inter += ((query[self.w - 1] & mask) & trow[self.w - 1]).count_ones();
                inter
            };
            let sc = tanimoto_f64_from_counts(a, b, c);
            if sc < min_threshold {
                continue;
            }
            let entry = TopKEntry {
                c,
                ab: if c == 0 { 1 } else { a + b },
                orig_id: j as u32,
            };
            if heap.len() < k_eff {
                heap.push(entry);
            } else if entry.better_than(heap.peek().unwrap()) {
                heap.pop();
                heap.push(entry);
            }
        }
        let mut results: Vec<TopKEntry> = heap.into_vec();
        results.sort_unstable_by(|x, y| {
            let lhs = (y.c as u64) * (x.ab as u64);
            let rhs = (x.c as u64) * (y.ab as u64);
            lhs.cmp(&rhs).then_with(|| x.orig_id.cmp(&y.orig_id))
        });
        let cnt = results.len().min(k_eff);
        for i in 0..cnt {
            out_idx[i] = results[i].orig_id;
            out_scores[i] = results[i].score();
        }
        cnt
    }
}

/// Fast O(log k) heap push when caller guarantees `cand.orig_id` is unique (e.g., tile scans).
#[inline(always)]
fn heap_push_fast(heap: &mut BinaryHeap<TopKEntry>, k_eff: usize, cand: TopKEntry) -> bool {
    if heap.len() < k_eff {
        heap.push(cand);
        return true;
    }
    let worst = *heap.peek().unwrap();
    if !cand.better_than(&worst) {
        return false;
    }
    heap.pop();
    heap.push(cand);
    true
}

/// Insert `cand` into `heap` (capacity `k_eff`) only if `cand.orig_id` is not already present
/// and `cand` improves on the current K-th worst. Returns `true` if the heap was modified.
#[inline]
fn heap_try_insert_unique(heap: &mut BinaryHeap<TopKEntry>, k_eff: usize, cand: TopKEntry) -> bool {
    if heap.len() < k_eff {
        if heap.iter().any(|e| e.orig_id == cand.orig_id) {
            return false;
        }
        heap.push(cand);
        return true;
    }
    let worst = *heap.peek().unwrap();
    if !cand.better_than(&worst) {
        return false;
    }
    if heap.iter().any(|e| e.orig_id == cand.orig_id) {
        return false;
    }
    heap.pop();
    heap.push(cand);
    true
}

fn sort_pair_triples(rows: &mut Vec<u32>, cols: &mut Vec<u32>, scores: &mut Vec<f64>) {
    if rows.len() <= 1 {
        return;
    }
    let mut triples: Vec<(u32, u32, f64)> = rows
        .iter()
        .copied()
        .zip(cols.iter().copied())
        .zip(scores.iter().copied())
        .map(|((r, c), s)| (r, c, s))
        .collect();
    triples.sort_unstable_by_key(|&(r, c, _)| (r, c));
    rows.clear();
    cols.clear();
    scores.clear();
    for (r, c, s) in triples {
        rows.push(r);
        cols.push(c);
        scores.push(s);
    }
}

// ============================================================================
// Stateless Bulk, All-Pairs & Cross-Pairs Engines
// ============================================================================

fn all_pairs_naive_impl(
    raw_fps: &[u64],
    pops: &[u32],
    n: usize,
    w: usize,
    upper_triangle: bool,
    out: &mut [f64],
) {
    if upper_triangle {
        let mut idx = 0usize;
        for i in 0..n {
            let a = pops[i];
            let ri = &raw_fps[i * w..(i + 1) * w];
            for j in (i + 1)..n {
                let b = pops[j];
                if a == 0 || b == 0 {
                    out[idx] = 0.0;
                } else {
                    let rj = &raw_fps[j * w..(j + 1) * w];
                    let c = exact_inter_words(ri, rj);
                    out[idx] = tanimoto_f64_from_counts(a, b, c);
                }
                idx += 1;
            }
        }
    } else {
        for i in 0..n {
            let a = pops[i];
            out[i * n + i] = if a > 0 { 1.0 } else { 0.0 };
            let ri = &raw_fps[i * w..(i + 1) * w];
            for j in (i + 1)..n {
                let b = pops[j];
                let sc = if a == 0 || b == 0 {
                    0.0
                } else {
                    let rj = &raw_fps[j * w..(j + 1) * w];
                    let c = exact_inter_words(ri, rj);
                    tanimoto_f64_from_counts(a, b, c)
                };
                out[i * n + j] = sc;
                out[j * n + i] = sc;
            }
        }
    }
}

fn all_pairs_hybrid_algo(
    engine: &HybridBulkEngine,
    raw_fps: &[u64],
    upper_triangle: bool,
    out: &mut [f64],
) {
    let n = engine.n;
    let w = engine.w;
    with_scratch(|scratch| {
        if upper_triangle {
            let mut offset = 0usize;
            for i in 0..n {
                let rem = n - 1 - i;
                if rem == 0 {
                    break;
                }
                let qi = &raw_fps[i * w..(i + 1) * w];
                engine.bulk_range_algo(qi, i + 1, &mut out[offset..offset + rem], &mut scratch.bulk);
                offset += rem;
            }
        } else {
            let mut row_buf = vec![0.0f64; n];
            for i in 0..n {
                let a = engine.popcounts[i];
                out[i * n + i] = if a > 0 { 1.0 } else { 0.0 };
                let rem = n - 1 - i;
                if rem == 0 {
                    continue;
                }
                let qi = &raw_fps[i * w..(i + 1) * w];
                engine.bulk_range_algo(qi, i + 1, &mut row_buf[..rem], &mut scratch.bulk);
                let row_off = i * n + (i + 1);
                out[row_off..row_off + rem].copy_from_slice(&row_buf[..rem]);
                for k in 0..rem {
                    let j = i + 1 + k;
                    out[j * n + i] = row_buf[k];
                }
            }
        }
    });
}

fn all_pairs_hybrid_opt_mt(
    engine: &HybridBulkEngine,
    raw_fps: &[u64],
    upper_triangle: bool,
    out: &mut [f64],
    n_threads: usize,
) {
    let n = engine.n;
    let w = engine.w;
    if n == 0 {
        return;
    }

    let eff = pool::effective_threads(n_threads);
    if eff <= 1 || n < 128 {
        with_bulk_scratch(|scratch| {
            if upper_triangle {
                let mut offset = 0usize;
                for i in 0..n {
                    let rem = n - 1 - i;
                    if rem == 0 {
                        break;
                    }
                    let qi = &raw_fps[i * w..(i + 1) * w];
                    engine.bulk_range_opt(qi, i + 1, &mut out[offset..offset + rem], scratch);
                    offset += rem;
                }
            } else {
                for i in 0..n {
                    let a = engine.popcounts[i];
                    out[i * n + i] = if a > 0 { 1.0 } else { 0.0 };
                    let rem = n - 1 - i;
                    if rem == 0 {
                        continue;
                    }
                    let qi = &raw_fps[i * w..(i + 1) * w];
                    let row_off = i * n + (i + 1);
                    engine.bulk_range_opt(qi, i + 1, &mut out[row_off..row_off + rem], scratch);
                }
                mirror_upper_to_lower_blocked(out, n);
            }
        });
        return;
    }

    // Load-balanced partition of rows `0..n` by cumulative upper-triangle work via persistent pool!
    // Each thread writes a strictly disjoint contiguous slice of `out` (zero false sharing).
    let total_pairs = n * (n - 1) / 2;
    let target_per_thread = (total_pairs + eff - 1) / eff;
    let mut row_bounds = Vec::with_capacity(eff + 1);
    row_bounds.push(0usize);
    let mut acc = 0usize;
    for i in 0..n {
        acc += n - 1 - i;
        if acc >= target_per_thread && row_bounds.len() < eff {
            row_bounds.push(i + 1);
            acc = 0;
        }
    }
    if *row_bounds.last().unwrap() != n {
        row_bounds.push(n);
    }

    let out_ptr = pool::SyncMutPtr(out.as_mut_ptr());
    let rb_ref = &row_bounds;

    if upper_triangle {
        let mut elem_offsets = Vec::with_capacity(row_bounds.len());
        let mut cur_elem = 0usize;
        elem_offsets.push(0usize);
        for b in 0..(row_bounds.len() - 1) {
            for i in row_bounds[b]..row_bounds[b + 1] {
                cur_elem += n - 1 - i;
            }
            elem_offsets.push(cur_elem);
        }
        let eo_ref = &elem_offsets;
        pool::parallel_run(eff, |tid, _| {
            if tid + 1 >= rb_ref.len() {
                return;
            }
            let r0 = rb_ref[tid];
            let r1 = rb_ref[tid + 1];
            let base = eo_ref[tid];
            let len = eo_ref[tid + 1] - base;
            // SAFETY: `[base..base + len)` is strictly disjoint across `tid` and within `0..total_pairs`.
            let chunk = unsafe { out_ptr.slice_mut(base, len) };
            with_bulk_scratch(|scratch| {
                let mut off = 0usize;
                for i in r0..r1 {
                    let rem = n - 1 - i;
                    if rem == 0 {
                        break;
                    }
                    let qi = &raw_fps[i * w..(i + 1) * w];
                    engine.bulk_range_opt(qi, i + 1, &mut chunk[off..off + rem], scratch);
                    off += rem;
                }
            });
        });
    } else {
        // Phase 1: parallel upper triangle + diagonal directly into disjoint row blocks of `out`:
        pool::parallel_run(eff, |tid, _| {
            if tid + 1 >= rb_ref.len() {
                return;
            }
            let r0 = rb_ref[tid];
            let r1 = rb_ref[tid + 1];
            // SAFETY: `[r0 * n .. r1 * n)` is strictly disjoint across `tid` and within `0..n*n`.
            let chunk = unsafe { out_ptr.slice_mut(r0 * n, (r1 - r0) * n) };
            with_bulk_scratch(|scratch| {
                for i in r0..r1 {
                    let rel = (i - r0) * n;
                    chunk[rel + i] = if engine.popcounts[i] > 0 { 1.0 } else { 0.0 };
                    let rem = n - 1 - i;
                    if rem == 0 {
                        continue;
                    }
                    let qi = &raw_fps[i * w..(i + 1) * w];
                    engine.bulk_range_opt(qi, i + 1, &mut chunk[rel + i + 1..rel + n], scratch);
                }
            });
        });
        // Phase 2: cache-blocked upper-to-lower mirror:
        mirror_upper_to_lower_blocked(out, n);
    }
}

/// Cache-blocked 64x64 mirror of upper triangle `out[i*n + j]` (`i < j`) to lower triangle `out[j*n + i]`.
#[inline]
fn mirror_upper_to_lower_blocked(out: &mut [f64], n: usize) {
    const BLK: usize = 64;
    let mut bi = 0usize;
    while bi < n {
        let i_end = (bi + BLK).min(n);
        // Diagonal block:
        for i in bi..i_end {
            for j in (i + 1)..i_end {
                out[j * n + i] = out[i * n + j];
            }
        }
        // Off-diagonal blocks `(bi..i_end, bj..j_end)` with `bj >= i_end`:
        let mut bj = i_end;
        while bj < n {
            let j_end = (bj + BLK).min(n);
            for i in bi..i_end {
                for j in bj..j_end {
                    out[j * n + i] = out[i * n + j];
                }
            }
            bj += BLK;
        }
        bi += BLK;
    }
}

/// Stateless 1-to-N bulk Tanimoto (`query_nonzero_words_exact` for `algo`, AVX-512 VPOPCNTDQ + MT for `opt`).
pub fn bulk_tanimoto_stateless(
    query: &[u64],
    targets: &[u64],
    n_targets: usize,
    n_bits: u32,
    out: &mut [f64],
    backend: u32,
) {
    bulk_tanimoto_stateless_mt(query, targets, n_targets, n_bits, out, backend, 1);
}

pub fn bulk_tanimoto_stateless_mt(
    query: &[u64],
    targets: &[u64],
    n_targets: usize,
    n_bits: u32,
    out: &mut [f64],
    backend: u32,
    threads: u32,
) {
    if n_targets == 0 {
        return;
    }
    let w = words_for_bits(n_bits);
    if w == 0 || n_bits == 0 {
        out[..n_targets].fill(0.0);
        return;
    }
    let mask = tail_word_mask(n_bits);
    let q_pop = popcount_packed(query, n_bits);
    if q_pop == 0 {
        out[..n_targets].fill(0.0);
        return;
    }

    let eff = resolve_backend(backend);

    if eff == BACKEND_NAIVE {
        for j in 0..n_targets {
            let trow = &targets[j * w..(j + 1) * w];
            let mut pb = 0u32;
            let mut pc = 0u32;
            for wi in 0..(w - 1) {
                let tw = trow[wi];
                pb += tw.count_ones();
                pc += (query[wi] & tw).count_ones();
            }
            let tw = trow[w - 1] & mask;
            let qw = query[w - 1] & mask;
            pb += tw.count_ones();
            pc += (qw & tw).count_ones();
            out[j] = tanimoto_f64_from_counts(q_pop, pb, pc);
        }
        return;
    }

    if eff == BACKEND_OPT {
        let nt = resolve_threads(threads, eff);
        let eff_nt = pool::effective_threads(nt);
        if eff_nt > 1 && n_targets >= 16_384 {
            let out_ptr = pool::SyncMutPtr(out.as_mut_ptr());
            pool::parallel_run(eff_nt, |tid, cnt_t| {
                let chunk = (n_targets + cnt_t - 1) / cnt_t;
                let start = (tid * chunk).min(n_targets);
                let end = (start + chunk).min(n_targets);
                if start >= end {
                    return;
                }
                let t_slice = &targets[start * w..end * w];
                // SAFETY: `[start..end)` is disjoint across `tid` and within `0..n_targets`.
                let out_chunk = unsafe { out_ptr.slice_mut(start, end - start) };
                simd::bulk_stateless_slice_opt(query, q_pop, t_slice, n_bits, out_chunk);
            });
        } else {
            simd::bulk_stateless_slice_opt(query, q_pop, targets, n_bits, &mut out[..n_targets]);
        }
        return;
    }

    // Pure scalar Lean-certified non-zero word projection (`query_nonzero_words_exact`) +
    // zero-intersection skip (`allPairs_symmetry_diag_and_zero`):
    with_scratch(|scratch| {
        let nz = &mut scratch.bulk.nz_words;
        nz.clear();
        for wi in 0..w {
            let mut qw = query[wi];
            if wi + 1 == w {
                qw &= mask;
            }
            if qw != 0 {
                nz.push((wi, qw));
            }
        }
        if nz.len() * 2 <= w {
            for j in 0..n_targets {
                let trow = &targets[j * w..(j + 1) * w];
                let mut pc = 0u32;
                for &(wi, qw) in nz.iter() {
                    pc += (qw & trow[wi]).count_ones();
                }
                if pc == 0 {
                    out[j] = 0.0;
                } else {
                    let pb = popcount_packed(trow, n_bits);
                    out[j] = (pc as f64) / ((q_pop + pb - pc) as f64);
                }
            }
        } else {
            for j in 0..n_targets {
                let trow = &targets[j * w..(j + 1) * w];
                let mut pb = 0u32;
                let mut pc = 0u32;
                for wi in 0..(w - 1) {
                    let tw = trow[wi];
                    pb += tw.count_ones();
                    let qw = query[wi];
                    if qw != 0 {
                        pc += (qw & tw).count_ones();
                    }
                }
                let tw = trow[w - 1] & mask;
                let qw = query[w - 1] & mask;
                pb += tw.count_ones();
                if qw != 0 {
                    pc += (qw & tw).count_ones();
                }
                out[j] = tanimoto_f64_from_counts(q_pop, pb, pc);
            }
        }
    });
}

/// Stateless All-Pairs N-to-N Tanimoto (builds lightweight `HybridBulkEngine` on the fly).
pub fn all_pairs_tanimoto_stateless(
    fps: &[u64],
    n: usize,
    n_bits: u32,
    upper_triangle: bool,
    out: &mut [f64],
    backend: u32,
) {
    all_pairs_tanimoto_stateless_mt(fps, n, n_bits, upper_triangle, out, backend, 1);
}

pub fn all_pairs_tanimoto_stateless_mt(
    fps: &[u64],
    n: usize,
    n_bits: u32,
    upper_triangle: bool,
    out: &mut [f64],
    backend: u32,
    threads: u32,
) {
    if n == 0 {
        return;
    }
    let w = words_for_bits(n_bits);
    if w == 0 || n_bits == 0 {
        let out_len = if upper_triangle { n * (n - 1) / 2 } else { n * n };
        out[..out_len].fill(0.0);
        return;
    }
    let eff = resolve_backend(backend);
    let mask = tail_word_mask(n_bits);
    let mut masked = vec![0u64; n * w];
    let mut pops = Vec::with_capacity(n);
    for i in 0..n {
        let src = &fps[i * w..(i + 1) * w];
        let dst = &mut masked[i * w..(i + 1) * w];
        dst.copy_from_slice(src);
        dst[w - 1] &= mask;
        let mut pc = 0u32;
        for &word in dst.iter() {
            pc += word.count_ones();
        }
        pops.push(pc);
    }

    if eff == BACKEND_NAIVE || n < 32 {
        all_pairs_naive_impl(&masked, &pops, n, w, upper_triangle, out);
        return;
    }

    let engine = HybridBulkEngine::build(&masked, n, n_bits, None, None);
    if eff == BACKEND_OPT {
        let nt = resolve_threads(threads, eff);
        all_pairs_hybrid_opt_mt(&engine, &masked, upper_triangle, out, nt);
    } else {
        all_pairs_hybrid_algo(&engine, &masked, upper_triangle, out);
    }
}

/// Stateless Cross-Pairs N-to-M Tanimoto (`fps_a` against `fps_b`, output `(na, nb)` row-major).
pub fn cross_pairs_tanimoto_stateless(
    fps_a: &[u64],
    na: usize,
    fps_b: &[u64],
    nb: usize,
    n_bits: u32,
    out: &mut [f64],
    backend: u32,
) {
    cross_pairs_tanimoto_stateless_mt(fps_a, na, fps_b, nb, n_bits, out, backend, 1);
}

pub fn cross_pairs_tanimoto_stateless_mt(
    fps_a: &[u64],
    na: usize,
    fps_b: &[u64],
    nb: usize,
    n_bits: u32,
    out: &mut [f64],
    backend: u32,
    threads: u32,
) {
    if na == 0 || nb == 0 {
        return;
    }
    let w = words_for_bits(n_bits);
    if w == 0 || n_bits == 0 {
        out[..na * nb].fill(0.0);
        return;
    }
    let eff = resolve_backend(backend);
    let nt = resolve_threads(threads, eff);
    let eff_nt = pool::effective_threads(nt);

    if eff == BACKEND_NAIVE || na < 8 || nb < 32 {
        if eff == BACKEND_OPT && eff_nt > 1 && na >= 4 && na * nb >= 4096 {
            let out_ptr = pool::SyncMutPtr(out.as_mut_ptr());
            pool::parallel_run(eff_nt, |tid, cnt_t| {
                let chunk_rows = (na + cnt_t - 1) / cnt_t;
                let r0 = (tid * chunk_rows).min(na);
                let r1 = (r0 + chunk_rows).min(na);
                if r0 >= r1 {
                    return;
                }
                // SAFETY: `[r0 * nb .. r1 * nb)` is strictly disjoint across `tid`.
                let out_chunk = unsafe { out_ptr.slice_mut(r0 * nb, (r1 - r0) * nb) };
                for k in 0..(r1 - r0) {
                    let qi = &fps_a[(r0 + k) * w..(r0 + k + 1) * w];
                    bulk_tanimoto_stateless_mt(
                        qi,
                        fps_b,
                        nb,
                        n_bits,
                        &mut out_chunk[k * nb..(k + 1) * nb],
                        eff,
                        1,
                    );
                }
            });
        } else {
            for i in 0..na {
                let qi = &fps_a[i * w..(i + 1) * w];
                bulk_tanimoto_stateless_mt(
                    qi,
                    fps_b,
                    nb,
                    n_bits,
                    &mut out[i * nb..(i + 1) * nb],
                    eff,
                    1,
                );
            }
        }
        return;
    }
    let engine_b = HybridBulkEngine::build(fps_b, nb, n_bits, None, None);
    if eff == BACKEND_OPT && eff_nt > 1 && na >= 8 && na * nb >= 8192 {
        let eng_ref = &engine_b;
        let out_ptr = pool::SyncMutPtr(out.as_mut_ptr());
        pool::parallel_run(eff_nt, |tid, cnt_t| {
            let chunk_rows = (na + cnt_t - 1) / cnt_t;
            let r0 = (tid * chunk_rows).min(na);
            let r1 = (r0 + chunk_rows).min(na);
            if r0 >= r1 {
                return;
            }
            // SAFETY: `[r0 * nb .. r1 * nb)` is strictly disjoint across `tid`.
            let out_chunk = unsafe { out_ptr.slice_mut(r0 * nb, (r1 - r0) * nb) };
            with_bulk_scratch(|scratch| {
                for k in 0..(r1 - r0) {
                    let qi = &fps_a[(r0 + k) * w..(r0 + k + 1) * w];
                    eng_ref.bulk_range_opt(qi, 0, &mut out_chunk[k * nb..(k + 1) * nb], scratch);
                }
            });
        });
    } else if eff == BACKEND_OPT {
        with_bulk_scratch(|scratch| {
            for i in 0..na {
                let qi = &fps_a[i * w..(i + 1) * w];
                engine_b.bulk_range_opt(qi, 0, &mut out[i * nb..(i + 1) * nb], scratch);
            }
        });
    } else {
        with_bulk_scratch(|scratch| {
            for i in 0..na {
                let qi = &fps_a[i * w..(i + 1) * w];
                engine_b.bulk_range_algo(qi, 0, &mut out[i * nb..(i + 1) * nb], scratch);
            }
        });
    }
}

// ============================================================================
// C-ABI Exports (Zero-Copy `ctypes` Interface)
// ============================================================================

/// Owned dynamic search result passed across C-ABI and freed via `tanimoto_result_free_c`.
#[repr(C)]
pub struct TanimotoSearchResult {
    pub indices: *mut u32,
    pub rows: *mut u32,
    pub scores: *mut f64,
    pub len: usize,
    pub rows_len: usize,
    pub cap_indices: usize,
    pub cap_rows: usize,
    pub cap_scores: usize,
}

impl TanimotoSearchResult {
    fn from_vecs(mut rows: Vec<u32>, mut indices: Vec<u32>, mut scores: Vec<f64>) -> Self {
        let len = indices.len();
        let rows_len = rows.len();
        let cap_indices = indices.capacity();
        let cap_rows = rows.capacity();
        let cap_scores = scores.capacity();
        let p_indices = if cap_indices == 0 {
            ptr::null_mut()
        } else {
            indices.as_mut_ptr()
        };
        let p_rows = if cap_rows == 0 {
            ptr::null_mut()
        } else {
            rows.as_mut_ptr()
        };
        let p_scores = if cap_scores == 0 {
            ptr::null_mut()
        } else {
            scores.as_mut_ptr()
        };
        std::mem::forget(indices);
        std::mem::forget(rows);
        std::mem::forget(scores);
        TanimotoSearchResult {
            indices: p_indices,
            rows: p_rows,
            scores: p_scores,
            len,
            rows_len,
            cap_indices,
            cap_rows,
            cap_scores,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_result_free_c(res: TanimotoSearchResult) {
    if !res.indices.is_null() && res.cap_indices > 0 {
        drop(Vec::from_raw_parts(res.indices, res.len, res.cap_indices));
    }
    if !res.rows.is_null() && res.cap_rows > 0 {
        drop(Vec::from_raw_parts(res.rows, res.rows_len, res.cap_rows));
    }
    if !res.scores.is_null() && res.cap_scores > 0 {
        drop(Vec::from_raw_parts(res.scores, res.len, res.cap_scores));
    }
}

#[no_mangle]
pub extern "C" fn tanimoto_hardware_info_c() -> u32 {
    let mut flags = 0u32;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("popcnt") {
            flags |= 1 << 0;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            flags |= 1 << 1;
        }
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
        {
            flags |= 1 << 2;
        }
        if std::arch::is_x86_feature_detected!("avx512vpopcntdq") {
            flags |= 1 << 3;
        }
    }
    flags
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_pairwise_c(
    a: *const u64,
    b: *const u64,
    n_bits: u32,
    backend: u32,
) -> f64 {
    let w = words_for_bits(n_bits);
    if w == 0 || a.is_null() || b.is_null() {
        return 0.0;
    }
    let sa = slice::from_raw_parts(a, w);
    let sb = slice::from_raw_parts(b, w);
    if resolve_backend(backend) == BACKEND_OPT {
        simd::tanimoto_pairwise_opt(sa, sb, n_bits)
    } else {
        tanimoto_pairwise_scalar(sa, sb, n_bits)
    }
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_pairwise_batch_c(
    a: *const u64,
    b: *const u64,
    n_pairs: u32,
    n_bits: u32,
    out: *mut f64,
    backend: u32,
    threads: u32,
) {
    let n = n_pairs as usize;
    if n == 0 || out.is_null() {
        return;
    }
    let w = words_for_bits(n_bits);
    if w == 0 || a.is_null() || b.is_null() {
        slice::from_raw_parts_mut(out, n).fill(0.0);
        return;
    }
    let sa = slice::from_raw_parts(a, n * w);
    let sb = slice::from_raw_parts(b, n * w);
    let eff = resolve_backend(backend);
    if eff == BACKEND_OPT {
        let nt = resolve_threads(threads, eff);
        let eff_nt = pool::effective_threads(nt);
        if eff_nt > 1 && n >= 4096 {
            let out_ptr = pool::SyncMutPtr(out);
            pool::parallel_run(eff_nt, |tid, cnt_t| {
                let chunk = (n + cnt_t - 1) / cnt_t;
                let start = (tid * chunk).min(n);
                let end = (start + chunk).min(n);
                if start >= end {
                    return;
                }
                let ca = &sa[start * w..end * w];
                let cb = &sb[start * w..end * w];
                // SAFETY: `[start..end)` is disjoint across `tid` and within `0..n`.
                let out_chunk = unsafe { out_ptr.slice_mut(start, end - start) };
                simd::pairwise_batch_slice_opt(ca, cb, n_bits, out_chunk);
            });
        } else {
            let sout = slice::from_raw_parts_mut(out, n);
            simd::pairwise_batch_slice_opt(sa, sb, n_bits, sout);
        }
        return;
    }
    let sout = slice::from_raw_parts_mut(out, n);
    for i in 0..n {
        sout[i] = tanimoto_pairwise_scalar(&sa[i * w..(i + 1) * w], &sb[i * w..(i + 1) * w], n_bits);
    }
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_bulk_c(
    query: *const u64,
    targets: *const u64,
    n_targets: u32,
    n_bits: u32,
    out: *mut f64,
    backend: u32,
    threads: u32,
) {
    let n = n_targets as usize;
    if n == 0 || out.is_null() {
        return;
    }
    let w = words_for_bits(n_bits);
    let sout = slice::from_raw_parts_mut(out, n);
    if w == 0 || query.is_null() || targets.is_null() {
        sout.fill(0.0);
        return;
    }
    let q = slice::from_raw_parts(query, w);
    let t = slice::from_raw_parts(targets, n * w);
    bulk_tanimoto_stateless_mt(q, t, n, n_bits, sout, backend, threads);
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_all_pairs_c(
    fps: *const u64,
    n: u32,
    n_bits: u32,
    upper_triangle: u32,
    out: *mut f64,
    backend: u32,
    threads: u32,
) {
    let nu = n as usize;
    if nu == 0 || out.is_null() {
        return;
    }
    let upper = upper_triangle != 0;
    let out_len = if upper { nu * (nu - 1) / 2 } else { nu * nu };
    if out_len == 0 {
        return;
    }
    let w = words_for_bits(n_bits);
    let sout = slice::from_raw_parts_mut(out, out_len);
    if w == 0 || fps.is_null() {
        sout.fill(0.0);
        return;
    }
    let sfps = slice::from_raw_parts(fps, nu * w);
    all_pairs_tanimoto_stateless_mt(sfps, nu, n_bits, upper, sout, backend, threads);
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_cross_pairs_c(
    fps_a: *const u64,
    na: u32,
    fps_b: *const u64,
    nb: u32,
    n_bits: u32,
    out: *mut f64,
    backend: u32,
    threads: u32,
) {
    let nau = na as usize;
    let nbu = nb as usize;
    if nau == 0 || nbu == 0 || out.is_null() {
        return;
    }
    let w = words_for_bits(n_bits);
    let sout = slice::from_raw_parts_mut(out, nau * nbu);
    if w == 0 || fps_a.is_null() || fps_b.is_null() {
        sout.fill(0.0);
        return;
    }
    let sa = slice::from_raw_parts(fps_a, nau * w);
    let sb = slice::from_raw_parts(fps_b, nbu * w);
    cross_pairs_tanimoto_stateless_mt(sa, nau, sb, nbu, n_bits, sout, backend, threads);
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_build_c(
    fps: *const u64,
    n: u32,
    n_bits: u32,
    _build_flags: u32,
) -> *mut TanimotoIndex {
    let nu = n as usize;
    let w = words_for_bits(n_bits);
    // Audit fix (#14 item 1): never pass `&[]` when `nu > 0 && w > 0 && fps.is_null()`.
    if nu > 0 && w > 0 && fps.is_null() {
        return ptr::null_mut();
    }
    let sfps = if nu == 0 || w == 0 {
        &[]
    } else {
        slice::from_raw_parts(fps, nu * w)
    };
    let idx = Box::new(TanimotoIndex::build(sfps, nu, n_bits));
    Box::into_raw(idx)
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_free_c(ptr: *mut TanimotoIndex) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_len_c(ptr: *const TanimotoIndex) -> u32 {
    if ptr.is_null() {
        return 0;
    }
    (*ptr).n as u32
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_nbits_c(ptr: *const TanimotoIndex) -> u32 {
    if ptr.is_null() {
        return 0;
    }
    (*ptr).n_bits
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_bulk_c(
    ptr: *const TanimotoIndex,
    query: *const u64,
    out: *mut f64,
    backend: u32,
    threads: u32,
) {
    if ptr.is_null() || out.is_null() {
        return;
    }
    let idx = &*ptr;
    if idx.n == 0 {
        return;
    }
    let sout = slice::from_raw_parts_mut(out, idx.n);
    if idx.w == 0 || query.is_null() {
        sout.fill(0.0);
        return;
    }
    let q = slice::from_raw_parts(query, idx.w);
    idx.bulk_similarity_mt(q, sout, backend, threads);
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_all_pairs_c(
    ptr: *const TanimotoIndex,
    upper_triangle: u32,
    out: *mut f64,
    backend: u32,
    threads: u32,
) {
    if ptr.is_null() || out.is_null() {
        return;
    }
    let idx = &*ptr;
    let upper = upper_triangle != 0;
    let out_len = if upper {
        idx.n * idx.n.saturating_sub(1) / 2
    } else {
        idx.n * idx.n
    };
    if out_len == 0 {
        return;
    }
    let sout = slice::from_raw_parts_mut(out, out_len);
    idx.all_pairs_similarity_mt(upper, sout, backend, threads);
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_threshold_c(
    ptr: *const TanimotoIndex,
    query: *const u64,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    backend: u32,
    threads: u32,
) -> TanimotoSearchResult {
    if ptr.is_null() {
        return TanimotoSearchResult::from_vecs(Vec::new(), Vec::new(), Vec::new());
    }
    let idx = &*ptr;
    // Audit fix (#14 item 1): guard NULL query when `idx.w > 0`.
    if idx.w > 0 && query.is_null() {
        return TanimotoSearchResult::from_vecs(Vec::new(), Vec::new(), Vec::new());
    }
    let q = if idx.w == 0 {
        &[]
    } else {
        slice::from_raw_parts(query, idx.w)
    };
    let mut out_idx = Vec::new();
    let mut out_scores = Vec::new();
    if use_rational != 0 {
        idx.threshold_search_rational_mt(q, num, den, backend, threads, &mut out_idx, &mut out_scores);
    } else {
        idx.threshold_search_f64_mt(q, tau, backend, threads, &mut out_idx, &mut out_scores);
    }
    TanimotoSearchResult::from_vecs(Vec::new(), out_idx, out_scores)
}

thread_local! {
    static TLS_OUT_BUF: RefCell<(Vec<u32>, Vec<f64>)> =
        RefCell::new((Vec::with_capacity(256), Vec::with_capacity(256)));
}

/// Fast zero-alloc-return 1-to-N threshold search into caller-owned buffers.
/// If `count <= cap`, writes `count` entries into `out_idx`/`out_scores` and returns `count as i64`.
/// If `count > cap`, returns `-(count as i64) - 1` so caller can grow its buffer.
#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_threshold_into_c(
    ptr: *const TanimotoIndex,
    query: *const u64,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    out_idx: *mut u32,
    out_scores: *mut f64,
    cap: usize,
    backend: u32,
    threads: u32,
) -> i64 {
    if ptr.is_null() {
        return 0;
    }
    let idx = &*ptr;
    // Audit fix (#14 item 1): guard NULL query when `idx.w > 0`.
    if idx.w > 0 && query.is_null() {
        return 0;
    }
    let q = if idx.w == 0 {
        &[]
    } else {
        slice::from_raw_parts(query, idx.w)
    };
    TLS_OUT_BUF.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (ref mut vec_idx, ref mut vec_scores) = *guard;
        if use_rational != 0 {
            idx.threshold_search_rational_mt(q, num, den, backend, threads, vec_idx, vec_scores);
        } else {
            idx.threshold_search_f64_mt(q, tau, backend, threads, vec_idx, vec_scores);
        }
        let len = vec_idx.len();
        if len <= cap {
            if len > 0 && !out_idx.is_null() && !out_scores.is_null() {
                ptr::copy_nonoverlapping(vec_idx.as_ptr(), out_idx, len);
                ptr::copy_nonoverlapping(vec_scores.as_ptr(), out_scores, len);
            }
            len as i64
        } else {
            -(len as i64) - 1
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_batch_threshold_c(
    ptr: *const TanimotoIndex,
    queries: *const u64,
    n_queries: u32,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    backend: u32,
    threads: u32,
) -> TanimotoSearchResult {
    let nq = n_queries as usize;
    if ptr.is_null() || nq == 0 {
        return TanimotoSearchResult::from_vecs(vec![0u32], Vec::new(), Vec::new());
    }
    let idx = &*ptr;
    // Audit fix (#14 item 1): guard NULL queries when `idx.w > 0`.
    if idx.w > 0 && queries.is_null() {
        return TanimotoSearchResult::from_vecs(vec![0u32; nq + 1], Vec::new(), Vec::new());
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
        let partials: Vec<Mutex<(Vec<u32>, Vec<u32>, Vec<f64>)>> = (0..eff_nt)
            .map(|_| Mutex::new((Vec::new(), Vec::new(), Vec::new())))
            .collect();
        pool::parallel_run(eff_nt, |tid, cnt_t| {
            let chunk = (nq + cnt_t - 1) / cnt_t;
            let r0 = (tid * chunk).min(nq);
            let r1 = (r0 + chunk).min(nq);
            if r0 >= r1 {
                return;
            }
            let mut t_cnts = Vec::with_capacity(r1 - r0);
            let mut t_idx = Vec::new();
            let mut t_sc = Vec::new();
            let mut q_idx = Vec::new();
            let mut q_sc = Vec::new();
            for qi in r0..r1 {
                let q = if idx.w == 0 {
                    &[]
                } else {
                    &sq[qi * idx.w..(qi + 1) * idx.w]
                };
                if use_rational != 0 {
                    idx.threshold_search_rational_mt(q, num, den, eff, 1, &mut q_idx, &mut q_sc);
                } else {
                    idx.threshold_search_f64_mt(q, tau, eff, 1, &mut q_idx, &mut q_sc);
                }
                t_idx.extend_from_slice(&q_idx);
                t_sc.extend_from_slice(&q_sc);
                t_cnts.push(q_idx.len() as u32);
            }
            let mut g = partials[tid].lock().unwrap_or_else(|e| e.into_inner());
            *g = (t_cnts, t_idx, t_sc);
        });
        let per_thread: Vec<(Vec<u32>, Vec<u32>, Vec<f64>)> = partials
            .into_iter()
            .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let total_hits: usize = per_thread.iter().map(|(_, i, _)| i.len()).sum();
        let mut indptr = Vec::with_capacity(nq + 1);
        indptr.push(0u32);
        let mut all_idx = Vec::with_capacity(total_hits);
        let mut all_scores = Vec::with_capacity(total_hits);
        let mut cur = 0u32;
        for (t_cnts, t_idx, t_sc) in per_thread {
            for c in t_cnts {
                cur += c;
                indptr.push(cur);
            }
            all_idx.extend_from_slice(&t_idx);
            all_scores.extend_from_slice(&t_sc);
        }
        return TanimotoSearchResult::from_vecs(indptr, all_idx, all_scores);
    }

    let mut indptr = Vec::with_capacity(nq + 1);
    indptr.push(0u32);
    let mut all_idx = Vec::new();
    let mut all_scores = Vec::new();
    let mut q_idx = Vec::new();
    let mut q_scores = Vec::new();
    for qi in 0..nq {
        let q = if idx.w == 0 {
            &[]
        } else {
            &sq[qi * idx.w..(qi + 1) * idx.w]
        };
        if use_rational != 0 {
            idx.threshold_search_rational(q, num, den, backend, &mut q_idx, &mut q_scores);
        } else {
            idx.threshold_search_f64(q, tau, backend, &mut q_idx, &mut q_scores);
        }
        all_idx.extend_from_slice(&q_idx);
        all_scores.extend_from_slice(&q_scores);
        indptr.push(all_idx.len() as u32);
    }
    TanimotoSearchResult::from_vecs(indptr, all_idx, all_scores)
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_all_pairs_threshold_c(
    ptr: *const TanimotoIndex,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    upper_triangle: u32,
    backend: u32,
    threads: u32,
) -> TanimotoSearchResult {
    if ptr.is_null() {
        return TanimotoSearchResult::from_vecs(Vec::new(), Vec::new(), Vec::new());
    }
    let idx = &*ptr;
    let upper = upper_triangle != 0;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut scores = Vec::new();
    if use_rational != 0 {
        idx.all_pairs_threshold_rational_mt(
            num,
            den,
            upper,
            backend,
            threads,
            &mut rows,
            &mut cols,
            &mut scores,
        );
    } else {
        idx.all_pairs_threshold_f64_mt(
            tau,
            upper,
            backend,
            threads,
            &mut rows,
            &mut cols,
            &mut scores,
        );
    }
    TanimotoSearchResult::from_vecs(rows, cols, scores)
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_topk_c(
    ptr: *const TanimotoIndex,
    query: *const u64,
    k: u32,
    min_threshold: f64,
    out_idx: *mut u32,
    out_scores: *mut f64,
    backend: u32,
    threads: u32,
) -> u32 {
    if ptr.is_null() || k == 0 || out_idx.is_null() || out_scores.is_null() {
        return 0;
    }
    let idx = &*ptr;
    let ku = (k as usize).min(idx.n);
    if ku == 0 || (idx.w > 0 && query.is_null()) {
        return 0;
    }
    let q = if idx.w == 0 {
        &[]
    } else {
        slice::from_raw_parts(query, idx.w)
    };
    let sidx = slice::from_raw_parts_mut(out_idx, ku);
    let ssc = slice::from_raw_parts_mut(out_scores, ku);
    idx.topk_search_mt(q, ku, min_threshold, backend, threads, sidx, ssc) as u32
}

#[no_mangle]
pub unsafe extern "C" fn tanimoto_index_batch_topk_c(
    ptr: *const TanimotoIndex,
    queries: *const u64,
    n_queries: u32,
    k: u32,
    min_threshold: f64,
    out_idx: *mut u32,
    out_scores: *mut f64,
    out_counts: *mut u32,
    backend: u32,
    threads: u32,
) {
    let nq = n_queries as usize;
    if ptr.is_null() || nq == 0 || k == 0 || out_idx.is_null() || out_scores.is_null() {
        return;
    }
    let idx = &*ptr;
    let ku = (k as usize).min(idx.n);
    if ku == 0 || (idx.w > 0 && queries.is_null()) {
        if !out_counts.is_null() {
            slice::from_raw_parts_mut(out_counts, nq).fill(0);
        }
        return;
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
        let idx_ptr = pool::SyncMutPtr(out_idx);
        let sc_ptr = pool::SyncMutPtr(out_scores);
        let cnt_ptr = if out_counts.is_null() {
            None
        } else {
            Some(pool::SyncMutPtr(out_counts))
        };
        pool::parallel_run(eff_nt, |tid, cnt_t| {
            let chunk = (nq + cnt_t - 1) / cnt_t;
            let r0 = (tid * chunk).min(nq);
            let r1 = (r0 + chunk).min(nq);
            if r0 >= r1 {
                return;
            }
            let r_cnt = r1 - r0;
            // SAFETY: `[r0..r1)` query ranges are strictly disjoint across `tid`.
            let ci = unsafe { idx_ptr.slice_mut(r0 * ku, r_cnt * ku) };
            let cs = unsafe { sc_ptr.slice_mut(r0 * ku, r_cnt * ku) };
            let mut cc = cnt_ptr.map(|p| unsafe { p.slice_mut(r0, r_cnt) });
            for local in 0..r_cnt {
                let qi = r0 + local;
                let q = if idx.w == 0 {
                    &[]
                } else {
                    &sq[qi * idx.w..(qi + 1) * idx.w]
                };
                let cnt = idx.topk_search_mt(
                    q,
                    ku,
                    min_threshold,
                    eff,
                    1,
                    &mut ci[local * ku..(local + 1) * ku],
                    &mut cs[local * ku..(local + 1) * ku],
                );
                if let Some(ref mut csl) = cc {
                    csl[local] = cnt as u32;
                }
            }
        });
        return;
    }

    // Sequential fallback: create `&mut` slices only after the MT path has returned (#19 hygiene).
    let sidx = slice::from_raw_parts_mut(out_idx, nq * ku);
    let ssc = slice::from_raw_parts_mut(out_scores, nq * ku);
    for qi in 0..nq {
        let q = if idx.w == 0 {
            &[]
        } else {
            &sq[qi * idx.w..(qi + 1) * idx.w]
        };
        let cnt = idx.topk_search_mt(
            q,
            ku,
            min_threshold,
            backend,
            1,
            &mut sidx[qi * ku..(qi + 1) * ku],
            &mut ssc[qi * ku..(qi + 1) * ku],
        );
        if !out_counts.is_null() {
            *out_counts.add(qi) = cnt as u32;
        }
    }
}

// ============================================================================
// Comprehensive Unit & Differential Tests (Naive == Pure Algo, Edge Cases, Stress)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);
    impl TestRng {
        fn new(seed: u64) -> Self {
            TestRng(seed)
        }
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn usize(&mut self, bound: usize) -> usize {
            ((self.next() >> 16) as usize) % bound
        }
    }

    fn make_zipf_fps(rng: &mut TestRng, n: usize, n_bits: u32, avg_on: usize) -> Vec<u64> {
        let w = words_for_bits(n_bits);
        let mut fps = vec![0u64; n * w];
        let m = n_bits as usize;
        if m == 0 {
            return fps;
        }
        // Build skewed bit probabilities + cluster structure (SAR-like analogs)
        for i in 0..n {
            if i > 0 && rng.usize(10) < 2 {
                // Clone a previous fingerprint and mutate a few bits (high-similarity analog!)
                let src_i = rng.usize(i);
                for wi in 0..w {
                    fps[i * w + wi] = fps[src_i * w + wi];
                }
                let row = &mut fps[i * w..(i + 1) * w];
                let flips = 1 + rng.usize(12);
                for _ in 0..flips {
                    let b = rng.usize(m);
                    row[b >> 6] ^= 1u64 << (b & 63);
                }
            } else {
                let row = &mut fps[i * w..(i + 1) * w];
                let k = (avg_on / 2) + rng.usize(avg_on + 1);
                for _ in 0..k {
                    // Skew toward low bit indices via quadratic sampling
                    let u = rng.usize(m);
                    let v = rng.usize(m);
                    let b = u.min(v);
                    row[b >> 6] |= 1u64 << (b & 63);
                }
            }
        }
        fps
    }

    #[test]
    fn test_rdkit_empty_and_boundary_semantics() {
        // RDKit convention: T(0, 0) = 0.0, T(0, B) = 0.0, T(A, A) = 1.0 (for A != 0)
        let z = [0u64; 4];
        let a = [0x0F0F_0000_0000_0001u64, 0, 0, 0];
        let b = [0x0F00_0000_0000_0001u64, 0, 0, 0];
        assert_eq!(tanimoto_pairwise_scalar(&z, &z, 256), 0.0);
        assert_eq!(tanimoto_pairwise_scalar(&z, &a, 256), 0.0);
        assert_eq!(tanimoto_pairwise_scalar(&a, &z, 256), 0.0);
        assert_eq!(tanimoto_pairwise_scalar(&a, &a, 256), 1.0);
        // |a| = 9, |b| = 5, |a & b| = 5 => 5/9
        assert_eq!(tanimoto_pairwise_scalar(&a, &b, 256), 5.0 / 9.0);

        // Non-64-aligned trailing dirty bits must be masked off cleanly!
        let dirty_a = [0xFFFF_FFFF_FFFF_FFFFu64];
        let clean_a = [0x0000_0000_0000_001Fu64]; // 5 bits
        assert_eq!(popcount_packed(&dirty_a, 5), 5);
        assert_eq!(tanimoto_pairwise_scalar(&dirty_a, &clean_a, 5), 1.0);

        // 0-bit fingerprints
        assert_eq!(tanimoto_pairwise_scalar(&[], &[], 0), 0.0);
    }

    #[test]
    fn test_exact_f64_boundary_c_min() {
        // Test tricky IEEE-754 boundaries like 0.1, 0.3, 0.7, 1/3, 1/7, 1.0, subnormals
        let taus = [
            f64::MIN_POSITIVE,
            1e-12,
            0.1_f64,
            0.2_f64,
            0.3_f64,
            1.0 / 3.0,
            0.5_f64,
            0.7_f64,
            0.85_f64,
            0.9999999999999999_f64,
            1.0_f64,
        ];
        for &tau in &taus {
            for a in 1..=64u32 {
                for b in 1..=64u32 {
                    let cm = min_inter_f64(a, b, tau);
                    for c in 0..=a.min(b) {
                        let t = tanimoto_f64_from_counts(a, b, c);
                        assert_eq!(
                            c >= cm,
                            t >= tau,
                            "Boundary mismatch tau={tau} a={a} b={b} c={c} cm={cm} t={t}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_exhaustive_tiny_bitsets_6bit() {
        // Exhaustively test all 64 6-bit bitsets (including empty 0 and all-ones 63)!
        let n_bits = 6u32;
        let fps: Vec<u64> = (0u64..64).collect();
        let idx = TanimotoIndex::build(&fps, 64, n_bits);

        // Bulk 1-to-N exact equivalence
        let mut out_naive = vec![0.0f64; 64];
        let mut out_algo = vec![0.0f64; 64];
        for q in 0u64..64 {
            idx.bulk_similarity(&[q], &mut out_naive, BACKEND_NAIVE);
            idx.bulk_similarity(&[q], &mut out_algo, BACKEND_ALGO);
            assert_eq!(out_naive, out_algo, "Bulk mismatch on 6-bit query {q}");
        }

        // Threshold search (float + rational + exact boundary values)
        let taus = [-0.5, 0.0, 0.1, 1.0 / 6.0, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 1.0, 1.1];
        let mut i_n = Vec::new();
        let mut s_n = Vec::new();
        let mut i_a = Vec::new();
        let mut s_a = Vec::new();
        for &tau in &taus {
            for q in 0u64..64 {
                idx.threshold_search_f64(&[q], tau, BACKEND_NAIVE, &mut i_n, &mut s_n);
                idx.threshold_search_f64(&[q], tau, BACKEND_ALGO, &mut i_a, &mut s_a);
                assert_eq!(i_n, i_a, "Threshold idx mismatch q={q} tau={tau}");
                assert_eq!(s_n, s_a, "Threshold score mismatch q={q} tau={tau}");
            }
        }

        // All-pairs threshold (both upper_triangle = true and false)
        for &tau in &[0.0, 0.25, 0.5, 0.75, 1.0, 1.5] {
            for &upper in &[true, false] {
                let (mut rn, mut cn, mut sn) = (Vec::new(), Vec::new(), Vec::new());
                let (mut ra, mut ca, mut sa) = (Vec::new(), Vec::new(), Vec::new());
                idx.all_pairs_threshold_f64(tau, upper, BACKEND_NAIVE, &mut rn, &mut cn, &mut sn);
                idx.all_pairs_threshold_f64(tau, upper, BACKEND_ALGO, &mut ra, &mut ca, &mut sa);
                assert_eq!(rn, ra, "All-pairs rows mismatch tau={tau} upper={upper}");
                assert_eq!(cn, ca, "All-pairs cols mismatch tau={tau} upper={upper}");
                assert_eq!(sn, sa, "All-pairs scores mismatch tau={tau} upper={upper}");
            }
        }

        // Top-K exhaustive
        for &k in &[1usize, 3, 10, 64, 100] {
            for &min_t in &[0.0, 0.3, 0.5, 1.0] {
                let mut kn_i = vec![0u32; k];
                let mut kn_s = vec![0.0f64; k];
                let mut ka_i = vec![0u32; k];
                let mut ka_s = vec![0.0f64; k];
                for q in 0u64..64 {
                    let cn = idx.topk_search(&[q], k, min_t, BACKEND_NAIVE, &mut kn_i, &mut kn_s);
                    let ca = idx.topk_search(&[q], k, min_t, BACKEND_ALGO, &mut ka_i, &mut ka_s);
                    assert_eq!(cn, ca, "Top-K count mismatch q={q} k={k} min_t={min_t}");
                    assert_eq!(&kn_i[..cn], &ka_i[..ca], "Top-K idx mismatch q={q} k={k} min_t={min_t}");
                    assert_eq!(&kn_s[..cn], &ka_s[..ca], "Top-K score mismatch q={q} k={k} min_t={min_t}");
                }
            }
        }
    }

    #[test]
    fn test_randomized_2048_and_nonaligned_exact_equivalence() {
        let mut rng = TestRng::new(0x2026_1215_CAFE_BABE);
        for &(n, n_bits, avg_on) in &[
            (256usize, 2048u32, 45usize),
            (600, 1024, 44),
            (300, 130, 12),   // non-64-aligned
            (150, 512, 240),  // dense (> 25% triggers dense bulk branch)
            (5000, 2048, 45), // spans multiple 4096-target tiles!
        ] {
            let w = words_for_bits(n_bits);
            let mut fps = make_zipf_fps(&mut rng, n, n_bits, avg_on);
            // Inject explicit edge cases: empty fp, single-bit fp, duplicate fp
            if n >= 5 {
                for wi in 0..w {
                    fps[wi] = 0; // id 0 = empty
                    fps[w + wi] = 0;
                    fps[2 * w + wi] = fps[3 * w + wi]; // duplicate
                }
                fps[w] = 1; // id 1 = single bit
            }
            let idx = TanimotoIndex::build(&fps, n, n_bits);

            let queries = make_zipf_fps(&mut rng, 12, n_bits, avg_on);
            let mut out_n = vec![0.0f64; n];
            let mut out_a = vec![0.0f64; n];

            for qi in 0..12 {
                let q = &queries[qi * w..(qi + 1) * w];
                idx.bulk_similarity(q, &mut out_n, BACKEND_NAIVE);
                idx.bulk_similarity(q, &mut out_a, BACKEND_ALGO);
                assert_eq!(out_n, out_a, "Index bulk mismatch n={n} bits={n_bits} qi={qi}");

                bulk_tanimoto_stateless(q, &fps, n, n_bits, &mut out_a, BACKEND_ALGO);
                assert_eq!(out_n, out_a, "Stateless bulk mismatch n={n} bits={n_bits} qi={qi}");

                // Threshold search across multiple thresholds
                for &tau in &[0.0, 0.1, 0.3, 0.5, 0.7, 0.85, 1.0] {
                    let (mut in_, mut sn) = (Vec::new(), Vec::new());
                    let (mut ia, mut sa) = (Vec::new(), Vec::new());
                    idx.threshold_search_f64(q, tau, BACKEND_NAIVE, &mut in_, &mut sn);
                    idx.threshold_search_f64(q, tau, BACKEND_ALGO, &mut ia, &mut sa);
                    assert_eq!(in_, ia, "Thresh idx mismatch n={n} bits={n_bits} tau={tau}");
                    assert_eq!(sn, sa, "Thresh score mismatch n={n} bits={n_bits} tau={tau}");
                }

                // Rational threshold exact check
                for &(p, qq) in &[(1u64, 3u64), (7, 10), (17, 20)] {
                    let (mut in_, mut sn) = (Vec::new(), Vec::new());
                    let (mut ia, mut sa) = (Vec::new(), Vec::new());
                    idx.threshold_search_rational(q, p, qq, BACKEND_NAIVE, &mut in_, &mut sn);
                    idx.threshold_search_rational(q, p, qq, BACKEND_ALGO, &mut ia, &mut sa);
                    assert_eq!(in_, ia, "Rat thresh idx mismatch {p}/{qq}");
                    assert_eq!(sn, sa, "Rat thresh score mismatch {p}/{qq}");
                }

                // Top-K exact check
                for &k in &[1usize, 10, 50] {
                    let mut kn_i = vec![0u32; k];
                    let mut kn_s = vec![0.0f64; k];
                    let mut ka_i = vec![0u32; k];
                    let mut ka_s = vec![0.0f64; k];
                    let cn = idx.topk_search(q, k, 0.0, BACKEND_NAIVE, &mut kn_i, &mut kn_s);
                    let ca = idx.topk_search(q, k, 0.0, BACKEND_ALGO, &mut ka_i, &mut ka_s);
                    assert_eq!(cn, ca);
                    assert_eq!(&kn_i[..cn], &ka_i[..ca], "Top-K idx mismatch n={n} bits={n_bits} k={k}");
                    assert_eq!(&kn_s[..cn], &ka_s[..ca], "Top-K score mismatch n={n} bits={n_bits} k={k}");
                }
            }

            // All-pairs & All-pairs threshold on smaller sizes
            if n <= 600 {
                let mut ap_n = vec![0.0f64; n * (n - 1) / 2];
                let mut ap_a = vec![0.0f64; n * (n - 1) / 2];
                idx.all_pairs_similarity(true, &mut ap_n, BACKEND_NAIVE);
                idx.all_pairs_similarity(true, &mut ap_a, BACKEND_ALGO);
                assert_eq!(ap_n, ap_a, "All-pairs upper mismatch n={n} bits={n_bits}");

                let mut fm_n = vec![0.0f64; n * n];
                let mut fm_a = vec![0.0f64; n * n];
                idx.all_pairs_similarity(false, &mut fm_n, BACKEND_NAIVE);
                idx.all_pairs_similarity(false, &mut fm_a, BACKEND_ALGO);
                assert_eq!(fm_n, fm_a, "All-pairs full mismatch n={n} bits={n_bits}");

                for &tau in &[0.3, 0.5, 0.7, 0.85, 1.0] {
                    let (mut rn, mut cn, mut sn) = (Vec::new(), Vec::new(), Vec::new());
                    let (mut ra, mut ca, mut sa) = (Vec::new(), Vec::new(), Vec::new());
                    idx.all_pairs_threshold_f64(tau, true, BACKEND_NAIVE, &mut rn, &mut cn, &mut sn);
                    idx.all_pairs_threshold_f64(tau, true, BACKEND_ALGO, &mut ra, &mut ca, &mut sa);
                    assert_eq!(rn, ra, "AP-thresh rows mismatch n={n} bits={n_bits} tau={tau}");
                    assert_eq!(cn, ca, "AP-thresh cols mismatch n={n} bits={n_bits} tau={tau}");
                    assert_eq!(sn, sa, "AP-thresh scores mismatch n={n} bits={n_bits} tau={tau}");
                }
            }
        }
    }

    #[test]
    fn test_phase3_opt_1t_and_mt_exact_equivalence() {
        let mut rng = TestRng::new(0xCAFE_BEEF_9988_7766);
        for &(n, n_bits, avg_on) in &[
            (256usize, 2048u32, 45usize),
            (600, 1024, 44),
            (300, 130, 12),    // non-64-aligned
            (150, 512, 240),   // dense (> 25% density)
            (9000, 2048, 45),  // spans multiple 4096-tiles AND triggers MT bulk (>= 8192)!
        ] {
            let w = words_for_bits(n_bits);
            let mut fps = make_zipf_fps(&mut rng, n, n_bits, avg_on);
            // Inject edge cases: empty, single-bit, duplicate
            if n >= 5 {
                for wi in 0..w {
                    fps[wi] = 0;
                    fps[w + wi] = 0;
                    fps[2 * w + wi] = fps[3 * w + wi];
                }
                fps[w] = 1;
            }
            let idx = TanimotoIndex::build(&fps, n, n_bits);
            let queries = make_zipf_fps(&mut rng, 16, n_bits, avg_on);

            // 1. Pairwise & Pairwise Batch (scalar vs opt 1T vs opt 4T)
            let mut pb_n = vec![0.0f64; n];
            let mut pb_o1 = vec![0.0f64; n];
            let mut pb_o4 = vec![0.0f64; n];
            let rhs = make_zipf_fps(&mut rng, n, n_bits, avg_on);
            unsafe {
                tanimoto_pairwise_batch_c(
                    fps.as_ptr(),
                    rhs.as_ptr(),
                    n as u32,
                    n_bits,
                    pb_n.as_mut_ptr(),
                    BACKEND_NAIVE,
                    1,
                );
                tanimoto_pairwise_batch_c(
                    fps.as_ptr(),
                    rhs.as_ptr(),
                    n as u32,
                    n_bits,
                    pb_o1.as_mut_ptr(),
                    BACKEND_OPT,
                    1,
                );
                tanimoto_pairwise_batch_c(
                    fps.as_ptr(),
                    rhs.as_ptr(),
                    n as u32,
                    n_bits,
                    pb_o4.as_mut_ptr(),
                    BACKEND_OPT,
                    4,
                );
            }
            assert_eq!(pb_n, pb_o1, "Pairwise batch opt 1T mismatch n={n} bits={n_bits}");
            assert_eq!(pb_n, pb_o4, "Pairwise batch opt 4T mismatch n={n} bits={n_bits}");

            // 2. Indexed & Stateless Bulk (naive == algo == opt 1T == opt 4T)
            let mut out_n = vec![0.0f64; n];
            let mut out_a = vec![0.0f64; n];
            let mut out_o1 = vec![0.0f64; n];
            let mut out_o4 = vec![0.0f64; n];
            for qi in 0..8 {
                let q = &queries[qi * w..(qi + 1) * w];
                assert_eq!(
                    tanimoto_pairwise_scalar(q, &fps[..w], n_bits),
                    simd::tanimoto_pairwise_opt(q, &fps[..w], n_bits)
                );
                idx.bulk_similarity_mt(q, &mut out_n, BACKEND_NAIVE, 1);
                idx.bulk_similarity_mt(q, &mut out_a, BACKEND_ALGO, 1);
                idx.bulk_similarity_mt(q, &mut out_o1, BACKEND_OPT, 1);
                idx.bulk_similarity_mt(q, &mut out_o4, BACKEND_OPT, 4);
                assert_eq!(out_n, out_a, "Indexed bulk algo mismatch n={n} bits={n_bits}");
                assert_eq!(out_n, out_o1, "Indexed bulk opt 1T mismatch n={n} bits={n_bits}");
                assert_eq!(out_n, out_o4, "Indexed bulk opt 4T mismatch n={n} bits={n_bits}");

                bulk_tanimoto_stateless_mt(q, &fps, n, n_bits, &mut out_o1, BACKEND_OPT, 1);
                bulk_tanimoto_stateless_mt(q, &fps, n, n_bits, &mut out_o4, BACKEND_OPT, 4);
                assert_eq!(out_n, out_o1, "Stateless bulk opt 1T mismatch");
                assert_eq!(out_n, out_o4, "Stateless bulk opt 4T mismatch");

                // Threshold search (naive == algo == opt)
                for &tau in &[0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0] {
                    let (mut i_n, mut s_n) = (Vec::new(), Vec::new());
                    let (mut i_a, mut s_a) = (Vec::new(), Vec::new());
                    let (mut i_o, mut s_o) = (Vec::new(), Vec::new());
                    idx.threshold_search_f64(q, tau, BACKEND_NAIVE, &mut i_n, &mut s_n);
                    idx.threshold_search_f64(q, tau, BACKEND_ALGO, &mut i_a, &mut s_a);
                    idx.threshold_search_f64(q, tau, BACKEND_OPT, &mut i_o, &mut s_o);
                    assert_eq!(i_n, i_a, "Thresh algo mismatch n={n} tau={tau}");
                    assert_eq!(i_n, i_o, "Thresh opt mismatch n={n} tau={tau}");
                    assert_eq!(s_n, s_o, "Thresh opt scores mismatch n={n} tau={tau}");
                }

                // Top-K (naive == algo == opt)
                for &k in &[1usize, 10, 50] {
                    let (mut kn_i, mut kn_s) = (vec![0u32; k], vec![0.0f64; k]);
                    let (mut ka_i, mut ka_s) = (vec![0u32; k], vec![0.0f64; k]);
                    let (mut ko_i, mut ko_s) = (vec![0u32; k], vec![0.0f64; k]);
                    let cn = idx.topk_search(q, k, 0.0, BACKEND_NAIVE, &mut kn_i, &mut kn_s);
                    let ca = idx.topk_search(q, k, 0.0, BACKEND_ALGO, &mut ka_i, &mut ka_s);
                    let co = idx.topk_search(q, k, 0.0, BACKEND_OPT, &mut ko_i, &mut ko_s);
                    assert_eq!(cn, ca);
                    assert_eq!(cn, co);
                    assert_eq!(&kn_i[..cn], &ka_i[..ca], "Top-K algo idx mismatch n={n} k={k}");
                    assert_eq!(&kn_i[..cn], &ko_i[..co], "Top-K opt idx mismatch n={n} k={k}");
                    assert_eq!(&kn_s[..cn], &ko_s[..co], "Top-K opt sc mismatch n={n} k={k}");
                }
            }

            // 3. Batch Threshold & Batch Top-K MT equivalence
            let idx_ptr = &idx as *const TanimotoIndex;
            unsafe {
                let r1 = tanimoto_index_batch_threshold_c(idx_ptr, queries.as_ptr(), 16, 0.5, 0, 1, 0, BACKEND_OPT, 1);
                let r4 = tanimoto_index_batch_threshold_c(idx_ptr, queries.as_ptr(), 16, 0.5, 0, 1, 0, BACKEND_OPT, 4);
                assert_eq!(r1.len, r4.len);
                assert_eq!(r1.rows_len, r4.rows_len);
                if r1.len > 0 {
                    assert_eq!(
                        slice::from_raw_parts(r1.indices, r1.len),
                        slice::from_raw_parts(r4.indices, r4.len)
                    );
                    assert_eq!(
                        slice::from_raw_parts(r1.scores, r1.len),
                        slice::from_raw_parts(r4.scores, r4.len)
                    );
                }
                assert_eq!(
                    slice::from_raw_parts(r1.rows, r1.rows_len),
                    slice::from_raw_parts(r4.rows, r4.rows_len)
                );
                tanimoto_result_free_c(r1);
                tanimoto_result_free_c(r4);

                let (mut b1_i, mut b1_s, mut b1_c) = (vec![0u32; 16 * 10], vec![0.0f64; 16 * 10], vec![0u32; 16]);
                let (mut b4_i, mut b4_s, mut b4_c) = (vec![0u32; 16 * 10], vec![0.0f64; 16 * 10], vec![0u32; 16]);
                tanimoto_index_batch_topk_c(idx_ptr, queries.as_ptr(), 16, 10, 0.0, b1_i.as_mut_ptr(), b1_s.as_mut_ptr(), b1_c.as_mut_ptr(), BACKEND_OPT, 1);
                tanimoto_index_batch_topk_c(idx_ptr, queries.as_ptr(), 16, 10, 0.0, b4_i.as_mut_ptr(), b4_s.as_mut_ptr(), b4_c.as_mut_ptr(), BACKEND_OPT, 4);
                assert_eq!(b1_i, b4_i);
                assert_eq!(b1_s, b4_s);
                assert_eq!(b1_c, b4_c);
            }

            // 4. All-pairs & All-pairs threshold (1T & 4T)
            if n <= 600 {
                let mut ap_n = vec![0.0f64; n * (n - 1) / 2];
                let mut ap_o1 = vec![0.0f64; n * (n - 1) / 2];
                let mut ap_o4 = vec![0.0f64; n * (n - 1) / 2];
                idx.all_pairs_similarity_mt(true, &mut ap_n, BACKEND_NAIVE, 1);
                idx.all_pairs_similarity_mt(true, &mut ap_o1, BACKEND_OPT, 1);
                idx.all_pairs_similarity_mt(true, &mut ap_o4, BACKEND_OPT, 4);
                assert_eq!(ap_n, ap_o1, "All-pairs upper opt 1T mismatch");
                assert_eq!(ap_n, ap_o4, "All-pairs upper opt 4T mismatch");

                let mut fm_n = vec![0.0f64; n * n];
                let mut fm_o1 = vec![0.0f64; n * n];
                let mut fm_o4 = vec![0.0f64; n * n];
                idx.all_pairs_similarity_mt(false, &mut fm_n, BACKEND_NAIVE, 1);
                idx.all_pairs_similarity_mt(false, &mut fm_o1, BACKEND_OPT, 1);
                idx.all_pairs_similarity_mt(false, &mut fm_o4, BACKEND_OPT, 4);
                assert_eq!(fm_n, fm_o1, "All-pairs full opt 1T mismatch");
                assert_eq!(fm_n, fm_o4, "All-pairs full opt 4T mismatch");

                for &tau in &[0.5, 0.7] {
                    let (mut rn, mut cn, mut sn) = (Vec::new(), Vec::new(), Vec::new());
                    let (mut ro1, mut co1, mut so1) = (Vec::new(), Vec::new(), Vec::new());
                    let (mut ro4, mut co4, mut so4) = (Vec::new(), Vec::new(), Vec::new());
                    idx.all_pairs_threshold_f64_mt(tau, true, BACKEND_NAIVE, 1, &mut rn, &mut cn, &mut sn);
                    idx.all_pairs_threshold_f64_mt(tau, true, BACKEND_OPT, 1, &mut ro1, &mut co1, &mut so1);
                    idx.all_pairs_threshold_f64_mt(tau, true, BACKEND_OPT, 4, &mut ro4, &mut co4, &mut so4);
                    assert_eq!(rn, ro1);
                    assert_eq!(cn, co1);
                    assert_eq!(sn, so1);
                    assert_eq!(rn, ro4);
                    assert_eq!(cn, co4);
                    assert_eq!(sn, so4);
                }
            }
        }
    }

    #[test]
    fn test_ffi_null_safety_guards() {
        unsafe {
            // Audit #14 item 1: NULL fps with n > 0 && w > 0 must return NULL cleanly, never panic!
            let bad = tanimoto_index_build_c(ptr::null(), 10, 2048, 0);
            assert!(bad.is_null());

            // Valid index + NULL query/queries must return empty / 0 without panicking!
            let fps = vec![0x1234u64; 32 * 4];
            let idx = tanimoto_index_build_c(fps.as_ptr(), 4, 2048, 0);
            assert!(!idx.is_null());

            let r1 = tanimoto_index_threshold_c(idx, ptr::null(), 0.5, 0, 1, 0, BACKEND_OPT, 1);
            assert_eq!(r1.len, 0);
            tanimoto_result_free_c(r1);

            let mut oi = [0u32; 4];
            let mut os = [0.0f64; 4];
            let cnt = tanimoto_index_threshold_into_c(
                idx,
                ptr::null(),
                0.5,
                0,
                1,
                0,
                oi.as_mut_ptr(),
                os.as_mut_ptr(),
                4,
                BACKEND_OPT,
                1,
            );
            assert_eq!(cnt, 0);

            let r2 = tanimoto_index_batch_threshold_c(idx, ptr::null(), 3, 0.5, 0, 1, 0, BACKEND_OPT, 4);
            assert_eq!(r2.len, 0);
            assert_eq!(r2.rows_len, 4);
            tanimoto_result_free_c(r2);

            let k1 = tanimoto_index_topk_c(idx, ptr::null(), 3, 0.0, oi.as_mut_ptr(), os.as_mut_ptr(), BACKEND_OPT, 1);
            assert_eq!(k1, 0);

            let mut cnts = [99u32; 3];
            tanimoto_index_batch_topk_c(
                idx,
                ptr::null(),
                3,
                2,
                0.0,
                oi.as_mut_ptr(),
                os.as_mut_ptr(),
                cnts.as_mut_ptr(),
                BACKEND_OPT,
                4,
            );
            assert_eq!(cnts, [0, 0, 0]);

            tanimoto_index_free_c(idx);
        }
    }

    #[test]
    fn test_persistent_pool_and_mt_topk_threshold_equivalence() {
        // Exercises `n = 70_000` (18 tiles >= 16 -> triggers `topk_scan_mt`, `threshold_scan_mt`,
        // and `bulk_all_opt_mt`), PLUS injects `min_pop = 1` into EVERY tile to regression-test
        // tight `c_gate = spec.c_min(a, min_pop.max(b_min))` (#18/#19 fixes)!
        let mut rng = TestRng::new(0x5150_7777_ABCD_EF01);
        let n = 70_000usize;
        let n_bits = 2048u32;
        let w = words_for_bits(n_bits);
        let mut fps = make_zipf_fps(&mut rng, n, n_bits, 45);
        // Inject empty fp + single-bit (`popcount = 1`) outlier into EVERY 4096-target tile!
        for wi in 0..w {
            fps[wi] = 0;
        }
        for t in 0..((n + TILE_SIZE - 1) / TILE_SIZE) {
            let pos = (t * TILE_SIZE + 1).min(n - 1);
            for wi in 0..w {
                fps[pos * w + wi] = 0;
            }
            fps[pos * w] = 1; // popcount == 1 in every tile!
        }
        // Inject SAR cluster of 20 near-identical analogs around id 100
        for c in 0..20 {
            let dst = 100 + c;
            for wi in 0..w {
                fps[dst * w + wi] = fps[50 * w + wi];
            }
            fps[dst * w + (c % w)] ^= 1u64 << (c & 63);
        }
        let idx = TanimotoIndex::build(&fps, n, n_bits);

        // Query 0: diverse random query (triggers CSA `topk_scan_mt` & `threshold_scan_mt`)
        // Query 1: SAR cluster query (triggers two-phase warm-start + Best-First)
        let q_diverse = make_zipf_fps(&mut rng, 1, n_bits, 45);
        let q_sar = fps[50 * w..51 * w].to_vec();

        for q in [&q_diverse[..], &q_sar[..]] {
            // Threshold search across low/medium/high selectivity (including `tau = 0.50`!)
            for &tau in &[0.0, 0.20, 0.50, 0.60, 0.85] {
                let (mut i_n, mut s_n) = (Vec::new(), Vec::new());
                let (mut i_1, mut s_1) = (Vec::new(), Vec::new());
                let (mut i_2, mut s_2) = (Vec::new(), Vec::new());
                let (mut i_4, mut s_4) = (Vec::new(), Vec::new());
                idx.threshold_search_f64_mt(q, tau, BACKEND_NAIVE, 1, &mut i_n, &mut s_n);
                idx.threshold_search_f64_mt(q, tau, BACKEND_OPT, 1, &mut i_1, &mut s_1);
                idx.threshold_search_f64_mt(q, tau, BACKEND_OPT, 2, &mut i_2, &mut s_2);
                idx.threshold_search_f64_mt(q, tau, BACKEND_OPT, 4, &mut i_4, &mut s_4);
                assert_eq!(i_n, i_1, "MT thresh 1T idx mismatch tau={tau}");
                assert_eq!(s_n, s_1, "MT thresh 1T sc mismatch tau={tau}");
                assert_eq!(i_n, i_2, "MT thresh 2T idx mismatch tau={tau}");
                assert_eq!(s_n, s_2, "MT thresh 2T sc mismatch tau={tau}");
                assert_eq!(i_n, i_4, "MT thresh 4T idx mismatch tau={tau}");
                assert_eq!(s_n, s_4, "MT thresh 4T sc mismatch tau={tau}");
            }

            // Rational threshold check with `min_pop = 1` tiles
            for &(p, qq) in &[(1u64, 2u64), (1, 3)] {
                let (mut i_n, mut s_n) = (Vec::new(), Vec::new());
                let (mut i_4, mut s_4) = (Vec::new(), Vec::new());
                idx.threshold_search_rational_mt(q, p, qq, BACKEND_NAIVE, 1, &mut i_n, &mut s_n);
                idx.threshold_search_rational_mt(q, p, qq, BACKEND_OPT, 4, &mut i_4, &mut s_4);
                assert_eq!(i_n, i_4, "MT rational thresh idx mismatch {p}/{qq}");
                assert_eq!(s_n, s_4, "MT rational thresh sc mismatch {p}/{qq}");
            }

            // Top-K search across k=1, 10, 100 and threads=1, 2, 4 (with & without min_threshold!)
            for &min_t in &[0.0, 0.35] {
                for &k in &[1usize, 10, 100] {
                    let (mut ni, mut ns) = (vec![0u32; k], vec![0.0f64; k]);
                    let (mut o1i, mut o1s) = (vec![0u32; k], vec![0.0f64; k]);
                    let (mut o2i, mut o2s) = (vec![0u32; k], vec![0.0f64; k]);
                    let (mut o4i, mut o4s) = (vec![0u32; k], vec![0.0f64; k]);
                    let cn = idx.topk_search_mt(q, k, min_t, BACKEND_NAIVE, 1, &mut ni, &mut ns);
                    let c1 = idx.topk_search_mt(q, k, min_t, BACKEND_OPT, 1, &mut o1i, &mut o1s);
                    let c2 = idx.topk_search_mt(q, k, min_t, BACKEND_OPT, 2, &mut o2i, &mut o2s);
                    let c4 = idx.topk_search_mt(q, k, min_t, BACKEND_OPT, 4, &mut o4i, &mut o4s);
                    assert_eq!(cn, c1);
                    assert_eq!(cn, c2);
                    assert_eq!(cn, c4);
                    assert_eq!(&ni[..cn], &o1i[..c1], "MT topk 1T idx k={k} min_t={min_t}");
                    assert_eq!(&ns[..cn], &o1s[..c1], "MT topk 1T sc k={k} min_t={min_t}");
                    assert_eq!(&ni[..cn], &o2i[..c2], "MT topk 2T idx k={k} min_t={min_t}");
                    assert_eq!(&ns[..cn], &o2s[..c2], "MT topk 2T sc k={k} min_t={min_t}");
                    assert_eq!(&ni[..cn], &o4i[..c4], "MT topk 4T idx k={k} min_t={min_t}");
                    assert_eq!(&ns[..cn], &o4s[..c4], "MT topk 4T sc k={k} min_t={min_t}");
                }
            }
        }

        // Concurrent caller stress test (exercises `try_lock` fallback safely):
        let idx_ref = &idx;
        let q_ref = &q_diverse[..];
        let mut expected = vec![0.0f64; n];
        idx.bulk_similarity_mt(q_ref, &mut expected, BACKEND_NAIVE, 1);
        let exp_ref = &expected;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(move || {
                    let mut buf = vec![0.0f64; n];
                    for _ in 0..3 {
                        idx_ref.bulk_similarity_mt(q_ref, &mut buf, BACKEND_OPT, 4);
                        assert_eq!(&buf, exp_ref);
                    }
                });
            }
        });
    }

    #[test]
    fn test_exclusion_strict_boundary_exhaustive_6bit_and_randomized() {
        // 1. Exact IEEE-754 strict boundary `min_inter_f64_gt` (0-ULP check across a,b in 1..=64)
        let taus_gt = [
            0.0_f64,
            f64::MIN_POSITIVE,
            1e-12,
            0.1_f64,
            0.25_f64,
            1.0 / 3.0,
            0.5_f64,
            0.7_f64,
            0.85_f64,
            0.9999999999999999_f64,
        ];
        for &tau in &taus_gt {
            for a in 1..=64u32 {
                for b in 1..=64u32 {
                    let cm = min_inter_f64_gt(a, b, tau);
                    for c in 0..=a.min(b) {
                        let t = tanimoto_f64_from_counts(a, b, c);
                        assert_eq!(
                            c >= cm,
                            t > tau,
                            "Strict boundary mismatch tau={tau} a={a} b={b} c={c} cm={cm} t={t}"
                        );
                    }
                }
            }
        }

        // 2. Exhaustive 6-bit (64 bitsets incl. empty=0 and all-ones=63) cross-set & sphere exclusion
        let fps6: Vec<u64> = (0u64..64).collect();
        let idx6 = TanimotoIndex::build(&fps6, 64, 6);
        let taus = [-0.5, 0.0, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 1.0, 1.1];
        for &strict in &[false, true] {
            for &tau in &taus {
                // Cross-set `has_match` exact equivalence
                for q in 0u64..64 {
                    let rn = idx6.has_match_f64(&[q], tau, strict, BACKEND_NAIVE);
                    let ra = idx6.has_match_f64(&[q], tau, strict, BACKEND_ALGO);
                    let ro = idx6.has_match_f64(&[q], tau, strict, BACKEND_OPT);
                    assert_eq!(rn, ra, "6-bit has_match algo mismatch q={q} tau={tau} strict={strict}");
                    assert_eq!(rn, ro, "6-bit has_match opt mismatch q={q} tau={tau} strict={strict}");
                }
                // Sphere exclusion exact equivalence + Lean diversity & coverage invariants
                let (mut mn, mut ma, mut mo) = (vec![0u8; 64], vec![0u8; 64], vec![0u8; 64]);
                let kn = sphere_exclude_mt(&fps6, 64, 6, tau, 0, 1, false, strict, BACKEND_NAIVE, 1, &mut mn);
                let ka = sphere_exclude_mt(&fps6, 64, 6, tau, 0, 1, false, strict, BACKEND_ALGO, 1, &mut ma);
                let ko = sphere_exclude_mt(&fps6, 64, 6, tau, 0, 1, false, strict, BACKEND_OPT, 4, &mut mo);
                assert_eq!(kn, ka);
                assert_eq!(kn, ko);
                assert_eq!(mn, ma, "6-bit sphere algo mismatch tau={tau} strict={strict}");
                assert_eq!(mn, mo, "6-bit sphere opt mismatch tau={tau} strict={strict}");

                // Verify Lean `greedySphere_diversity` and `greedySphere_maximal_coverage`:
                let kept: Vec<usize> = (0..64).filter(|&i| mn[i] != 0).collect();
                assert_eq!(kept.len(), kn);
                for (a_idx, &i) in kept.iter().enumerate() {
                    for &j in &kept[a_idx + 1..] {
                        let t = tanimoto_pairwise_scalar(&[fps6[i]], &[fps6[j]], 6);
                        let bad = if strict { t > tau } else { t >= tau };
                        assert!(!bad, "Diversity violated i={i} j={j} t={t} tau={tau} strict={strict}");
                    }
                }
                for i in 0..64 {
                    if mn[i] == 0 {
                        let has_wit = kept.iter().any(|&j| {
                            j < i && {
                                let t = tanimoto_pairwise_scalar(&[fps6[i]], &[fps6[j]], 6);
                                if strict { t > tau } else { t >= tau }
                            }
                        });
                        assert!(has_wit, "Coverage violated i={i} tau={tau} strict={strict}");
                    }
                }
            }

            // Rational thresholds on 6-bit
            for &(p, q_den) in &[(0u64, 1u64), (1, 3), (1, 2), (2, 3), (1, 1), (3, 2)] {
                let (mut mn, mut mo) = (vec![0u8; 64], vec![0u8; 64]);
                let kn = sphere_exclude_mt(&fps6, 64, 6, 0.0, p, q_den, true, strict, BACKEND_NAIVE, 1, &mut mn);
                let ko = sphere_exclude_mt(&fps6, 64, 6, 0.0, p, q_den, true, strict, BACKEND_OPT, 4, &mut mo);
                assert_eq!(kn, ko);
                assert_eq!(mn, mo, "6-bit rational sphere mismatch {p}/{q_den} strict={strict}");
            }
        }

        // 3. Randomized 2048b / 1024b / non-aligned 130b / dense / multi-tile exact equivalence
        let mut rng = TestRng::new(0xE0C1_0DE5_2026_1216);
        for &(n, n_bits, avg_on) in &[
            (800usize, 2048u32, 45usize),
            (600, 1024, 44),
            (400, 130, 12),   // non-64-aligned
            (300, 512, 240),  // dense (> 25%)
            (2500, 2048, 45), // triggers CSA & lazy posting materialization & speculative MT batches!
        ] {
            let w = words_for_bits(n_bits);
            let mut fps = make_zipf_fps(&mut rng, n, n_bits, avg_on);
            // Inject empty fps, single-bit fps, and duplicates
            for wi in 0..w {
                fps[wi] = 0;
                fps[w + wi] = 0;
                fps[2 * w + wi] = 0;
                fps[4 * w + wi] = fps[5 * w + wi];
            }
            fps[2 * w] = 1; // single bit

            let idx = TanimotoIndex::build(&fps, n, n_bits);
            let queries = make_zipf_fps(&mut rng, 32, n_bits, avg_on);

            for &strict in &[false, true] {
                for &tau in &[0.0, 0.25, 0.50, 0.70, 0.85, 1.0] {
                    // Cross-set batch_has_match (naive == algo == opt 1T == opt 4T)
                    let (mut bn, mut ba, mut b1, mut b4) =
                        (vec![0u8; 32], vec![0u8; 32], vec![0u8; 32], vec![0u8; 32]);
                    let idx_ptr = &idx as *const TanimotoIndex;
                    unsafe {
                        tanimoto_index_batch_has_match_c(idx_ptr, queries.as_ptr(), 32, tau, 0, 1, 0, u32::from(strict), bn.as_mut_ptr(), BACKEND_NAIVE, 1);
                        tanimoto_index_batch_has_match_c(idx_ptr, queries.as_ptr(), 32, tau, 0, 1, 0, u32::from(strict), ba.as_mut_ptr(), BACKEND_ALGO, 1);
                        tanimoto_index_batch_has_match_c(idx_ptr, queries.as_ptr(), 32, tau, 0, 1, 0, u32::from(strict), b1.as_mut_ptr(), BACKEND_OPT, 1);
                        tanimoto_index_batch_has_match_c(idx_ptr, queries.as_ptr(), 32, tau, 0, 1, 0, u32::from(strict), b4.as_mut_ptr(), BACKEND_OPT, 4);
                    }
                    assert_eq!(bn, ba, "batch_has_match algo mismatch n={n} bits={n_bits} tau={tau} strict={strict}");
                    assert_eq!(bn, b1, "batch_has_match opt 1T mismatch n={n} bits={n_bits} tau={tau} strict={strict}");
                    assert_eq!(bn, b4, "batch_has_match opt 4T mismatch n={n} bits={n_bits} tau={tau} strict={strict}");

                    // Sphere exclusion (naive == algo == opt 1T == opt 4T)
                    let (mut sn, mut sa, mut s1, mut s4) =
                        (vec![0u8; n], vec![0u8; n], vec![0u8; n], vec![0u8; n]);
                    let kn = sphere_exclude_mt(&fps, n, n_bits, tau, 0, 1, false, strict, BACKEND_NAIVE, 1, &mut sn);
                    let ka = sphere_exclude_mt(&fps, n, n_bits, tau, 0, 1, false, strict, BACKEND_ALGO, 1, &mut sa);
                    let k1 = sphere_exclude_mt(&fps, n, n_bits, tau, 0, 1, false, strict, BACKEND_OPT, 1, &mut s1);
                    let k4 = sphere_exclude_mt(&fps, n, n_bits, tau, 0, 1, false, strict, BACKEND_OPT, 4, &mut s4);
                    assert_eq!(kn, ka);
                    assert_eq!(kn, k1);
                    assert_eq!(kn, k4);
                    assert_eq!(sn, sa, "sphere algo mismatch n={n} bits={n_bits} tau={tau} strict={strict}");
                    assert_eq!(sn, s1, "sphere opt 1T mismatch n={n} bits={n_bits} tau={tau} strict={strict}");
                    assert_eq!(sn, s4, "sphere opt 4T mismatch n={n} bits={n_bits} tau={tau} strict={strict}");
                }
            }
        }

        // 4. FFI NULL safety guards for all 3 new C-ABI exclusion functions
        unsafe {
            let fps = vec![0x5555u64; 32 * 4];
            let idx = tanimoto_index_build_c(fps.as_ptr(), 4, 2048, 0);
            assert!(!idx.is_null());
            assert_eq!(tanimoto_index_has_match_c(ptr::null(), fps.as_ptr(), 0.5, 0, 1, 0, 0, BACKEND_OPT, 1), 0);
            assert_eq!(tanimoto_index_has_match_c(idx, ptr::null(), 0.5, 0, 1, 0, 0, BACKEND_OPT, 1), 0);
            let mut m = [9u8; 4];
            tanimoto_index_batch_has_match_c(idx, ptr::null(), 4, 0.5, 0, 1, 0, 0, m.as_mut_ptr(), BACKEND_OPT, 4);
            assert_eq!(m, [0, 0, 0, 0]);
            let mut km = [9u8; 4];
            assert_eq!(tanimoto_sphere_exclude_c(ptr::null(), 4, 2048, 0.5, 0, 1, 0, 0, km.as_mut_ptr(), BACKEND_OPT, 4), 0);
            assert_eq!(km, [0, 0, 0, 0]);
            // n_bits = 0 with NULL fps is valid (all empty bitsets)
            assert_eq!(tanimoto_sphere_exclude_c(ptr::null(), 4, 0, 0.5, 0, 1, 0, 0, km.as_mut_ptr(), BACKEND_OPT, 4), 4);
            assert_eq!(km, [1, 1, 1, 1]);
            assert_eq!(tanimoto_sphere_exclude_c(ptr::null(), 4, 0, 0.0, 0, 1, 0, 0, km.as_mut_ptr(), BACKEND_OPT, 4), 1);
            assert_eq!(km, [1, 0, 0, 0]);
            tanimoto_index_free_c(idx);
        }
    }

    #[test]
    fn test_morgan_smiles_permuted_query_fusion_against_index() {
        // End-to-end verification of `morgan_perm_fusion_tanimoto_exact` across
        // `smiles.rs` -> `morgan.rs::morgan_smiles_to_permuted_query` -> `tanimoto.rs::TanimotoIndex`.
        use crate::morgan::{
            morgan_from_smiles_batch, morgan_smiles_to_permuted_query, MorganScratch,
        };
        use crate::smiles::{ParseStatus, ParsedMol, SmilesScratch};

        let db_smiles = [
            "CCO",
            "CC(=O)O",
            "c1ccccc1",
            "c1ccc(cc1)O",
            "CC(C)(C)c1ccc(NS(=O)(=O)Cc2ccc(C(=O)Nc3cccnc3)cc2)cc1",
            "CC(=O)Oc1ccccc1C(=O)O",
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            "c1ccc2c(c1)ccc1ccccc12",
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
            "O=C(O)c1ccccc1O",
        ];
        let joined = db_smiles.join("\n");
        for &(radius, n_bits) in &[(2u32, 2048u32), (2, 1024), (3, 130)] {
            let w = words_for_bits(n_bits);
            let mut fps = vec![0u64; db_smiles.len() * w];
            let mut status = vec![0u8; db_smiles.len()];
            let n_fb = morgan_from_smiles_batch(
                joined.as_bytes(),
                db_smiles.len(),
                radius,
                n_bits,
                &mut fps,
                &mut status,
                BACKEND_OPT,
                1,
            );
            assert_eq!(n_fb, 0);
            assert!(status.iter().all(|&s| s == ParseStatus::Ok as u8));

            let idx = TanimotoIndex::build(&fps, db_smiles.len(), n_bits);
            let mut scratch = QueryScratch::new();
            let mut mol_buf = ParsedMol::new();
            let mut smi_scratch = SmilesScratch::new();
            let mut morgan_scratch = MorganScratch::new();
            let mut fused_perm = vec![0u64; w];
            let mut fused_ranks = Vec::new();

            for (i, smi) in db_smiles.iter().enumerate() {
                let raw_q = &fps[i * w..(i + 1) * w];
                let (ref_pop, ref_fold) = idx.prepare_query(raw_q, &mut scratch);

                let (st, meta) = morgan_smiles_to_permuted_query(
                    smi.as_bytes(),
                    radius,
                    n_bits,
                    &idx.orig_to_asc,
                    &mut fused_perm,
                    &mut fused_ranks,
                    &mut mol_buf,
                    &mut smi_scratch,
                    &mut morgan_scratch,
                    BACKEND_OPT,
                );
                assert_eq!(st, ParseStatus::Ok);
                assert_eq!(meta.popcount, ref_pop, "popcount mismatch for {smi}");
                assert_eq!(meta.fold_even, ref_fold.even, "fold_even mismatch for {smi}");
                assert_eq!(meta.fold_odd, ref_fold.odd, "fold_odd mismatch for {smi}");
                assert_eq!(meta.fold_slack, ref_fold.slack, "fold_slack mismatch for {smi}");
                assert_eq!(fused_perm, scratch.q_perm, "q_perm mismatch for {smi}");
                assert_eq!(fused_ranks, scratch.q_ranks, "q_ranks mismatch for {smi}");
            }
        }
    }

    #[test]
    fn test_filter_library_bitset_exact_equivalence() {
        // Verify `TanimotoIndex::filter_library_bitset` & `tanimoto_index_filter_library_c`
        // (`shared_excluded_skip_exact`) across exhaustive 6-bit, multi-tile 2048b/130b/dense,
        // strict/non-strict, f64/rational, empty E, AlwaysMatches, NeverMatches, and NULL guards.
        let mut fps6 = vec![0u64; 64];
        for i in 0..64 {
            fps6[i] = i as u64;
        }
        let idx6 = TanimotoIndex::build(&fps6, 64, 6);
        let excl6: Vec<u64> = vec![0, 1, 7, 21, 42, 63];
        for &strict in &[false, true] {
            for &tau in &[-0.1, 0.0, 0.25, 0.5, 0.75, 1.0, 1.1] {
                let (mut bn, mut ba, mut b1, mut b4) = ([0u64; 1], [0u64; 1], [0u64; 1], [0u64; 1]);
                let cn = idx6.filter_library_bitset(&excl6, excl6.len(), tau, 0, 1, false, strict, &mut bn, BACKEND_NAIVE, 1);
                let ca = idx6.filter_library_bitset(&excl6, excl6.len(), tau, 0, 1, false, strict, &mut ba, BACKEND_ALGO, 1);
                let c1 = idx6.filter_library_bitset(&excl6, excl6.len(), tau, 0, 1, false, strict, &mut b1, BACKEND_OPT, 1);
                let c4 = idx6.filter_library_bitset(&excl6, excl6.len(), tau, 0, 1, false, strict, &mut b4, BACKEND_OPT, 4);
                assert_eq!(cn, ca);
                assert_eq!(cn, c1);
                assert_eq!(cn, c4);
                assert_eq!(bn, ba, "6-bit filter_library algo mismatch tau={tau} strict={strict}");
                assert_eq!(bn, b1, "6-bit filter_library opt 1T mismatch tau={tau} strict={strict}");
                assert_eq!(bn, b4, "6-bit filter_library opt 4T mismatch tau={tau} strict={strict}");
            }
            // Empty exclusion set E must exclude 0 molecules even when AlwaysMatches!
            let mut be = [u64::MAX; 1];
            assert_eq!(idx6.filter_library_bitset(&[], 0, 0.0, 0, 1, false, strict, &mut be, BACKEND_OPT, 4), 0);
            assert_eq!(be, [0]);
            // Rational thresholds
            for &(p, q) in &[(0u64, 1u64), (1, 3), (1, 2), (2, 3), (1, 1), (3, 2)] {
                let (mut bn, mut bo) = ([0u64; 1], [0u64; 1]);
                let cn = idx6.filter_library_bitset(&excl6, excl6.len(), 0.0, p, q, true, strict, &mut bn, BACKEND_NAIVE, 1);
                let co = idx6.filter_library_bitset(&excl6, excl6.len(), 0.0, p, q, true, strict, &mut bo, BACKEND_OPT, 4);
                assert_eq!(cn, co);
                assert_eq!(bn, bo);
            }
        }

        // Randomized multi-tile 2048b, 130b non-aligned, and dense sets (exercises CSA + inverted index + atomic MT)
        let mut rng = TestRng::new(0xF117_E411_2026_1216);
        for &(n, n_bits, avg_on, n_excl) in &[
            (500usize, 2048u32, 45usize, 24usize),
            (4100, 2048, 45, 16), // > TILE_SIZE (4096) with non-multiple-of-64 tail!
            (300, 130, 14, 12),
            (250, 512, 220, 10),
        ] {
            let w = words_for_bits(n_bits);
            let mut lib_fps = make_zipf_fps(&mut rng, n, n_bits, avg_on);
            // Inject zero rows & exact matches from excl_fps
            for wi in 0..w {
                lib_fps[wi] = 0;
            }
            let mut excl_fps = make_zipf_fps(&mut rng, n_excl, n_bits, avg_on);
            for wi in 0..w {
                excl_fps[wi] = 0; // empty exclusion molecule
                excl_fps[w + wi] = lib_fps[7 * w + wi]; // exact match
                excl_fps[2 * w + wi] = lib_fps[(n - 1) * w + wi]; // match on last tail bit
            }
            let idx = TanimotoIndex::build(&lib_fps, n, n_bits);
            let nw = (n + 63) / 64;
            for &strict in &[false, true] {
                for &tau in &[0.0, 0.35, 0.55, 0.70, 0.85, 1.0] {
                    let (mut bn, mut ba, mut b1, mut b4) = (vec![0u64; nw], vec![0u64; nw], vec![0u64; nw], vec![0u64; nw]);
                    let cn = idx.filter_library_bitset(&excl_fps, n_excl, tau, 0, 1, false, strict, &mut bn, BACKEND_NAIVE, 1);
                    let ca = idx.filter_library_bitset(&excl_fps, n_excl, tau, 0, 1, false, strict, &mut ba, BACKEND_ALGO, 1);
                    let c1 = idx.filter_library_bitset(&excl_fps, n_excl, tau, 0, 1, false, strict, &mut b1, BACKEND_OPT, 1);
                    let c4 = idx.filter_library_bitset(&excl_fps, n_excl, tau, 0, 1, false, strict, &mut b4, BACKEND_OPT, 4);
                    assert_eq!(cn, ca);
                    assert_eq!(cn, c1);
                    assert_eq!(cn, c4);
                    assert_eq!(bn, ba, "filter_library algo mismatch n={n} bits={n_bits} tau={tau} strict={strict}");
                    assert_eq!(bn, b1, "filter_library opt 1T mismatch n={n} bits={n_bits} tau={tau} strict={strict}");
                    assert_eq!(bn, b4, "filter_library opt 4T mismatch n={n} bits={n_bits} tau={tau} strict={strict}");
                    // Verify trailing bits beyond `n` are strictly zero!
                    if n % 64 != 0 {
                        let tail_valid = (1u64 << (n & 63)) - 1;
                        assert_eq!(b4[nw - 1] & !tail_valid, 0);
                    }
                }
            }
        }

        // FFI NULL & short-buffer safety guards
        unsafe {
            let mut out = [0xFFFFu64; 1];
            let p_idx = &idx6 as *const TanimotoIndex;
            assert_eq!(tanimoto_index_filter_library_c(ptr::null(), excl6.as_ptr(), 6, 0.5, 0, 1, 0, 0, out.as_mut_ptr(), 1, BACKEND_OPT, 4), 0);
            assert_eq!(tanimoto_index_filter_library_c(p_idx, excl6.as_ptr(), 6, 0.5, 0, 1, 0, 0, ptr::null_mut(), 1, BACKEND_OPT, 4), 0);
            assert_eq!(tanimoto_index_filter_library_c(p_idx, excl6.as_ptr(), 6, 0.5, 0, 1, 0, 0, out.as_mut_ptr(), 0, BACKEND_OPT, 4), 0);
            assert_eq!(tanimoto_index_filter_library_c(p_idx, ptr::null(), 6, 0.5, 0, 1, 0, 0, out.as_mut_ptr(), 1, BACKEND_OPT, 4), 0);
            assert_eq!(out[0], 0);
        }
    }
}
