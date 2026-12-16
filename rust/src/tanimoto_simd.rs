//! Semantics-Preserving Hardware/SIMD Acceleration Kernels for Tanimoto (`backend = "opt"`).
//!
//! Every kernel in this module is mathematically bit-for-bit identical (0 ULP) to the
//! Lean-4-verified scalar algorithms in `tanimoto.rs`:
//! - AVX-512 512-bit Harley-Seal CSA 3:2 (`vpternlogq` `0x96` / `0xE8`) -> `csa_fullAdder_exact`,
//!   `bitPlane_csa_bulk_exact`
//! - AVX-512 32-lane bit-slice unpacking (`_mm512_mask_add_epi16`) -> `laneVal`
//! - AVX-512 exact IEEE-754 `vdivpd` bulk finalization -> `tanimoto_f64_from_counts`
//! - AVX-512 `i32x16` exact division-free Top-K cross-mul filter -> `tanimoto_order_cross_mul_iff`
//! - AVX-512 `VPOPCNTDQ` (`_mm512_popcnt_epi64`) pairwise, stateless bulk & Hamming early stop ->
//!   `packed_inter_exact`, `word_prefix_hamming_early_stop`
//! - AVX2 256-bit fallback for CSA on non-AVX-512 x86_64 CPUs.
//!
//! All SIMD entry points use safe runtime CPU feature detection (`is_x86_feature_detected!`)
//! with clean scalar fallback on every platform.

use super::{
    csa_word_scalar, exact_inter_words, tail_word_mask, tanimoto_f64_from_counts,
    tanimoto_pairwise_scalar, verify_hamming_early_stop, words_for_bits, TILE_SIZE,
};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline(always)]
pub fn has_avx512_core() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub fn has_avx512_vpopcntdq() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ============================================================================
// 1. Pairwise & Exact Intersection (AVX-512 VPOPCNTDQ)
// ============================================================================

#[inline]
pub fn tanimoto_pairwise_opt(a: &[u64], b: &[u64], n_bits: u32) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 8 && has_avx512_vpopcntdq() {
            // SAFETY: runtime-verified AVX-512F + AVX-512 VPOPCNTDQ.
            return unsafe { tanimoto_pairwise_avx512(a, b, n_bits) };
        }
    }
    tanimoto_pairwise_scalar(a, b, n_bits)
}

#[inline]
pub fn exact_inter_opt(a: &[u64], b: &[u64]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 8 && has_avx512_vpopcntdq() {
            // SAFETY: runtime-verified AVX-512F + AVX-512 VPOPCNTDQ.
            return unsafe { exact_inter_avx512(a, b) };
        }
    }
    exact_inter_words(a, b)
}

#[inline]
pub fn verify_hamming_opt(
    a_words: &[u64],
    b_words: &[u64],
    a_pop: u32,
    b_pop: u32,
    c_min: u32,
) -> Option<u32> {
    #[cfg(target_arch = "x86_64")]
    {
        if a_words.len() >= 8 && has_avx512_vpopcntdq() {
            // SAFETY: runtime-verified AVX-512F + AVX-512 VPOPCNTDQ.
            return unsafe { verify_hamming_avx512(a_words, b_words, a_pop, b_pop, c_min) };
        }
    }
    verify_hamming_early_stop(a_words, b_words, a_pop, b_pop, c_min)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn tanimoto_pairwise_avx512(a: &[u64], b: &[u64], n_bits: u32) -> f64 {
    let w = a.len();
    let mask = tail_word_mask(n_bits);
    let full_end = w - 1;
    let mut i = 0usize;
    let mut acc_a = _mm512_setzero_si512();
    let mut acc_b = _mm512_setzero_si512();
    let mut acc_c = _mm512_setzero_si512();

    // Fast path for exact 64-aligned `n_bits` (all words unmasked, e.g. 1024b = 2 ZMM, 2048b = 4 ZMM):
    if mask == u64::MAX {
        while i + 8 <= w {
            let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
            let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const __m512i);
            acc_a = _mm512_add_epi64(acc_a, _mm512_popcnt_epi64(va));
            acc_b = _mm512_add_epi64(acc_b, _mm512_popcnt_epi64(vb));
            acc_c = _mm512_add_epi64(acc_c, _mm512_popcnt_epi64(_mm512_and_si512(va, vb)));
            i += 8;
        }
        let mut pa = _mm512_reduce_add_epi64(acc_a) as u32;
        let mut pb = _mm512_reduce_add_epi64(acc_b) as u32;
        let mut pc = _mm512_reduce_add_epi64(acc_c) as u32;
        while i < w {
            let wa = *a.get_unchecked(i);
            let wb = *b.get_unchecked(i);
            pa += wa.count_ones();
            pb += wb.count_ones();
            pc += (wa & wb).count_ones();
            i += 1;
        }
        return tanimoto_f64_from_counts(pa, pb, pc);
    }

    while i + 8 <= full_end {
        let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
        let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const __m512i);
        acc_a = _mm512_add_epi64(acc_a, _mm512_popcnt_epi64(va));
        acc_b = _mm512_add_epi64(acc_b, _mm512_popcnt_epi64(vb));
        acc_c = _mm512_add_epi64(acc_c, _mm512_popcnt_epi64(_mm512_and_si512(va, vb)));
        i += 8;
    }
    let mut pa = _mm512_reduce_add_epi64(acc_a) as u32;
    let mut pb = _mm512_reduce_add_epi64(acc_b) as u32;
    let mut pc = _mm512_reduce_add_epi64(acc_c) as u32;
    while i < full_end {
        let wa = *a.get_unchecked(i);
        let wb = *b.get_unchecked(i);
        pa += wa.count_ones();
        pb += wb.count_ones();
        pc += (wa & wb).count_ones();
        i += 1;
    }
    let wa = *a.get_unchecked(full_end) & mask;
    let wb = *b.get_unchecked(full_end) & mask;
    pa += wa.count_ones();
    pb += wb.count_ones();
    pc += (wa & wb).count_ones();
    tanimoto_f64_from_counts(pa, pb, pc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn exact_inter_avx512(a: &[u64], b: &[u64]) -> u32 {
    let w = a.len();
    let mut i = 0usize;
    let mut acc = _mm512_setzero_si512();
    while i + 8 <= w {
        let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
        let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const __m512i);
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_and_si512(va, vb)));
        i += 8;
    }
    let mut c = _mm512_reduce_add_epi64(acc) as u32;
    while i < w {
        c += (*a.get_unchecked(i) & *b.get_unchecked(i)).count_ones();
        i += 1;
    }
    c
}

/// AVX-512 VPOPCNTDQ two-sided Hamming-budget early stop (`word_prefix_hamming_early_stop`).
/// Scans from high-frequency ZMM chunks downwards so mismatches abort after 1 ZMM (~1.5 ns).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn verify_hamming_avx512(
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

    // Check top 512-bit high-frequency block first for early abort:
    if w >= 8 {
        w -= 8;
        let va = _mm512_loadu_si512(a_words.as_ptr().add(w) as *const __m512i);
        let vb = _mm512_loadu_si512(b_words.as_ptr().add(w) as *const __m512i);
        let p = _mm512_popcnt_epi64(_mm512_xor_si512(va, vb));
        h += _mm512_reduce_add_epi64(p) as u32;
        if h > h_max {
            return None;
        }
    }
    // Accumulate remaining 512-bit blocks in one vector accumulator if <= 24 words left (e.g. 2048b):
    if w <= 24 {
        let mut acc = _mm512_setzero_si512();
        while w >= 8 {
            w -= 8;
            let va = _mm512_loadu_si512(a_words.as_ptr().add(w) as *const __m512i);
            let vb = _mm512_loadu_si512(b_words.as_ptr().add(w) as *const __m512i);
            acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(va, vb)));
        }
        h += _mm512_reduce_add_epi64(acc) as u32;
        if h > h_max {
            return None;
        }
    } else {
        while w >= 8 {
            w -= 8;
            let va = _mm512_loadu_si512(a_words.as_ptr().add(w) as *const __m512i);
            let vb = _mm512_loadu_si512(b_words.as_ptr().add(w) as *const __m512i);
            let p = _mm512_popcnt_epi64(_mm512_xor_si512(va, vb));
            h += _mm512_reduce_add_epi64(p) as u32;
            if h > h_max {
                return None;
            }
        }
    }
    while w > 0 {
        w -= 1;
        h += (*a_words.get_unchecked(w) ^ *b_words.get_unchecked(w)).count_ones();
        if h > h_max {
            return None;
        }
    }
    Some((ab - h) >> 1)
}

// ============================================================================
// 2. Stateless Pairwise Batch & Stateless Bulk 1-to-N (AVX-512 VPOPCNTDQ)
// ============================================================================

pub fn pairwise_batch_slice_opt(a: &[u64], b: &[u64], n_bits: u32, out: &mut [f64]) {
    let w = words_for_bits(n_bits);
    let n = out.len();
    #[cfg(target_arch = "x86_64")]
    {
        if w >= 8 && has_avx512_vpopcntdq() {
            // SAFETY: runtime-verified AVX-512F + VPOPCNTDQ.
            unsafe {
                pairwise_batch_avx512(a, b, w, n_bits, out);
            }
            return;
        }
    }
    for i in 0..n {
        out[i] = tanimoto_pairwise_scalar(&a[i * w..(i + 1) * w], &b[i * w..(i + 1) * w], n_bits);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn pairwise_batch_avx512(a: &[u64], b: &[u64], w: usize, n_bits: u32, out: &mut [f64]) {
    let n = out.len();
    let mask = tail_word_mask(n_bits);
    if w == 32 && mask == u64::MAX {
        // Specialized unrolled 2048-bit (4 ZMM registers) kernel!
        for i in 0..n {
            let pa_ptr = a.as_ptr().add(i * 32);
            let pb_ptr = b.as_ptr().add(i * 32);
            let a0 = _mm512_loadu_si512(pa_ptr as *const __m512i);
            let b0 = _mm512_loadu_si512(pb_ptr as *const __m512i);
            let a1 = _mm512_loadu_si512(pa_ptr.add(8) as *const __m512i);
            let b1 = _mm512_loadu_si512(pb_ptr.add(8) as *const __m512i);
            let a2 = _mm512_loadu_si512(pa_ptr.add(16) as *const __m512i);
            let b2 = _mm512_loadu_si512(pb_ptr.add(16) as *const __m512i);
            let a3 = _mm512_loadu_si512(pa_ptr.add(24) as *const __m512i);
            let b3 = _mm512_loadu_si512(pb_ptr.add(24) as *const __m512i);

            let sa = _mm512_add_epi64(
                _mm512_add_epi64(_mm512_popcnt_epi64(a0), _mm512_popcnt_epi64(a1)),
                _mm512_add_epi64(_mm512_popcnt_epi64(a2), _mm512_popcnt_epi64(a3)),
            );
            let sb = _mm512_add_epi64(
                _mm512_add_epi64(_mm512_popcnt_epi64(b0), _mm512_popcnt_epi64(b1)),
                _mm512_add_epi64(_mm512_popcnt_epi64(b2), _mm512_popcnt_epi64(b3)),
            );
            let sc = _mm512_add_epi64(
                _mm512_add_epi64(
                    _mm512_popcnt_epi64(_mm512_and_si512(a0, b0)),
                    _mm512_popcnt_epi64(_mm512_and_si512(a1, b1)),
                ),
                _mm512_add_epi64(
                    _mm512_popcnt_epi64(_mm512_and_si512(a2, b2)),
                    _mm512_popcnt_epi64(_mm512_and_si512(a3, b3)),
                ),
            );
            let ca = _mm512_reduce_add_epi64(sa) as u32;
            let cb = _mm512_reduce_add_epi64(sb) as u32;
            let cc = _mm512_reduce_add_epi64(sc) as u32;
            *out.get_unchecked_mut(i) = tanimoto_f64_from_counts(ca, cb, cc);
        }
        return;
    }
    if w == 16 && mask == u64::MAX {
        // Specialized unrolled 1024-bit (2 ZMM registers) kernel!
        for i in 0..n {
            let pa_ptr = a.as_ptr().add(i * 16);
            let pb_ptr = b.as_ptr().add(i * 16);
            let a0 = _mm512_loadu_si512(pa_ptr as *const __m512i);
            let b0 = _mm512_loadu_si512(pb_ptr as *const __m512i);
            let a1 = _mm512_loadu_si512(pa_ptr.add(8) as *const __m512i);
            let b1 = _mm512_loadu_si512(pb_ptr.add(8) as *const __m512i);

            let sa = _mm512_add_epi64(_mm512_popcnt_epi64(a0), _mm512_popcnt_epi64(a1));
            let sb = _mm512_add_epi64(_mm512_popcnt_epi64(b0), _mm512_popcnt_epi64(b1));
            let sc = _mm512_add_epi64(
                _mm512_popcnt_epi64(_mm512_and_si512(a0, b0)),
                _mm512_popcnt_epi64(_mm512_and_si512(a1, b1)),
            );
            let ca = _mm512_reduce_add_epi64(sa) as u32;
            let cb = _mm512_reduce_add_epi64(sb) as u32;
            let cc = _mm512_reduce_add_epi64(sc) as u32;
            *out.get_unchecked_mut(i) = tanimoto_f64_from_counts(ca, cb, cc);
        }
        return;
    }
    for i in 0..n {
        *out.get_unchecked_mut(i) = tanimoto_pairwise_avx512(
            &a[i * w..(i + 1) * w],
            &b[i * w..(i + 1) * w],
            n_bits,
        );
    }
}

pub fn bulk_stateless_slice_opt(
    query: &[u64],
    q_pop: u32,
    targets: &[u64],
    n_bits: u32,
    out: &mut [f64],
) {
    let w = words_for_bits(n_bits);
    let n = out.len();
    #[cfg(target_arch = "x86_64")]
    {
        if w >= 8 && has_avx512_vpopcntdq() {
            // SAFETY: runtime-verified AVX-512F + VPOPCNTDQ.
            unsafe {
                bulk_stateless_avx512(query, q_pop, targets, w, n_bits, out);
            }
            return;
        }
    }
    let mask = tail_word_mask(n_bits);
    for j in 0..n {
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
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn bulk_stateless_avx512(
    query: &[u64],
    q_pop: u32,
    targets: &[u64],
    w: usize,
    n_bits: u32,
    out: &mut [f64],
) {
    let n = out.len();
    let mask = tail_word_mask(n_bits);
    if w == 32 && mask == u64::MAX {
        // Keep query's 4 ZMM registers resident in registers across all targets!
        let q0 = _mm512_loadu_si512(query.as_ptr() as *const __m512i);
        let q1 = _mm512_loadu_si512(query.as_ptr().add(8) as *const __m512i);
        let q2 = _mm512_loadu_si512(query.as_ptr().add(16) as *const __m512i);
        let q3 = _mm512_loadu_si512(query.as_ptr().add(24) as *const __m512i);
        for j in 0..n {
            let tp = targets.as_ptr().add(j * 32);
            let t0 = _mm512_loadu_si512(tp as *const __m512i);
            let t1 = _mm512_loadu_si512(tp.add(8) as *const __m512i);
            let t2 = _mm512_loadu_si512(tp.add(16) as *const __m512i);
            let t3 = _mm512_loadu_si512(tp.add(24) as *const __m512i);
            let sb = _mm512_add_epi64(
                _mm512_add_epi64(_mm512_popcnt_epi64(t0), _mm512_popcnt_epi64(t1)),
                _mm512_add_epi64(_mm512_popcnt_epi64(t2), _mm512_popcnt_epi64(t3)),
            );
            let sc = _mm512_add_epi64(
                _mm512_add_epi64(
                    _mm512_popcnt_epi64(_mm512_and_si512(q0, t0)),
                    _mm512_popcnt_epi64(_mm512_and_si512(q1, t1)),
                ),
                _mm512_add_epi64(
                    _mm512_popcnt_epi64(_mm512_and_si512(q2, t2)),
                    _mm512_popcnt_epi64(_mm512_and_si512(q3, t3)),
                ),
            );
            let pb = _mm512_reduce_add_epi64(sb) as u32;
            let pc = _mm512_reduce_add_epi64(sc) as u32;
            *out.get_unchecked_mut(j) = tanimoto_f64_from_counts(q_pop, pb, pc);
        }
        return;
    }
    if w == 16 && mask == u64::MAX {
        let q0 = _mm512_loadu_si512(query.as_ptr() as *const __m512i);
        let q1 = _mm512_loadu_si512(query.as_ptr().add(8) as *const __m512i);
        for j in 0..n {
            let tp = targets.as_ptr().add(j * 16);
            let t0 = _mm512_loadu_si512(tp as *const __m512i);
            let t1 = _mm512_loadu_si512(tp.add(8) as *const __m512i);
            let sb = _mm512_add_epi64(_mm512_popcnt_epi64(t0), _mm512_popcnt_epi64(t1));
            let sc = _mm512_add_epi64(
                _mm512_popcnt_epi64(_mm512_and_si512(q0, t0)),
                _mm512_popcnt_epi64(_mm512_and_si512(q1, t1)),
            );
            let pb = _mm512_reduce_add_epi64(sb) as u32;
            let pc = _mm512_reduce_add_epi64(sc) as u32;
            *out.get_unchecked_mut(j) = tanimoto_f64_from_counts(q_pop, pb, pc);
        }
        return;
    }
    for j in 0..n {
        *out.get_unchecked_mut(j) =
            tanimoto_pairwise_avx512(query, &targets[j * w..(j + 1) * w], n_bits);
    }
}

// ============================================================================
// 3. AVX-512 512-bit Vertical Harley-Seal CSA 3:2 (`vpternlogq`) + Unpack
//    (`csa_fullAdder_exact`, `bitPlane_csa_bulk_exact`)
// ============================================================================

/// Evaluate vertical CSA bit-plane counts across `[w_start .. tw]` (where `tw` is padded to a
/// multiple of 8 `u64` words in `planes_data`), writing exact `u16` counts into `counts`.
#[inline]
pub fn csa_tile_opt(
    planes_data: &[u64],
    active_plane_offsets: &[usize],
    w_start: usize,
    tw: usize,
    counts: &mut [u16; TILE_SIZE],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_core() {
            // SAFETY: runtime-verified AVX-512F/BW/DQ/VL, and `tw` is guaranteed multiple of 8.
            unsafe {
                csa_tile_avx512(planes_data, active_plane_offsets, w_start, tw, counts);
            }
            return;
        }
        if has_avx2() {
            // SAFETY: runtime-verified AVX2, and `tw` is guaranteed multiple of 8 (hence multiple of 4).
            unsafe {
                csa_tile_avx2(planes_data, active_plane_offsets, w_start, tw, counts);
            }
            return;
        }
    }
    for wi in w_start..tw {
        csa_word_scalar(planes_data, active_plane_offsets, wi, counts);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn csa_fa_512(a: __m512i, b: __m512i, c: __m512i) -> (__m512i, __m512i) {
    // `vpternlogq 0x96` = a ^ b ^ c; `vpternlogq 0xE8` = (a&b) | (b&c) | (a&c)
    // Exact 512-lane implementation of `csaFullSum` and `csaFullCarry` (`csa_fullAdder_exact`)!
    let sum = _mm512_ternarylogic_epi64::<0x96>(a, b, c);
    let carry = _mm512_ternarylogic_epi64::<0xE8>(a, b, c);
    (sum, carry)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[inline]
unsafe fn ripple_add_512(
    slices: &mut [__m512i; 16],
    start: usize,
    mut carry: __m512i,
    depth: &mut usize,
) {
    let mut d = start;
    while d < 16 {
        let cur = slices[d];
        let s = _mm512_xor_si512(cur, carry);
        let next_c = _mm512_and_si512(cur, carry);
        slices[d] = s;
        d += 1;
        if _mm512_test_epi64_mask(next_c, next_c) == 0 {
            break;
        }
        carry = next_c;
    }
    if d > *depth {
        *depth = d;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn csa_tile_avx512(
    planes_data: &[u64],
    active_plane_offsets: &[usize],
    w_start: usize,
    tw: usize,
    counts: &mut [u16; TILE_SIZE],
) {
    let m = active_plane_offsets.len();
    let wi0 = w_start & !7usize;
    if m == 0 {
        let b0 = wi0 * 64;
        let b1 = (tw * 64).min(TILE_SIZE);
        counts[b0..b1].fill(0);
        return;
    }

    let base_ptr = planes_data.as_ptr();
    let zero = _mm512_setzero_si512();
    let mut slice_u32 = std::mem::MaybeUninit::<[[u32; 16]; 16]>::uninit();
    let slice_ptr = slice_u32.as_mut_ptr() as *mut [u32; 16];

    let mut wi = wi0;
    while wi + 8 <= tw {
        let mut slices = [zero; 16];
        let mut depth = 0usize;
        let mut idx = 0usize;

        // 8-plane Harley-Seal CSA block: 7 FAs (14 vpternlogq!) + 1 ripple for 512 targets!
        while idx + 8 <= m {
            let p0 = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx) + wi) as *const __m512i,
            );
            let p1 = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx + 1) + wi) as *const __m512i,
            );
            let p2 = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx + 2) + wi) as *const __m512i,
            );
            let p3 = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx + 3) + wi) as *const __m512i,
            );
            let p4 = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx + 4) + wi) as *const __m512i,
            );
            let p5 = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx + 5) + wi) as *const __m512i,
            );
            let p6 = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx + 6) + wi) as *const __m512i,
            );
            let p7 = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx + 7) + wi) as *const __m512i,
            );

            let (b0, c1a) = csa_fa_512(slices[0], p0, p1);
            let (b0, c1b) = csa_fa_512(b0, p2, p3);
            let (b1, c2a) = csa_fa_512(slices[1], c1a, c1b);

            let (b0, c1c) = csa_fa_512(b0, p4, p5);
            let (b0, c1d) = csa_fa_512(b0, p6, p7);
            let (b1, c2b) = csa_fa_512(b1, c1c, c1d);

            let (b2, c3) = csa_fa_512(slices[2], c2a, c2b);
            slices[0] = b0;
            slices[1] = b1;
            slices[2] = b2;
            if depth < 3 {
                depth = 3;
            }
            if _mm512_test_epi64_mask(c3, c3) != 0 {
                ripple_add_512(&mut slices, 3, c3, &mut depth);
            }
            idx += 8;
        }

        // Remaining pairs via `csaAddTwoPlanes` (`bitSliced_addTwoPlanes_csa_exact`):
        while idx + 2 <= m {
            let x = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx) + wi) as *const __m512i,
            );
            let y = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx + 1) + wi) as *const __m512i,
            );
            let (b0, c1) = csa_fa_512(slices[0], x, y);
            slices[0] = b0;
            if depth < 1 {
                depth = 1;
            }
            if _mm512_test_epi64_mask(c1, c1) != 0 {
                ripple_add_512(&mut slices, 1, c1, &mut depth);
            }
            idx += 2;
        }

        // Final odd plane (`bitSliced_addPlane_exact`):
        if idx < m {
            let x = _mm512_loadu_si512(
                base_ptr.add(*active_plane_offsets.get_unchecked(idx) + wi) as *const __m512i,
            );
            if _mm512_test_epi64_mask(x, x) != 0 {
                ripple_add_512(&mut slices, 0, x, &mut depth);
            }
        }

        // Unpack `slices[0..depth]` -> 512 exact `u16` counts using 32-lane `_mm512_mask_add_epi16`!
        let dst_base = wi * 64;
        if depth == 0 {
            counts[dst_base..dst_base + 512].fill(0);
        } else {
            for d in 0..depth {
                _mm512_storeu_si512((*slice_ptr.add(d)).as_mut_ptr() as *mut __m512i, slices[d]);
            }
            let counts_ptr = counts.as_mut_ptr().add(dst_base);
            // Specialize common small depths (<= 6 covers 99% of molecular fingerprints, 0 loop overhead):
            if depth <= 6 {
                let w1 = _mm512_set1_epi16(2);
                let w2 = _mm512_set1_epi16(4);
                let w3 = _mm512_set1_epi16(8);
                let w4 = _mm512_set1_epi16(16);
                let w5 = _mm512_set1_epi16(32);
                for c in 0..16 {
                    let mut acc = _mm512_maskz_set1_epi16((*slice_ptr)[c], 1);
                    if depth > 1 {
                        acc = _mm512_mask_add_epi16(acc, (*slice_ptr.add(1))[c], acc, w1);
                    }
                    if depth > 2 {
                        acc = _mm512_mask_add_epi16(acc, (*slice_ptr.add(2))[c], acc, w2);
                    }
                    if depth > 3 {
                        acc = _mm512_mask_add_epi16(acc, (*slice_ptr.add(3))[c], acc, w3);
                    }
                    if depth > 4 {
                        acc = _mm512_mask_add_epi16(acc, (*slice_ptr.add(4))[c], acc, w4);
                    }
                    if depth > 5 {
                        acc = _mm512_mask_add_epi16(acc, (*slice_ptr.add(5))[c], acc, w5);
                    }
                    _mm512_storeu_si512(counts_ptr.add(c * 32) as *mut __m512i, acc);
                }
            } else {
                for c in 0..16 {
                    let mut acc = _mm512_maskz_set1_epi16((*slice_ptr)[c], 1);
                    for d in 1..depth {
                        let bit_val = (1u16 << d) as i16;
                        acc = _mm512_mask_add_epi16(
                            acc,
                            (*slice_ptr.add(d))[c],
                            acc,
                            _mm512_set1_epi16(bit_val),
                        );
                    }
                    _mm512_storeu_si512(counts_ptr.add(c * 32) as *mut __m512i, acc);
                }
            }
        }
        wi += 8;
    }
}

/// AVX2 256-bit Harley-Seal CSA fallback (4x `u64` = 256 targets/register).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn csa_tile_avx2(
    planes_data: &[u64],
    active_plane_offsets: &[usize],
    w_start: usize,
    tw: usize,
    counts: &mut [u16; TILE_SIZE],
) {
    let m = active_plane_offsets.len();
    let wi0 = w_start & !3usize;
    if m == 0 {
        let b0 = wi0 * 64;
        let b1 = (tw * 64).min(TILE_SIZE);
        counts[b0..b1].fill(0);
        return;
    }

    #[inline(always)]
    unsafe fn fa256(a: __m256i, b: __m256i, c: __m256i) -> (__m256i, __m256i) {
        let t = _mm256_xor_si256(a, b);
        let sum = _mm256_xor_si256(t, c);
        let carry = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(t, c));
        (sum, carry)
    }

    #[inline(always)]
    unsafe fn ripple256(
        slices: &mut [__m256i; 16],
        start: usize,
        mut carry: __m256i,
        depth: &mut usize,
    ) {
        let mut d = start;
        while d < 16 {
            let cur = slices[d];
            slices[d] = _mm256_xor_si256(cur, carry);
            carry = _mm256_and_si256(cur, carry);
            d += 1;
            if _mm256_testz_si256(carry, carry) != 0 {
                break;
            }
        }
        if d > *depth {
            *depth = d;
        }
    }

    let base_ptr = planes_data.as_ptr();
    let zero = _mm256_setzero_si256();
    let mut slice_u64 = [[0u64; 4]; 16];
    let mut wi = wi0;
    while wi + 4 <= tw {
        let mut slices = [zero; 16];
        let mut depth = 0usize;
        let mut idx = 0usize;

        while idx + 8 <= m {
            let p0 = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx] + wi) as *const __m256i);
            let p1 = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx + 1] + wi) as *const __m256i);
            let p2 = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx + 2] + wi) as *const __m256i);
            let p3 = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx + 3] + wi) as *const __m256i);
            let p4 = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx + 4] + wi) as *const __m256i);
            let p5 = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx + 5] + wi) as *const __m256i);
            let p6 = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx + 6] + wi) as *const __m256i);
            let p7 = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx + 7] + wi) as *const __m256i);

            let (b0, c1a) = fa256(slices[0], p0, p1);
            let (b0, c1b) = fa256(b0, p2, p3);
            let (b1, c2a) = fa256(slices[1], c1a, c1b);
            let (b0, c1c) = fa256(b0, p4, p5);
            let (b0, c1d) = fa256(b0, p6, p7);
            let (b1, c2b) = fa256(b1, c1c, c1d);
            let (b2, c3) = fa256(slices[2], c2a, c2b);
            slices[0] = b0;
            slices[1] = b1;
            slices[2] = b2;
            if depth < 3 {
                depth = 3;
            }
            if _mm256_testz_si256(c3, c3) == 0 {
                ripple256(&mut slices, 3, c3, &mut depth);
            }
            idx += 8;
        }
        while idx + 2 <= m {
            let x = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx] + wi) as *const __m256i);
            let y = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx + 1] + wi) as *const __m256i);
            let (b0, c1) = fa256(slices[0], x, y);
            slices[0] = b0;
            if depth < 1 {
                depth = 1;
            }
            if _mm256_testz_si256(c1, c1) == 0 {
                ripple256(&mut slices, 1, c1, &mut depth);
            }
            idx += 2;
        }
        if idx < m {
            let x = _mm256_loadu_si256(base_ptr.add(active_plane_offsets[idx] + wi) as *const __m256i);
            if _mm256_testz_si256(x, x) == 0 {
                ripple256(&mut slices, 0, x, &mut depth);
            }
        }

        let dst_base = wi * 64;
        if depth == 0 {
            counts[dst_base..dst_base + 256].fill(0);
        } else {
            for d in 0..depth {
                _mm256_storeu_si256(slice_u64[d].as_mut_ptr() as *mut __m256i, slices[d]);
            }
            for lane in 0..4 {
                let wbase = dst_base + lane * 64;
                for nib in 0..16 {
                    let sh = nib * 4;
                    let mut acc = 0u64;
                    for d in 0..depth {
                        acc |= super::LUT4[((slice_u64[d][lane] >> sh) & 15) as usize] << d;
                    }
                    let dst = wbase + sh;
                    counts[dst] = acc as u16;
                    counts[dst + 1] = (acc >> 16) as u16;
                    counts[dst + 2] = (acc >> 32) as u16;
                    counts[dst + 3] = (acc >> 48) as u16;
                }
            }
        }
        wi += 4;
    }
}

// ============================================================================
// 4. AVX-512 Exact IEEE-754 `vdivpd` Bulk Output Finalization
// ============================================================================

/// Exact RDKit `f64` Tanimoto finalization for a tile slice `local_start..t_len`:
/// `out[k] = (c as f64) / ((q_pop + b - c) as f64)`.
/// Requires `q_pop > 0` so `q_pop + b - c >= 1 > 0` always, making `0.0 / (q_pop + b) == +0.0`
/// bit-for-bit identical to `tanimoto_f64_from_counts` with zero branches!
#[inline]
pub fn finalize_bulk_tile_opt(
    counts: &[u16; TILE_SIZE],
    pops_u16: &[u16],
    q_pop: u32,
    local_start: usize,
    t_len: usize,
    out: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if t_len >= local_start + 8 && has_avx512_core() {
            // SAFETY: runtime-verified AVX-512F/BW/DQ/VL, `q_pop > 0`.
            unsafe {
                finalize_bulk_tile_avx512(counts, pops_u16, q_pop, local_start, t_len, out);
            }
            return;
        }
    }
    for local in local_start..t_len {
        let c = counts[local] as u32;
        let b = pops_u16[local] as u32;
        out[local - local_start] = tanimoto_f64_from_counts(q_pop, b, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn finalize_bulk_tile_avx512(
    counts: &[u16; TILE_SIZE],
    pops_u16: &[u16],
    q_pop: u32,
    local_start: usize,
    t_len: usize,
    out: &mut [f64],
) {
    let va = _mm256_set1_epi32(q_pop as i32);
    let c_ptr = counts.as_ptr();
    let b_ptr = pops_u16.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let mut local = local_start;

    while local + 8 <= t_len {
        let vc16 = _mm_loadu_si128(c_ptr.add(local) as *const __m128i);
        let vb16 = _mm_loadu_si128(b_ptr.add(local) as *const __m128i);
        let vc32 = _mm256_cvtepu16_epi32(vc16);
        let vb32 = _mm256_cvtepu16_epi32(vb16);
        let vu32 = _mm256_sub_epi32(_mm256_add_epi32(va, vb32), vc32);
        let vc_f64 = _mm512_cvtepi32_pd(vc32);
        let vu_f64 = _mm512_cvtepi32_pd(vu32);
        let vres = _mm512_div_pd(vc_f64, vu_f64);
        _mm512_storeu_pd(o_ptr.add(local - local_start), vres);
        local += 8;
    }
    while local < t_len {
        let c = *c_ptr.add(local) as u32;
        let b = *b_ptr.add(local) as u32;
        *o_ptr.add(local - local_start) = tanimoto_f64_from_counts(q_pop, b, c);
        local += 1;
    }
}

// ============================================================================
// 5. AVX-512 Vectorized Division-Free Top-K & Threshold Tile Filters
//    (`tanimoto_order_cross_mul_iff`, `minInter_iff`)
// ============================================================================

/// Collect all tile-local indices `local in 0..t_len` satisfying exact division-free
/// Top-K inequality `c * worst_ab >= worst_c * (a + b)` (when `worst_c > 0`, `a <= 32767`,
/// `max_pop <= 32767`) in 16-target AVX-512 chunks!
/// Returns true if handled via SIMD, writing surviving `(local_idx, c)` into `hits`.
#[inline]
pub fn filter_topk_tile_i32_opt(
    counts: &[u16; TILE_SIZE],
    pops_u16: &[u16],
    local_start: usize,
    t_len: usize,
    a: u32,
    worst_c: u32,
    worst_ab: u32,
    hits: &mut Vec<u16>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_core() {
            // SAFETY: runtime-verified AVX-512F/BW/DQ/VL; caller guarantees `a <= 32767 && max_pop <= 32767`
            // so `c * worst_ab <= 2 * 32767^2 < i32::MAX` (zero signed overflow!).
            unsafe {
                filter_topk_tile_i32_avx512(
                    counts,
                    pops_u16,
                    local_start,
                    t_len,
                    a,
                    worst_c,
                    worst_ab,
                    hits,
                );
            }
            return true;
        }
    }
    let _ = (counts, pops_u16, local_start, t_len, a, worst_c, worst_ab, hits);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn filter_topk_tile_i32_avx512(
    counts: &[u16; TILE_SIZE],
    pops_u16: &[u16],
    local_start: usize,
    t_len: usize,
    a: u32,
    worst_c: u32,
    worst_ab: u32,
    hits: &mut Vec<u16>,
) {
    hits.clear();
    let v_a = _mm512_set1_epi32(a as i32);
    let v_wc = _mm512_set1_epi32(worst_c as i32);
    let v_wab = _mm512_set1_epi32(worst_ab as i32);
    let c_ptr = counts.as_ptr();
    let b_ptr = pops_u16.as_ptr();
    let mut local = local_start;

    while local + 16 <= t_len {
        let vc = _mm512_cvtepu16_epi32(_mm256_loadu_si256(c_ptr.add(local) as *const __m256i));
        let vb = _mm512_cvtepu16_epi32(_mm256_loadu_si256(b_ptr.add(local) as *const __m256i));
        let lhs = _mm512_mullo_epi32(vc, v_wab);
        let rhs = _mm512_mullo_epi32(v_wc, _mm512_add_epi32(v_a, vb));
        let mut mask = _mm512_cmpge_epi32_mask(lhs, rhs);
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            hits.push((local + lane) as u16);
            mask &= mask - 1;
        }
        local += 16;
    }
    while local < t_len {
        let c = *c_ptr.add(local) as u64;
        let b = *b_ptr.add(local) as u64;
        if c * (worst_ab as u64) >= (worst_c as u64) * ((a as u64) + b) {
            hits.push(local as u16);
        }
        local += 1;
    }
}

/// Collect all tile-local indices with `counts[local] >= gate16` in 32-target AVX-512 chunks!
#[inline]
pub fn filter_gate_u16_opt(
    counts: &[u16; TILE_SIZE],
    t_len: usize,
    gate16: u16,
    hits: &mut Vec<u16>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_core() {
            // SAFETY: runtime-verified AVX-512F/BW/DQ/VL.
            unsafe {
                filter_gate_u16_avx512(counts, t_len, gate16, hits);
            }
            return true;
        }
    }
    let _ = (counts, t_len, gate16, hits);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn filter_gate_u16_avx512(
    counts: &[u16; TILE_SIZE],
    t_len: usize,
    gate16: u16,
    hits: &mut Vec<u16>,
) {
    hits.clear();
    let v_gate = _mm512_set1_epi16(gate16 as i16);
    let c_ptr = counts.as_ptr();
    let mut local = 0usize;
    while local + 32 <= t_len {
        let vc = _mm512_loadu_si512(c_ptr.add(local) as *const __m512i);
        let mut mask = _mm512_cmpge_epu16_mask(vc, v_gate);
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            hits.push((local + lane) as u16);
            mask &= mask - 1;
        }
        local += 32;
    }
    while local < t_len {
        if *c_ptr.add(local) >= gate16 {
            hits.push(local as u16);
        }
        local += 1;
    }
}
