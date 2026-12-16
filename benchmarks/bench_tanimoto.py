#!/usr/bin/env python3
"""
Rigorous, apples-to-apples Tanimoto similarity benchmark suite comparing RDKit
against Lean-4-verified Rust+Python implementations in `approx_mces`.

Design principles (audit-ready):
  - Deterministic, seeded datasets:
      1. Real molecules from `benchmarks/ground_truth.json` (255 unique mols,
         Morgan r=2 / ECFP4, 2048-bit and 1024-bit).
      2. Realistic ChEMBL-like synthetic sparse chemical libraries (N=1k..100k)
         calibrated directly from the empirical ECFP4 Zipf bit-frequency
         distribution, popcount distribution, and shuffled SAR analog clusters.
  - Honest, strongest idiomatic RDKit baselines:
      * Pairwise: `DataStructs.TanimotoSimilarity`
      * Bulk 1-to-N: `DataStructs.BulkTanimotoSimilarity`
      * All-pairs N-to-N: upper-triangle `BulkTanimotoSimilarity(fps[i], fps[i+1:])`
        (half the work of a full matrix; full matrix also recorded for N<=2k)
      * Threshold 1-to-N & all-pairs: `BulkTanimotoSimilarity` + list-comp filter
        (verified faster than `np.asarray` + `np.flatnonzero`)
      * Top-K 1-to-N: `BulkTanimotoSimilarity` + `np.argpartition`
        (verified 1.2x-2.4x faster than `heapq.nlargest`; `heapq` also logged)
  - Clear separation of:
      * One-time ingest (`pack_fingerprints`) and index build (`TanimotoIndex`) time
        plus break-even query counts
      * Pure algorithmic speedup (`backend="algo"`, 1 thread) vs RDKit & vs `naive`
      * Hardware/SIMD-optimized speedup (`backend="opt"`, 1 thread)
      * Multi-threaded speedup (`backend="opt"`, threads=0 / all logical cores)
      * Query-only vs end-to-end (build+query, pack+build+query) for one-shot joins
  - Built-in exactness verification against RDKit on every benchmarked workload.

Usage:
  .venv/bin/python -u benchmarks/bench_tanimoto.py --mode rdkit-only --out benchmarks/tanimoto_baseline_rdkit.json
  .venv/bin/python -u benchmarks/bench_tanimoto.py --mode algo --out benchmarks/tanimoto_results_algo.json
  .venv/bin/python -u benchmarks/bench_tanimoto.py --mode full --out benchmarks/tanimoto_results_full.json
"""

from __future__ import annotations

import argparse
import gc
import heapq
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rdkit import Chem, DataStructs, RDLogger, __version__ as RDKIT_VERSION
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

DEFAULT_GT = Path(__file__).resolve().parent / "ground_truth.json"
SEED = 2026


def bench_median(
    fn: Callable[[], Any],
    *,
    repeats: int = 5,
    warmup: int = 1,
    min_total_s: float = 0.05,
) -> tuple[float, float, list[float], Any]:
    """Run warmup + timed repeats, returning (median_s, min_s, all_s, last_result).

    If a single call is very fast, automatically batches multiple inner iterations
    per repeat so timer jitter does not distort microsecond timings.
    """
    res = None
    for _ in range(warmup):
        res = fn()

    # Probe one call to choose inner batch count
    t0 = time.perf_counter()
    res = fn()
    dt_probe = time.perf_counter() - t0
    if dt_probe <= 0.0:
        inner = 100
    elif dt_probe * repeats < min_total_s:
        inner = max(1, min(1000, int(min_total_s / max(dt_probe * repeats, 1e-9))))
    else:
        inner = 1

    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(inner):
            res = fn()
        times.append((time.perf_counter() - t0) / inner)

    return statistics.median(times), min(times), times, res


def get_system_metadata() -> dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    cpu_flags: list[str] = []
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if line.startswith("Model name:"):
                cpu_model = line.split(":", 1)[1].strip()
            elif line.startswith("Flags:"):
                all_flags = line.split(":", 1)[1].split()
                interesting = {
                    "popcnt", "bmi1", "bmi2", "avx2", "avx512f", "avx512dq",
                    "avx512bw", "avx512vl", "avx512_vnni", "avx512_bitalg",
                    "avx512_vpopcntdq", "avx512_vp2intersect",
                }
                cpu_flags = sorted(f for f in all_flags if f in interesting)
    except Exception:
        pass
    return {
        "python_version": platform.python_version(),
        "rdkit_version": RDKIT_VERSION,
        "numpy_version": np.__version__,
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "cpu_flags": cpu_flags,
        "platform": platform.platform(),
        "seed": SEED,
        "loadavg_start": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
    }


def load_real_molecules(gt_path: Path) -> tuple[list[str], list[Chem.Mol]]:
    gt = json.loads(gt_path.read_text())
    smiles = sorted({p["canon_s1"] for p in gt["pairs"]} | {p["canon_s2"] for p in gt["pairs"]})
    mols = []
    valid_smiles = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            mols.append(m)
            valid_smiles.append(s)
    return valid_smiles, mols


def pack_rdkit_fps_u64(fps: list[DataStructs.ExplicitBitVect], nbits: int) -> np.ndarray:
    """Reference zero-copy little-endian uint64 packer via BitVectToBinaryText."""
    nwords = (nbits + 63) // 64
    raw = b"".join(map(DataStructs.BitVectToBinaryText, fps))
    if nbits % 64 == 0:
        return np.ascontiguousarray(np.frombuffer(raw, dtype="<u8").reshape(len(fps), nwords))
    nbytes = (nbits + 7) // 8
    arr_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(len(fps), nbytes)
    padded = np.zeros((len(fps), nwords * 8), dtype=np.uint8)
    padded[:, :nbytes] = arr_u8
    return np.ascontiguousarray(padded.view("<u8"))


def build_realistic_dataset(
    n: int,
    nbits: int,
    real_fps: list[DataStructs.ExplicitBitVect],
    *,
    seed: int,
) -> tuple[list[DataStructs.ExplicitBitVect], np.ndarray, dict[str, Any]]:
    """Build a deterministic, shuffled realistic sparse chemical fingerprint dataset.

    70% diverse compounds drawn from the empirical ECFP4 Zipf bit-frequency &
    popcount distribution of `real_fps`; 30% SAR analog clusters (2..20 bit flips
    from diverse scaffold seeds), then uniformly shuffled so every prefix/slice
    preserves realistic similarity distributions and hit rates.
    """
    rng = np.random.default_rng(seed)
    n_real = len(real_fps)
    bit_freq = np.zeros(nbits, dtype=np.float64)
    popcounts = np.empty(n_real, dtype=np.int32)
    for i, fp in enumerate(real_fps):
        on = list(fp.GetOnBits())
        popcounts[i] = len(on)
        bit_freq[on] += 1.0

    probs = (bit_freq + 0.15) / (n_real + 0.30)
    probs /= probs.sum()
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0

    target_pops = rng.choice(popcounts, size=n, replace=True)
    n_diverse = int(n * 0.70)
    max_k = int(target_pops.max()) + 12
    byte_buf = np.zeros((n, nbits // 8), dtype=np.uint8)

    batch = 5000
    for start in range(0, n_diverse, batch):
        end = min(start + batch, n_diverse)
        bs = end - start
        ks = target_pops[start:end]
        bits = np.searchsorted(cdf, rng.random((bs, max_k)))
        np.clip(bits, 0, nbits - 1, out=bits)
        for j in range(bs):
            k = int(ks[j])
            sel = bits[j, : min(max_k, int(k * 1.12) + 2)]
            byte_buf[start + j, sel >> 3] |= (1 << (sel & 7)).astype(np.uint8)

    n_centers = max(10, min(n_diverse, max(1, n // 40)))
    centers = rng.choice(n_diverse, size=n_centers, replace=False)
    for idx in range(n_diverse, n):
        parent = int(centers[rng.integers(0, n_centers)])
        row = byte_buf[parent].copy()
        n_mut = int(rng.integers(2, 22))
        mut_bits = np.searchsorted(cdf, rng.random(n_mut))
        np.clip(mut_bits, 0, nbits - 1, out=mut_bits)
        for b in mut_bits:
            row[b >> 3] ^= np.uint8(1 << (b & 7))
        byte_buf[idx] = row

    # Uniformly shuffle so every prefix / query sample is statistically homogeneous
    perm = rng.permutation(n)
    byte_buf = np.ascontiguousarray(byte_buf[perm])

    fps = [DataStructs.CreateFromBinaryText(byte_buf[i].tobytes()) for i in range(n)]
    u64 = np.ascontiguousarray(byte_buf.view("<u8"))

    pops_actual = np.unpackbits(byte_buf, axis=1).sum(axis=1)
    stats = {
        "n": n,
        "nbits": nbits,
        "popcount_min": int(pops_actual.min()),
        "popcount_median": float(np.median(pops_actual)),
        "popcount_mean": float(pops_actual.mean()),
        "popcount_max": int(pops_actual.max()),
        "density_pct": float(pops_actual.mean() / nbits * 100.0),
    }
    return fps, u64, stats


# ---------------------------------------------------------------------------
# Verification helpers (zero tolerance for wrong results)
# ---------------------------------------------------------------------------

def verify_array_exact(
    got: np.ndarray,
    ref: np.ndarray,
    label: str,
    *,
    atol: float = 1e-15,
) -> dict[str, Any]:
    got_f = np.asarray(got, dtype=np.float64)
    ref_f = np.asarray(ref, dtype=np.float64)
    if got_f.shape != ref_f.shape:
        raise AssertionError(f"[{label}] shape mismatch: got {got_f.shape} vs ref {ref_f.shape}")
    diff = np.abs(got_f - ref_f)
    max_err = float(diff.max()) if diff.size else 0.0
    n_exact = int((got_f == ref_f).sum())
    if max_err > atol or not np.all(np.isfinite(got_f)):
        raise AssertionError(f"[{label}] exactness FAILED: max_abs_err={max_err} > {atol}")
    return {
        "ok": True,
        "max_abs_err": max_err,
        "bit_exact": bool(n_exact == diff.size),
        "n_elements": int(diff.size),
    }


def verify_threshold_results(
    got_per_q: list[tuple[np.ndarray, np.ndarray]],
    ref_per_q: list[list[tuple[int, float]]],
    label: str,
    *,
    atol: float = 1e-15,
) -> dict[str, Any]:
    assert len(got_per_q) == len(ref_per_q), f"[{label}] query count mismatch"
    max_err = 0.0
    total_hits = 0
    for qi, ((g_idx, g_sc), ref_hits) in enumerate(zip(got_per_q, ref_per_q)):
        g_map = {int(i): float(s) for i, s in zip(g_idx, g_sc)}
        r_map = {int(i): float(s) for i, s in ref_hits}
        if len(g_map) != len(g_idx):
            raise AssertionError(f"[{label}] q={qi} returned duplicate indices!")
        if set(g_map.keys()) != set(r_map.keys()):
            missing = set(r_map.keys()) - set(g_map.keys())
            extra = set(g_map.keys()) - set(r_map.keys())
            raise AssertionError(
                f"[{label}] q={qi} hit set mismatch: missing={list(missing)[:5]}, extra={list(extra)[:5]}"
            )
        for idx, rs in r_map.items():
            err = abs(g_map[idx] - rs)
            if err > max_err:
                max_err = err
            if err > atol:
                raise AssertionError(f"[{label}] q={qi} idx={idx} score mismatch: {g_map[idx]} vs {rs}")
        total_hits += len(r_map)
    return {"ok": True, "max_abs_err": max_err, "total_hits": total_hits}


def verify_all_pairs_threshold(
    got_rows: np.ndarray,
    got_cols: np.ndarray,
    got_scores: np.ndarray,
    ref_pairs: dict[tuple[int, int], float],
    label: str,
    *,
    atol: float = 1e-15,
) -> dict[str, Any]:
    got_map: dict[tuple[int, int], float] = {}
    for r, c, s in zip(got_rows, got_cols, got_scores):
        ri, ci = int(r), int(c)
        key = (ri, ci) if ri < ci else (ci, ri)
        if key in got_map:
            raise AssertionError(f"[{label}] duplicate pair {key}")
        got_map[key] = float(s)
    if set(got_map.keys()) != set(ref_pairs.keys()):
        missing = set(ref_pairs.keys()) - set(got_map.keys())
        extra = set(got_map.keys()) - set(ref_pairs.keys())
        raise AssertionError(
            f"[{label}] all-pairs hit set mismatch: missing={len(missing)} ({list(missing)[:5]}), "
            f"extra={len(extra)} ({list(extra)[:5]})"
        )
    max_err = 0.0
    for k, rs in ref_pairs.items():
        err = abs(got_map[k] - rs)
        if err > max_err:
            max_err = err
        if err > atol:
            raise AssertionError(f"[{label}] pair {k} score mismatch: {got_map[k]} vs {rs}")
    return {"ok": True, "max_abs_err": max_err, "n_hits": len(ref_pairs)}


def verify_topk_results(
    got_per_q: list[tuple[np.ndarray, np.ndarray]],
    ref_sims_per_q: list[np.ndarray],
    k: int,
    label: str,
    *,
    atol: float = 1e-15,
) -> dict[str, Any]:
    """Tie-aware exact Top-K verifier:
    1. Every returned index is valid & unique.
    2. Every returned score matches `ref_sims[idx]` within `atol`.
    3. Scores are non-increasing and match the sorted true Top-K scores within `atol`.
    """
    max_err = 0.0
    for qi, ((g_idx, g_sc), ref_sims) in enumerate(zip(got_per_q, ref_sims_per_q)):
        g_idx_l = [int(i) for i in g_idx]
        g_sc_a = np.asarray(g_sc, dtype=np.float64)
        eff_k = min(k, len(ref_sims))
        if len(g_idx_l) != eff_k:
            raise AssertionError(f"[{label}] q={qi} expected {eff_k} results, got {len(g_idx_l)}")
        if len(set(g_idx_l)) != eff_k:
            raise AssertionError(f"[{label}] q={qi} duplicate indices in top-k")
        # Check non-increasing order
        if eff_k > 1 and np.any(np.diff(g_sc_a) > atol):
            raise AssertionError(f"[{label}] q={qi} scores not sorted descending")
        # Check each returned index's true score
        true_at_idx = ref_sims[g_idx_l]
        err_idx = float(np.max(np.abs(g_sc_a - true_at_idx))) if eff_k else 0.0
        # Check sorted score vector equals true top-k sorted scores (tie-safe)
        ref_topk_scores = np.sort(ref_sims)[-eff_k:][::-1]
        err_top = float(np.max(np.abs(g_sc_a - ref_topk_scores))) if eff_k else 0.0
        max_err = max(max_err, err_idx, err_top)
        if err_idx > atol or err_top > atol:
            raise AssertionError(
                f"[{label}] q={qi} top-k mismatch: err_idx={err_idx}, err_top={err_top}\n"
                f"  got={g_sc_a[:5]} vs ref={ref_topk_scores[:5]}"
            )
    return {"ok": True, "max_abs_err": max_err, "n_queries": len(got_per_q)}


# ---------------------------------------------------------------------------
# Benchmark suite runner
# ---------------------------------------------------------------------------

def run_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    meta = get_system_metadata()
    mode = args.mode
    gt_path = Path(args.gt)

    print("=== Tanimoto Benchmark Suite ===")
    print(
        f"Mode: {mode} | Python {meta['python_version']} | RDKit {meta['rdkit_version']} "
        f"| NumPy {meta['numpy_version']}"
    )
    print(f"CPU: {meta['cpu_model']} ({meta['cpu_count']} logical) | ISA: {', '.join(meta['cpu_flags'])}")

    am = None
    if mode != "rdkit-only":
        import approx_mces as _am
        am = _am
        required = [
            "pack_fingerprints",
            "tanimoto_similarity",
            "bulk_tanimoto",
            "all_pairs_tanimoto",
            "TanimotoIndex",
        ]
        missing = [name for name in required if not hasattr(am, name)]
        if missing:
            raise RuntimeError(f"approx_mces is missing expected Tanimoto API symbols: {missing}")

    # Decide which backend/thread configurations to run
    if mode == "rdkit-only":
        configs: list[tuple[str, str, int]] = []
    elif mode == "algo":
        configs = [
            ("naive_1t", "naive", 1),
            ("algo_1t", "algo", 1),
        ]
    elif mode == "full":
        configs = [
            ("naive_1t", "naive", 1),
            ("algo_1t", "algo", 1),
            ("opt_1t", "opt", 1),
            ("opt_mt", "opt", 0),
        ]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Load real molecules from benchmarks/ground_truth.json
    smiles_real, mols_real = load_real_molecules(gt_path)
    mgen2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mgen1024 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    real_fps_2048 = [mgen2048.GetFingerprint(m) for m in mols_real]
    real_fps_1024 = [mgen1024.GetFingerprint(m) for m in mols_real]
    real_u64_2048 = pack_rdkit_fps_u64(real_fps_2048, 2048)
    real_u64_1024 = pack_rdkit_fps_u64(real_fps_1024, 1024)

    # Build synthetic realistic datasets
    dataset_specs = [
        (2048, 1_000),
        (2048, 2_000),
        (2048, 5_000),
        (2048, 10_000),
        (2048, 50_000),
        (2048, 100_000),
        (1024, 1_000),
        (1024, 10_000),
        (1024, 100_000),
    ]
    if args.quick:
        dataset_specs = [
            (2048, 1_000),
            (2048, 2_000),
            (2048, 10_000),
            (1024, 10_000),
        ]

    datasets: dict[tuple[int, int], tuple[list, np.ndarray, dict]] = {}
    dataset_stats: dict[str, dict] = {}
    print("\n--- Generating deterministic realistic datasets ---")
    for nbits, n in dataset_specs:
        rfps = real_fps_2048 if nbits == 2048 else real_fps_1024
        t0 = time.perf_counter()
        fps, u64, st = build_realistic_dataset(n, nbits, rfps, seed=SEED + nbits * 1000 + n)
        datasets[(nbits, n)] = (fps, u64, st)
        dataset_stats[f"{nbits}b_N{n}"] = st
        print(
            f"  ({nbits}b, N={n:7d}): popcount mean={st['popcount_mean']:.1f} "
            f"(med={st['popcount_median']:.0f}, density={st['density_pct']:.2f}%) in {time.perf_counter()-t0:.2f}s"
        )

    results: dict[str, Any] = {
        "meta": meta,
        "mode": mode,
        "configs": [{"label": lbl, "backend": b, "threads": t} for lbl, b, t in configs],
        "datasets": dataset_stats,
        "preprocessing": {},
        "pairwise": {},
        "bulk_1_to_n": {},
        "all_pairs_matrix": {},
        "threshold_1_to_n": {},
        "all_pairs_threshold": {},
        "topk_1_to_n": {},
        "end_to_end_real_255": {},
    }

    # Pre-build TanimotoIndex objects once per dataset (and time pack + build cleanly!)
    indices: dict[tuple[int, int], Any] = {}
    real_index_2048 = None
    if am is not None:
        print("\n--- 0. Preprocessing: Pack (RDKit BV -> u64) & TanimotoIndex Build ---")
        # Real 255
        med_pack_r, _, _, packed_r = bench_median(lambda: am.pack_fingerprints(real_fps_2048), repeats=5)
        assert np.array_equal(packed_r, real_u64_2048), "pack_fingerprints mismatch on real 255"
        med_idx_r, _, _, real_index_2048 = bench_median(lambda: am.TanimotoIndex(real_u64_2048), repeats=5)
        results["preprocessing"]["real_255_2048b"] = {
            "pack_ms": med_pack_r * 1000.0,
            "index_build_ms": med_idx_r * 1000.0,
            "pack_us_per_fp": med_pack_r / len(real_fps_2048) * 1e6,
            "index_build_us_per_fp": med_idx_r / len(real_fps_2048) * 1e6,
        }
        print(
            f"  real 255 (2048b): pack={med_pack_r*1000:.3f} ms, index_build={med_idx_r*1000:.3f} ms"
        )
        for nbits, n in dataset_specs:
            fps, u64, _ = datasets[(nbits, n)]
            reps = 3 if n >= 50_000 else 5
            med_pack, _, _, packed = bench_median(lambda: am.pack_fingerprints(fps), repeats=reps)
            assert np.array_equal(packed, u64), f"pack_fingerprints mismatch on ({nbits}b, N={n})"
            med_idx, _, _, idx_obj = bench_median(lambda: am.TanimotoIndex(u64), repeats=reps)
            indices[(nbits, n)] = idx_obj
            results["preprocessing"][f"{nbits}b_N{n}"] = {
                "pack_ms": med_pack * 1000.0,
                "index_build_ms": med_idx * 1000.0,
                "pack_us_per_fp": med_pack / n * 1e6,
                "index_build_us_per_fp": med_idx / n * 1e6,
            }
            print(
                f"  ({nbits}b, N={n:7d}): pack={med_pack*1000:7.2f} ms ({med_pack/n*1e6:.2f} us/fp) | "
                f"index_build={med_idx*1000:6.2f} ms ({med_idx/n*1e6:.2f} us/fp)"
            )

    # ------------------------------------------------------------------
    # 1. Pairwise Tanimoto (10,000 pairs)
    # ------------------------------------------------------------------
    print("\n--- 1. Pairwise Tanimoto (10,000 pairs) ---")
    for nbits in [2048, 1024]:
        fps, u64, _ = datasets[(nbits, 10_000)]
        pairs = [(i, (i * 997 + 13) % 10_000) for i in range(10_000)]
        lhs_u64 = np.ascontiguousarray(u64[[i for i, _ in pairs]])
        rhs_u64 = np.ascontiguousarray(u64[[j for _, j in pairs]])
        med_rd, min_rd, _, ref_pw = bench_median(
            lambda: [DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i, j in pairs],
            repeats=5,
        )
        ref_pw_arr = np.asarray(ref_pw, dtype=np.float64)
        entry: dict[str, Any] = {
            "n_pairs": len(pairs),
            "rdkit_ms": med_rd * 1000.0,
            "rdkit_ns_per_pair": med_rd / len(pairs) * 1e9,
            "backends": {},
        }
        print(f"  {nbits}b RDKit pairwise (10k): {med_rd*1000:.3f} ms ({med_rd/len(pairs)*1e9:.1f} ns/pair)")
        if am is not None:
            med_am, _, _, got_pw = bench_median(
                lambda: [am.tanimoto_similarity(u64[i], u64[j]) for i, j in pairs],
                repeats=5,
            )
            ver = verify_array_exact(np.asarray(got_pw), ref_pw_arr, f"pairwise_pyloop_{nbits}b")
            entry["approx_mces_pyloop_ms"] = med_am * 1000.0
            entry["approx_mces_pyloop_ns_per_pair"] = med_am / len(pairs) * 1e9
            entry["speedup_pyloop_vs_rdkit"] = med_rd / med_am
            entry["verified_pyloop"] = ver
            print(
                f"  {nbits}b approx_mces py-loop: {med_am*1000:.3f} ms ({med_am/len(pairs)*1e9:.1f} ns/pair, "
                f"{med_rd/med_am:.2f}x vs RDKit)"
            )
            if hasattr(am, "tanimoto_pairwise_batch"):
                out_pw = np.empty(len(pairs), dtype=np.float64)
                for lbl, backend, threads in configs:
                    med_b, _, _, got_b = bench_median(
                        lambda: am.tanimoto_pairwise_batch(lhs_u64, rhs_u64, backend=backend, threads=threads),
                        repeats=7,
                    )
                    ver_b = verify_array_exact(got_b, ref_pw_arr, f"pairwise_batch_{nbits}b_{lbl}")
                    med_bo, _, _, got_bo = bench_median(
                        lambda: am.tanimoto_pairwise_batch(
                            lhs_u64, rhs_u64, backend=backend, threads=threads, out=out_pw
                        ),
                        repeats=7,
                    )
                    ver_bo = verify_array_exact(got_bo, ref_pw_arr, f"pairwise_batch_out_{nbits}b_{lbl}")
                    entry["backends"][lbl] = {
                        "batch_ms": med_b * 1000.0,
                        "batch_ns_per_pair": med_b / len(pairs) * 1e9,
                        "batch_speedup_vs_rdkit": med_rd / med_b,
                        "batch_out_ms": med_bo * 1000.0,
                        "batch_out_ns_per_pair": med_bo / len(pairs) * 1e9,
                        "batch_out_speedup_vs_rdkit": med_rd / med_bo,
                        "verified": ver_b,
                        "verified_out": ver_bo,
                    }
                    print(
                        f"    {lbl:10s} batch: fresh={med_b*1000:6.4f} ms ({med_b/len(pairs)*1e9:5.2f} ns/pair, "
                        f"{med_rd/med_b:6.1f}x) | out={med_bo*1000:6.4f} ms ({med_bo/len(pairs)*1e9:5.2f} ns/pair, "
                        f"{med_rd/med_bo:6.1f}x)"
                    )
        results["pairwise"][f"{nbits}b"] = entry

    # ------------------------------------------------------------------
    # 2. Bulk 1-to-N Tanimoto
    # ------------------------------------------------------------------
    print("\n--- 2. Bulk 1-to-N Tanimoto ---")
    bulk_cases = [(nbits, n) for nbits, n in dataset_specs if n in (1_000, 10_000, 50_000, 100_000)]
    for nbits, n in bulk_cases:
        fps, u64, _ = datasets[(nbits, n)]
        n_q = 20 if n <= 10_000 else 10
        q_fps = fps[:n_q]
        q_u64 = u64[:n_q]
        reps = 7 if n <= 10_000 else 5

        med_rd, _, _, ref_bulk_list = bench_median(
            lambda: [DataStructs.BulkTanimotoSimilarity(q, fps) for q in q_fps],
            repeats=reps,
        )
        med_rd_q = med_rd / n_q
        ref_bulk = [np.asarray(r, dtype=np.float64) for r in ref_bulk_list]
        key = f"{nbits}b_N{n}"
        entry = {
            "n": n,
            "nbits": nbits,
            "n_queries": n_q,
            "rdkit_ms_per_query": med_rd_q * 1000.0,
            "rdkit_ns_per_fp": med_rd_q / n * 1e9,
            "backends": {},
        }
        print(
            f"  {key:13s} | RDKit: {med_rd_q*1000:7.3f} ms/q ({med_rd_q/n*1e9:5.1f} ns/fp)"
        )

        if am is not None:
            idx_obj = indices[(nbits, n)]
            out_bulk = np.empty(n, dtype=np.float64)
            for lbl, backend, threads in configs:
                # Direct bulk_tanimoto on raw u64 buffer (fresh alloc)
                med_raw, _, _, got_raw = bench_median(
                    lambda: [am.bulk_tanimoto(q_u64[i], u64, backend=backend, threads=threads) for i in range(n_q)],
                    repeats=reps,
                )
                med_raw_q = med_raw / n_q
                ver_raw = verify_array_exact(
                    np.stack(got_raw), np.stack(ref_bulk), f"bulk_raw_{key}_{lbl}"
                )
                # Indexed bulk_similarity (fresh alloc)
                med_idx, _, _, got_idx = bench_median(
                    lambda: [idx_obj.bulk_similarity(q_u64[i], backend=backend, threads=threads) for i in range(n_q)],
                    repeats=reps,
                )
                med_idx_q = med_idx / n_q
                ver_idx = verify_array_exact(
                    np.stack(got_idx), np.stack(ref_bulk), f"bulk_idx_{key}_{lbl}"
                )
                # Indexed bulk_similarity with pre-allocated reusable `out=` buffer
                def _run_idx_out():
                    last = None
                    for i in range(n_q):
                        last = idx_obj.bulk_similarity(q_u64[i], backend=backend, threads=threads, out=out_bulk)
                    return last
                med_idx_o, _, _, got_idx_o = bench_median(_run_idx_out, repeats=reps)
                med_idx_oq = med_idx_o / n_q
                ver_idx_o = verify_array_exact(got_idx_o, ref_bulk[-1], f"bulk_idx_out_{key}_{lbl}")
                entry["backends"][lbl] = {
                    "raw_ms_per_query": med_raw_q * 1000.0,
                    "raw_ns_per_fp": med_raw_q / n * 1e9,
                    "raw_speedup_vs_rdkit": med_rd_q / med_raw_q,
                    "idx_ms_per_query": med_idx_q * 1000.0,
                    "idx_ns_per_fp": med_idx_q / n * 1e9,
                    "idx_speedup_vs_rdkit": med_rd_q / med_idx_q,
                    "idx_out_ms_per_query": med_idx_oq * 1000.0,
                    "idx_out_ns_per_fp": med_idx_oq / n * 1e9,
                    "idx_out_speedup_vs_rdkit": med_rd_q / med_idx_oq,
                    "verified_raw": ver_raw,
                    "verified_idx": ver_idx,
                    "verified_idx_out": ver_idx_o,
                }
                print(
                    f"    {lbl:10s}: raw={med_raw_q*1000:7.4f} ms ({med_rd_q/med_raw_q:6.1f}x) | "
                    f"idx={med_idx_q*1000:7.4f} ms ({med_rd_q/med_idx_q:6.1f}x) | "
                    f"idx(out=)={med_idx_oq*1000:7.4f} ms ({med_rd_q/med_idx_oq:6.1f}x)"
                )
        results["bulk_1_to_n"][key] = entry

    # ------------------------------------------------------------------
    # 3. All-Pairs N-to-N Similarity Matrix
    # ------------------------------------------------------------------
    print("\n--- 3. All-Pairs N-to-N Similarity Matrix ---")
    ap_cases: list[tuple[str, int, list, np.ndarray, Any]] = [
        ("real_255_2048b", 2048, real_fps_2048, real_u64_2048, real_index_2048),
    ]
    for nbits, n in [(2048, 1_000), (2048, 2_000), (2048, 5_000), (1024, 1_000)]:
        if (nbits, n) in datasets:
            fps, u64, _ = datasets[(nbits, n)]
            ap_cases.append((f"{nbits}b_N{n}", nbits, fps, u64, indices.get((nbits, n))))

    for name, nbits, fps, u64, idx_obj in ap_cases:
        n = len(fps)
        npairs = n * (n - 1) // 2
        reps = 2 if n >= 5_000 else (5 if n >= 1_000 else 10)
        med_ut, _, _, ref_ut = bench_median(
            lambda: [DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]) for i in range(n)],
            repeats=reps,
        )
        med_full = None
        if n <= 2_000:
            med_full, _, _, _ = bench_median(
                lambda: [DataStructs.BulkTanimotoSimilarity(fps[i], fps) for i in range(n)],
                repeats=reps,
            )

        # Build reference upper-tri 1D array and symmetric matrix for verification, then drop boxed list
        ref_ut_flat = np.concatenate([np.asarray(row, dtype=np.float64) for row in ref_ut if len(row)]) if npairs else np.empty(0, dtype=np.float64)
        ref_mat = None
        if n <= 2_000:
            ref_mat = np.zeros((n, n), dtype=np.float64)
            for i in range(n):
                ref_mat[i, i] = DataStructs.TanimotoSimilarity(fps[i], fps[i])
                if i + 1 < n:
                    row = np.asarray(ref_ut[i], dtype=np.float64)
                    ref_mat[i, i + 1 :] = row
                    ref_mat[i + 1 :, i] = row
        del ref_ut
        gc.collect()

        entry = {
            "n": n,
            "nbits": nbits,
            "n_upper_pairs": npairs,
            "rdkit_upper_tri_ms": med_ut * 1000.0,
            "rdkit_upper_ns_per_pair": med_ut / npairs * 1e9,
            "rdkit_full_mat_ms": med_full * 1000.0 if med_full is not None else None,
            "backends": {},
        }
        full_str = f" | full={med_full*1000:.2f} ms" if med_full is not None else ""
        print(
            f"  {name:15s} | RDKit upper-tri: {med_ut*1000:8.2f} ms ({med_ut/npairs*1e9:5.1f} ns/pair){full_str}"
        )

        if am is not None:
            out_ut = np.empty(npairs, dtype=np.float64)
            out_full = np.empty((n, n), dtype=np.float64) if n <= 2_000 else None
            for lbl, backend, threads in configs:
                def _verify_ap(mat: np.ndarray, tag: str) -> dict[str, Any]:
                    if ref_mat is not None:
                        return verify_array_exact(mat, ref_mat, tag)
                    sample_rows = np.linspace(0, n - 1, 20, dtype=int)
                    max_err = 0.0
                    for r in sample_rows:
                        r = int(r)
                        ref_r = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[r], fps), dtype=np.float64)
                        v = verify_array_exact(mat[r], ref_r, f"{tag}_row{r}")
                        max_err = max(max_err, v["max_abs_err"])
                    return {"ok": True, "max_abs_err": max_err, "sampled_rows": len(sample_rows)}

                # 1) Apples-to-apples upper triangle (1D condensed vector matching RDKit upper-tri)
                med_raw_ut, _, _, got_raw_ut = bench_median(
                    lambda: am.all_pairs_tanimoto(u64, upper_triangle=True, backend=backend, threads=threads),
                    repeats=reps,
                )
                ver_raw_ut = verify_array_exact(got_raw_ut, ref_ut_flat, f"all_pairs_raw_ut_{name}_{lbl}")
                del got_raw_ut
                med_raw_uto, _, _, got_raw_uto = bench_median(
                    lambda: am.all_pairs_tanimoto(
                        u64, upper_triangle=True, backend=backend, threads=threads, out=out_ut
                    ),
                    repeats=reps,
                )
                ver_raw_uto = verify_array_exact(got_raw_uto, ref_ut_flat, f"all_pairs_raw_ut_out_{name}_{lbl}")
                del got_raw_uto

                b_entry: dict[str, Any] = {
                    "raw_ut_ms": med_raw_ut * 1000.0,
                    "raw_ut_ns_per_pair": med_raw_ut / npairs * 1e9,
                    "raw_ut_speedup_vs_rdkit_upper_tri": med_ut / med_raw_ut,
                    "raw_ut_out_ms": med_raw_uto * 1000.0,
                    "raw_ut_out_ns_per_pair": med_raw_uto / npairs * 1e9,
                    "raw_ut_out_speedup_vs_rdkit_upper_tri": med_ut / med_raw_uto,
                    "verified_raw_ut": ver_raw_ut,
                    "verified_raw_ut_out": ver_raw_uto,
                }

                # 2) Full symmetric N x N matrix (for N <= 2000 where RDKit full matrix is also measured)
                if out_full is not None:
                    med_am, _, _, got_mat = bench_median(
                        lambda: am.all_pairs_tanimoto(u64, upper_triangle=False, backend=backend, threads=threads),
                        repeats=reps,
                    )
                    ver_raw = _verify_ap(got_mat, f"all_pairs_raw_full_{name}_{lbl}")
                    del got_mat
                    med_amo, _, _, got_mato = bench_median(
                        lambda: am.all_pairs_tanimoto(
                            u64, upper_triangle=False, backend=backend, threads=threads, out=out_full
                        ),
                        repeats=reps,
                    )
                    ver_rawo = _verify_ap(got_mato, f"all_pairs_raw_full_out_{name}_{lbl}")
                    del got_mato
                    b_entry.update({
                        "ms": med_am * 1000.0,
                        "out_ms": med_amo * 1000.0,
                        "ns_per_upper_pair": med_am / npairs * 1e9,
                        "speedup_vs_rdkit_upper_tri": med_ut / med_am,
                        "out_speedup_vs_rdkit_upper_tri": med_ut / med_amo,
                        "speedup_vs_rdkit_full_mat": (med_full / med_am) if med_full is not None else None,
                        "out_speedup_vs_rdkit_full_mat": (med_full / med_amo) if med_full is not None else None,
                        "verified": ver_raw,
                        "verified_out": ver_rawo,
                    })

                idx_str = ""
                if idx_obj is not None and hasattr(idx_obj, "all_pairs_similarity"):
                    med_idx_ut, _, _, got_idx_ut = bench_median(
                        lambda: idx_obj.all_pairs_similarity(upper_triangle=True, backend=backend, threads=threads),
                        repeats=reps,
                    )
                    ver_idx_ut = verify_array_exact(got_idx_ut, ref_ut_flat, f"all_pairs_idx_ut_{name}_{lbl}")
                    del got_idx_ut
                    med_idx_uto, _, _, got_idx_uto = bench_median(
                        lambda: idx_obj.all_pairs_similarity(
                            upper_triangle=True, backend=backend, threads=threads, out=out_ut
                        ),
                        repeats=reps,
                    )
                    ver_idx_uto = verify_array_exact(got_idx_uto, ref_ut_flat, f"all_pairs_idx_ut_out_{name}_{lbl}")
                    del got_idx_uto
                    b_entry["idx_ut_ms"] = med_idx_ut * 1000.0
                    b_entry["idx_ut_ns_per_pair"] = med_idx_ut / npairs * 1e9
                    b_entry["idx_ut_speedup_vs_rdkit_upper_tri"] = med_ut / med_idx_ut
                    b_entry["idx_ut_out_ms"] = med_idx_uto * 1000.0
                    b_entry["idx_ut_out_ns_per_pair"] = med_idx_uto / npairs * 1e9
                    b_entry["idx_ut_out_speedup_vs_rdkit_upper_tri"] = med_ut / med_idx_uto
                    b_entry["verified_idx_ut"] = ver_idx_ut
                    b_entry["verified_idx_ut_out"] = ver_idx_uto
                    if out_full is not None:
                        med_idx, _, _, got_idx_mat = bench_median(
                            lambda: idx_obj.all_pairs_similarity(upper_triangle=False, backend=backend, threads=threads),
                            repeats=reps,
                        )
                        ver_idx = _verify_ap(got_idx_mat, f"all_pairs_idx_full_{name}_{lbl}")
                        del got_idx_mat
                        b_entry["idx_ms"] = med_idx * 1000.0
                        b_entry["idx_speedup_vs_rdkit_upper_tri"] = med_ut / med_idx
                        b_entry["idx_speedup_vs_rdkit_full_mat"] = (med_full / med_idx) if med_full is not None else None
                        b_entry["verified_idx"] = ver_idx
                    idx_str = (
                        f" | idx_ut={med_idx_ut*1000:6.3f} ms ({med_ut/med_idx_ut:5.1f}x) "
                        f"[out={med_idx_uto*1000:6.3f} ms ({med_ut/med_idx_uto:5.1f}x)]"
                    )
                entry["backends"][lbl] = b_entry
                print(
                    f"    {lbl:10s}: raw_ut={med_raw_ut*1000:6.3f} ms ({med_ut/med_raw_ut:5.1f}x) "
                    f"[out={med_raw_uto*1000:6.3f} ms ({med_ut/med_raw_uto:5.1f}x)]{idx_str}"
                )
            del out_ut, out_full
        del ref_ut_flat, ref_mat
        gc.collect()
        results["all_pairs_matrix"][name] = entry

    # ------------------------------------------------------------------
    # 4. Threshold Screening 1-to-N (100 queries, tau in {0.5, 0.7, 0.85})
    # ------------------------------------------------------------------
    print("\n--- 4. Threshold Screening 1-to-N (100 queries) ---")
    thresh_cases = [(nbits, n) for nbits, n in dataset_specs if n in (10_000, 50_000, 100_000)]
    taus = [0.5, 0.7, 0.85]
    for nbits, n in thresh_cases:
        fps, u64, _ = datasets[(nbits, n)]
        n_q = 100
        q_fps = fps[:n_q]
        q_u64 = np.ascontiguousarray(u64[:n_q])
        reps = 3 if n <= 50_000 else 2

        for tau in taus:
            def run_rdkit_thresh():
                out = []
                for q in q_fps:
                    sims = DataStructs.BulkTanimotoSimilarity(q, fps)
                    out.append([(i, s) for i, s in enumerate(sims) if s >= tau])
                return out

            med_rd, _, _, ref_hits = bench_median(run_rdkit_thresh, repeats=reps)
            avg_hits = sum(len(h) for h in ref_hits) / n_q
            key = f"{nbits}b_N{n}_tau{tau:.2f}"
            entry = {
                "n": n,
                "nbits": nbits,
                "tau": tau,
                "n_queries": n_q,
                "avg_hits_per_query": avg_hits,
                "rdkit_total_ms": med_rd * 1000.0,
                "rdkit_ms_per_query": med_rd / n_q * 1000.0,
                "backends": {},
            }
            print(
                f"  {key:21s} | RDKit: {med_rd/n_q*1000:7.3f} ms/q (avg_hits={avg_hits:5.2f})"
            )

            if am is not None:
                idx_obj = indices[(nbits, n)]
                prep = results["preprocessing"][f"{nbits}b_N{n}"]
                build_s = prep["index_build_ms"] / 1000.0
                pack_s = prep["pack_ms"] / 1000.0
                for lbl, backend, threads in configs:
                    # Single-query loop
                    med_sq, _, _, got_sq = bench_median(
                        lambda: [
                            idx_obj.threshold_search(q_u64[i], tau, backend=backend, threads=threads)
                            for i in range(n_q)
                        ],
                        repeats=max(reps, 5),
                    )
                    ver_sq = verify_threshold_results(got_sq, ref_hits, f"thresh_sq_{key}_{lbl}")

                    # Batch query call
                    med_bq, _, _, got_bq = bench_median(
                        lambda: idx_obj.batch_threshold_search(q_u64, tau, backend=backend, threads=threads),
                        repeats=max(reps, 5),
                    )
                    indptr, b_idx, b_sc = got_bq
                    got_bq_list = [
                        (b_idx[indptr[i] : indptr[i + 1]], b_sc[indptr[i] : indptr[i + 1]])
                        for i in range(n_q)
                    ]
                    ver_bq = verify_threshold_results(got_bq_list, ref_hits, f"thresh_bq_{key}_{lbl}")

                    rd_q = med_rd / n_q
                    sq_q = med_sq / n_q
                    bq_q = med_bq / n_q
                    breakeven_build = build_s / max(rd_q - bq_q, 1e-12)
                    breakeven_pack_build = (pack_s + build_s) / max(rd_q - bq_q, 1e-12)
                    entry["backends"][lbl] = {
                        "single_q_ms_per_query": sq_q * 1000.0,
                        "single_q_us_per_query": sq_q * 1e6,
                        "single_q_speedup_vs_rdkit": rd_q / sq_q,
                        "batch_ms_per_query": bq_q * 1000.0,
                        "batch_us_per_query": bq_q * 1e6,
                        "batch_speedup_vs_rdkit": rd_q / bq_q,
                        "breakeven_queries_index_build": breakeven_build,
                        "breakeven_queries_pack_and_build": breakeven_pack_build,
                        "verified_sq": ver_sq,
                        "verified_bq": ver_bq,
                    }
                    print(
                        f"    {lbl:10s}: single={sq_q*1e6:7.1f} us/q ({rd_q/sq_q:7.1f}x) | "
                        f"batch={bq_q*1e6:7.1f} us/q ({rd_q/bq_q:7.1f}x) | "
                        f"break-even build={breakeven_build:.1f}q"
                    )
            results["threshold_1_to_n"][key] = entry

    # ------------------------------------------------------------------
    # 5. All-Pairs Threshold Join (real 255 + synthetic N=1k, 2k, 5k)
    # ------------------------------------------------------------------
    print("\n--- 5. All-Pairs Threshold Join ---")
    ap_t_cases: list[tuple[str, int, list, np.ndarray, Any]] = [
        ("real_255_2048b", 2048, real_fps_2048, real_u64_2048, real_index_2048),
    ]
    for nbits, n in [(2048, 1_000), (2048, 2_000), (2048, 5_000)]:
        if (nbits, n) in datasets:
            fps, u64, _ = datasets[(nbits, n)]
            ap_t_cases.append((f"{nbits}b_N{n}", nbits, fps, u64, indices.get((nbits, n))))

    for name, nbits, fps, u64, idx_obj in ap_t_cases:
        n = len(fps)
        reps = 2 if n >= 5_000 else (3 if n >= 1_000 else 7)
        for tau in taus:
            def run_rdkit_apt():
                pairs_out: dict[tuple[int, int], float] = {}
                for i in range(n):
                    sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
                    for off, s in enumerate(sims):
                        if s >= tau:
                            pairs_out[(i, i + 1 + off)] = s
                return pairs_out

            med_rd, _, _, ref_pairs = bench_median(run_rdkit_apt, repeats=reps)
            key = f"{name}_tau{tau:.2f}"
            entry = {
                "n": n,
                "nbits": nbits,
                "tau": tau,
                "n_hits": len(ref_pairs),
                "rdkit_ms": med_rd * 1000.0,
                "backends": {},
            }
            print(f"  {key:24s} | RDKit: {med_rd*1000:8.2f} ms (hits={len(ref_pairs)})")

            if am is not None:
                prep = results["preprocessing"][name]
                build_s = prep["index_build_ms"] / 1000.0
                pack_s = prep["pack_ms"] / 1000.0
                for lbl, backend, threads in configs:
                    med_q, _, _, got_apt = bench_median(
                        lambda: idx_obj.all_pairs_threshold(
                            tau, upper_triangle=True, backend=backend, threads=threads
                        ),
                        repeats=max(reps, 5),
                    )
                    r_arr, c_arr, s_arr = got_apt
                    ver = verify_all_pairs_threshold(r_arr, c_arr, s_arr, ref_pairs, f"apt_{key}_{lbl}")
                    e2e_build_s = build_s + med_q
                    e2e_all_s = pack_s + build_s + med_q
                    entry["backends"][lbl] = {
                        "query_only_ms": med_q * 1000.0,
                        "speedup_query_only": med_rd / med_q,
                        "e2e_build_plus_query_ms": e2e_build_s * 1000.0,
                        "speedup_e2e_build_plus_query": med_rd / e2e_build_s,
                        "e2e_pack_build_query_ms": e2e_all_s * 1000.0,
                        "speedup_e2e_pack_build_query": med_rd / e2e_all_s,
                        "verified": ver,
                    }
                    print(
                        f"    {lbl:10s}: query={med_q*1000:7.3f} ms ({med_rd/med_q:7.1f}x) | "
                        f"build+q={e2e_build_s*1000:7.3f} ms ({med_rd/e2e_build_s:6.1f}x) | "
                        f"pack+build+q={e2e_all_s*1000:7.3f} ms ({med_rd/e2e_all_s:5.1f}x)"
                    )
            results["all_pairs_threshold"][key] = entry

    # ------------------------------------------------------------------
    # 6. Top-K Similarity Search 1-to-N (100 queries, k in {10, 100})
    # ------------------------------------------------------------------
    print("\n--- 6. Top-K Similarity Search 1-to-N (100 queries) ---")
    topk_cases = [(2048, n) for _, n in dataset_specs if _ == 2048 and n in (10_000, 50_000, 100_000)]
    ks = [10, 100]
    for nbits, n in topk_cases:
        fps, u64, _ = datasets[(nbits, n)]
        n_q = 100
        q_fps = fps[:n_q]
        q_u64 = np.ascontiguousarray(u64[:n_q])
        reps = 3 if n <= 50_000 else 2

        # Compute exact RDKit reference similarity arrays once for verification
        ref_sims_all = [np.asarray(DataStructs.BulkTanimotoSimilarity(q, fps), dtype=np.float64) for q in q_fps]

        for k in ks:
            def run_rdkit_topk_np():
                out = []
                for q in q_fps:
                    sims = np.asarray(DataStructs.BulkTanimotoSimilarity(q, fps), dtype=np.float64)
                    idx = np.argpartition(sims, -k)[-k:]
                    idx = idx[np.argsort(sims[idx])[::-1]]
                    out.append((idx, sims[idx]))
                return out

            def run_rdkit_topk_hq():
                out = []
                for q in q_fps:
                    sims = DataStructs.BulkTanimotoSimilarity(q, fps)
                    out.append(heapq.nlargest(k, enumerate(sims), key=lambda x: x[1]))
                return out

            med_rd_np, _, _, _ = bench_median(run_rdkit_topk_np, repeats=reps)
            med_rd_hq, _, _, _ = bench_median(run_rdkit_topk_hq, repeats=max(1, reps - 1))
            rd_q = med_rd_np / n_q  # Primary baseline = faster np.argpartition
            hq_q = med_rd_hq / n_q
            key = f"{nbits}b_N{n}_k{k}"
            entry = {
                "n": n,
                "nbits": nbits,
                "k": k,
                "n_queries": n_q,
                "rdkit_argpart_ms_per_query": rd_q * 1000.0,
                "rdkit_heapq_ms_per_query": hq_q * 1000.0,
                "backends": {},
            }
            print(
                f"  {key:18s} | RDKit argpart: {rd_q*1000:7.3f} ms/q (heapq: {hq_q*1000:7.3f} ms/q)"
            )

            if am is not None:
                idx_obj = indices[(nbits, n)]
                prep = results["preprocessing"][f"{nbits}b_N{n}"]
                build_s = prep["index_build_ms"] / 1000.0
                for lbl, backend, threads in configs:
                    med_sq, _, _, got_sq = bench_median(
                        lambda: [
                            idx_obj.topk_search(q_u64[i], k, backend=backend, threads=threads)
                            for i in range(n_q)
                        ],
                        repeats=max(reps, 5),
                    )
                    ver_sq = verify_topk_results(got_sq, ref_sims_all, k, f"topk_sq_{key}_{lbl}")

                    med_bq, _, _, got_bq = bench_median(
                        lambda: idx_obj.batch_topk_search(q_u64, k, backend=backend, threads=threads),
                        repeats=max(reps, 5),
                    )
                    b_idx, b_sc = got_bq
                    got_bq_list = [(b_idx[i], b_sc[i]) for i in range(n_q)]
                    ver_bq = verify_topk_results(got_bq_list, ref_sims_all, k, f"topk_bq_{key}_{lbl}")

                    sq_q = med_sq / n_q
                    bq_q = med_bq / n_q
                    entry["backends"][lbl] = {
                        "single_q_ms_per_query": sq_q * 1000.0,
                        "single_q_us_per_query": sq_q * 1e6,
                        "single_q_speedup_vs_rdkit_argpart": rd_q / sq_q,
                        "single_q_speedup_vs_rdkit_heapq": hq_q / sq_q,
                        "batch_ms_per_query": bq_q * 1000.0,
                        "batch_us_per_query": bq_q * 1e6,
                        "batch_speedup_vs_rdkit_argpart": rd_q / bq_q,
                        "batch_speedup_vs_rdkit_heapq": hq_q / bq_q,
                        "breakeven_queries_index_build": build_s / max(rd_q - bq_q, 1e-12),
                        "verified_sq": ver_sq,
                        "verified_bq": ver_bq,
                    }
                    print(
                        f"    {lbl:10s}: single={sq_q*1e6:7.1f} us/q ({rd_q/sq_q:7.1f}x) | "
                        f"batch={bq_q*1e6:7.1f} us/q ({rd_q/bq_q:7.1f}x vs argpart, {hq_q/bq_q:7.1f}x vs heapq)"
                    )
            results["topk_1_to_n"][key] = entry

    # ------------------------------------------------------------------
    # 7. End-to-End SMILES -> Morgan FP + Tanimoto (255 real molecules)
    # ------------------------------------------------------------------
    print("\n--- 7. End-to-End SMILES -> Morgan 2048 FP + Tanimoto (255 real mols) ---")
    med_smi, _, _, parsed_mols = bench_median(lambda: [Chem.MolFromSmiles(s) for s in smiles_real], repeats=5)
    med_fp, _, _, fps_e2e = bench_median(lambda: [mgen2048.GetFingerprint(m) for m in parsed_mols], repeats=5)
    med_pack_ref, _, _, _ = bench_median(lambda: pack_rdkit_fps_u64(fps_e2e, 2048), repeats=10)
    med_rd_ap, _, _, _ = bench_median(
        lambda: [DataStructs.BulkTanimotoSimilarity(fps_e2e[i], fps_e2e[i + 1 :]) for i in range(len(fps_e2e))],
        repeats=10,
    )
    med_rd_apt, _, _, _ = bench_median(
        lambda: [
            (i, i + 1 + off, s)
            for i in range(len(fps_e2e))
            for off, s in enumerate(DataStructs.BulkTanimotoSimilarity(fps_e2e[i], fps_e2e[i + 1 :]))
            if s >= 0.7
        ],
        repeats=10,
    )
    e2e = {
        "n_mols": len(smiles_real),
        "smiles_to_mol_ms": med_smi * 1000.0,
        "mol_to_morgan2048_bv_ms": med_fp * 1000.0,
        "bv_to_u64_pack_ms": med_pack_ref * 1000.0,
        "rdkit_all_pairs_ms": med_rd_ap * 1000.0,
        "rdkit_all_pairs_thresh070_ms": med_rd_apt * 1000.0,
        "rdkit_total_all_pairs_ms": (med_smi + med_fp + med_rd_ap) * 1000.0,
    }
    print(
        f"  SMILES->Mol: {med_smi*1000:.2f} ms | Mol->Morgan2048: {med_fp*1000:.2f} ms | "
        f"BV->u64: {med_pack_ref*1000:.2f} ms | RDKit all-pairs: {med_rd_ap*1000:.2f} ms | "
        f"RDKit thresh(0.7): {med_rd_apt*1000:.2f} ms"
    )
    if am is not None:
        e2e["approx_mces"] = {
            "pack_ms": results["preprocessing"]["real_255_2048b"]["pack_ms"],
            "index_build_ms": results["preprocessing"]["real_255_2048b"]["index_build_ms"],
            "all_pairs_by_backend": {
                lbl: v["ms"] for lbl, v in results["all_pairs_matrix"]["real_255_2048b"]["backends"].items()
            },
            "all_pairs_thresh070_by_backend": {
                lbl: v["query_only_ms"]
                for lbl, v in results["all_pairs_threshold"]["real_255_2048b_tau0.70"]["backends"].items()
            },
        }
    results["end_to_end_real_255"] = e2e
    results["meta"]["loadavg_end"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved benchmark results to {out_path}")

    if mode != "rdkit-only":
        print_summary_table(results)

    return results


def print_summary_table(results: dict[str, Any]) -> None:
    """Print concise Markdown summary tables of speedups across all workloads."""
    labels = [c["label"] for c in results.get("configs", [])]
    if not labels:
        return
    print("\n================ SUMMARY TABLES (Speedup vs RDKit) ================")
    hdr = "| Workload | RDKit | " + " | ".join(labels) + " |"
    sep = "|---|---:|" + "|".join(["---:" for _ in labels]) + "|"

    def fmt_cell(val_ms: float, sp: float) -> str:
        if val_ms < 0.1:
            return f"{val_ms*1000:.1f} us (**{sp:.1f}x**)"
        return f"{val_ms:.3f} ms (**{sp:.1f}x**)"

    # 0. Pairwise Batch (10k pairs)
    print("\n### Pairwise Batch (10k pairs; fresh / pre-alloc out=)")
    print(hdr)
    print(sep)
    for k, v in results["pairwise"].items():
        if not v.get("backends"):
            continue
        cells = []
        for lbl in labels:
            b = v["backends"][lbl]
            cells.append(
                f"{b['batch_ns_per_pair']:.2f} ns (**{b['batch_speedup_vs_rdkit']:.1f}x**; "
                f"out= {b['batch_out_speedup_vs_rdkit']:.1f}x)"
            )
        print(f"| `{k}` | {v['rdkit_ns_per_pair']:.1f} ns/p | " + " | ".join(cells) + " |")

    # 1. Bulk 1-to-N (indexed fresh / out=)
    print("\n### Bulk 1-to-N (indexed fresh; pre-alloc out= in parens)")
    print(hdr)
    print(sep)
    for k, v in results["bulk_1_to_n"].items():
        cells = []
        for lbl in labels:
            b = v["backends"][lbl]
            out_sp = b.get("idx_out_speedup_vs_rdkit")
            if out_sp is not None:
                cells.append(
                    f"{fmt_cell(b['idx_ms_per_query'], b['idx_speedup_vs_rdkit'])} "
                    f"(out= **{out_sp:.1f}x**)"
                )
            else:
                cells.append(fmt_cell(b["idx_ms_per_query"], b["idx_speedup_vs_rdkit"]))
        print(f"| `{k}` | {v['rdkit_ms_per_query']:.3f} ms | " + " | ".join(cells) + " |")

    # 2. All-Pairs Matrix (upper-tri indexed vs RDKit upper-triangle)
    print("\n### All-Pairs Upper-Triangle (indexed fresh; pre-alloc out= in parens)")
    print(hdr)
    print(sep)
    for k, v in results["all_pairs_matrix"].items():
        cells = []
        for lbl in labels:
            b = v["backends"][lbl]
            ms = b.get("idx_ut_ms", b.get("raw_ut_ms", b.get("ms")))
            sp = b.get(
                "idx_ut_speedup_vs_rdkit_upper_tri",
                b.get("raw_ut_speedup_vs_rdkit_upper_tri", b.get("speedup_vs_rdkit_upper_tri")),
            )
            out_sp = b.get("idx_ut_out_speedup_vs_rdkit_upper_tri")
            if out_sp is not None:
                cells.append(f"{fmt_cell(ms, sp)} (out= **{out_sp:.1f}x**)")
            else:
                cells.append(fmt_cell(ms, sp))
        print(f"| `{k}` | {v['rdkit_upper_tri_ms']:.2f} ms | " + " | ".join(cells) + " |")

    # 3. Threshold 1-to-N (single-query / batch)
    print("\n### Threshold 1-to-N (batch per-query; single-query in parens)")
    print(hdr)
    print(sep)
    for k, v in results["threshold_1_to_n"].items():
        cells = []
        for lbl in labels:
            b = v["backends"][lbl]
            cells.append(
                f"{b['batch_us_per_query']:.1f} us (**{b['batch_speedup_vs_rdkit']:.1f}x**; "
                f"1q {b['single_q_speedup_vs_rdkit']:.1f}x)"
            )
        print(f"| `{k}` (hits={v['avg_hits_per_query']:.1f}) | {v['rdkit_ms_per_query']:.3f} ms | " + " | ".join(cells) + " |")

    # 4. All-Pairs Threshold Join
    print("\n### All-Pairs Threshold Join (query-only; build+query in parens)")
    print(hdr)
    print(sep)
    for k, v in results["all_pairs_threshold"].items():
        cells = []
        for lbl in labels:
            b = v["backends"][lbl]
            cells.append(
                f"{b['query_only_ms']:.3f} ms (**{b['speedup_query_only']:.1f}x**; "
                f"e2e {b['speedup_e2e_build_plus_query']:.1f}x)"
            )
        print(f"| `{k}` (hits={v['n_hits']}) | {v['rdkit_ms']:.2f} ms | " + " | ".join(cells) + " |")

    # 5. Top-K 1-to-N (vs RDKit np.argpartition)
    print("\n### Top-K 1-to-N (vs RDKit np.argpartition; batch / single-query)")
    print(hdr)
    print(sep)
    for k, v in results["topk_1_to_n"].items():
        cells = []
        for lbl in labels:
            b = v["backends"][lbl]
            cells.append(
                f"{b['batch_us_per_query']:.1f} us (**{b['batch_speedup_vs_rdkit_argpart']:.1f}x**; "
                f"1q {b['single_q_speedup_vs_rdkit_argpart']:.1f}x)"
            )
        print(f"| `{k}` | {v['rdkit_argpart_ms_per_query']:.3f} ms | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apples-to-apples RDKit vs approx_mces Tanimoto benchmark suite.")
    parser.add_argument(
        "--mode",
        choices=["rdkit-only", "algo", "full"],
        default="full",
        help="Benchmark mode: rdkit-only baseline, Phase 2 algo-only, or Phase 3 full (naive/algo/opt 1T/opt MT).",
    )
    parser.add_argument("--gt", default=str(DEFAULT_GT), help="Path to ground_truth.json with real molecules.")
    parser.add_argument("--out", default=None, help="Output JSON path.")
    parser.add_argument("--quick", action="store_true", help="Skip N=50k/100k datasets for fast smoke runs.")
    parser.add_argument("--summary", default=None, help="Print summary tables from an existing results JSON and exit.")
    args = parser.parse_args()
    if args.summary:
        print_summary_table(json.loads(Path(args.summary).read_text()))
        return
    run_benchmarks(args)


if __name__ == "__main__":
    main()
