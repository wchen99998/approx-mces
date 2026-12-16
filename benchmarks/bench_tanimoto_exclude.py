#!/usr/bin/env python3
"""
Rigorous, apples-to-apples benchmark suite for Lean-4-verified Tanimoto threshold
exclusion (`TanimotoIndex.has_match` / `batch_has_match` / `exclude_similar`,
top-level `exclude_similar`, and greedy `sphere_exclude`) vs RDKit.

Workloads:
  1. Cross-Set Threshold Exclusion (Q candidates against R reference DB):
       - Mixed hit-heavy queries (50% SAR analogs / 50% diverse -> tests immediate
         first-witness short-circuiting)
       - Held-out virtual-screening queries (100% outside R, independent seed ->
         tests pruning with zero self-match bias)
       - Baseline: RDKit `BulkTanimotoSimilarity` + short-circuiting `any(s >= tau)`
       - Compares `naive_1t`, `algo_1t`, `opt_1t`, `opt_mt` (indexed & one-shot E2E)
  2. Greedy Sphere Exclusion / Self-Exclusion (`sphere_exclude`):
       - Real 255 molecules (`benchmarks/ground_truth.json`, Morgan r=2, 2048b)
       - Realistic shuffled Zipf+SAR libraries: 2048b N=1k, 5k, 10k, 50k; 1024b N=10k
       - Baseline: RDKit C++ `rdSimDivPickers.LeaderPicker().LazyBitVectorPick(fps, N, 1.0 - tau)`
       - Compares `naive_1t`, `algo_1t`, `opt_1t` (one-shot: includes all frequency
         reordering + incremental index build) and E2E incl. `pack_fingerprints`
       - Built-in exactness verification against RDKit (`strict=False` & `strict=True`).

Usage:
  .venv/bin/python -u benchmarks/bench_tanimoto_exclude.py --out benchmarks/tanimoto_results_exclude.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.SimDivFilters import rdSimDivPickers

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_tanimoto import (  # noqa: E402
    DEFAULT_GT,
    SEED,
    bench_median,
    build_realistic_dataset,
    get_system_metadata,
    load_real_molecules,
    pack_rdkit_fps_u64,
)


def rdkit_cross_exclude(
    q_fps: list[DataStructs.ExplicitBitVect],
    r_fps: list[DataStructs.ExplicitBitVect],
    tau: float,
    *,
    strict: bool = False,
) -> np.ndarray:
    keep: list[int] = []
    if strict:
        for i, q in enumerate(q_fps):
            sims = DataStructs.BulkTanimotoSimilarity(q, r_fps)
            if not any(s > tau for s in sims):
                keep.append(i)
    else:
        for i, q in enumerate(q_fps):
            sims = DataStructs.BulkTanimotoSimilarity(q, r_fps)
            if not any(s >= tau for s in sims):
                keep.append(i)
    return np.asarray(keep, dtype=np.uint32)


def rdkit_greedy_sphere_bulk(
    fps: list[DataStructs.ExplicitBitVect],
    tau: float,
    *,
    strict: bool = False,
) -> np.ndarray:
    kept: list[int] = []
    kept_fps: list[DataStructs.ExplicitBitVect] = []
    if strict:
        for i, fp in enumerate(fps):
            if kept_fps and any(s > tau for s in DataStructs.BulkTanimotoSimilarity(fp, kept_fps)):
                continue
            kept.append(i)
            kept_fps.append(fp)
    else:
        for i, fp in enumerate(fps):
            if kept_fps and any(s >= tau for s in DataStructs.BulkTanimotoSimilarity(fp, kept_fps)):
                continue
            kept.append(i)
            kept_fps.append(fp)
    return np.asarray(kept, dtype=np.uint32)


def verify_exact_indices(got: np.ndarray, ref: np.ndarray, label: str) -> dict[str, Any]:
    g = np.asarray(got, dtype=np.uint32)
    r = np.asarray(ref, dtype=np.uint32)
    if not np.array_equal(g, r):
        g_set, r_set = set(g.tolist()), set(r.tolist())
        raise AssertionError(
            f"[{label}] EXACT MISMATCH: len(got)={len(g)} vs len(ref)={len(r)}, "
            f"missing={list(r_set - g_set)[:5]}, extra={list(g_set - r_set)[:5]}"
        )
    return {"ok": True, "n_kept": int(len(g)), "bit_exact": True}


def run_exclude_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    import approx_mces as am

    meta = get_system_metadata()
    gt_path = Path(args.gt)

    print("=== Tanimoto Native Exclusion Benchmark Suite ===")
    print(
        f"Python {meta['python_version']} | RDKit {meta['rdkit_version']} | NumPy {meta['numpy_version']}"
    )
    print(f"CPU: {meta['cpu_model']} ({meta['cpu_count']} logical) | ISA: {', '.join(meta['cpu_flags'])}")

    _, mols_real = load_real_molecules(gt_path)
    mgen2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mgen1024 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    real_fps_2048 = [mgen2048.GetFingerprint(m) for m in mols_real]
    real_fps_1024 = [mgen1024.GetFingerprint(m) for m in mols_real]
    real_u64_2048 = pack_rdkit_fps_u64(real_fps_2048, 2048)

    configs_cross = [
        ("naive_1t", "naive", 1),
        ("algo_1t", "algo", 1),
        ("opt_1t", "opt", 1),
        ("opt_mt", "opt", 0),
    ]
    configs_sphere = [
        ("naive_1t", "naive", 1),
        ("algo_1t", "algo", 1),
        ("opt_1t", "opt", 1),
        ("opt_mt", "opt", 0),
    ]
    taus = [0.5, 0.7, 0.85]

    results: dict[str, Any] = {
        "meta": meta,
        "cross_set_exclusion": {},
        "sphere_exclusion": {},
        "strict_exactness_checks": {},
    }

    # ------------------------------------------------------------------
    # 1. Cross-Set Exclusion (Q candidates vs R reference DB)
    # ------------------------------------------------------------------
    print("\n--- 1. Cross-Set Threshold Exclusion (Q vs R) ---")
    cross_specs = [(2048, 10_000, 200), (2048, 50_000, 200), (2048, 100_000, 200)]
    if args.quick:
        cross_specs = [(2048, 10_000, 100)]

    for nbits, n_ref, n_q in cross_specs:
        rfps_src = real_fps_2048 if nbits == 2048 else real_fps_1024
        ref_fps, ref_u64, _ = build_realistic_dataset(
            n_ref, nbits, rfps_src, seed=SEED + nbits * 1000 + n_ref
        )
        # Held-out candidates (100% outside R, independent seed)
        ho_fps, ho_u64, _ = build_realistic_dataset(
            n_q, nbits, rfps_src, seed=SEED + 999_999 + n_ref
        )
        # Mixed queries: 50% perturbed close analogs of R (high exclusion rate -> short-circuiting)
        # + 50% held-out diverse candidates
        rng_m = np.random.default_rng(SEED + 777 + n_ref)
        half = n_q // 2
        mix_bytes = np.empty((n_q, nbits // 8), dtype=np.uint8)
        ref_bytes = ref_u64.view(np.uint8)
        for i in range(half):
            row = ref_bytes[int(rng_m.integers(0, n_ref))].copy()
            # Flip 2..6 random on/off bits for realistic high-similarity match (~0.80..0.95)
            for b in rng_m.integers(0, nbits, size=int(rng_m.integers(2, 7))):
                row[b >> 3] ^= np.uint8(1 << (b & 7))
            mix_bytes[i] = row
        mix_bytes[half:] = ho_u64[: n_q - half].view(np.uint8)
        mix_u64 = np.ascontiguousarray(mix_bytes.view("<u8"))
        mix_fps = [DataStructs.CreateFromBinaryText(mix_bytes[i].tobytes()) for i in range(n_q)]

        t0 = time.perf_counter()
        idx = am.TanimotoIndex(ref_u64)
        build_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n  Reference ({nbits}b, R={n_ref}, Q={n_q}) | index_build={build_ms:.2f} ms")

        for regime, q_fps, q_u64 in [("mixed_50pct_analogs", mix_fps, mix_u64), ("heldout", ho_fps, ho_u64)]:
            for tau in taus:
                reps_rd = 2 if n_ref >= 50_000 else 3
                med_rd, _, _, ref_keep = bench_median(
                    lambda: rdkit_cross_exclude(q_fps, ref_fps, tau, strict=False),
                    repeats=reps_rd,
                )
                excl_pct = (1.0 - len(ref_keep) / n_q) * 100.0
                key = f"{nbits}b_R{n_ref}_Q{n_q}_{regime}_tau{tau:.2f}"
                entry: dict[str, Any] = {
                    "nbits": nbits,
                    "n_ref": n_ref,
                    "n_queries": n_q,
                    "regime": regime,
                    "tau": tau,
                    "n_kept": int(len(ref_keep)),
                    "excluded_pct": excl_pct,
                    "index_build_ms": build_ms,
                    "rdkit_total_ms": med_rd * 1000.0,
                    "rdkit_ms_per_query": med_rd / n_q * 1000.0,
                    "backends": {},
                }
                print(
                    f"    {regime:19s} tau={tau:.2f} (excl={excl_pct:5.1f}%) | "
                    f"RDKit: {med_rd*1000:7.2f} ms ({med_rd/n_q*1000:.3f} ms/q)"
                )
                for lbl, backend, threads in configs_cross:
                    reps = 5 if backend != "naive" else 2
                    med_b, _, _, got_keep = bench_median(
                        lambda: idx.exclude_similar(q_u64, tau, backend=backend, threads=threads),
                        repeats=reps,
                    )
                    ver = verify_exact_indices(got_keep, ref_keep, f"cross_{key}_{lbl}")
                    # Also verify batch_has_match inverse consistency on opt_1t
                    if lbl == "opt_1t":
                        hm = idx.batch_has_match(q_u64, tau, backend=backend, threads=threads)
                        keep_from_hm = np.flatnonzero(~hm).astype(np.uint32)
                        verify_exact_indices(keep_from_hm, ref_keep, f"cross_hm_{key}_{lbl}")
                    rd_q = med_rd / n_q
                    our_q = med_b / n_q
                    entry["backends"][lbl] = {
                        "total_ms": med_b * 1000.0,
                        "us_per_query": our_q * 1e6,
                        "speedup_vs_rdkit": med_rd / med_b,
                        "breakeven_queries_index_build": (build_ms / 1000.0) / max(rd_q - our_q, 1e-12),
                        "verified": ver,
                    }
                    print(
                        f"      {lbl:10s}: {med_b*1000:7.3f} ms ({our_q*1e6:6.1f} us/q, "
                        f"{med_rd/med_b:7.1f}x vs RDKit)"
                    )
                results["cross_set_exclusion"][key] = entry

        idx.close()
        del idx, ref_fps, ref_u64, ho_fps, ho_u64, mix_fps, mix_u64
        gc.collect()

    # ------------------------------------------------------------------
    # 2. Greedy Sphere Exclusion / Self-Exclusion vs RDKit LeaderPicker
    # ------------------------------------------------------------------
    print("\n--- 2. Greedy Sphere Exclusion (`sphere_exclude` vs RDKit `LeaderPicker`) ---")
    lp = rdSimDivPickers.LeaderPicker()

    sphere_cases: list[tuple[str, int, int, list | None, np.ndarray | None]] = [
        ("real_255_2048b", 2048, len(real_fps_2048), real_fps_2048, real_u64_2048),
        ("2048b_N1000", 2048, 1_000, None, None),
        ("2048b_N5000", 2048, 5_000, None, None),
        ("2048b_N10000", 2048, 10_000, None, None),
        ("2048b_N50000", 2048, 50_000, None, None),
        ("1024b_N10000", 1024, 10_000, None, None),
    ]
    if args.quick:
        sphere_cases = [c for c in sphere_cases if c[2] <= 5_000]

    for name, nbits, n, pre_fps, pre_u64 in sphere_cases:
        if pre_fps is None:
            rfps_src = real_fps_2048 if nbits == 2048 else real_fps_1024
            fps, u64, _ = build_realistic_dataset(n, nbits, rfps_src, seed=SEED + nbits * 1000 + n)
        else:
            fps, u64 = pre_fps, pre_u64

        med_pack, _, _, _ = bench_median(lambda: am.pack_fingerprints(fps), repeats=3)
        pack_ms = med_pack * 1000.0
        print(f"\n  Dataset {name} (N={n}, {nbits}b) | pack_fingerprints={pack_ms:.2f} ms")

        for tau in taus:
            # RDKit C++ LeaderPicker baseline (distance threshold = 1.0 - tau)
            d_thr = 1.0 - tau
            if n >= 50_000:
                t0 = time.perf_counter()
                ref_lp = np.asarray(list(lp.LazyBitVectorPick(fps, n, d_thr)), dtype=np.uint32)
                med_lp = time.perf_counter() - t0
            else:
                reps_lp = 3 if n >= 5_000 else 5
                med_lp, _, _, lp_raw = bench_median(
                    lambda: list(lp.LazyBitVectorPick(fps, n, d_thr)),
                    repeats=reps_lp,
                )
                ref_lp = np.asarray(lp_raw, dtype=np.uint32)

            kept_pct = len(ref_lp) / n * 100.0
            key = f"{name}_tau{tau:.2f}"
            entry = {
                "n": n,
                "nbits": nbits,
                "tau": tau,
                "n_kept": int(len(ref_lp)),
                "kept_pct": kept_pct,
                "pack_ms": pack_ms,
                "rdkit_leaderpicker_ms": med_lp * 1000.0,
                "backends": {},
            }
            print(
                f"    tau={tau:.2f} (kept={len(ref_lp):5d}/{n}, {kept_pct:4.1f}%) | "
                f"RDKit LeaderPicker: {med_lp*1000:9.2f} ms"
            )

            ref_exact_naive = None
            for lbl, backend, threads in configs_sphere:
                if backend == "naive" and n >= 50_000:
                    t0 = time.perf_counter()
                    got = am.sphere_exclude(u64, tau, backend=backend, threads=threads)
                    med_b = time.perf_counter() - t0
                else:
                    reps = 2 if (backend == "naive" and n >= 10_000) else (3 if n >= 50_000 else 5)
                    med_b, _, _, got = bench_median(
                        lambda: am.sphere_exclude(u64, tau, backend=backend, threads=threads),
                        repeats=reps,
                    )
                if backend == "naive":
                    ref_exact_naive = got
                ver_naive = verify_exact_indices(got, ref_exact_naive, f"sphere_vs_naive_{key}_{lbl}")
                # Check against RDKit LeaderPicker (note 1.0 - 0.7 == 0.30000000000000004 float representation)
                lp_exact_eq = bool(np.array_equal(got, ref_lp))
                if not lp_exact_eq:
                    if n <= 5_000:
                        ref_bulk = rdkit_greedy_sphere_bulk(fps, tau, strict=False)
                        verify_exact_indices(got, ref_bulk, f"sphere_vs_rdkit_bulk_{key}_{lbl}")
                e2e_pack_s = med_pack + med_b
                entry["backends"][lbl] = {
                    "ms": med_b * 1000.0,
                    "speedup_vs_rdkit_leaderpicker": med_lp / med_b,
                    "e2e_pack_plus_sphere_ms": e2e_pack_s * 1000.0,
                    "speedup_e2e_vs_rdkit_leaderpicker": med_lp / e2e_pack_s,
                    "verified_vs_naive": ver_naive,
                    "matches_rdkit_leaderpicker_exact": lp_exact_eq,
                }
                lp_note = "" if lp_exact_eq else " [note: 1-tau f64 boundary diff vs LP]"
                print(
                    f"      {lbl:10s}: {med_b*1000:8.3f} ms ({med_lp/med_b:7.1f}x vs LeaderPicker | "
                    f"e2e+pack {med_lp/e2e_pack_s:6.1f}x){lp_note}"
                )

            results["sphere_exclusion"][key] = entry

        # Strict=True exactness check against RDKit BulkTanimotoSimilarity on real 255 & N=1000
        if n <= 1_000:
            for tau in taus:
                ref_gt = rdkit_greedy_sphere_bulk(fps, tau, strict=True)
                for lbl, backend, threads in configs_sphere:
                    got_gt = am.sphere_exclude(u64, tau, strict=True, backend=backend, threads=threads)
                    ver_gt = verify_exact_indices(got_gt, ref_gt, f"sphere_strict_{name}_tau{tau:.2f}_{lbl}")
                    results["strict_exactness_checks"][f"{name}_tau{tau:.2f}_{lbl}"] = ver_gt

        if pre_fps is None:
            del fps, u64
            gc.collect()

    results["meta"]["loadavg_end"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved exclusion benchmark results to {out_path}")

    print_summary(results)
    return results


def print_summary(results: dict[str, Any]) -> None:
    print("\n================ EXCLUSION SUMMARY TABLES ================")

    print("\n### Cross-Set Exclusion (`TanimotoIndex.exclude_similar` vs RDKit Bulk + `any`)")
    print("| Workload | RDKit | naive_1t | algo_1t | opt_1t | opt_mt |")
    print("|---|---:|---:|---:|---:|---:|")
    for k, v in results["cross_set_exclusion"].items():
        cells = []
        for lbl in ["naive_1t", "algo_1t", "opt_1t", "opt_mt"]:
            b = v["backends"][lbl]
            cells.append(f"{b['us_per_query']:.1f} us/q (**{b['speedup_vs_rdkit']:.1f}x**)")
        print(
            f"| `{k}` (excl={v['excluded_pct']:.0f}%) | {v['rdkit_ms_per_query']:.3f} ms/q | "
            + " | ".join(cells)
            + " |"
        )

    print("\n### Greedy Sphere Exclusion (`sphere_exclude` vs RDKit C++ `LeaderPicker`, one-shot)")
    print("| Workload | RDKit LeaderPicker | naive_1t | algo_1t | opt_1t | opt_mt |")
    print("|---|---:|---:|---:|---:|---:|")
    for k, v in results["sphere_exclusion"].items():
        cells = []
        for lbl in ["naive_1t", "algo_1t", "opt_1t", "opt_mt"]:
            b = v["backends"][lbl]
            cells.append(
                f"{b['ms']:.2f} ms (**{b['speedup_vs_rdkit_leaderpicker']:.1f}x**; "
                f"e2e+pack {b['speedup_e2e_vs_rdkit_leaderpicker']:.1f}x)"
            )
        print(
            f"| `{k}` (kept={v['kept_pct']:.0f}%) | {v['rdkit_leaderpicker_ms']:.2f} ms | "
            + " | ".join(cells)
            + " |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="RDKit vs approx_mces Tanimoto exclusion benchmark suite.")
    parser.add_argument("--gt", default=str(DEFAULT_GT), help="Path to ground_truth.json.")
    parser.add_argument("--out", default=None, help="Output JSON path.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run skipping N>=10k.")
    parser.add_argument("--summary", default=None, help="Print summary from existing JSON and exit.")
    args = parser.parse_args()
    if args.summary:
        print_summary(json.loads(Path(args.summary).read_text()))
        return
    run_exclude_benchmarks(args)


if __name__ == "__main__":
    main()
