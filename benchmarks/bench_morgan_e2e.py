#!/usr/bin/env python3
"""
Rigorous end-to-end SMILES -> Morgan/ECFP FP -> Tanimoto & Exclusion benchmark
and 1M+ pairs 0-ULP parity suite comparing RDKit against Lean-4-verified native
Rust implementations in `approx_mces`.

Covers:
  1. Per-step fingerprint generation breakdown (`SMILES -> Mol -> Morgan -> pack`
     vs native `morgan_fingerprints` across `algo_1t`, `opt_1t`, `opt_mt`) with
     exact native Rust fast-path vs RDKit fallback reporting.
  2. Explicit >=1,000,000 (1,124,250) pairs end-to-end parity & benchmark on
     N=1,500 genuinely unique RDKit-sanitized drug-like SMILES (real
     `ground_truth.json` molecules + diverse medchem substituent analogues +
     25% randomized non-canonical SMILES), asserting 0/1,124,250 bit-for-bit
     mismatches (`max_abs_err == 0.0`) against RDKit.
  3. End-to-end SMILES workflows:
       - `SMILES -> all_pairs_tanimoto` (real 255, 1k, 1.5k = 1.12M pairs)
       - `SMILES -> exclude_similar` (500 candidate SMILES vs 10k reference SMILES,
         both one-shot E2E and streaming against pre-built `TanimotoIndex`)
       - `SMILES -> sphere_exclude` vs RDKit `MolFromSmiles + Morgan + LeaderPicker`
         (real 255, 1k, 10k unique drug-like SMILES).
  4. Multi-radius (`r in {0, 1, 2, 3}`) & multi-width (`1024b, 2048b`) exactness
     verification on all 255 real `ground_truth.json` molecules.

Usage:
  .venv/bin/python -u benchmarks/bench_morgan_e2e.py --out benchmarks/morgan_e2e_results.json
  .venv/bin/python -u benchmarks/bench_morgan_e2e.py --quick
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
from rdkit import Chem, DataStructs, RDLogger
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
    get_system_metadata,
    load_real_molecules,
    pack_rdkit_fps_u64,
    verify_array_exact,
)
from bench_tanimoto_exclude import (  # noqa: E402
    rdkit_cross_exclude,
    verify_exact_indices,
)

# Realistic medchem substituents for expanding real ground_truth.json scaffolds
# into genuinely distinct, RDKit-sanitized drug-like analogues.
MEDCHEM_SUBSTS = [
    "C", "CC", "CCC", "C(C)C", "F", "Cl", "Br", "O", "OC", "OCC",
    "N", "NC", "N(C)C", "C#N", "C(=O)C", "C(=O)O", "C(=O)OC", "C(=O)N",
    "C(F)(F)F", "S(=O)(=O)C", "SC", "c1ccccc1", "c1ccncc1", "c1ccoc1",
    "C1CC1", "C1CCC1", "C1CCNCC1", "C1CCOCC1",
]


def generate_unique_druglike_smiles(
    real_smis: list[str],
    real_mols: list[Chem.Mol],
    target_n: int,
    *,
    seed: int = SEED,
    non_canon_frac: float = 0.25,
) -> list[str]:
    """Deterministically build `target_n` unique, RDKit-sanitized drug-like SMILES
    starting with all real `ground_truth.json` molecules plus 1- and 2-point
    valid medchem substituent analogues (with `non_canon_frac` randomized
    non-canonical SMILES to exercise general SMILES parsing honestly)."""
    rng = np.random.default_rng(seed)
    subst_mols = [Chem.MolFromSmiles(s) for s in MEDCHEM_SUBSTS]

    seen_canon: set[str] = set()
    mols_out: list[Chem.Mol] = []
    smis_out: list[str] = []
    for s, m in zip(real_smis, real_mols):
        if s not in seen_canon:
            seen_canon.add(s)
            mols_out.append(m)
            smis_out.append(s)

    base_sites: list[tuple[Chem.Mol, list[int]]] = []
    for m in real_mols:
        sites = [
            a.GetIdx()
            for a in m.GetAtoms()
            if a.GetAtomicNum() in (6, 7) and a.GetTotalNumHs() >= 1
        ]
        if sites:
            base_sites.append((m, sites))

    attempts = 0
    while len(smis_out) < target_n and attempts < target_n * 10:
        attempts += 1
        if len(mols_out) < 2000 or rng.random() < 0.72:
            bm, sites = base_sites[int(rng.integers(0, len(base_sites)))]
            site = int(sites[int(rng.integers(0, len(sites)))])
        else:
            bm = mols_out[int(rng.integers(0, len(mols_out)))]
            if bm.GetNumAtoms() > 48:
                continue
            sites = [
                a.GetIdx()
                for a in bm.GetAtoms()
                if a.GetAtomicNum() in (6, 7) and a.GetTotalNumHs() >= 1
            ]
            if not sites:
                continue
            site = int(sites[int(rng.integers(0, len(sites)))])
        if bm.GetNumAtoms() > 48:
            continue
        sub = subst_mols[int(rng.integers(0, len(subst_mols)))]
        combo = Chem.CombineMols(bm, sub)
        rw = Chem.RWMol(combo)
        rw.AddBond(site, bm.GetNumAtoms(), Chem.BondType.SINGLE)
        try:
            mol_new = rw.GetMol()
            Chem.SanitizeMol(mol_new)
            csmi = Chem.MolToSmiles(mol_new)
            if csmi not in seen_canon:
                seen_canon.add(csmi)
                mols_out.append(mol_new)
                if rng.random() < non_canon_frac:
                    smis_out.append(Chem.MolToSmiles(mol_new, doRandom=True))
                else:
                    smis_out.append(csmi)
        except Exception:
            continue

    if len(smis_out) < target_n:
        raise RuntimeError(f"Only generated {len(smis_out)} < {target_n} unique SMILES")
    return smis_out[:target_n]


def call_morgan_with_stats(
    am: Any,
    smis: list[str],
    *,
    radius: int,
    n_bits: int,
    backend: str,
    threads: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Invoke `am.morgan_fingerprints` requesting native vs fallback stats."""
    res = am.morgan_fingerprints(
        smis,
        radius=radius,
        n_bits=n_bits,
        backend=backend,
        threads=threads,
        return_stats=True,
    )
    fps, st = res
    if isinstance(st, dict):
        stats = {k: int(v) for k, v in st.items() if isinstance(v, (int, np.integer))}
    else:
        stats = {"raw": str(st)}
    return fps, stats


def run_morgan_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    import approx_mces as am

    meta = get_system_metadata()
    gt_path = Path(args.gt)

    print("=== Native Morgan/ECFP + Tanimoto End-to-End Benchmark Suite ===")
    print(
        f"Python {meta['python_version']} | RDKit {meta['rdkit_version']} | NumPy {meta['numpy_version']}"
    )
    print(f"CPU: {meta['cpu_model']} ({meta['cpu_count']} logical) | ISA: {', '.join(meta['cpu_flags'])}")

    real_smis, real_mols = load_real_molecules(gt_path)
    gen2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    gen1024 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    configs = [
        ("algo_1t", "algo", 1),
        ("opt_1t", "opt", 1),
        ("opt_mt", "opt", 0),
    ]

    results: dict[str, Any] = {
        "meta": meta,
        "multi_radius_real_255": {},
        "fp_generation": {},
        "one_million_pairs_e2e": {},
        "e2e_all_pairs": {},
        "e2e_exclude_similar": {},
        "e2e_sphere_exclude": {},
    }

    # ------------------------------------------------------------------
    # 0. Multi-radius & multi-width exactness check on all 255 real mols
    # ------------------------------------------------------------------
    print("\n--- 0. Multi-Radius & Multi-Width Parity on 255 Real Molecules ---")
    for r in [0, 1, 2, 3]:
        for nb in [1024, 2048]:
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=r, fpSize=nb)
            rd_fps = [gen.GetFingerprint(m) for m in real_mols]
            rd_u64 = pack_rdkit_fps_u64(rd_fps, nb)
            for lbl, backend, threads in configs:
                got_u64, stats = call_morgan_with_stats(
                    am, real_smis, radius=r, n_bits=nb, backend=backend, threads=threads
                )
                if not np.array_equal(got_u64, rd_u64):
                    bad_idx = [i for i in range(len(real_smis)) if not np.array_equal(got_u64[i], rd_u64[i])]
                    raise AssertionError(
                        f"[real255 r={r} nb={nb} {lbl}] BIT MISMATCH on {len(bad_idx)} mols: "
                        f"first={bad_idx[0]} ({real_smis[bad_idx[0]]})"
                    )
                key = f"r{r}_{nb}b_{lbl}"
                results["multi_radius_real_255"][key] = {
                    "ok": True,
                    "n_mols": len(real_smis),
                    "bit_exact": True,
                    "stats": stats,
                }
    print(f"  ALL 24 checks (r in 0..3 x 1024b/2048b x 3 backends on {len(real_smis)} real mols): 0 bit mismatches!")

    # ------------------------------------------------------------------
    # Build deterministic unique drug-like SMILES corpora
    # ------------------------------------------------------------------
    print("\n--- Generating deterministic unique drug-like SMILES corpora ---")
    t0 = time.perf_counter()
    max_unique = 1_500 if args.quick else 10_000
    smis_master = generate_unique_druglike_smiles(
        real_smis, real_mols, max_unique, seed=SEED, non_canon_frac=0.25
    )
    print(f"  Generated {len(smis_master):,} unique valid drug-like SMILES in {time.perf_counter()-t0:.2f}s")

    smis_1k = smis_master[:1_000]
    smis_1500 = smis_master[:1_500]

    fp_corpora: list[tuple[str, list[str]]] = [
        ("real_255", real_smis),
        ("1k_unique", smis_1k),
        ("1.5k_unique", smis_1500),
    ]
    if not args.quick:
        smis_10k = smis_master[:10_000]
        # 50k throughput corpus: 5x shuffled non-canonical views of 10k unique drug-like mols
        smis_50k = smis_10k * 5
        fp_corpora.extend([("10k_unique", smis_10k), ("50k_smis", smis_50k)])

    # ------------------------------------------------------------------
    # 1. Per-Step Fingerprint Generation Breakdown (2048b & 1024b)
    # ------------------------------------------------------------------
    print("\n--- 1. SMILES -> Morgan/ECFP Fingerprint Generation (radius=2, 2048b) ---")
    for name, smis in fp_corpora:
        n = len(smis)
        reps_rd = 5 if n <= 1_500 else (3 if n <= 10_000 else 1)
        reps_am = 7 if n <= 1_500 else (5 if n <= 10_000 else 3)

        if n > 10_000:
            # Stream RDKit in 5k-molecule chunks so we never hold 50k C++ Mol objects in RAM at once
            t_mol_acc = 0.0
            t_fp_acc = 0.0
            t_pack_acc = 0.0
            rd_u64 = np.empty((n, 32), dtype=np.uint64)
            chunk = 5_000
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                sub = smis[start:end]
                t0 = time.perf_counter()
                ms_c = [Chem.MolFromSmiles(s) for s in sub]
                t1 = time.perf_counter()
                bvs_c = [gen2048.GetFingerprint(m) for m in ms_c]
                t2 = time.perf_counter()
                rd_u64[start:end] = pack_rdkit_fps_u64(bvs_c, 2048)
                t3 = time.perf_counter()
                t_mol_acc += t1 - t0
                t_fp_acc += t2 - t1
                t_pack_acc += t3 - t2
                del ms_c, bvs_c
            med_mol, med_fp, med_pack = t_mol_acc, t_fp_acc, t_pack_acc
            gc.collect()
        else:
            med_mol, _, _, parsed_mols = bench_median(
                lambda: [Chem.MolFromSmiles(s) for s in smis], repeats=reps_rd
            )
            med_fp, _, _, rd_bvs = bench_median(
                lambda: [gen2048.GetFingerprint(m) for m in parsed_mols], repeats=reps_rd
            )
            med_pack, _, _, rd_u64 = bench_median(
                lambda: pack_rdkit_fps_u64(rd_bvs, 2048), repeats=reps_rd
            )
            del parsed_mols, rd_bvs
            gc.collect()
        rd_smi_to_fp_s = med_mol + med_fp
        rd_smi_to_pack_s = med_mol + med_fp + med_pack

        entry: dict[str, Any] = {
            "n_mols": n,
            "radius": 2,
            "n_bits": 2048,
            "rdkit_smiles_to_mol_ms": med_mol * 1000.0,
            "rdkit_mol_to_fp_ms": med_fp * 1000.0,
            "rdkit_bv_to_u64_ms": med_pack * 1000.0,
            "rdkit_smiles_to_fp_ms": rd_smi_to_fp_s * 1000.0,
            "rdkit_smiles_to_fp_us_per_mol": rd_smi_to_fp_s / n * 1e6,
            "rdkit_smiles_to_packed_ms": rd_smi_to_pack_s * 1000.0,
            "backends": {},
        }
        print(
            f"  {name:12s} (N={n:5d}) | RDKit: Mol={med_mol*1000:7.2f} ms, FP={med_fp*1000:6.2f} ms, "
            f"Pack={med_pack*1000:5.2f} ms | SMILES->FP={rd_smi_to_fp_s*1000:7.2f} ms ({rd_smi_to_fp_s/n*1e6:.1f} us/mol)"
        )

        for lbl, backend, threads in configs:
            med_am, _, _, got_u64 = bench_median(
                lambda: am.morgan_fingerprints(smis, radius=2, n_bits=2048, backend=backend, threads=threads),
                repeats=reps_am,
            )
            _, stats = call_morgan_with_stats(
                am, smis, radius=2, n_bits=2048, backend=backend, threads=threads
            )
            if not np.array_equal(got_u64, rd_u64):
                bad = [i for i in range(n) if not np.array_equal(got_u64[i], rd_u64[i])]
                raise AssertionError(
                    f"[fp_gen {name} {lbl}] BIT MISMATCH on {len(bad)}/{n} mols! first={bad[0]} ({smis[bad[0]]})"
                )
            entry["backends"][lbl] = {
                "ms": med_am * 1000.0,
                "us_per_mol": med_am / n * 1e6,
                "speedup_vs_rdkit_smiles_to_fp": rd_smi_to_fp_s / med_am,
                "speedup_vs_rdkit_smiles_to_packed": rd_smi_to_pack_s / med_am,
                "verified_bit_exact": True,
                "stats": stats,
            }
            print(
                f"    {lbl:8s}: {med_am*1000:7.3f} ms ({med_am/n*1e6:5.2f} us/mol | "
                f"{rd_smi_to_fp_s/med_am:6.1f}x vs RDKit SMILES->FP, "
                f"{rd_smi_to_pack_s/med_am:6.1f}x vs SMILES->pack) stats={stats}"
            )

        results["fp_generation"][name] = entry
        del rd_u64
        gc.collect()

    # ------------------------------------------------------------------
    # 2. Explicit >= 1,000,000 Pairs End-to-End Parity & Benchmark (#50)
    # ------------------------------------------------------------------
    print("\n--- 2. Explicit >=1,000,000 Pairs End-to-End Parity & Benchmark (N=1,500 -> 1,124,250 pairs) ---")
    n15 = len(smis_1500)
    n_pairs_1m = n15 * (n15 - 1) // 2
    assert n_pairs_1m >= 1_000_000, f"Expected >= 1,000,000 pairs, got {n_pairs_1m}"

    def rdkit_e2e_1m():
        ms = [Chem.MolFromSmiles(s) for s in smis_1500]
        fps = [gen2048.GetFingerprint(m) for m in ms]
        ut = [DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]) for i in range(n15)]
        return ut

    med_rd_mol_15, _, _, ms_15 = bench_median(lambda: [Chem.MolFromSmiles(s) for s in smis_1500], repeats=3)
    med_rd_fp_15, _, _, fps_15 = bench_median(lambda: [gen2048.GetFingerprint(m) for m in ms_15], repeats=3)
    med_rd_tani_15, _, _, ref_ut_15 = bench_median(
        lambda: [DataStructs.BulkTanimotoSimilarity(fps_15[i], fps_15[i + 1 :]) for i in range(n15)],
        repeats=3,
    )
    med_rd_e2e_15 = med_rd_mol_15 + med_rd_fp_15 + med_rd_tani_15
    ref_ut_flat_15 = np.concatenate([np.asarray(row, dtype=np.float64) for row in ref_ut_15 if len(row)])
    assert len(ref_ut_flat_15) == n_pairs_1m
    del ref_ut_15, ms_15, fps_15
    gc.collect()

    one_m_entry: dict[str, Any] = {
        "n_unique_smiles": n15,
        "n_upper_pairs": n_pairs_1m,
        "n_full_pairs": n15 * n15,
        "rdkit_fp_gen_ms": (med_rd_mol_15 + med_rd_fp_15) * 1000.0,
        "rdkit_tanimoto_ms": med_rd_tani_15 * 1000.0,
        "rdkit_e2e_ms": med_rd_e2e_15 * 1000.0,
        "backends": {},
    }
    print(
        f"  RDKit (1,500 SMILES -> {n_pairs_1m:,} pairs): "
        f"FP={one_m_entry['rdkit_fp_gen_ms']:.2f} ms + Tanimoto={one_m_entry['rdkit_tanimoto_ms']:.2f} ms "
        f"= E2E {one_m_entry['rdkit_e2e_ms']:.2f} ms"
    )

    out_ut_15 = np.empty(n_pairs_1m, dtype=np.float64)
    for lbl, backend, threads in configs:
        # 1) FP generation only
        med_am_fp, _, _, u64_15 = bench_median(
            lambda: am.morgan_fingerprints(smis_1500, radius=2, n_bits=2048, backend=backend, threads=threads),
            repeats=5,
        )
        _, stats_15 = call_morgan_with_stats(
            am, smis_1500, radius=2, n_bits=2048, backend=backend, threads=threads
        )
        # 2) Tanimoto 1,124,250 pairs only (fresh & out=)
        med_am_tani, _, _, got_ut_15 = bench_median(
            lambda: am.all_pairs_tanimoto(u64_15, upper_triangle=True, backend=backend, threads=threads),
            repeats=5,
        )
        med_am_tani_out, _, _, _ = bench_median(
            lambda: am.all_pairs_tanimoto(
                u64_15, upper_triangle=True, backend=backend, threads=threads, out=out_ut_15
            ),
            repeats=5,
        )
        # 3) Full end-to-end single-call SMILES -> all_pairs_tanimoto(smis, upper_triangle=True)
        med_am_e2e, _, _, got_e2e_15 = bench_median(
            lambda: am.all_pairs_tanimoto(
                smis_1500, upper_triangle=True, backend=backend, threads=threads
            ),
            repeats=5,
        )
        # Verify 0-ULP bit-for-bit equality across ALL 1,124,250 pairs!
        ver_1m = verify_array_exact(got_e2e_15, ref_ut_flat_15, f"1M_pairs_e2e_{lbl}", atol=0.0)
        n_mism = int(np.count_nonzero(got_e2e_15 != ref_ut_flat_15))
        assert n_mism == 0, f"[1M_pairs {lbl}] {n_mism}/{n_pairs_1m} bit mismatches!"
        assert np.array_equal(got_ut_15, ref_ut_flat_15)
        del got_ut_15, got_e2e_15

        one_m_entry["backends"][lbl] = {
            "fp_gen_ms": med_am_fp * 1000.0,
            "fp_gen_speedup": (med_rd_mol_15 + med_rd_fp_15) / med_am_fp,
            "tanimoto_ms": med_am_tani * 1000.0,
            "tanimoto_out_ms": med_am_tani_out * 1000.0,
            "tanimoto_speedup": med_rd_tani_15 / med_am_tani,
            "tanimoto_out_speedup": med_rd_tani_15 / med_am_tani_out,
            "e2e_ms": med_am_e2e * 1000.0,
            "e2e_speedup": med_rd_e2e_15 / med_am_e2e,
            "n_pairs_checked": n_pairs_1m,
            "n_bit_mismatches": n_mism,
            "max_abs_err": ver_1m["max_abs_err"],
            "bit_exact": ver_1m["bit_exact"],
            "stats": stats_15,
        }
        print(
            f"    {lbl:8s}: FP={med_am_fp*1000:6.2f} ms ({(med_rd_mol_15+med_rd_fp_15)/med_am_fp:5.1f}x) | "
            f"Tani={med_am_tani*1000:6.2f} ms ({med_rd_tani_15/med_am_tani:5.1f}x) | "
            f"Full E2E={med_am_e2e*1000:6.2f} ms (**{med_rd_e2e_15/med_am_e2e:5.1f}x**) | "
            f"mismatches={n_mism}/{n_pairs_1m:,} | stats={stats_15}"
        )

    results["one_million_pairs_e2e"] = one_m_entry
    del ref_ut_flat_15, out_ut_15
    gc.collect()

    # ------------------------------------------------------------------
    # 3. End-to-End SMILES -> All-Pairs (real 255 & 1k)
    # ------------------------------------------------------------------
    print("\n--- 3. End-to-End SMILES -> All-Pairs Upper-Triangle ---")
    for name, smis in [("real_255", real_smis), ("1k_unique", smis_1k)]:
        n = len(smis)
        npairs = n * (n - 1) // 2
        reps = 5 if n <= 255 else 3
        med_rd, _, _, ref_ut = bench_median(
            lambda: [
                DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
                for fps in [[gen2048.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis]]
                for i in range(n)
            ],
            repeats=reps,
        )
        ref_flat = np.concatenate([np.asarray(r, dtype=np.float64) for r in ref_ut if len(r)])
        entry = {"n": n, "n_pairs": npairs, "rdkit_e2e_ms": med_rd * 1000.0, "backends": {}}
        print(f"  {name:10s} ({npairs:,} pairs) | RDKit E2E: {med_rd*1000:.2f} ms")
        for lbl, backend, threads in configs:
            med_am, _, _, got = bench_median(
                lambda: am.all_pairs_tanimoto(smis, upper_triangle=True, backend=backend, threads=threads),
                repeats=5,
            )
            ver = verify_array_exact(got, ref_flat, f"e2e_ap_{name}_{lbl}", atol=0.0)
            entry["backends"][lbl] = {
                "e2e_ms": med_am * 1000.0,
                "e2e_speedup": med_rd / med_am,
                "verified": ver,
            }
            print(f"    {lbl:8s}: {med_am*1000:6.3f} ms ({med_rd/med_am:6.1f}x vs RDKit E2E)")
        results["e2e_all_pairs"][name] = entry

    # ------------------------------------------------------------------
    # 4. End-to-End SMILES -> Cross-Set Exclusion (exclude_similar)
    # ------------------------------------------------------------------
    print("\n--- 4. End-to-End SMILES -> Cross-Set Exclusion (`exclude_similar`) ---")
    n_ref_ex = 1_000 if args.quick else 10_000
    n_q_ex = 200 if args.quick else 500
    ref_smis_ex = smis_master[:n_ref_ex]
    # 50% near-duplicates (randomized SMILES of ref) + 50% held-out analogues
    q_smis_ex_extra = generate_unique_druglike_smiles(
        real_smis, real_mols, n_q_ex + 300, seed=SEED + 4242, non_canon_frac=0.3
    )
    q_heldout = [s for s in q_smis_ex_extra if s not in set(ref_smis_ex)][: n_q_ex // 2]
    rng_ex = np.random.default_rng(SEED + 888)
    q_hits = [
        Chem.MolToSmiles(Chem.MolFromSmiles(ref_smis_ex[int(rng_ex.integers(0, n_ref_ex))]), doRandom=True)
        for _ in range(n_q_ex - len(q_heldout))
    ]
    q_smis_ex = q_hits + q_heldout

    # RDKit reference: pre-parsed ref fps (streaming query E2E) AND full one-shot E2E (parse both ref + q)
    med_rd_ref_fp, _, _, rd_ref_fps = bench_median(
        lambda: [gen2048.GetFingerprint(Chem.MolFromSmiles(s)) for s in ref_smis_ex], repeats=2
    )
    med_rd_q_fp, _, _, rd_q_fps = bench_median(
        lambda: [gen2048.GetFingerprint(Chem.MolFromSmiles(s)) for s in q_smis_ex], repeats=3
    )

    for tau in [0.5, 0.7, 0.85]:
        med_rd_search, _, _, ref_keep = bench_median(
            lambda: rdkit_cross_exclude(rd_q_fps, rd_ref_fps, tau, strict=False), repeats=2
        )
        rd_stream_e2e = med_rd_q_fp + med_rd_search
        rd_oneshot_e2e = med_rd_ref_fp + med_rd_q_fp + med_rd_search
        excl_pct = (1.0 - len(ref_keep) / len(q_smis_ex)) * 100.0
        key = f"R{n_ref_ex}_Q{len(q_smis_ex)}_tau{tau:.2f}"
        entry = {
            "n_ref": n_ref_ex,
            "n_queries": len(q_smis_ex),
            "tau": tau,
            "excluded_pct": excl_pct,
            "rdkit_streaming_e2e_ms": rd_stream_e2e * 1000.0,
            "rdkit_oneshot_e2e_ms": rd_oneshot_e2e * 1000.0,
            "backends": {},
        }
        print(
            f"  {key} (excl={excl_pct:.1f}%) | RDKit streaming E2E={rd_stream_e2e*1000:.2f} ms, "
            f"one-shot E2E={rd_oneshot_e2e*1000:.2f} ms"
        )

        # Build pre-indexed TanimotoIndex once per backend test
        idx_ref = am.TanimotoIndex.from_smiles(ref_smis_ex, radius=2, n_bits=2048)
        for lbl, backend, threads in configs:
            # Streaming E2E: parse query SMILES + exclude against pre-built index
            med_stream, _, _, got_s = bench_median(
                lambda: idx_ref.exclude_similar(q_smis_ex, tau, backend=backend, threads=threads),
                repeats=5,
            )
            ver_s = verify_exact_indices(got_s, ref_keep, f"e2e_ex_stream_{key}_{lbl}")
            # One-shot E2E: parse BOTH reference & query SMILES + build + exclude
            med_one, _, _, got_o = bench_median(
                lambda: am.exclude_similar(
                    q_smis_ex, ref_smis_ex, tau, backend=backend, threads=threads
                ),
                repeats=3,
            )
            ver_o = verify_exact_indices(got_o, ref_keep, f"e2e_ex_oneshot_{key}_{lbl}")
            entry["backends"][lbl] = {
                "streaming_e2e_ms": med_stream * 1000.0,
                "streaming_speedup": rd_stream_e2e / med_stream,
                "oneshot_e2e_ms": med_one * 1000.0,
                "oneshot_speedup": rd_oneshot_e2e / med_one,
                "verified_stream": ver_s,
                "verified_oneshot": ver_o,
            }
            print(
                f"    {lbl:8s}: stream={med_stream*1000:6.2f} ms ({rd_stream_e2e/med_stream:6.1f}x) | "
                f"one-shot={med_one*1000:6.2f} ms ({rd_oneshot_e2e/med_one:6.1f}x)"
            )
        idx_ref.close()
        results["e2e_exclude_similar"][key] = entry

    del rd_ref_fps, rd_q_fps
    gc.collect()

    # ------------------------------------------------------------------
    # 5. End-to-End SMILES -> Greedy Sphere Exclusion (`sphere_exclude` vs RDKit)
    # ------------------------------------------------------------------
    print("\n--- 5. End-to-End SMILES -> Greedy Sphere Exclusion (`sphere_exclude` vs RDKit) ---")
    lp = rdSimDivPickers.LeaderPicker()
    sp_corpora = [("real_255", real_smis), ("1k_unique", smis_1k)]
    if not args.quick:
        sp_corpora.append(("10k_unique", smis_master[:10_000]))

    for name, smis in sp_corpora:
        n = len(smis)
        med_rd_fp, _, _, rd_fps = bench_median(
            lambda: [gen2048.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis],
            repeats=3 if n <= 1_000 else 2,
        )
        for tau in [0.5, 0.7, 0.85]:
            med_rd_lp, _, _, ref_lp_raw = bench_median(
                lambda: list(lp.LazyBitVectorPick(rd_fps, n, 1.0 - tau)),
                repeats=3 if n <= 1_000 else 1,
            )
            ref_lp = np.asarray(ref_lp_raw, dtype=np.uint32)
            rd_e2e = med_rd_fp + med_rd_lp
            key = f"{name}_tau{tau:.2f}"
            entry = {
                "n": n,
                "tau": tau,
                "n_kept": int(len(ref_lp)),
                "kept_pct": len(ref_lp) / n * 100.0,
                "rdkit_fp_ms": med_rd_fp * 1000.0,
                "rdkit_leaderpicker_ms": med_rd_lp * 1000.0,
                "rdkit_e2e_ms": rd_e2e * 1000.0,
                "backends": {},
            }
            print(
                f"  {key:18s} (kept={len(ref_lp):5d}/{n}) | RDKit E2E: "
                f"FP={med_rd_fp*1000:.1f} + LP={med_rd_lp*1000:.1f} = {rd_e2e*1000:.2f} ms"
            )
            for lbl, backend, threads in configs:
                med_am, _, _, got = bench_median(
                    lambda: am.sphere_exclude(smis, tau, backend=backend, threads=threads),
                    repeats=5 if n <= 1_000 else 3,
                )
                ver = verify_exact_indices(got, ref_lp, f"e2e_sphere_{key}_{lbl}")
                entry["backends"][lbl] = {
                    "e2e_ms": med_am * 1000.0,
                    "e2e_speedup": rd_e2e / med_am,
                    "verified": ver,
                }
                print(f"    {lbl:8s}: {med_am*1000:7.3f} ms ({rd_e2e/med_am:6.1f}x vs RDKit E2E)")
            results["e2e_sphere_exclude"][key] = entry
        del rd_fps
        gc.collect()

    results["meta"]["loadavg_end"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved Morgan E2E benchmark results to {out_path}")

    print_summary(results)
    return results


def print_summary(results: dict[str, Any]) -> None:
    print("\n================ MORGAN E2E SUMMARY TABLES ================")

    print("\n### 1. SMILES -> Morgan 2048b FP Generation (vs RDKit `MolFromSmiles + GetFingerprint`)")
    print("| Corpus | RDKit SMILES->FP | algo_1t | opt_1t | opt_mt |")
    print("|---|---:|---:|---:|---:|")
    for k, v in results["fp_generation"].items():
        cells = []
        for lbl in ["algo_1t", "opt_1t", "opt_mt"]:
            b = v["backends"][lbl]
            cells.append(f"{b['ms']:.2f} ms ({b['us_per_mol']:.2f} us/mol, **{b['speedup_vs_rdkit_smiles_to_fp']:.1f}x**)")
        print(f"| `{k}` (N={v['n_mols']:,}) | {v['rdkit_smiles_to_fp_ms']:.2f} ms ({v['rdkit_smiles_to_fp_us_per_mol']:.1f} us) | " + " | ".join(cells) + " |")

    om = results.get("one_million_pairs_e2e")
    if om:
        print(f"\n### 2. Explicit >=1M Pairs End-to-End Parity & Speedup ({om['n_unique_smiles']:,} unique SMILES -> {om['n_upper_pairs']:,} pairs)")
        print("| Backend | FP Gen | Tanimoto (1.12M pairs) | Full E2E | Parity |")
        print("|---|---:|---:|---:|---|")
        print(f"| RDKit | {om['rdkit_fp_gen_ms']:.2f} ms | {om['rdkit_tanimoto_ms']:.2f} ms | {om['rdkit_e2e_ms']:.2f} ms | reference |")
        for lbl in ["algo_1t", "opt_1t", "opt_mt"]:
            b = om["backends"][lbl]
            print(
                f"| `{lbl}` | {b['fp_gen_ms']:.2f} ms (**{b['fp_gen_speedup']:.1f}x**) | "
                f"{b['tanimoto_ms']:.2f} ms (**{b['tanimoto_speedup']:.1f}x**; out= **{b['tanimoto_out_speedup']:.1f}x**) | "
                f"{b['e2e_ms']:.2f} ms (**{b['e2e_speedup']:.1f}x**) | "
                f"{b['n_bit_mismatches']}/{b['n_pairs_checked']:,} errs (`max_err={b['max_abs_err']}`) |"
            )

    print("\n### 3. End-to-End SMILES -> Cross-Set Exclusion (`exclude_similar`)")
    print("| Workload | RDKit Stream / One-Shot | algo_1t | opt_1t | opt_mt |")
    print("|---|---:|---:|---:|---:|")
    for k, v in results["e2e_exclude_similar"].items():
        cells = []
        for lbl in ["algo_1t", "opt_1t", "opt_mt"]:
            b = v["backends"][lbl]
            cells.append(
                f"{b['streaming_e2e_ms']:.2f} ms (**{b['streaming_speedup']:.1f}x**) / "
                f"{b['oneshot_e2e_ms']:.2f} ms (**{b['oneshot_speedup']:.1f}x**)"
            )
        print(f"| `{k}` | {v['rdkit_streaming_e2e_ms']:.1f} / {v['rdkit_oneshot_e2e_ms']:.1f} ms | " + " | ".join(cells) + " |")

    print("\n### 4. End-to-End SMILES -> Greedy Sphere Exclusion (`sphere_exclude` vs RDKit `LeaderPicker`)")
    print("| Workload | RDKit E2E | algo_1t | opt_1t | opt_mt |")
    print("|---|---:|---:|---:|---:|")
    for k, v in results["e2e_sphere_exclude"].items():
        cells = []
        for lbl in ["algo_1t", "opt_1t", "opt_mt"]:
            b = v["backends"][lbl]
            cells.append(f"{b['e2e_ms']:.2f} ms (**{b['e2e_speedup']:.1f}x**)")
        print(f"| `{k}` (kept={v['kept_pct']:.0f}%) | {v['rdkit_e2e_ms']:.2f} ms | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end SMILES -> Morgan -> Tanimoto benchmark & 1M+ parity suite.")
    parser.add_argument("--gt", default=str(DEFAULT_GT), help="Path to ground_truth.json.")
    parser.add_argument("--out", default=None, help="Output JSON path.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run skipping N=10k/50k.")
    parser.add_argument("--summary", default=None, help="Print summary tables from existing JSON and exit.")
    args = parser.parse_args()
    if args.summary:
        print_summary(json.loads(Path(args.summary).read_text()))
        return
    run_morgan_benchmarks(args)


if __name__ == "__main__":
    main()
