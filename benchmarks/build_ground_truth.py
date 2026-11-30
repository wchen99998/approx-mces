#!/usr/bin/env python3
"""
Build a deterministic, cached true exact MCES ground-truth benchmark dataset
using exact myopic-mces 1.2.2 (HiGHS MILP via /workspace/MzKit/core/utils/mces.py).

Outputs: benchmarks/ground_truth.json
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, "/workspace/MzKit")

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import approx_mces as am
from core.utils import mces as myopic

SEED_PATH = Path("/workspace/spectra-learning/results/local_moljepa_atom_latest/mces_seed.json")
OUT_PATH = Path(__file__).resolve().parent / "ground_truth.json"

J_MINS = [0.5, 0.7, 0.85]
HIGHS_TIME_LIMIT = 10.0


def exact_highs(m1: myopic.Mol, m2: myopic.Mol, time_limit: float = HIGHS_TIME_LIMIT):
    """True exact uncensored MCES distance via HiGHS MILP (handling 0-bond graphs analytically)."""
    t0 = time.perf_counter()
    if m1.smiles == m2.smiles:
        return 0.0, "exact", time.perf_counter() - t0
    if m1.m == 0 or m2.m == 0:
        d = float(m1.w.sum() + m2.w.sum())
        return round(2.0 * d) / 2.0, "exact", time.perf_counter() - t0
    prob = myopic.build_ilp(m1, m2, None)
    st, obj = myopic.solve_highs(prob, time_limit=time_limit)
    dt = time.perf_counter() - t0
    if st == "optimal":
        return round(2.0 * obj) / 2.0, "exact", dt
    if st == "feasible":
        return round(2.0 * obj) / 2.0, "feasible", dt
    return None, st, dt


def mol_features(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    n_atoms = mol.GetNumAtoms()
    n_bonds = mol.GetNumBonds()
    n_arom_bonds = sum(1 for b in mol.GetBonds() if b.GetIsAromatic())
    n_rings = mol.GetRingInfo().NumRings()
    n_frags = len(Chem.GetMolFrags(mol))
    total_w = float(sum(b.GetBondTypeAsDouble() for b in mol.GetBonds()))
    return {
        "n_atoms": n_atoms,
        "n_bonds": n_bonds,
        "n_arom_bonds": n_arom_bonds,
        "n_rings": n_rings,
        "n_frags": n_frags,
        "total_w": total_w,
    }


def select_stratified_pairs(seed_path: Path, seed: int = 2026) -> list[dict]:
    rng = random.Random(seed)
    data = json.load(open(seed_path))

    pools = {"close": [], "medium": [], "far": [], "large_close": [], "large_med": [], "large_far": [], "salts": []}
    for k, d in data.items():
        if "||" not in k:
            continue
        s1, s2 = k.split("||", 1)
        if s1 == s2:
            continue
        if "." in s1 or "." in s2:
            pools["salts"].append((s1, s2, float(d)))
            continue
        if d <= 5.0:
            pools["close"].append((s1, s2, float(d)))
            pools["large_close"].append((s1, s2, float(d)))
        elif d <= 12.0:
            pools["medium"].append((s1, s2, float(d)))
            pools["large_med"].append((s1, s2, float(d)))
        else:
            pools["far"].append((s1, s2, float(d)))
            pools["large_far"].append((s1, s2, float(d)))

    for p in pools.values():
        rng.shuffle(p)

    seen = set()

    def take(pool, limit, n_min, n_max, max_n_min=0, stratum="close"):
        out = []
        for s1, s2, d_seed in pool:
            try:
                mm1, mm2 = myopic.Mol(s1), myopic.Mol(s2)
                if mm1.smiles == mm2.smiles:
                    continue
                pair_key = tuple(sorted((mm1.smiles, mm2.smiles)))
                if pair_key in seen:
                    continue
                if not (n_min <= mm1.n <= n_max and n_min <= mm2.n <= n_max):
                    continue
                if max(mm1.n, mm2.n) < max_n_min:
                    continue
                # Verify FastMol parses cleanly
                _ = am.FastMol(s1)
                _ = am.FastMol(s2)
                seen.add(pair_key)
                out.append({
                    "suite": "stratified",
                    "stratum": stratum,
                    "s1": s1,
                    "s2": s2,
                    "seed_d": d_seed,
                })
                if len(out) >= limit:
                    break
            except Exception:
                continue
        return out

    pairs = []
    pairs.extend(take(pools["close"], 30, 6, 32, 0, "close"))
    pairs.extend(take(pools["medium"], 30, 6, 32, 0, "medium"))
    pairs.extend(take(pools["far"], 30, 6, 32, 0, "far"))
    # Large molecules: 33..46 heavy atoms (mix of close/med/far)
    pairs.extend(take(pools["large_close"], 8, 20, 46, 33, "large"))
    pairs.extend(take(pools["large_med"], 6, 20, 46, 33, "large"))
    pairs.extend(take(pools["large_far"], 6, 20, 46, 33, "large"))

    # Also collect 2 real salt pairs for the edge-case suite
    real_salts = take(pools["salts"], 2, 4, 30, 0, "disconnected_salts")
    for item in real_salts:
        item["suite"] = "edge_case"
        item["note"] = "real_seed_salt"
    return pairs, real_salts


def build_edge_case_pairs(real_salts: list[dict]) -> list[dict]:
    cases = [
        # Disconnected molecules / salts
        ("disconnected_salts", "[Na+].[Cl-]", "CC(=O)[O-].[Na+]", "ionic_salt_vs_acetate_salt"),
        ("disconnected_salts", "c1ccccc1.O", "c1ccccc1.N", "benzene_water_vs_ammonia"),
        ("disconnected_salts", "CC.CC", "CCCC", "two_ethanes_vs_butane"),
        ("disconnected_salts", "c1ccccc1.c1ccccc1", "c1ccc(-c2ccccc2)cc1", "two_benzenes_vs_biphenyl"),
        # Single-atom / zero-bond trivial
        ("single_atom", "[Na+]", "[Na+]", "identical_single_ion"),
        ("single_atom", "[Na+]", "[K+]", "different_single_ions"),
        ("single_atom", "C", "CC", "methane_vs_ethane"),
        ("single_atom", "C.C", "CC", "two_methanes_vs_ethane"),
        ("single_atom", "C", "c1ccccc1", "methane_vs_benzene"),
        # Isomorphic / automorphic (non-canonical SMILES + near-isomorphic high-symmetry)
        ("isomorphic_automorphic", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "isomorphic_caffeine"),
        ("isomorphic_automorphic", "C1C2CC3CC1CC(C2)C3", "C12CC3CC(C1)CC(C2)C3", "isomorphic_adamantane"),
        ("isomorphic_automorphic", "C12C3C4C1C5C2C3C45", "C12C3C4C5C1C2C3C45", "isomorphic_cubane"),
        ("isomorphic_automorphic", "C1C2CC3CC1CC(C2)C3", "CC12CC3CC(CC(C3)C1)C2", "adamantane_vs_1_methyladamantane"),
        ("isomorphic_automorphic", "C12C3C4C1C5C2C3C45", "ClC12C3C4C1C5C2C3C45", "cubane_vs_chlorocubane"),
        # Highly symmetric polycyclic rings
        ("symmetric_polycyclic", "c1ccc2ccccc2c1", "c1ccc2cc3ccccc3cc2c1", "naphthalene_vs_anthracene"),
        ("symmetric_polycyclic", "c1ccc2cc3ccccc3cc2c1", "c1ccc2c(c1)ccc1ccccc12", "anthracene_vs_phenanthrene"),
        ("symmetric_polycyclic", "c1cc2ccc3cccc4ccc(c1)c2c34", "c1ccc2c(c1)ccc1c3ccccc3ccc21", "pyrene_vs_chrysene"),
        ("symmetric_polycyclic", "C1C2CC3CC1CC(C2)C3", "C1C2CC3CC4C2CC1C5CC3CC45", "adamantane_vs_diamantane"),
        ("symmetric_polycyclic", "c1ccc(-c2ccccc2)cc1", "c1ccc2ccccc2c1", "biphenyl_vs_naphthalene"),
        # Aromatic vs aliphatic & multi-bond orders (1.0 / 1.5 / 2.0 / 3.0)
        ("aromatic_vs_aliphatic", "c1ccccc1", "C1CCCCC1", "benzene_vs_cyclohexane"),
        ("aromatic_vs_aliphatic", "c1ccccc1", "C1=CCCC=C1", "benzene_vs_13cyclohexadiene"),
        ("aromatic_vs_aliphatic", "c1ccncc1", "C1CCNCC1", "pyridine_vs_piperidine"),
        ("aromatic_vs_aliphatic", "c1ccc2ccccc2c1", "C1CCC2CCCCC2C1", "naphthalene_vs_decalin"),
        ("aromatic_vs_aliphatic", "c1ccc2[nH]ccc2c1", "C1CCC2NCCC2C1", "indole_vs_octahydroindole"),
        ("aromatic_vs_aliphatic", "C#CC#C", "C=CC=C", "diacetylene_vs_butadiene"),
    ]
    out = []
    for stratum, s1, s2, note in cases:
        out.append({
            "suite": "edge_case",
            "stratum": stratum,
            "s1": s1,
            "s2": s2,
            "seed_d": None,
            "note": note,
        })
    out.extend(real_salts)
    return out


def compute_entry(idx: int, item: dict) -> dict:
    s1, s2 = item["s1"], item["s2"]
    m1, m2 = myopic.Mol(s1), myopic.Mol(s2)

    t0 = time.perf_counter()
    b0 = float(myopic.bound0(m1, m2))
    b0_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    b1 = float(myopic.bound1(m1, m2))
    b1_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    b2 = float(myopic.bound2(m1, m2))
    b2_s = time.perf_counter() - t0

    d_ex, st_ex, dt_ex = exact_highs(m1, m2, time_limit=HIGHS_TIME_LIMIT)

    # Censored myopic.mces_j ground truth & reference timing
    censored = {}
    for jm in J_MINS:
        d_j, J_val, J_max, st_j, dt_j = myopic.mces_j(m1, m2, j_min=jm, time_limit=HIGHS_TIME_LIMIT)
        censored[str(jm)] = {
            "d": None if (d_j is None or math.isnan(d_j)) else float(d_j),
            "J": None if (J_val is None or math.isnan(J_val)) else float(J_val),
            "J_max": None if (J_max is None or math.isnan(J_max)) else float(J_max),
            "status": st_j,
            "seconds": float(dt_j),
        }

    return {
        "id": idx,
        "suite": item["suite"],
        "stratum": item["stratum"],
        "note": item.get("note", ""),
        "s1": s1,
        "s2": s2,
        "canon_s1": m1.smiles,
        "canon_s2": m2.smiles,
        "seed_d": item.get("seed_d"),
        "mol1": mol_features(s1),
        "mol2": mol_features(s2),
        "bound0": b0,
        "bound0_s": b0_s,
        "bound1": b1,
        "bound1_s": b1_s,
        "bound2": b2,
        "bound2_s": b2_s,
        "exact_d": d_ex,
        "exact_status": st_ex,
        "highs_s": float(dt_ex),
        "censored_myopic": censored,
    }


def main():
    t_start = time.perf_counter()
    print("Selecting stratified real pairs and edge-case stress pairs...", flush=True)
    stratified, real_salts = select_stratified_pairs(SEED_PATH, seed=2026)
    edge_cases = build_edge_case_pairs(real_salts)
    all_items = stratified + edge_cases
    print(f"Total pairs to solve: {len(all_items)} (stratified={len(stratified)}, edge_case={len(edge_cases)})", flush=True)

    # Warm up HiGHS once
    _ = exact_highs(myopic.Mol("c1ccccc1"), myopic.Mol("C1CCCCC1"), time_limit=2.0)

    records = []
    for idx, item in enumerate(all_items):
        rec = compute_entry(idx, item)
        records.append(rec)
        if (idx + 1) % 15 == 0 or idx == len(all_items) - 1 or rec["exact_status"] != "exact":
            print(
                f"  [{idx+1:>3}/{len(all_items)}] {rec['suite']}/{rec['stratum']:<22} "
                f"n=({rec['mol1']['n_atoms']:>2},{rec['mol2']['n_atoms']:>2}) "
                f"exact={str(rec['exact_d']):>5} ({rec['exact_status']:<8}) "
                f"b2={rec['bound2']:>5.1f} highs={rec['highs_s']*1000:>7.1f}ms",
                flush=True,
            )

    strat_recs = [r for r in records if r["suite"] == "stratified"]
    edge_recs = [r for r in records if r["suite"] == "edge_case"]
    strat_exact = [r for r in strat_recs if r["exact_status"] == "exact"]
    edge_exact = [r for r in edge_recs if r["exact_status"] == "exact"]

    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": 2026,
        "highs_time_limit_s": HIGHS_TIME_LIMIT,
        "j_mins": J_MINS,
        "n_total": len(records),
        "n_stratified": len(strat_recs),
        "n_stratified_exact": len(strat_exact),
        "n_edge_case": len(edge_recs),
        "n_edge_case_exact": len(edge_exact),
        "build_wall_s": round(time.perf_counter() - t_start, 2),
    }

    payload = {"meta": meta, "pairs": records}
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved ground truth to {OUT_PATH} in {meta['build_wall_s']:.1f}s", flush=True)
    print(
        f"Stratified exact: {len(strat_exact)}/{len(strat_recs)} | "
        f"Edge-case exact: {len(edge_exact)}/{len(edge_recs)}",
        flush=True,
    )
    for st in ("close", "medium", "far", "large"):
        sub = [r for r in strat_recs if r["stratum"] == st]
        ex = [r for r in sub if r["exact_status"] == "exact"]
        if ex:
            mean_d = statistics.mean(r["exact_d"] for r in ex)
            mean_ms = statistics.mean(r["highs_s"] * 1000 for r in ex)
            mean_b2_gap = statistics.mean(r["exact_d"] - r["bound2"] for r in ex)
            print(
                f"  stratum={st:<7}: exact={len(ex):>2}/{len(sub):>2} | "
                f"mean_exact_d={mean_d:5.2f} | mean_b2_gap={mean_b2_gap:5.2f} | "
                f"mean_highs={mean_ms:7.1f} ms",
                flush=True,
            )


if __name__ == "__main__":
    main()
