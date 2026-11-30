#!/usr/bin/env python3
"""
Comprehensive benchmark & soundness validator for Approx-MCES against cached
true exact HiGHS MILP ground truth (benchmarks/ground_truth.json).

Supports:
  1. Running full benchmark suite and saving structured JSON:
       python -u benchmarks/run_benchmark.py --tag v0.2 --out benchmarks/results_v0.2.json
  2. Head-to-head comparison of two saved runs:
       python -u benchmarks/run_benchmark.py --compare benchmarks/results_v0.2.json benchmarks/results_v0.3.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

import approx_mces as am

DEFAULT_GT = Path(__file__).resolve().parent / "ground_truth.json"
NODE_BUDGETS = [0, 4, 8, 16, 32, 64, 128, 256, 512]
TIME_BUDGETS_MS = [1, 5, 10]
CENSORED_BUDGETS = [0, 16, 64, 256, 512]
EDGE_BUDGETS = [0, 16, 128, 512]


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def run_suite(gt_path: Path, tag: str) -> dict:
    gt = json.loads(gt_path.read_text())
    pairs = gt["pairs"]
    strat_all = [p for p in pairs if p["suite"] == "stratified"]
    strat_exact = [p for p in strat_all if p["exact_status"] == "exact"]
    edge_all = [p for p in pairs if p["suite"] == "edge_case"]
    edge_exact = [p for p in edge_all if p["exact_status"] == "exact"]

    # Pre-parse FastMol once for fair comparison against pre-parsed myopic.Mol
    mols = {}
    for p in pairs:
        mols[p["id"]] = (am.FastMol(p["s1"]), am.FastMol(p["s2"]))

    # Warmup
    fm1_w, fm2_w = mols[strat_exact[0]["id"]]
    _ = am.approx_mces(fm1_w, fm2_w, max_nodes=16)

    # Reference HiGHS and bound2 stats on strat_exact
    highs_times_ms = [p["highs_s"] * 1000.0 for p in strat_exact]
    highs_total_ms = sum(highs_times_ms)
    highs_mean_ms = statistics.mean(highs_times_ms)
    highs_med_ms = statistics.median(highs_times_ms)
    b2_times_ms = [p["bound2_s"] * 1000.0 for p in strat_exact]
    b2_gaps = [p["exact_d"] - p["bound2"] for p in strat_exact]
    b2_sound_viol = sum(1 for p in strat_exact if p["bound2"] > p["exact_d"] + 1e-9)

    ref_summary = {
        "n_stratified_total": len(strat_all),
        "n_stratified_exact": len(strat_exact),
        "n_edge_total": len(edge_all),
        "n_edge_exact": len(edge_exact),
        "highs_total_ms": highs_total_ms,
        "highs_mean_ms": highs_mean_ms,
        "highs_median_ms": highs_med_ms,
        "highs_p95_ms": percentile(highs_times_ms, 95),
        "b2_total_ms": sum(b2_times_ms),
        "b2_mean_ms": statistics.mean(b2_times_ms),
        "b2_mae_lb": statistics.mean(b2_gaps),
        "b2_exact_pct": 100.0 * sum(1 for g in b2_gaps if abs(g) <= 1e-9) / len(strat_exact),
        "b2_sound_viol": b2_sound_viol,
    }

    # ------------------------------------------------------------------
    # 1. Node-budget sweep on stratified exact pairs
    # ------------------------------------------------------------------
    node_sweep = []
    prev_lb = {p["id"]: -1.0 for p in strat_exact}
    prev_ub = {p["id"]: 1e18 for p in strat_exact}
    per_pair_at = {}  # budget -> list of dicts for stratum breakdown & diagnostics

    for B in NODE_BUDGETS:
        times_ms = []
        errs_mid = []
        errs_lb = []
        errs_ub = []
        gaps = []
        nodes = []
        n_exact = 0
        n_gap_le_1 = 0
        n_mid_le_1 = 0
        sound_viol = 0
        mono_viol = 0
        sound_viol_details = []
        mono_viol_details = []
        root_beats_b2 = 0
        root_lb_gaps = []
        records_b = []

        for p in strat_exact:
            fm1, fm2 = mols[p["id"]]
            d_ex = p["exact_d"]
            r = am.approx_mces(fm1, fm2, max_nodes=B, time_limit=5.0)
            ms = r.seconds * 1000.0
            times_ms.append(ms)
            nodes.append(r.nodes_expanded)

            if r.lb > d_ex + 1e-9 or r.ub < d_ex - 1e-9:
                sound_viol += 1
                sound_viol_details.append({
                    "id": p["id"], "stratum": p["stratum"], "lb": r.lb, "ub": r.ub, "exact": d_ex
                })
            if r.lb + 1e-9 < prev_lb[p["id"]] or r.ub - 1e-9 > prev_ub[p["id"]]:
                mono_viol += 1
                mono_viol_details.append({
                    "id": p["id"], "prev_lb": prev_lb[p["id"]], "lb": r.lb,
                    "prev_ub": prev_ub[p["id"]], "ub": r.ub,
                })
            prev_lb[p["id"]] = r.lb
            prev_ub[p["id"]] = r.ub

            err_m = abs(r.d_est - d_ex)
            err_l = abs(d_ex - r.lb)
            err_u = abs(r.ub - d_ex)
            errs_mid.append(err_m)
            errs_lb.append(err_l)
            errs_ub.append(err_u)
            gaps.append(r.gap)
            if r.status == "exact":
                n_exact += 1
            if r.gap <= 1.0 + 1e-9:
                n_gap_le_1 += 1
            if err_m <= 1.0 + 1e-9:
                n_mid_le_1 += 1
            if B == 0:
                if r.root_lb > p["bound2"] + 1e-9:
                    root_beats_b2 += 1
                root_lb_gaps.append(d_ex - r.root_lb)

            if B in (0, 16, 64, 128, 512):
                records_b.append({
                    "id": p["id"],
                    "stratum": p["stratum"],
                    "exact_d": d_ex,
                    "bound2": p["bound2"],
                    "highs_ms": p["highs_s"] * 1000.0,
                    "ms": ms,
                    "lb": r.lb,
                    "ub": r.ub,
                    "d_est": r.d_est,
                    "gap": r.gap,
                    "root_lb": r.root_lb,
                    "root_ub": r.root_ub,
                    "nodes": r.nodes_expanded,
                    "status": r.status,
                    "n1": p["mol1"]["n_atoms"],
                    "n2": p["mol2"]["n_atoms"],
                    "m1": p["mol1"]["n_bonds"],
                    "m2": p["mol2"]["n_bonds"],
                    "rings": p["mol1"]["n_rings"] + p["mol2"]["n_rings"],
                    "arom": p["mol1"]["n_arom_bonds"] + p["mol2"]["n_arom_bonds"],
                })

        if B in (0, 16, 64, 128, 512):
            per_pair_at[B] = records_b

        tot_ms = sum(times_ms)
        mean_ms = statistics.mean(times_ms)
        row = {
            "budget": B,
            "total_ms": tot_ms,
            "mean_ms": mean_ms,
            "median_ms": statistics.median(times_ms),
            "p95_ms": percentile(times_ms, 95),
            "speedup_vs_highs": highs_total_ms / tot_ms if tot_ms > 0 else float("inf"),
            "mae_mid": statistics.mean(errs_mid),
            "mae_lb": statistics.mean(errs_lb),
            "mae_ub": statistics.mean(errs_ub),
            "mean_gap": statistics.mean(gaps),
            "median_gap": statistics.median(gaps),
            "max_gap": max(gaps),
            "exact_pct": 100.0 * n_exact / len(strat_exact),
            "gap_le_1_pct": 100.0 * n_gap_le_1 / len(strat_exact),
            "mid_le_1_pct": 100.0 * n_mid_le_1 / len(strat_exact),
            "mean_nodes": statistics.mean(nodes),
            "sound_viol": sound_viol,
            "mono_viol": mono_viol,
            "sound_viol_details": sound_viol_details[:5],
            "mono_viol_details": mono_viol_details[:5],
        }
        if B == 0:
            row["root_beats_b2_count"] = root_beats_b2
            row["root_beats_b2_pct"] = 100.0 * root_beats_b2 / len(strat_exact)
            row["root_lb_mae"] = statistics.mean(root_lb_gaps)
        node_sweep.append(row)

    # Stratum breakdown at B in (0, 16, 64, 128, 512)
    stratum_breakdown = {}
    for st in ("close", "medium", "far", "large"):
        stratum_breakdown[st] = {}
        for B in (0, 16, 64, 128, 512):
            sub = [r for r in per_pair_at[B] if r["stratum"] == st]
            if not sub:
                continue
            tot_h = sum(r["highs_ms"] for r in sub)
            tot_r = sum(r["ms"] for r in sub)
            stratum_breakdown[st][str(B)] = {
                "n": len(sub),
                "mean_ms": statistics.mean(r["ms"] for r in sub),
                "highs_mean_ms": statistics.mean(r["highs_ms"] for r in sub),
                "speedup": tot_h / tot_r if tot_r > 0 else float("inf"),
                "b2_mae_lb": statistics.mean(r["exact_d"] - r["bound2"] for r in sub),
                "mae_mid": statistics.mean(abs(r["d_est"] - r["exact_d"]) for r in sub),
                "mae_lb": statistics.mean(r["exact_d"] - r["lb"] for r in sub),
                "mae_ub": statistics.mean(r["ub"] - r["exact_d"] for r in sub),
                "mean_gap": statistics.mean(r["gap"] for r in sub),
                "exact_pct": 100.0 * sum(r["status"] == "exact" for r in sub) / len(sub),
                "gap_le_1_pct": 100.0 * sum(r["gap"] <= 1.0 + 1e-9 for r in sub) / len(sub),
                "mean_nodes": statistics.mean(r["nodes"] for r in sub),
            }

    # Worst-gap diagnostic pairs at B=128
    worst_128 = sorted(per_pair_at[128], key=lambda r: (-r["gap"], -r["ms"]))[:12]

    # ------------------------------------------------------------------
    # 2. Fixed wall-time budget sweep on stratified exact pairs
    # ------------------------------------------------------------------
    time_sweep = []
    prev_t_lb = {p["id"]: -1.0 for p in strat_exact}
    prev_t_ub = {p["id"]: 1e18 for p in strat_exact}
    for t_ms in TIME_BUDGETS_MS:
        times_ms = []
        errs_mid, errs_lb, errs_ub, gaps, nodes = [], [], [], [], []
        n_exact = n_gap_le_1 = sound_viol = mono_viol = 0
        for p in strat_exact:
            fm1, fm2 = mols[p["id"]]
            d_ex = p["exact_d"]
            r = am.approx_mces(fm1, fm2, max_nodes=1_000_000, time_limit=t_ms / 1000.0)
            times_ms.append(r.seconds * 1000.0)
            nodes.append(r.nodes_expanded)
            if r.lb > d_ex + 1e-9 or r.ub < d_ex - 1e-9:
                sound_viol += 1
            if r.lb + 1e-9 < prev_t_lb[p["id"]] or r.ub - 1e-9 > prev_t_ub[p["id"]]:
                mono_viol += 1
            prev_t_lb[p["id"]] = r.lb
            prev_t_ub[p["id"]] = r.ub
            errs_mid.append(abs(r.d_est - d_ex))
            errs_lb.append(abs(d_ex - r.lb))
            errs_ub.append(abs(r.ub - d_ex))
            gaps.append(r.gap)
            if r.status == "exact":
                n_exact += 1
            if r.gap <= 1.0 + 1e-9:
                n_gap_le_1 += 1
        tot_ms = sum(times_ms)
        time_sweep.append({
            "time_limit_ms": t_ms,
            "total_ms": tot_ms,
            "mean_ms": statistics.mean(times_ms),
            "median_ms": statistics.median(times_ms),
            "p95_ms": percentile(times_ms, 95),
            "speedup_vs_highs": highs_total_ms / tot_ms if tot_ms > 0 else float("inf"),
            "mae_mid": statistics.mean(errs_mid),
            "mae_lb": statistics.mean(errs_lb),
            "mae_ub": statistics.mean(errs_ub),
            "mean_gap": statistics.mean(gaps),
            "exact_pct": 100.0 * n_exact / len(strat_exact),
            "gap_le_1_pct": 100.0 * n_gap_le_1 / len(strat_exact),
            "mean_nodes": statistics.mean(nodes),
            "sound_viol": sound_viol,
            "mono_viol": mono_viol,
        })

    # ------------------------------------------------------------------
    # 3. Censored mces_j screening on ALL stratified pairs
    # ------------------------------------------------------------------
    censored_results = {}
    for jm in gt["meta"]["j_mins"]:
        jm_key = str(jm)
        myopic_tot_ms = sum(p["censored_myopic"][jm_key]["seconds"] * 1000.0 for p in strat_all)
        myopic_exact_cnt = sum(1 for p in strat_all if p["censored_myopic"][jm_key]["status"] == "exact")
        myopic_below_cnt = sum(1 for p in strat_all if p["censored_myopic"][jm_key]["status"] == "below")
        myopic_to_cnt = sum(1 for p in strat_all if p["censored_myopic"][jm_key]["status"] == "timeout")

        rows = []
        for B in CENSORED_BUDGETS:
            t_rust_ms = 0.0
            n_ex = n_bel = n_app = 0
            j_errs = []
            j_gaps = []
            cert_viol = 0
            cert_viol_details = []
            for p in strat_all:
                fm1, fm2 = mols[p["id"]]
                d_est, J_est, J_lo, J_hi, st, nexp, dt = am.approx_mces_j(
                    fm1, fm2, j_min=jm, max_nodes=B, time_limit=5.0
                )
                t_rust_ms += dt * 1000.0
                if st == "exact":
                    n_ex += 1
                elif st == "below":
                    n_bel += 1
                else:
                    n_app += 1

                ref = p["censored_myopic"][jm_key]
                mst = ref["status"]
                if mst == "exact":
                    mJ = ref["J"]
                    if st == "below":
                        cert_viol += 1
                        cert_viol_details.append({"id": p["id"], "reason": "false_below", "mJ": mJ})
                    else:
                        if J_lo > mJ + 1e-7 or J_hi < mJ - 1e-7:
                            cert_viol += 1
                            cert_viol_details.append({
                                "id": p["id"], "reason": "J_interval", "mJ": mJ, "J_lo": J_lo, "J_hi": J_hi
                            })
                        j_errs.append(abs(J_est - mJ))
                        j_gaps.append(max(0.0, J_hi - J_lo))
                elif mst == "below":
                    if st == "exact":
                        cert_viol += 1
                        cert_viol_details.append({"id": p["id"], "reason": "false_exact_on_below", "J_est": J_est})

            rows.append({
                "budget": B,
                "myopic_total_ms": myopic_tot_ms,
                "rust_total_ms": t_rust_ms,
                "speedup": myopic_tot_ms / t_rust_ms if t_rust_ms > 0 else float("inf"),
                "exact": n_ex,
                "below": n_bel,
                "approx": n_app,
                "myopic_exact": myopic_exact_cnt,
                "myopic_below": myopic_below_cnt,
                "myopic_timeout": myopic_to_cnt,
                "j_mae": statistics.mean(j_errs) if j_errs else 0.0,
                "j_mean_gap": statistics.mean(j_gaps) if j_gaps else 0.0,
                "cert_viol": cert_viol,
                "cert_viol_details": cert_viol_details[:5],
            })
        censored_results[jm_key] = rows

    # ------------------------------------------------------------------
    # 4. Edge-case stress suite (including bypass of canonical SMILES shortcut!)
    # ------------------------------------------------------------------
    edge_results = {"by_budget": [], "per_case_at_512": [], "threshold_checks": {"total": 0, "violations": 0, "details": []}}
    prev_e_lb = {}
    prev_e_ub = {}
    for B in EDGE_BUDGETS:
        sound_viol = 0
        mono_viol = 0
        n_exact = 0
        times_ms = []
        gaps = []
        viol_details = []
        for p in edge_exact:
            fm1, fm2 = mols[p["id"]]
            d_ex = p["exact_d"]
            # For isomorphic pairs, also force bypassing the Python canonical-SMILES shortcut
            variants = [("api", fm1, fm2)]
            if fm1.smiles == fm2.smiles and p["mol1"]["n_bonds"] > 0:
                fm1_b = am.FastMol(p["s1"])
                fm2_b = am.FastMol(p["s2"])
                fm1_b.smiles = f"__bypass_1_{p['id']}"
                fm2_b.smiles = f"__bypass_2_{p['id']}"
                variants.append(("rust_no_shortcut", fm1_b, fm2_b))

            for mode, a_mol, b_mol in variants:
                key = (p["id"], mode)
                r = am.approx_mces(a_mol, b_mol, max_nodes=B, time_limit=5.0)
                if mode == "api":
                    times_ms.append(r.seconds * 1000.0)
                    gaps.append(r.gap)
                    if r.status == "exact":
                        n_exact += 1
                if r.lb > d_ex + 1e-9 or r.ub < d_ex - 1e-9:
                    sound_viol += 1
                    viol_details.append({
                        "id": p["id"], "note": p["note"], "mode": mode,
                        "lb": r.lb, "ub": r.ub, "exact": d_ex
                    })
                if key in prev_e_lb:
                    if r.lb + 1e-9 < prev_e_lb[key] or r.ub - 1e-9 > prev_e_ub[key]:
                        mono_viol += 1
                prev_e_lb[key] = r.lb
                prev_e_ub[key] = r.ub

                if B == 512:
                    edge_results["per_case_at_512"].append({
                        "id": p["id"],
                        "stratum": p["stratum"],
                        "note": p["note"],
                        "mode": mode,
                        "exact_d": d_ex,
                        "bound2": p["bound2"],
                        "lb": r.lb,
                        "ub": r.ub,
                        "gap": r.gap,
                        "status": r.status,
                        "nodes": r.nodes_expanded,
                        "ms": r.seconds * 1000.0,
                        "ok": not (r.lb > d_ex + 1e-9 or r.ub < d_ex - 1e-9),
                    })

        edge_results["by_budget"].append({
            "budget": B,
            "n_cases": len(edge_exact),
            "mean_ms": statistics.mean(times_ms),
            "mean_gap": statistics.mean(gaps),
            "exact_pct": 100.0 * n_exact / len(edge_exact),
            "sound_viol": sound_viol,
            "mono_viol": mono_viol,
            "viol_details": viol_details[:5],
        })

    # Threshold soundness audit on all edge cases (tests bound0 / static pruning / threshold cutoffs!)
    for p in edge_exact:
        fm1, fm2 = mols[p["id"]]
        d_ex = p["exact_d"]
        # At threshold == exact_d, solver MUST NEVER return "below"!
        r_eq = am.approx_mces(fm1, fm2, threshold=d_ex, max_nodes=128, time_limit=2.0)
        edge_results["threshold_checks"]["total"] += 1
        if r_eq.status == "below" or r_eq.lb > d_ex + 1e-9 or r_eq.ub < d_ex - 1e-9:
            edge_results["threshold_checks"]["violations"] += 1
            edge_results["threshold_checks"]["details"].append({
                "id": p["id"], "note": p["note"], "thr": d_ex, "exact": d_ex,
                "status": r_eq.status, "lb": r_eq.lb, "ub": r_eq.ub
            })
        if d_ex >= 0.5:
            # At threshold == exact_d - 0.5, solver MUST NEVER return "exact"!
            r_lt = am.approx_mces(fm1, fm2, threshold=d_ex - 0.5, max_nodes=128, time_limit=2.0)
            edge_results["threshold_checks"]["total"] += 1
            if r_lt.status == "exact" or r_lt.lb > d_ex + 1e-9 or r_lt.ub < d_ex - 1e-9:
                edge_results["threshold_checks"]["violations"] += 1
                edge_results["threshold_checks"]["details"].append({
                    "id": p["id"], "note": p["note"], "thr": d_ex - 0.5, "exact": d_ex,
                    "status": r_lt.status, "lb": r_lt.lb, "ub": r_lt.ub
                })

    # Explicit auditor regression probes (bound0 clamping & negative threshold)
    reg_probes = [
        ("bound0_clamp_CC_vs_OOO", "CC", "OOO", 2.5, 3.0, "below"),
        ("bound0_clamp_BN_vs_CC", "BN", "CC", 1.5, 2.0, "below"),
        ("neg_threshold_identical", "CC", "CC", -1.0, 0.0, "below"),
        ("neg_threshold_distinct", "CC", "CCC", -1.0, 1.0, "below"),
    ]
    for name, s1, s2, thr, d_ex, expect_st in reg_probes:
        r = am.approx_mces(s1, s2, threshold=thr, max_nodes=64, time_limit=2.0)
        edge_results["threshold_checks"]["total"] += 1
        ok = (r.status == expect_st) and (r.lb <= d_ex + 1e-9) and (r.ub >= d_ex - 1e-9) and (r.lb <= r.ub + 1e-9)
        if not ok:
            edge_results["threshold_checks"]["violations"] += 1
            edge_results["threshold_checks"]["details"].append({
                "id": -1, "note": name, "thr": thr, "exact": d_ex,
                "status": r.status, "lb": r.lb, "ub": r.ub
            })

    return {
        "tag": tag,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gt_meta": gt["meta"],
        "reference": ref_summary,
        "node_sweep": node_sweep,
        "stratum_breakdown": stratum_breakdown,
        "worst_128": worst_128,
        "time_sweep": time_sweep,
        "censored": censored_results,
        "edge_cases": edge_results,
    }


def print_report(res: dict) -> None:
    ref = res["reference"]
    print("=" * 108)
    print(f"APPROX-MCES BENCHMARK REPORT — {res['tag']}")
    print("=" * 108)
    print(
        f"Dataset: {ref['n_stratified_exact']}/{ref['n_stratified_total']} exact stratified pairs | "
        f"{ref['n_edge_exact']}/{ref['n_edge_total']} exact edge-case pairs"
    )
    print(
        f"HiGHS exact MILP (stratified exact): total={ref['highs_total_ms']/1000:.2f}s | "
        f"mean={ref['highs_mean_ms']:.2f} ms | median={ref['highs_median_ms']:.2f} ms | "
        f"p95={ref['highs_p95_ms']:.1f} ms"
    )
    print(
        f"Kretschmer bound2 (Python/SciPy):    total={ref['b2_total_ms']:.1f} ms | "
        f"mean={ref['b2_mean_ms']:.3f} ms | MAE(LB)={ref['b2_mae_lb']:.3f} | "
        f"exact_LB={ref['b2_exact_pct']:.1f}% | sound_viol={ref['b2_sound_viol']}"
    )

    print("\n--- 1. Uncensored Node-Budget Sweep (Stratified Exact Pairs) ---")
    hdr = (
        f"{'B':>5} | {'Mean(ms)':>8} | {'Med(ms)':>7} | {'Speedup':>8} | "
        f"{'MAE(mid)':>8} | {'MAE(LB)':>7} | {'MAE(UB)':>7} | {'MeanGap':>7} | "
        f"{'Exact%':>7} | {'Gap<=1%':>7} | {'Nodes':>6} | {'Snd/Mon':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in res["node_sweep"]:
        print(
            f"{r['budget']:>5d} | {r['mean_ms']:>8.3f} | {r['median_ms']:>7.3f} | "
            f"{r['speedup_vs_highs']:>7.1f}x | {r['mae_mid']:>8.3f} | {r['mae_lb']:>7.3f} | "
            f"{r['mae_ub']:>7.3f} | {r['mean_gap']:>7.3f} | {r['exact_pct']:>6.1f}% | "
            f"{r['gap_le_1_pct']:>6.1f}% | {r['mean_nodes']:>6.1f} | "
            f"{r['sound_viol']:>3d}/{r['mono_viol']:<3d}"
        )
        if r["budget"] == 0:
            print(
                f"   -> Root LB strictly beat Kretschmer bound2 on "
                f"{r['root_beats_b2_count']}/{ref['n_stratified_exact']} ({r['root_beats_b2_pct']:.1f}%) pairs "
                f"(MAE(LB): {ref['b2_mae_lb']:.3f} -> {r['root_lb_mae']:.3f})"
            )

    print("\n--- 2. Breakdown by Stratum (B=0, B=64, B=128, B=512) ---")
    for st in ("close", "medium", "far", "large"):
        d = res["stratum_breakdown"].get(st, {})
        if not d:
            continue
        r0 = d["0"]
        print(f"  [{st.upper():<6}] n={r0['n']:>2} | HiGHS mean={r0['highs_mean_ms']:7.1f} ms | bound2 MAE(LB)={r0['b2_mae_lb']:.2f}")
        for bk in ("0", "64", "128", "512"):
            rb = d[bk]
            print(
                f"     B={int(bk):>3d}: {rb['mean_ms']:7.3f} ms ({rb['speedup']:7.1f}x) | "
                f"MAE(mid)={rb['mae_mid']:.2f} LB={rb['mae_lb']:.2f} UB={rb['mae_ub']:.2f} Gap={rb['mean_gap']:.2f} | "
                f"Exact={rb['exact_pct']:5.1f}% Gap<=1={rb['gap_le_1_pct']:5.1f}%"
            )

    print("\n--- 3. Top-10 Slowest-Converging / Largest-Gap Pairs at B=128 ---")
    for w in res["worst_128"][:10]:
        lb_gap = w["exact_d"] - w["lb"]
        ub_gap = w["ub"] - w["exact_d"]
        print(
            f"  id={w['id']:>3} [{w['stratum']:<6}] n=({w['n1']:>2},{w['n2']:>2}) rings={w['rings']:>2} arom={w['arom']:>2} | "
            f"exact={w['exact_d']:>5.1f} b2={w['bound2']:>4.1f} | "
            f"LB={w['lb']:>4.1f} (err={lb_gap:>4.1f}) UB={w['ub']:>4.1f} (err={ub_gap:>4.1f}) "
            f"gap={w['gap']:>4.1f} | {w['ms']:.2f} ms"
        )

    print("\n--- 4. Fixed Wall-Time Budget Sweep (Stratified Exact Pairs) ---")
    for t in res["time_sweep"]:
        print(
            f"  T={t['time_limit_ms']:>2d}ms: mean={t['mean_ms']:6.3f} ms (med={t['median_ms']:6.3f}, p95={t['p95_ms']:6.2f}) | "
            f"{t['speedup_vs_highs']:6.1f}x | MAE(mid)={t['mae_mid']:.3f} LB={t['mae_lb']:.3f} UB={t['mae_ub']:.3f} "
            f"Gap={t['mean_gap']:.3f} | Exact={t['exact_pct']:5.1f}% Gap<=1={t['gap_le_1_pct']:5.1f}% | "
            f"nodes={t['mean_nodes']:6.1f} | viol={t['sound_viol']}/{t['mono_viol']}"
        )

    print("\n--- 5. Censored mces_j Screening (All Stratified Pairs) ---")
    for jm_key, rows in res["censored"].items():
        print(f"  j_min={jm_key} (Myopic total={rows[0]['myopic_total_ms']:.1f} ms | exact={rows[0]['myopic_exact']} below={rows[0]['myopic_below']} timeout={rows[0]['myopic_timeout']}):")
        for r in rows:
            print(
                f"     B={r['budget']:>3d}: Rust={r['rust_total_ms']:7.2f} ms ({r['speedup']:7.1f}x) | "
                f"ex={r['exact']:>2} bel={r['below']:>3} app={r['approx']:>2} | "
                f"J-MAE={r['j_mae']:.4f} J-Gap={r['j_mean_gap']:.4f} | cert_viol={r['cert_viol']}"
            )

    print("\n--- 6. Edge-Case Stress Suite ---")
    ec = res["edge_cases"]
    for r in ec["by_budget"]:
        print(
            f"  B={r['budget']:>3d}: mean={r['mean_ms']:6.3f} ms | mean_gap={r['mean_gap']:.3f} | "
            f"Exact={r['exact_pct']:5.1f}% | sound_viol={r['sound_viol']} mono_viol={r['mono_viol']}"
        )
    tc = ec["threshold_checks"]
    print(f"  Threshold soundness audit: {tc['total']} checks, {tc['violations']} violations")
    for d in tc["details"][:8]:
        print(f"    [THR VIOL] {d['note']}: thr={d['thr']} exact={d['exact']} -> status={d['status']} LB={d['lb']} UB={d['ub']}")
    non_exact_edge = [c for c in ec["per_case_at_512"] if c["status"] != "exact" or not c["ok"]]
    if non_exact_edge:
        print("  Non-exact (or failing) edge cases at B=512:")
        for c in non_exact_edge:
            print(
                f"    [{c['stratum']}] {c['note']} ({c['mode']}): exact={c['exact_d']} "
                f"LB={c['lb']} UB={c['ub']} gap={c['gap']} ok={c['ok']} ({c['ms']:.2f} ms)"
            )
    else:
        print("  ALL edge cases (including bypassed isomorphic graphs) solved 100% EXACT with 0 violations at B=512!")


def print_comparison(base: dict, new: dict) -> None:
    ref = base["reference"]
    print("=" * 112)
    print(f"HEAD-TO-HEAD COMPARISON: {base['tag']}  vs  {new['tag']}  (vs HiGHS MILP & Kretschmer bound2)")
    print("=" * 112)
    print(
        f"HiGHS exact MILP: total={ref['highs_total_ms']/1000:.2f}s, mean={ref['highs_mean_ms']:.2f} ms | "
        f"Kretschmer bound2: mean={ref['b2_mean_ms']:.3f} ms, MAE(LB)={ref['b2_mae_lb']:.3f}, exact_LB={ref['b2_exact_pct']:.1f}%"
    )

    print("\n### 1. Node-Budget Sweep Comparison (Stratified Exact Pairs)")
    print(
        f"{'B':>4} | {'ms(base->new)':>17} | {'RelSpd':>6} | {'vsHiGHS':>8} | "
        f"{'MAE(mid)':>13} | {'MAE(LB)':>13} | {'MAE(UB)':>13} | {'MeanGap':>13} | "
        f"{'Exact%':>13} | {'Gap<=1%':>13} | {'Viol':>5}"
    )
    print("-" * 138)
    for b, n in zip(base["node_sweep"], new["node_sweep"]):
        rel = b["mean_ms"] / n["mean_ms"] if n["mean_ms"] > 0 else float("inf")
        print(
            f"{b['budget']:>4d} | {b['mean_ms']:>7.3f}->{n['mean_ms']:<7.3f} | {rel:>5.2f}x | "
            f"{n['speedup_vs_highs']:>7.1f}x | "
            f"{b['mae_mid']:>5.3f}->{n['mae_mid']:<5.3f} | {b['mae_lb']:>5.3f}->{n['mae_lb']:<5.3f} | "
            f"{b['mae_ub']:>5.3f}->{n['mae_ub']:<5.3f} | {b['mean_gap']:>5.3f}->{n['mean_gap']:<5.3f} | "
            f"{b['exact_pct']:>5.1f}->{n['exact_pct']:<5.1f}% | {b['gap_le_1_pct']:>5.1f}->{n['gap_le_1_pct']:<5.1f}% | "
            f"{n['sound_viol']}/{n['mono_viol']}"
        )

    print("\n### 2. Fixed Wall-Time Budget Comparison")
    for b, n in zip(base["time_sweep"], new["time_sweep"]):
        print(
            f"  T={b['time_limit_ms']:>2d}ms: MAE(mid) {b['mae_mid']:.3f}->{n['mae_mid']:.3f} | "
            f"MeanGap {b['mean_gap']:.3f}->{n['mean_gap']:.3f} | "
            f"Exact% {b['exact_pct']:.1f}%->{n['exact_pct']:.1f}% | "
            f"Gap<=1% {b['gap_le_1_pct']:.1f}%->{n['gap_le_1_pct']:.1f}% | "
            f"Nodes {b['mean_nodes']:.1f}->{n['mean_nodes']:.1f} | viol={n['sound_viol']}/{n['mono_viol']}"
        )

    print("\n### 3. Censored mces_j Comparison")
    for jm_key in base["censored"]:
        print(f"  j_min={jm_key}:")
        for b, n in zip(base["censored"][jm_key], new["censored"][jm_key]):
            rel = b["rust_total_ms"] / n["rust_total_ms"] if n["rust_total_ms"] > 0 else float("inf")
            print(
                f"    B={b['budget']:>3d}: {b['rust_total_ms']:6.2f}->{n['rust_total_ms']:6.2f} ms ({rel:.2f}x, {n['speedup']:.1f}x vs Myopic) | "
                f"exact {b['exact']}->{n['exact']} below {b['below']}->{n['below']} approx {b['approx']}->{n['approx']} | "
                f"J-MAE {b['j_mae']:.4f}->{n['j_mae']:.4f} | viol={n['cert_viol']}"
            )

    print("\n### 4. Edge-Case Stress Audit")
    for b, n in zip(base["edge_cases"]["by_budget"], new["edge_cases"]["by_budget"]):
        print(
            f"  B={b['budget']:>3d}: Exact% {b['exact_pct']:.1f}%->{n['exact_pct']:.1f}% | "
            f"MeanGap {b['mean_gap']:.3f}->{n['mean_gap']:.3f} | "
            f"sound_viol={n['sound_viol']} mono_viol={n['mono_viol']}"
        )
    tc = new["edge_cases"]["threshold_checks"]
    print(f"  New threshold soundness audit: {tc['total']} checks, {tc['violations']} violations")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, default=DEFAULT_GT)
    ap.add_argument("--tag", type=str, default="current")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--compare", nargs=2, type=Path, default=None)
    args = ap.parse_args()

    if args.compare:
        base = json.loads(args.compare[0].read_text())
        new = json.loads(args.compare[1].read_text())
        print_comparison(base, new)
        return

    res = run_suite(args.gt, args.tag)
    print_report(res)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2))
        print(f"\nSaved structured results to {args.out}")


if __name__ == "__main__":
    main()
