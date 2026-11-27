"""
Comprehensive soundness verification and performance benchmark comparing our
Lean-4-verified native Rust Approx-MCES solver against Myopic-MCES 1.2.2 (HiGHS MILP).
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

from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

import approx_mces as am
from core.utils import mces as myopic


def exact_highs(m1: myopic.Mol, m2: myopic.Mol, time_limit: float = 5.0):
    t0 = time.perf_counter()
    if m1.smiles == m2.smiles:
        return 0.0, "exact", time.perf_counter() - t0
    prob = myopic.build_ilp(m1, m2, None)
    st, obj = myopic.solve_highs(prob, time_limit=time_limit)
    dt = time.perf_counter() - t0
    if st == "optimal":
        return round(2.0 * obj) / 2.0, "exact", dt
    return math.nan, st, dt


def load_stratified_pairs(seed_path: str, n_close=60, n_med=60, n_far=60, seed=42):
    rng = random.Random(seed)
    data = json.load(open(seed_path))
    close, med, far = [], [], []
    for k, d in data.items():
        if "||" not in k:
            continue
        s1, s2 = k.split("||", 1)
        if s1 == s2:
            continue
        if d <= 5.0:
            close.append((s1, s2, d))
        elif d <= 12.0:
            med.append((s1, s2, d))
        else:
            far.append((s1, s2, d))
    rng.shuffle(close)
    rng.shuffle(med)
    rng.shuffle(far)

    def take_valid(pool, limit):
        out = []
        for s1, s2, d in pool:
            try:
                mm1, mm2 = myopic.Mol(s1), myopic.Mol(s2)
                fm1, fm2 = am.FastMol(s1), am.FastMol(s2)
                if 3 <= mm1.n <= 40 and 3 <= mm2.n <= 40:
                    out.append((s1, s2, d, mm1, mm2, fm1, fm2))
                    if len(out) >= limit:
                        break
            except Exception:
                continue
        return out

    return (
        take_valid(close, n_close),
        take_valid(med, n_med),
        take_valid(far, n_far),
    )


def main():
    seed_path = "/workspace/spectra-learning/results/local_moljepa_atom_latest/mces_seed.json"
    print("Loading stratified real molecular pairs from mces_seed.json...", flush=True)
    close, med, far = load_stratified_pairs(seed_path, n_close=25, n_med=25, n_far=25)
    all_pairs = [("close", p) for p in close] + [("med", p) for p in med] + [("far", p) for p in far]
    print(f"Loaded {len(all_pairs)} pairs (close={len(close)}, med={len(med)}, far={len(far)})", flush=True)
    avg_n = statistics.mean([(p[3].n + p[4].n) / 2 for _, p in all_pairs])
    print(f"Average heavy atoms per molecule: {avg_n:.1f}\n", flush=True)

    # Warm up both solvers
    _ = am.approx_mces(all_pairs[0][1][5], all_pairs[0][1][6], max_nodes=8)
    _ = exact_highs(all_pairs[0][1][3], all_pairs[0][1][4], time_limit=1.0)

    # ------------------------------------------------------------------
    # BENCHMARK 1: Uncensored MCES vs Exact HiGHS ILP (Ground Truth)
    # ------------------------------------------------------------------
    print("=" * 92, flush=True)
    print("BENCHMARK 1: Uncensored MCES Distance — Soundness, Convergence & Speed vs HiGHS MILP", flush=True)
    print("=" * 92, flush=True)

    # Compute exact HiGHS ground truth on all pairs (with 1.5s timeout per pair)
    gt = []
    highs_times = []
    highs_timeouts = 0
    b2_times = []
    b2_vals = []
    for bucket, (s1, s2, d_seed, mm1, mm2, fm1, fm2) in all_pairs:
        t0 = time.perf_counter()
        b2 = myopic.bound2(mm1, mm2)
        b2_times.append(time.perf_counter() - t0)
        b2_vals.append(b2)

        d_ex, st, dt = exact_highs(mm1, mm2, time_limit=1.5)
        highs_times.append(dt)
        if st != "exact":
            highs_timeouts += 1
        gt.append((bucket, s1, s2, mm1, mm2, fm1, fm2, d_ex, st, b2))

    exact_gt = [g for g in gt if g[8] == "exact"]
    print(
        f"HiGHS exact MILP: {len(exact_gt)}/{len(gt)} solved to optimality "
        f"({highs_timeouts} timeouts @ 1.5s) | "
        f"total={sum(highs_times):.2f}s | mean={statistics.mean(highs_times)*1000:.2f} ms | "
        f"median={statistics.median(highs_times)*1000:.2f} ms"
    )
    b2_mae = statistics.mean([abs(g[7] - g[9]) for g in exact_gt])
    print(
        f"Kretschmer bound2 (Python/SciPy): total={sum(b2_times)*1000:.2f} ms | "
        f"mean={statistics.mean(b2_times)*1000:.3f} ms | LB gap (d_exact - b2) mean={b2_mae:.2f}\n"
    )

    budgets = [0, 8, 32, 128, 512]
    prev_lbs = [0.0] * len(exact_gt)
    prev_ubs = [1e9] * len(exact_gt)

    header = (
        f"{'Budget':>7} | {'Mean(ms)':>8} | {'Med(ms)':>7} | {'Speedup':>8} | "
        f"{'MAE(mid)':>8} | {'MAE(UB)':>7} | {'MeanGap':>7} | {'Exact%':>7} | "
        f"{'<=1.0%':>7} | {'SoundViol':>9}"
    )
    print(header)
    print("-" * len(header))

    highs_mean_ms = statistics.mean([highs_times[i] for i, g in enumerate(gt) if g[8] == "exact"]) * 1000.0
    for B in budgets:
        times = []
        errs_mid = []
        errs_ub = []
        gaps = []
        n_exact = 0
        n_within1 = 0
        sound_viol = 0
        mono_viol = 0
        alpha_strict_wins = 0

        for idx, (bucket, s1, s2, mm1, mm2, fm1, fm2, d_ex, st, b2) in enumerate(exact_gt):
            r = am.approx_mces(fm1, fm2, max_nodes=B, time_limit=1.0)
            times.append(r.seconds * 1000.0)
            if r.lb > d_ex + 1e-9 or r.ub < d_ex - 1e-9:
                sound_viol += 1
                print(f"  [SOUNDNESS VIOLATION!] B={B} lb={r.lb} ub={r.ub} exact={d_ex} pair={s1} || {s2}")
            if r.lb + 1e-9 < prev_lbs[idx] or r.ub - 1e-9 > prev_ubs[idx]:
                mono_viol += 1
            prev_lbs[idx] = r.lb
            prev_ubs[idx] = r.ub

            if B == 0 and r.root_lb > b2 + 1e-9:
                alpha_strict_wins += 1

            err_m = abs(r.d_est - d_ex)
            err_u = abs(r.ub - d_ex)
            errs_mid.append(err_m)
            errs_ub.append(err_u)
            gaps.append(r.gap)
            if r.status == "exact":
                n_exact += 1
            if err_m <= 1.0 + 1e-9:
                n_within1 += 1

        mean_ms = statistics.mean(times)
        med_ms = statistics.median(times)
        speedup = highs_mean_ms / mean_ms if mean_ms > 0 else float("inf")
        print(
            f"{B:>7d} | {mean_ms:>8.3f} | {med_ms:>7.3f} | {speedup:>7.1f}x | "
            f"{statistics.mean(errs_mid):>8.3f} | {statistics.mean(errs_ub):>7.3f} | "
            f"{statistics.mean(gaps):>7.3f} | {100*n_exact/len(exact_gt):>6.1f}% | "
            f"{100*n_within1/len(exact_gt):>6.1f}% | {sound_viol:>4d}/{mono_viol:<4d}"
        )
        if B == 0:
            root_lb_gap = statistics.mean([g[7] - am.approx_mces(g[5], g[6], max_nodes=0).root_lb for g in exact_gt])
            print(
                f"   ↳ Root α-split (`byHeavyAtom`/`byLightAtom` + static pruning) strictly beat Kretschmer bound2 "
                f"on {alpha_strict_wins}/{len(exact_gt)} ({100*alpha_strict_wins/len(exact_gt):.1f}%) pairs! "
                f"(mean LB gap: {b2_mae:.2f} → {root_lb_gap:.2f})"
            )

    # Breakdown by bucket at B=0 and B=128
    print("\nBreakdown by distance regime (exact_gt pairs):")
    for bname in ("close", "med", "far"):
        sub = [g for g in exact_gt if g[0] == bname]
        if not sub:
            continue
        r0 = [am.approx_mces(g[5], g[6], max_nodes=0) for g in sub]
        r128 = [am.approx_mces(g[5], g[6], max_nodes=128) for g in sub]
        mae0 = statistics.mean([abs(r.d_est - g[7]) for r, g in zip(r0, sub)])
        mae128 = statistics.mean([abs(r.d_est - g[7]) for r, g in zip(r128, sub)])
        ex0 = sum(r.status == "exact" for r in r0)
        ex128 = sum(r.status == "exact" for r in r128)
        t0_ms = statistics.mean([r.seconds * 1000 for r in r0])
        t128_ms = statistics.mean([r.seconds * 1000 for r in r128])
        print(
            f"  {bname:>5} (n={len(sub):>2}): "
            f"B=0 -> {t0_ms:6.3f} ms, MAE={mae0:.2f}, exact={ex0}/{len(sub)} | "
            f"B=128 -> {t128_ms:6.3f} ms, MAE={mae128:.2f}, exact={ex128}/{len(sub)}"
        )

    # ------------------------------------------------------------------
    # BENCHMARK 2: Censored Myopic-MCES `mces_j` (Real Metabolomics Screening!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("BENCHMARK 2: Censored Myopic-MCES (`mces_j` at j_min=0.5 and j_min=0.7) vs Rust Approx-MCES")
    print("=" * 92)

    for j_min in (0.5, 0.7):
        t_myopic = 0.0
        myopic_res = []
        for _, (_, _, _, mm1, mm2, _, _) in all_pairs:
            d, J, Jmax, st, dt = myopic.mces_j(mm1, mm2, j_min=j_min, time_limit=2.0)
            t_myopic += dt
            myopic_res.append((d, J, Jmax, st))

        for B in (0, 64, 512):
            t_rust = 0.0
            n_exact_r = 0
            n_below_r = 0
            n_approx_r = 0
            j_errs = []
            cert_viol = 0
            for idx, (_, (_, _, _, mm1, mm2, fm1, fm2)) in enumerate(all_pairs):
                d_est, J_est, J_lo, J_hi, st, nodes, dt = am.approx_mces_j(
                    fm1, fm2, j_min=j_min, max_nodes=B, time_limit=1.0
                )
                t_rust += dt
                if st == "exact":
                    n_exact_r += 1
                elif st == "below":
                    n_below_r += 1
                else:
                    n_approx_r += 1
                # Soundness check against exact myopic_j
                md, mJ, mJmax, mst = myopic_res[idx]
                if mst == "exact":
                    if st == "below":
                        cert_viol += 1
                    else:
                        if J_lo > mJ + 1e-7 or J_hi < mJ - 1e-7:
                            cert_viol += 1
                        j_errs.append(abs(J_est - mJ))
                elif mst == "below":
                    if st == "exact" and J_est >= j_min + 1e-7:
                        cert_viol += 1
            speedup = t_myopic / t_rust if t_rust > 0 else float("inf")
            mean_j_err = statistics.mean(j_errs) if j_errs else 0.0
            print(
                f"  j_min={j_min:.1f} | B={B:>3d}: "
                f"Myopic={t_myopic*1000:8.1f} ms vs Rust={t_rust*1000:7.2f} ms "
                f"({speedup:6.1f}x faster) | "
                f"exact={n_exact_r:>2} below={n_below_r:>3} approx={n_approx_r:>2} | "
                f"J-MAE={mean_j_err:.4f} | viol={cert_viol}"
            )


if __name__ == "__main__":
    main()
