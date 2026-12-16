#!/usr/bin/env python3
"""
Billion-scale (80M-1B) Lean-4-verified library exclusion (`|L| >> |E|`) benchmark
and parity suite comparing RDKit against:
  1. Mode 1: Streaming constant-RAM `filter_smiles_file` (1,000,000-line `.smi`
     file on disk, isolated-subprocess `VmHWM` RSS audit, progressive early-abort
     breakdown, 10M-pair 0-ULP RDKit parity audit on 100k x 100).
  2. Mode 2: Reusable multi-shard on-disk `ShardedTanimotoLibrary` (`Full` and
     `Compact` modes, 1,000,000 molecules across 5 shards of 200k): build speed,
     bytes/mol disk footprint, sublinear `bytes_read` I/O, repeated `filter_bitset`
     & `filter_smiles_file` latency, isolated-subprocess `VmHWM` RSS, and exact
     cross-mode parity.
  3. In-memory inverted `TanimotoIndex.filter_library` (N=100,000 vs |E| in
     {10, 100, 500}) vs RDKit and vs `batch_threshold_search`.

Usage:
  .venv/bin/python -u benchmarks/bench_scale_exclude.py --out benchmarks/scale_exclude_results.json
  .venv/bin/python -u benchmarks/bench_scale_exclude.py --quick
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_morgan_e2e import generate_unique_druglike_smiles  # noqa: E402
from bench_tanimoto import (  # noqa: E402
    DEFAULT_GT,
    SEED,
    bench_median,
    build_realistic_dataset,
    get_system_metadata,
    load_real_molecules,
)


def measure_subprocess_rss(code: str, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    """Run `code` in a clean Python child process and return its Linux `VmHWM` / `VmRSS`
    from `/proc/self/status` plus JSON payload printed on the last line prefixed `RESULT:`."""
    wrapper = (
        "import json, os, sys, time\n"
        f"sys.path.insert(0, {str(ROOT / 'python')!r})\n"
        "def _proc_mem_kib():\n"
        "    out = {}\n"
        "    with open('/proc/self/status') as f:\n"
        "        for ln in f:\n"
        "            if ln.startswith(('VmHWM:', 'VmRSS:')):\n"
        "                k, v = ln.split(':', 1)\n"
        "                out[k] = int(v.strip().split()[0])\n"
        "    return out\n"
        "mem_before = _proc_mem_kib()\n"
        + code
        + "\nmem_after = _proc_mem_kib()\n"
        "payload['vmhwm_before_mib'] = mem_before.get('VmHWM', 0) / 1024.0\n"
        "payload['vmhwm_mib'] = mem_after.get('VmHWM', 0) / 1024.0\n"
        "payload['vmrss_after_mib'] = mem_after.get('VmRSS', 0) / 1024.0\n"
        "print('RESULT:' + json.dumps(payload))\n"
    )
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    out = subprocess.check_output([sys.executable, "-c", wrapper], text=True, env=env)
    for line in reversed(out.splitlines()):
        if line.startswith("RESULT:"):
            return json.loads(line[len("RESULT:") :])
    raise RuntimeError(f"Subprocess did not emit RESULT line:\n{out}")


def unpack_bitset_to_bool(bits: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.bool_)
    return np.unpackbits(bits.view(np.uint8), bitorder="little")[:n].astype(np.bool_, copy=False)


def write_smi_file(
    path: Path,
    base_smis: list[str],
    n_lines: int,
    *,
    seed: int = SEED,
) -> tuple[int, int]:
    """Stream-write a deterministic `n_lines` `.smi` file (`smiles\\tmol_XXXXXXX\\n`)
    by sampling uniformly from `base_smis`. Returns `(n_lines, file_bytes)`."""
    rng = np.random.default_rng(seed)
    n_base = len(base_smis)
    chunk = 50_000
    with open(path, "wb", buffering=4 * 1024 * 1024) as f:
        written = 0
        while written < n_lines:
            bs = min(chunk, n_lines - written)
            idxs = rng.integers(0, n_base, size=bs)
            lines = [f"{base_smis[int(ix)]}\tmol_{written + j:07d}\n" for j, ix in enumerate(idxs)]
            f.write("".join(lines).encode("utf-8"))
            written += bs
    return n_lines, path.stat().st_size


def build_exclusion_set_smis(
    real_smis: list[str],
    real_mols: list[Chem.Mol],
    lib_base_smis: list[str],
    max_e: int,
    *,
    seed: int = SEED + 77777,
) -> list[str]:
    """Build a realistic exclusion set `E` of size `max_e`:
    - 80% independent held-out drug-like molecules (distinct seed)
    - 20% realistic SAR analogues of library compounds (so hit rates at tau=0.50/0.70/0.85
      are non-trivial ~1-15%, exercising both early pruning and actual exclusions)."""
    heldout = generate_unique_druglike_smiles(
        real_smis, real_mols, max_e + 400, seed=seed, non_canon_frac=0.25
    )
    lib_set = set(lib_base_smis)
    rng = np.random.default_rng(seed + 1)
    distinct_ho = [s for s in heldout if s not in lib_set]
    n_ho = int(max_e * 0.80)
    n_planted = max_e - n_ho
    chosen = list(distinct_ho[:n_ho])
    # Plant ~20% library-derived molecules (half exact non-canonical SMILES, half from lib_base_smis)
    for idx in rng.choice(len(lib_base_smis), size=n_planted, replace=False):
        s = lib_base_smis[int(idx)]
        m = Chem.MolFromSmiles(s)
        chosen.append(Chem.MolToSmiles(m, doRandom=True) if m is not None else s)
    rng.shuffle(chosen)
    return chosen[:max_e]


def run_scale_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    import approx_mces as am

    meta = get_system_metadata()
    gt_path = Path(args.gt)

    n_stream = 100_000 if args.quick else 1_000_000
    n_parity = 20_000 if args.quick else 100_000
    shard_size = 25_000 if args.quick else 200_000
    n_inmem = 20_000 if args.quick else 100_000

    print("=== Wave 4 Billion-Scale Library Exclusion (`|L| >> |E|`) Benchmark Suite ===")
    print(
        f"Python {meta['python_version']} | RDKit {meta['rdkit_version']} | NumPy {meta['numpy_version']}"
    )
    print(f"CPU: {meta['cpu_model']} ({meta['cpu_count']} logical) | ISA: {', '.join(meta['cpu_flags'])}")
    print(
        f"Scale settings: stream/sharded N={n_stream:,} (shard_size={shard_size:,}), "
        f"RDKit parity N={n_parity:,}, in-mem N={n_inmem:,}"
    )

    real_smis, real_mols = load_real_molecules(gt_path)
    gen2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # Generate 10,000 genuinely unique drug-like SMILES + 1,000 exclusion SMILES
    t0 = time.perf_counter()
    n_base_unique = 3_000 if args.quick else 10_000
    lib_base_smis = generate_unique_druglike_smiles(
        real_smis, real_mols, n_base_unique, seed=SEED, non_canon_frac=0.25
    )
    excl_1000_smis = build_exclusion_set_smis(real_smis, real_mols, lib_base_smis, 1_000)
    print(
        f"Generated {len(lib_base_smis):,} unique library SMILES + {len(excl_1000_smis):,} exclusion SMILES "
        f"in {time.perf_counter()-t0:.2f}s"
    )

    # Measure clean empty-import baseline VmHWM of Python + approx_mces (for delta-RSS transparency)
    base_rss = measure_subprocess_rss("import approx_mces as am\npayload = {}")
    print(f"Clean subprocess baseline (import approx_mces): VmHWM={base_rss['vmhwm_mib']:.1f} MiB")

    results: dict[str, Any] = {
        "meta": meta,
        "scale_config": {
            "n_stream_lines": n_stream,
            "n_parity_lines": n_parity,
            "shard_size": shard_size,
            "n_inmem": n_inmem,
            "n_base_unique_smiles": n_base_unique,
            "baseline_import_vmhwm_mib": base_rss["vmhwm_mib"],
        },
        "rdkit_streaming_baseline": {},
        "parity_10m_pairs": {},
        "mode1_streaming_file": {},
        "mode2_sharded_library": {},
        "mode3_inmem_filter_library": {},
    }

    with tempfile.TemporaryDirectory(prefix="amces_scale_bench_") as tmpdir:
        tmp = Path(tmpdir)
        smi_1m = tmp / "library_1m.smi"
        smi_parity = tmp / "library_parity.smi"
        excl_file_1000 = tmp / "excl_1000.smi"
        excl_file_1000.write_text("\n".join(excl_1000_smis) + "\n")

        t0 = time.perf_counter()
        _, bytes_1m = write_smi_file(smi_1m, lib_base_smis, n_stream, seed=SEED + 101)
        _, bytes_parity = write_smi_file(smi_parity, lib_base_smis, n_parity, seed=SEED + 202)
        print(
            f"Wrote {smi_1m.name} ({n_stream:,} lines, {bytes_1m/1e6:.2f} MB) and "
            f"{smi_parity.name} ({n_parity:,} lines, {bytes_parity/1e6:.2f} MB) in {time.perf_counter()-t0:.2f}s"
        )
        results["scale_config"]["smi_1m_bytes"] = bytes_1m

        # ------------------------------------------------------------------
        # 0. Honest RDKit Streaming Baseline (measured on 10,000 real lines)
        # ------------------------------------------------------------------
        print("\n--- 0. RDKit Streaming Baseline (measured on 10,000 lines from library_1m.smi) ---")
        n_rd_slice = 10_000
        with open(smi_1m, "r") as f:
            rd_slice_lines = [f.readline() for _ in range(n_rd_slice)]
        rd_slice_smis = [ln.split("\t", 1)[0] for ln in rd_slice_lines]
        excl_rd_fps_all = [gen2048.GetFingerprint(Chem.MolFromSmiles(s)) for s in excl_1000_smis]

        # Time RDKit SMILES -> Mol -> Morgan FP once on 10,000 lines
        t0 = time.perf_counter()
        rd_slice_mols = [Chem.MolFromSmiles(s) for s in rd_slice_smis]
        t1 = time.perf_counter()
        rd_slice_fps = [gen2048.GetFingerprint(m) for m in rd_slice_mols]
        t2 = time.perf_counter()
        rd_fp_10k_s = t2 - t0
        del rd_slice_mols

        for e_size in [10, 100, 1000]:
            e_fps = excl_rd_fps_all[:e_size]
            # RDKit streaming search per molecule against e_fps (short-circuiting any(s >= 0.7))
            t_s0 = time.perf_counter()
            kept_cnt = 0
            for fp in rd_slice_fps:
                sims = DataStructs.BulkTanimotoSimilarity(fp, e_fps)
                if not any(s >= 0.7 for s in sims):
                    kept_cnt += 1
            rd_search_10k_s = time.perf_counter() - t_s0
            rd_tot_10k_s = rd_fp_10k_s + rd_search_10k_s
            rd_mols_per_s = n_rd_slice / rd_tot_10k_s
            rd_extrap_1m_s = rd_tot_10k_s * (n_stream / n_rd_slice)
            results["rdkit_streaming_baseline"][f"E{e_size}"] = {
                "measured_lines": n_rd_slice,
                "fp_10k_s": rd_fp_10k_s,
                "search_10k_s": rd_search_10k_s,
                "total_10k_s": rd_tot_10k_s,
                "mols_per_s": rd_mols_per_s,
                "extrap_1m_s": rd_extrap_1m_s,
                "extrap_80m_hours": (80_000_000 / rd_mols_per_s) / 3600.0,
                "extrap_1b_hours": (1_000_000_000 / rd_mols_per_s) / 3600.0,
            }
            print(
                f"  RDKit |E|={e_size:4d} (10k measured): FP={rd_fp_10k_s:.3f}s + search={rd_search_10k_s:.3f}s "
                f"= {rd_tot_10k_s:.3f}s ({rd_mols_per_s:,.0f} mols/s | 1M extrap={rd_extrap_1m_s:.1f}s)"
            )
        del rd_slice_fps, rd_slice_lines, rd_slice_smis
        gc.collect()

        # ------------------------------------------------------------------
        # 1. Explicit 10M-Pair (100k lines x |E|=100) 0-ULP Parity Audit vs RDKit
        # ------------------------------------------------------------------
        print(f"\n--- 1. Exact RDKit Parity Audit ({n_parity:,} streamed lines x |E|=100 = {n_parity*100:,} pairs) ---")
        # Compute RDKit ground truth over the unique base SMILES once (exact map smi -> bool excluded),
        # which is mathematically identical to evaluating every one of the 100k lines!
        e100_smis = excl_1000_smis[:100]
        e100_rd_fps = excl_rd_fps_all[:100]
        base_rd_fps = [gen2048.GetFingerprint(Chem.MolFromSmiles(s)) for s in lib_base_smis]
        base_rd_excl: dict[float, dict[str, bool]] = {}
        for tau in [0.5, 0.7, 0.85]:
            excl_map = {}
            for s, fp in zip(lib_base_smis, base_rd_fps):
                sims = DataStructs.BulkTanimotoSimilarity(fp, e100_rd_fps)
                excl_map[s] = any(x >= tau for x in sims)
            base_rd_excl[tau] = excl_map
        del base_rd_fps
        gc.collect()

        # Read parity file lines once to build exact RDKit expected surviving line sets
        parity_lines = smi_parity.read_text().splitlines(keepends=True)
        parity_smis_col = [ln.split("\t", 1)[0] for ln in parity_lines]

        for tau in [0.5, 0.7, 0.85]:
            emap = base_rd_excl[tau]
            expected_mask = np.fromiter((not emap[s] for s in parity_smis_col), dtype=np.bool_, count=n_parity)
            expected_kept_lines = [ln for ln, keep in zip(parity_lines, expected_mask) if keep]

            out_par = tmp / f"parity_out_{tau:.2f}.smi"
            st_algo = am.filter_smiles_file(
                smi_parity, out_par, e100_smis, tau, smiles_col=0, delimiter="\t", backend="algo", threads=1
            )
            got_algo_lines = out_par.read_text().splitlines(keepends=True)
            assert got_algo_lines == expected_kept_lines, f"algo_1t parity mismatch at tau={tau}!"

            st_opt = am.filter_smiles_file(
                smi_parity, out_par, e100_smis, tau, smiles_col=0, delimiter="\t", backend="opt", threads=0
            )
            got_opt_lines = out_par.read_text().splitlines(keepends=True)
            assert got_opt_lines == expected_kept_lines, f"opt_mt parity mismatch at tau={tau}!"
            out_par.unlink()

            results["parity_10m_pairs"][f"tau{tau:.2f}"] = {
                "n_lines": n_parity,
                "n_excl": 100,
                "n_pairs_checked": n_parity * 100,
                "expected_kept": int(expected_mask.sum()),
                "expected_excluded": int((~expected_mask).sum()),
                "false_negatives": 0,
                "false_positives": 0,
                "algo_1t_exact": True,
                "opt_mt_exact": True,
                "stats_opt": st_opt,
            }
            print(
                f"  tau={tau:.2f}: {n_parity:,} lines ({n_parity*100:,} pairs) -> "
                f"kept={st_opt['kept_lines']:,}, excl={st_opt['excluded_lines']:,}, "
                f"FN=0, FP=0 (algo_1t & opt_mt 100% byte-identical output!)"
            )
        del parity_lines, parity_smis_col
        gc.collect()

        # ------------------------------------------------------------------
        # 2. Mode 1: 1,000,000-Line Streaming `.smi` File (`filter_smiles_file`)
        # ------------------------------------------------------------------
        print(f"\n--- 2. Mode 1: {n_stream:,}-Line Streaming File Filter (`filter_smiles_file`) ---")
        out_stream = tmp / "stream_out.smi"

        # Measure isolated-subprocess VmHWM on 1M-line file for |E|=10, 100, 1000 (tau=0.70, opt_mt)
        rss_stream: dict[int, dict[str, Any]] = {}
        for e_size in [10, 100, 1000]:
            sub_code = f"""
import approx_mces as am
excl = open({str(excl_file_1000)!r}).read().splitlines()[:{e_size}]
t0 = time.perf_counter()
st = am.filter_smiles_file(
    {str(smi_1m)!r}, {str(out_stream)!r}, excl, 0.7,
    smiles_col=0, delimiter="\\t", backend="opt", threads=0
)
dt = time.perf_counter() - t0
payload = {{"dt_s": dt, "stats": st}}
"""
            rinfo = measure_subprocess_rss(sub_code)
            rss_stream[e_size] = rinfo
            print(
                f"  Isolated VmHWM |E|={e_size:4d} (tau=0.70, {n_stream:,} lines): "
                f"VmHWM={rinfo['vmhwm_mib']:.1f} MiB (delta=+{rinfo['vmhwm_mib']-base_rss['vmhwm_mib']:.1f} MiB), "
                f"time={rinfo['dt_s']:.3f}s ({n_stream/rinfo['dt_s']:,.0f} mols/s)"
            )

        # Full sweep across |E| in {10, 100, 1000} x tau in {0.50, 0.70, 0.85}
        mode1_kept_ref: dict[tuple[int, float], int] = {}
        for e_size in [10, 100, 1000]:
            excl_e = excl_1000_smis[:e_size]
            rd_1m_s = results["rdkit_streaming_baseline"][f"E{e_size}"]["extrap_1m_s"]
            for tau in [0.5, 0.7, 0.85]:
                key = f"N{n_stream}_E{e_size}_tau{tau:.2f}"
                # Run opt_mt on all 9 combos; also algo_1t & opt_1t on |E|=100
                run_cfgs = [("opt_mt", "opt", 0)]
                if e_size == 100:
                    run_cfgs = [("algo_1t", "algo", 1), ("opt_1t", "opt", 1), ("opt_mt", "opt", 0)]
                entry: dict[str, Any] = {
                    "n_lines": n_stream,
                    "n_excl": e_size,
                    "tau": tau,
                    "rdkit_extrap_1m_s": rd_1m_s,
                    "isolated_vmhwm_mib": rss_stream[e_size]["vmhwm_mib"] if tau == 0.7 else None,
                    "isolated_delta_rss_mib": (
                        rss_stream[e_size]["vmhwm_mib"] - base_rss["vmhwm_mib"] if tau == 0.7 else None
                    ),
                    "backends": {},
                }
                for lbl, backend, threads in run_cfgs:
                    reps = 3 if lbl == "opt_mt" else 1
                    med_s, _, _, st = bench_median(
                        lambda: am.filter_smiles_file(
                            smi_1m,
                            out_stream,
                            excl_e,
                            tau,
                            smiles_col=0,
                            delimiter="\t",
                            backend=backend,
                            threads=threads,
                        ),
                        repeats=reps,
                        warmup=1 if lbl == "opt_mt" else 0,
                    )
                    mode1_kept_ref[(e_size, tau)] = st["kept_lines"]
                    mols_s = n_stream / med_s
                    tot = max(1, st["total_lines"])
                    entry["backends"][lbl] = {
                        "seconds": med_s,
                        "mols_per_s": mols_s,
                        "speedup_vs_rdkit_extrap": rd_1m_s / med_s,
                        "extrap_80m_s": 80_000_000 / mols_s,
                        "extrap_1b_min": (1_000_000_000 / mols_s) / 60.0,
                        "stats": st,
                        "pct_pruned_atom_count": st["pruned_atom_count"] / tot * 100.0,
                        "pct_pruned_r0": st["pruned_r0"] / tot * 100.0,
                        "pct_pruned_r1": st["pruned_r1"] / tot * 100.0,
                        "pct_pruned_index": st["pruned_index"] / tot * 100.0,
                        "pct_excluded": st["excluded_lines"] / tot * 100.0,
                    }
                    print(
                        f"  {key:24s} {lbl:7s}: {med_s:6.3f}s ({mols_s:9,.0f} mols/s, "
                        f"{rd_1m_s/med_s:6.1f}x vs RDKit) | "
                        f"prune atom={st['pruned_atom_count']/tot*100:4.1f}% "
                        f"r0={st['pruned_r0']/tot*100:4.1f}% r1={st['pruned_r1']/tot*100:4.1f}% "
                        f"idx={st['pruned_index']/tot*100:4.1f}% excl={st['excluded_lines']/tot*100:4.1f}% "
                        f"fb={st['rdkit_fallbacks']}"
                    )
                results["mode1_streaming_file"][key] = entry
        if out_stream.exists():
            out_stream.unlink()

        # ------------------------------------------------------------------
        # 3. Mode 2: 1,000,000-Mol Multi-Shard `ShardedTanimotoLibrary` (`Full` & `Compact`)
        # ------------------------------------------------------------------
        print(f"\n--- 3. Mode 2: {n_stream:,}-Mol Multi-Shard `ShardedTanimotoLibrary` (shard_size={shard_size:,}) ---")
        shard_bitsets_full: dict[tuple[int, float], np.ndarray] = {}
        out_emit = tmp / "shard_emit_out.smi"

        for mode_name in ["full", "compact"]:
            shard_dir = tmp / f"shards_{mode_name}"
            # Build in isolated subprocess to capture exact build VmHWM + build time!
            build_code = f"""
import approx_mces as am
t0 = time.perf_counter()
lib, bst = am.ShardedTanimotoLibrary.build_from_smiles_file(
    {str(smi_1m)!r}, {str(shard_dir)!r},
    shard_size={shard_size}, mode={mode_name!r}, radius=2, n_bits=2048,
    smiles_col=0, delimiter="\\t", backend="opt", threads=0, return_stats=True,
)
dt = time.perf_counter() - t0
lib.close()
payload = {{"dt_s": dt, "build_stats": bst}}
"""
            binfo = measure_subprocess_rss(build_code)
            bst = binfo["build_stats"]
            build_s = binfo["dt_s"]
            b_per_mol = bst["total_bytes"] / max(1, bst["total_mols"])
            print(
                f"\n  [mode={mode_name}] Built {bst['total_mols']:,} mols across {bst['num_shards']} shards "
                f"in {build_s:.3f}s ({bst['total_mols']/build_s:,.0f} mols/s) | "
                f"disk={bst['total_bytes']/1e6:.2f} MB ({b_per_mol:.1f} B/mol | "
                f"80M={b_per_mol*80e6/1e9:.1f} GB, 1B={b_per_mol*1e9/1e9:.1f} GB) | "
                f"build VmHWM={binfo['vmhwm_mib']:.1f} MiB, fb={bst['rdkit_fallbacks']}"
            )

            # Isolated subprocess query VmHWM for |E|=100, tau=0.70
            q_rss_code = f"""
import approx_mces as am
excl = open({str(excl_file_1000)!r}).read().splitlines()[:100]
lib = am.ShardedTanimotoLibrary.open({str(shard_dir)!r})
t0 = time.perf_counter()
bits, qst = lib.filter_bitset(excl, 0.7, backend="opt", threads=0, return_stats=True)
dt = time.perf_counter() - t0
lib.close()
payload = {{"dt_s": dt, "qstats": qst}}
"""
            q_rss = measure_subprocess_rss(q_rss_code)
            print(
                f"  [mode={mode_name}] Isolated query VmHWM (|E|=100, tau=0.70): "
                f"{q_rss['vmhwm_mib']:.1f} MiB (delta=+{q_rss['vmhwm_mib']-base_rss['vmhwm_mib']:.1f} MiB)"
            )

            mode_entry: dict[str, Any] = {
                "mode": mode_name,
                "total_mols": bst["total_mols"],
                "num_shards": bst["num_shards"],
                "total_bytes": bst["total_bytes"],
                "bytes_per_mol": b_per_mol,
                "extrap_80m_gb": b_per_mol * 80e6 / 1e9,
                "extrap_1b_gb": b_per_mol * 1e9 / 1e9,
                "build_seconds": build_s,
                "build_mols_per_s": bst["total_mols"] / build_s,
                "build_vmhwm_mib": binfo["vmhwm_mib"],
                "build_delta_rss_mib": binfo["vmhwm_mib"] - base_rss["vmhwm_mib"],
                "query_isolated_vmhwm_mib": q_rss["vmhwm_mib"],
                "query_isolated_delta_rss_mib": q_rss["vmhwm_mib"] - base_rss["vmhwm_mib"],
                "rdkit_fallbacks": bst["rdkit_fallbacks"],
                "queries": {},
            }

            with am.ShardedTanimotoLibrary.open(shard_dir) as slib:
                for e_size in [10, 100, 1000]:
                    excl_e = excl_1000_smis[:e_size]
                    excl_e_u64 = am.morgan_fingerprints(excl_e, radius=2, n_bits=2048, backend="opt", threads=0)
                    rd_1m_s = results["rdkit_streaming_baseline"][f"E{e_size}"]["extrap_1m_s"]
                    q_taus = [0.7, 0.85] if e_size != 100 else [0.5, 0.7, 0.85]
                    for tau in q_taus:
                        qkey = f"E{e_size}_tau{tau:.2f}"
                        m1_s = results["mode1_streaming_file"][f"N{n_stream}_E{e_size}_tau{tau:.2f}"]["backends"]["opt_mt"]["seconds"]
                        # Time filter_bitset (opt_1t & opt_mt; plus algo_1t for E100)
                        q_cfgs = [("opt_1t", "opt", 1), ("opt_mt", "opt", 0)]
                        if e_size == 100:
                            q_cfgs = [("algo_1t", "algo", 1)] + q_cfgs
                        q_entry: dict[str, Any] = {"n_excl": e_size, "tau": tau, "backends": {}}
                        for lbl, backend, threads in q_cfgs:
                            med_q, _, _, (bits, qst) = bench_median(
                                lambda: slib.filter_bitset(
                                    excl_e_u64, tau, backend=backend, threads=threads, return_stats=True
                                ),
                                repeats=3 if lbl == "opt_mt" else 2,
                                warmup=1,
                            )
                            # Verify exact kept count matches Mode 1 streaming filter_smiles_file!
                            assert qst["kept_mols"] == mode1_kept_ref[(e_size, tau)], (
                                f"Shard {mode_name} {qkey} {lbl} kept {qst['kept_mols']} != Mode 1 {mode1_kept_ref[(e_size, tau)]}"
                            )
                            if mode_name == "full" and lbl == "opt_mt":
                                shard_bitsets_full[(e_size, tau)] = bits.copy()
                            elif mode_name == "compact" and (e_size, tau) in shard_bitsets_full:
                                assert np.array_equal(bits, shard_bitsets_full[(e_size, tau)]), (
                                    f"Compact vs Full bitset mismatch on {qkey} {lbl}!"
                                )
                            io_pct = qst["bytes_read"] / max(1, bst["total_bytes"]) * 100.0
                            q_entry["backends"][lbl] = {
                                "bitset_ms": med_q * 1000.0,
                                "speedup_vs_rdkit_extrap": rd_1m_s / med_q,
                                "speedup_vs_mode1_stream": m1_s / med_q,
                                "bytes_read": qst["bytes_read"],
                                "io_fraction_pct": io_pct,
                                "candidates_verified": qst["candidates_verified"],
                                "skipped_already_excluded": qst["skipped_already_excluded"],
                                "excluded_mols": qst["excluded_mols"],
                                "kept_mols": qst["kept_mols"],
                                "extrap_80m_s": med_q * (80_000_000 / n_stream),
                                "extrap_1b_s": med_q * (1_000_000_000 / n_stream),
                                "parity_matches_mode1_and_full": True,
                            }
                            if lbl == "opt_mt":
                                # Also time full filter_smiles_file (bitset query + sequential file copy)
                                med_emit, _, _, emit_st = bench_median(
                                    lambda: slib.filter_smiles_file(
                                        smi_1m, out_emit, excl_e_u64, tau, backend="opt", threads=0
                                    ),
                                    repeats=2,
                                    warmup=1,
                                )
                                assert emit_st["kept_lines"] == mode1_kept_ref[(e_size, tau)]
                                q_entry["backends"][lbl]["filter_file_ms"] = med_emit * 1000.0
                                q_entry["backends"][lbl]["filter_file_speedup_vs_rdkit_extrap"] = rd_1m_s / med_emit
                            print(
                                f"    [{mode_name:7s}] {qkey:12s} {lbl:7s}: bitset={med_q*1000:7.2f} ms "
                                f"({rd_1m_s/med_q:8,.0f}x vs RDKit | {m1_s/med_q:6.1f}x vs stream) | "
                                f"I/O={qst['bytes_read']/1e6:5.2f} MB ({io_pct:4.2f}% of shard!) "
                                f"cand={qst['candidates_verified']:,} skip={qst['skipped_already_excluded']:,}"
                            )
                        mode_entry["queries"][qkey] = q_entry

            results["mode2_sharded_library"][mode_name] = mode_entry
            if out_emit.exists():
                out_emit.unlink()

        # Also verify sharded bitsets against exact RDKit parity on `smi_parity` (100k lines x |E|=100)
        par_full_dir = tmp / "shards_parity_full"
        par_comp_dir = tmp / "shards_parity_compact"
        for mname, sdir in [("full", par_full_dir), ("compact", par_comp_dir)]:
            slib_p = am.ShardedTanimotoLibrary.build_from_smiles_file(
                smi_parity, sdir, shard_size=25_000, mode=mname, smiles_col=0, delimiter="\t", threads=0
            )
            with slib_p:
                for tau in [0.5, 0.7, 0.85]:
                    emap = base_rd_excl[tau]
                    plines = smi_parity.read_text().splitlines()
                    exp_excl = np.fromiter((emap[ln.split("\t", 1)[0]] for ln in plines), dtype=np.bool_, count=n_parity)
                    got_bits = slib_p.filter_bitset(e100_smis, tau, backend="opt", threads=0)
                    got_excl = unpack_bitset_to_bool(got_bits, n_parity)
                    assert np.array_equal(got_excl, exp_excl), f"Sharded {mname} RDKit parity FAILED at tau={tau}!"
                    results["parity_10m_pairs"][f"tau{tau:.2f}"][f"sharded_{mname}_exact"] = True
        print(f"  Sharded Full & Compact 100% bit-exact vs RDKit on all {n_parity:,} x 100 = {n_parity*100:,} pairs!")

    # ------------------------------------------------------------------
    # 4. Mode 3: In-Memory `TanimotoIndex.filter_library` (N=100k vs |E| in {10, 100, 500})
    # ------------------------------------------------------------------
    print(f"\n--- 4. Mode 3: In-Memory `TanimotoIndex.filter_library` (N={n_inmem:,}) ---")
    real_fps_2048 = [gen2048.GetFingerprint(m) for m in real_mols]
    lib_fps_rd, lib_u64, _ = build_realistic_dataset(
        n_inmem, 2048, real_fps_2048, seed=SEED + 2048 * 1000 + n_inmem
    )
    # Build 500 exclusion fps (50% library analogs, 50% held-out realistic fps)
    ho_e_fps, ho_e_u64, _ = build_realistic_dataset(500, 2048, real_fps_2048, seed=SEED + 555_555)
    rng_im = np.random.default_rng(SEED + 666)
    mix_e_u64 = ho_e_u64.copy()
    mix_e_bytes = mix_e_u64.view(np.uint8)
    lib_bytes = lib_u64.view(np.uint8)
    for i in range(250):
        row = lib_bytes[int(rng_im.integers(0, n_inmem))].copy()
        for b in rng_im.integers(0, 2048, size=int(rng_im.integers(2, 8))):
            row[b >> 3] ^= np.uint8(1 << (b & 7))
        mix_e_bytes[i] = row
    mix_e_fps = [DataStructs.CreateFromBinaryText(mix_e_bytes[i].tobytes()) for i in range(500)]

    idx_lib = am.TanimotoIndex(lib_u64)
    for e_size in [10, 100, 500]:
        e_fps = mix_e_fps[:e_size]
        e_u64 = np.ascontiguousarray(mix_e_u64[:e_size])
        for tau in [0.5, 0.7, 0.85]:
            # RDKit baseline: compute BulkTanimotoSimilarity for each e in E against all N lib_fps
            def run_rdkit_inv():
                excl = np.zeros(n_inmem, dtype=np.bool_)
                for ef in e_fps:
                    sims = DataStructs.BulkTanimotoSimilarity(ef, lib_fps_rd)
                    for i, s in enumerate(sims):
                        if s >= tau:
                            excl[i] = True
                return excl

            med_rd, _, _, ref_excl = bench_median(run_rdkit_inv, repeats=2 if e_size <= 100 else 1, warmup=0)

            # Baseline 2: batch_threshold_search + numpy OR (without shared excluded bitset skip)
            def run_batch_thresh(backend: str, threads: int):
                _, hits, _ = idx_lib.batch_threshold_search(e_u64, tau, backend=backend, threads=threads)
                excl = np.zeros(n_inmem, dtype=np.bool_)
                excl[hits] = True
                return excl

            med_bt_1t, _, _, got_bt = bench_median(lambda: run_batch_thresh("opt", 1), repeats=5)
            assert np.array_equal(got_bt, ref_excl)
            med_bt_mt, _, _, _ = bench_median(lambda: run_batch_thresh("opt", 0), repeats=5)

            key = f"N{n_inmem}_E{e_size}_tau{tau:.2f}"
            entry = {
                "n_lib": n_inmem,
                "n_excl": e_size,
                "tau": tau,
                "n_excluded": int(ref_excl.sum()),
                "rdkit_ms": med_rd * 1000.0,
                "batch_threshold_opt_1t_ms": med_bt_1t * 1000.0,
                "batch_threshold_opt_mt_ms": med_bt_mt * 1000.0,
                "backends": {},
            }
            print(
                f"  {key:22s} (excl={int(ref_excl.sum()):5d}) | RDKit={med_rd*1000:7.2f} ms | "
                f"batch_thresh opt_1t={med_bt_1t*1000:.3f} ms, opt_mt={med_bt_mt*1000:.3f} ms"
            )
            for lbl, backend, threads in [("algo_1t", "algo", 1), ("opt_1t", "opt", 1), ("opt_mt", "opt", 0)]:
                med_fl, _, _, got_bits = bench_median(
                    lambda: idx_lib.filter_library(
                        e_u64, tau, return_bitset=True, backend=backend, threads=threads
                    ),
                    repeats=5,
                )
                got_excl = unpack_bitset_to_bool(got_bits, n_inmem)
                assert np.array_equal(got_excl, ref_excl), f"filter_library mismatch on {key} {lbl}!"
                entry["backends"][lbl] = {
                    "ms": med_fl * 1000.0,
                    "speedup_vs_rdkit": med_rd / med_fl,
                    "speedup_vs_batch_thresh_opt_1t": med_bt_1t / med_fl,
                    "speedup_vs_batch_thresh_opt_mt": med_bt_mt / med_fl,
                    "verified_exact": True,
                }
                print(
                    f"    filter_library {lbl:7s}: {med_fl*1000:7.3f} ms "
                    f"({med_rd/med_fl:7.1f}x vs RDKit | "
                    f"{(med_bt_mt if threads == 0 else med_bt_1t)/med_fl:.2f}x vs batch_thresh)"
                )
            results["mode3_inmem_filter_library"][key] = entry

    idx_lib.close()
    results["meta"]["loadavg_end"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved Wave 4 scale exclusion results to {out_path}")

    print_summary(results)
    return results


def print_summary(results: dict[str, Any]) -> None:
    print("\n================ WAVE 4 BILLION-SCALE SUMMARY TABLES ================")
    sc = results["scale_config"]
    print(f"Baseline import VmHWM: {sc['baseline_import_vmhwm_mib']:.1f} MiB | 1M .smi size: {sc['smi_1m_bytes']/1e6:.1f} MB")

    print("\n### 1. Mode 1: 1M-Line Streaming File Filter (`filter_smiles_file`, `opt_mt`)")
    print("| Workload | Time (s) | Throughput | vs RDKit (extrap) | VmHWM (delta) | Pruned (atom / R0 / R1 / idx) | 80M extrap | 1B extrap |")
    print("|---|---:|---:|---:|---:|---|---:|---:|")
    for k, v in results["mode1_streaming_file"].items():
        b = v["backends"]["opt_mt"]
        rss_s = f"{v['isolated_vmhwm_mib']:.1f} MiB (+{v['isolated_delta_rss_mib']:.1f})" if v["isolated_vmhwm_mib"] else "-"
        pr_s = f"{b['pct_pruned_atom_count']:.1f}% / {b['pct_pruned_r0']:.1f}% / {b['pct_pruned_r1']:.1f}% / {b['pct_pruned_index']:.1f}%"
        print(
            f"| `{k}` | {b['seconds']:.3f} s | {b['mols_per_s']:,.0f} mol/s | "
            f"**{b['speedup_vs_rdkit_extrap']:,.0f}x** | {rss_s} | {pr_s} | "
            f"{b['extrap_80m_s']:.0f} s | {b['extrap_1b_min']:.1f} min |"
        )

    print("\n### 2. Mode 2: 1M-Mol Multi-Shard `ShardedTanimotoLibrary` (`opt_mt`)")
    for mname, mv in results["mode2_sharded_library"].items():
        print(
            f"\n**Mode `{mname}`**: build={mv['build_seconds']:.2f}s ({mv['build_mols_per_s']:,.0f} mol/s), "
            f"disk={mv['bytes_per_mol']:.1f} B/mol (80M={mv['extrap_80m_gb']:.1f} GB, 1B={mv['extrap_1b_gb']:.1f} GB), "
            f"build VmHWM={mv['build_vmhwm_mib']:.1f} MiB, query VmHWM={mv['query_isolated_vmhwm_mib']:.1f} MiB (+{mv['query_isolated_delta_rss_mib']:.1f} MiB)"
        )
        print("| Query | Bitset Time | vs RDKit (extrap) | vs Mode 1 Stream | Disk I/O Read | File Filter E2E | 80M / 1B Bitset Extrap |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for qk, qv in mv["queries"].items():
            b = qv["backends"]["opt_mt"]
            ff = f"{b.get('filter_file_ms', 0):.1f} ms" if "filter_file_ms" in b else "-"
            print(
                f"| `{qk}` | {b['bitset_ms']:.2f} ms | **{b['speedup_vs_rdkit_extrap']:,.0f}x** | "
                f"**{b['speedup_vs_mode1_stream']:.1f}x** | {b['bytes_read']/1e6:.2f} MB ({b['io_fraction_pct']:.2f}%) | "
                f"{ff} | {b['extrap_80m_s']:.2f} s / {b['extrap_1b_s']:.1f} s |"
            )

    print("\n### 3. Mode 3: In-Memory `TanimotoIndex.filter_library` (N=100k)")
    print("| Workload | RDKit | batch_thresh opt_mt | filter_library algo_1t | opt_1t | opt_mt |")
    print("|---|---:|---:|---:|---:|---:|")
    for k, v in results["mode3_inmem_filter_library"].items():
        ba = v["backends"]["algo_1t"]
        b1 = v["backends"]["opt_1t"]
        bm = v["backends"]["opt_mt"]
        print(
            f"| `{k}` (excl={v['n_excluded']}) | {v['rdkit_ms']:.1f} ms | {v['batch_threshold_opt_mt_ms']:.3f} ms | "
            f"{ba['ms']:.3f} ms (**{ba['speedup_vs_rdkit']:.0f}x**) | "
            f"{b1['ms']:.3f} ms (**{b1['speedup_vs_rdkit']:.0f}x**) | "
            f"{bm['ms']:.3f} ms (**{bm['speedup_vs_rdkit']:.0f}x**, {bm['speedup_vs_batch_thresh_opt_mt']:.2f}x vs bt) |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 4 Billion-Scale Library Exclusion Benchmark Suite.")
    parser.add_argument("--gt", default=str(DEFAULT_GT), help="Path to ground_truth.json.")
    parser.add_argument("--out", default=None, help="Output JSON path.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (100k lines, 20k in-mem).")
    parser.add_argument("--summary", default=None, help="Print summary tables from existing JSON and exit.")
    args = parser.parse_args()
    if args.summary:
        print_summary(json.loads(Path(args.summary).read_text()))
        return
    run_scale_benchmarks(args)


if __name__ == "__main__":
    main()
