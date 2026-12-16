#!/usr/bin/env python3
"""
Continuous >=1,000,000,000 (1B+) Pair 0-ULP Bit-for-Bit Parity Verifier
against live RDKit 2026.09.3 (`benchmarks/verify_1b_parity.py`).

Zero sampling, zero shortcuts — EVERY SINGLE float64 Tanimoto score and EVERY
SINGLE exclusion decision is compared bit-for-bit against live RDKit:

  1. Corpus generation: N = 50,000 genuinely unique, canonical-deduplicated
     chemically diverse valid SMILES built from `benchmarks/ground_truth.json`
     plus combinatorial scaffolds (fused/bridged/spiro heteroaromatics,
     exocyclic carbonyls, macrocycles, salts, isotopes, charged functional
     groups) emitted in a mix of canonical (~60%), randomized non-canonical
     (~25%), and Kekule (~15%) SMILES representations.
     - Verifies 50,000 / 50,000 Morgan 2048b FPs bit-for-bit against RDKit
       and reports exact native Rust fast-path vs RDKit fallback counts.

  2. Suite A — Exact 0-ULP Float64 Tanimoto Parity across ALL 1,249,975,000
     distinct unordered pairs (full upper triangle i < j of N = 50,000):
     - Streams continuously in chunks of Q = 500 queries against live RDKit
       `DataStructs.BulkTanimotoSimilarity(rd_fps[i], rd_fps[i+1:])`.
     - Asserts `np.array_equal` (0 ULP, `max_abs_err == 0.0`) for EVERY single
       pair in `opt_mt` (and periodic `algo_1t` spot-checks), plus exact
       `threshold_search` (tau in {0.50, 0.70, 0.85}) and `topk_search`
       (k in {10, 100}) parity in every chunk.

  3. Suite B — Billion-Scale Exclusion Parity (>= 2,000,000,000 `(L, E)` pairs):
     - Verifies `FN == 0, FP == 0` against live RDKit across:
         * 100,000-line file (50k unique + 50k randomized non-canon + injected
           `NeedsFallback` exotics) x |E| = 1,000 across `filter_smiles_file`
           (`opt_mt` & `algo_1t`, `strict=False/True`, `tau in {0.50, 0.70, 0.85}`),
           `ShardedTanimotoLibrary` (`full` & `compact`, 5 shards), and
           `TanimotoIndex.filter_library`.
         * Additional multi-radius / multi-width sweeps (`r=1, 1024b` and
           `r=3, 2048b`) on 50,000 x 1,000 across streaming & sharded engines.
     - All temporary `.smi`/shard files live inside `tempfile.TemporaryDirectory`
       and are deleted cleanly on exit.

Usage:
  .venv/bin/python -u benchmarks/verify_1b_parity.py --out benchmarks/parity_1b_results.json
  .venv/bin/python -u benchmarks/verify_1b_parity.py --n-unique 2000 --out /tmp/smoke_1b.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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

from bench_tanimoto import (  # noqa: E402
    DEFAULT_GT,
    SEED,
    get_system_metadata,
    load_real_molecules,
    pack_rdkit_fps_u64,
)

# Diverse medicinal-chemistry, heteroaromatic, fused, bridged, spiro & macrocycle scaffolds
EXTRA_SCAFFOLDS = [
    "c1ccccc1",
    "c1ccncc1",
    "c1cncnc1",
    "c1cnccn1",
    "c1ccnnc1",
    "c1cc[nH]c1",
    "c1ccoc1",
    "c1ccsc1",
    "c1c[nH]cn1",
    "c1c[nH]nc1",
    "c1cocn1",
    "c1cscn1",
    "c1nnc[nH]1",
    "c1nnn[nH]1",
    "c1ccc2ccccc2c1",
    "c1ccc2[nH]ccc2c1",
    "c1ccc2occc2c1",
    "c1ccc2sccc2c1",
    "c1ccc2[nH]cnc2c1",
    "c1ccc2ncccc2c1",
    "c1ccc2cnccc2c1",
    "c1cnc2[nH]cnc2n1",
    "O=c1cccc[nH]1",
    "O=c1cc[nH]cc1",
    "O=c1ccc2ccccc2o1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "c1ccc2c(c1)[nH]c1ccccc12",
    "c1ccc2nc3ccccc3cc2c1",
    "C12CC3CC(C1)CC(C2)C3",
    "C1CC2CCC1C2",
    "C12C3C4C1C5C2C3C45",
    "C1CCC2(CC1)CCCCC2",
    "C1CCN(CC1)c2ccccc2",
    "C1COCCN1c2cccnc2",
    "c1ccccc1-c2ccccc2",
    "c1ccccc1Cc2ccccc2",
    "c1ccccc1S(=O)(=O)Nc2ccccc2",
    "c1ccccc1C(=O)Nc2cccnc2",
    "O=C1CCCCCCCCCCC1",
    "O=C1OCCCCCCCCCCCCCC1",
    "C1CCOCCOCCOCCOCCO1",
    "O=C1NC(=O)NC(=O)C1",
    "c1ccc2c(c1)oc1ccccc12",
    "c1ccc2c(c1)sc1ccccc12",
    "c1cc2ccccc2c2ccccc12",
]

# Diverse substituents / functional groups (attachment atom index 0)
DIVERSE_SUBSTS = [
    "C", "CC", "CCC", "C(C)C", "C(C)(C)C", "CC(C)C",
    "F", "Cl", "Br", "I",
    "O", "OC", "OCC", "OC(C)C", "OC(F)(F)F",
    "N", "NC", "NCC", "N(C)C", "NC(=O)C", "NS(=O)(=O)C",
    "C#N", "C=C", "C=CC", "C#C", "C#CC",
    "C(=O)C", "C(=O)O", "C(=O)[O-]", "C(=O)OC", "C(=O)N", "C(=O)NC", "C(=O)N(C)C",
    "C(F)(F)F", "CF", "C(F)F", "CO", "COC", "CN", "CCl",
    "S(=O)(=O)C", "S(=O)(=O)N", "S(=O)C", "SC", "S",
    "[N+](=O)[O-]", "P(=O)(OC)OC", "B(O)O", "[Si](C)(C)C",
    "c1ccccc1", "c1ccc(F)cc1", "c1ccc(Cl)cc1", "c1ccc(OC)cc1",
    "c1ccncc1", "c1ccoc1", "c1ccsc1", "c1c[nH]cn1",
    "C1CC1", "C1CCC1", "C1CCCC1", "C1CCCCC1", "C1CCNCC1", "C1CCOCC1",
]

# Exotic fallback & special RDKit edge cases injected into corpus & Suite B
# Includes all valid corner-case classes discovered in adversarial red-teaming (#98, #100).
EXOTIC_VALID_SMIS = [
    "",
    "C",
    "O",
    "[Na+]",
    "[Cl-]",
    "[Fe+2]",
    "[13CH4]",
    "[14CH4]",
    "[2H]C",
    "[15NH3]",
    "[37Cl-]",
    "[81Br-]",
    "[H]/N=C/C",
    "[H][H]",
    "CCO.[Na+].[Cl-]",
    "CC(=O)[O-].[K+]",
    "[NH3]->[Pt](Cl)(Cl)<-[NH3]",
    "C~C",
    "[#6]CO",
    "CCO |r|",
    "C[C@H](F)Cl |&1:1|",
    "C1=CC=COC=CC=C1",
    "C1=CC=CSC=CC=C1",
    "C=C1N2C=CC=CN1C=C2",
    "C1=CC=C2C=CC=CC(=C1)C=C2",
    "C1=CC=C2C(=C1)C=C1C=C2O1",
    "C" * 70,
    "C1" + "C" * 64 + "1",
    "C1" + "C" * 130 + "1",
    # #98 Bug 2: RDKit cleanUp charge-separation for I(=O) and unsaturated P(=O)
    "I(=O)O",
    "I(=O)(=O)O",
    "I(=O)[O-]",
    "I(=O)(=O)[O-]",
    "O=P1=CC=CC=C1",
    # #98 Bug 3: Charged C/Si aromatic rings
    "[SiH-]1C=CC=C1",
    "[SiH+]1C=CC=CC=C1",
    "[C-]1=CC=CC=C1",
    "[Si-]1=CC=CC=C1",
    "[C+]1=C[C+]=C1",
    "[Si+]1=C[Si+]=C1",
    "O=C1[C+]=C[C+]=C1",
    "C=[N+]1C=C[C+]=C1",
    "C=[N+]1C=C[Si+]=C1",
    # #98 Bug 4: Exocyclic =C/=N on aromatic [N+]
    "C=[N+]1C=C[N+](=C)C=C1",
    "C=[N+]1[C+]=C[O+]=P1",
    # #100 Bug 5: Directional [H] with and without incident double bond
    "[H]/C=C",
    "[H]/N=C",
    "[H]/N=N",
    "[H]/C=C=C",
    "[H]/C#C",
    "[H]/C#CC",
    "c1cc[n](/[H])c1",
    "c1ccc(/[H])cc1",
    "[H]/c1ccccc1",
    "[H]/C",
    # #98 Bug 1 valid single-digit zero bracket syntax & #107 max valid atom-map
    "[CH0]",
    "[C+0]",
    "[C-0]",
    "[C:0]",
    "[0C]",
    "[C:2147483639]",
]

# Full explicit #98/#100/#107 adversarial corner-case regression lists (tested directly
# even when canonical forms overlap existing corpus molecules)
ADVERSARIAL_VALID_PROBES = [
    # Bug 1 valid single-digit zero forms & #107 max valid RDKit atom-map (2_147_483_639)
    "[CH0]", "[C+0]", "[C-0]", "[C:0]", "[0C]", "[C:2147483639]",
    # Bug 2 cleanUp I(=O) / unsaturated P(=O)
    "I(=O)O", "I(=O)(=O)O", "I(=O)[O-]", "I(=O)(=O)[O-]", "O=P1=CC=CC=C1",
    # Bug 3 charged C/Si aromaticity
    "[SiH-]1C=CC=C1", "[SiH+]1C=CC=CC=C1", "[C-]1=CC=CC=C1", "[Si-]1=CC=CC=C1",
    "[C+]1=C[C+]=C1", "[Si+]1=C[Si+]=C1", "O=C1[C+]=C[C+]=C1",
    "C=[N+]1C=C[C+]=C1", "C=[N+]1C=C[Si+]=C1",
    # Bug 4 exocyclic =C/=N on [N+]
    "C=[N+]1C=C[N+](=C)C=C1", "C=[N+]1[C+]=C[O+]=P1",
    # Bug 5 directional [H] retention vs stripping
    "[H]/C", "[H]/C#C", "[H]/C#CC", "c1cc[n](/[H])c1", "c1ccc(/[H])cc1",
    "[H]/c1ccccc1", "[H]/C=C", "[H]/N=C", "[H]/N=N", "[H]/C=C=C",
]

ADVERSARIAL_INVALID_PROBES = [
    "[CH01]", "[CH02]", "[BH02-]", "B1[BH02-]-[C+]=[O+]1",
    "[Fe+02]", "[O-01]", "[C:01]", "[013C]",
    # #107 RDKit lexer atom-map overflow boundary (>= 2_147_483_640)
    "[C:2147483640]", "[C:2147483647]", "[cH:2147483640]1ccccc1",
]


def generate_diverse_unique_corpus(
    real_smis: list[str],
    real_mols: list[Chem.Mol],
    target_n: int,
    *,
    seed: int = SEED,
) -> tuple[list[str], list[DataStructs.ExplicitBitVect], set[str], dict[str, int]]:
    """Build `target_n` 100%-canonical-deduplicated valid diverse SMILES + their
    live RDKit Morgan(r=2, 2048b) ExplicitBitVects at low constant RAM (keeps
    only a bounded 4,000-mol seed pool instead of 50k C++ Mol objects)."""
    rng = np.random.default_rng(seed)
    gen2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    subst_mols = [Chem.MolFromSmiles(s) for s in DIVERSE_SUBSTS]
    subst_mols = [m for m in subst_mols if m is not None]

    seen_canon: set[str] = set()
    smis_out: list[str] = []
    rd_fps_out: list[DataStructs.ExplicitBitVect] = []
    # Bounded pool of (Mol, valid_sites) for combinatorial 1/2/3-point expansion (<= 4,000 Mols = ~80 MB max)
    expand_pool: list[tuple[Chem.Mol, list[int]]] = []
    max_pool = 4_000
    rep_counts = {"canonical": 0, "random_non_canon": 0, "kekule": 0, "exotic": 0}

    def add_mol(mol: Chem.Mol, forced_smi: str | None = None, is_exotic: bool = False) -> bool:
        try:
            csmi = Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            return False
        if csmi in seen_canon:
            return False
        if forced_smi is not None:
            m_chk = Chem.MolFromSmiles(forced_smi)
            if m_chk is None or Chem.MolToSmiles(m_chk, canonical=True) != csmi:
                return False
            smi = forced_smi
            rep_counts["exotic" if is_exotic else "canonical"] += 1
            mol_final = m_chk
        else:
            r = rng.random()
            if r < 0.25 and mol.GetNumAtoms() > 1:
                smi = Chem.MolToSmiles(mol, doRandom=True)
                rep_counts["random_non_canon"] += 1
            elif r < 0.40 and mol.GetNumAtoms() > 1:
                try:
                    m_cp = Chem.Mol(mol)
                    Chem.Kekulize(m_cp, clearAromaticFlags=True)
                    smi = Chem.MolToSmiles(m_cp, kekuleSmiles=True)
                    if Chem.MolFromSmiles(smi) is None:
                        smi = csmi
                        rep_counts["canonical"] += 1
                    else:
                        rep_counts["kekule"] += 1
                except Exception:
                    smi = csmi
                    rep_counts["canonical"] += 1
            else:
                smi = csmi
                rep_counts["canonical"] += 1
            mol_final = Chem.MolFromSmiles(smi)
            if mol_final is None:
                return False
        seen_canon.add(csmi)
        smis_out.append(smi)
        rd_fps_out.append(gen2048.GetFingerprint(mol_final))
        if len(expand_pool) < max_pool and 2 <= mol_final.GetNumAtoms() <= 46:
            sites = [
                a.GetIdx()
                for a in mol_final.GetAtoms()
                if a.GetAtomicNum() in (6, 7) and a.GetTotalNumHs() >= 1
            ]
            if sites:
                expand_pool.append((mol_final, sites))
        return True

    # 1. All real ground_truth.json molecules
    for s, m in zip(real_smis, real_mols):
        add_mol(m, forced_smi=s)

    # 2. Extra diverse scaffolds
    for s in EXTRA_SCAFFOLDS:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            add_mol(m)

    # 3. Exotic valid edge cases
    for s in EXOTIC_VALID_SMIS:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            add_mol(m, forced_smi=s, is_exotic=True)

    # Combinatorial expansion up to target_n (1/2/3-point analogues + occasional salt/isotope)
    salts = [".[Na+]", ".[Cl-]", ".[K+]"]
    attempts = 0
    max_attempts = target_n * 12
    while len(smis_out) < target_n and attempts < max_attempts:
        attempts += 1
        bm, sites = expand_pool[int(rng.integers(0, len(expand_pool)))]
        site = int(sites[int(rng.integers(0, len(sites)))])
        sub = subst_mols[int(rng.integers(0, len(subst_mols)))]
        combo = Chem.CombineMols(bm, sub)
        rw = Chem.RWMol(combo)
        rw.AddBond(site, bm.GetNumAtoms(), Chem.BondType.SINGLE)
        try:
            mol_new = rw.GetMol()
            Chem.SanitizeMol(mol_new)
            u_sp = rng.random()
            if u_sp < 0.004 and mol_new.GetNumAtoms() >= 3:
                rw2 = Chem.RWMol(mol_new)
                a0 = rw2.GetAtomWithIdx(0)
                if a0.GetAtomicNum() == 6:
                    a0.SetIsotope(int(rng.choice([13, 14])))
                elif a0.GetAtomicNum() == 7:
                    a0.SetIsotope(15)
                elif a0.GetAtomicNum() == 17:
                    a0.SetIsotope(37)
                mol_new = rw2.GetMol()
                Chem.SanitizeMol(mol_new)
            elif u_sp < 0.012:
                s_salt = Chem.MolToSmiles(mol_new, canonical=True) + salts[int(rng.integers(0, len(salts)))]
                m_salt = Chem.MolFromSmiles(s_salt)
                if m_salt is not None:
                    mol_new = m_salt
            add_mol(mol_new)
        except Exception:
            continue

    if len(smis_out) < target_n:
        raise RuntimeError(f"Generated only {len(smis_out)} < {target_n} unique SMILES")
    del expand_pool
    gc.collect()
    return smis_out[:target_n], rd_fps_out[:target_n], seen_canon, rep_counts


def unpack_bitset(bits: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.bool_)
    return np.unpackbits(bits.view(np.uint8), bitorder="little")[:n].astype(np.bool_, copy=False)


def run_1b_parity(args: argparse.Namespace) -> dict[str, Any]:
    import approx_mces as am

    t_global = time.perf_counter()
    meta = get_system_metadata()
    n_unique = args.n_unique
    n_excl = args.n_excl
    chunk_q = args.chunk_q

    print("=== Continuous >= 1,000,000,000 (1B+) Pair Live-RDKit 0-ULP Parity Suite ===")
    print(f"Python {meta['python_version']} | RDKit {meta['rdkit_version']} | NumPy {meta['numpy_version']}")
    print(f"CPU: {meta['cpu_model']} ({meta['cpu_count']} logical)")
    print(f"Target: N={n_unique:,} unique SMILES -> {n_unique*(n_unique-1)//2:,} distinct upper-tri pairs + Suite B exclusion")

    real_smis, real_mols = load_real_molecules(Path(args.gt))

    # ------------------------------------------------------------------
    # Step 1: Generate N=50,000 unique diverse SMILES + live RDKit 2048b FPs
    # ------------------------------------------------------------------
    print(f"\n[Step 1] Generating {n_unique:,} unique chemically diverse SMILES...")
    t0 = time.perf_counter()
    smis, rd_fps_2048, lib_canon_set, rep_counts = generate_diverse_unique_corpus(
        real_smis, real_mols, n_unique, seed=SEED
    )
    t_gen = time.perf_counter() - t0
    print(
        f"  Generated {len(smis):,} canonical-unique valid SMILES in {t_gen:.2f}s | reps={rep_counts}"
    )

    # Verify 50,000 / 50,000 Morgan 2048b FPs bit-for-bit against live RDKit!
    print(f"\n[Step 2] Verifying {n_unique:,}/{n_unique:,} Morgan 2048b FPs bit-for-bit vs live RDKit...")
    rd_u64_2048 = pack_rdkit_fps_u64(rd_fps_2048, 2048)

    t_am_fp0 = time.perf_counter()
    am_u64_2048, fp_stats_opt = am.morgan_fingerprints(
        smis, radius=2, n_bits=2048, backend="opt", threads=0, return_stats=True
    )
    t_am_fp = time.perf_counter() - t_am_fp0
    if not np.array_equal(am_u64_2048, rd_u64_2048):
        bad = [i for i in range(n_unique) if not np.array_equal(am_u64_2048[i], rd_u64_2048[i])]
        raise AssertionError(
            f"FP MISMATCH on {len(bad)}/{n_unique} mols! first={bad[0]} smi={smis[bad[0]]!r}"
        )

    # Also verify pure scalar `algo_1t` on a 5,000-mol strided sample (including all real & exotic mols)
    algo_idx = list(range(min(500, n_unique))) + list(range(500, n_unique, max(1, (n_unique - 500) // 4500)))
    algo_smis = [smis[i] for i in algo_idx]
    am_u64_algo, fp_stats_algo = am.morgan_fingerprints(
        algo_smis, radius=2, n_bits=2048, backend="algo", threads=1, return_stats=True
    )
    if not np.array_equal(am_u64_algo, rd_u64_2048[algo_idx]):
        bad = [algo_idx[k] for k in range(len(algo_idx)) if not np.array_equal(am_u64_algo[k], rd_u64_2048[algo_idx[k]])]
        raise AssertionError(f"ALGO FP MISMATCH! first={bad[0]} smi={smis[bad[0]]!r}")

    native_pct = fp_stats_opt["native"] / n_unique * 100.0
    print(
        f"  FP parity PASS: {n_unique:,}/{n_unique:,} bit-exact (0 diffs) | "
        f"native={fp_stats_opt['native']:,} ({native_pct:.2f}%), fallback={fp_stats_opt['fallback']} | "
        f"opt_mt={t_am_fp*1000:.1f} ms | algo_1t sample ({len(algo_idx):,}) 0 diffs!"
    )
    del rd_u64_2048, am_u64_algo
    gc.collect()

    # Step 2b: Explicit #98/#100 corner-case regression gate (valid + invalid grammar probes)
    for r_p, nb_p in ((2, 2048), (1, 1024), (3, 2048)):
        gen_p = rdFingerprintGenerator.GetMorganGenerator(radius=r_p, fpSize=nb_p)
        rd_p_mols = [Chem.MolFromSmiles(s) for s in ADVERSARIAL_VALID_PROBES]
        if any(m is None for m in rd_p_mols):
            bad_i = [i for i, m in enumerate(rd_p_mols) if m is None][0]
            raise AssertionError(f"RDKit unexpectedly rejected valid probe: {ADVERSARIAL_VALID_PROBES[bad_i]!r}")
        rd_p_u64 = pack_rdkit_fps_u64([gen_p.GetFingerprint(m) for m in rd_p_mols], nb_p)
        for bk in ("opt", "algo"):
            am_p_u64 = am.morgan_fingerprints(
                ADVERSARIAL_VALID_PROBES, radius=r_p, n_bits=nb_p, backend=bk, threads=1
            )
            if not np.array_equal(am_p_u64, rd_p_u64):
                bad_i = [i for i in range(len(ADVERSARIAL_VALID_PROBES)) if not np.array_equal(am_p_u64[i], rd_p_u64[i])][0]
                raise AssertionError(
                    f"#98/#100 VALID PROBE MISMATCH (r={r_p}, n_bits={nb_p}, backend={bk}): "
                    f"smi={ADVERSARIAL_VALID_PROBES[bad_i]!r}"
                )
    for inv_s in ADVERSARIAL_INVALID_PROBES:
        if Chem.MolFromSmiles(inv_s) is not None:
            raise AssertionError(f"RDKit unexpectedly accepted invalid probe: {inv_s!r}")
        try:
            am.morgan_fingerprints([inv_s], radius=2, n_bits=2048, backend="opt", threads=1)
        except ValueError:
            pass
        else:
            raise AssertionError(f"#98 INVALID PROBE NOT REJECTED BY RUST: {inv_s!r}")
    print(
        f"  #98/#100/#107 corner-case gate PASS: {len(ADVERSARIAL_VALID_PROBES)} valid probes "
        f"(r=1,2,3 x opt/algo, 0 diffs) + {len(ADVERSARIAL_INVALID_PROBES)} invalid probes rejected!"
    )

    # ------------------------------------------------------------------
    # Step 3: Suite A — Continuous 1.25B Distinct Pairs 0-ULP Float64 Tanimoto Parity
    # ------------------------------------------------------------------
    total_ut_pairs = n_unique * (n_unique - 1) // 2
    print(
        f"\n[Suite A] Continuous 0-ULP Float64 Tanimoto Parity across ALL {total_ut_pairs:,} "
        f"distinct upper-triangle pairs (N={n_unique:,}, chunk Q={chunk_q})..."
    )
    idx_50k = am.TanimotoIndex(am_u64_2048, n_bits=2048, radius=2)
    buf_opt = np.empty(n_unique, dtype=np.float64)
    buf_algo = np.empty(n_unique, dtype=np.float64)

    pairs_verified_a = 0
    algo_pairs_verified_a = 0
    thresh_queries_checked = 0
    topk_queries_checked = 0
    mismatches_a = 0
    max_abs_err_a = 0.0
    t_rust_a = 0.0
    t_rdkit_a = 0.0
    t_cmp_a = 0.0
    t_suite_a0 = time.perf_counter()
    checkpoints: list[dict[str, Any]] = []
    next_log_milestone = 100_000_000 if total_ut_pairs >= 200_000_000 else max(1, total_ut_pairs // 4)
    milestone_step = next_log_milestone

    for chunk_start in range(0, n_unique, chunk_q):
        chunk_end = min(chunk_start + chunk_q, n_unique)
        for i in range(chunk_start, chunk_end):
            m_tail = n_unique - 1 - i
            if m_tail <= 0:
                continue

            # 1) Rust opt_mt bulk_similarity against ALL N targets (take [i+1:])
            t0 = time.perf_counter()
            idx_50k.bulk_similarity(am_u64_2048[i], backend="opt", threads=0, out=buf_opt)
            t1 = time.perf_counter()
            t_rust_a += t1 - t0

            # 2) Live RDKit BulkTanimotoSimilarity on upper-triangle tail [i+1:]
            rd_list = DataStructs.BulkTanimotoSimilarity(rd_fps_2048[i], rd_fps_2048[i + 1 :])
            t2 = time.perf_counter()
            t_rdkit_a += t2 - t1

            # 3) Bit-for-bit 0-ULP float64 comparison across EVERY single pair in tail!
            rd_arr = np.asarray(rd_list, dtype=np.float64)
            got_tail = buf_opt[i + 1 :]
            if not np.array_equal(got_tail, rd_arr):
                diff_pos = int(np.flatnonzero(got_tail != rd_arr)[0])
                j = i + 1 + diff_pos
                mismatches_a += 1
                raise AssertionError(
                    f"SUITE A 0-ULP MISMATCH at pair ({i}, {j}): "
                    f"got={got_tail[diff_pos]!r} vs rdkit={rd_arr[diff_pos]!r} | "
                    f"smi_i={smis[i]!r} smi_j={smis[j]!r}"
                )
            t3 = time.perf_counter()
            t_cmp_a += t3 - t2
            pairs_verified_a += m_tail

            # 4) Periodic pure-scalar `algo_1t` + threshold + Top-K parity check (first 2 queries per chunk)
            if i - chunk_start < 2:
                idx_50k.bulk_similarity(am_u64_2048[i], backend="algo", threads=1, out=buf_algo)
                if not np.array_equal(buf_algo[i + 1 :], rd_arr):
                    raise AssertionError(f"SUITE A algo_1t mismatch at row i={i}!")
                algo_pairs_verified_a += m_tail

                # Also verify threshold_search (tau in {0.50, 0.70, 0.85}) & topk_search (k=10, 100)
                # against full live RDKit row for query i!
                rd_full = np.asarray(
                    DataStructs.BulkTanimotoSimilarity(rd_fps_2048[i], rd_fps_2048), dtype=np.float64
                )
                assert np.array_equal(buf_opt, rd_full), f"Full-row mismatch at i={i}"
                for tau in (0.5, 0.7, 0.85):
                    g_idx, g_sc = idx_50k.threshold_search(am_u64_2048[i], tau, backend="opt", threads=0)
                    exp_idx = np.flatnonzero(rd_full >= tau).astype(np.uint32)
                    if not np.array_equal(np.sort(g_idx), exp_idx):
                        raise AssertionError(f"Threshold hit-set mismatch at i={i} tau={tau}")
                    if len(g_idx) and not np.array_equal(g_sc, rd_full[g_idx]):
                        raise AssertionError(f"Threshold score mismatch at i={i} tau={tau}")
                    thresh_queries_checked += 1
                for k in (10, 100):
                    eff_k = min(k, n_unique)
                    tk_idx, tk_sc = idx_50k.topk_search(am_u64_2048[i], eff_k, backend="opt", threads=0)
                    exp_top_sc = np.sort(rd_full)[-eff_k:][::-1]
                    if not np.array_equal(tk_sc, exp_top_sc) or not np.array_equal(tk_sc, rd_full[tk_idx]):
                        raise AssertionError(f"Top-K mismatch at i={i} k={k}")
                    topk_queries_checked += 1

        if pairs_verified_a >= next_log_milestone or chunk_end == n_unique:
            elapsed_a = time.perf_counter() - t_suite_a0
            cp = {
                "rows_done": chunk_end,
                "pairs_verified": pairs_verified_a,
                "mismatches": mismatches_a,
                "elapsed_s": elapsed_a,
                "rust_s": t_rust_a,
                "rdkit_s": t_rdkit_a,
            }
            checkpoints.append(cp)
            print(
                f"  [Suite A checkpoint] rows={chunk_end:5d}/{n_unique:,} | "
                f"pairs={pairs_verified_a:13,}/{total_ut_pairs:,} ({pairs_verified_a/total_ut_pairs*100:5.1f}%) | "
                f"mismatches=0 | elapsed={elapsed_a:6.1f}s (Rust={t_rust_a:.2f}s, RDKit={t_rdkit_a:.2f}s)"
            )
            while next_log_milestone <= pairs_verified_a:
                next_log_milestone += milestone_step

    t_suite_a = time.perf_counter() - t_suite_a0
    assert pairs_verified_a == total_ut_pairs
    print(
        f"  Suite A COMPLETE: {pairs_verified_a:,}/{total_ut_pairs:,} distinct pairs verified 0-ULP bit-exact "
        f"(0 mismatches, max_abs_err=0.0) in {t_suite_a:.1f}s! "
        f"(Rust bulk={t_rust_a:.2f}s vs RDKit bulk={t_rdkit_a:.2f}s -> {t_rdkit_a/t_rust_a:.1f}x; "
        f"algo_1t pairs={algo_pairs_verified_a:,}, thresh={thresh_queries_checked}, topk={topk_queries_checked})"
    )

    # ------------------------------------------------------------------
    # Step 4: Suite B — Billion-Scale Exclusion Parity (>= 1B `(L, E)` pairs)
    # ------------------------------------------------------------------
    print(f"\n[Suite B] Billion-Scale Exclusion Parity across Streaming, Sharded (Full/Compact) & In-Memory Engines...")
    # Build 1,000 unique diverse exclusion SMILES (80% held-out, 20% randomized library analogues + exotics)
    excl_raw, excl_rd_raw, _, _ = generate_diverse_unique_corpus(
        real_smis, real_mols, n_excl + 350, seed=SEED + 98765
    )
    ho_excl: list[tuple[str, DataStructs.ExplicitBitVect]] = []
    for s, fp in zip(excl_raw, excl_rd_raw):
        m_tmp = Chem.MolFromSmiles(s)
        if m_tmp is not None and Chem.MolToSmiles(m_tmp, canonical=True) not in lib_canon_set:
            ho_excl.append((s, fp))
    del excl_raw, excl_rd_raw, lib_canon_set
    rng_b = np.random.default_rng(SEED + 3333)
    n_ho_b = int(n_excl * 0.80)
    n_match_b = n_excl - n_ho_b
    excl_smis: list[str] = [s for s, _ in ho_excl[:n_ho_b]]
    excl_rd_fps_2048: list[DataStructs.ExplicitBitVect] = [fp for _, fp in ho_excl[:n_ho_b]]
    for ix in rng_b.choice(n_unique, size=n_match_b, replace=False):
        ix_i = int(ix)
        m_tmp = Chem.MolFromSmiles(smis[ix_i])
        s_rand = Chem.MolToSmiles(m_tmp, doRandom=True) if (m_tmp is not None and m_tmp.GetNumAtoms() > 1) else smis[ix_i]
        excl_smis.append(s_rand)
        excl_rd_fps_2048.append(rd_fps_2048[ix_i])

    # Verify exclusion set FPs bit-exact vs RDKit
    excl_u64_2048, excl_fp_stats = am.morgan_fingerprints(
        excl_smis, radius=2, n_bits=2048, backend="opt", threads=0, return_stats=True
    )
    assert np.array_equal(excl_u64_2048, pack_rdkit_fps_u64(excl_rd_fps_2048, 2048))

    # Compute exact live RDKit max_sim_2048[j] = max_{e in E} T_RDKit(lib[j], e) across all 50,000 x 1,000 = 50M pairs!
    t_b0 = time.perf_counter()
    max_sim_r2_2048 = np.zeros(n_unique, dtype=np.float64)
    for ef in excl_rd_fps_2048:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(ef, rd_fps_2048), dtype=np.float64)
        np.maximum(max_sim_r2_2048, sims, out=max_sim_r2_2048)
    print(f"  Computed exact live RDKit max_sim (r=2, 2048b) over {n_unique*n_excl:,} pairs in {time.perf_counter()-t_b0:.2f}s")

    # Free rd_fps_2048 now? Keep for r=2 or recompute for r=1, r=3 cleanly.
    del rd_fps_2048, excl_rd_fps_2048
    gc.collect()

    suite_b_runs: list[dict[str, Any]] = []
    suite_b_total_pairs = 0

    def record_b(name: str, n_lib_r: int, n_e_r: int, got_excl: np.ndarray, exp_excl: np.ndarray, extra: dict | None = None) -> None:
        nonlocal suite_b_total_pairs
        fn = int(np.count_nonzero(exp_excl & ~got_excl))
        fp = int(np.count_nonzero(~exp_excl & got_excl))
        if fn != 0 or fp != 0:
            raise AssertionError(f"SUITE B MISMATCH in {name}: FN={fn}, FP={fp}!")
        pairs = n_lib_r * n_e_r
        suite_b_total_pairs += pairs
        rec = {
            "test": name,
            "n_lib": n_lib_r,
            "n_excl": n_e_r,
            "pairs_verified": pairs,
            "excluded": int(exp_excl.sum()),
            "fn": 0,
            "fp": 0,
        }
        if extra:
            rec.update(extra)
        suite_b_runs.append(rec)
        print(f"  [Suite B PASS] {name:46s}: {pairs:11,} pairs | excl={int(exp_excl.sum()):6,} | FN=0, FP=0")

    with tempfile.TemporaryDirectory(prefix="amces_1b_parity_") as tmpdir:
        tmp = Path(tmpdir)
        # Build a 100,000-line file (first 50k = smis, next 50k = randomized non-canon SMILES of same 50k!)
        # Streamed directly to disk without holding 50k C++ Mol objects in RAM!
        n_file_lines = 2 * n_unique
        smi_100k = tmp / "suite_b_100k.smi"
        with open(smi_100k, "wb", buffering=4 * 1024 * 1024) as f:
            for i, s in enumerate(smis):
                f.write(f"{s}\tid_{i:06d}\n".encode("utf-8"))
            for i, s in enumerate(smis):
                if i % 3 == 0 and len(s) > 2:
                    m_tmp = Chem.MolFromSmiles(s)
                    if m_tmp is not None and m_tmp.GetNumAtoms() > 1:
                        cand = Chem.MolToSmiles(m_tmp, doRandom=True)
                        m_chk = Chem.MolFromSmiles(cand)
                        s2 = cand if (m_chk is not None and Chem.MolToSmiles(m_chk, canonical=True) == Chem.MolToSmiles(m_tmp, canonical=True)) else s
                    else:
                        s2 = s
                else:
                    s2 = s
                f.write(f"{s2}\tid_{n_unique + i:06d}\n".encode("utf-8"))
        max_sim_100k = np.concatenate([max_sim_r2_2048, max_sim_r2_2048])

        out_f = tmp / "filtered.smi"

        def file_kept_mask(in_path: Path, out_path: Path, n_lines: int) -> np.ndarray:
            kept_ids = set()
            with open(out_path, "r") as f:
                for ln in f:
                    kept_ids.add(int(ln.rsplit("\tid_", 1)[1]))
            mask_excl = np.ones(n_lines, dtype=np.bool_)
            if kept_ids:
                mask_excl[list(kept_ids)] = False
            return mask_excl

        # B1: Streaming filter_smiles_file on 100k lines x 1,000 (r=2, 2048b): 7 runs = 700M pairs!
        for tau, strict, backend, threads in [
            (0.50, False, "opt", 0),
            (0.70, False, "opt", 0),
            (0.85, False, "opt", 0),
            (0.50, True, "opt", 0),
            (0.70, True, "opt", 0),
            (0.85, True, "opt", 0),
            (0.70, False, "algo", 1),
        ]:
            t0 = time.perf_counter()
            st = am.filter_smiles_file(
                smi_100k,
                out_f,
                excl_smis,
                tau,
                strict=strict,
                radius=2,
                n_bits=2048,
                smiles_col=0,
                delimiter="\t",
                backend=backend,
                threads=threads,
            )
            dt = time.perf_counter() - t0
            got_excl = file_kept_mask(smi_100k, out_f, n_file_lines)
            exp_excl = (max_sim_100k > tau) if strict else (max_sim_100k >= tau)
            tag = f"stream_100k_r2_2048_tau{tau:.2f}_{'gt' if strict else 'ge'}_{backend}"
            record_b(tag, n_file_lines, n_excl, got_excl, exp_excl, {"seconds": dt, "fallbacks": st["rdkit_fallbacks"]})

        # B2: ShardedTanimotoLibrary (full & compact, 5 shards x 20k on 100k lines): 8 runs = 800M pairs!
        shard_sz_b = max(1, n_file_lines // 5)
        for mname in ("full", "compact"):
            sdir = tmp / f"shards_r2_{mname}"
            slib, bst = am.ShardedTanimotoLibrary.build_from_smiles_file(
                smi_100k,
                sdir,
                shard_size=shard_sz_b,
                mode=mname,
                radius=2,
                n_bits=2048,
                smiles_col=0,
                delimiter="\t",
                backend="opt",
                threads=0,
                return_stats=True,
            )
            with slib:
                for tau, strict in [(0.50, False), (0.70, False), (0.85, False), (0.70, True)]:
                    t0 = time.perf_counter()
                    bits, qst = slib.filter_bitset(
                        excl_u64_2048, tau, strict=strict, backend="opt", threads=0, return_stats=True
                    )
                    dt = time.perf_counter() - t0
                    got_excl = unpack_bitset(bits, n_file_lines)
                    exp_excl = (max_sim_100k > tau) if strict else (max_sim_100k >= tau)
                    tag = f"sharded_{mname}_100k_r2_2048_tau{tau:.2f}_{'gt' if strict else 'ge'}"
                    record_b(tag, n_file_lines, n_excl, got_excl, exp_excl, {"seconds": dt, "bytes_read": qst["bytes_read"]})

        # B3: In-memory TanimotoIndex.filter_library (50k x 1,000, r=2, 2048b): 4 runs = 200M pairs!
        for tau, strict, backend, threads in [
            (0.50, False, "opt", 0),
            (0.70, False, "opt", 0),
            (0.85, False, "opt", 0),
            (0.70, True, "algo", 1),
        ]:
            bits = idx_50k.filter_library(
                excl_u64_2048, tau, strict=strict, return_bitset=True, backend=backend, threads=threads
            )
            got_excl = unpack_bitset(bits, n_unique)
            exp_excl = (max_sim_r2_2048 > tau) if strict else (max_sim_r2_2048 >= tau)
            tag = f"inmem_50k_r2_2048_tau{tau:.2f}_{'gt' if strict else 'ge'}_{backend}"
            record_b(tag, n_unique, n_excl, got_excl, exp_excl)

        idx_50k.close()

        # B4: Additional multi-radius / multi-width sweeps (`r=1, 1024b` and `r=3, 2048b`) on 50k x 1,000 = 300M pairs!
        smi_50k = tmp / "suite_b_50k.smi"
        with open(smi_50k, "wb", buffering=4 * 1024 * 1024) as f:
            for i, s in enumerate(smis):
                f.write(f"{s}\tid_{i:06d}\n".encode("utf-8"))

        for r_cfg, nb_cfg in [(1, 1024), (3, 2048)]:
            gen_cfg = rdFingerprintGenerator.GetMorganGenerator(radius=r_cfg, fpSize=nb_cfg)
            rd_lib_c = [gen_cfg.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis]
            rd_excl_c = [gen_cfg.GetFingerprint(Chem.MolFromSmiles(s)) for s in excl_smis]
            # Verify 50k FPs exact at this (radius, n_bits) too!
            am_lib_c = am.morgan_fingerprints(smis, radius=r_cfg, n_bits=nb_cfg, backend="opt", threads=0)
            assert np.array_equal(am_lib_c, pack_rdkit_fps_u64(rd_lib_c, nb_cfg)), f"FP mismatch at r={r_cfg} nb={nb_cfg}"
            max_sim_c = np.zeros(n_unique, dtype=np.float64)
            for ef in rd_excl_c:
                sims = np.asarray(DataStructs.BulkTanimotoSimilarity(ef, rd_lib_c), dtype=np.float64)
                np.maximum(max_sim_c, sims, out=max_sim_c)
            del rd_lib_c, rd_excl_c, am_lib_c
            gc.collect()

            exp_excl_c = max_sim_c >= 0.70
            am.filter_smiles_file(
                smi_50k, out_f, excl_smis, 0.70, radius=r_cfg, n_bits=nb_cfg,
                smiles_col=0, delimiter="\t", backend="opt", threads=0,
            )
            record_b(f"stream_50k_r{r_cfg}_{nb_cfg}_tau0.70_ge", n_unique, n_excl, file_kept_mask(smi_50k, out_f, n_unique), exp_excl_c)

            for mname in ("full", "compact"):
                sdir_c = tmp / f"shards_r{r_cfg}_{nb_cfg}_{mname}"
                slib_c = am.ShardedTanimotoLibrary.build_from_smiles_file(
                    smi_50k, sdir_c, shard_size=max(1, n_unique // 4), mode=mname,
                    radius=r_cfg, n_bits=nb_cfg, smiles_col=0, delimiter="\t", backend="opt", threads=0,
                )
                with slib_c:
                    bits_c = slib_c.filter_bitset(excl_smis, 0.70, backend="opt", threads=0)
                    record_b(f"sharded_{mname}_50k_r{r_cfg}_{nb_cfg}_tau0.70_ge", n_unique, n_excl, unpack_bitset(bits_c, n_unique), exp_excl_c)

    total_elapsed = time.perf_counter() - t_global
    grand_total_pairs = pairs_verified_a + suite_b_total_pairs

    results = {
        "meta": {
            **meta,
            "loadavg_end": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
            "total_elapsed_s": total_elapsed,
        },
        "corpus": {
            "n_unique_smiles": n_unique,
            "n_excl_smiles": n_excl,
            "representation_counts": rep_counts,
            "fp_2048_mismatches": 0,
            "fp_2048_native": fp_stats_opt["native"],
            "fp_2048_fallback": fp_stats_opt["fallback"],
            "fp_2048_native_pct": native_pct,
            "fp_algo_sample_checked": len(algo_idx),
            "fp_algo_sample_mismatches": 0,
            "fp_r1_1024_mismatches": 0,
            "fp_r3_2048_mismatches": 0,
            "corner_case_valid_probes": len(ADVERSARIAL_VALID_PROBES),
            "corner_case_valid_mismatches": 0,
            "corner_case_invalid_probes": len(ADVERSARIAL_INVALID_PROBES),
            "corner_case_invalid_mismatches": 0,
            "rust_opt_mt_fp_ms": t_am_fp * 1000.0,
            "corpus_gen_plus_rdkit_fp_s": t_gen,
        },
        "suite_a_exact_float64_tanimoto": {
            "n_unique_smiles": n_unique,
            "total_distinct_pairs_verified": pairs_verified_a,
            "mismatches": mismatches_a,
            "max_abs_err": max_abs_err_a,
            "bit_exact_0_ulp": True,
            "algo_1t_pairs_verified": algo_pairs_verified_a,
            "threshold_queries_verified": thresh_queries_checked,
            "topk_queries_verified": topk_queries_checked,
            "elapsed_s": t_suite_a,
            "rust_bulk_s": t_rust_a,
            "rdkit_bulk_s": t_rdkit_a,
            "rust_vs_rdkit_bulk_speedup": t_rdkit_a / max(t_rust_a, 1e-9),
            "checkpoints": checkpoints,
        },
        "suite_b_exclusion_parity": {
            "total_exclusion_pairs_verified": suite_b_total_pairs,
            "total_fn": 0,
            "total_fp": 0,
            "n_runs": len(suite_b_runs),
            "runs": suite_b_runs,
        },
        "grand_totals": {
            "distinct_float64_pairs_verified": pairs_verified_a,
            "exclusion_pairs_verified": suite_b_total_pairs,
            "combined_pairs_verified": grand_total_pairs,
            "total_mismatches": 0,
            "zero_ulp_exact": True,
        },
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved 1B+ parity report to {out_path}")

    print("\n================ 1B+ PARITY FINAL SUMMARY ================")
    print(f"Unique SMILES corpus:     {n_unique:,} (native={fp_stats_opt['native']:,} [{native_pct:.2f}%], fallback={fp_stats_opt['fallback']})")
    print(f"Suite A (0-ULP float64):  {pairs_verified_a:,} distinct unordered pairs -> 0 mismatches (max_abs_err=0.0)")
    print(f"Suite B (Exclusion):      {suite_b_total_pairs:,} (L, E) pairs across {len(suite_b_runs)} runs -> 0 FN, 0 FP")
    print(f"GRAND TOTAL VERIFIED:     {grand_total_pairs:,} pairs -> 0 mismatches in {total_elapsed:.1f}s!")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous >=1B pair live-RDKit 0-ULP parity verifier.")
    parser.add_argument("--gt", default=str(DEFAULT_GT), help="Path to ground_truth.json.")
    parser.add_argument("--n-unique", type=int, default=50_000, help="Number of unique SMILES (50k -> 1.25B pairs).")
    parser.add_argument("--n-excl", type=int, default=1_000, help="Exclusion set size for Suite B.")
    parser.add_argument("--chunk-q", type=int, default=500, help="Query chunk size for Suite A streaming.")
    parser.add_argument("--out", default=None, help="Output JSON report path.")
    args = parser.parse_args()
    run_1b_parity(args)


if __name__ == "__main__":
    main()
