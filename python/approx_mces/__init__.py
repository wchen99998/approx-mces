"""
Python interface to the Lean-4-verified native Rust Approx-MCES solver.

Directly invokes `libapprox_mces.so` via ctypes with zero external runtime
dependencies beyond RDKit/NumPy (or raw edge arrays).
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from rdkit import Chem

__version__ = "0.3.0"

STATUS_EXACT = 0
STATUS_BELOW = 1
STATUS_APPROX = 2
_STATUS_NAMES = {0: "exact", 1: "below", 2: "approx"}


def _shared_lib_name() -> str:
    if sys.platform == "darwin":
        return "libapprox_mces.dylib"
    if sys.platform == "win32":
        return "approx_mces.dll"
    return "libapprox_mces.so"


class _CMcesResult(ctypes.Structure):
    _fields_ = [
        ("lb_2", ctypes.c_uint32),
        ("ub_2", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("nodes_expanded", ctypes.c_uint32),
        ("root_lb_2", ctypes.c_uint32),
        ("root_ub_2", ctypes.c_uint32),
        ("pruned_dead_2", ctypes.c_uint32),
    ]


def _load_lib() -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    lib_name = _shared_lib_name()
    candidates = [
        here.parent.parent / "rust" / "target" / "release" / lib_name,
        here.parent.parent / "rust" / "target" / "debug" / lib_name,
        here / lib_name,
    ]
    for p in candidates:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            lib.approx_mces_c.argtypes = [
                ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16),
                ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16),
                ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
            ]
            lib.approx_mces_c.restype = _CMcesResult
            if hasattr(lib, "approx_mces_ex_c"):
                lib.approx_mces_ex_c.argtypes = [
                    ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16),
                    ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16),
                    ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
                    ctypes.c_uint32, ctypes.c_uint32,
                ]
                lib.approx_mces_ex_c.restype = _CMcesResult
            return lib
    raise FileNotFoundError(
        f"Could not find {lib_name} in {candidates}. "
        "Reinstall with `uv pip install .` or run `cd rust && cargo build --release`."
    )


_LIB: Optional[ctypes.CDLL] = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


class FastMol:
    """Compact pre-parsed heavy-atom molecular graph ready for zero-copy Rust FFI."""

    __slots__ = ("smiles", "labels", "u", "v", "w2", "n", "m", "total_w2")

    def __init__(self, mol: str | Chem.Mol):
        if not isinstance(mol, Chem.Mol):
            mol = Chem.MolFromSmiles(mol)
            if mol is None:
                raise ValueError("unparsable SMILES")
        self.smiles = Chem.MolToSmiles(mol)
        self.labels = np.ascontiguousarray(
            [a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.uint16
        )
        bonds = list(mol.GetBonds())
        self.n = int(len(self.labels))
        self.m = int(len(bonds))
        if self.m:
            self.u = np.ascontiguousarray(
                [b.GetBeginAtomIdx() for b in bonds], dtype=np.uint32
            )
            self.v = np.ascontiguousarray(
                [b.GetEndAtomIdx() for b in bonds], dtype=np.uint32
            )
            self.w2 = np.ascontiguousarray(
                [int(round(2.0 * b.GetBondTypeAsDouble())) for b in bonds], dtype=np.uint8
            )
            self.total_w2 = int(self.w2.sum())
        else:
            self.u = np.empty(0, dtype=np.uint32)
            self.v = np.empty(0, dtype=np.uint32)
            self.w2 = np.empty(0, dtype=np.uint8)
            self.total_w2 = 0


def _as_fast_mol(x: FastMol | str | Chem.Mol) -> FastMol:
    return x if isinstance(x, FastMol) else FastMol(x)


@dataclass
class ApproxMcesResult:
    """Certified two-sided MCES result: `lb <= d_exact <= ub` always holds."""
    d_est: float          # Midpoint estimate (lb + ub) / 2 (exact when status == 'exact')
    lb: float             # Certified lower bound (on 0.5 grid)
    ub: float             # Certified upper bound (on 0.5 grid)
    gap: float            # ub - lb (exact error <= gap / 2 around d_est)
    status: str           # 'exact' | 'below' | 'approx'
    nodes_expanded: int
    root_lb: float
    root_ub: float
    pruned_dead: float
    seconds: float


def approx_mces(
    m1: FastMol | str | Chem.Mol,
    m2: FastMol | str | Chem.Mol,
    *,
    threshold: Optional[float] = None,
    eps: float = 0.0,
    max_nodes: int = 256,
    time_limit: Optional[float] = None,
    root_lift_rounds: Optional[int] = None,
    node_lift_rounds: Optional[int] = None,
) -> ApproxMcesResult:
    """Compute certified approximate (or exact) weighted MCES distance in native Rust.

    Parameters
    ----------
    m1, m2 : FastMol | str | Chem.Mol
        Input molecules.
    threshold : float | None
        Optional Myopic-MCES distance cutoff; stops immediately with status='below'
        once certified `lb > threshold`.
    eps : float
        Stop early once `ub - lb <= eps` (0.0 requests exact optimality up to max_nodes).
    max_nodes : int
        Maximum best-first frontier nodes to expand (0 = root lifted α-star LAP + primal polish only).
    time_limit : float | None
        Optional wall-clock timeout in seconds.
    root_lift_rounds : int | None
        Optional override for monotone dual-slack lifting rounds at root (default: solver built-in).
    node_lift_rounds : int | None
        Optional override for residual dual-slack lifting rounds per popped B&B node.
    """
    t0 = time.perf_counter()
    fm1 = _as_fast_mol(m1)
    fm2 = _as_fast_mol(m2)

    # Audit fix (#8 item 2): handle negative threshold strictly before SMILES shortcut!
    if threshold is not None and threshold < 0.0:
        if fm1.smiles == fm2.smiles:
            return ApproxMcesResult(
                d_est=0.0, lb=0.0, ub=0.0, gap=0.0, status="below",
                nodes_expanded=0, root_lb=0.0, root_ub=0.0, pruned_dead=0.0,
                seconds=time.perf_counter() - t0,
            )
        w_sum = (fm1.total_w2 + fm2.total_w2) / 2.0
        return ApproxMcesResult(
            d_est=w_sum / 2.0, lb=0.0, ub=w_sum, gap=w_sum, status="below",
            nodes_expanded=0, root_lb=0.0, root_ub=w_sum, pruned_dead=0.0,
            seconds=time.perf_counter() - t0,
        )

    if fm1.smiles == fm2.smiles:
        return ApproxMcesResult(
            d_est=0.0, lb=0.0, ub=0.0, gap=0.0, status="exact",
            nodes_expanded=0, root_lb=0.0, root_ub=0.0, pruned_dead=0.0,
            seconds=time.perf_counter() - t0,
        )

    thr_2 = 0xFFFFFFFF if threshold is None else max(0, int(math.floor(2.0 * threshold + 1e-9)))
    eps_2 = max(0, int(round(2.0 * eps)))
    tl_ms = 0 if time_limit is None else max(1, int(time_limit * 1000.0))

    p_l1 = fm1.labels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if fm1.n else None
    p_u1 = fm1.u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if fm1.m else None
    p_v1 = fm1.v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if fm1.m else None
    p_w1 = fm1.w2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if fm1.m else None

    p_l2 = fm2.labels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if fm2.n else None
    p_u2 = fm2.u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if fm2.m else None
    p_v2 = fm2.v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if fm2.m else None
    p_w2 = fm2.w2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if fm2.m else None

    lib = _lib()
    if root_lift_rounds is not None or node_lift_rounds is not None:
        rl = 6 if root_lift_rounds is None else max(0, int(root_lift_rounds))
        nl = 2 if node_lift_rounds is None else max(0, int(node_lift_rounds))
        res = lib.approx_mces_ex_c(
            fm1.n, p_l1, fm1.m, p_u1, p_v1, p_w1,
            fm2.n, p_l2, fm2.m, p_u2, p_v2, p_w2,
            thr_2, eps_2, int(max_nodes), tl_ms,
            rl, nl,
        )
    else:
        res = lib.approx_mces_c(
            fm1.n, p_l1, fm1.m, p_u1, p_v1, p_w1,
            fm2.n, p_l2, fm2.m, p_u2, p_v2, p_w2,
            thr_2, eps_2, int(max_nodes), tl_ms,
        )
    dt = time.perf_counter() - t0
    lb = res.lb_2 / 2.0
    ub = res.ub_2 / 2.0
    status = _STATUS_NAMES.get(res.status, "approx")
    d_est = lb if status == "exact" else (lb + ub) / 2.0
    return ApproxMcesResult(
        d_est=d_est,
        lb=lb,
        ub=ub,
        gap=max(0.0, ub - lb),
        status=status,
        nodes_expanded=int(res.nodes_expanded),
        root_lb=res.root_lb_2 / 2.0,
        root_ub=res.root_ub_2 / 2.0,
        pruned_dead=res.pruned_dead_2 / 2.0,
        seconds=dt,
    )


def bond_johnson(d: float, e1: int, e2: int) -> float:
    ec = max((e1 + e2 - d) / 2.0, 0.0)
    return ec * ec / (e1 * e2) if e1 and e2 else float("nan")


def mces_threshold_for(j_min: float, e1: int, e2: int) -> float:
    return e1 + e2 - 2.0 * math.sqrt(j_min * e1 * e2)


def approx_mces_j(
    m1: FastMol | str | Chem.Mol,
    m2: FastMol | str | Chem.Mol,
    j_min: float,
    *,
    eps: float = 0.0,
    max_nodes: int = 256,
    time_limit: Optional[float] = None,
) -> tuple[float, float, float, float, str, int, float]:
    """Drop-in certified analogue of `MzKit/core/utils/mces.py:mces_j`.

    Returns `(d_est, J_est, J_min_cert, J_max_cert, status, nodes_expanded, seconds)`
    where `J_min_cert <= J_exact <= J_max_cert` always holds!
    """
    t0 = time.perf_counter()
    fm1 = _as_fast_mol(m1)
    fm2 = _as_fast_mol(m2)
    if fm1.smiles == fm2.smiles:
        return 0.0, 1.0, 1.0, 1.0, "exact", 0, time.perf_counter() - t0
    e1, e2 = fm1.m, fm2.m
    if not e1 or not e2:
        return math.nan, math.nan, 0.0, 0.0, "below", 0, time.perf_counter() - t0
    ratio = min(e1, e2) / max(e1, e2)
    if ratio < j_min:
        return math.nan, math.nan, 0.0, ratio, "below", 0, time.perf_counter() - t0
    thr = math.floor(2.0 * mces_threshold_for(j_min, e1, e2) + 1e-9) / 2.0
    r = approx_mces(fm1, fm2, threshold=thr, eps=eps, max_nodes=max_nodes, time_limit=time_limit)
    dt = time.perf_counter() - t0
    j_max = min(ratio, bond_johnson(r.lb, e1, e2))
    j_min_c = min(ratio, bond_johnson(r.ub, e1, e2))
    if r.status == "exact":
        return r.lb, j_max, j_max, j_max, "exact", r.nodes_expanded, dt
    if r.status == "below":
        return math.nan, math.nan, 0.0, min(j_max, j_min), "below", r.nodes_expanded, dt
    j_est = min(ratio, bond_johnson(r.d_est, e1, e2))
    return r.d_est, j_est, j_min_c, j_max, "approx", r.nodes_expanded, dt


from .tanimoto import (
    BACKEND_ALGO,
    BACKEND_AUTO,
    BACKEND_NAIVE,
    BACKEND_OPT,
    TanimotoIndex,
    all_pairs_tanimoto,
    bulk_tanimoto,
    exclude_similar,
    pack_fingerprints,
    sphere_exclude,
    tanimoto_hardware_info,
    tanimoto_pairwise_batch,
    tanimoto_similarity,
)
from .morgan import (
    morgan_fingerprint_from_graph,
    morgan_fingerprints,
)
from .scale import (
    ShardedTanimotoLibrary,
    apply_excluded_bitset_to_smiles_file,
    filter_smiles_file,
    filter_smiles_iter,
)

__all__ = [
    "__version__",
    "STATUS_EXACT",
    "STATUS_BELOW",
    "STATUS_APPROX",
    "FastMol",
    "ApproxMcesResult",
    "approx_mces",
    "approx_mces_j",
    "bond_johnson",
    "mces_threshold_for",
    "BACKEND_AUTO",
    "BACKEND_NAIVE",
    "BACKEND_ALGO",
    "BACKEND_OPT",
    "TanimotoIndex",
    "pack_fingerprints",
    "tanimoto_hardware_info",
    "tanimoto_similarity",
    "tanimoto_pairwise_batch",
    "bulk_tanimoto",
    "all_pairs_tanimoto",
    "exclude_similar",
    "sphere_exclude",
    "morgan_fingerprints",
    "morgan_fingerprint_from_graph",
    "filter_smiles_file",
    "filter_smiles_iter",
    "ShardedTanimotoLibrary",
    "apply_excluded_bitset_to_smiles_file",
]
