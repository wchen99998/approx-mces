"""
Python interface to the Lean-4-verified native Rust Tanimoto similarity engine.

Zero-copy ctypes FFI over contiguous little-endian packed `np.uint64` buffers,
with seamless interop for RDKit `ExplicitBitVect` / `SparseBitVect` and NumPy arrays.
"""

from __future__ import annotations

import ctypes
from typing import Any, Optional, Sequence

import numpy as np
from rdkit import Chem, DataStructs

BACKEND_AUTO = 0
BACKEND_NAIVE = 1
BACKEND_ALGO = 2
BACKEND_OPT = 3

_BACKEND_MAP = {
    "auto": BACKEND_AUTO,
    "naive": BACKEND_NAIVE,
    "scalar_naive": BACKEND_NAIVE,
    "algo": BACKEND_ALGO,
    "opt": BACKEND_OPT,
}

_U64_P = ctypes.POINTER(ctypes.c_uint64)
_U32_P = ctypes.POINTER(ctypes.c_uint32)
_U8_P = ctypes.POINTER(ctypes.c_uint8)
_F64_P = ctypes.POINTER(ctypes.c_double)


class _CTanimotoSearchResult(ctypes.Structure):
    _fields_ = [
        ("indices", _U32_P),
        ("rows", _U32_P),
        ("scores", _F64_P),
        ("len", ctypes.c_size_t),
        ("rows_len", ctypes.c_size_t),
        ("cap_indices", ctypes.c_size_t),
        ("cap_rows", ctypes.c_size_t),
        ("cap_scores", ctypes.c_size_t),
    ]


_TANIMOTO_BOUND_LIBS: set[int] = set()
_FN_PAIRWISE: Any = None
_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1


def _validate_n_bits(n_bits: int) -> int:
    if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)):
        raise TypeError(f"n_bits must be an integer, got {type(n_bits).__name__}")
    nb = int(n_bits)
    if nb < 0 or nb > _U32_MAX:
        raise ValueError(f"n_bits must be in [0, {_U32_MAX}], got {nb}")
    return nb


def _validate_rational(num: Any, den: Any) -> tuple[int, int]:
    if (
        num is None
        or den is None
        or isinstance(num, bool)
        or isinstance(den, bool)
        or not isinstance(num, (int, np.integer))
        or not isinstance(den, (int, np.integer))
    ):
        raise ValueError("Rational threshold requires integer num >= 0 and den > 0")
    p = int(num)
    q = int(den)
    if p < 0 or p > _U64_MAX or q <= 0 or q > _U64_MAX:
        raise ValueError(
            f"Rational threshold num/den must fit in u64 with 0 <= num <= {_U64_MAX} and 1 <= den <= {_U64_MAX}, got {p}/{q}"
        )
    return p, q


def _bind_tanimoto_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib_id = id(lib)
    if lib_id in _TANIMOTO_BOUND_LIBS:
        return lib

    lib.tanimoto_hardware_info_c.argtypes = []
    lib.tanimoto_hardware_info_c.restype = ctypes.c_uint32

    lib.tanimoto_pairwise_c.argtypes = [_U64_P, _U64_P, ctypes.c_uint32, ctypes.c_uint32]
    lib.tanimoto_pairwise_c.restype = ctypes.c_double

    lib.tanimoto_pairwise_batch_c.argtypes = [
        _U64_P, _U64_P, ctypes.c_uint32, ctypes.c_uint32,
        _F64_P, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_pairwise_batch_c.restype = None

    lib.tanimoto_bulk_c.argtypes = [
        _U64_P, _U64_P, ctypes.c_uint32, ctypes.c_uint32,
        _F64_P, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_bulk_c.restype = None

    lib.tanimoto_all_pairs_c.argtypes = [
        _U64_P, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        _F64_P, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_all_pairs_c.restype = None

    lib.tanimoto_cross_pairs_c.argtypes = [
        _U64_P, ctypes.c_uint32, _U64_P, ctypes.c_uint32, ctypes.c_uint32,
        _F64_P, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_cross_pairs_c.restype = None

    lib.tanimoto_index_build_c.argtypes = [
        _U64_P, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_build_c.restype = ctypes.c_void_p

    lib.tanimoto_index_free_c.argtypes = [ctypes.c_void_p]
    lib.tanimoto_index_free_c.restype = None

    lib.tanimoto_index_len_c.argtypes = [ctypes.c_void_p]
    lib.tanimoto_index_len_c.restype = ctypes.c_uint32

    lib.tanimoto_index_nbits_c.argtypes = [ctypes.c_void_p]
    lib.tanimoto_index_nbits_c.restype = ctypes.c_uint32

    lib.tanimoto_index_bulk_c.argtypes = [
        ctypes.c_void_p, _U64_P, _F64_P, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_bulk_c.restype = None

    lib.tanimoto_index_all_pairs_c.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, _F64_P, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_all_pairs_c.restype = None

    lib.tanimoto_index_threshold_c.argtypes = [
        ctypes.c_void_p, _U64_P, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_threshold_c.restype = _CTanimotoSearchResult

    lib.tanimoto_index_threshold_into_c.argtypes = [
        ctypes.c_void_p, _U64_P, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
        _U32_P, _F64_P, ctypes.c_size_t,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_threshold_into_c.restype = ctypes.c_int64

    lib.tanimoto_index_batch_threshold_c.argtypes = [
        ctypes.c_void_p, _U64_P, ctypes.c_uint32, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_batch_threshold_c.restype = _CTanimotoSearchResult

    lib.tanimoto_index_all_pairs_threshold_c.argtypes = [
        ctypes.c_void_p, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_all_pairs_threshold_c.restype = _CTanimotoSearchResult

    lib.tanimoto_index_topk_c.argtypes = [
        ctypes.c_void_p, _U64_P, ctypes.c_uint32, ctypes.c_double,
        _U32_P, _F64_P, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_topk_c.restype = ctypes.c_uint32

    lib.tanimoto_index_batch_topk_c.argtypes = [
        ctypes.c_void_p, _U64_P, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_double,
        _U32_P, _F64_P, _U32_P, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_batch_topk_c.restype = None

    lib.tanimoto_index_has_match_c.argtypes = [
        ctypes.c_void_p, _U64_P, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_has_match_c.restype = ctypes.c_uint8

    lib.tanimoto_index_batch_has_match_c.argtypes = [
        ctypes.c_void_p, _U64_P, ctypes.c_uint32, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        _U8_P, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_batch_has_match_c.restype = None

    lib.tanimoto_sphere_exclude_c.argtypes = [
        _U64_P, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        _U8_P, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_sphere_exclude_c.restype = ctypes.c_uint32

    lib.tanimoto_index_filter_library_c.argtypes = [
        ctypes.c_void_p, _U64_P, ctypes.c_uint32, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        _U64_P, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.tanimoto_index_filter_library_c.restype = ctypes.c_uint32

    lib.tanimoto_result_free_c.argtypes = [_CTanimotoSearchResult]
    lib.tanimoto_result_free_c.restype = None

    _TANIMOTO_BOUND_LIBS.add(lib_id)
    global _FN_PAIRWISE
    _FN_PAIRWISE = lib.tanimoto_pairwise_c
    return lib


def _tlib() -> ctypes.CDLL:
    from . import _lib

    return _bind_tanimoto_lib(_lib())


def _parse_backend(backend: str | int) -> int:
    if isinstance(backend, int):
        return backend
    code = _BACKEND_MAP.get(backend)
    if code is None:
        raise ValueError(
            f"Unknown Tanimoto backend {backend!r}; expected one of 'auto', 'naive', 'algo', 'opt'."
        )
    return code


def _is_rdkit_bv(obj: Any) -> bool:
    return isinstance(obj, (DataStructs.ExplicitBitVect, DataStructs.SparseBitVect))


def _pack_single_rdkit_bv(fp: Any) -> tuple[np.ndarray, int]:
    nb = int(fp.GetNumBits())
    w = (nb + 63) // 64
    if w == 0:
        return np.empty(0, dtype=np.uint64), 0
    if isinstance(fp, DataStructs.ExplicitBitVect):
        raw = DataStructs.BitVectToBinaryText(fp)
        if nb % 64 == 0:
            return np.frombuffer(raw, dtype="<u8"), nb
        buf = np.zeros(w * 8, dtype=np.uint8)
        nbytes = (nb + 7) // 8
        buf[:nbytes] = np.frombuffer(raw, dtype=np.uint8)
        return buf.view("<u8"), nb
    # SparseBitVect fallback
    arr = np.zeros(w, dtype=np.uint64)
    for bit in fp.GetOnBits():
        arr[bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
    return arr, nb


def _pack_rdkit_sequence(fps: Sequence[Any], n_bits: Optional[int]) -> tuple[np.ndarray, int]:
    n = len(fps)
    if n == 0:
        nb = 0 if n_bits is None else _validate_n_bits(n_bits)
        w = (nb + 63) // 64
        return np.empty((0, w), dtype=np.uint64), nb
    first = fps[0]
    first_nb = int(first.GetNumBits())
    nb = first_nb if n_bits is None else _validate_n_bits(n_bits)
    if nb != first_nb:
        raise ValueError(f"RDKit fingerprint bit length ({first_nb}) does not match n_bits={nb}")
    w = (nb + 63) // 64
    if w == 0:
        for i, fp in enumerate(fps):
            if int(fp.GetNumBits()) != 0:
                raise ValueError(f"RDKit fingerprint at index {i} has {fp.GetNumBits()} bits, expected 0")
        return np.empty((n, 0), dtype=np.uint64), 0
    if isinstance(first, DataStructs.ExplicitBitVect):
        nbytes = (nb + 7) // 8
        raw = b"".join(map(DataStructs.BitVectToBinaryText, fps))
        if len(raw) != n * nbytes:
            raise ValueError(
                f"Inconsistent RDKit ExplicitBitVect bit lengths in sequence (expected {nb} bits each)"
            )
        if nb % 64 == 0:
            return np.frombuffer(raw, dtype="<u8").reshape(n, w), nb
        out = np.zeros((n, w * 8), dtype=np.uint8)
        out[:, :nbytes] = np.frombuffer(raw, dtype=np.uint8).reshape(n, nbytes)
        return out.view("<u8"), nb
    out_u64 = np.zeros((n, w), dtype=np.uint64)
    for i, fp in enumerate(fps):
        if int(fp.GetNumBits()) != nb:
            raise ValueError(
                f"RDKit fingerprint at index {i} has {fp.GetNumBits()} bits, expected {nb}"
            )
        for bit in fp.GetOnBits():
            if bit < nb:
                out_u64[i, bit >> 6] |= np.uint64(1) << np.uint64(bit & 63)
    return out_u64, nb


def _is_mol_or_smiles(obj: Any) -> bool:
    return (
        isinstance(obj, (str, Chem.Mol))
        or (hasattr(obj, "smiles") and hasattr(obj, "labels") and hasattr(obj, "w2"))
    )


def _pack_1d_with_nbits(
    fp: Any,
    n_bits: Optional[int],
    *,
    radius: int = 2,
    backend: str | int = "auto",
    threads: int = 1,
) -> tuple[np.ndarray, int]:
    # Ultra-fast path for pre-packed contiguous uint64 array:
    if isinstance(fp, np.ndarray):
        if fp.dtype == np.uint64 and fp.ndim == 1:
            arr = fp if fp.flags.c_contiguous else np.ascontiguousarray(fp)
            if n_bits is None:
                nb = _validate_n_bits(arr.shape[0] * 64)
            else:
                nb = _validate_n_bits(n_bits)
                req_w = (nb + 63) // 64
                if arr.shape[0] != req_w:
                    raise ValueError(
                        f"Packed uint64 array has {arr.shape[0]} words, expected {req_w} for n_bits={nb}"
                    )
            return arr, nb
        if fp.ndim == 1 and fp.dtype in (np.uint8, np.bool_):
            nb = _validate_n_bits(fp.shape[0] if n_bits is None else n_bits)
            if nb > fp.shape[0]:
                raise ValueError(f"Unpacked bit array has length {fp.shape[0]} < n_bits={nb}")
            w = (nb + 63) // 64
            if w == 0:
                return np.empty(0, dtype=np.uint64), 0
            packed_bytes = np.packbits(fp[:nb], bitorder="little")
            if packed_bytes.size == w * 8:
                return np.ascontiguousarray(packed_bytes).view("<u8"), nb
            buf = np.zeros(w * 8, dtype=np.uint8)
            buf[: packed_bytes.size] = packed_bytes
            return buf.view("<u8"), nb
        arr = np.asarray(fp)
        if arr.ndim == 1:
            return _pack_1d_with_nbits(arr.astype(np.uint8, copy=False), n_bits)
        raise ValueError(f"Expected 1D fingerprint array, got shape {arr.shape}")
    if _is_rdkit_bv(fp):
        arr, detected = _pack_single_rdkit_bv(fp)
        if n_bits is not None:
            nb = _validate_n_bits(n_bits)
            if nb != detected:
                raise ValueError(f"RDKit fingerprint has {detected} bits, expected n_bits={nb}")
            return arr, nb
        return arr, detected
    if _is_mol_or_smiles(fp):
        from .morgan import morgan_fingerprints

        nb = 2048 if n_bits is None else _validate_n_bits(n_bits)
        arr = morgan_fingerprints(fp, radius=radius, n_bits=nb, backend=backend, threads=threads)
        return arr, nb
    arr = np.asarray(fp)
    return _pack_1d_with_nbits(arr, n_bits)


def _pack_2d_with_nbits(
    fps: Any,
    n_bits: Optional[int],
    *,
    radius: int = 2,
    backend: str | int = "auto",
    threads: int = 1,
) -> tuple[np.ndarray, int]:
    # Ultra-fast path for pre-packed contiguous 2D uint64 array:
    if isinstance(fps, np.ndarray):
        if fps.dtype == np.uint64 and fps.ndim == 2:
            arr = fps if fps.flags.c_contiguous else np.ascontiguousarray(fps)
            if n_bits is None:
                nb = _validate_n_bits(arr.shape[1] * 64)
            else:
                nb = _validate_n_bits(n_bits)
                req_w = (nb + 63) // 64
                if arr.shape[1] != req_w:
                    raise ValueError(
                        f"Packed uint64 array has {arr.shape[1]} words/row, expected {req_w} for n_bits={nb}"
                    )
            return arr, nb
        if fps.ndim == 2 and fps.dtype in (np.uint8, np.bool_):
            n, cols = fps.shape
            nb = _validate_n_bits(cols if n_bits is None else n_bits)
            if nb > cols:
                raise ValueError(f"Unpacked bit array has {cols} columns < n_bits={nb}")
            w = (nb + 63) // 64
            if w == 0:
                return np.empty((n, 0), dtype=np.uint64), 0
            packed_bytes = np.packbits(fps[:, :nb], axis=1, bitorder="little")
            if packed_bytes.shape[1] == w * 8:
                return np.ascontiguousarray(packed_bytes).view("<u8"), nb
            buf = np.zeros((n, w * 8), dtype=np.uint8)
            buf[:, : packed_bytes.shape[1]] = packed_bytes
            return buf.view("<u8"), nb
        if fps.ndim == 1 and fps.dtype == np.uint64:
            arr = np.ascontiguousarray(fps).reshape(1, -1)
            return _pack_2d_with_nbits(arr, n_bits)
        arr = np.asarray(fps)
        if arr.ndim == 2:
            return _pack_2d_with_nbits(arr.astype(np.uint8, copy=False), n_bits)
        raise ValueError(f"Expected 2D fingerprint array, got shape {arr.shape}")
    if isinstance(fps, (list, tuple)):
        if len(fps) == 0:
            nb = 0 if n_bits is None else _validate_n_bits(n_bits)
            w = (nb + 63) // 64
            return np.empty((0, w), dtype=np.uint64), nb
        if _is_rdkit_bv(fps[0]):
            return _pack_rdkit_sequence(fps, n_bits)
        if _is_mol_or_smiles(fps[0]):
            from .morgan import morgan_fingerprints

            nb = 2048 if n_bits is None else _validate_n_bits(n_bits)
            arr = morgan_fingerprints(fps, radius=radius, n_bits=nb, backend=backend, threads=threads)
            return arr, nb
        return _pack_2d_with_nbits(np.asarray(fps), n_bits)
    if _is_rdkit_bv(fps):
        arr, detected = _pack_single_rdkit_bv(fps)
        if n_bits is not None:
            nb = _validate_n_bits(n_bits)
            if nb != detected:
                raise ValueError(f"RDKit fingerprint has {detected} bits, expected n_bits={nb}")
            return arr.reshape(1, -1), nb
        return arr.reshape(1, -1), detected
    if _is_mol_or_smiles(fps):
        from .morgan import morgan_fingerprints

        nb = 2048 if n_bits is None else _validate_n_bits(n_bits)
        arr = morgan_fingerprints(fps, radius=radius, n_bits=nb, backend=backend, threads=threads)
        return arr.reshape(1, -1), nb
    return _pack_2d_with_nbits(list(fps), n_bits, radius=radius, backend=backend, threads=threads)


def pack_fingerprints(
    fps: Any,
    n_bits: Optional[int] = None,
    *,
    radius: int = 2,
    backend: str | int = "auto",
    threads: int = 0,
) -> np.ndarray:
    """Pack fingerprints into canonical little-endian contiguous `np.uint64` array.

    Accepts:
    - A single RDKit `ExplicitBitVect` / `SparseBitVect`, SMILES `str`, `FastMol`, or `Chem.Mol`
      -> returns 1D `(W,)` `uint64`.
    - A sequence of RDKit bit vectors, SMILES `str`, `FastMol`, or `Chem.Mol`
      -> returns 2D `(N, W)` `uint64`.
    - A 1D/2D NumPy `uint8`/`bool` bit array -> packs little-endian to `(W,)` or `(N, W)` `uint64`.
    - An already-packed `uint64` array -> returns C-contiguous `uint64` view (zero-copy).
    """
    if _is_rdkit_bv(fps) or _is_mol_or_smiles(fps):
        arr, _ = _pack_1d_with_nbits(fps, n_bits, radius=radius, backend=backend, threads=threads)
        return arr
    if isinstance(fps, np.ndarray) and fps.ndim == 1:
        arr, _ = _pack_1d_with_nbits(fps, n_bits, radius=radius, backend=backend, threads=threads)
        return arr
    arr, _ = _pack_2d_with_nbits(fps, n_bits, radius=radius, backend=backend, threads=threads)
    return arr


def tanimoto_hardware_info() -> dict[str, bool]:
    """Return runtime-detected CPU acceleration features available to the Rust engine."""
    mask = int(_tlib().tanimoto_hardware_info_c())
    return {
        "popcnt": bool(mask & 1),
        "avx2": bool(mask & 2),
        "avx512": bool(mask & 4),
        "avx512_vpopcntdq": bool(mask & 8),
    }


def _ptr_u64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_U64_P) if arr.size else None


def _copy_and_free_result(
    lib: ctypes.CDLL,
    res: _CTanimotoSearchResult,
    *,
    include_rows: bool,
) -> tuple[np.ndarray, ...]:
    try:
        n = int(res.len)
        indices = np.empty(n, dtype=np.uint32)
        scores = np.empty(n, dtype=np.float64)
        if n > 0:
            ctypes.memmove(indices.ctypes.data, res.indices, n * 4)
            ctypes.memmove(scores.ctypes.data, res.scores, n * 8)
        if include_rows:
            rn = int(res.rows_len)
            rows = np.empty(rn, dtype=np.uint32)
            if rn > 0:
                ctypes.memmove(rows.ctypes.data, res.rows, rn * 4)
            return rows, indices, scores
        return indices, scores
    finally:
        lib.tanimoto_result_free_c(res)


def tanimoto_similarity(
    fp1: Any,
    fp2: Any,
    *,
    n_bits: Optional[int] = None,
    radius: int = 2,
    backend: str | int = "auto",
) -> float:
    """Exact pairwise RDKit-compatible Tanimoto similarity (`T(0, 0) = 0.0`)."""
    # Fast path for pre-packed contiguous uint64 1D arrays (minimal ctypes overhead):
    if (
        isinstance(fp1, np.ndarray)
        and isinstance(fp2, np.ndarray)
        and fp1.dtype == np.uint64
        and fp2.dtype == np.uint64
        and fp1.ndim == 1
        and fp2.ndim == 1
        and fp1.flags.c_contiguous
        and fp2.flags.c_contiguous
    ):
        w1 = fp1.shape[0]
        if w1 != fp2.shape[0]:
            raise ValueError(f"Fingerprint lengths differ: {w1 * 64} vs {fp2.shape[0] * 64}")
        if n_bits is None:
            nb = w1 * 64
        else:
            nb = _validate_n_bits(n_bits)
            if w1 != (nb + 63) // 64:
                raise ValueError(f"Packed uint64 array has {w1} words, expected {(nb + 63) // 64} for n_bits={nb}")
        fn = _FN_PAIRWISE
        if fn is None:
            fn = _tlib().tanimoto_pairwise_c
        return float(
            fn(
                ctypes.cast(fp1.ctypes.data, _U64_P) if w1 else None,
                ctypes.cast(fp2.ctypes.data, _U64_P) if w1 else None,
                nb,
                _parse_backend(backend),
            )
        )
    a, nb1 = _pack_1d_with_nbits(fp1, n_bits, radius=radius, backend=backend)
    b, nb2 = _pack_1d_with_nbits(fp2, n_bits, radius=radius, backend=backend)
    nb = nb1 if n_bits is None else _validate_n_bits(n_bits)
    if nb1 != nb2 and n_bits is None:
        raise ValueError(f"Fingerprint lengths differ: {nb1} vs {nb2}")
    return float(
        _tlib().tanimoto_pairwise_c(_ptr_u64(a), _ptr_u64(b), nb, _parse_backend(backend))
    )


def _prepare_out_f64(out: Optional[np.ndarray], expected_shape: tuple[int, ...]) -> np.ndarray:
    if out is None:
        return np.empty(expected_shape, dtype=np.float64)
    if not isinstance(out, np.ndarray):
        raise TypeError(f"out must be a numpy.ndarray, got {type(out).__name__}")
    if out.dtype != np.float64:
        raise ValueError(f"out must have dtype float64, got {out.dtype}")
    if out.shape != expected_shape:
        raise ValueError(f"out has shape {out.shape}, expected {expected_shape}")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if not out.flags.writeable:
        raise ValueError("out must be writeable")
    return out


def tanimoto_pairwise_batch(
    fps1: Any,
    fps2: Any,
    *,
    n_bits: Optional[int] = None,
    radius: int = 2,
    backend: str | int = "auto",
    threads: int = 1,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact elementwise pairwise Tanimoto for aligned batches `(N, W)` vs `(N, W)` (or SMILES)."""
    a, nb1 = _pack_2d_with_nbits(fps1, n_bits, radius=radius, backend=backend, threads=threads)
    b, nb2 = _pack_2d_with_nbits(fps2, n_bits, radius=radius, backend=backend, threads=threads)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"Batch sizes differ: {a.shape[0]} vs {b.shape[0]}")
    nb = nb1 if n_bits is None else int(n_bits)
    if nb1 != nb2 and n_bits is None:
        raise ValueError(f"Fingerprint lengths differ: {nb1} vs {nb2}")
    n = int(a.shape[0])
    out_arr = _prepare_out_f64(out, (n,))
    if n > 0:
        _tlib().tanimoto_pairwise_batch_c(
            _ptr_u64(a),
            _ptr_u64(b),
            n,
            nb,
            out_arr.ctypes.data_as(_F64_P),
            _parse_backend(backend),
            int(threads),
        )
    return out_arr


def bulk_tanimoto(
    query: Any,
    targets: Any,
    *,
    n_bits: Optional[int] = None,
    radius: int = 2,
    backend: str | int = "auto",
    threads: int = 1,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact 1-to-N bulk Tanimoto similarity against an unindexed target batch (or SMILES)."""
    q, nbq = _pack_1d_with_nbits(query, n_bits, radius=radius, backend=backend, threads=1)
    t, nbt = _pack_2d_with_nbits(targets, n_bits, radius=radius, backend=backend, threads=threads)
    nb = nbt if n_bits is None else int(n_bits)
    if nbq != nb and n_bits is None and t.shape[0] > 0:
        raise ValueError(f"Query bit length ({nbq}) != target bit length ({nbt})")
    n = int(t.shape[0])
    out_arr = _prepare_out_f64(out, (n,))
    if n > 0:
        _tlib().tanimoto_bulk_c(
            _ptr_u64(q),
            _ptr_u64(t),
            n,
            nb,
            out_arr.ctypes.data_as(_F64_P),
            _parse_backend(backend),
            int(threads),
        )
    return out_arr


def all_pairs_tanimoto(
    fps: Any,
    other: Any = None,
    *,
    n_bits: Optional[int] = None,
    radius: int = 2,
    upper_triangle: bool = False,
    backend: str | int = "auto",
    threads: int = 1,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact N-to-N (or N-to-M if `other` is given) Tanimoto similarity matrix.

    Accepts packed `uint64` arrays, NumPy bit arrays, RDKit bit vectors, or SMILES strings.
    When `other is None` and `upper_triangle=True`, returns a condensed 1D `float64`
    vector of length `N*(N-1)//2` containing row-major pairs `(i, j)` for `0 <= i < j < N`.
    """
    a, nba = _pack_2d_with_nbits(fps, n_bits, radius=radius, backend=backend, threads=threads)
    na = int(a.shape[0])
    if other is not None:
        b, nbb = _pack_2d_with_nbits(other, n_bits, radius=radius, backend=backend, threads=threads)
        nb_len = int(b.shape[0])
        nb = nba if n_bits is None else int(n_bits)
        if nba != nbb and n_bits is None and na > 0 and nb_len > 0:
            raise ValueError(f"Bit lengths differ: {nba} vs {nbb}")
        out_arr = _prepare_out_f64(out, (na, nb_len))
        if na > 0 and nb_len > 0:
            _tlib().tanimoto_cross_pairs_c(
                _ptr_u64(a),
                na,
                _ptr_u64(b),
                nb_len,
                nb,
                out_arr.ctypes.data_as(_F64_P),
                _parse_backend(backend),
                int(threads),
            )
        return out_arr

    nb = nba if n_bits is None else int(n_bits)
    if upper_triangle:
        out_len = na * max(0, na - 1) // 2
        out_arr = _prepare_out_f64(out, (out_len,))
    else:
        out_arr = _prepare_out_f64(out, (na, na))
    if out_arr.size > 0:
        _tlib().tanimoto_all_pairs_c(
            _ptr_u64(a),
            na,
            nb,
            1 if upper_triangle else 0,
            out_arr.ctypes.data_as(_F64_P),
            _parse_backend(backend),
            int(threads),
        )
    return out_arr


class TanimotoIndex:
    """Pre-indexed Lean-4-verified Tanimoto similarity database backed by native Rust.

    Supports exact:
    - `bulk_similarity`: Hybrid Bit-Plane CSA + Tiled CSR Sparse Posting 1-to-N
    - `all_pairs_similarity`: Upper-triangle or full N-to-N similarity matrix
    - `threshold_search` / `batch_threshold_search`: 5-stage exact prefix + OR-fold128 +
      Lipkus multi-pivot + two-sided Hamming early-stop threshold screening
    - `all_pairs_threshold`: Exact all-pairs similarity join above threshold
    - `topk_search` / `batch_topk_search`: Best-First popcount-bucket + division-free heap Top-K
    """

    __slots__ = (
        "_lib",
        "_ptr",
        "_n",
        "_n_bits",
        "_w",
        "_morgan_radius",
        "_buf_idx",
        "_buf_scores",
        "_buf_idx_ptr",
        "_buf_scores_ptr",
        "_fn_bulk",
        "_fn_thresh_into",
        "_fn_topk",
        "_fn_has_match",
        "_fn_batch_has_match",
    )

    def __init__(
        self,
        fps: Any,
        n_bits: Optional[int] = None,
        *,
        radius: int = 2,
        backend: str | int = "auto",
        threads: int = 0,
    ):
        packed, nb = _pack_2d_with_nbits(fps, n_bits, radius=radius, backend=backend, threads=threads)
        self._lib = _tlib()
        self._n = int(packed.shape[0])
        self._n_bits = int(nb)
        self._w = (self._n_bits + 63) // 64
        self._morgan_radius = int(radius)
        ptr = self._lib.tanimoto_index_build_c(_ptr_u64(packed), self._n, self._n_bits, 0)
        if not ptr:
            raise MemoryError("Failed to allocate native TanimotoIndex")
        self._ptr = ptr
        init_cap = min(max(self._n, 64), 4096)
        self._buf_idx = np.empty(init_cap, dtype=np.uint32)
        self._buf_scores = np.empty(init_cap, dtype=np.float64)
        self._buf_idx_ptr = self._buf_idx.ctypes.data_as(_U32_P)
        self._buf_scores_ptr = self._buf_scores.ctypes.data_as(_F64_P)
        self._fn_bulk = self._lib.tanimoto_index_bulk_c
        self._fn_thresh_into = self._lib.tanimoto_index_threshold_into_c
        self._fn_topk = self._lib.tanimoto_index_topk_c
        self._fn_has_match = self._lib.tanimoto_index_has_match_c
        self._fn_batch_has_match = self._lib.tanimoto_index_batch_has_match_c

    @classmethod
    def from_rdkit(cls, fps: Sequence[Any]) -> TanimotoIndex:
        """Build a `TanimotoIndex` directly from a sequence of RDKit bit vectors."""
        return cls(fps)

    @classmethod
    def from_smiles(
        cls,
        smiles: Sequence[str],
        *,
        radius: int = 2,
        n_bits: int = 2048,
        backend: str | int = "auto",
        threads: int = 0,
    ) -> TanimotoIndex:
        """Build a `TanimotoIndex` directly from SMILES using the native Rust Morgan engine."""
        from .morgan import morgan_fingerprints

        packed = morgan_fingerprints(
            smiles, radius=radius, n_bits=n_bits, backend=backend, threads=threads
        )
        return cls(packed, n_bits=n_bits, radius=radius)

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            self._lib.tanimoto_index_free_c(ptr)

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> TanimotoIndex:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return self._n

    @property
    def n_bits(self) -> int:
        return self._n_bits

    @property
    def n_words(self) -> int:
        return self._w

    def _require_open(self) -> Any:
        ptr = self._ptr
        if not ptr:
            raise RuntimeError("TanimotoIndex has been closed")
        return ptr

    def _prep_query(self, query: Any, *, backend: str | int = "auto") -> np.ndarray:
        if (
            isinstance(query, np.ndarray)
            and query.dtype == np.uint64
            and query.ndim == 1
            and query.flags.c_contiguous
        ):
            if query.shape[0] != self._w:
                raise ValueError(f"Expected query with {self._w} u64 words, got {query.shape[0]}")
            return query
        arr, _ = _pack_1d_with_nbits(
            query, self._n_bits, radius=self._morgan_radius, backend=backend, threads=1
        )
        if arr.shape[0] != self._w:
            raise ValueError(f"Expected query with {self._w} u64 words, got {arr.shape[0]}")
        return arr

    def _prep_queries(
        self,
        queries: Any,
        *,
        backend: str | int = "auto",
        threads: int = 1,
    ) -> np.ndarray:
        if (
            isinstance(queries, np.ndarray)
            and queries.dtype == np.uint64
            and queries.ndim == 2
            and queries.flags.c_contiguous
        ):
            if queries.shape[1] != self._w:
                raise ValueError(
                    f"Expected queries with {self._w} u64 words, got {queries.shape[1]}"
                )
            return queries
        arr, _ = _pack_2d_with_nbits(
            queries, self._n_bits, radius=self._morgan_radius, backend=backend, threads=threads
        )
        if arr.shape[0] > 0 and arr.shape[1] != self._w:
            raise ValueError(f"Expected queries with {self._w} u64 words, got {arr.shape[1]}")
        return arr

    def bulk_similarity(
        self,
        query: Any,
        *,
        backend: str | int = "auto",
        threads: int = 1,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact 1-to-N Tanimoto similarities against all indexed fingerprints."""
        ptr = self._require_open()
        q = self._prep_query(query, backend=backend)
        out_arr = _prepare_out_f64(out, (self._n,))
        if self._n > 0:
            self._fn_bulk(
                ptr,
                ctypes.cast(q.ctypes.data, _U64_P) if q.size else None,
                ctypes.cast(out_arr.ctypes.data, _F64_P),
                _parse_backend(backend),
                int(threads),
            )
        return out_arr

    def all_pairs_similarity(
        self,
        *,
        upper_triangle: bool = False,
        backend: str | int = "auto",
        threads: int = 1,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact N-to-N similarity matrix (or condensed upper-triangle vector)."""
        ptr = self._require_open()
        n = self._n
        if upper_triangle:
            out_arr = _prepare_out_f64(out, (n * max(0, n - 1) // 2,))
        else:
            out_arr = _prepare_out_f64(out, (n, n))
        if out_arr.size > 0:
            self._lib.tanimoto_index_all_pairs_c(
                ptr,
                1 if upper_triangle else 0,
                out_arr.ctypes.data_as(_F64_P),
                _parse_backend(backend),
                int(threads),
            )
        return out_arr

    def threshold_search(
        self,
        query: Any,
        threshold: float = 0.7,
        *,
        num: Optional[int] = None,
        den: Optional[int] = None,
        backend: str | int = "auto",
        threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact 1-to-N threshold search: returns `(indices: uint32, scores: float64)`
        for all targets satisfying `T(query, target) >= threshold` (or `>= num / den`).
        """
        ptr = self._require_open()
        q = self._prep_query(query, backend=backend)
        use_rat = 1 if (num is not None or den is not None) else 0
        if use_rat:
            p_val, q_val = _validate_rational(num, den)
            tau_val = 0.0
        else:
            p_val, q_val = 0, 1
            tau_val = float(threshold)

        bcode = _parse_backend(backend)
        t_val = int(threads)

        # Ensure scratch is large enough for threshold <= 0 immediately to avoid retry:
        if (use_rat and p_val == 0) or (not use_rat and tau_val <= 0.0):
            if self._buf_idx.size < self._n:
                self._buf_idx = np.empty(self._n, dtype=np.uint32)
                self._buf_scores = np.empty(self._n, dtype=np.float64)
                self._buf_idx_ptr = self._buf_idx.ctypes.data_as(_U32_P)
                self._buf_scores_ptr = self._buf_scores.ctypes.data_as(_F64_P)

        q_ptr = ctypes.cast(q.ctypes.data, _U64_P) if q.size else None
        cap = int(self._buf_idx.size)
        ret = int(
            self._fn_thresh_into(
                ptr,
                q_ptr,
                tau_val,
                p_val,
                q_val,
                use_rat,
                self._buf_idx_ptr,
                self._buf_scores_ptr,
                cap,
                bcode,
                t_val,
            )
        )
        if ret >= 0:
            return self._buf_idx[:ret].copy(), self._buf_scores[:ret].copy()

        needed = -ret - 1
        new_cap = max(needed, cap * 2)
        self._buf_idx = np.empty(new_cap, dtype=np.uint32)
        self._buf_scores = np.empty(new_cap, dtype=np.float64)
        self._buf_idx_ptr = self._buf_idx.ctypes.data_as(_U32_P)
        self._buf_scores_ptr = self._buf_scores.ctypes.data_as(_F64_P)
        ret2 = int(
            self._fn_thresh_into(
                ptr,
                q_ptr,
                tau_val,
                p_val,
                q_val,
                use_rat,
                self._buf_idx_ptr,
                self._buf_scores_ptr,
                new_cap,
                bcode,
                t_val,
            )
        )
        return self._buf_idx[:ret2].copy(), self._buf_scores[:ret2].copy()

    def batch_threshold_search(
        self,
        queries: Any,
        threshold: float = 0.7,
        *,
        num: Optional[int] = None,
        den: Optional[int] = None,
        backend: str | int = "auto",
        threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact Q-to-N batch threshold search returning CSR `(indptr, indices, scores)`."""
        ptr = self._require_open()
        qs = self._prep_queries(queries, backend=backend, threads=threads)
        nq = int(qs.shape[0])
        use_rat = 1 if (num is not None or den is not None) else 0
        if use_rat:
            p_val, q_val = _validate_rational(num, den)
            tau_val = 0.0
        else:
            p_val, q_val = 0, 1
            tau_val = float(threshold)
        res = self._lib.tanimoto_index_batch_threshold_c(
            ptr,
            _ptr_u64(qs),
            nq,
            tau_val,
            p_val,
            q_val,
            use_rat,
            _parse_backend(backend),
            int(threads),
        )
        indptr, indices, scores = _copy_and_free_result(self._lib, res, include_rows=True)
        return indptr, indices, scores

    def all_pairs_threshold(
        self,
        threshold: float = 0.7,
        *,
        num: Optional[int] = None,
        den: Optional[int] = None,
        upper_triangle: bool = True,
        backend: str | int = "auto",
        threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact all-pairs threshold join returning `(rows, cols, scores)`."""
        ptr = self._require_open()
        use_rat = 1 if (num is not None or den is not None) else 0
        if use_rat:
            p_val, q_val = _validate_rational(num, den)
            tau_val = 0.0
        else:
            p_val, q_val = 0, 1
            tau_val = float(threshold)
        res = self._lib.tanimoto_index_all_pairs_threshold_c(
            ptr,
            tau_val,
            p_val,
            q_val,
            use_rat,
            1 if upper_triangle else 0,
            _parse_backend(backend),
            int(threads),
        )
        rows, cols, scores = _copy_and_free_result(self._lib, res, include_rows=True)
        return rows, cols, scores

    def topk_search(
        self,
        query: Any,
        k: int = 10,
        *,
        min_threshold: float = 0.0,
        backend: str | int = "auto",
        threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact Top-K search returning `(indices: uint32, scores: float64)` sorted descending."""
        ptr = self._require_open()
        q = self._prep_query(query, backend=backend)
        k_eff = min(max(0, int(k)), self._n)
        if k_eff == 0:
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float64)
        out_idx = np.empty(k_eff, dtype=np.uint32)
        out_scores = np.empty(k_eff, dtype=np.float64)
        cnt = int(
            self._fn_topk(
                ptr,
                ctypes.cast(q.ctypes.data, _U64_P) if q.size else None,
                k_eff,
                float(min_threshold),
                ctypes.cast(out_idx.ctypes.data, _U32_P),
                ctypes.cast(out_scores.ctypes.data, _F64_P),
                _parse_backend(backend),
                int(threads),
            )
        )
        if cnt == k_eff:
            return out_idx, out_scores
        return out_idx[:cnt].copy(), out_scores[:cnt].copy()

    def batch_topk_search(
        self,
        queries: Any,
        k: int = 10,
        *,
        min_threshold: float = 0.0,
        return_counts: bool = False,
        backend: str | int = "auto",
        threads: int = 1,
    ) -> tuple[np.ndarray, ...]:
        """Exact Q-to-N batch Top-K search returning `(indices[Q, k], scores[Q, k])`
        (or `(indices, scores, counts)` if `return_counts=True`).
        """
        ptr = self._require_open()
        qs = self._prep_queries(queries, backend=backend, threads=threads)
        nq = int(qs.shape[0])
        k_eff = min(max(0, int(k)), self._n)
        out_idx = np.full((nq, k_eff), 0xFFFFFFFF, dtype=np.uint32)
        out_scores = np.full((nq, k_eff), -1.0, dtype=np.float64)
        counts = np.zeros(nq, dtype=np.uint32)
        if nq > 0 and k_eff > 0:
            self._lib.tanimoto_index_batch_topk_c(
                ptr,
                _ptr_u64(qs),
                nq,
                k_eff,
                float(min_threshold),
                out_idx.ctypes.data_as(_U32_P),
                out_scores.ctypes.data_as(_F64_P),
                counts.ctypes.data_as(_U32_P),
                _parse_backend(backend),
                int(threads),
            )
        if return_counts:
            return out_idx, out_scores, counts
        return out_idx, out_scores

    def has_match(
        self,
        query: Any,
        threshold: float = 0.7,
        *,
        strict: bool = False,
        num: Optional[int] = None,
        den: Optional[int] = None,
        backend: str | int = "auto",
        threads: int = 1,
    ) -> bool:
        """Exact existential witness test: returns `True` iff there exists an indexed
        fingerprint `r` with `T(query, r) >= threshold` (or `>` when `strict=True`).
        Short-circuits immediately on the first verified witness.
        """
        ptr = self._require_open()
        q = self._prep_query(query, backend=backend)
        use_rat = 1 if (num is not None or den is not None) else 0
        if use_rat:
            p_val, q_val = _validate_rational(num, den)
            tau_val = 0.0
        else:
            p_val, q_val = 0, 1
            tau_val = float(threshold)
        return bool(
            self._fn_has_match(
                ptr,
                ctypes.cast(q.ctypes.data, _U64_P) if q.size else None,
                tau_val,
                p_val,
                q_val,
                use_rat,
                1 if strict else 0,
                _parse_backend(backend),
                int(threads),
            )
        )

    def batch_has_match(
        self,
        queries: Any,
        threshold: float = 0.7,
        *,
        strict: bool = False,
        num: Optional[int] = None,
        den: Optional[int] = None,
        backend: str | int = "auto",
        threads: int = 1,
    ) -> np.ndarray:
        """Exact batch existential witness test returning a 1D `bool` array of length `Q`
        where `True` indicates the query has at least one matching neighbor in this index.
        """
        ptr = self._require_open()
        qs = self._prep_queries(queries, backend=backend, threads=threads)
        nq = int(qs.shape[0])
        use_rat = 1 if (num is not None or den is not None) else 0
        if use_rat:
            p_val, q_val = _validate_rational(num, den)
            tau_val = 0.0
        else:
            p_val, q_val = 0, 1
            tau_val = float(threshold)
        out = np.empty(nq, dtype=np.bool_)
        if nq > 0:
            self._fn_batch_has_match(
                ptr,
                _ptr_u64(qs),
                nq,
                tau_val,
                p_val,
                q_val,
                use_rat,
                1 if strict else 0,
                out.ctypes.data_as(_U8_P),
                _parse_backend(backend),
                int(threads),
            )
        return out

    def exclude_similar(
        self,
        queries: Any,
        threshold: float = 0.7,
        *,
        strict: bool = False,
        num: Optional[int] = None,
        den: Optional[int] = None,
        return_mask: bool = False,
        backend: str | int = "auto",
        threads: int = 1,
    ) -> np.ndarray:
        """Exclude candidates in `queries` that have ANY neighbor in this index with
        `T(q, r) >= threshold` (or `>` when `strict=True`).

        Returns:
        - `keep_indices` (`np.ndarray[uint32]`) by default, or
        - `keep_mask` (`np.ndarray[bool]`, `True` = kept) when `return_mask=True`.
        """
        matched = self.batch_has_match(
            queries,
            threshold,
            strict=strict,
            num=num,
            den=den,
            backend=backend,
            threads=threads,
        )
        keep_mask = np.logical_not(matched)
        if return_mask:
            return keep_mask
        return np.flatnonzero(keep_mask).astype(np.uint32)

    def filter_library(
        self,
        exclude: Any,
        threshold: float = 0.7,
        *,
        strict: bool = False,
        num: Optional[int] = None,
        den: Optional[int] = None,
        return_mask: bool = False,
        return_bitset: bool = False,
        backend: str | int = "auto",
        threads: int = 0,
    ) -> np.ndarray:
        """Inverted `|L| >> |E|` library exclusion on this pre-indexed library (`shared_excluded_skip_exact`).

        Queries this indexed library `L` (`len(self)` molecules) with a small exclusion set `exclude`,
        maintaining a shared 1-bit/mol `excluded` bitset to skip already-excluded candidates in `O(1)`.

        Returns:
        - `keep_indices` (`np.ndarray[uint32]`) by default,
        - `keep_mask` (`np.ndarray[bool]`, `True` = kept) when `return_mask=True`, or
        - `excluded_bitset` (`np.ndarray[uint64]`, length `(len(self) + 63) // 64`, bit `i` = `1` iff
          excluded) when `return_bitset=True`.
        """
        if return_mask and return_bitset:
            raise ValueError("Specify at most one of return_mask=True or return_bitset=True")
        ptr = self._require_open()
        use_rat = 1 if (num is not None or den is not None) else 0
        if use_rat:
            p_val, q_val = _validate_rational(num, den)
            tau_val = 0.0
        else:
            p_val, q_val = 0, 1
            tau_val = float(threshold)
        bcode = _parse_backend(backend)
        if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or int(threads) < 0:
            raise ValueError(f"threads must be a non-negative integer, got {threads!r}")
        thr = int(threads)

        excl_arr = self._prep_queries(exclude, backend=backend, threads=thr)
        n_lib = self._n
        n_words = (n_lib + 63) // 64
        if n_lib == 0:
            if return_bitset:
                return np.empty(0, dtype=np.uint64)
            return np.empty(0, dtype=np.bool_ if return_mask else np.uint32)

        out_bits = np.empty(n_words, dtype=np.uint64)
        self._lib.tanimoto_index_filter_library_c(
            ptr,
            _ptr_u64(excl_arr),
            int(excl_arr.shape[0]),
            tau_val,
            p_val,
            q_val,
            use_rat,
            1 if strict else 0,
            _ptr_u64(out_bits),
            n_words,
            bcode,
            thr,
        )
        if return_bitset:
            return out_bits
        excl_mask = np.unpackbits(out_bits.view(np.uint8), bitorder="little")[:n_lib].astype(
            np.bool_, copy=False
        )
        keep_mask = np.logical_not(excl_mask)
        if return_mask:
            return keep_mask
        return np.flatnonzero(keep_mask).astype(np.uint32)


def exclude_similar(
    candidates: Any,
    reference: Any,
    threshold: float = 0.7,
    *,
    strict: bool = False,
    num: Optional[int] = None,
    den: Optional[int] = None,
    n_bits: Optional[int] = None,
    radius: int = 2,
    return_mask: bool = False,
    backend: str | int = "auto",
    threads: int = 1,
) -> np.ndarray:
    """Cross-set threshold exclusion: keep candidates `c` iff NO reference `r` satisfies
    `T(c, r) >= threshold` (or `>` when `strict=True`).

    `reference` may be an existing `TanimotoIndex` or any fingerprint/SMILES batch accepted by
    `pack_fingerprints` / `morgan_fingerprints`.
    """
    if isinstance(reference, TanimotoIndex):
        if n_bits is not None:
            nb_req = _validate_n_bits(n_bits)
            if nb_req != reference.n_bits:
                raise ValueError(
                    f"n_bits={nb_req} does not match reference TanimotoIndex.n_bits={reference.n_bits}"
                )
        return reference.exclude_similar(
            candidates,
            threshold,
            strict=strict,
            num=num,
            den=den,
            return_mask=return_mask,
            backend=backend,
            threads=threads,
        )

    use_rat = num is not None or den is not None
    if use_rat:
        _validate_rational(num, den)
    _parse_backend(backend)

    cand_arr, nb_c = _pack_2d_with_nbits(candidates, n_bits, radius=radius, backend=backend, threads=threads)
    ref_arr, nb_r = _pack_2d_with_nbits(reference, n_bits, radius=radius, backend=backend, threads=threads)
    nc = int(cand_arr.shape[0])
    nr = int(ref_arr.shape[0])
    if n_bits is None and nc > 0 and nr > 0 and nb_c != nb_r:
        raise ValueError(f"Candidate bit length ({nb_c}) != reference bit length ({nb_r})")
    if nc == 0:
        return np.empty(0, dtype=np.bool_ if return_mask else np.uint32)
    if nr == 0:
        if return_mask:
            return np.ones(nc, dtype=np.bool_)
        return np.arange(nc, dtype=np.uint32)

    nb = nb_r if n_bits is None else _validate_n_bits(n_bits)
    with TanimotoIndex(ref_arr, n_bits=nb, radius=radius) as idx:
        return idx.exclude_similar(
            cand_arr,
            threshold,
            strict=strict,
            num=num,
            den=den,
            return_mask=return_mask,
            backend=backend,
            threads=threads,
        )


def sphere_exclude(
    fps: Any,
    threshold: float = 0.7,
    *,
    strict: bool = False,
    num: Optional[int] = None,
    den: Optional[int] = None,
    n_bits: Optional[int] = None,
    radius: int = 2,
    return_mask: bool = False,
    backend: str | int = "auto",
    threads: int = 1,
) -> np.ndarray:
    """Exact greedy sequential sphere exclusion (RDKit `LeaderPicker` self-exclusion).

    Accepts packed `uint64` arrays, NumPy bit arrays, RDKit bit vectors, or SMILES strings.
    Processes `fps` in input order, keeping index `i` iff no previously kept index `j < i`
    satisfies `T(fps[i], fps[j]) >= threshold` (or `>` when `strict=True`).

    Guarantees (Lean-4-verified in `ApproxMces/TanimotoExclude.lean`):
    - Pairwise separation: all distinct kept `i, j` satisfy `T(i, j) < threshold` (or `<=` if `strict`).
    - Sequential maximality: every excluded `i` has a kept witness `j < i` matching the threshold.
    - Duplicate-free output even on empty bit vectors (`T(0, 0) = 0.0`).
    """
    use_rat = 1 if (num is not None or den is not None) else 0
    if use_rat:
        p_val, q_val = _validate_rational(num, den)
        tau_val = 0.0
    else:
        p_val, q_val = 0, 1
        tau_val = float(threshold)
    bcode = _parse_backend(backend)
    packed, nb = _pack_2d_with_nbits(fps, n_bits, radius=radius, backend=backend, threads=threads)
    n = int(packed.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.bool_ if return_mask else np.uint32)
    keep_mask = np.empty(n, dtype=np.bool_)
    _tlib().tanimoto_sphere_exclude_c(
        _ptr_u64(packed),
        n,
        nb,
        tau_val,
        p_val,
        q_val,
        use_rat,
        1 if strict else 0,
        keep_mask.ctypes.data_as(_U8_P),
        bcode,
        int(threads),
    )
    if return_mask:
        return keep_mask
    return np.flatnonzero(keep_mask).astype(np.uint32)
