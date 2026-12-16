"""
Billion-scale (80M-1B molecules) Lean-4-verified library exclusion (`|L| >> |E|`).

Provides two exact, 0-ULP RDKit-compatible modes backed by `rust/src/scale_filter.rs`,
`rust/src/smiles.rs`, `rust/src/morgan.rs`, and `ApproxMces/MorganProgressive.lean`:

1. **Mode 1 — Streaming Chunked Filter (Constant `O(|E|)` RAM):**
   - `filter_smiles_file(...)`: streams an arbitrarily large `.smi`/`.tsv`/`.csv` file in
     line-aligned byte chunks (default 8 MiB), applying Lean-verified Stage-1 atom-count
     pre-skip, progressive Round-0/Round-1 Union-Mask `U_E` early abort, and first-witness
     short-circuit verification without ever materializing a fingerprint matrix.
   - `filter_smiles_iter(...)`: streams any Python iterable of SMILES strings in chunks at
     constant `O(|E| + chunk_size)` RAM.

2. **Mode 2 — Reusable Sharded On-Disk `ShardedTanimotoLibrary` (Sublinear `o(N)` Repeated Queries):**
   - Builds versioned, endian-fixed binary shards (`mode="full"` with partial-read `Seek`
     prefix inverted index, or `mode="compact"` ~276 B/mol popcount-bucketed `Fold128` + FPs).
   - Queries small exclusion sets `E` across all shards in parallel using a shared 1-bit/mol
     `excluded` bitset (`shared_excluded_skip_exact` & `sharded_library_filter_exact`).
   - Emits surviving lines via a single sequential buffered pass (`apply_excluded_bitset_to_smiles_file`).

Any exotic SMILES outside the verified native fast path transparently invokes a GIL-safe
main-thread RDKit fallback callback, guaranteeing 100.000% bit-for-bit RDKit parity and
exact output line ordering at constant RAM.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import numpy as np
from rdkit import Chem

from .morgan import _rdkit_fp_into_row, _validate_morgan_nbits, _validate_radius, _validate_threads
from .tanimoto import (
    TanimotoIndex,
    _pack_2d_with_nbits,
    _parse_backend,
    _ptr_u64,
    _validate_rational,
)

_U64_P = ctypes.POINTER(ctypes.c_uint64)
_U8_P = ctypes.POINTER(ctypes.c_uint8)
_VOID_P = ctypes.c_void_p

_FALLBACK_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    _VOID_P,
    _U8_P,
    ctypes.c_size_t,
    ctypes.c_uint32,
    ctypes.c_uint32,
    _U64_P,
)


class _CScaleFilterStats(ctypes.Structure):
    _fields_ = [
        ("total_lines", ctypes.c_uint64),
        ("kept_lines", ctypes.c_uint64),
        ("excluded_lines", ctypes.c_uint64),
        ("pruned_atom_count", ctypes.c_uint64),
        ("pruned_r0", ctypes.c_uint64),
        ("pruned_r1", ctypes.c_uint64),
        ("pruned_index", ctypes.c_uint64),
        ("rdkit_fallbacks", ctypes.c_uint64),
        ("invalid_lines", ctypes.c_uint64),
        ("error_code", ctypes.c_int32),
        ("_pad", ctypes.c_uint32),
    ]


class _CShardBuildStats(ctypes.Structure):
    _fields_ = [
        ("total_mols", ctypes.c_uint64),
        ("num_shards", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint64),
        ("rdkit_fallbacks", ctypes.c_uint64),
        ("invalid_lines", ctypes.c_uint64),
        ("error_code", ctypes.c_int32),
        ("_pad", ctypes.c_uint32),
    ]


class _CShardLibraryInfo(ctypes.Structure):
    _fields_ = [
        ("total_mols", ctypes.c_uint64),
        ("num_shards", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint64),
        ("shard_size", ctypes.c_uint64),
        ("n_bits", ctypes.c_uint32),
        ("radius", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _CShardQueryStats(ctypes.Structure):
    _fields_ = [
        ("total_mols", ctypes.c_uint64),
        ("excluded_mols", ctypes.c_uint64),
        ("kept_mols", ctypes.c_uint64),
        ("shards_scanned", ctypes.c_uint64),
        ("bytes_read", ctypes.c_uint64),
        ("candidates_verified", ctypes.c_uint64),
        ("skipped_already_excluded", ctypes.c_uint64),
        ("error_code", ctypes.c_int32),
        ("_pad", ctypes.c_uint32),
    ]


_SCALE_BOUND_LIBS: set[int] = set()


def _bind_scale_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib_id = id(lib)
    if lib_id in _SCALE_BOUND_LIBS:
        return lib

    lib.scale_filter_smiles_file_c.argtypes = [
        _U8_P,
        ctypes.c_size_t,
        _U8_P,
        ctypes.c_size_t,
        _U64_P,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        _FALLBACK_CB_TYPE,
        _VOID_P,
        ctypes.POINTER(_CScaleFilterStats),
    ]
    lib.scale_filter_smiles_file_c.restype = ctypes.c_int32

    lib.scale_filter_smiles_batch_c.argtypes = [
        _U8_P,
        ctypes.c_size_t,
        ctypes.c_uint32,
        _VOID_P,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        _FALLBACK_CB_TYPE,
        _VOID_P,
        _U8_P,
        ctypes.POINTER(_CScaleFilterStats),
    ]
    lib.scale_filter_smiles_batch_c.restype = ctypes.c_int32

    lib.shard_library_build_from_smiles_file_c.argtypes = [
        _U8_P,
        ctypes.c_size_t,
        _U8_P,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        _FALLBACK_CB_TYPE,
        _VOID_P,
        ctypes.POINTER(_CShardBuildStats),
    ]
    lib.shard_library_build_from_smiles_file_c.restype = ctypes.c_int32

    lib.shard_library_open_c.argtypes = [
        _U8_P,
        ctypes.c_size_t,
        ctypes.POINTER(_CShardLibraryInfo),
    ]
    lib.shard_library_open_c.restype = _VOID_P

    lib.shard_library_free_c.argtypes = [_VOID_P]
    lib.shard_library_free_c.restype = None

    lib.shard_library_filter_bitset_c.argtypes = [
        _VOID_P,
        _U64_P,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        _U64_P,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_CShardQueryStats),
    ]
    lib.shard_library_filter_bitset_c.restype = ctypes.c_int32

    lib.apply_excluded_bitset_to_smiles_file_c.argtypes = [
        _U8_P,
        ctypes.c_size_t,
        _U8_P,
        ctypes.c_size_t,
        _U64_P,
        ctypes.c_uint64,
        ctypes.c_uint32,
        _U64_P,
    ]
    lib.apply_excluded_bitset_to_smiles_file_c.restype = ctypes.c_int32

    _SCALE_BOUND_LIBS.add(lib_id)
    return lib


def _slib() -> ctypes.CDLL:
    from . import _lib

    return _bind_scale_lib(_lib())


def _rdkit_fallback_trampoline(
    _user_data: Any,
    smiles_ptr: Any,
    smiles_len: int,
    radius: int,
    n_bits: int,
    out_fp: Any,
) -> int:
    try:
        raw = ctypes.string_at(smiles_ptr, int(smiles_len)) if smiles_len else b""
        try:
            smi = raw.decode("utf-8")
        except UnicodeDecodeError:
            return 1
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return 1
        w = (int(n_bits) + 63) // 64
        out_arr = np.ctypeslib.as_array(out_fp, shape=(w,))
        _rdkit_fp_into_row(mol, int(radius), int(n_bits), out_arr)
        return 0
    except Exception:
        return -1


# Module-level singleton callback kept alive for the lifetime of the interpreter.
_RDKIT_FALLBACK_CB = _FALLBACK_CB_TYPE(_rdkit_fallback_trampoline)


def _encode_path(path: str | os.PathLike[str]) -> tuple[np.ndarray, Any, int]:
    raw = os.fsencode(os.fspath(path))
    if not raw:
        raise ValueError("Path must be non-empty")
    buf = np.frombuffer(raw, dtype=np.uint8)
    return buf, buf.ctypes.data_as(_U8_P), len(raw)


def _parse_delimiter(delimiter: Optional[str | bytes]) -> int:
    if delimiter is None:
        return -1
    if isinstance(delimiter, str):
        enc = delimiter.encode("utf-8")
        if len(enc) != 1:
            raise ValueError(f"delimiter must be None or a single ASCII byte, got {delimiter!r}")
        return int(enc[0])
    if isinstance(delimiter, (bytes, bytearray)):
        if len(delimiter) != 1:
            raise ValueError(f"delimiter must be None or a single byte, got {delimiter!r}")
        return int(delimiter[0])
    raise TypeError(f"delimiter must be None, str, or bytes, got {type(delimiter).__name__}")


_ON_INVALID_MAP = {"error": 0, "keep": 1, "skip": 2}


def _parse_on_invalid(on_invalid: str) -> int:
    code = _ON_INVALID_MAP.get(on_invalid)
    if code is None:
        raise ValueError(
            f"Unknown on_invalid={on_invalid!r}; expected one of 'error', 'keep', 'skip'."
        )
    return code


_SHARD_MODE_MAP = {"full": 0, "compact": 1}


def _parse_shard_mode(mode: str | int) -> int:
    if isinstance(mode, bool):
        raise TypeError("mode must be 'full', 'compact', 0, or 1")
    if isinstance(mode, int):
        if mode in (0, 1):
            return mode
        raise ValueError(f"Unknown shard mode {mode}; expected 0 ('full') or 1 ('compact')")
    code = _SHARD_MODE_MAP.get(mode.lower())
    if code is None:
        raise ValueError(f"Unknown shard mode {mode!r}; expected 'full' or 'compact'")
    return code


def _raise_for_error(code: int, context: str) -> None:
    if code == 0:
        return
    if code == 1:
        raise ValueError(f"{context}: invalid argument or NULL pointer")
    if code == 2:
        raise OSError(f"{context}: file I/O error")
    if code == 3:
        raise ValueError(f"{context}: invalid SMILES encountered (on_invalid='error')")
    if code == 4:
        raise RuntimeError(f"{context}: RDKit fallback callback error")
    if code == 5:
        raise ValueError(f"{context}: corrupt or incompatible shard format")
    raise RuntimeError(f"{context}: unexpected error code {code}")


def _scale_stats_to_dict(st: _CScaleFilterStats) -> dict[str, int]:
    return {
        "total_lines": int(st.total_lines),
        "kept_lines": int(st.kept_lines),
        "excluded_lines": int(st.excluded_lines),
        "pruned_atom_count": int(st.pruned_atom_count),
        "pruned_r0": int(st.pruned_r0),
        "pruned_r1": int(st.pruned_r1),
        "pruned_index": int(st.pruned_index),
        "rdkit_fallbacks": int(st.rdkit_fallbacks),
        "invalid_lines": int(st.invalid_lines),
    }


def _pack_exclusion_set(
    exclude: Any,
    n_bits: Optional[int],
    radius: int,
    backend: str | int,
    threads: int,
) -> tuple[np.ndarray, int]:
    if isinstance(exclude, (list, tuple)) and len(exclude) == 0:
        nb = 2048 if n_bits is None else _validate_morgan_nbits(n_bits)
        w = (nb + 63) // 64
        return np.empty((0, w), dtype=np.uint64), nb
    arr, nb = _pack_2d_with_nbits(exclude, n_bits, radius=radius, backend=backend, threads=threads)
    if nb == 0:
        nb = 2048 if n_bits is None else _validate_morgan_nbits(n_bits)
        w = (nb + 63) // 64
        arr = np.empty((arr.shape[0], w), dtype=np.uint64)
    return arr, nb


def filter_smiles_file(
    input_path: str | os.PathLike[str],
    output_path: Optional[str | os.PathLike[str]],
    exclude: Any,
    threshold: float = 0.7,
    *,
    strict: bool = False,
    num: Optional[int] = None,
    den: Optional[int] = None,
    radius: int = 2,
    n_bits: Optional[int] = None,
    smiles_col: int = 0,
    delimiter: Optional[str | bytes] = None,
    has_header: bool = False,
    on_invalid: str = "error",
    chunk_bytes: int = 8 * 1024 * 1024,
    backend: str | int = "auto",
    threads: int = 0,
) -> dict[str, int]:
    """Stream-filter an arbitrarily large SMILES/TSV/CSV file at constant `O(|E|)` RAM.

    Removes every line whose molecule has exact RDKit Morgan/ECFP Tanimoto similarity
    `>= threshold` (or `>` when `strict=True`) to ANY molecule in `exclude`, preserving
    exact input line order and formatting.

    Parameters
    ----------
    input_path : path-like
        Input `.smi`, `.tsv`, or `.csv` file (arbitrary size; 64-bit offsets/counts).
    output_path : path-like or None
        Output file path for surviving lines. Pass `None` for count-only dry-run mode.
    exclude : sequence of SMILES / Mol / RDKit BitVect / NumPy array / packed uint64
        Small exclusion set `E`.
    threshold : float, default 0.7
        Tanimoto similarity cutoff (ignored if exact rational `num`/`den` are provided).
    strict : bool, default False
        Exclude when `T > threshold` instead of `T >= threshold`.
    radius : int, default 2
        Morgan fingerprint radius (`2` = ECFP4).
    n_bits : int or None, default None
        Fingerprint bit width (defaults to `2048` for SMILES or inferred from `exclude`).
    smiles_col : int, default 0
        0-based column index containing the SMILES string.
    delimiter : str, bytes, or None, default None
        `None` splits on ASCII whitespace (standard `.smi`); `"\t"` / `","` for TSV/CSV.
    has_header : bool, default False
        If `True`, copies the first line verbatim to `output_path` without parsing.
    on_invalid : {"error", "keep", "skip"}, default "error"
        Policy for invalid SMILES lines.
    chunk_bytes : int, default 8 MiB
        Streaming chunk buffer size in bytes (`0` uses Rust default 8 MiB).
    backend : {"auto", "algo", "opt", "naive"}, default "auto"
        Execution backend (`"algo"` = pure scalar 1T Lean-verified algorithm).
    threads : int, default 0
        Worker thread count (`0` = auto).

    Returns
    -------
    dict[str, int]
        Counters: `total_lines`, `kept_lines`, `excluded_lines`, `pruned_atom_count`,
        `pruned_r0`, `pruned_r1`, `pruned_index`, `rdkit_fallbacks`, `invalid_lines`.
    """
    r = _validate_radius(radius)
    bcode = _parse_backend(backend)
    thr = _validate_threads(threads)
    delim_code = _parse_delimiter(delimiter)
    inv_code = _parse_on_invalid(on_invalid)
    if isinstance(smiles_col, bool) or not isinstance(smiles_col, (int, np.integer)) or int(smiles_col) < 0:
        raise ValueError(f"smiles_col must be a non-negative integer, got {smiles_col!r}")
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, (int, np.integer)) or int(chunk_bytes) < 0:
        raise ValueError(f"chunk_bytes must be a non-negative integer, got {chunk_bytes!r}")

    use_rat = 1 if (num is not None or den is not None) else 0
    if use_rat:
        p_val, q_val = _validate_rational(num, den)
        tau_val = 0.0
    else:
        p_val, q_val = 0, 1
        tau_val = float(threshold)

    excl_arr, nb = _pack_exclusion_set(exclude, n_bits, r, backend, thr)
    nb = _validate_morgan_nbits(nb)

    in_buf, in_ptr, in_len = _encode_path(input_path)
    if output_path is not None:
        out_buf, out_ptr, out_len = _encode_path(output_path)
    else:
        out_buf, out_ptr, out_len = None, None, 0

    stats = _CScaleFilterStats()
    rc = int(
        _slib().scale_filter_smiles_file_c(
            in_ptr,
            in_len,
            out_ptr,
            out_len,
            _ptr_u64(excl_arr),
            int(excl_arr.shape[0]),
            r,
            nb,
            tau_val,
            p_val,
            q_val,
            use_rat,
            1 if strict else 0,
            int(smiles_col),
            delim_code,
            1 if has_header else 0,
            inv_code,
            int(chunk_bytes),
            bcode,
            thr,
            _RDKIT_FALLBACK_CB,
            None,
            ctypes.byref(stats),
        )
    )
    del in_buf, out_buf
    _raise_for_error(rc, "filter_smiles_file")
    return _scale_stats_to_dict(stats)


def filter_smiles_iter(
    smiles_iter: Iterable[str],
    exclude: Any,
    threshold: float = 0.7,
    *,
    strict: bool = False,
    num: Optional[int] = None,
    den: Optional[int] = None,
    radius: int = 2,
    n_bits: Optional[int] = None,
    on_invalid: str = "error",
    chunk_size: int = 65536,
    backend: str | int = "auto",
    threads: int = 0,
    stats: Optional[dict[str, int]] = None,
) -> Iterator[str]:
    """Stream-filter any Python iterable of SMILES strings at constant `O(|E| + chunk_size)` RAM.

    Yields each surviving SMILES string in exact input order without materializing an
    `(N, W)` fingerprint matrix for the stream. If a mutable dict is passed to `stats`,
    cumulative filter counters are accumulated into it in place.
    """
    r = _validate_radius(radius)
    bcode = _parse_backend(backend)
    thr = _validate_threads(threads)
    inv_code = _parse_on_invalid(on_invalid)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer)) or int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    csize = int(chunk_size)

    use_rat = 1 if (num is not None or den is not None) else 0
    if use_rat:
        p_val, q_val = _validate_rational(num, den)
        tau_val = 0.0
    else:
        p_val, q_val = 0, 1
        tau_val = float(threshold)

    if stats is not None:
        for k in (
            "total_lines",
            "kept_lines",
            "excluded_lines",
            "pruned_atom_count",
            "pruned_r0",
            "pruned_r1",
            "pruned_index",
            "rdkit_fallbacks",
            "invalid_lines",
        ):
            stats.setdefault(k, 0)

    owns_index = False
    if isinstance(exclude, TanimotoIndex):
        if n_bits is not None and _validate_morgan_nbits(n_bits) != exclude.n_bits:
            raise ValueError(
                f"n_bits={n_bits} does not match exclude TanimotoIndex.n_bits={exclude.n_bits}"
            )
        excl_idx = exclude
    else:
        excl_arr, nb = _pack_exclusion_set(exclude, n_bits, r, backend, thr)
        nb = _validate_morgan_nbits(nb)
        excl_idx = TanimotoIndex(excl_arr, n_bits=nb, radius=r)
        owns_index = True

    lib = _slib()
    try:
        it = iter(smiles_iter)
        while True:
            chunk: list[str] = []
            try:
                for _ in range(csize):
                    chunk.append(next(it))
            except StopIteration:
                pass
            if not chunk:
                break

            n_chunk = len(chunk)
            # Check for embedded newlines inside individual SMILES strings.
            joined = "\n".join(chunk)
            if joined.count("\n") == n_chunk - 1:
                raw_bytes = joined.encode("utf-8")
                buf = np.frombuffer(raw_bytes, dtype=np.uint8)
                data_ptr = buf.ctypes.data_as(_U8_P) if buf.size else None
                keep = np.empty(n_chunk, dtype=np.uint8)
                cst = _CScaleFilterStats()
                rc = int(
                    lib.scale_filter_smiles_batch_c(
                        data_ptr,
                        len(raw_bytes),
                        n_chunk,
                        excl_idx._ptr,
                        r,
                        tau_val,
                        p_val,
                        q_val,
                        use_rat,
                        1 if strict else 0,
                        inv_code,
                        bcode,
                        thr,
                        _RDKIT_FALLBACK_CB,
                        None,
                        keep.ctypes.data_as(_U8_P),
                        ctypes.byref(cst),
                    )
                )
                _raise_for_error(rc, "filter_smiles_iter")
                if stats is not None:
                    d = _scale_stats_to_dict(cst)
                    for k, v in d.items():
                        stats[k] += v
                for i, smi in enumerate(chunk):
                    if keep[i]:
                        yield smi
            else:
                # Rare chunk containing embedded `\n` in one or more strings: process safely
                # per item via RDKit fallback / single-item batch while preserving exact order.
                for smi in chunk:
                    if "\n" not in smi:
                        raw_bytes = smi.encode("utf-8")
                        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
                        keep1 = np.empty(1, dtype=np.uint8)
                        cst = _CScaleFilterStats()
                        rc = int(
                            lib.scale_filter_smiles_batch_c(
                                buf.ctypes.data_as(_U8_P) if buf.size else None,
                                len(raw_bytes),
                                1,
                                excl_idx._ptr,
                                r,
                                tau_val,
                                p_val,
                                q_val,
                                use_rat,
                                1 if strict else 0,
                                inv_code,
                                bcode,
                                thr,
                                _RDKIT_FALLBACK_CB,
                                None,
                                keep1.ctypes.data_as(_U8_P),
                                ctypes.byref(cst),
                            )
                        )
                        _raise_for_error(rc, "filter_smiles_iter")
                        if stats is not None:
                            d = _scale_stats_to_dict(cst)
                            for k, v in d.items():
                                stats[k] += v
                        if keep1[0]:
                            yield smi
                    else:
                        mol = Chem.MolFromSmiles(smi)
                        if mol is None:
                            if inv_code == 0:
                                raise ValueError(
                                    f"filter_smiles_iter: invalid SMILES encountered: {smi!r}"
                                )
                            if stats is not None:
                                stats["total_lines"] += 1
                                stats["invalid_lines"] += 1
                            if inv_code == 1:
                                if stats is not None:
                                    stats["kept_lines"] += 1
                                yield smi
                            continue
                        w = (excl_idx.n_bits + 63) // 64
                        row = np.zeros(w, dtype=np.uint64)
                        _rdkit_fp_into_row(mol, r, excl_idx.n_bits, row)
                        matched = excl_idx.has_match(
                            row,
                            threshold,
                            strict=strict,
                            num=num,
                            den=den,
                            backend=backend,
                        )
                        if stats is not None:
                            stats["total_lines"] += 1
                            stats["rdkit_fallbacks"] += 1
                            if matched:
                                stats["excluded_lines"] += 1
                            else:
                                stats["kept_lines"] += 1
                                stats["pruned_index"] += 1
                        if not matched:
                            yield smi
    finally:
        if owns_index:
            excl_idx.close()


def apply_excluded_bitset_to_smiles_file(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    excluded_bits: np.ndarray,
    n_mols: int,
    *,
    has_header: bool = False,
) -> int:
    """Single sequential buffered pass copying every non-excluded line from `input_path` to `output_path`.

    Line `i` (0-based after optional header) is kept iff bit `i` of `excluded_bits` is `0`.
    Returns the number of kept molecule lines written (excluding the optional header).
    """
    if isinstance(n_mols, bool) or not isinstance(n_mols, (int, np.integer)) or int(n_mols) < 0:
        raise ValueError(f"n_mols must be a non-negative integer, got {n_mols!r}")
    nm = int(n_mols)
    bits = np.ascontiguousarray(excluded_bits, dtype=np.uint64).ravel()
    req_words = (nm + 63) // 64
    if bits.shape[0] < req_words:
        raise ValueError(
            f"excluded_bits has {bits.shape[0]} uint64 words, expected >= {req_words} for n_mols={nm}"
        )
    in_buf, in_ptr, in_len = _encode_path(input_path)
    out_buf, out_ptr, out_len = _encode_path(output_path)
    kept = ctypes.c_uint64(0)
    rc = int(
        _slib().apply_excluded_bitset_to_smiles_file_c(
            in_ptr,
            in_len,
            out_ptr,
            out_len,
            _ptr_u64(bits),
            nm,
            1 if has_header else 0,
            ctypes.byref(kept),
        )
    )
    del in_buf, out_buf
    _raise_for_error(rc, "apply_excluded_bitset_to_smiles_file")
    return int(kept.value)


class ShardedTanimotoLibrary:
    """Reusable billion-scale on-disk sharded Tanimoto library (`Full` or `Compact` mode).

    Supports sublinear `o(N)` repeated exclusion queries against small exclusion sets `E`
    using partial-read `Seek` I/O and a shared 1-bit/mol `excluded` bitset.
    """

    def __init__(self, ptr: int, info: _CShardLibraryInfo, dir_path: str) -> None:
        self._ptr: Optional[int] = int(ptr)
        self._lib = _slib()
        self._dir_path = dir_path
        self._total_mols = int(info.total_mols)
        self._num_shards = int(info.num_shards)
        self._total_bytes = int(info.total_bytes)
        self._shard_size = int(info.shard_size)
        self._n_bits = int(info.n_bits)
        self._radius = int(info.radius)
        self._mode = "full" if int(info.mode) == 0 else "compact"

    @classmethod
    def build_from_smiles_file(
        cls,
        input_path: str | os.PathLike[str],
        dir_path: str | os.PathLike[str],
        *,
        shard_size: int = 1_000_000,
        mode: str | int = "full",
        radius: int = 2,
        n_bits: int = 2048,
        smiles_col: int = 0,
        delimiter: Optional[str | bytes] = None,
        has_header: bool = False,
        on_invalid: str = "error",
        backend: str | int = "auto",
        threads: int = 0,
        return_stats: bool = False,
    ) -> "ShardedTanimotoLibrary" | tuple["ShardedTanimotoLibrary", dict[str, int]]:
        """Stream an arbitrarily large SMILES file into versioned binary shards on disk."""
        r = _validate_radius(radius)
        nb = _validate_morgan_nbits(n_bits)
        bcode = _parse_backend(backend)
        thr = _validate_threads(threads)
        mcode = _parse_shard_mode(mode)
        delim_code = _parse_delimiter(delimiter)
        inv_code = _parse_on_invalid(on_invalid)
        if isinstance(shard_size, bool) or not isinstance(shard_size, (int, np.integer)) or int(shard_size) < 0:
            raise ValueError(f"shard_size must be a non-negative integer, got {shard_size!r}")
        if isinstance(smiles_col, bool) or not isinstance(smiles_col, (int, np.integer)) or int(smiles_col) < 0:
            raise ValueError(f"smiles_col must be a non-negative integer, got {smiles_col!r}")

        in_buf, in_ptr, in_len = _encode_path(input_path)
        dir_str = os.fspath(Path(dir_path))
        dir_buf, dir_ptr, dir_len = _encode_path(dir_str)

        bstats = _CShardBuildStats()
        rc = int(
            _slib().shard_library_build_from_smiles_file_c(
                in_ptr,
                in_len,
                dir_ptr,
                dir_len,
                int(shard_size),
                mcode,
                r,
                nb,
                int(smiles_col),
                delim_code,
                1 if has_header else 0,
                inv_code,
                bcode,
                thr,
                _RDKIT_FALLBACK_CB,
                None,
                ctypes.byref(bstats),
            )
        )
        del in_buf, dir_buf
        _raise_for_error(rc, "ShardedTanimotoLibrary.build_from_smiles_file")

        lib_obj = cls.open(dir_str)
        if return_stats:
            return lib_obj, {
                "total_mols": int(bstats.total_mols),
                "num_shards": int(bstats.num_shards),
                "total_bytes": int(bstats.total_bytes),
                "rdkit_fallbacks": int(bstats.rdkit_fallbacks),
                "invalid_lines": int(bstats.invalid_lines),
            }
        return lib_obj

    @classmethod
    def open(cls, dir_path: str | os.PathLike[str]) -> "ShardedTanimotoLibrary":
        """Open an existing on-disk `ShardedTanimotoLibrary` directory (O(num_shards) RAM)."""
        dir_str = os.fspath(Path(dir_path))
        dir_buf, dir_ptr, dir_len = _encode_path(dir_str)
        info = _CShardLibraryInfo()
        ptr = _slib().shard_library_open_c(dir_ptr, dir_len, ctypes.byref(info))
        del dir_buf
        if not ptr:
            raise OSError(f"Failed to open ShardedTanimotoLibrary at {dir_str!r}")
        return cls(ptr, info, dir_str)

    @property
    def dir_path(self) -> str:
        return self._dir_path

    @property
    def total_mols(self) -> int:
        return self._total_mols

    @property
    def num_shards(self) -> int:
        return self._num_shards

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def shard_size(self) -> int:
        return self._shard_size

    @property
    def n_bits(self) -> int:
        return self._n_bits

    @property
    def radius(self) -> int:
        return self._radius

    @property
    def mode(self) -> str:
        return self._mode

    def __len__(self) -> int:
        return self._total_mols

    def _require_open(self) -> int:
        if self._ptr is None:
            raise ValueError("ShardedTanimotoLibrary has been closed")
        return self._ptr

    def close(self) -> None:
        if self._ptr is not None:
            self._lib.shard_library_free_c(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "ShardedTanimotoLibrary":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def filter_bitset(
        self,
        exclude: Any,
        threshold: float = 0.7,
        *,
        strict: bool = False,
        num: Optional[int] = None,
        den: Optional[int] = None,
        backend: str | int = "auto",
        threads: int = 0,
        return_stats: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, int]]:
        """Query all shards for exclusion set `exclude`, returning a packed 1-bit/mol `excluded` bitset.

        Bit `i` of the returned `np.ndarray[uint64]` (length `(total_mols + 63) // 64`) is `1`
        iff library molecule `i` matches at least one molecule in `exclude`.
        """
        ptr = self._require_open()
        bcode = _parse_backend(backend)
        thr = _validate_threads(threads)
        use_rat = 1 if (num is not None or den is not None) else 0
        if use_rat:
            p_val, q_val = _validate_rational(num, den)
            tau_val = 0.0
        else:
            p_val, q_val = 0, 1
            tau_val = float(threshold)

        excl_arr, _ = _pack_exclusion_set(exclude, self._n_bits, self._radius, backend, thr)
        n_words = (self._total_mols + 63) // 64
        out_bits = np.empty(n_words, dtype=np.uint64)
        qstats = _CShardQueryStats()
        rc = int(
            self._lib.shard_library_filter_bitset_c(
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
                ctypes.byref(qstats),
            )
        )
        _raise_for_error(rc, "ShardedTanimotoLibrary.filter_bitset")
        if return_stats:
            return out_bits, {
                "total_mols": int(qstats.total_mols),
                "excluded_mols": int(qstats.excluded_mols),
                "kept_mols": int(qstats.kept_mols),
                "shards_scanned": int(qstats.shards_scanned),
                "bytes_read": int(qstats.bytes_read),
                "candidates_verified": int(qstats.candidates_verified),
                "skipped_already_excluded": int(qstats.skipped_already_excluded),
            }
        return out_bits

    def filter_mask(
        self,
        exclude: Any,
        threshold: float = 0.7,
        *,
        strict: bool = False,
        num: Optional[int] = None,
        den: Optional[int] = None,
        return_keep: bool = True,
        backend: str | int = "auto",
        threads: int = 0,
        return_stats: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, int]]:
        """Unpack `filter_bitset` into a boolean mask of length `total_mols` (`True` = kept if `return_keep=True`)."""
        res = self.filter_bitset(
            exclude,
            threshold,
            strict=strict,
            num=num,
            den=den,
            backend=backend,
            threads=threads,
            return_stats=return_stats,
        )
        if return_stats:
            bits, qstats = res  # type: ignore[misc]
        else:
            bits = res  # type: ignore[assignment]
            qstats = None
        if self._total_mols == 0:
            mask = np.empty(0, dtype=np.bool_)
        else:
            excl_mask = np.unpackbits(bits.view(np.uint8), bitorder="little")[: self._total_mols].astype(
                np.bool_, copy=False
            )
            mask = np.logical_not(excl_mask) if return_keep else excl_mask
        if return_stats:
            return mask, qstats  # type: ignore[return-value]
        return mask

    def filter_smiles_file(
        self,
        input_path: str | os.PathLike[str],
        output_path: str | os.PathLike[str],
        exclude: Any,
        threshold: float = 0.7,
        *,
        strict: bool = False,
        num: Optional[int] = None,
        den: Optional[int] = None,
        has_header: bool = False,
        backend: str | int = "auto",
        threads: int = 0,
    ) -> dict[str, int]:
        """Query all shards for `exclude` and stream-copy surviving lines from `input_path` to `output_path`."""
        bits, qstats = self.filter_bitset(
            exclude,
            threshold,
            strict=strict,
            num=num,
            den=den,
            backend=backend,
            threads=threads,
            return_stats=True,
        )
        kept_lines = apply_excluded_bitset_to_smiles_file(
            input_path,
            output_path,
            bits,
            self._total_mols,
            has_header=has_header,
        )
        qstats["kept_lines"] = kept_lines
        return qstats
