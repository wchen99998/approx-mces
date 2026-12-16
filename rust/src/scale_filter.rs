//! Billion-Scale (`80M–1B`) Native Rust Exact Library-Exclusion Engine (`|L| ≫ |E|`).
//!
//! Directly implements the Lean-4-verified algorithms in `ApproxMces/MorganProgressive.lean`
//! and `ApproxMces/TanimotoExclude.lean` with strictly 64-bit (`u64`) offsets/counts,
//! zero external Cargo dependencies (`std` only), and constant / minimal RAM:
//!
//! 1. **Mode 1 — Streaming Chunked File-to-File Filter (`O(|E|)` RAM):**
//!    - Streams arbitrarily large `.smi`/`.tsv`/`.csv` files in line-aligned byte chunks
//!      (default 8 MiB) preserving `\r\n`, `\n`, optional headers, and exact line order.
//!    - Parallelizes lines across `crate::tanimoto_pool` with L1-resident thread-local scratch:
//!      `extract_smiles_from_line` -> `parse_smiles_into_with_min_atoms`
//!      (`atomCount_upper_bound_prune_sound`) -> `morgan_fp_or_early_reject`
//!      (`unionMask_progressive_prune_sound`, `popcount_progressive_prune_sound`) ->
//!      `can_prune_final` -> `TanimotoIndex::has_match_with_scratch` (`shortCircuit_witness_exact`).
//!    - Invokes `FallbackFpCallback` strictly on the calling/main thread between parallel
//!      chunk compute and sequential coalesced output flush (GIL-safe, 100% RDKit parity).
//!
//! 2. **Mode 2 — Reusable Sharded On-Disk `ShardedTanimotoLibrary` (`o(N)` Repeated Queries):**
//!    - Versioned, little-endian binary shard format (`shard_000000.amces`, ... + `manifest.json`)
//!      with strict bounds/corruption validation and two storage modes:
//!      * `SHARD_MODE_FULL (0)`: header + `orig_to_asc` + `bucket_offsets` + `post_dir` +
//!        `rem`-sorted prefix postings + `CompactMeta` (24 B/mol) + permuted `u64` FPs.
//!        Queries use `pread`/`Seek` + partial read on ONLY the rare-bit prefix posting slices
//!        touched by `E` (with adaptive fallback to bucket `CompactMeta` scan when selective
//!        posting volume exceeds bucket metadata size) + coalesced `CompactMeta`/`fps` reads.
//!      * `SHARD_MODE_COMPACT (1)`: header + popcount-bucketed `CompactMeta` (24 B/mol) +
//!        packed `u64` FPs (256 B/mol at 2048b). Queries read ONLY touched popcount buckets'
//!        `CompactMeta`, screen `Fold128` in RAM, and read FPs only for survivors.
//!    - Shared 1-bit-per-molecule `excluded` bitset (`shared_excluded_skip_exact`,
//!      `sharded_library_filter_exact`) skips already-excluded candidates in `O(1)` before
//!      exact Hamming verification, with zero float divisions in the inner loop.
//!    - Fast single-pass sequential `apply_excluded_bitset_to_smiles_file` emission.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fmt::Write as FmtWrite;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;

#[cfg(unix)]
use std::ffi::OsStr;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom};

use crate::morgan::{
    morgan_fp_into, morgan_fp_or_early_reject, MorganFilterOutcome, MorganScratch,
    UnionExclusionFilter,
};
use crate::smiles::{
    extract_smiles_from_line, parse_smiles_into, parse_smiles_into_with_min_atoms,
    FastParseStatus, ParseStatus, ParsedMol, SmilesScratch,
};
use crate::tanimoto::{
    exact_inter_words, popcount_packed, resolve_backend, resolve_threads, simd, tail_word_mask,
    verify_hamming_early_stop, words_for_bits, Fold128, MatchOutcome, MatchSpec, Posting,
    QueryScratch, TanimotoIndex, BACKEND_ALGO, BACKEND_NAIVE, BACKEND_OPT,
};
use crate::tanimoto_pool::{effective_threads, parallel_run, SyncMutPtr};

// ============================================================================
// Constants & C-ABI Error / Mode Codes
// ============================================================================

pub const ERR_OK: i32 = 0;
pub const ERR_INVALID_INPUT: i32 = 1;
pub const ERR_IO_ERROR: i32 = 2;
pub const ERR_INVALID_SMILES: i32 = 3;
pub const ERR_CALLBACK_ERROR: i32 = 4;
pub const ERR_CORRUPT_SHARD: i32 = 5;

pub const ON_INVALID_ERROR: u32 = 0;
pub const ON_INVALID_KEEP: u32 = 1;
pub const ON_INVALID_SKIP: u32 = 2;

pub const SHARD_MODE_FULL: u32 = 0;
pub const SHARD_MODE_COMPACT: u32 = 1;

pub const DEFAULT_CHUNK_BYTES: usize = 8 * 1024 * 1024; // 8 MiB
pub const DEFAULT_SHARD_SIZE: u64 = 1_000_000;

const SHARD_MAGIC: [u8; 8] = *b"AMCESHD1";
const SHARD_FORMAT_VERSION: u32 = 1;
const SHARD_HEADER_SIZE: u64 = 128;
const COMPACT_META_SIZE: u64 = 24;
const POSTING_SIZE: u64 = 8;
const SPARSE_ENTRY_SIZE: u64 = 16;

const POST_DIR_NONE: u32 = 0;
const POST_DIR_FLAT: u32 = 1;
const POST_DIR_SPARSE: u32 = 2;

const MAX_FLAT_POST_DIR_CELLS: u64 = 2_000_000;
const WRITE_BUF_BYTES: usize = 1024 * 1024; // 1 MiB sequential write buffer
const POSTING_STREAM_BLOCK: usize = 4096; // 32 KiB per stop-early posting read block
const COALESCE_META_GAP: u32 = 32; // <= 768 B gap coalesced into 1 pread
const COALESCE_FP_GAP: u32 = 16; // <= 4 KiB gap coalesced into 1 pread

// Per-line classification tags inside a streaming chunk (1 byte/line):
const ST_EXCLUDED: u8 = 0;
const ST_KEEP_ATOM: u8 = 1;
const ST_KEEP_R0: u8 = 2;
const ST_KEEP_R1: u8 = 3;
const ST_KEEP_INDEX: u8 = 4;
const ST_FALLBACK: u8 = 5;
const ST_INVALID: u8 = 6;

// ============================================================================
// C-ABI Public Structs & Callback Type
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScaleFilterStats {
    pub total_lines: u64,
    pub kept_lines: u64,
    pub excluded_lines: u64,
    pub pruned_atom_count: u64,
    pub pruned_r0: u64,
    pub pruned_r1: u64,
    pub pruned_index: u64,
    pub rdkit_fallbacks: u64,
    pub invalid_lines: u64,
    pub error_code: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShardBuildStats {
    pub total_mols: u64,
    pub num_shards: u64,
    pub total_bytes: u64,
    pub rdkit_fallbacks: u64,
    pub invalid_lines: u64,
    pub error_code: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShardLibraryInfo {
    pub total_mols: u64,
    pub num_shards: u64,
    pub total_bytes: u64,
    pub shard_size: u64,
    pub n_bits: u32,
    pub radius: u32,
    pub mode: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShardQueryStats {
    pub total_mols: u64,
    pub excluded_mols: u64,
    pub kept_mols: u64,
    pub shards_scanned: u64,
    pub bytes_read: u64,
    pub candidates_verified: u64,
    pub skipped_already_excluded: u64,
    pub error_code: i32,
    pub _pad: u32,
}

/// C-ABI callback invoked ONLY on the calling/main thread for rare `NeedsFallback` SMILES
/// so Python callers can safely acquire/hold the GIL and compute exact RDKit Morgan FPs.
/// Return values: `0 = Ok` (FP written to `out_fp[..words_for_bits(n_bits)]`),
/// `1 = Invalid SMILES`, `< 0 = FatalError`.
pub type FallbackFpCallback = extern "C" fn(
    user_data: *mut c_void,
    smiles_ptr: *const u8,
    smiles_len: usize,
    radius: u32,
    n_bits: u32,
    out_fp: *mut u64,
) -> i32;

// ============================================================================
// Thread-Local Reusable Worker Scratch (Zero Steady-State Heap Allocations)
// ============================================================================

struct ScaleWorkerScratch {
    smi: SmilesScratch,
    mol: ParsedMol,
    morgan: MorganScratch,
    qscratch: QueryScratch,
    fp_buf: Vec<u64>,
}

impl ScaleWorkerScratch {
    fn new() -> Self {
        Self {
            smi: SmilesScratch::new(),
            mol: ParsedMol::new(),
            morgan: MorganScratch::new(),
            qscratch: QueryScratch::new(),
            fp_buf: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn ensure_fp_len(&mut self, w: usize) {
        if self.fp_buf.len() != w {
            self.fp_buf.resize(w, 0u64);
        }
    }
}

thread_local! {
    static TLS_SCALE_SCRATCH: RefCell<ScaleWorkerScratch> =
        RefCell::new(ScaleWorkerScratch::new());
}

// ============================================================================
// Low-Level Little-Endian, I/O, Path & Bitset Helpers
// ============================================================================

#[inline(always)]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(always)]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline(always)]
fn put_u32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn put_u64_le(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn is_bit_set(bits: &[u64], idx: u32) -> bool {
    let i = idx as usize;
    ((bits[i >> 6] >> (i & 63)) & 1) != 0
}

#[inline(always)]
fn set_bit(bits: &mut [u64], idx: u32) {
    let i = idx as usize;
    bits[i >> 6] |= 1u64 << (i & 63);
}

#[inline]
fn bitset_words_u64(n_mols: u64) -> Option<usize> {
    let words_u64 = n_mols.checked_add(63)? >> 6;
    usize::try_from(words_u64).ok()
}

/// Exact bit-shifted merge of a shard-local bitset `src[0..n_mols]` into `dst` starting at
/// 64-bit bit index `global_offset`. Works for arbitrary (including non-64-aligned) offsets.
fn merge_shard_bitset_into_global(dst: &mut [u64], global_offset: u64, src: &[u64], n_mols: u64) {
    if n_mols == 0 {
        return;
    }
    let src_words = ((n_mols + 63) >> 6) as usize;
    let rem_bits = (n_mols & 63) as u32;
    let last_mask = if rem_bits == 0 {
        u64::MAX
    } else {
        (1u64 << rem_bits) - 1
    };
    let shift = (global_offset & 63) as u32;
    let dst_base = (global_offset >> 6) as usize;

    if shift == 0 {
        for i in 0..src_words {
            let mut w = src[i];
            if i + 1 == src_words {
                w &= last_mask;
            }
            dst[dst_base + i] |= w;
        }
    } else {
        let inv_shift = 64 - shift;
        for i in 0..src_words {
            let mut w = src[i];
            if i + 1 == src_words {
                w &= last_mask;
            }
            dst[dst_base + i] |= w << shift;
            let hi = w >> inv_shift;
            if hi != 0 {
                dst[dst_base + i + 1] |= hi;
            }
        }
    }
}

/// Set bits `0..n_mols` to 1 and leave any trailing padding bits in the last word as 0.
fn fill_bitset_ones(dst: &mut [u64], n_mols: u64) {
    if n_mols == 0 {
        return;
    }
    let full_words = (n_mols >> 6) as usize;
    let rem = (n_mols & 63) as u32;
    dst[..full_words].fill(u64::MAX);
    if rem > 0 {
        dst[full_words] = (1u64 << rem) - 1;
    }
}

#[inline]
fn read_exact_at_counted(
    file: &mut File,
    offset: u64,
    buf: &mut [u8],
    bytes_read: &mut u64,
) -> io::Result<()> {
    if buf.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        file.read_exact_at(buf, offset)?;
    }
    #[cfg(not(unix))]
    {
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)?;
    }
    *bytes_read = bytes_read.saturating_add(buf.len() as u64);
    Ok(())
}

unsafe fn path_from_raw(ptr: *const u8, len: usize) -> Result<Option<PathBuf>, i32> {
    if len == 0 {
        return Ok(None);
    }
    if ptr.is_null() {
        return Err(ERR_INVALID_INPUT);
    }
    let bytes = slice::from_raw_parts(ptr, len);
    #[cfg(unix)]
    {
        Ok(Some(PathBuf::from(OsStr::from_bytes(bytes))))
    }
    #[cfg(not(unix))]
    {
        let s = std::str::from_utf8(bytes).map_err(|_| ERR_INVALID_INPUT)?;
        Ok(Some(PathBuf::from(s)))
    }
}

fn parse_delimiter(delimiter: i32) -> Result<Option<u8>, i32> {
    if delimiter == -1 {
        Ok(None)
    } else if (0..=255).contains(&delimiter) {
        Ok(Some(delimiter as u8))
    } else {
        Err(ERR_INVALID_INPUT)
    }
}

fn same_path_guard(input: &Path, output: &Path) -> bool {
    if input == output {
        return true;
    }
    if let (Ok(ci), Ok(co)) = (fs::canonicalize(input), fs::canonicalize(output)) {
        return ci == co;
    }
    false
}

/// Invoke `FallbackFpCallback` safely on the calling/main thread, masking the tail word.
#[inline]
fn invoke_fallback(
    cb_opt: Option<FallbackFpCallback>,
    user_data: *mut c_void,
    smi: &[u8],
    radius: u32,
    n_bits: u32,
    fb_fp: &mut [u64],
) -> Result<bool, i32> {
    let Some(cb) = cb_opt else {
        return Err(ERR_CALLBACK_ERROR);
    };
    fb_fp.fill(0);
    let ptr = if smi.is_empty() {
        b"".as_ptr()
    } else {
        smi.as_ptr()
    };
    let rc = cb(user_data, ptr, smi.len(), radius, n_bits, fb_fp.as_mut_ptr());
    if rc == 0 {
        if !fb_fp.is_empty() {
            let last = fb_fp.len() - 1;
            fb_fp[last] &= tail_word_mask(n_bits);
        }
        Ok(true) // valid molecule, FP populated
    } else if rc == 1 {
        Ok(false) // invalid SMILES per RDKit
    } else {
        Err(ERR_CALLBACK_ERROR)
    }
}

// ============================================================================
// Constant-RAM Line-Aligned Streaming Chunk Reader
// ============================================================================

struct LineChunkReader<R: Read> {
    reader: R,
    buf: Vec<u8>,
    target_chunk: usize,
    filled: usize,
    prev_valid_end: usize,
    eof: bool,
}

impl<R: Read> LineChunkReader<R> {
    fn new(reader: R, chunk_bytes: usize) -> Self {
        let target = if chunk_bytes == 0 {
            DEFAULT_CHUNK_BYTES
        } else {
            chunk_bytes.max(1)
        };
        let init_cap = target.saturating_add(4096).min(target.saturating_add(65536));
        Self {
            reader,
            buf: vec![0u8; init_cap],
            target_chunk: target,
            filled: 0,
            prev_valid_end: 0,
            eof: false,
        }
    }

    fn shift_carry(&mut self) {
        if self.prev_valid_end > 0 {
            let rem = self.filled - self.prev_valid_end;
            if rem > 0 {
                self.buf.copy_within(self.prev_valid_end..self.filled, 0);
            }
            self.filled = rem;
            self.prev_valid_end = 0;
        }
    }

    fn read_more_until(&mut self, min_bytes: usize) -> io::Result<()> {
        if self.buf.len() < min_bytes {
            self.buf.resize(min_bytes, 0);
        }
        while !self.eof && self.filled < min_bytes {
            match self.reader.read(&mut self.buf[self.filled..]) {
                Ok(0) => {
                    self.eof = true;
                    break;
                }
                Ok(n) => {
                    self.filled += n;
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Read the first line (including trailing `\n` if present) without losing buffered data.
    /// Returns `Ok(None)` if the stream is completely empty (0 bytes).
    fn read_header_line(&mut self) -> io::Result<Option<Vec<u8>>> {
        self.shift_carry();
        loop {
            if let Some(nl) = self.buf[..self.filled].iter().position(|&b| b == b'\n') {
                let end = nl + 1;
                let hdr = self.buf[..end].to_vec();
                self.prev_valid_end = end;
                return Ok(Some(hdr));
            }
            if self.eof {
                if self.filled == 0 {
                    return Ok(None);
                }
                let hdr = self.buf[..self.filled].to_vec();
                self.prev_valid_end = self.filled;
                return Ok(Some(hdr));
            }
            if self.filled == self.buf.len() {
                let new_len = self
                    .buf
                    .len()
                    .checked_mul(2)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "line too long"))?;
                self.buf.resize(new_len, 0);
            }
            let target = self.buf.len().min(self.filled.saturating_add(self.target_chunk.max(4096)));
            self.read_more_until(target)?;
        }
    }

    /// Fill the next line-aligned chunk into `self.buf[..valid_end]` and populate `line_ranges`
    /// with `(start, end)` byte offsets for every complete line (preserving exact `\r\n` / `\n`).
    /// Returns `Ok(0)` at EOF.
    fn fill_next_chunk(&mut self, line_ranges: &mut Vec<(usize, usize)>) -> io::Result<usize> {
        line_ranges.clear();
        self.shift_carry();

        let valid_end = loop {
            if !self.eof && self.filled < self.target_chunk {
                self.read_more_until(self.target_chunk)?;
            }
            if self.filled == 0 {
                return Ok(0);
            }
            if let Some(last_nl) = self.buf[..self.filled].iter().rposition(|&b| b == b'\n') {
                break last_nl + 1;
            }
            if self.eof {
                break self.filled;
            }
            // Single line exceeds current buffer size: double and read more until `\n` or EOF.
            let new_len = self
                .buf
                .len()
                .checked_mul(2)
                .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "line too long"))?;
            self.buf.resize(new_len, 0);
            self.read_more_until(new_len)?;
        };

        let chunk = &self.buf[..valid_end];
        let mut pos = 0usize;
        while pos < valid_end {
            if let Some(rel) = chunk[pos..valid_end].iter().position(|&b| b == b'\n') {
                let end = pos + rel + 1;
                line_ranges.push((pos, end));
                pos = end;
            } else {
                line_ranges.push((pos, valid_end));
                break;
            }
        }

        self.prev_valid_end = valid_end;
        Ok(valid_end)
    }

    #[inline(always)]
    fn current_chunk(&self) -> &[u8] {
        &self.buf[..self.prev_valid_end]
    }
}

// ============================================================================
// Mode 1: Streaming Chunked File-to-File & Batch SMILES Filter (`O(|E|)` RAM)
// ============================================================================

/// Classify a single SMILES byte slice against `(small_idx, filter, effective_outcome)`.
#[inline]
fn classify_smiles_item(
    smi: &[u8],
    small_idx: &TanimotoIndex,
    filter: &UnionExclusionFilter,
    effective_outcome: MatchOutcome,
    radius: u32,
    n_bits: u32,
    eff_backend: u32,
    scratch: &mut ScaleWorkerScratch,
) -> u8 {
    let w = small_idx.w;
    match effective_outcome {
        MatchOutcome::NeverMatches => {
            match parse_smiles_into(smi, &mut scratch.mol, &mut scratch.smi) {
                ParseStatus::Ok => ST_KEEP_INDEX,
                ParseStatus::NeedsFallback => ST_FALLBACK,
                ParseStatus::Invalid => ST_INVALID,
            }
        }
        MatchOutcome::AlwaysMatches => {
            match parse_smiles_into(smi, &mut scratch.mol, &mut scratch.smi) {
                ParseStatus::Ok => ST_EXCLUDED,
                ParseStatus::NeedsFallback => ST_FALLBACK,
                ParseStatus::Invalid => ST_INVALID,
            }
        }
        MatchOutcome::Active(_) => {
            if !filter.has_active_refs {
                // E_active is empty -> no candidate can match (`empty_active_set_never_matches`).
                return match parse_smiles_into(smi, &mut scratch.mol, &mut scratch.smi) {
                    ParseStatus::Ok => ST_KEEP_INDEX,
                    ParseStatus::NeedsFallback => ST_FALLBACK,
                    ParseStatus::Invalid => ST_INVALID,
                };
            }

            if eff_backend == BACKEND_NAIVE {
                // Unpruned ground-truth baseline: full parse -> full Morgan -> naive scan.
                return match parse_smiles_into(smi, &mut scratch.mol, &mut scratch.smi) {
                    ParseStatus::Invalid => ST_INVALID,
                    ParseStatus::NeedsFallback => ST_FALLBACK,
                    ParseStatus::Ok => {
                        scratch.ensure_fp_len(w);
                        morgan_fp_into(
                            &scratch.mol,
                            radius,
                            n_bits,
                            &mut scratch.fp_buf,
                            &mut scratch.morgan,
                            BACKEND_ALGO,
                        );
                        if small_idx.has_match_with_scratch(
                            &scratch.fp_buf,
                            effective_outcome,
                            BACKEND_NAIVE,
                            &mut scratch.qscratch,
                        ) {
                            ST_EXCLUDED
                        } else {
                            ST_KEEP_INDEX
                        }
                    }
                };
            }

            // Lean-verified progressive pipeline (`atomCount_upper_bound_prune_sound` ->
            // `unionMask_progressive_prune_sound` -> `popcount_progressive_prune_sound` ->
            // `shortCircuit_witness_exact`):
            match parse_smiles_into_with_min_atoms(
                smi,
                filter.min_atoms,
                &mut scratch.mol,
                &mut scratch.smi,
            ) {
                FastParseStatus::PrunedAtomCount => ST_KEEP_ATOM,
                FastParseStatus::Invalid => ST_INVALID,
                FastParseStatus::NeedsFallback => ST_FALLBACK,
                FastParseStatus::Ok => {
                    scratch.ensure_fp_len(w);
                    match morgan_fp_or_early_reject(
                        &scratch.mol,
                        filter,
                        &mut scratch.fp_buf,
                        &mut scratch.morgan,
                        eff_backend,
                    ) {
                        MorganFilterOutcome::PrunedAtomCount => ST_KEEP_ATOM,
                        MorganFilterOutcome::PrunedR0 => ST_KEEP_R0,
                        MorganFilterOutcome::PrunedR1 => ST_KEEP_R1,
                        MorganFilterOutcome::Complete(pop) => {
                            if pop == 0 {
                                return ST_KEEP_INDEX;
                            }
                            let hit = if eff_backend == BACKEND_OPT {
                                simd::exact_inter_opt(&scratch.fp_buf, &filter.union_mask)
                            } else {
                                exact_inter_words(&scratch.fp_buf, &filter.union_mask)
                            };
                            if filter.can_prune_final(pop, hit) {
                                return ST_KEEP_INDEX;
                            }
                            if small_idx.has_match_with_scratch(
                                &scratch.fp_buf,
                                effective_outcome,
                                eff_backend,
                                &mut scratch.qscratch,
                            ) {
                                ST_EXCLUDED
                            } else {
                                ST_KEEP_INDEX
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Stream-filter an arbitrarily large `.smi`/`.tsv`/`.csv` file against packed exclusion FPs `E`
/// using constant `O(|E| + chunk_bytes)` RAM.
#[allow(clippy::too_many_arguments)]
pub fn scale_filter_smiles_file(
    input_path: &Path,
    output_path: Option<&Path>,
    excl_fps: &[u64],
    n_excl: usize,
    radius: u32,
    n_bits: u32,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: bool,
    strict: bool,
    smiles_col: usize,
    delimiter: Option<u8>,
    has_header: bool,
    on_invalid: u32,
    chunk_bytes: usize,
    backend: u32,
    threads: u32,
    fallback_cb: Option<FallbackFpCallback>,
    user_data: *mut c_void,
) -> ScaleFilterStats {
    let mut stats = ScaleFilterStats::default();
    if n_bits == 0 || on_invalid > ON_INVALID_SKIP {
        stats.error_code = ERR_INVALID_INPUT;
        return stats;
    }
    let w = words_for_bits(n_bits);
    if n_excl.checked_mul(w).map_or(true, |req| excl_fps.len() < req) {
        stats.error_code = ERR_INVALID_INPUT;
        return stats;
    }
    if let Some(out_p) = output_path {
        if same_path_guard(input_path, out_p) {
            stats.error_code = ERR_INVALID_INPUT;
            return stats;
        }
    }

    let in_file = match File::open(input_path) {
        Ok(f) => f,
        Err(_) => {
            stats.error_code = ERR_IO_ERROR;
            return stats;
        }
    };
    let mut out_writer: Option<BufWriter<File>> = match output_path {
        Some(p) => match File::create(p) {
            Ok(f) => Some(BufWriter::with_capacity(WRITE_BUF_BYTES, f)),
            Err(_) => {
                stats.error_code = ERR_IO_ERROR;
                return stats;
            }
        },
        None => None,
    };

    let eff_backend = resolve_backend(backend);
    let eff_threads = effective_threads(resolve_threads(threads, eff_backend));

    let raw_outcome = MatchSpec::classify(tau, num, den, use_rational, strict);
    let effective_outcome = if n_excl == 0 {
        MatchOutcome::NeverMatches
    } else {
        raw_outcome
    };

    // Build `TanimotoIndex` and `UnionExclusionFilter` once for `E` (`O(|E|)` RAM):
    let small_idx = TanimotoIndex::build(excl_fps, n_excl, n_bits);
    let filter = UnionExclusionFilter::build(
        excl_fps,
        n_excl,
        n_bits,
        radius,
        tau,
        num,
        den,
        use_rational,
        strict,
    );

    let mut reader = LineChunkReader::new(in_file, chunk_bytes);

    // Optional verbatim header preservation:
    if has_header {
        match reader.read_header_line() {
            Ok(Some(hdr)) => {
                if let Some(wr) = out_writer.as_mut() {
                    if wr.write_all(&hdr).is_err() {
                        stats.error_code = ERR_IO_ERROR;
                        return stats;
                    }
                }
            }
            Ok(None) => {
                if let Some(wr) = out_writer.as_mut() {
                    if wr.flush().is_err() {
                        stats.error_code = ERR_IO_ERROR;
                    }
                }
                return stats;
            }
            Err(_) => {
                stats.error_code = ERR_IO_ERROR;
                return stats;
            }
        }
    }

    let mut line_ranges: Vec<(usize, usize)> = Vec::with_capacity(65_536);
    let mut statuses: Vec<u8> = Vec::with_capacity(65_536);
    let mut fb_fp: Vec<u64> = vec![0u64; w];
    let mut main_qscratch = QueryScratch::new();

    loop {
        let valid_bytes = match reader.fill_next_chunk(&mut line_ranges) {
            Ok(n) => n,
            Err(_) => {
                stats.error_code = ERR_IO_ERROR;
                return stats;
            }
        };
        if valid_bytes == 0 {
            break;
        }
        let n_lines = line_ranges.len();
        if n_lines == 0 {
            continue;
        }
        statuses.resize(n_lines, 0u8);
        let chunk = reader.current_chunk();

        // Phase 1: Parallel line classification across `tanimoto_pool` (work-stealing sub-chunks):
        if eff_threads <= 1 || n_lines < 64 {
            TLS_SCALE_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                for i in 0..n_lines {
                    let (s, e) = line_ranges[i];
                    let smi = extract_smiles_from_line(&chunk[s..e], smiles_col, delimiter);
                    statuses[i] = classify_smiles_item(
                        smi,
                        &small_idx,
                        &filter,
                        effective_outcome,
                        radius,
                        n_bits,
                        eff_backend,
                        &mut sc,
                    );
                }
            });
        } else {
            const SUB_CHUNK: usize = 256;
            let n_sub = (n_lines + SUB_CHUNK - 1) / SUB_CHUNK;
            let next_sub = AtomicUsize::new(0);
            let st_ptr = SyncMutPtr(statuses.as_mut_ptr());
            let ranges_ref = &line_ranges;
            let idx_ref = &small_idx;
            let filt_ref = &filter;

            parallel_run(eff_threads.min(n_sub), |_tid, _nt| {
                TLS_SCALE_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    loop {
                        let c = next_sub.fetch_add(1, AtomicOrdering::Relaxed);
                        if c >= n_sub {
                            break;
                        }
                        let i0 = c * SUB_CHUNK;
                        let i1 = (i0 + SUB_CHUNK).min(n_lines);
                        // SAFETY: `[i0..i1)` sub-chunks partition `0..n_lines` disjointly and
                        // each `c` is claimed by at most one thread via `fetch_add`.
                        let st_slice = unsafe { st_ptr.slice_mut(i0, i1 - i0) };
                        for k in 0..(i1 - i0) {
                            let (s, e) = ranges_ref[i0 + k];
                            let smi = extract_smiles_from_line(&chunk[s..e], smiles_col, delimiter);
                            st_slice[k] = classify_smiles_item(
                                smi,
                                idx_ref,
                                filt_ref,
                                effective_outcome,
                                radius,
                                n_bits,
                                eff_backend,
                                &mut sc,
                            );
                        }
                    }
                });
            });
        }

        // Phase 2: Strictly sequential main-thread `NeedsFallback` resolution + `on_invalid`
        // enforcement + contiguous-run coalesced output emission (exact order guaranteed!):
        let mut run_start: usize = 0;
        let mut run_end: usize = 0;

        for i in 0..n_lines {
            let (ls, le) = line_ranges[i];
            let mut st = statuses[i];

            if st == ST_FALLBACK {
                let smi = extract_smiles_from_line(&chunk[ls..le], smiles_col, delimiter);
                stats.rdkit_fallbacks += 1;
                match invoke_fallback(fallback_cb, user_data, smi, radius, n_bits, &mut fb_fp) {
                    Ok(true) => {
                        st = match effective_outcome {
                            MatchOutcome::NeverMatches => ST_KEEP_INDEX,
                            MatchOutcome::AlwaysMatches => ST_EXCLUDED,
                            MatchOutcome::Active(_) => {
                                if !filter.has_active_refs {
                                    ST_KEEP_INDEX
                                } else if small_idx.has_match_with_scratch(
                                    &fb_fp,
                                    effective_outcome,
                                    eff_backend,
                                    &mut main_qscratch,
                                ) {
                                    ST_EXCLUDED
                                } else {
                                    ST_KEEP_INDEX
                                }
                            }
                        };
                    }
                    Ok(false) => {
                        st = ST_INVALID;
                    }
                    Err(code) => {
                        stats.error_code = code;
                        return stats;
                    }
                }
            }

            let keep_line = match st {
                ST_INVALID => match on_invalid {
                    ON_INVALID_ERROR => {
                        stats.error_code = ERR_INVALID_SMILES;
                        return stats;
                    }
                    ON_INVALID_KEEP => {
                        stats.invalid_lines += 1;
                        stats.kept_lines += 1;
                        stats.total_lines += 1;
                        true
                    }
                    _ => {
                        // ON_INVALID_SKIP
                        stats.invalid_lines += 1;
                        stats.total_lines += 1;
                        false
                    }
                },
                ST_EXCLUDED => {
                    stats.excluded_lines += 1;
                    stats.total_lines += 1;
                    false
                }
                ST_KEEP_ATOM => {
                    stats.pruned_atom_count += 1;
                    stats.kept_lines += 1;
                    stats.total_lines += 1;
                    true
                }
                ST_KEEP_R0 => {
                    stats.pruned_r0 += 1;
                    stats.kept_lines += 1;
                    stats.total_lines += 1;
                    true
                }
                ST_KEEP_R1 => {
                    stats.pruned_r1 += 1;
                    stats.kept_lines += 1;
                    stats.total_lines += 1;
                    true
                }
                _ => {
                    // ST_KEEP_INDEX
                    stats.pruned_index += 1;
                    stats.kept_lines += 1;
                    stats.total_lines += 1;
                    true
                }
            };

            if out_writer.is_some() {
                if keep_line {
                    if run_start == run_end {
                        run_start = ls;
                        run_end = le;
                    } else if ls == run_end {
                        run_end = le;
                    } else {
                        if out_writer
                            .as_mut()
                            .unwrap()
                            .write_all(&chunk[run_start..run_end])
                            .is_err()
                        {
                            stats.error_code = ERR_IO_ERROR;
                            return stats;
                        }
                        run_start = ls;
                        run_end = le;
                    }
                } else if run_start < run_end {
                    if out_writer
                        .as_mut()
                        .unwrap()
                        .write_all(&chunk[run_start..run_end])
                        .is_err()
                    {
                        stats.error_code = ERR_IO_ERROR;
                        return stats;
                    }
                    run_start = 0;
                    run_end = 0;
                }
            }
        }

        if run_start < run_end {
            if let Some(wr) = out_writer.as_mut() {
                if wr.write_all(&chunk[run_start..run_end]).is_err() {
                    stats.error_code = ERR_IO_ERROR;
                    return stats;
                }
            }
        }
    }

    if let Some(wr) = out_writer.as_mut() {
        if wr.flush().is_err() {
            stats.error_code = ERR_IO_ERROR;
        }
    }
    stats
}

/// Split a `\n`-delimited SMILES batch buffer into `n_mols` exact `(start, end)` byte slices,
/// matching `morgan_from_smiles_batch` (`b"C\nCC\nCCC"` with `n_mols = 3`, `b""` with `n_mols = 1`).
fn split_batch_smiles_ranges(data: &[u8], n_mols: usize) -> (Vec<(usize, usize)>, usize) {
    let mut ranges = Vec::with_capacity(n_mols);
    if n_mols == 0 {
        return (ranges, 0);
    }
    let mut pos = 0usize;
    let target_nls = n_mols - 1;
    for _ in 0..target_nls {
        if let Some(rel) = data[pos..].iter().position(|&b| b == b'\n') {
            let nl = pos + rel;
            ranges.push((pos, nl));
            pos = nl + 1;
        } else {
            ranges.push((pos, data.len()));
            let present = ranges.len();
            return (ranges, present);
        }
    }
    ranges.push((pos, data.len()));
    let present = ranges.len();
    (ranges, present)
}

/// Filter a `\n`-delimited batch of `n_mols` SMILES against an existing `TanimotoIndex` `E`,
/// writing `1` (keep) / `0` (exclude/skip) into `out_keep[..n_mols]`.
#[allow(clippy::too_many_arguments)]
pub fn scale_filter_smiles_batch(
    data: &[u8],
    n_mols: usize,
    excl_idx: &TanimotoIndex,
    radius: u32,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: bool,
    strict: bool,
    on_invalid: u32,
    backend: u32,
    threads: u32,
    fallback_cb: Option<FallbackFpCallback>,
    user_data: *mut c_void,
    out_keep: &mut [u8],
) -> ScaleFilterStats {
    let mut stats = ScaleFilterStats::default();
    if on_invalid > ON_INVALID_SKIP || out_keep.len() < n_mols || excl_idx.n_bits == 0 {
        stats.error_code = ERR_INVALID_INPUT;
        return stats;
    }
    if n_mols == 0 {
        return stats;
    }

    let n_bits = excl_idx.n_bits;
    let w = excl_idx.w;
    let eff_backend = resolve_backend(backend);
    let eff_threads = effective_threads(resolve_threads(threads, eff_backend));

    let raw_outcome = MatchSpec::classify(tau, num, den, use_rational, strict);
    let effective_outcome = if excl_idx.n == 0 {
        MatchOutcome::NeverMatches
    } else {
        raw_outcome
    };

    let filter = UnionExclusionFilter::build(
        excl_idx.raw_fps(),
        excl_idx.n,
        n_bits,
        radius,
        tau,
        num,
        den,
        use_rational,
        strict,
    );

    let (ranges, present) = split_batch_smiles_ranges(data, n_mols);
    let mut statuses = vec![ST_INVALID; n_mols];

    if eff_threads <= 1 || present < 64 {
        TLS_SCALE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            for i in 0..present {
                let (s, e) = ranges[i];
                statuses[i] = classify_smiles_item(
                    &data[s..e],
                    excl_idx,
                    &filter,
                    effective_outcome,
                    radius,
                    n_bits,
                    eff_backend,
                    &mut sc,
                );
            }
        });
    } else {
        const SUB_CHUNK: usize = 64;
        let n_sub = (present + SUB_CHUNK - 1) / SUB_CHUNK;
        let next_sub = AtomicUsize::new(0);
        let st_ptr = SyncMutPtr(statuses.as_mut_ptr());
        let ranges_ref = &ranges;
        let filt_ref = &filter;

        parallel_run(eff_threads.min(n_sub), |_tid, _nt| {
            TLS_SCALE_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                loop {
                    let c = next_sub.fetch_add(1, AtomicOrdering::Relaxed);
                    if c >= n_sub {
                        break;
                    }
                    let i0 = c * SUB_CHUNK;
                    let i1 = (i0 + SUB_CHUNK).min(present);
                    // SAFETY: `[i0..i1)` sub-chunks partition `0..present` disjointly.
                    let st_slice = unsafe { st_ptr.slice_mut(i0, i1 - i0) };
                    for k in 0..(i1 - i0) {
                        let (s, e) = ranges_ref[i0 + k];
                        st_slice[k] = classify_smiles_item(
                            &data[s..e],
                            excl_idx,
                            filt_ref,
                            effective_outcome,
                            radius,
                            n_bits,
                            eff_backend,
                            &mut sc,
                        );
                    }
                }
            });
        });
    }

    let mut fb_fp = vec![0u64; w];
    let mut main_qscratch = QueryScratch::new();

    for i in 0..n_mols {
        let mut st = statuses[i];
        if st == ST_FALLBACK {
            let (s, e) = ranges[i];
            stats.rdkit_fallbacks += 1;
            match invoke_fallback(fallback_cb, user_data, &data[s..e], radius, n_bits, &mut fb_fp) {
                Ok(true) => {
                    st = match effective_outcome {
                        MatchOutcome::NeverMatches => ST_KEEP_INDEX,
                        MatchOutcome::AlwaysMatches => ST_EXCLUDED,
                        MatchOutcome::Active(_) => {
                            if !filter.has_active_refs {
                                ST_KEEP_INDEX
                            } else if excl_idx.has_match_with_scratch(
                                &fb_fp,
                                effective_outcome,
                                eff_backend,
                                &mut main_qscratch,
                            ) {
                                ST_EXCLUDED
                            } else {
                                ST_KEEP_INDEX
                            }
                        }
                    };
                }
                Ok(false) => {
                    st = ST_INVALID;
                }
                Err(code) => {
                    stats.error_code = code;
                    return stats;
                }
            }
        }

        out_keep[i] = match st {
            ST_INVALID => match on_invalid {
                ON_INVALID_ERROR => {
                    stats.error_code = ERR_INVALID_SMILES;
                    return stats;
                }
                ON_INVALID_KEEP => {
                    stats.invalid_lines += 1;
                    stats.kept_lines += 1;
                    stats.total_lines += 1;
                    1
                }
                _ => {
                    stats.invalid_lines += 1;
                    stats.total_lines += 1;
                    0
                }
            },
            ST_EXCLUDED => {
                stats.excluded_lines += 1;
                stats.total_lines += 1;
                0
            }
            ST_KEEP_ATOM => {
                stats.pruned_atom_count += 1;
                stats.kept_lines += 1;
                stats.total_lines += 1;
                1
            }
            ST_KEEP_R0 => {
                stats.pruned_r0 += 1;
                stats.kept_lines += 1;
                stats.total_lines += 1;
                1
            }
            ST_KEEP_R1 => {
                stats.pruned_r1 += 1;
                stats.kept_lines += 1;
                stats.total_lines += 1;
                1
            }
            _ => {
                stats.pruned_index += 1;
                stats.kept_lines += 1;
                stats.total_lines += 1;
                1
            }
        };
    }

    stats
}

// ============================================================================
// Mode 2: Reusable Sharded On-Disk `ShardedTanimotoLibrary`
// ============================================================================

/// 24-byte on-disk per-molecule metadata record stored in `iid` (popcount-bucketed) order.
#[derive(Debug, Clone, Copy, Default)]
struct CompactMeta {
    orig_id: u32,
    slack: u32,
    fold_even: u64,
    fold_odd: u64,
}

impl CompactMeta {
    #[inline(always)]
    fn from_bytes_le(buf: &[u8], off: usize) -> Self {
        Self {
            orig_id: read_u32_le(buf, off),
            slack: read_u32_le(buf, off + 4),
            fold_even: read_u64_le(buf, off + 8),
            fold_odd: read_u64_le(buf, off + 16),
        }
    }

    #[inline(always)]
    fn write_le<W: Write>(&self, wr: &mut W) -> io::Result<()> {
        let mut raw = [0u8; 24];
        put_u32_le(&mut raw, 0, self.orig_id);
        put_u32_le(&mut raw, 4, self.slack);
        put_u64_le(&mut raw, 8, self.fold_even);
        put_u64_le(&mut raw, 16, self.fold_odd);
        wr.write_all(&raw)
    }

    #[inline(always)]
    fn fold(&self) -> Fold128 {
        Fold128 {
            even: self.fold_even,
            odd: self.fold_odd,
            slack: self.slack,
            _pad: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct ShardManifestEntry {
    id: u64,
    file: String,
    global_offset: u64,
    n_mols: u32,
    max_pop: u32,
    file_bytes: u64,
}

#[derive(Debug, Clone)]
struct ShardManifest {
    format_version: u32,
    mode: u32,
    n_bits: u32,
    radius: u32,
    shard_size: u64,
    total_mols: u64,
    num_shards: u64,
    total_bytes: u64,
    shards: Vec<ShardManifestEntry>,
}

/// Write `manifest.json` cleanly using pure `std` (zero external dependencies).
fn write_manifest_json(dir: &Path, manifest: &ShardManifest) -> io::Result<()> {
    let mut s = String::with_capacity(256 + manifest.shards.len() * 128);
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"format_version\": {},", manifest.format_version);
    let _ = writeln!(s, "  \"mode\": {},", manifest.mode);
    let _ = writeln!(s, "  \"n_bits\": {},", manifest.n_bits);
    let _ = writeln!(s, "  \"radius\": {},", manifest.radius);
    let _ = writeln!(s, "  \"shard_size\": {},", manifest.shard_size);
    let _ = writeln!(s, "  \"total_mols\": {},", manifest.total_mols);
    let _ = writeln!(s, "  \"num_shards\": {},", manifest.num_shards);
    let _ = writeln!(s, "  \"total_bytes\": {},", manifest.total_bytes);
    let _ = writeln!(s, "  \"shards\": [");
    for (idx, sh) in manifest.shards.iter().enumerate() {
        let comma = if idx + 1 < manifest.shards.len() { "," } else { "" };
        let _ = writeln!(
            s,
            "    {{\"id\": {}, \"file\": \"{}\", \"global_offset\": {}, \"n_mols\": {}, \"max_pop\": {}, \"file_bytes\": {}}}{}",
            sh.id, sh.file, sh.global_offset, sh.n_mols, sh.max_pop, sh.file_bytes, comma
        );
    }
    let _ = writeln!(s, "  ]");
    let _ = writeln!(s, "}}");

    let tmp_path = dir.join("manifest.json.tmp");
    let final_path = dir.join("manifest.json");
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(s.as_bytes())?;
        f.flush()?;
    }
    fs::rename(&tmp_path, &final_path)?;
    Ok(())
}

// ============================================================================
// Pure-`std` Strict Recursive-Descent JSON Parser for `manifest.json`
// ============================================================================

#[derive(Debug)]
enum JsonVal {
    U64(u64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) -> Result<(), i32> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&ch) {
            self.pos += 1;
            Ok(())
        } else {
            Err(ERR_CORRUPT_SHARD)
        }
    }

    fn parse_string(&mut self) -> Result<String, i32> {
        self.expect(b'"')?;
        let mut out = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return String::from_utf8(out).map_err(|_| ERR_CORRUPT_SHARD);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(ERR_CORRUPT_SHARD);
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    _ => return Err(ERR_CORRUPT_SHARD),
                }
            } else {
                out.push(b);
            }
        }
        Err(ERR_CORRUPT_SHARD)
    }

    fn parse_u64(&mut self) -> Result<u64, i32> {
        self.skip_ws();
        let start = self.pos;
        let mut val = 0u64;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            let d = (self.bytes[self.pos] - b'0') as u64;
            val = val
                .checked_mul(10)
                .and_then(|x| x.checked_add(d))
                .ok_or(ERR_CORRUPT_SHARD)?;
            self.pos += 1;
        }
        if self.pos == start {
            return Err(ERR_CORRUPT_SHARD);
        }
        Ok(val)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal, i32> {
        if depth > 16 {
            return Err(ERR_CORRUPT_SHARD);
        }
        match self.peek() {
            Some(b'{') => {
                self.pos += 1;
                let mut map = BTreeMap::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                loop {
                    let key = self.parse_string()?;
                    self.expect(b':')?;
                    let val = self.parse_value(depth + 1)?;
                    map.insert(key, val);
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                        }
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(JsonVal::Obj(map));
                        }
                        _ => return Err(ERR_CORRUPT_SHARD),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                let mut arr = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(arr));
                }
                loop {
                    let val = self.parse_value(depth + 1)?;
                    arr.push(val);
                    match self.peek() {
                        Some(b',') => {
                            self.pos += 1;
                        }
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(JsonVal::Arr(arr));
                        }
                        _ => return Err(ERR_CORRUPT_SHARD),
                    }
                }
            }
            Some(b'"') => Ok(JsonVal::Str(self.parse_string()?)),
            Some(b) if b.is_ascii_digit() => Ok(JsonVal::U64(self.parse_u64()?)),
            _ => Err(ERR_CORRUPT_SHARD),
        }
    }
}

fn json_get_u64(map: &BTreeMap<String, JsonVal>, key: &str) -> Result<u64, i32> {
    match map.get(key) {
        Some(JsonVal::U64(v)) => Ok(*v),
        _ => Err(ERR_CORRUPT_SHARD),
    }
}

fn json_get_u32(map: &BTreeMap<String, JsonVal>, key: &str) -> Result<u32, i32> {
    let v = json_get_u64(map, key)?;
    u32::try_from(v).map_err(|_| ERR_CORRUPT_SHARD)
}

fn json_get_str<'a>(map: &'a BTreeMap<String, JsonVal>, key: &str) -> Result<&'a str, i32> {
    match map.get(key) {
        Some(JsonVal::Str(s)) => Ok(s.as_str()),
        _ => Err(ERR_CORRUPT_SHARD),
    }
}

fn is_safe_shard_filename(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && !name.contains('\0')
        && name != "."
}

fn read_manifest_json(dir: &Path) -> Result<ShardManifest, i32> {
    let bytes = fs::read(dir.join("manifest.json")).map_err(|_| ERR_IO_ERROR)?;
    let mut parser = JsonParser::new(&bytes);
    let root = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != bytes.len() {
        return Err(ERR_CORRUPT_SHARD);
    }
    let JsonVal::Obj(map) = root else {
        return Err(ERR_CORRUPT_SHARD);
    };

    let format_version = json_get_u32(&map, "format_version")?;
    let mode = json_get_u32(&map, "mode")?;
    let n_bits = json_get_u32(&map, "n_bits")?;
    let radius = json_get_u32(&map, "radius")?;
    let shard_size = json_get_u64(&map, "shard_size")?;
    let total_mols = json_get_u64(&map, "total_mols")?;
    let num_shards = json_get_u64(&map, "num_shards")?;
    let total_bytes = json_get_u64(&map, "total_bytes")?;

    if format_version != SHARD_FORMAT_VERSION
        || (mode != SHARD_MODE_FULL && mode != SHARD_MODE_COMPACT)
        || n_bits == 0
    {
        return Err(ERR_CORRUPT_SHARD);
    }

    let Some(JsonVal::Arr(arr)) = map.get("shards") else {
        return Err(ERR_CORRUPT_SHARD);
    };
    if arr.len() as u64 != num_shards {
        return Err(ERR_CORRUPT_SHARD);
    }

    let mut shards = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let JsonVal::Obj(sm) = item else {
            return Err(ERR_CORRUPT_SHARD);
        };
        let id = json_get_u64(sm, "id")?;
        let file = json_get_str(sm, "file")?.to_string();
        if id != idx as u64 || !is_safe_shard_filename(&file) {
            return Err(ERR_CORRUPT_SHARD);
        }
        let global_offset = json_get_u64(sm, "global_offset")?;
        let n_mols = json_get_u32(sm, "n_mols")?;
        let max_pop = json_get_u32(sm, "max_pop")?;
        let file_bytes = json_get_u64(sm, "file_bytes")?;
        shards.push(ShardManifestEntry {
            id,
            file,
            global_offset,
            n_mols,
            max_pop,
            file_bytes,
        });
    }

    Ok(ShardManifest {
        format_version,
        mode,
        n_bits,
        radius,
        shard_size,
        total_mols,
        num_shards,
        total_bytes,
        shards,
    })
}

// ============================================================================
// Binary Shard Writer (`Full` & `Compact`, Strictly 64-bit Offsets, Little-Endian)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn write_shard_file(
    dir: &Path,
    shard_id: u64,
    global_offset: u64,
    shard_fps: &[u64],
    n_mols: usize,
    n_bits: u32,
    radius: u32,
    mode: u32,
    eff_threads: usize,
) -> Result<ShardManifestEntry, i32> {
    let n_mols_u32 = u32::try_from(n_mols).map_err(|_| ERR_INVALID_INPUT)?;
    let w = words_for_bits(n_bits);
    let m = n_bits as usize;
    let mask = tail_word_mask(n_bits);

    let file_name = format!("shard_{:06}.amces", shard_id);
    let file_path = dir.join(&file_name);

    // Step 1: Popcounts (and per-bit document frequencies in Full mode):
    let mut popcounts = vec![0u32; n_mols];
    let mut freqs = if mode == SHARD_MODE_FULL {
        vec![0u32; m]
    } else {
        Vec::new()
    };
    let mut max_pop = 0u32;
    let mut total_pos_ones = 0u64;

    if mode == SHARD_MODE_FULL {
        for i in 0..n_mols {
            let row = &shard_fps[i * w..(i + 1) * w];
            let mut pc = 0u32;
            for wi in 0..w {
                let mut word = row[wi];
                if wi + 1 == w {
                    word &= mask;
                }
                pc += word.count_ones();
                let bit_base = wi * 64;
                let mut tmp = word;
                while tmp != 0 {
                    let tz = tmp.trailing_zeros() as usize;
                    freqs[bit_base + tz] += 1;
                    tmp &= tmp - 1;
                }
            }
            popcounts[i] = pc;
            total_pos_ones += pc as u64;
            if pc > max_pop {
                max_pop = pc;
            }
        }
    } else {
        for i in 0..n_mols {
            let pc = popcount_packed(&shard_fps[i * w..(i + 1) * w], n_bits);
            popcounts[i] = pc;
            if pc > max_pop {
                max_pop = pc;
            }
        }
    }

    // Step 2: Popcount-bucketed internal ordering (`0..n_mols`):
    let mp = max_pop as usize;
    let mut bucket_counts = vec![0u32; mp + 1];
    for &pc in &popcounts {
        bucket_counts[pc as usize] += 1;
    }
    let mut bucket_offsets = vec![0u32; mp + 2];
    let mut non_empty_buckets = Vec::new();
    let mut acc = 0u32;
    for b in 0..=mp {
        bucket_offsets[b] = acc;
        let cnt = bucket_counts[b];
        if b > 0 && cnt > 0 {
            non_empty_buckets.push(b as u32);
        }
        acc += cnt;
    }
    bucket_offsets[mp + 1] = acc;

    let mut internal_to_orig = vec![0u32; n_mols];
    let mut cursor = bucket_offsets[..=mp].to_vec();
    for orig_id in 0..n_mols {
        let b = popcounts[orig_id] as usize;
        let iid = cursor[b] as usize;
        internal_to_orig[iid] = orig_id as u32;
        cursor[b] = (iid + 1) as u32;
    }

    let num_non_empty = non_empty_buckets.len();
    let bucket_offsets_bytes = (bucket_offsets.len() as u64) * 4;
    let non_empty_bytes = (num_non_empty as u64) * 4;
    let meta_bytes = (n_mols as u64) * COMPACT_META_SIZE;
    let fps_bytes = (n_mols as u64) * (w as u64) * 8;

    let out_file = File::create(&file_path).map_err(|_| ERR_IO_ERROR)?;
    let mut wr = BufWriter::with_capacity(WRITE_BUF_BYTES, out_file);

    if mode == SHARD_MODE_COMPACT {
        // Compute `CompactMeta` in `iid` order using raw unpermuted masked FPs:
        let mut metas = vec![CompactMeta::default(); n_mols];
        if eff_threads > 1 && n_mols >= 4096 {
            let meta_ptr = SyncMutPtr(metas.as_mut_ptr());
            let i2o_ref = &internal_to_orig;
            let pops_ref = &popcounts;
            parallel_run(eff_threads, |tid, nt| {
                let chunk = (n_mols + nt - 1) / nt;
                let s0 = (tid * chunk).min(n_mols);
                let s1 = (s0 + chunk).min(n_mols);
                if s0 >= s1 {
                    return;
                }
                // SAFETY: `[s0..s1)` is strictly disjoint across threads.
                let m_sl = unsafe { meta_ptr.slice_mut(s0, s1 - s0) };
                for k in 0..(s1 - s0) {
                    let orig_id = i2o_ref[s0 + k];
                    let pc = pops_ref[orig_id as usize];
                    let row = &shard_fps[(orig_id as usize) * w..(orig_id as usize + 1) * w];
                    let fold = Fold128::from_words(row, pc);
                    m_sl[k] = CompactMeta {
                        orig_id,
                        slack: fold.slack,
                        fold_even: fold.even,
                        fold_odd: fold.odd,
                    };
                }
            });
        } else {
            for iid in 0..n_mols {
                let orig_id = internal_to_orig[iid];
                let pc = popcounts[orig_id as usize];
                let row = &shard_fps[(orig_id as usize) * w..(orig_id as usize + 1) * w];
                let fold = Fold128::from_words(row, pc);
                metas[iid] = CompactMeta {
                    orig_id,
                    slack: fold.slack,
                    fold_even: fold.even,
                    fold_odd: fold.odd,
                };
            }
        }

        let off_bucket_offsets = SHARD_HEADER_SIZE;
        let off_non_empty = off_bucket_offsets + bucket_offsets_bytes;
        let off_meta = off_non_empty + non_empty_bytes;
        let off_fps = off_meta + meta_bytes;
        let file_size = off_fps + fps_bytes;

        let mut hdr = [0u8; SHARD_HEADER_SIZE as usize];
        hdr[0..8].copy_from_slice(&SHARD_MAGIC);
        put_u32_le(&mut hdr, 8, SHARD_FORMAT_VERSION);
        put_u32_le(&mut hdr, 12, SHARD_MODE_COMPACT);
        put_u32_le(&mut hdr, 16, n_bits);
        put_u32_le(&mut hdr, 20, w as u32);
        put_u32_le(&mut hdr, 24, radius);
        put_u32_le(&mut hdr, 28, n_mols_u32);
        put_u64_le(&mut hdr, 32, global_offset);
        put_u32_le(&mut hdr, 40, max_pop);
        put_u32_le(&mut hdr, 44, num_non_empty as u32);
        put_u32_le(&mut hdr, 48, 0);
        put_u32_le(&mut hdr, 52, POST_DIR_NONE);
        put_u64_le(&mut hdr, 56, 0);
        put_u64_le(&mut hdr, 64, off_bucket_offsets);
        put_u64_le(&mut hdr, 72, off_non_empty);
        put_u64_le(&mut hdr, 80, 0);
        put_u64_le(&mut hdr, 88, 0);
        put_u64_le(&mut hdr, 96, 0);
        put_u64_le(&mut hdr, 104, off_meta);
        put_u64_le(&mut hdr, 112, off_fps);
        put_u64_le(&mut hdr, 120, file_size);

        wr.write_all(&hdr).map_err(|_| ERR_IO_ERROR)?;
        for &v in &bucket_offsets {
            wr.write_all(&v.to_le_bytes()).map_err(|_| ERR_IO_ERROR)?;
        }
        for &v in &non_empty_buckets {
            wr.write_all(&v.to_le_bytes()).map_err(|_| ERR_IO_ERROR)?;
        }
        for meta in &metas {
            meta.write_le(&mut wr).map_err(|_| ERR_IO_ERROR)?;
        }
        // Stream raw masked FPs directly in `iid` order without allocating a second FP buffer!
        let mut row_bytes = vec![0u8; w * 8];
        for &orig_id in &internal_to_orig {
            let row = &shard_fps[(orig_id as usize) * w..(orig_id as usize + 1) * w];
            for wi in 0..w {
                let mut word = row[wi];
                if wi + 1 == w {
                    word &= mask;
                }
                put_u64_le(&mut row_bytes, wi * 8, word);
            }
            wr.write_all(&row_bytes).map_err(|_| ERR_IO_ERROR)?;
        }
        wr.flush().map_err(|_| ERR_IO_ERROR)?;

        return Ok(ShardManifestEntry {
            id: shard_id,
            file: file_name,
            global_offset,
            n_mols: n_mols_u32,
            max_pop,
            file_bytes: file_size,
        });
    }

    // ---- SHARD_MODE_FULL (0): ascending-frequency bit perm + prefix postings ----
    let mut asc_order: Vec<u32> = (0..m as u32).collect();
    asc_order.sort_unstable_by(|&a, &b| {
        freqs[a as usize]
            .cmp(&freqs[b as usize])
            .then_with(|| a.cmp(&b))
    });
    let mut orig_to_asc = vec![0u32; m];
    let mut first_active_rank = m as u32;
    for (rank, &orig_bit) in asc_order.iter().enumerate() {
        orig_to_asc[orig_bit as usize] = rank as u32;
        if first_active_rank == m as u32 && freqs[orig_bit as usize] > 0 {
            first_active_rank = rank as u32;
        }
    }

    // Permute FPs into `fps_perm` (in `iid` order) and compute `CompactMeta`:
    let mut fps_perm = vec![0u64; n_mols * w];
    let mut metas = vec![CompactMeta::default(); n_mols];

    if eff_threads > 1 && n_mols >= 4096 {
        let fp_ptr = SyncMutPtr(fps_perm.as_mut_ptr());
        let meta_ptr = SyncMutPtr(metas.as_mut_ptr());
        let i2o_ref = &internal_to_orig;
        let pops_ref = &popcounts;
        let o2a_ref = &orig_to_asc;
        parallel_run(eff_threads, |tid, nt| {
            let chunk = (n_mols + nt - 1) / nt;
            let s0 = (tid * chunk).min(n_mols);
            let s1 = (s0 + chunk).min(n_mols);
            if s0 >= s1 {
                return;
            }
            // SAFETY: `[s0..s1)` ranges are strictly disjoint across threads.
            let dst_fps = unsafe { fp_ptr.slice_mut(s0 * w, (s1 - s0) * w) };
            let dst_metas = unsafe { meta_ptr.slice_mut(s0, s1 - s0) };
            for k in 0..(s1 - s0) {
                let orig_id = i2o_ref[s0 + k];
                let pc = pops_ref[orig_id as usize];
                let dst = &mut dst_fps[k * w..(k + 1) * w];
                if pc > 0 {
                    let src = &shard_fps[(orig_id as usize) * w..(orig_id as usize + 1) * w];
                    for wi in 0..w {
                        let mut word = src[wi];
                        if wi + 1 == w {
                            word &= mask;
                        }
                        let bit_base = wi * 64;
                        while word != 0 {
                            let tz = word.trailing_zeros() as usize;
                            let rank = o2a_ref[bit_base + tz] as usize;
                            dst[rank >> 6] |= 1u64 << (rank & 63);
                            word &= word - 1;
                        }
                    }
                }
                let fold = Fold128::from_words(dst, pc);
                dst_metas[k] = CompactMeta {
                    orig_id,
                    slack: fold.slack,
                    fold_even: fold.even,
                    fold_odd: fold.odd,
                };
            }
        });
    } else {
        for iid in 0..n_mols {
            let orig_id = internal_to_orig[iid];
            let pc = popcounts[orig_id as usize];
            let dst = &mut fps_perm[iid * w..(iid + 1) * w];
            if pc > 0 {
                let src = &shard_fps[(orig_id as usize) * w..(orig_id as usize + 1) * w];
                for wi in 0..w {
                    let mut word = src[wi];
                    if wi + 1 == w {
                        word &= mask;
                    }
                    let bit_base = wi * 64;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let rank = orig_to_asc[bit_base + tz] as usize;
                        dst[rank >> 6] |= 1u64 << (rank & 63);
                        word &= word - 1;
                    }
                }
            }
            let fold = Fold128::from_words(dst, pc);
            metas[iid] = CompactMeta {
                orig_id,
                slack: fold.slack,
                fold_even: fold.even,
                fold_odd: fold.odd,
            };
        }
    }

    // Build positional popcount-bucketed prefix inverted index sorted by `rem` descending:
    let use_flat = (m as u64).saturating_mul(num_non_empty as u64) <= MAX_FLAT_POST_DIR_CELLS;
    let total_postings_usize = usize::try_from(total_pos_ones).map_err(|_| ERR_INVALID_INPUT)?;
    let mut postings = vec![Posting { rem: 0, id: 0 }; total_postings_usize];

    let mut flat_offsets: Vec<u64> = Vec::new();
    let mut sparse_rank_offsets: Vec<u64> = Vec::new();
    let mut sparse_entries: Vec<(u32, u64, u32)> = Vec::new();

    if use_flat {
        let cells = m * num_non_empty;
        let mut cell_counts = vec![0u64; cells];
        for (bi, &b_u32) in non_empty_buckets.iter().enumerate() {
            let b = b_u32 as usize;
            let s0 = bucket_offsets[b] as usize;
            let s1 = bucket_offsets[b + 1] as usize;
            for iid in s0..s1 {
                let row = &fps_perm[iid * w..(iid + 1) * w];
                for wi in 0..w {
                    let mut word = row[wi];
                    let bit_base = wi * 64;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let rank = bit_base + tz;
                        cell_counts[bi * m + rank] += 1;
                        word &= word - 1;
                    }
                }
            }
        }
        flat_offsets.resize(cells + 1, 0u64);
        let mut pos = 0u64;
        for i in 0..cells {
            flat_offsets[i] = pos;
            pos += cell_counts[i];
        }
        flat_offsets[cells] = pos;
        let mut cur = flat_offsets[..cells].to_vec();

        for (bi, &b_u32) in non_empty_buckets.iter().enumerate() {
            let b = b_u32 as usize;
            let s0 = bucket_offsets[b] as usize;
            let s1 = bucket_offsets[b + 1] as usize;
            for iid in s0..s1 {
                let row = &fps_perm[iid * w..(iid + 1) * w];
                let mut rem = b_u32;
                for wi in 0..w {
                    let mut word = row[wi];
                    let bit_base = wi * 64;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let rank = bit_base + tz;
                        let cell = bi * m + rank;
                        let dst_idx = cur[cell] as usize;
                        postings[dst_idx] = Posting {
                            rem,
                            id: iid as u32,
                        };
                        cur[cell] = (dst_idx as u64) + 1;
                        rem -= 1;
                        word &= word - 1;
                    }
                }
            }
        }

        // Sort each cell descending by `rem` (then ascending by `id`), parallelized across cells:
        if eff_threads > 1 && cells >= 256 {
            let p_ptr = SyncMutPtr(postings.as_mut_ptr());
            let off_ref = &flat_offsets;
            let next_cell = AtomicUsize::new(0);
            parallel_run(eff_threads, |_tid, _nt| loop {
                let c0 = next_cell.fetch_add(64, AtomicOrdering::Relaxed);
                if c0 >= cells {
                    break;
                }
                let c1 = (c0 + 64).min(cells);
                for cell in c0..c1 {
                    let p0 = off_ref[cell] as usize;
                    let p1 = off_ref[cell + 1] as usize;
                    if p1 - p0 > 1 {
                        // SAFETY: `[p0..p1)` per cell are disjoint partitions of `postings`.
                        let sl = unsafe { p_ptr.slice_mut(p0, p1 - p0) };
                        sl.sort_unstable_by(|x, y| {
                            y.rem.cmp(&x.rem).then_with(|| x.id.cmp(&y.id))
                        });
                    }
                }
            });
        } else {
            for cell in 0..cells {
                let p0 = flat_offsets[cell] as usize;
                let p1 = flat_offsets[cell + 1] as usize;
                if p1 - p0 > 1 {
                    postings[p0..p1]
                        .sort_unstable_by(|x, y| y.rem.cmp(&x.rem).then_with(|| x.id.cmp(&y.id)));
                }
            }
        }
    } else {
        // Sparse directory fallback for huge `n_bits * num_non_empty`:
        let mut per_rank: Vec<Vec<(u32, Posting)>> = vec![Vec::new(); m];
        for (bi, &b_u32) in non_empty_buckets.iter().enumerate() {
            let b = b_u32 as usize;
            let s0 = bucket_offsets[b] as usize;
            let s1 = bucket_offsets[b + 1] as usize;
            for iid in s0..s1 {
                let row = &fps_perm[iid * w..(iid + 1) * w];
                let mut rem = b_u32;
                for wi in 0..w {
                    let mut word = row[wi];
                    let bit_base = wi * 64;
                    while word != 0 {
                        let tz = word.trailing_zeros() as usize;
                        let rank = bit_base + tz;
                        per_rank[rank].push((
                            bi as u32,
                            Posting {
                                rem,
                                id: iid as u32,
                            },
                        ));
                        rem -= 1;
                        word &= word - 1;
                    }
                }
            }
        }
        sparse_rank_offsets.reserve(m + 1);
        let mut write_pos = 0usize;
        for list in &mut per_rank {
            sparse_rank_offsets.push(sparse_entries.len() as u64);
            if list.is_empty() {
                continue;
            }
            list.sort_unstable_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| b.1.rem.cmp(&a.1.rem))
                    .then_with(|| a.1.id.cmp(&b.1.id))
            });
            let mut i = 0usize;
            while i < list.len() {
                let bi = list[i].0;
                let start = write_pos as u64;
                let mut cnt = 0u32;
                while i < list.len() && list[i].0 == bi {
                    postings[write_pos] = list[i].1;
                    write_pos += 1;
                    cnt += 1;
                    i += 1;
                }
                sparse_entries.push((bi, start, cnt));
            }
        }
        sparse_rank_offsets.push(sparse_entries.len() as u64);
    }

    let orig_to_asc_bytes = (m as u64) * 4;
    let post_dir_kind = if use_flat {
        POST_DIR_FLAT
    } else {
        POST_DIR_SPARSE
    };
    let post_dir_bytes = if use_flat {
        (flat_offsets.len() as u64) * 8
    } else {
        (sparse_rank_offsets.len() as u64) * 8 + (sparse_entries.len() as u64) * SPARSE_ENTRY_SIZE
    };
    let postings_bytes = total_pos_ones * POSTING_SIZE;

    let off_bucket_offsets = SHARD_HEADER_SIZE;
    let off_non_empty = off_bucket_offsets + bucket_offsets_bytes;
    let off_orig_to_asc = off_non_empty + non_empty_bytes;
    let off_post_dir = off_orig_to_asc + orig_to_asc_bytes;
    let off_postings = off_post_dir + post_dir_bytes;
    let off_meta = off_postings + postings_bytes;
    let off_fps = off_meta + meta_bytes;
    let file_size = off_fps + fps_bytes;

    let mut hdr = [0u8; SHARD_HEADER_SIZE as usize];
    hdr[0..8].copy_from_slice(&SHARD_MAGIC);
    put_u32_le(&mut hdr, 8, SHARD_FORMAT_VERSION);
    put_u32_le(&mut hdr, 12, SHARD_MODE_FULL);
    put_u32_le(&mut hdr, 16, n_bits);
    put_u32_le(&mut hdr, 20, w as u32);
    put_u32_le(&mut hdr, 24, radius);
    put_u32_le(&mut hdr, 28, n_mols_u32);
    put_u64_le(&mut hdr, 32, global_offset);
    put_u32_le(&mut hdr, 40, max_pop);
    put_u32_le(&mut hdr, 44, num_non_empty as u32);
    put_u32_le(&mut hdr, 48, first_active_rank);
    put_u32_le(&mut hdr, 52, post_dir_kind);
    put_u64_le(&mut hdr, 56, total_pos_ones);
    put_u64_le(&mut hdr, 64, off_bucket_offsets);
    put_u64_le(&mut hdr, 72, off_non_empty);
    put_u64_le(&mut hdr, 80, off_orig_to_asc);
    put_u64_le(&mut hdr, 88, off_post_dir);
    put_u64_le(&mut hdr, 96, off_postings);
    put_u64_le(&mut hdr, 104, off_meta);
    put_u64_le(&mut hdr, 112, off_fps);
    put_u64_le(&mut hdr, 120, file_size);

    wr.write_all(&hdr).map_err(|_| ERR_IO_ERROR)?;
    for &v in &bucket_offsets {
        wr.write_all(&v.to_le_bytes()).map_err(|_| ERR_IO_ERROR)?;
    }
    for &v in &non_empty_buckets {
        wr.write_all(&v.to_le_bytes()).map_err(|_| ERR_IO_ERROR)?;
    }
    for &v in &orig_to_asc {
        wr.write_all(&v.to_le_bytes()).map_err(|_| ERR_IO_ERROR)?;
    }
    if use_flat {
        for &v in &flat_offsets {
            wr.write_all(&v.to_le_bytes()).map_err(|_| ERR_IO_ERROR)?;
        }
    } else {
        for &v in &sparse_rank_offsets {
            wr.write_all(&v.to_le_bytes()).map_err(|_| ERR_IO_ERROR)?;
        }
        let mut ebuf = [0u8; 16];
        for &(bi, start, cnt) in &sparse_entries {
            put_u32_le(&mut ebuf, 0, bi);
            put_u32_le(&mut ebuf, 4, cnt);
            put_u64_le(&mut ebuf, 8, start);
            wr.write_all(&ebuf).map_err(|_| ERR_IO_ERROR)?;
        }
    }
    let mut pbuf = [0u8; 8];
    for p in &postings {
        put_u32_le(&mut pbuf, 0, p.rem);
        put_u32_le(&mut pbuf, 4, p.id);
        wr.write_all(&pbuf).map_err(|_| ERR_IO_ERROR)?;
    }
    for meta in &metas {
        meta.write_le(&mut wr).map_err(|_| ERR_IO_ERROR)?;
    }
    for &word in &fps_perm {
        wr.write_all(&word.to_le_bytes()).map_err(|_| ERR_IO_ERROR)?;
    }
    wr.flush().map_err(|_| ERR_IO_ERROR)?;

    Ok(ShardManifestEntry {
        id: shard_id,
        file: file_name,
        global_offset,
        n_mols: n_mols_u32,
        max_pop,
        file_bytes: file_size,
    })
}

/// Stream a `.smi`/`.tsv`/`.csv` file into an on-disk `ShardedTanimotoLibrary` directory
/// (`shard_000000.amces`, ... + `manifest.json`) using bounded `O(shard_size)` RAM.
#[allow(clippy::too_many_arguments)]
pub fn shard_library_build_from_smiles_file(
    input_path: &Path,
    dir_path: &Path,
    shard_size: u64,
    mode: u32,
    radius: u32,
    n_bits: u32,
    smiles_col: usize,
    delimiter: Option<u8>,
    has_header: bool,
    on_invalid: u32,
    backend: u32,
    threads: u32,
    fallback_cb: Option<FallbackFpCallback>,
    user_data: *mut c_void,
) -> ShardBuildStats {
    let mut stats = ShardBuildStats::default();
    if n_bits == 0 || (mode != SHARD_MODE_FULL && mode != SHARD_MODE_COMPACT) || on_invalid > ON_INVALID_SKIP {
        stats.error_code = ERR_INVALID_INPUT;
        return stats;
    }
    let eff_shard_size = if shard_size == 0 {
        DEFAULT_SHARD_SIZE
    } else {
        shard_size
    };
    if eff_shard_size > (u32::MAX as u64 - 1) {
        stats.error_code = ERR_INVALID_INPUT;
        return stats;
    }
    let shard_cap = match usize::try_from(eff_shard_size) {
        Ok(v) => v,
        Err(_) => {
            stats.error_code = ERR_INVALID_INPUT;
            return stats;
        }
    };

    if fs::create_dir_all(dir_path).is_err() {
        stats.error_code = ERR_IO_ERROR;
        return stats;
    }
    let in_file = match File::open(input_path) {
        Ok(f) => f,
        Err(_) => {
            stats.error_code = ERR_IO_ERROR;
            return stats;
        }
    };

    let w = words_for_bits(n_bits);
    let eff_backend = resolve_backend(backend);
    let eff_threads = effective_threads(resolve_threads(threads, eff_backend));

    let mut reader = LineChunkReader::new(in_file, DEFAULT_CHUNK_BYTES);
    if has_header {
        match reader.read_header_line() {
            Ok(Some(_)) | Ok(None) => {}
            Err(_) => {
                stats.error_code = ERR_IO_ERROR;
                return stats;
            }
        }
    }

    let mut line_ranges: Vec<(usize, usize)> = Vec::with_capacity(65_536);
    let mut chunk_fps: Vec<u64> = Vec::new();
    let mut chunk_status: Vec<u8> = Vec::new();
    let mut shard_fps: Vec<u64> = Vec::with_capacity(shard_cap.min(65_536) * w);
    let mut shard_mols: usize = 0;
    let mut global_offset: u64 = 0;
    let mut shard_entries: Vec<ShardManifestEntry> = Vec::new();
    let mut fb_fp: Vec<u64> = vec![0u64; w];

    let flush_shard = |shard_fps: &mut Vec<u64>,
                       shard_mols: &mut usize,
                       global_offset: &mut u64,
                       shard_entries: &mut Vec<ShardManifestEntry>,
                       stats: &mut ShardBuildStats|
     -> Result<(), i32> {
        if *shard_mols == 0 {
            return Ok(());
        }
        let sid = shard_entries.len() as u64;
        let entry = write_shard_file(
            dir_path,
            sid,
            *global_offset,
            shard_fps,
            *shard_mols,
            n_bits,
            radius,
            mode,
            eff_threads,
        )?;
        stats.total_bytes = stats.total_bytes.saturating_add(entry.file_bytes);
        stats.num_shards += 1;
        *global_offset += *shard_mols as u64;
        shard_entries.push(entry);
        shard_fps.clear();
        *shard_mols = 0;
        Ok(())
    };

    loop {
        let valid_bytes = match reader.fill_next_chunk(&mut line_ranges) {
            Ok(n) => n,
            Err(_) => {
                stats.error_code = ERR_IO_ERROR;
                return stats;
            }
        };
        if valid_bytes == 0 {
            break;
        }
        let n_lines = line_ranges.len();
        if n_lines == 0 {
            continue;
        }
        chunk_fps.resize(n_lines * w, 0u64);
        chunk_status.resize(n_lines, 0u8);
        let chunk = reader.current_chunk();

        // Parallel SMILES -> Morgan FP generation for this chunk:
        let morgan_backend = if eff_backend == BACKEND_NAIVE {
            BACKEND_ALGO
        } else {
            eff_backend
        };

        if eff_threads <= 1 || n_lines < 64 {
            TLS_SCALE_SCRATCH.with(|cell| {
                let sc = &mut *cell.borrow_mut();
                for i in 0..n_lines {
                    let (s, e) = line_ranges[i];
                    let smi = extract_smiles_from_line(&chunk[s..e], smiles_col, delimiter);
                    let ps = parse_smiles_into(smi, &mut sc.mol, &mut sc.smi);
                    chunk_status[i] = ps as u8;
                    if ps == ParseStatus::Ok {
                        morgan_fp_into(
                            &sc.mol,
                            radius,
                            n_bits,
                            &mut chunk_fps[i * w..(i + 1) * w],
                            &mut sc.morgan,
                            morgan_backend,
                        );
                    }
                }
            });
        } else {
            const SUB_CHUNK: usize = 256;
            let n_sub = (n_lines + SUB_CHUNK - 1) / SUB_CHUNK;
            let next_sub = AtomicUsize::new(0);
            let fp_ptr = SyncMutPtr(chunk_fps.as_mut_ptr());
            let st_ptr = SyncMutPtr(chunk_status.as_mut_ptr());
            let ranges_ref = &line_ranges;

            parallel_run(eff_threads.min(n_sub), |_tid, _nt| {
                TLS_SCALE_SCRATCH.with(|cell| {
                    let sc = &mut *cell.borrow_mut();
                    loop {
                        let c = next_sub.fetch_add(1, AtomicOrdering::Relaxed);
                        if c >= n_sub {
                            break;
                        }
                        let i0 = c * SUB_CHUNK;
                        let i1 = (i0 + SUB_CHUNK).min(n_lines);
                        // SAFETY: `[i0..i1)` ranges are strictly disjoint across threads.
                        let fp_sl = unsafe { fp_ptr.slice_mut(i0 * w, (i1 - i0) * w) };
                        let st_sl = unsafe { st_ptr.slice_mut(i0, i1 - i0) };
                        for k in 0..(i1 - i0) {
                            let (s, e) = ranges_ref[i0 + k];
                            let smi = extract_smiles_from_line(&chunk[s..e], smiles_col, delimiter);
                            let ps = parse_smiles_into(smi, &mut sc.mol, &mut sc.smi);
                            st_sl[k] = ps as u8;
                            if ps == ParseStatus::Ok {
                                morgan_fp_into(
                                    &sc.mol,
                                    radius,
                                    n_bits,
                                    &mut fp_sl[k * w..(k + 1) * w],
                                    &mut sc.morgan,
                                    morgan_backend,
                                );
                            }
                        }
                    }
                });
            });
        }

        // Sequential main-thread fallback resolution & shard accumulation:
        for i in 0..n_lines {
            let st = chunk_status[i];
            if st == ParseStatus::Ok as u8 {
                shard_fps.extend_from_slice(&chunk_fps[i * w..(i + 1) * w]);
                shard_mols += 1;
                stats.total_mols += 1;
            } else if st == ParseStatus::NeedsFallback as u8 {
                let (s, e) = line_ranges[i];
                let smi = extract_smiles_from_line(&chunk[s..e], smiles_col, delimiter);
                stats.rdkit_fallbacks += 1;
                match invoke_fallback(fallback_cb, user_data, smi, radius, n_bits, &mut fb_fp) {
                    Ok(true) => {
                        shard_fps.extend_from_slice(&fb_fp);
                        shard_mols += 1;
                        stats.total_mols += 1;
                    }
                    Ok(false) => match on_invalid {
                        ON_INVALID_ERROR => {
                            stats.error_code = ERR_INVALID_SMILES;
                            return stats;
                        }
                        ON_INVALID_KEEP => {
                            stats.invalid_lines += 1;
                            shard_fps.resize(shard_fps.len() + w, 0u64);
                            shard_mols += 1;
                            stats.total_mols += 1;
                        }
                        _ => {
                            stats.invalid_lines += 1;
                        }
                    },
                    Err(code) => {
                        stats.error_code = code;
                        return stats;
                    }
                }
            } else {
                // ParseStatus::Invalid
                match on_invalid {
                    ON_INVALID_ERROR => {
                        stats.error_code = ERR_INVALID_SMILES;
                        return stats;
                    }
                    ON_INVALID_KEEP => {
                        stats.invalid_lines += 1;
                        shard_fps.resize(shard_fps.len() + w, 0u64);
                        shard_mols += 1;
                        stats.total_mols += 1;
                    }
                    _ => {
                        stats.invalid_lines += 1;
                    }
                }
            }

            if shard_mols == shard_cap {
                if let Err(code) = flush_shard(
                    &mut shard_fps,
                    &mut shard_mols,
                    &mut global_offset,
                    &mut shard_entries,
                    &mut stats,
                ) {
                    stats.error_code = code;
                    return stats;
                }
            }
        }
    }

    if let Err(code) = flush_shard(
        &mut shard_fps,
        &mut shard_mols,
        &mut global_offset,
        &mut shard_entries,
        &mut stats,
    ) {
        stats.error_code = code;
        return stats;
    }

    let manifest = ShardManifest {
        format_version: SHARD_FORMAT_VERSION,
        mode,
        n_bits,
        radius,
        shard_size: eff_shard_size,
        total_mols: stats.total_mols,
        num_shards: stats.num_shards,
        total_bytes: stats.total_bytes,
        shards: shard_entries,
    };
    if write_manifest_json(dir_path, &manifest).is_err() {
        stats.error_code = ERR_IO_ERROR;
    }
    stats
}

// ============================================================================
// Opened Sharded Library & Sublinear Partial-Read Query Engine
// ============================================================================

struct OpenedShard {
    path: PathBuf,
    mode: u32,
    n_bits: u32,
    w: usize,
    n_mols: u32,
    global_offset: u64,
    max_pop: u32,
    first_active_rank: u32,
    post_dir_kind: u32,
    total_postings: u64,
    off_post_dir: u64,
    off_postings: u64,
    off_meta: u64,
    off_fps: u64,
    file_size: u64,
    bucket_offsets: Vec<u32>,
    non_empty_buckets: Vec<u32>,
    /// Ascending-frequency bit permutation (`orig_bit -> rank`), populated only in `Full` mode.
    orig_to_asc: Vec<u32>,
}

pub struct ShardedTanimotoLibrary {
    pub info: ShardLibraryInfo,
    shards: Vec<OpenedShard>,
}

fn check_section(offset: u64, len: u64, file_size: u64) -> Result<(), i32> {
    let end = offset.checked_add(len).ok_or(ERR_CORRUPT_SHARD)?;
    if offset < SHARD_HEADER_SIZE || end > file_size {
        return Err(ERR_CORRUPT_SHARD);
    }
    Ok(())
}

fn open_and_validate_shard(
    path: PathBuf,
    expected: &ShardManifestEntry,
    manifest: &ShardManifest,
) -> Result<OpenedShard, i32> {
    let mut file = File::open(&path).map_err(|_| ERR_IO_ERROR)?;
    let actual_len = file.metadata().map_err(|_| ERR_IO_ERROR)?.len();
    if actual_len < SHARD_HEADER_SIZE || actual_len != expected.file_bytes {
        return Err(ERR_CORRUPT_SHARD);
    }

    let mut hdr = [0u8; SHARD_HEADER_SIZE as usize];
    file.read_exact(&mut hdr).map_err(|_| ERR_CORRUPT_SHARD)?;

    if hdr[0..8] != SHARD_MAGIC {
        return Err(ERR_CORRUPT_SHARD);
    }
    let format_version = read_u32_le(&hdr, 8);
    let mode = read_u32_le(&hdr, 12);
    let n_bits = read_u32_le(&hdr, 16);
    let w_u32 = read_u32_le(&hdr, 20);
    let radius = read_u32_le(&hdr, 24);
    let n_mols = read_u32_le(&hdr, 28);
    let global_offset = read_u64_le(&hdr, 32);
    let max_pop = read_u32_le(&hdr, 40);
    let num_non_empty = read_u32_le(&hdr, 44);
    let first_active_rank = read_u32_le(&hdr, 48);
    let post_dir_kind = read_u32_le(&hdr, 52);
    let total_postings = read_u64_le(&hdr, 56);
    let off_bucket_offsets = read_u64_le(&hdr, 64);
    let off_non_empty = read_u64_le(&hdr, 72);
    let off_orig_to_asc = read_u64_le(&hdr, 80);
    let off_post_dir = read_u64_le(&hdr, 88);
    let off_postings = read_u64_le(&hdr, 96);
    let off_meta = read_u64_le(&hdr, 104);
    let off_fps = read_u64_le(&hdr, 112);
    let file_size = read_u64_le(&hdr, 120);

    let w = words_for_bits(n_bits);
    if format_version != SHARD_FORMAT_VERSION
        || mode != manifest.mode
        || n_bits != manifest.n_bits
        || w_u32 as usize != w
        || radius != manifest.radius
        || n_mols != expected.n_mols
        || global_offset != expected.global_offset
        || max_pop != expected.max_pop
        || max_pop > n_bits
        || num_non_empty > max_pop
        || first_active_rank > n_bits
        || file_size != actual_len
    {
        return Err(ERR_CORRUPT_SHARD);
    }

    let bo_len = (max_pop as u64)
        .checked_add(2)
        .and_then(|x| x.checked_mul(4))
        .ok_or(ERR_CORRUPT_SHARD)?;
    let ne_len = (num_non_empty as u64)
        .checked_mul(4)
        .ok_or(ERR_CORRUPT_SHARD)?;
    let meta_len = (n_mols as u64)
        .checked_mul(COMPACT_META_SIZE)
        .ok_or(ERR_CORRUPT_SHARD)?;
    let fps_len = (n_mols as u64)
        .checked_mul(w as u64)
        .and_then(|x| x.checked_mul(8))
        .ok_or(ERR_CORRUPT_SHARD)?;

    check_section(off_bucket_offsets, bo_len, actual_len)?;
    check_section(off_non_empty, ne_len, actual_len)?;
    check_section(off_meta, meta_len, actual_len)?;
    check_section(off_fps, fps_len, actual_len)?;

    let mut dummy_read = 0u64;
    let mut raw_bo = vec![0u8; bo_len as usize];
    read_exact_at_counted(&mut file, off_bucket_offsets, &mut raw_bo, &mut dummy_read)
        .map_err(|_| ERR_CORRUPT_SHARD)?;
    let mut bucket_offsets = Vec::with_capacity((max_pop as usize) + 2);
    for i in 0..((max_pop as usize) + 2) {
        bucket_offsets.push(read_u32_le(&raw_bo, i * 4));
    }
    if bucket_offsets[0] != 0 || *bucket_offsets.last().unwrap() != n_mols {
        return Err(ERR_CORRUPT_SHARD);
    }
    for i in 0..((max_pop as usize) + 1) {
        if bucket_offsets[i] > bucket_offsets[i + 1] {
            return Err(ERR_CORRUPT_SHARD);
        }
    }

    let mut raw_ne = vec![0u8; ne_len as usize];
    read_exact_at_counted(&mut file, off_non_empty, &mut raw_ne, &mut dummy_read)
        .map_err(|_| ERR_CORRUPT_SHARD)?;
    let mut non_empty_buckets = Vec::with_capacity(num_non_empty as usize);
    let mut prev_b = 0u32;
    for i in 0..(num_non_empty as usize) {
        let b = read_u32_le(&raw_ne, i * 4);
        if b == 0 || b > max_pop || b <= prev_b {
            return Err(ERR_CORRUPT_SHARD);
        }
        if bucket_offsets[b as usize] >= bucket_offsets[b as usize + 1] {
            return Err(ERR_CORRUPT_SHARD);
        }
        prev_b = b;
        non_empty_buckets.push(b);
    }

    let mut orig_to_asc = Vec::new();
    if mode == SHARD_MODE_FULL {
        let o2a_len = (n_bits as u64).checked_mul(4).ok_or(ERR_CORRUPT_SHARD)?;
        let post_len = total_postings
            .checked_mul(POSTING_SIZE)
            .ok_or(ERR_CORRUPT_SHARD)?;
        check_section(off_orig_to_asc, o2a_len, actual_len)?;
        check_section(off_postings, post_len, actual_len)?;

        match post_dir_kind {
            POST_DIR_FLAT => {
                let dir_len = (num_non_empty as u64)
                    .checked_mul(n_bits as u64)
                    .and_then(|x| x.checked_add(1))
                    .and_then(|x| x.checked_mul(8))
                    .ok_or(ERR_CORRUPT_SHARD)?;
                check_section(off_post_dir, dir_len, actual_len)?;
            }
            POST_DIR_SPARSE => {
                let min_dir = (n_bits as u64)
                    .checked_add(1)
                    .and_then(|x| x.checked_mul(8))
                    .ok_or(ERR_CORRUPT_SHARD)?;
                check_section(off_post_dir, min_dir, actual_len)?;
                if off_postings < off_post_dir + min_dir {
                    return Err(ERR_CORRUPT_SHARD);
                }
            }
            _ => return Err(ERR_CORRUPT_SHARD),
        }

        let mut raw_o2a = vec![0u8; o2a_len as usize];
        read_exact_at_counted(&mut file, off_orig_to_asc, &mut raw_o2a, &mut dummy_read)
            .map_err(|_| ERR_CORRUPT_SHARD)?;
        orig_to_asc.reserve(n_bits as usize);
        let mut seen = vec![false; n_bits as usize];
        for i in 0..(n_bits as usize) {
            let r = read_u32_le(&raw_o2a, i * 4);
            if r >= n_bits || seen[r as usize] {
                return Err(ERR_CORRUPT_SHARD);
            }
            seen[r as usize] = true;
            orig_to_asc.push(r);
        }
    } else if post_dir_kind != POST_DIR_NONE {
        return Err(ERR_CORRUPT_SHARD);
    }

    Ok(OpenedShard {
        path,
        mode,
        n_bits,
        w,
        n_mols,
        global_offset,
        max_pop,
        first_active_rank,
        post_dir_kind,
        total_postings,
        off_post_dir,
        off_postings,
        off_meta,
        off_fps,
        file_size,
        bucket_offsets,
        non_empty_buckets,
        orig_to_asc,
    })
}

/// Prepared active query set for shard querying (shared read-only across all threads/shards).
struct ActiveQuerySet {
    n_active: usize,
    words: Vec<u64>, // `n_active * w` (tail-masked)
    pops: Vec<u32>,
    folds: Vec<Fold128>,
}

impl ActiveQuerySet {
    fn from_raw(excl_fps: &[u64], n_excl: usize, n_bits: u32) -> Self {
        let w = words_for_bits(n_bits);
        let mask = tail_word_mask(n_bits);
        let mut words = Vec::with_capacity(n_excl * w);
        let mut pops = Vec::with_capacity(n_excl);
        let mut folds = Vec::with_capacity(n_excl);
        let mut row_tmp = vec![0u64; w];
        for i in 0..n_excl {
            let src = &excl_fps[i * w..(i + 1) * w];
            let mut pc = 0u32;
            for wi in 0..w {
                let mut wd = src[wi];
                if wi + 1 == w {
                    wd &= mask;
                }
                row_tmp[wi] = wd;
                pc += wd.count_ones();
            }
            if pc > 0 {
                words.extend_from_slice(&row_tmp);
                pops.push(pc);
                folds.push(Fold128::from_words(&row_tmp, pc));
            }
        }
        let n_active = pops.len();
        Self {
            n_active,
            words,
            pops,
            folds,
        }
    }
}

#[derive(Default)]
struct PerShardResult {
    excl_bits: Vec<u64>,
    excluded_mols: u64,
    bytes_read: u64,
    candidates_verified: u64,
    skipped_already_excluded: u64,
    scanned: bool,
}

#[inline(always)]
fn verify_words_match(
    q_words: &[u64],
    b_words: &[u64],
    a: u32,
    b: u32,
    c_min: u32,
    use_simd: bool,
) -> bool {
    if use_simd {
        simd::verify_hamming_opt(q_words, b_words, a, b, c_min).is_some()
    } else {
        verify_hamming_early_stop(q_words, b_words, a, b, c_min).is_some()
    }
}

/// Coalesced `pread` of FPs for sorted `(iid, orig_id, qi, c_min)` survivors and exact Hamming verify.
#[allow(clippy::too_many_arguments)]
fn verify_fp_survivors(
    file: &mut File,
    shard: &OpenedShard,
    survivors: &[(u32, u32, u32, u32)],
    b: u32,
    q_words_flat: &[u64],
    q_pops: &[u32],
    use_simd: bool,
    shard_excl: &mut [u64],
    fp_raw_buf: &mut Vec<u8>,
    b_words_tmp: &mut [u64],
    res: &mut PerShardResult,
) -> Result<(), i32> {
    if survivors.is_empty() {
        return Ok(());
    }
    let w = shard.w;
    let fp_bytes = (w as u64) * 8;
    let mut idx = 0usize;
    let total = survivors.len();

    while idx < total {
        // Skip leading survivors whose `orig_id` is already excluded:
        while idx < total && is_bit_set(shard_excl, survivors[idx].1) {
            res.skipped_already_excluded += 1;
            idx += 1;
        }
        if idx >= total {
            break;
        }
        let run_first_idx = idx;
        let first_iid = survivors[idx].0;
        let mut last_iid = first_iid;
        idx += 1;
        while idx < total {
            let next_iid = survivors[idx].0;
            if next_iid <= last_iid.saturating_add(COALESCE_FP_GAP) {
                last_iid = next_iid;
                idx += 1;
            } else {
                break;
            }
        }
        let run_end_idx = idx;
        let span_mols = (last_iid - first_iid + 1) as u64;
        let read_len = (span_mols * fp_bytes) as usize;
        let file_off = shard.off_fps + (first_iid as u64) * fp_bytes;
        fp_raw_buf.resize(read_len, 0u8);
        read_exact_at_counted(file, file_off, fp_raw_buf, &mut res.bytes_read)
            .map_err(|_| ERR_IO_ERROR)?;

        let mut cached_iid = u32::MAX;
        for &(iid, orig_id, qi, c_min) in &survivors[run_first_idx..run_end_idx] {
            if is_bit_set(shard_excl, orig_id) {
                res.skipped_already_excluded += 1;
                continue;
            }
            if iid != cached_iid {
                let rel_off = ((iid - first_iid) as usize) * (w * 8);
                for wi in 0..w {
                    b_words_tmp[wi] = read_u64_le(fp_raw_buf, rel_off + wi * 8);
                }
                cached_iid = iid;
            }
            let q_sl = &q_words_flat[(qi as usize) * w..(qi as usize + 1) * w];
            let a = q_pops[qi as usize];
            res.candidates_verified += 1;
            if verify_words_match(q_sl, b_words_tmp, a, b, c_min, use_simd) {
                set_bit(shard_excl, orig_id);
                res.excluded_mols += 1;
            }
        }
    }
    Ok(())
}

/// Compact L1-friendly bucket query descriptor for sequential `CompactMeta` screening.
#[derive(Clone, Copy)]
struct BucketFoldQuery {
    even: u64,
    odd: u64,
    slack: u32,
    c_min: u32,
    qi: u32,
}

/// Scan an entire bucket's `CompactMeta` slice in one `pread`, screen `Fold128` in RAM,
/// and coalesced-read FPs ONLY for Fold128 survivors. Used by both `Compact` mode and
/// `Full` mode's adaptive crossover when posting volume exceeds bucket metadata size.
#[allow(clippy::too_many_arguments)]
fn scan_bucket_via_meta(
    file: &mut File,
    shard: &OpenedShard,
    b: u32,
    b_start: u32,
    b_end: u32,
    bucket_qs: &[BucketFoldQuery],
    q_words_flat: &[u64],
    q_pops: &[u32],
    use_simd: bool,
    shard_excl: &mut [u64],
    meta_buf: &mut Vec<u8>,
    fp_raw_buf: &mut Vec<u8>,
    b_words_tmp: &mut [u64],
    survivors: &mut Vec<(u32, u32, u32, u32)>,
    res: &mut PerShardResult,
) -> Result<(), i32> {
    let b_len = (b_end - b_start) as usize;
    if b_len == 0 || bucket_qs.is_empty() {
        return Ok(());
    }
    let read_bytes = b_len * (COMPACT_META_SIZE as usize);
    let meta_off = shard.off_meta + (b_start as u64) * COMPACT_META_SIZE;
    meta_buf.resize(read_bytes, 0u8);
    read_exact_at_counted(file, meta_off, meta_buf, &mut res.bytes_read)
        .map_err(|_| ERR_IO_ERROR)?;

    survivors.clear();
    for local in 0..b_len {
        let meta = CompactMeta::from_bytes_le(meta_buf, local * (COMPACT_META_SIZE as usize));
        if meta.orig_id >= shard.n_mols {
            return Err(ERR_CORRUPT_SHARD);
        }
        if is_bit_set(shard_excl, meta.orig_id) {
            res.skipped_already_excluded += bucket_qs.len() as u64;
            continue;
        }
        let iid = b_start + (local as u32);
        let me = meta.fold_even;
        let mo = meta.fold_odd;
        let ms = meta.slack;
        for bq in bucket_qs {
            let ub = (bq.even & me).count_ones() + (bq.odd & mo).count_ones() + bq.slack.min(ms);
            if ub >= bq.c_min {
                survivors.push((iid, meta.orig_id, bq.qi, bq.c_min));
            }
        }
    }

    verify_fp_survivors(
        file,
        shard,
        survivors,
        b,
        q_words_flat,
        q_pops,
        use_simd,
        shard_excl,
        fp_raw_buf,
        b_words_tmp,
        res,
    )
}

/// Unpruned single-shard naive ground-truth scan (`BACKEND_NAIVE`).
fn query_shard_naive(
    shard: &OpenedShard,
    queries: &ActiveQuerySet,
    spec: MatchSpec,
) -> Result<PerShardResult, i32> {
    let words_len = ((shard.n_mols as usize) + 63) / 64;
    let mut res = PerShardResult {
        excl_bits: vec![0u64; words_len],
        ..Default::default()
    };
    if shard.n_mols == 0 || queries.n_active == 0 {
        return Ok(res);
    }
    res.scanned = true;
    let mut file = File::open(&shard.path).map_err(|_| ERR_IO_ERROR)?;
    let w = shard.w;

    // For Full mode, permute queries into shard bit order so exact intersection matches `fps_perm`:
    let q_words_use: Vec<u64>;
    let q_flat: &[u64] = if shard.mode == SHARD_MODE_FULL {
        let mut perm = vec![0u64; queries.n_active * w];
        for qi in 0..queries.n_active {
            let src = &queries.words[qi * w..(qi + 1) * w];
            let dst = &mut perm[qi * w..(qi + 1) * w];
            for wi in 0..w {
                let mut wd = src[wi];
                let base = wi * 64;
                while wd != 0 {
                    let tz = wd.trailing_zeros() as usize;
                    let r = shard.orig_to_asc[base + tz] as usize;
                    dst[r >> 6] |= 1u64 << (r & 63);
                    wd &= wd - 1;
                }
            }
        }
        q_words_use = perm;
        &q_words_use
    } else {
        &queries.words
    };

    let mut meta_buf = Vec::new();
    let mut fp_buf = Vec::new();
    let mut b_words = vec![0u64; w];

    for &b in &shard.non_empty_buckets {
        let b_start = shard.bucket_offsets[b as usize];
        let b_end = shard.bucket_offsets[b as usize + 1];
        let b_len = (b_end - b_start) as usize;
        meta_buf.resize(b_len * (COMPACT_META_SIZE as usize), 0u8);
        read_exact_at_counted(
            &mut file,
            shard.off_meta + (b_start as u64) * COMPACT_META_SIZE,
            &mut meta_buf,
            &mut res.bytes_read,
        )
        .map_err(|_| ERR_IO_ERROR)?;

        fp_buf.resize(b_len * w * 8, 0u8);
        read_exact_at_counted(
            &mut file,
            shard.off_fps + (b_start as u64) * ((w as u64) * 8),
            &mut fp_buf,
            &mut res.bytes_read,
        )
        .map_err(|_| ERR_IO_ERROR)?;

        for local in 0..b_len {
            let meta = CompactMeta::from_bytes_le(&meta_buf, local * (COMPACT_META_SIZE as usize));
            if meta.orig_id >= shard.n_mols {
                return Err(ERR_CORRUPT_SHARD);
            }
            for wi in 0..w {
                b_words[wi] = read_u64_le(&fp_buf, (local * w + wi) * 8);
            }
            for qi in 0..queries.n_active {
                let q_sl = &q_flat[qi * w..(qi + 1) * w];
                let a = queries.pops[qi];
                res.candidates_verified += 1;
                let c = exact_inter_words(q_sl, &b_words);
                if spec.matches_counts(a, b, c) {
                    if !is_bit_set(&res.excl_bits, meta.orig_id) {
                        set_bit(&mut res.excl_bits, meta.orig_id);
                        res.excluded_mols += 1;
                    }
                    break;
                }
            }
        }
    }
    Ok(res)
}

/// Query a `SHARD_MODE_COMPACT` shard: seek ONLY touched popcount buckets' `CompactMeta`,
/// screen `Fold128` in RAM, and coalesced-read FPs ONLY for survivors.
fn query_shard_compact(
    shard: &OpenedShard,
    queries: &ActiveQuerySet,
    spec: MatchSpec,
    use_simd: bool,
) -> Result<PerShardResult, i32> {
    let words_len = ((shard.n_mols as usize) + 63) / 64;
    let mut res = PerShardResult {
        excl_bits: vec![0u64; words_len],
        ..Default::default()
    };
    if shard.n_mols == 0 || queries.n_active == 0 || shard.non_empty_buckets.is_empty() {
        return Ok(res);
    }

    let num_buckets = shard.non_empty_buckets.len();
    let mut bucket_qs: Vec<Vec<BucketFoldQuery>> = vec![Vec::new(); num_buckets];
    let mut any_bucket = false;

    for qi in 0..queries.n_active {
        let a = queries.pops[qi];
        let (b_min, b_max) = spec.popcount_window(a, shard.max_pop);
        if b_min > b_max {
            continue;
        }
        let fold = queries.folds[qi];
        let start_bi = shard.non_empty_buckets.partition_point(|&b| b < b_min);
        for bi in start_bi..num_buckets {
            let b = shard.non_empty_buckets[bi];
            if b > b_max {
                break;
            }
            let c_min = spec.c_min(a, b);
            if c_min <= a.min(b) {
                bucket_qs[bi].push(BucketFoldQuery {
                    even: fold.even,
                    odd: fold.odd,
                    slack: fold.slack,
                    c_min,
                    qi: qi as u32,
                });
                any_bucket = true;
            }
        }
    }

    if !any_bucket {
        return Ok(res);
    }
    res.scanned = true;

    let mut file = File::open(&shard.path).map_err(|_| ERR_IO_ERROR)?;
    let mut meta_buf = Vec::new();
    let mut fp_raw_buf = Vec::new();
    let mut b_words_tmp = vec![0u64; shard.w];
    let mut survivors: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut excl_bits = std::mem::take(&mut res.excl_bits);

    for bi in 0..num_buckets {
        if bucket_qs[bi].is_empty() {
            continue;
        }
        let b = shard.non_empty_buckets[bi];
        let b_start = shard.bucket_offsets[b as usize];
        let b_end = shard.bucket_offsets[b as usize + 1];
        scan_bucket_via_meta(
            &mut file,
            shard,
            b,
            b_start,
            b_end,
            &bucket_qs[bi],
            &queries.words,
            &queries.pops,
            use_simd,
            &mut excl_bits,
            &mut meta_buf,
            &mut fp_raw_buf,
            &mut b_words_tmp,
            &mut survivors,
            &mut res,
        )?;
    }

    res.excl_bits = excl_bits;
    Ok(res)
}

/// Query a `SHARD_MODE_FULL` shard using sublinear `o(N)` `Seek`/`pread` on rare-bit prefix
/// postings (with adaptive bucket-meta crossover) + coalesced `CompactMeta`/`fps_perm` reads!
fn query_shard_full(
    shard: &OpenedShard,
    queries: &ActiveQuerySet,
    spec: MatchSpec,
    use_simd: bool,
) -> Result<PerShardResult, i32> {
    let words_len = ((shard.n_mols as usize) + 63) / 64;
    let mut res = PerShardResult {
        excl_bits: vec![0u64; words_len],
        ..Default::default()
    };
    if shard.n_mols == 0 || queries.n_active == 0 || shard.non_empty_buckets.is_empty() {
        return Ok(res);
    }

    let w = shard.w;
    let m = shard.n_bits as usize;
    let nq = queries.n_active;

    // Step 1: Permute all active queries once into this shard's ascending-frequency bit order:
    let mut q_perm = vec![0u64; nq * w];
    let mut q_folds = Vec::with_capacity(nq);
    let mut q_ranks_flat: Vec<u32> = Vec::with_capacity(nq * 64);
    let mut q_rank_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(nq); // (start, active_start, end)

    for qi in 0..nq {
        let src = &queries.words[qi * w..(qi + 1) * w];
        let dst = &mut q_perm[qi * w..(qi + 1) * w];
        let r0 = q_ranks_flat.len();
        for wi in 0..w {
            let mut wd = src[wi];
            let base = wi * 64;
            while wd != 0 {
                let tz = wd.trailing_zeros() as usize;
                let rank = shard.orig_to_asc[base + tz];
                q_ranks_flat.push(rank);
                let r = rank as usize;
                dst[r >> 6] |= 1u64 << (r & 63);
                wd &= wd - 1;
            }
        }
        let r1 = q_ranks_flat.len();
        q_ranks_flat[r0..r1].sort_unstable();
        let active_rel = q_ranks_flat[r0..r1].partition_point(|&r| r < shard.first_active_rank);
        q_rank_spans.push((r0, r0 + active_rel, r1));
        q_folds.push(Fold128::from_words(dst, queries.pops[qi]));
    }

    // Step 2: Group active queries by touched `non_empty_bucket` `bi`:
    let num_buckets = shard.non_empty_buckets.len();
    // Each entry: `(qi, c_min, p_len)`
    let mut bucket_qs: Vec<Vec<(u32, u32, usize)>> = vec![Vec::new(); num_buckets];
    let mut any_bucket = false;

    for qi in 0..nq {
        let a = queries.pops[qi];
        let (b_min, b_max) = spec.popcount_window(a, shard.max_pop);
        if b_min > b_max {
            continue;
        }
        let (r0, r_act, _r1) = q_rank_spans[qi];
        let active_rel = r_act - r0;
        let start_bi = shard.non_empty_buckets.partition_point(|&b| b < b_min);
        for bi in start_bi..num_buckets {
            let b = shard.non_empty_buckets[bi];
            if b > b_max {
                break;
            }
            let c_min = spec.c_min(a, b);
            if c_min > a.min(b) {
                continue;
            }
            let p_len = (a - c_min + 1) as usize;
            if active_rel >= p_len {
                // None of the prefix bits exist in this shard -> guaranteed 0 matches!
                continue;
            }
            bucket_qs[bi].push((qi as u32, c_min, p_len));
            any_bucket = true;
        }
    }

    if !any_bucket {
        return Ok(res);
    }
    res.scanned = true;

    let mut file = File::open(&shard.path).map_err(|_| ERR_IO_ERROR)?;

    // For Sparse `post_dir`, load `rank_offsets` once (`(m + 1) * 8` bytes):
    let mut sparse_rank_offsets: Vec<u64> = Vec::new();
    let mut sparse_entries_base: u64 = 0;
    let mut sparse_entries_count: u64 = 0;
    if shard.post_dir_kind == POST_DIR_SPARSE {
        let ro_bytes = (m + 1) * 8;
        let mut raw_ro = vec![0u8; ro_bytes];
        read_exact_at_counted(&mut file, shard.off_post_dir, &mut raw_ro, &mut res.bytes_read)
            .map_err(|_| ERR_IO_ERROR)?;
        sparse_rank_offsets.reserve(m + 1);
        for i in 0..=m {
            sparse_rank_offsets.push(read_u64_le(&raw_ro, i * 8));
        }
        sparse_entries_base = shard.off_post_dir + (ro_bytes as u64);
        sparse_entries_count = shard
            .off_postings
            .saturating_sub(sparse_entries_base)
            / SPARSE_ENTRY_SIZE;
    }

    let mut excl_bits = std::mem::take(&mut res.excl_bits);
    let mut dir_row_buf: Vec<u8> = Vec::new();
    let mut post_buf: Vec<u8> = Vec::new();
    let mut meta_buf: Vec<u8> = Vec::new();
    let mut fp_raw_buf: Vec<u8> = Vec::new();
    let mut b_words_tmp = vec![0u64; w];
    let mut rank_reqs: Vec<(u32, u32, u32)> = Vec::new(); // (rank, qi, c_min)
    let mut unique_cells: Vec<(u32, u64, u64, u32, usize, usize)> = Vec::new(); // (rank, p0, p1, min_c, req_s, req_e)
    let mut cand_pairs: Vec<(u32, u32, u32)> = Vec::new(); // (iid, qi, c_min)
    let mut fp_survivors: Vec<(u32, u32, u32, u32)> = Vec::new(); // (iid, orig_id, qi, c_min)
    let mut fold_qs_tmp: Vec<BucketFoldQuery> = Vec::new();

    for bi in 0..num_buckets {
        if bucket_qs[bi].is_empty() {
            continue;
        }
        let b = shard.non_empty_buckets[bi];
        let b_start = shard.bucket_offsets[b as usize];
        let b_end = shard.bucket_offsets[b as usize + 1];
        let b_len = (b_end - b_start) as usize;

        // Collect all `(rank, qi, c_min)` prefix requests in this bucket:
        rank_reqs.clear();
        for &(qi, c_min, p_len) in &bucket_qs[bi] {
            let (r0, r_act, _r1) = q_rank_spans[qi as usize];
            for &rank in &q_ranks_flat[r_act..(r0 + p_len)] {
                rank_reqs.push((rank, qi, c_min));
            }
        }
        if rank_reqs.is_empty() {
            continue;
        }
        rank_reqs.sort_unstable_by_key(|&(rank, qi, _)| (rank, qi));

        // Group requests by distinct `rank`:
        let mut distinct_ranks: Vec<(u32, u32, usize, usize)> = Vec::new(); // (rank, min_c, s, e)
        {
            let mut i = 0usize;
            while i < rank_reqs.len() {
                let rank = rank_reqs[i].0;
                let mut min_c = rank_reqs[i].2;
                let s = i;
                i += 1;
                while i < rank_reqs.len() && rank_reqs[i].0 == rank {
                    if rank_reqs[i].2 < min_c {
                        min_c = rank_reqs[i].2;
                    }
                    i += 1;
                }
                distinct_ranks.push((rank, min_c, s, i));
            }
        }

        // Look up `(p0, p1)` for each distinct `rank` in bucket `bi`:
        unique_cells.clear();
        let mut est_postings = 0u64;

        if shard.post_dir_kind == POST_DIR_FLAT {
            let row_base_cell = (bi as u64) * (m as u64);
            let min_r = distinct_ranks[0].0 as usize;
            let max_r = distinct_ranks.last().unwrap().0 as usize;
            let span = max_r - min_r + 2; // covers `min_r ..= max_r + 1`
            if distinct_ranks.len() > 8 || span <= 512 {
                // One tight sequential `pread` covering ONLY `[min_r ..= max_r + 1]`!
                let row_bytes = span * 8;
                dir_row_buf.resize(row_bytes, 0u8);
                let off = shard.off_post_dir + (row_base_cell + min_r as u64) * 8;
                read_exact_at_counted(&mut file, off, &mut dir_row_buf, &mut res.bytes_read)
                    .map_err(|_| ERR_IO_ERROR)?;
                for &(rank, min_c, rs, re) in &distinct_ranks {
                    let rel = (rank as usize) - min_r;
                    let p0 = read_u64_le(&dir_row_buf, rel * 8);
                    let p1 = read_u64_le(&dir_row_buf, (rel + 1) * 8);
                    if p0 > p1 || p1 > shard.total_postings {
                        return Err(ERR_CORRUPT_SHARD);
                    }
                    if p1 > p0 {
                        est_postings += p1 - p0;
                        unique_cells.push((rank, p0, p1, min_c, rs, re));
                    }
                }
            } else {
                // Tiny widely scattered query set: read only 16-byte `(p0, p1)` pairs!
                let mut pair_buf = [0u8; 16];
                for &(rank, min_c, rs, re) in &distinct_ranks {
                    let off = shard.off_post_dir + (row_base_cell + rank as u64) * 8;
                    read_exact_at_counted(&mut file, off, &mut pair_buf, &mut res.bytes_read)
                        .map_err(|_| ERR_IO_ERROR)?;
                    let p0 = read_u64_le(&pair_buf, 0);
                    let p1 = read_u64_le(&pair_buf, 8);
                    if p0 > p1 || p1 > shard.total_postings {
                        return Err(ERR_CORRUPT_SHARD);
                    }
                    if p1 > p0 {
                        est_postings += p1 - p0;
                        unique_cells.push((rank, p0, p1, min_c, rs, re));
                    }
                }
            }
        } else {
            // POST_DIR_SPARSE:
            for &(rank, min_c, rs, re) in &distinct_ranks {
                let r = rank as usize;
                let e0 = sparse_rank_offsets[r];
                let e1 = sparse_rank_offsets[r + 1];
                if e0 > e1 || e1 > sparse_entries_count {
                    return Err(ERR_CORRUPT_SHARD);
                }
                let cnt = (e1 - e0) as usize;
                if cnt == 0 {
                    continue;
                }
                let byte_len = cnt
                    .checked_mul(SPARSE_ENTRY_SIZE as usize)
                    .ok_or(ERR_CORRUPT_SHARD)?;
                let off = sparse_entries_base
                    .checked_add(e0.checked_mul(SPARSE_ENTRY_SIZE).ok_or(ERR_CORRUPT_SHARD)?)
                    .ok_or(ERR_CORRUPT_SHARD)?;
                if off + (byte_len as u64) > shard.off_postings {
                    return Err(ERR_CORRUPT_SHARD);
                }
                dir_row_buf.resize(byte_len, 0u8);
                read_exact_at_counted(&mut file, off, &mut dir_row_buf, &mut res.bytes_read)
                    .map_err(|_| ERR_IO_ERROR)?;
                // Binary search `bi as u32`:
                let mut lo = 0usize;
                let mut hi = cnt;
                let target_bi = bi as u32;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let mb = read_u32_le(&dir_row_buf, mid * 16);
                    if mb < target_bi {
                        lo = mid + 1;
                    } else if mb > target_bi {
                        hi = mid;
                    } else {
                        let plen = read_u32_le(&dir_row_buf, mid * 16 + 4) as u64;
                        let p0 = read_u64_le(&dir_row_buf, mid * 16 + 8);
                        let p1 = p0.checked_add(plen).ok_or(ERR_CORRUPT_SHARD)?;
                        if p1 > shard.total_postings {
                            return Err(ERR_CORRUPT_SHARD);
                        }
                        if plen > 0 {
                            est_postings += plen;
                            unique_cells.push((rank, p0, p1, min_c, rs, re));
                        }
                        break;
                    }
                }
            }
        }

        if unique_cells.is_empty() {
            continue;
        }

        // Adaptive crossover: if bucket is tiny or estimated posting bytes exceed bucket meta bytes,
        // scan bucket `CompactMeta` sequentially in 1 pread (never worse than Compact mode!).
        if b_len <= 32 || est_postings.saturating_mul(POSTING_SIZE) > (b_len as u64) * COMPACT_META_SIZE {
            fold_qs_tmp.clear();
            for &(qi, c_min, _p_len) in &bucket_qs[bi] {
                let f = q_folds[qi as usize];
                fold_qs_tmp.push(BucketFoldQuery {
                    even: f.even,
                    odd: f.odd,
                    slack: f.slack,
                    c_min,
                    qi,
                });
            }
            scan_bucket_via_meta(
                &mut file,
                shard,
                b,
                b_start,
                b_end,
                &fold_qs_tmp,
                &q_perm,
                &queries.pops,
                use_simd,
                &mut excl_bits,
                &mut meta_buf,
                &mut fp_raw_buf,
                &mut b_words_tmp,
                &mut fp_survivors,
                &mut res,
            )?;
            continue;
        }

        // Sublinear Prefix-Posting Partial-Read Path:
        // Sort cells by ascending file offset `p0` for forward sequential disk reads:
        unique_cells.sort_unstable_by_key(|c| c.1);
        cand_pairs.clear();

        for &(_rank, p0, p1, min_c, rs, re) in &unique_cells {
            let mut cur_p = p0;
            while cur_p < p1 {
                let take = ((p1 - cur_p) as usize).min(POSTING_STREAM_BLOCK);
                let byte_len = take * (POSTING_SIZE as usize);
                post_buf.resize(byte_len, 0u8);
                let off = shard.off_postings + cur_p * POSTING_SIZE;
                read_exact_at_counted(&mut file, off, &mut post_buf, &mut res.bytes_read)
                    .map_err(|_| ERR_IO_ERROR)?;

                // Dispatch entries in this block to all queries requesting this rank:
                for &(_rk, qi, c_min) in &rank_reqs[rs..re] {
                    for k in 0..take {
                        let rem = read_u32_le(&post_buf, k * 8);
                        if rem < c_min {
                            break;
                        }
                        let iid = read_u32_le(&post_buf, k * 8 + 4);
                        if iid < b_start || iid >= b_end {
                            return Err(ERR_CORRUPT_SHARD);
                        }
                        cand_pairs.push((iid, qi, c_min));
                    }
                }

                // Because postings are sorted by `rem` DESCENDING, if the last entry in this block
                // is already `< min_c`, no later block in this cell can match ANY query!
                let last_rem = read_u32_le(&post_buf, (take - 1) * 8);
                if last_rem < min_c {
                    break;
                }
                cur_p += take as u64;
            }
        }

        if cand_pairs.is_empty() {
            continue;
        }

        // Deduplicate `(iid, qi)` pairs and sort ascending by `iid`:
        cand_pairs.sort_unstable_by_key(|&(iid, qi, _)| (iid, qi));
        cand_pairs.dedup_by_key(|x| (x.0, x.1));

        // Coalesced `pread` of `CompactMeta` ONLY for unique candidate `iid`s, then Fold128 screen:
        fp_survivors.clear();
        let total_cands = cand_pairs.len();
        let mut ci = 0usize;
        while ci < total_cands {
            let run_start_ci = ci;
            let first_iid = cand_pairs[ci].0;
            let mut last_iid = first_iid;
            ci += 1;
            while ci < total_cands {
                let next_iid = cand_pairs[ci].0;
                if next_iid <= last_iid.saturating_add(COALESCE_META_GAP) {
                    last_iid = next_iid;
                    ci += 1;
                } else {
                    break;
                }
            }
            let run_end_ci = ci;
            let span_mols = (last_iid - first_iid + 1) as u64;
            let read_bytes = (span_mols * COMPACT_META_SIZE) as usize;
            let meta_off = shard.off_meta + (first_iid as u64) * COMPACT_META_SIZE;
            meta_buf.resize(read_bytes, 0u8);
            read_exact_at_counted(&mut file, meta_off, &mut meta_buf, &mut res.bytes_read)
                .map_err(|_| ERR_IO_ERROR)?;

            let mut cached_iid = u32::MAX;
            let mut cached_meta = CompactMeta::default();
            for &(iid, qi, c_min) in &cand_pairs[run_start_ci..run_end_ci] {
                if iid != cached_iid {
                    let rel = ((iid - first_iid) as usize) * (COMPACT_META_SIZE as usize);
                    cached_meta = CompactMeta::from_bytes_le(&meta_buf, rel);
                    if cached_meta.orig_id >= shard.n_mols {
                        return Err(ERR_CORRUPT_SHARD);
                    }
                    cached_iid = iid;
                }
                if is_bit_set(&excl_bits, cached_meta.orig_id) {
                    res.skipped_already_excluded += 1;
                    continue;
                }
                if q_folds[qi as usize].upper_bound(&cached_meta.fold()) >= c_min {
                    fp_survivors.push((iid, cached_meta.orig_id, qi, c_min));
                }
            }
        }

        // Coalesced `pread` of `fps_perm` ONLY for Fold128 survivors + exact Hamming verify:
        verify_fp_survivors(
            &mut file,
            shard,
            &fp_survivors,
            b,
            &q_perm,
            &queries.pops,
            use_simd,
            &mut excl_bits,
            &mut fp_raw_buf,
            &mut b_words_tmp,
            &mut res,
        )?;
    }

    res.excl_bits = excl_bits;
    Ok(res)
}

impl ShardedTanimotoLibrary {
    /// Open and strictly validate an existing on-disk `ShardedTanimotoLibrary` directory.
    pub fn open(dir_path: &Path) -> Result<Self, i32> {
        let manifest = read_manifest_json(dir_path)?;
        let mut shards = Vec::with_capacity(manifest.shards.len());
        let mut running_offset = 0u64;
        let mut running_bytes = 0u64;

        for entry in &manifest.shards {
            if entry.global_offset != running_offset {
                return Err(ERR_CORRUPT_SHARD);
            }
            let shard_path = dir_path.join(&entry.file);
            let opened = open_and_validate_shard(shard_path, entry, &manifest)?;
            running_offset = running_offset
                .checked_add(opened.n_mols as u64)
                .ok_or(ERR_CORRUPT_SHARD)?;
            running_bytes = running_bytes
                .checked_add(opened.file_size)
                .ok_or(ERR_CORRUPT_SHARD)?;
            shards.push(opened);
        }

        if running_offset != manifest.total_mols || running_bytes != manifest.total_bytes {
            return Err(ERR_CORRUPT_SHARD);
        }

        let info = ShardLibraryInfo {
            total_mols: manifest.total_mols,
            num_shards: manifest.num_shards,
            total_bytes: manifest.total_bytes,
            shard_size: manifest.shard_size,
            n_bits: manifest.n_bits,
            radius: manifest.radius,
            mode: manifest.mode,
            _pad: 0,
        };

        Ok(Self { info, shards })
    }

    /// Query all shards against exclusion set `E`, writing the exact 1-bit-per-molecule
    /// exclusion bitset into `out_excluded_bits[..ceil(total_mols / 64)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn filter_bitset(
        &self,
        excl_fps: &[u64],
        n_excl: usize,
        tau: f64,
        num: u64,
        den: u64,
        use_rational: bool,
        strict: bool,
        out_excluded_bits: &mut [u64],
        backend: u32,
        threads: u32,
    ) -> ShardQueryStats {
        let mut stats = ShardQueryStats {
            total_mols: self.info.total_mols,
            ..Default::default()
        };
        let w = words_for_bits(self.info.n_bits);
        let Some(req_words) = bitset_words_u64(self.info.total_mols) else {
            stats.error_code = ERR_INVALID_INPUT;
            return stats;
        };
        if out_excluded_bits.len() < req_words
            || n_excl.checked_mul(w).map_or(true, |req| excl_fps.len() < req)
        {
            stats.error_code = ERR_INVALID_INPUT;
            return stats;
        }

        out_excluded_bits[..req_words].fill(0u64);

        if self.info.total_mols == 0 {
            return stats;
        }

        let raw_outcome = MatchSpec::classify(tau, num, den, use_rational, strict);
        let effective_outcome = if n_excl == 0 {
            MatchOutcome::NeverMatches
        } else {
            raw_outcome
        };

        let spec = match effective_outcome {
            MatchOutcome::NeverMatches => {
                stats.kept_mols = self.info.total_mols;
                return stats;
            }
            MatchOutcome::AlwaysMatches => {
                fill_bitset_ones(&mut out_excluded_bits[..req_words], self.info.total_mols);
                stats.excluded_mols = self.info.total_mols;
                stats.kept_mols = 0;
                return stats;
            }
            MatchOutcome::Active(sp) => sp,
        };

        let queries = ActiveQuerySet::from_raw(excl_fps, n_excl, self.info.n_bits);
        if queries.n_active == 0 {
            stats.kept_mols = self.info.total_mols;
            return stats;
        }

        let eff_backend = resolve_backend(backend);
        let use_simd = eff_backend == BACKEND_OPT;
        let eff_threads = effective_threads(resolve_threads(threads, eff_backend));
        let n_shards = self.shards.len();

        let eval_shard = |shard: &OpenedShard| -> Result<PerShardResult, i32> {
            if eff_backend == BACKEND_NAIVE {
                query_shard_naive(shard, &queries, spec)
            } else if shard.mode == SHARD_MODE_FULL {
                query_shard_full(shard, &queries, spec, use_simd)
            } else {
                query_shard_compact(shard, &queries, spec, use_simd)
            }
        };

        if eff_threads <= 1 || n_shards <= 1 {
            for shard in &self.shards {
                match eval_shard(shard) {
                    Ok(r) => {
                        merge_shard_bitset_into_global(
                            &mut out_excluded_bits[..req_words],
                            shard.global_offset,
                            &r.excl_bits,
                            shard.n_mols as u64,
                        );
                        stats.excluded_mols += r.excluded_mols;
                        stats.bytes_read += r.bytes_read;
                        stats.candidates_verified += r.candidates_verified;
                        stats.skipped_already_excluded += r.skipped_already_excluded;
                        if r.scanned {
                            stats.shards_scanned += 1;
                        }
                    }
                    Err(code) => {
                        stats.error_code = code;
                        return stats;
                    }
                }
            }
        } else {
            // Process shards in bounded parallel waves (`wave_size = eff_threads * 2`) so even
            // 1,000 shards (1B molecules) hold only ~2–4 MB of temporary per-shard bitsets!
            let wave_size = (eff_threads * 2).min(n_shards).max(1);
            let mut wave_start = 0usize;
            while wave_start < n_shards {
                let wave_end = (wave_start + wave_size).min(n_shards);
                let wave_len = wave_end - wave_start;
                let wave_results: Vec<Mutex<Option<Result<PerShardResult, i32>>>> =
                    (0..wave_len).map(|_| Mutex::new(None)).collect();

                let res_ref = &wave_results;
                let next_idx = AtomicUsize::new(0);
                let shards_slice = &self.shards[wave_start..wave_end];

                parallel_run(eff_threads.min(wave_len), |_tid, _nt| loop {
                    let wi = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                    if wi >= wave_len {
                        break;
                    }
                    let out_r = eval_shard(&shards_slice[wi]);
                    let mut g = res_ref[wi].lock().unwrap_or_else(|e| e.into_inner());
                    *g = Some(out_r);
                });

                // Sequential merge into `out_excluded_bits` (100% data-race free even on
                // non-64-aligned shard boundaries!):
                for (wi, mu) in wave_results.into_iter().enumerate() {
                    let shard = &shards_slice[wi];
                    let item = mu
                        .into_inner()
                        .unwrap_or_else(|e| e.into_inner())
                        .unwrap_or(Err(ERR_IO_ERROR));
                    match item {
                        Ok(r) => {
                            merge_shard_bitset_into_global(
                                &mut out_excluded_bits[..req_words],
                                shard.global_offset,
                                &r.excl_bits,
                                shard.n_mols as u64,
                            );
                            stats.excluded_mols += r.excluded_mols;
                            stats.bytes_read += r.bytes_read;
                            stats.candidates_verified += r.candidates_verified;
                            stats.skipped_already_excluded += r.skipped_already_excluded;
                            if r.scanned {
                                stats.shards_scanned += 1;
                            }
                        }
                        Err(code) => {
                            stats.error_code = code;
                            return stats;
                        }
                    }
                }

                wave_start = wave_end;
            }
        }

        stats.kept_mols = self.info.total_mols.saturating_sub(stats.excluded_mols);
        stats
    }
}

// ============================================================================
// Fast Single-Pass Sequential Emission From Excluded Bitset
// ============================================================================

/// Copy every surviving (non-excluded) line from `input_path` to `output_path` in a single
/// sequential buffered pass with contiguous-run coalescing. Returns exact `kept_lines: u64`.
pub fn apply_excluded_bitset_to_smiles_file(
    input_path: &Path,
    output_path: Option<&Path>,
    excluded_bits: &[u64],
    n_mols: u64,
    has_header: bool,
) -> Result<u64, i32> {
    let Some(req_words) = bitset_words_u64(n_mols) else {
        return Err(ERR_INVALID_INPUT);
    };
    if excluded_bits.len() < req_words {
        return Err(ERR_INVALID_INPUT);
    }
    if let Some(out_p) = output_path {
        if same_path_guard(input_path, out_p) {
            return Err(ERR_INVALID_INPUT);
        }
    }

    let in_file = File::open(input_path).map_err(|_| ERR_IO_ERROR)?;
    let mut out_writer: Option<BufWriter<File>> = match output_path {
        Some(p) => {
            let f = File::create(p).map_err(|_| ERR_IO_ERROR)?;
            Some(BufWriter::with_capacity(WRITE_BUF_BYTES, f))
        }
        None => None,
    };

    let mut reader = LineChunkReader::new(in_file, 4 * 1024 * 1024);
    if has_header {
        match reader.read_header_line().map_err(|_| ERR_IO_ERROR)? {
            Some(hdr) => {
                if let Some(wr) = out_writer.as_mut() {
                    wr.write_all(&hdr).map_err(|_| ERR_IO_ERROR)?;
                }
            }
            None => {
                if let Some(wr) = out_writer.as_mut() {
                    wr.flush().map_err(|_| ERR_IO_ERROR)?;
                }
                return Ok(0);
            }
        }
    }

    let mut line_ranges: Vec<(usize, usize)> = Vec::with_capacity(65_536);
    let mut line_idx: u64 = 0;
    let mut kept_lines: u64 = 0;

    loop {
        let valid_bytes = reader
            .fill_next_chunk(&mut line_ranges)
            .map_err(|_| ERR_IO_ERROR)?;
        if valid_bytes == 0 {
            break;
        }
        let chunk = reader.current_chunk();
        let mut run_start = 0usize;
        let mut run_end = 0usize;

        for &(ls, le) in &line_ranges {
            let excluded = if line_idx < n_mols {
                let w_idx = (line_idx >> 6) as usize;
                let bit = (line_idx & 63) as u32;
                ((excluded_bits[w_idx] >> bit) & 1) != 0
            } else {
                false
            };
            line_idx += 1;

            if !excluded {
                kept_lines += 1;
                if out_writer.is_some() {
                    if run_start == run_end {
                        run_start = ls;
                        run_end = le;
                    } else if ls == run_end {
                        run_end = le;
                    } else {
                        out_writer
                            .as_mut()
                            .unwrap()
                            .write_all(&chunk[run_start..run_end])
                            .map_err(|_| ERR_IO_ERROR)?;
                        run_start = ls;
                        run_end = le;
                    }
                }
            } else if run_start < run_end {
                if let Some(wr) = out_writer.as_mut() {
                    wr.write_all(&chunk[run_start..run_end])
                        .map_err(|_| ERR_IO_ERROR)?;
                }
                run_start = 0;
                run_end = 0;
            }
        }

        if run_start < run_end {
            if let Some(wr) = out_writer.as_mut() {
                wr.write_all(&chunk[run_start..run_end])
                    .map_err(|_| ERR_IO_ERROR)?;
            }
        }
    }

    if let Some(wr) = out_writer.as_mut() {
        wr.flush().map_err(|_| ERR_IO_ERROR)?;
    }
    Ok(kept_lines)
}

// ============================================================================
// C-ABI Exports (Zero-Copy `ctypes` Interface, Strictly NULL-Safe & 64-Bit)
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn scale_filter_smiles_file_c(
    input_path: *const u8,
    input_path_len: usize,
    output_path: *const u8,
    output_path_len: usize,
    excl_fps: *const u64,
    n_excl: u32,
    radius: u32,
    n_bits: u32,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    strict: u32,
    smiles_col: u32,
    delimiter: i32,
    has_header: u32,
    on_invalid: u32,
    chunk_bytes: usize,
    backend: u32,
    threads: u32,
    fallback_cb: Option<FallbackFpCallback>,
    user_data: *mut c_void,
    out_stats: *mut ScaleFilterStats,
) -> i32 {
    let write_err = |code: i32| -> i32 {
        if !out_stats.is_null() {
            *out_stats = ScaleFilterStats {
                error_code: code,
                ..Default::default()
            };
        }
        code
    };

    let in_path = match path_from_raw(input_path, input_path_len) {
        Ok(Some(p)) => p,
        Ok(None) => return write_err(ERR_INVALID_INPUT),
        Err(c) => return write_err(c),
    };
    let out_path = match path_from_raw(output_path, output_path_len) {
        Ok(p) => p,
        Err(c) => return write_err(c),
    };
    let delim = match parse_delimiter(delimiter) {
        Ok(d) => d,
        Err(c) => return write_err(c),
    };
    if n_bits == 0 || on_invalid > ON_INVALID_SKIP {
        return write_err(ERR_INVALID_INPUT);
    }
    let w = words_for_bits(n_bits);
    let n_excl_usize = n_excl as usize;
    let Some(excl_len) = n_excl_usize.checked_mul(w) else {
        return write_err(ERR_INVALID_INPUT);
    };
    if excl_len > 0 && excl_fps.is_null() {
        return write_err(ERR_INVALID_INPUT);
    }
    let excl_slice = if excl_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(excl_fps, excl_len)
    };

    let stats = scale_filter_smiles_file(
        &in_path,
        out_path.as_deref(),
        excl_slice,
        n_excl_usize,
        radius,
        n_bits,
        tau,
        num,
        den,
        use_rational != 0,
        strict != 0,
        smiles_col as usize,
        delim,
        has_header != 0,
        on_invalid,
        chunk_bytes,
        backend,
        threads,
        fallback_cb,
        user_data,
    );
    if !out_stats.is_null() {
        *out_stats = stats;
    }
    stats.error_code
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn scale_filter_smiles_batch_c(
    data: *const u8,
    data_len: usize,
    n_mols: u32,
    excl_idx: *const TanimotoIndex,
    radius: u32,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    strict: u32,
    on_invalid: u32,
    backend: u32,
    threads: u32,
    fallback_cb: Option<FallbackFpCallback>,
    user_data: *mut c_void,
    out_keep: *mut u8,
    out_stats: *mut ScaleFilterStats,
) -> i32 {
    let write_err = |code: i32| -> i32 {
        if !out_stats.is_null() {
            *out_stats = ScaleFilterStats {
                error_code: code,
                ..Default::default()
            };
        }
        code
    };

    if excl_idx.is_null() || on_invalid > ON_INVALID_SKIP {
        return write_err(ERR_INVALID_INPUT);
    }
    let n = n_mols as usize;
    if n == 0 {
        if !out_stats.is_null() {
            *out_stats = ScaleFilterStats::default();
        }
        return ERR_OK;
    }
    if out_keep.is_null() || (data_len > 0 && data.is_null()) {
        return write_err(ERR_INVALID_INPUT);
    }
    let idx_ref = &*excl_idx;
    let buf = if data_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, data_len)
    };
    let keep_sl = slice::from_raw_parts_mut(out_keep, n);

    let stats = scale_filter_smiles_batch(
        buf,
        n,
        idx_ref,
        radius,
        tau,
        num,
        den,
        use_rational != 0,
        strict != 0,
        on_invalid,
        backend,
        threads,
        fallback_cb,
        user_data,
        keep_sl,
    );
    if !out_stats.is_null() {
        *out_stats = stats;
    }
    stats.error_code
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shard_library_build_from_smiles_file_c(
    input_path: *const u8,
    input_path_len: usize,
    dir_path: *const u8,
    dir_path_len: usize,
    shard_size: u64,
    mode: u32,
    radius: u32,
    n_bits: u32,
    smiles_col: u32,
    delimiter: i32,
    has_header: u32,
    on_invalid: u32,
    backend: u32,
    threads: u32,
    fallback_cb: Option<FallbackFpCallback>,
    user_data: *mut c_void,
    out_stats: *mut ShardBuildStats,
) -> i32 {
    let write_err = |code: i32| -> i32 {
        if !out_stats.is_null() {
            *out_stats = ShardBuildStats {
                error_code: code,
                ..Default::default()
            };
        }
        code
    };

    let in_path = match path_from_raw(input_path, input_path_len) {
        Ok(Some(p)) => p,
        Ok(None) => return write_err(ERR_INVALID_INPUT),
        Err(c) => return write_err(c),
    };
    let out_dir = match path_from_raw(dir_path, dir_path_len) {
        Ok(Some(p)) => p,
        Ok(None) => return write_err(ERR_INVALID_INPUT),
        Err(c) => return write_err(c),
    };
    let delim = match parse_delimiter(delimiter) {
        Ok(d) => d,
        Err(c) => return write_err(c),
    };

    let stats = shard_library_build_from_smiles_file(
        &in_path,
        &out_dir,
        shard_size,
        mode,
        radius,
        n_bits,
        smiles_col as usize,
        delim,
        has_header != 0,
        on_invalid,
        backend,
        threads,
        fallback_cb,
        user_data,
    );
    if !out_stats.is_null() {
        *out_stats = stats;
    }
    stats.error_code
}

#[no_mangle]
pub unsafe extern "C" fn shard_library_open_c(
    dir_path: *const u8,
    dir_path_len: usize,
    out_info: *mut ShardLibraryInfo,
) -> *mut ShardedTanimotoLibrary {
    let dir = match path_from_raw(dir_path, dir_path_len) {
        Ok(Some(p)) => p,
        _ => {
            if !out_info.is_null() {
                *out_info = ShardLibraryInfo::default();
            }
            return ptr::null_mut();
        }
    };
    match ShardedTanimotoLibrary::open(&dir) {
        Ok(lib) => {
            if !out_info.is_null() {
                *out_info = lib.info;
            }
            Box::into_raw(Box::new(lib))
        }
        Err(_) => {
            if !out_info.is_null() {
                *out_info = ShardLibraryInfo::default();
            }
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn shard_library_free_c(ptr: *mut ShardedTanimotoLibrary) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shard_library_filter_bitset_c(
    lib_ptr: *const ShardedTanimotoLibrary,
    excl_fps: *const u64,
    n_excl: u32,
    tau: f64,
    num: u64,
    den: u64,
    use_rational: u32,
    strict: u32,
    out_excluded_bits: *mut u64,
    out_bits_len: usize,
    backend: u32,
    threads: u32,
    out_stats: *mut ShardQueryStats,
) -> i32 {
    let write_err = |code: i32| -> i32 {
        if !out_stats.is_null() {
            *out_stats = ShardQueryStats {
                error_code: code,
                ..Default::default()
            };
        }
        code
    };

    if lib_ptr.is_null() {
        return write_err(ERR_INVALID_INPUT);
    }
    let lib = &*lib_ptr;
    let w = words_for_bits(lib.info.n_bits);
    let n_excl_usize = n_excl as usize;
    let Some(excl_len) = n_excl_usize.checked_mul(w) else {
        return write_err(ERR_INVALID_INPUT);
    };
    if excl_len > 0 && excl_fps.is_null() {
        return write_err(ERR_INVALID_INPUT);
    }
    let Some(req_words) = bitset_words_u64(lib.info.total_mols) else {
        return write_err(ERR_INVALID_INPUT);
    };
    if req_words > 0 && (out_excluded_bits.is_null() || out_bits_len < req_words) {
        return write_err(ERR_INVALID_INPUT);
    }

    let excl_sl = if excl_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(excl_fps, excl_len)
    };
    let out_sl = if req_words == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(out_excluded_bits, out_bits_len)
    };

    let stats = lib.filter_bitset(
        excl_sl,
        n_excl_usize,
        tau,
        num,
        den,
        use_rational != 0,
        strict != 0,
        out_sl,
        backend,
        threads,
    );
    if !out_stats.is_null() {
        *out_stats = stats;
    }
    stats.error_code
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn apply_excluded_bitset_to_smiles_file_c(
    input_path: *const u8,
    input_path_len: usize,
    output_path: *const u8,
    output_path_len: usize,
    excluded_bits: *const u64,
    n_mols: u64,
    has_header: u32,
    out_kept_lines: *mut u64,
) -> i32 {
    let in_path = match path_from_raw(input_path, input_path_len) {
        Ok(Some(p)) => p,
        Ok(None) => return ERR_INVALID_INPUT,
        Err(c) => return c,
    };
    let out_path = match path_from_raw(output_path, output_path_len) {
        Ok(p) => p,
        Err(c) => return c,
    };
    let Some(req_words) = bitset_words_u64(n_mols) else {
        return ERR_INVALID_INPUT;
    };
    if req_words > 0 && excluded_bits.is_null() {
        return ERR_INVALID_INPUT;
    }
    let bits_sl = if req_words == 0 {
        &[]
    } else {
        slice::from_raw_parts(excluded_bits, req_words)
    };

    match apply_excluded_bitset_to_smiles_file(
        &in_path,
        out_path.as_deref(),
        bits_sl,
        n_mols,
        has_header != 0,
    ) {
        Ok(kept) => {
            if !out_kept_lines.is_null() {
                *out_kept_lines = kept;
            }
            ERR_OK
        }
        Err(code) => code,
    }
}

// ============================================================================
// Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            let id = TEST_TMP_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("amces_scale_test_{}_{}_{}", tag, pid, id));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn diverse_smiles_pool() -> Vec<&'static str> {
        vec![
            "C",
            "CC",
            "CCC",
            "CCCC",
            "CCO",
            "CCCO",
            "CC(=O)O",
            "CC(=O)OC",
            "c1ccccc1",
            "Cc1ccccc1",
            "CCc1ccccc1",
            "c1ccc(O)cc1",
            "c1ccc(N)cc1",
            "c1ccc(Cl)cc1",
            "c1ccc(F)cc1",
            "c1ccc(Br)cc1",
            "CC(=O)Oc1ccccc1C(=O)O",
            "CC(=O)Nc1ccc(O)cc1",
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
            "CC(C)NCC(O)COc1cccc2ccccc12",
            "c1ccc2ccccc2c1",
            "c1ccc2[nH]ccc2c1",
            "c1ccncc1",
            "c1cncnc1",
            "c1ccoc1",
            "c1ccsc1",
            "C1CCCCC1",
            "C1CCNCC1",
            "C1COCCN1",
            "CC(C)(C)c1ccc(O)cc1",
            "O=C(O)c1ccccc1O",
            "O=C(O)c1ccc(O)cc1",
            "CCOC(=O)c1ccc(N)cc1",
            "CN(C)c1ccc(C=O)cc1",
            "CC(C)c1ccc(C)cc1",
            "Clc1ccc(Cl)cc1",
            "Fc1ccc(F)cc1",
            "COc1ccccc1OC",
            "CC(=O)c1ccccc1",
            "O=Cc1ccccc1",
            "NC(=O)c1ccccc1",
            "CS(=O)(=O)c1ccccc1",
            "CC1=CC(=O)CC(C)(C)C1",
            "CC1(C)CCC(C)(C)c2cc(C(=O)O)ccc21",
            "CCN(CC)CCOC(=O)c1ccc(N)cc1",
            "CCc1nc2sc(C(C)C)nn2c1S(=O)(=O)NCc1cccs1",
            "Cc1nc(N2CCOCC2)ccc1Nc1cc(-c2ccccc2)nc2ncnn12",
            "CCO.[Na+].[Cl-]",
        ]
    }

    fn compute_fps_for_smiles(smiles: &[&str], radius: u32, n_bits: u32) -> Vec<u64> {
        let w = words_for_bits(n_bits);
        let mut out = vec![0u64; smiles.len() * w];
        let mut smi_sc = SmilesScratch::new();
        let mut mol = ParsedMol::new();
        let mut m_sc = MorganScratch::new();
        for (i, s) in smiles.iter().enumerate() {
            let st = parse_smiles_into(s.as_bytes(), &mut mol, &mut smi_sc);
            assert_eq!(st, ParseStatus::Ok, "expected Ok for {s}");
            morgan_fp_into(
                &mol,
                radius,
                n_bits,
                &mut out[i * w..(i + 1) * w],
                &mut m_sc,
                BACKEND_OPT,
            );
        }
        out
    }

    extern "C" fn test_fallback_cb(
        user_data: *mut c_void,
        smiles_ptr: *const u8,
        smiles_len: usize,
        _radius: u32,
        n_bits: u32,
        out_fp: *mut u64,
    ) -> i32 {
        let smi = unsafe { slice::from_raw_parts(smiles_ptr, smiles_len) };
        let w = words_for_bits(n_bits);
        let fp = unsafe { slice::from_raw_parts_mut(out_fp, w) };
        if !user_data.is_null() {
            let mode = unsafe { *(user_data as *const i32) };
            if mode == -99 {
                return -1; // simulate callback fatal error
            }
        }
        // Treat `c1ccc1` as invalid (matching RDKit) and `CN(=O)=O` / `*C` as valid with deterministic bits
        if smi == b"c1ccc1" {
            return 1;
        }
        if smi == b"CN(=O)=O" {
            // Deterministic bit pattern that matches a specific test ref FP when set
            if w > 0 {
                fp[0] = 0x0000_0000_0000_00FF;
            }
            return 0;
        }
        if smi == b"*C" {
            if w > 0 {
                fp[0] = 0x0000_0000_0000_F000;
            }
            return 0;
        }
        1
    }

    #[test]
    fn test_streaming_chunk_boundaries_crlf_tsv_csv_header() {
        let tmp = TempDirGuard::new("stream_chunks");
        let pool = diverse_smiles_pool();
        let excl = vec![pool[16], pool[17], pool[19], pool[20]];
        let excl_fps = compute_fps_for_smiles(&excl, 2, 2048);

        // Build CRLF CSV with header, quoted SMILES in col 1, and NO trailing newline on last line:
        let in_path = tmp.path.join("lib.csv");
        let mut content = String::from("id,smiles,tag\r\n");
        for i in 0..300 {
            let s = pool[i % pool.len()];
            if i % 3 == 0 {
                content.push_str(&format!("mol_{i},\"{s}\",tag_{i}"));
            } else {
                content.push_str(&format!("mol_{i}, {s} ,tag_{i}"));
            }
            if i + 1 < 300 {
                content.push_str("\r\n");
            }
        }
        fs::write(&in_path, content.as_bytes()).unwrap();

        let ref_out = tmp.path.join("ref_naive.csv");
        let st_naive = scale_filter_smiles_file(
            &in_path,
            Some(&ref_out),
            &excl_fps,
            excl.len(),
            2,
            2048,
            0.70,
            0,
            1,
            false,
            false,
            1,
            Some(b','),
            true,
            ON_INVALID_ERROR,
            DEFAULT_CHUNK_BYTES,
            BACKEND_NAIVE,
            1,
            None,
            ptr::null_mut(),
        );
        assert_eq!(st_naive.error_code, ERR_OK);
        assert_eq!(st_naive.total_lines, 300);
        assert_eq!(st_naive.kept_lines + st_naive.excluded_lines, 300);
        assert!(st_naive.excluded_lines > 0 && st_naive.kept_lines > 0);
        let ref_bytes = fs::read(&ref_out).unwrap();
        assert!(ref_bytes.starts_with(b"id,smiles,tag\r\n"));

        // Test extreme small chunk sizes (17, 31, 64, 512 bytes) + algo / opt 1T / opt 4T + dry run:
        for &(chunk_sz, backend, threads) in &[
            (17usize, BACKEND_ALGO, 1u32),
            (31, BACKEND_OPT, 1),
            (64, BACKEND_OPT, 4),
            (512, BACKEND_OPT, 4),
            (DEFAULT_CHUNK_BYTES, BACKEND_OPT, 4),
        ] {
            let out_p = tmp.path.join(format!("out_{chunk_sz}_{backend}_{threads}.csv"));
            let st = scale_filter_smiles_file(
                &in_path,
                Some(&out_p),
                &excl_fps,
                excl.len(),
                2,
                2048,
                0.70,
                0,
                1,
                false,
                false,
                1,
                Some(b','),
                true,
                ON_INVALID_ERROR,
                chunk_sz,
                backend,
                threads,
                None,
                ptr::null_mut(),
            );
            assert_eq!(st.error_code, ERR_OK);
            assert_eq!(st.total_lines, st_naive.total_lines);
            assert_eq!(st.kept_lines, st_naive.kept_lines);
            assert_eq!(st.excluded_lines, st_naive.excluded_lines);
            assert_eq!(
                st.pruned_atom_count + st.pruned_r0 + st.pruned_r1 + st.pruned_index,
                st.kept_lines
            );
            assert!(
                st.pruned_atom_count + st.pruned_r0 + st.pruned_r1 > 0,
                "expected progressive early abort to prune lines"
            );
            assert_eq!(fs::read(&out_p).unwrap(), ref_bytes);
        }

        // Count-only dry run (`output_path = None`):
        let st_dry = scale_filter_smiles_file(
            &in_path,
            None,
            &excl_fps,
            excl.len(),
            2,
            2048,
            0.70,
            0,
            1,
            false,
            false,
            1,
            Some(b','),
            true,
            ON_INVALID_ERROR,
            128,
            BACKEND_OPT,
            4,
            None,
            ptr::null_mut(),
        );
        assert_eq!(st_dry.error_code, ERR_OK);
        assert_eq!(st_dry.kept_lines, st_naive.kept_lines);
        assert_eq!(st_dry.excluded_lines, st_naive.excluded_lines);
    }

    #[test]
    fn test_streaming_progressive_early_abort_and_edge_cases() {
        let tmp = TempDirGuard::new("stream_edges");
        let pool = diverse_smiles_pool();
        let in_path = tmp.path.join("lib.smi");
        let mut smi_text = String::new();
        for (i, &s) in pool.iter().enumerate() {
            smi_text.push_str(&format!("{s}\tMOL_{i}\n"));
        }
        fs::write(&in_path, smi_text.as_bytes()).unwrap();

        let excl = vec![pool[16], pool[20], pool[47]];
        let excl_fps = compute_fps_for_smiles(&excl, 2, 2048);

        // Sweep float & rational thresholds (including edge thresholds <=0, 0 strict, 1.0, >1):
        let float_cases = [
            (-0.5, false),
            (0.0, false),
            (0.0, true),
            (0.25, false),
            (0.50, true),
            (0.70, false),
            (0.85, false),
            (1.0, false),
            (1.0, true),
            (1.5, false),
        ];
        for &(tau, strict) in &float_cases {
            let out_naive = tmp.path.join("n.smi");
            let out_algo = tmp.path.join("a.smi");
            let out_opt = tmp.path.join("o.smi");
            let sn = scale_filter_smiles_file(
                &in_path,
                Some(&out_naive),
                &excl_fps,
                excl.len(),
                2,
                2048,
                tau,
                0,
                1,
                false,
                strict,
                0,
                None,
                false,
                ON_INVALID_ERROR,
                256,
                BACKEND_NAIVE,
                1,
                None,
                ptr::null_mut(),
            );
            let sa = scale_filter_smiles_file(
                &in_path,
                Some(&out_algo),
                &excl_fps,
                excl.len(),
                2,
                2048,
                tau,
                0,
                1,
                false,
                strict,
                0,
                None,
                false,
                ON_INVALID_ERROR,
                256,
                BACKEND_ALGO,
                1,
                None,
                ptr::null_mut(),
            );
            let so = scale_filter_smiles_file(
                &in_path,
                Some(&out_opt),
                &excl_fps,
                excl.len(),
                2,
                2048,
                tau,
                0,
                1,
                false,
                strict,
                0,
                None,
                false,
                ON_INVALID_ERROR,
                256,
                BACKEND_OPT,
                4,
                None,
                ptr::null_mut(),
            );
            assert_eq!(sn.error_code, ERR_OK);
            assert_eq!(sa.error_code, ERR_OK);
            assert_eq!(so.error_code, ERR_OK);
            assert_eq!(sn.kept_lines, sa.kept_lines, "tau={tau}, strict={strict}");
            assert_eq!(sn.kept_lines, so.kept_lines, "tau={tau}, strict={strict}");
            assert_eq!(fs::read(&out_naive).unwrap(), fs::read(&out_algo).unwrap());
            assert_eq!(fs::read(&out_naive).unwrap(), fs::read(&out_opt).unwrap());
        }

        // Exact rational cases (including 0/1, 1/2, 7/10, 1/1, 2/1, 1/0):
        for &(p, q, strict) in &[
            (0u64, 1u64, false),
            (0, 1, true),
            (1, 2, false),
            (7, 10, true),
            (1, 1, false),
            (1, 1, true),
            (2, 1, false),
            (1, 0, false),
        ] {
            let out_n = tmp.path.join("rn.smi");
            let out_o = tmp.path.join("ro.smi");
            let sn = scale_filter_smiles_file(
                &in_path,
                Some(&out_n),
                &excl_fps,
                excl.len(),
                2,
                2048,
                0.0,
                p,
                q,
                true,
                strict,
                0,
                None,
                false,
                ON_INVALID_ERROR,
                256,
                BACKEND_NAIVE,
                1,
                None,
                ptr::null_mut(),
            );
            let so = scale_filter_smiles_file(
                &in_path,
                Some(&out_o),
                &excl_fps,
                excl.len(),
                2,
                2048,
                0.0,
                p,
                q,
                true,
                strict,
                0,
                None,
                false,
                ON_INVALID_ERROR,
                256,
                BACKEND_OPT,
                4,
                None,
                ptr::null_mut(),
            );
            assert_eq!(sn.error_code, ERR_OK);
            assert_eq!(so.error_code, ERR_OK);
            assert_eq!(fs::read(&out_n).unwrap(), fs::read(&out_o).unwrap());
        }

        // Test `on_invalid` (Error, Keep, Skip) + direct syntax invalid (`C1CC`) +
        // chemically invalid tiny SMILES (`c1cccc1`, `C(C)(C)(C)(C)C`, `c1ccc1`) + fallback hits/keeps:
        let tricky_path = tmp.path.join("tricky.smi");
        fs::write(
            &tricky_path,
            b"CCO mol0\nC1CC bad_syn\nc1cccc1 bad_tiny\nCN(=O)=O fb_hit\n*C fb_keep\nc1ccc1 fb_bad\nC(C)(C)(C)(C)C bad_val\nc1ccccc1 mol6\n",
        )
        .unwrap();

        // Include a ref FP matching `CN(=O)=O`'s callback pattern (0xFF) plus large mol (high min_atoms!):
        let w = words_for_bits(2048);
        let mut tricky_excl = compute_fps_for_smiles(&[pool[20]], 2, 2048);
        let mut nitro_ref = vec![0u64; w];
        nitro_ref[0] = 0x0000_0000_0000_00FF;
        tricky_excl.extend_from_slice(&nitro_ref);

        // on_invalid = Error must catch invalid lines (never masked by `min_atoms`!)
        let st_err = scale_filter_smiles_file(
            &tricky_path,
            None,
            &tricky_excl,
            2,
            2,
            2048,
            0.85,
            0,
            1,
            false,
            false,
            0,
            None,
            false,
            ON_INVALID_ERROR,
            32,
            BACKEND_OPT,
            2,
            Some(test_fallback_cb),
            ptr::null_mut(),
        );
        assert_eq!(st_err.error_code, ERR_INVALID_SMILES);

        // on_invalid = Keep: keeps all non-matching + all 4 invalid lines; excludes only `fb_hit`!
        let out_keep = tmp.path.join("tricky_keep.smi");
        let st_keep = scale_filter_smiles_file(
            &tricky_path,
            Some(&out_keep),
            &tricky_excl,
            2,
            2,
            2048,
            0.85,
            0,
            1,
            false,
            false,
            0,
            None,
            false,
            ON_INVALID_KEEP,
            32,
            BACKEND_OPT,
            2,
            Some(test_fallback_cb),
            ptr::null_mut(),
        );
        assert_eq!(st_keep.error_code, ERR_OK);
        assert_eq!(st_keep.total_lines, 8);
        assert_eq!(st_keep.excluded_lines, 1);
        assert_eq!(st_keep.invalid_lines, 4);
        assert_eq!(st_keep.kept_lines, 7);
        assert_eq!(st_keep.rdkit_fallbacks, 5); // c1cccc1, CN(=O)=O, *C, c1ccc1, C(C)(C)(C)(C)C
        assert_eq!(
            fs::read_to_string(&out_keep).unwrap(),
            "CCO mol0\nC1CC bad_syn\nc1cccc1 bad_tiny\n*C fb_keep\nc1ccc1 fb_bad\nC(C)(C)(C)(C)C bad_val\nc1ccccc1 mol6\n"
        );

        // on_invalid = Skip: keeps ONLY `mol0`, `fb_keep`, `mol6` in exact original order!
        let out_skip = tmp.path.join("tricky_skip.smi");
        let st_skip = scale_filter_smiles_file(
            &tricky_path,
            Some(&out_skip),
            &tricky_excl,
            2,
            2,
            2048,
            0.85,
            0,
            1,
            false,
            false,
            0,
            None,
            false,
            ON_INVALID_SKIP,
            32,
            BACKEND_OPT,
            2,
            Some(test_fallback_cb),
            ptr::null_mut(),
        );
        assert_eq!(st_skip.error_code, ERR_OK);
        assert_eq!(st_skip.total_lines, 8);
        assert_eq!(st_skip.excluded_lines, 1);
        assert_eq!(st_skip.invalid_lines, 4);
        assert_eq!(st_skip.kept_lines, 3);
        assert_eq!(
            fs::read_to_string(&out_skip).unwrap(),
            "CCO mol0\n*C fb_keep\nc1ccccc1 mol6\n"
        );

        // Callback fatal error propagation:
        let mut fail_flag: i32 = -99;
        let st_cb_err = scale_filter_smiles_file(
            &tricky_path,
            None,
            &tricky_excl,
            2,
            2,
            2048,
            0.85,
            0,
            1,
            false,
            false,
            0,
            None,
            false,
            ON_INVALID_KEEP,
            64,
            BACKEND_OPT,
            2,
            Some(test_fallback_cb),
            (&mut fail_flag as *mut i32) as *mut c_void,
        );
        assert_eq!(st_cb_err.error_code, ERR_CALLBACK_ERROR);
    }

    #[test]
    fn test_scale_filter_smiles_batch_equivalence() {
        let pool = diverse_smiles_pool();
        let excl = vec![pool[8], pool[16], pool[20]];
        let excl_fps = compute_fps_for_smiles(&excl, 2, 2048);
        let idx = TanimotoIndex::build(&excl_fps, excl.len(), 2048);

        let mut batch_list: Vec<&str> = Vec::with_capacity(200);
        for i in 0..200 {
            batch_list.push(pool[i % pool.len()]);
        }
        let joined = batch_list.join("\n");
        let mut keep_naive = vec![0u8; batch_list.len()];
        let mut keep_algo = vec![0u8; batch_list.len()];
        let mut keep_opt = vec![0u8; batch_list.len()];

        let sn = scale_filter_smiles_batch(
            joined.as_bytes(),
            batch_list.len(),
            &idx,
            2,
            0.65,
            0,
            1,
            false,
            false,
            ON_INVALID_ERROR,
            BACKEND_NAIVE,
            1,
            None,
            ptr::null_mut(),
            &mut keep_naive,
        );
        let sa = scale_filter_smiles_batch(
            joined.as_bytes(),
            batch_list.len(),
            &idx,
            2,
            0.65,
            0,
            1,
            false,
            false,
            ON_INVALID_ERROR,
            BACKEND_ALGO,
            1,
            None,
            ptr::null_mut(),
            &mut keep_algo,
        );
        let so = scale_filter_smiles_batch(
            joined.as_bytes(),
            batch_list.len(),
            &idx,
            2,
            0.65,
            0,
            1,
            false,
            false,
            ON_INVALID_ERROR,
            BACKEND_OPT,
            4,
            None,
            ptr::null_mut(),
            &mut keep_opt,
        );
        assert_eq!(sn.error_code, ERR_OK);
        assert_eq!(sa.error_code, ERR_OK);
        assert_eq!(so.error_code, ERR_OK);
        assert_eq!(keep_naive, keep_algo);
        assert_eq!(keep_naive, keep_opt);
        assert_eq!(sn.kept_lines, so.kept_lines);
        assert_eq!(sn.excluded_lines, so.excluded_lines);
    }

    #[test]
    fn test_sharded_library_full_and_compact_multi_shard() {
        let tmp = TempDirGuard::new("sharded_full_compact");
        let pool = diverse_smiles_pool();
        let n_lib = 400usize;
        let in_path = tmp.path.join("library.tsv");
        let mut text = String::from("smiles\tname\n");
        let mut lib_smiles = Vec::with_capacity(n_lib);
        for i in 0..n_lib {
            let s = pool[i % pool.len()];
            lib_smiles.push(s);
            text.push_str(&format!("{s}\tM{i}\n"));
        }
        fs::write(&in_path, text.as_bytes()).unwrap();

        let lib_fps = compute_fps_for_smiles(&lib_smiles, 2, 2048);
        let mem_idx = TanimotoIndex::build(&lib_fps, n_lib, 2048);

        // Non-64-aligned `shard_size = 73` produces 6 shards (73, 73, 73, 73, 73, 35)
        // rigorously exercising bit-shifted cross-shard global bitset merging!
        let dir_full = tmp.path.join("shards_full");
        let dir_compact = tmp.path.join("shards_compact");

        let bf = shard_library_build_from_smiles_file(
            &in_path,
            &dir_full,
            73,
            SHARD_MODE_FULL,
            2,
            2048,
            0,
            Some(b'\t'),
            true,
            ON_INVALID_ERROR,
            BACKEND_OPT,
            4,
            None,
            ptr::null_mut(),
        );
        assert_eq!(bf.error_code, ERR_OK);
        assert_eq!(bf.total_mols, n_lib as u64);
        assert_eq!(bf.num_shards, 6);

        let bc = shard_library_build_from_smiles_file(
            &in_path,
            &dir_compact,
            73,
            SHARD_MODE_COMPACT,
            2,
            2048,
            0,
            Some(b'\t'),
            true,
            ON_INVALID_ERROR,
            BACKEND_OPT,
            4,
            None,
            ptr::null_mut(),
        );
        assert_eq!(bc.error_code, ERR_OK);
        assert_eq!(bc.total_mols, n_lib as u64);
        assert_eq!(bc.num_shards, 6);
        assert!(bc.total_bytes < bf.total_bytes, "Compact mode must be smaller than Full mode");

        let lib_full = ShardedTanimotoLibrary::open(&dir_full).unwrap();
        let lib_compact = ShardedTanimotoLibrary::open(&dir_compact).unwrap();
        assert_eq!(lib_full.info.total_mols, n_lib as u64);
        assert_eq!(lib_compact.info.total_mols, n_lib as u64);
        assert_eq!(lib_full.info.num_shards, 6);
        assert_eq!(lib_compact.info.num_shards, 6);

        let excl = vec![pool[8], pool[16], pool[20], pool[33], pool[47]];
        let excl_fps = compute_fps_for_smiles(&excl, 2, 2048);
        let req_words = bitset_words_u64(n_lib as u64).unwrap();

        for &(tau, strict, use_rat, p, q) in &[
            (0.0, false, false, 0u64, 1u64),
            (0.0, true, false, 0, 1),
            (0.40, false, false, 0, 1),
            (0.70, false, false, 0, 1),
            (0.85, false, false, 0, 1),
            (0.85, true, false, 0, 1),
            (1.0, false, false, 0, 1),
            (1.0, true, false, 0, 1),
            (0.0, false, true, 7, 10),
            (0.0, true, true, 1, 2),
        ] {
            let mut bits_mem = vec![0u64; req_words];
            let mem_excl = mem_idx.filter_library_bitset(
                &excl_fps,
                excl.len(),
                tau,
                p,
                q,
                use_rat,
                strict,
                &mut bits_mem,
                BACKEND_OPT,
                4,
            );

            let mut bits_fn = vec![0u64; req_words];
            let mut bits_fa = vec![0u64; req_words];
            let mut bits_fo = vec![0u64; req_words];
            let mut bits_co = vec![0u64; req_words];

            let qfn = lib_full.filter_bitset(
                &excl_fps,
                excl.len(),
                tau,
                p,
                q,
                use_rat,
                strict,
                &mut bits_fn,
                BACKEND_NAIVE,
                1,
            );
            let qfa = lib_full.filter_bitset(
                &excl_fps,
                excl.len(),
                tau,
                p,
                q,
                use_rat,
                strict,
                &mut bits_fa,
                BACKEND_ALGO,
                1,
            );
            let qfo = lib_full.filter_bitset(
                &excl_fps,
                excl.len(),
                tau,
                p,
                q,
                use_rat,
                strict,
                &mut bits_fo,
                BACKEND_OPT,
                4,
            );
            let qco = lib_compact.filter_bitset(
                &excl_fps,
                excl.len(),
                tau,
                p,
                q,
                use_rat,
                strict,
                &mut bits_co,
                BACKEND_OPT,
                4,
            );

            assert_eq!(qfn.error_code, ERR_OK);
            assert_eq!(qfa.error_code, ERR_OK);
            assert_eq!(qfo.error_code, ERR_OK);
            assert_eq!(qco.error_code, ERR_OK);
            assert_eq!(bits_fn, bits_mem, "full naive mismatch tau={tau} strict={strict}");
            assert_eq!(bits_fa, bits_mem, "full algo mismatch tau={tau} strict={strict}");
            assert_eq!(bits_fo, bits_mem, "full opt mismatch tau={tau} strict={strict}");
            assert_eq!(bits_co, bits_mem, "compact opt mismatch tau={tau} strict={strict}");
            assert_eq!(qfo.excluded_mols, mem_excl as u64);
            assert_eq!(qco.excluded_mols, mem_excl as u64);
            assert_eq!(qfo.excluded_mols + qfo.kept_mols, n_lib as u64);

            // At high threshold `tau = 0.85`, Full mode must read strictly less than total_bytes:
            if !use_rat && tau == 0.85 && !strict {
                assert!(
                    qfo.bytes_read < lib_full.info.total_bytes,
                    "expected sublinear disk I/O: read {} vs total {}",
                    qfo.bytes_read,
                    lib_full.info.total_bytes
                );
            }
        }

        // Verify `apply_excluded_bitset_to_smiles_file` matches Mode 1 `scale_filter_smiles_file` byte-for-byte!
        let mut bits_70 = vec![0u64; req_words];
        let q70 = lib_full.filter_bitset(
            &excl_fps,
            excl.len(),
            0.70,
            0,
            1,
            false,
            false,
            &mut bits_70,
            BACKEND_OPT,
            4,
        );
        assert_eq!(q70.error_code, ERR_OK);

        let out_emit = tmp.path.join("emit.tsv");
        let kept_emit = apply_excluded_bitset_to_smiles_file(
            &in_path,
            Some(&out_emit),
            &bits_70,
            n_lib as u64,
            true,
        )
        .unwrap();
        assert_eq!(kept_emit, q70.kept_mols);

        let out_stream = tmp.path.join("stream.tsv");
        let st_stream = scale_filter_smiles_file(
            &in_path,
            Some(&out_stream),
            &excl_fps,
            excl.len(),
            2,
            2048,
            0.70,
            0,
            1,
            false,
            false,
            0,
            Some(b'\t'),
            true,
            ON_INVALID_ERROR,
            DEFAULT_CHUNK_BYTES,
            BACKEND_OPT,
            4,
            None,
            ptr::null_mut(),
        );
        assert_eq!(st_stream.error_code, ERR_OK);
        assert_eq!(st_stream.kept_lines, kept_emit);
        assert_eq!(fs::read(&out_emit).unwrap(), fs::read(&out_stream).unwrap());
    }

    #[test]
    fn test_shard_corruption_and_ffi_null_safety() {
        let tmp = TempDirGuard::new("corrupt_ffi");

        // 1. Empty input file builds valid 0-shard library and queries cleanly:
        let empty_in = tmp.path.join("empty.smi");
        fs::write(&empty_in, b"").unwrap();
        let empty_dir = tmp.path.join("empty_lib");
        let b0 = shard_library_build_from_smiles_file(
            &empty_in,
            &empty_dir,
            100,
            SHARD_MODE_FULL,
            2,
            2048,
            0,
            None,
            false,
            ON_INVALID_ERROR,
            BACKEND_OPT,
            2,
            None,
            ptr::null_mut(),
        );
        assert_eq!(b0.error_code, ERR_OK);
        assert_eq!(b0.total_mols, 0);
        assert_eq!(b0.num_shards, 0);
        let lib0 = ShardedTanimotoLibrary::open(&empty_dir).unwrap();
        let q0 = lib0.filter_bitset(&[], 0, 0.7, 0, 1, false, false, &mut [], BACKEND_OPT, 2);
        assert_eq!(q0.error_code, ERR_OK);
        assert_eq!(q0.total_mols, 0);

        // 2. Build a real 1-shard library then test corruption detection:
        let small_in = tmp.path.join("small.smi");
        fs::write(&small_in, b"CCO\nc1ccccc1\nCC(=O)O\n").unwrap();
        let good_dir = tmp.path.join("good_lib");
        let bg = shard_library_build_from_smiles_file(
            &small_in,
            &good_dir,
            100,
            SHARD_MODE_FULL,
            2,
            2048,
            0,
            None,
            false,
            ON_INVALID_ERROR,
            BACKEND_OPT,
            1,
            None,
            ptr::null_mut(),
        );
        assert_eq!(bg.error_code, ERR_OK);

        // Bad magic bytes:
        let bad_magic_dir = tmp.path.join("bad_magic");
        fs::create_dir_all(&bad_magic_dir).unwrap();
        fs::copy(good_dir.join("manifest.json"), bad_magic_dir.join("manifest.json")).unwrap();
        let mut shard_bytes = fs::read(good_dir.join("shard_000000.amces")).unwrap();
        shard_bytes[0] = b'X';
        fs::write(bad_magic_dir.join("shard_000000.amces"), &shard_bytes).unwrap();
        assert_eq!(ShardedTanimotoLibrary::open(&bad_magic_dir).err(), Some(ERR_CORRUPT_SHARD));

        // Truncated shard:
        let trunc_dir = tmp.path.join("trunc");
        fs::create_dir_all(&trunc_dir).unwrap();
        fs::copy(good_dir.join("manifest.json"), trunc_dir.join("manifest.json")).unwrap();
        let orig_bytes = fs::read(good_dir.join("shard_000000.amces")).unwrap();
        fs::write(trunc_dir.join("shard_000000.amces"), &orig_bytes[..orig_bytes.len() - 10]).unwrap();
        assert_eq!(ShardedTanimotoLibrary::open(&trunc_dir).err(), Some(ERR_CORRUPT_SHARD));

        // Path traversal in manifest.json:
        let trav_dir = tmp.path.join("trav");
        fs::create_dir_all(&trav_dir).unwrap();
        let bad_manifest = fs::read_to_string(good_dir.join("manifest.json"))
            .unwrap()
            .replace("shard_000000.amces", "../shard_000000.amces");
        fs::write(trav_dir.join("manifest.json"), bad_manifest).unwrap();
        assert_eq!(ShardedTanimotoLibrary::open(&trav_dir).err(), Some(ERR_CORRUPT_SHARD));

        // 3. C-ABI null pointer / invalid input guards:
        unsafe {
            let mut st = ScaleFilterStats::default();
            let rc = scale_filter_smiles_file_c(
                ptr::null(),
                5,
                ptr::null(),
                0,
                ptr::null(),
                0,
                2,
                2048,
                0.7,
                0,
                1,
                0,
                0,
                0,
                -1,
                0,
                0,
                0,
                BACKEND_OPT,
                1,
                None,
                ptr::null_mut(),
                &mut st,
            );
            assert_eq!(rc, ERR_INVALID_INPUT);
            assert_eq!(st.error_code, ERR_INVALID_INPUT);

            let rc_b = scale_filter_smiles_batch_c(
                ptr::null(),
                0,
                1,
                ptr::null(),
                2,
                0.7,
                0,
                1,
                0,
                0,
                0,
                BACKEND_OPT,
                1,
                None,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut st,
            );
            assert_eq!(rc_b, ERR_INVALID_INPUT);

            let mut info = ShardLibraryInfo::default();
            let h = shard_library_open_c(ptr::null(), 10, &mut info);
            assert!(h.is_null());
            shard_library_free_c(ptr::null_mut());

            let mut qst = ShardQueryStats::default();
            let rc_q = shard_library_filter_bitset_c(
                ptr::null(),
                ptr::null(),
                0,
                0.7,
                0,
                1,
                0,
                0,
                ptr::null_mut(),
                0,
                BACKEND_OPT,
                1,
                &mut qst,
            );
            assert_eq!(rc_q, ERR_INVALID_INPUT);

            let rc_e = apply_excluded_bitset_to_smiles_file_c(
                ptr::null(),
                4,
                ptr::null(),
                0,
                ptr::null(),
                10,
                0,
                ptr::null_mut(),
            );
            assert_eq!(rc_e, ERR_INVALID_INPUT);
        }
    }

    #[test]
    fn test_shard_build_fallback_on_invalid_and_empty_fps() {
        let tmp = TempDirGuard::new("shard_fb_empty");

        // 1. All-empty-SMILES shard (`num_non_empty == 0`, `n_mols == 5`):
        let all_empty = tmp.path.join("all_empty.smi");
        fs::write(&all_empty, b"\n\n\n\n\n").unwrap();
        let dir_empty_fps = tmp.path.join("empty_fps_lib");
        let be = shard_library_build_from_smiles_file(
            &all_empty,
            &dir_empty_fps,
            3,
            SHARD_MODE_FULL,
            2,
            2048,
            0,
            None,
            false,
            ON_INVALID_ERROR,
            BACKEND_OPT,
            2,
            None,
            ptr::null_mut(),
        );
        assert_eq!(be.error_code, ERR_OK);
        assert_eq!(be.total_mols, 5);
        assert_eq!(be.num_shards, 2);
        let lib_e = ShardedTanimotoLibrary::open(&dir_empty_fps).unwrap();
        let ref_fp = compute_fps_for_smiles(&["CCO"], 2, 2048);
        let mut bits = vec![0u64; 1];
        // Active threshold -> 0 excluded
        let q_act = lib_e.filter_bitset(&ref_fp, 1, 0.5, 0, 1, false, false, &mut bits, BACKEND_OPT, 2);
        assert_eq!(q_act.error_code, ERR_OK);
        assert_eq!(q_act.excluded_mols, 0);
        assert_eq!(bits[0], 0);
        // AlwaysMatches (`tau = 0.0, strict = false`) -> all 5 excluded (bits 0..5 = 0x1F)
        let q_all = lib_e.filter_bitset(&ref_fp, 1, 0.0, 0, 1, false, false, &mut bits, BACKEND_OPT, 2);
        assert_eq!(q_all.error_code, ERR_OK);
        assert_eq!(q_all.excluded_mols, 5);
        assert_eq!(bits[0], 0b1_1111);

        // 2. Shard build with `NeedsFallback` + `Invalid` under Error / Keep / Skip:
        let mix = tmp.path.join("mix.smi");
        fs::write(&mix, b"CCO m0\nCN(=O)=O m1\nC1CC bad\n*C m3\nc1ccc1 bad2\n").unwrap();
        let d_err = tmp.path.join("d_err");
        let b_err = shard_library_build_from_smiles_file(
            &mix,
            &d_err,
            2,
            SHARD_MODE_COMPACT,
            2,
            2048,
            0,
            None,
            false,
            ON_INVALID_ERROR,
            BACKEND_OPT,
            2,
            Some(test_fallback_cb),
            ptr::null_mut(),
        );
        assert_eq!(b_err.error_code, ERR_INVALID_SMILES);

        let d_keep = tmp.path.join("d_keep");
        let b_keep = shard_library_build_from_smiles_file(
            &mix,
            &d_keep,
            2,
            SHARD_MODE_FULL,
            2,
            2048,
            0,
            None,
            false,
            ON_INVALID_KEEP,
            BACKEND_OPT,
            2,
            Some(test_fallback_cb),
            ptr::null_mut(),
        );
        assert_eq!(b_keep.error_code, ERR_OK);
        assert_eq!(b_keep.total_mols, 5);
        assert_eq!(b_keep.invalid_lines, 2);
        assert_eq!(b_keep.rdkit_fallbacks, 3);

        // Query against the nitro fallback pattern (`0xFF`) -> excludes ONLY line 1 (`CN(=O)=O`)!
        let lib_k = ShardedTanimotoLibrary::open(&d_keep).unwrap();
        let w = words_for_bits(2048);
        let mut nitro_q = vec![0u64; w];
        nitro_q[0] = 0xFF;
        let mut bits_k = vec![0u64; 1];
        let qk = lib_k.filter_bitset(&nitro_q, 1, 0.9, 0, 1, false, false, &mut bits_k, BACKEND_OPT, 2);
        assert_eq!(qk.error_code, ERR_OK);
        assert_eq!(qk.excluded_mols, 1);
        assert_eq!(bits_k[0], 1u64 << 1);

        let d_skip = tmp.path.join("d_skip");
        let b_skip = shard_library_build_from_smiles_file(
            &mix,
            &d_skip,
            2,
            SHARD_MODE_COMPACT,
            2,
            2048,
            0,
            None,
            false,
            ON_INVALID_SKIP,
            BACKEND_OPT,
            2,
            Some(test_fallback_cb),
            ptr::null_mut(),
        );
        assert_eq!(b_skip.error_code, ERR_OK);
        assert_eq!(b_skip.total_mols, 3);
        assert_eq!(b_skip.invalid_lines, 2);
        assert_eq!(b_skip.rdkit_fallbacks, 3);
    }
}
