# Approx-MCES

Fast, certified approximate (and anytime-exact) solver for **weighted Maximum Common Edge Subgraph (MCES) distance** and **Bond-Johnson MCES similarity**, compatible with `myopic-mces 1.2.2` (Kretschmer et al.), together with a **provably exact, 0-ULP RDKit-compatible native SMILES → Morgan/ECFP fingerprint, Tanimoto similarity/exclusion, and billion-scale (`80M–1B`) library-filtering engine** delivering up to **120× faster Morgan fingerprinting**, **388× faster streaming SMILES screening**, **4,350× faster in-memory Tanimoto search/exclusion**, and **38,900× faster repeated sharded library exclusion over RDKit** at constant RAM.

All engines run as a zero-dependency native Rust library called from Python, with all algorithmic soundness, monotonicity, pruning, Morgan isomorphism-invariance, progressive early-abort, and shared-bitset sharding guarantees formally verified in Lean 4 (**208 theorems**, `0 sorry`, standard axioms only).

## Method Overview

Instead of solving a full MILP from scratch, `approx-mces` maintains a **provably valid interval** $[\text{LB}, \text{UB}]$ containing the true weighted MCES distance $d_{\text{MCES}}$ at every step:

1. **Exact pre-reduction**: Unmatchable bonds (whose endpoint element pair does not appear in the partner molecule) and isolated atoms are removed up front with an exact shift to the distance.
2. **Tight neighborhood lower bounds**: Free atoms are matched by element via linear assignment (LAP) using local bond-star costs, then tightened across multi-hop neighborhoods via monotone dual-slack lifting.
3. **Fast primal upper bounds**: Valid atom bijections are constructed and polished using dual-seeded matching, ring-aware BFS region growing, and local swap search to quickly obtain tight upper bounds.
4. **Anytime branch-and-bound**: A best-first search anchors atoms one at a time, using warm-started incremental LAP updates, $O(1)$ reduced-cost pruning, and symmetry pruning of equivalent terminal leaves. Increasing the node budget monotonically shrinks $[\text{LB}, \text{UB}]$ until either $\text{LB} = \text{UB}$ (`"exact"`) or $\text{LB} > \text{threshold}$ (`"below"`, early rejection).
5. **Exact integer arithmetic & formal guarantees**: Bond weights $\{1.0, 1.5, 2.0, 3.0\}$ are doubled to exact integers $\{2, 3, 4, 6\}$ to avoid floating-point drift. All bounding, pruning, and convergence properties are verified in Lean 4 (`ApproxMces/`).

## Installation (`uv`)

Requires [`uv`](https://docs.astral.sh/uv/) and a Rust toolchain (`cargo` / `rustc`, installable via [rustup.rs](https://rustup.rs)).

Install directly from GitHub:

```bash
uv pip install git+https://github.com/wchen99998/approx-mces.git
```

Or add it as a dependency to an existing `uv` project:

```bash
uv add git+https://github.com/wchen99998/approx-mces.git
```

For a local checkout (standard or editable):

```bash
uv pip install .
# or editable:
uv pip install -e .
```

To enable host-specific CPU optimizations (e.g., AVX2/AVX-512) during build:

```bash
RUSTFLAGS="-C target-cpu=native" uv pip install .
```

## Usage

### Weighted MCES Distance

```python
from approx_mces import approx_mces

res = approx_mces("CCO", "CC=O", max_nodes=128)
print(res.d_est)          # Point estimate: (lb + ub) / 2 (exact when status == "exact")
print(res.lb, res.ub)     # Certified interval: lb <= d_exact <= ub
print(res.gap)            # ub - lb (0.0 when proven exact)
print(res.status)         # "exact", "below", or "approx"
```

### Batch / Pairwise Queries with `FastMol`

Pre-parse molecules once with `FastMol` to avoid repeated RDKit parsing overhead:

```python
from approx_mces import FastMol, approx_mces

m1 = FastMol("c1ccccc1O")
m2 = FastMol("c1ccccc1N")
res = approx_mces(m1, m2, max_nodes=256)
```

### Similarity Screening (`approx_mces_j`)

Drop-in certified analogue of `myopic-mces` Bond-Johnson similarity screening. Pairs provably below `j_min` are rejected early with `status == "below"`:

```python
from approx_mces import approx_mces_j

d_est, j_est, j_min_cert, j_max_cert, status, nodes, seconds = approx_mces_j(
    "c1ccccc1O",
    "c1ccccc1N",
    j_min=0.70,
    max_nodes=256,
)
# Guaranteed: j_min_cert <= j_exact <= j_max_cert
```

### Key Parameters & Status Values

| Parameter | Default | Description |
|---|---:|---|
| `max_nodes` | `256` | Maximum branch-and-bound nodes (`0` = root lifted bound + primal polish only). |
| `threshold` | `None` | Distance cutoff; stops immediately with `"below"` once `lb > threshold`. |
| `eps` | `0.0` | Early-stop target for certified gap `ub - lb <= eps`. |
| `time_limit` | `None` | Optional wall-clock limit in seconds. |

Status values returned in `res.status` / `approx_mces_j`:
- **`"exact"`**: Proven exact (`lb == ub == d_exact`).
- **`"below"`**: Proven below the similarity cutoff (`lb > threshold` / `j_exact < j_min`); stopped early.
- **`"approx"`**: Budget reached before exact/below certification; true distance is guaranteed inside `[lb, ub]`.

## Performance Snapshot

On 109 exact stratified real molecular pairs (vs exact `myopic-mces 1.2.2` / HiGHS MILP, mean `1,253 ms`):

| Mode | Mean Time | Speedup vs HiGHS | Mean Gap (`ub - lb`) | Exact Rate |
|---|---:|---:|---:|---:|
| `max_nodes=0` | `0.89 ms` | **1,405×** | `3.76` | `19.3%` |
| `max_nodes=64` | `5.52 ms` | **227×** | `2.44` | `54.1%` |
| `max_nodes=256` | `15.9 ms` | **78.7×** | `1.69` | `67.9%` |
| `max_nodes=512` | `27.6 ms` | **45.4×** | `1.42` | `70.6%` |
| `approx_mces_j(j_min=0.85, max_nodes=64)` | `0.48 ms/pair` | **300×** | — | `100%` solved |

Zero soundness or monotonicity violations across all benchmark and edge-case tests.

## Large-Scale Validation (`myopic-mces-data` / OSF `5sxfe`)

Validated against the published precomputed `myopic-mces` biomolecular distance dataset ([`mces_distances.npz`](https://osf.io/5sxfe/overview), [`doi:10.17605/OSF.IO/5SXFE`](https://doi.org/10.17605/OSF.IO/5SXFE); 63,437 biomolecules, 1.24B computed pairs at threshold $T = 10$) across **5,372,753 molecular pairs** — including **100% of all 4,672,753 exact-regime pairs** ($0 \le d_{\text{OSF}} < 10$) — with **zero soundness violations (`100.000000%`)**:

| Suite | Pairs Tested | Solver Settings | Soundness Check | Exact / Certification Rate | Median / Mean Time | Violations |
|---|---:|---|---|---|---|---:|
| **All $0 \le d_{\text{OSF}} < 10$** (exhaustive) | `4,672,753` | `threshold=10, max_nodes=256, time_limit=0.1s` | `lb <= d_osf <= ub`: **100.000000%** | **97.82%** exact (`4,570,681`); `0.029` MAE, `0.111` mean gap | `0.26 ms` / `2.98 ms` | **0** |
| **Boundary $d_{\text{OSF}} = 10$** (uniform sample) | `200,000` | `threshold=10, max_nodes=256, time_limit=0.1s` | `ub >= 10.0`: **100.000000%** | `13.49%` exact `= 10`, `85.02%` proven `> 10`, `1.49%` approx `ub >= 10` | `0.33 ms` / `2.38 ms` | **0** |
| **Above-threshold $d_{\text{OSF}} > 10$** (stratified: 100k each in `(10,15]`, `(15,20]`, `(20,30]`, `(30,50]`, `>50`) | `500,000` | uncensored, `max_nodes=64, time_limit=0.05s` | `ub >= d_osf`: **100.000000%** | **38.29%** solved exact (`191,434`); **87.65%** strictly tighter LB (`+2.45` mean over `myopic-mces` filter LB) | `9.14 ms` / `16.47 ms` | **0** |

Key highlights:
- **Exact-regime breakdown ($0 \le d_{\text{OSF}} < 10$)**: `115/115` (`100.0%`) exact at $d = 0$ (stereoisomers / isotope / charge isomers), `99.89%` exact on $(0, 3]$, `97.94%` exact on $(3, 6]$, and `97.73%` exact on $(6, 10)$, averaging `8.23` B&B nodes per pair (`p90 = 1.94 ms`, `p95 = 5.59 ms`).
- **Stronger lower bounds above threshold ($d_{\text{OSF}} > 10$)**: Even at the root alone (`max_nodes=0`), `root_lb >= d_osf` held on `499,998 / 500,000` (`99.9996%`) pairs and was strictly tighter on `78.85%` (`+1.58` mean gain); with `max_nodes=64`, `lb > d_osf` on `87.65%` (`+2.45` mean gain) while solving `38.29%` of pairs to full optimality despite `myopic-mces` censoring above $T = 10$.

## Fast Exact Tanimoto Similarity Engine

`approx-mces` also provides a high-performance **exact Tanimoto similarity & native SMILES → Morgan/ECFP fingerprint engine** accepting raw SMILES strings, `FastMol`, RDKit `Chem.Mol`, RDKit `ExplicitBitVect`/`SparseBitVect`, NumPy bit arrays, or zero-copy packed `uint64` buffers — matching RDKit `2026.09.3` **bit-for-bit (0 ULP, including `T(∅, ∅) = 0.0`)** across Morgan fingerprinting, pairwise, bulk 1-to-N, all-pairs, threshold screening, Top-K search, cross-set exclusion, and greedy sphere exclusion (`LeaderPicker`).

### Method Overview (Tanimoto)

All algorithmic pruning, exclusion, and bulk accumulation invariants are formally verified in Lean 4 (`ApproxMces/Tanimoto{Core,Metric,Pruning,Bulk,Exclude}.lean`) before layering hardware optimizations:

1. **Exact integer/rational arithmetic**: Division-free rational cross-multiplication (`c * q >= p * (a + b - c)` and strict `>` via `minInterGt_iff`), exact rational Top-K heap ordering, and 0-ULP tight IEEE-754 boundary thresholds (`TanimotoCore.lean`, `TanimotoExclude.lean`).
2. **Popcount-bucketed positional prefix inverted index**: Ascending document-frequency bit permutation (`bitPerm_tanimoto_invariant`), tight Swamidass-Baldi popcount windows, positional prefix posting lists sorted by descending remaining bits with exact early stop, and Best-First popcount-bucket Top-K termination (`TanimotoPruning.lean`).
3. **Multi-stage candidate pruning**: 128-bit parity OR-fold collision-slack upper bounds, Lipkus triangle-inequality multi-pivot bounds, and word-granular two-sided Hamming-budget early stop (`TanimotoMetric.lean`, `TanimotoPruning.lean`, `TanimotoBulk.lean`).
4. **Frequency-ordered hybrid CSA + sparse bulk engine**: Splits high-frequency bits into cache-tiled transposed bit-planes accumulated via a vertical 3:2 Carry-Save Adder (CSA) and rare bits into tiled CSR posting lists — proven work-optimal over arbitrary bit-frequency distributions (`TanimotoBulk.lean`).
5. **Short-circuit threshold exclusion & greedy sphere exclusion**: Cross-set exclusion (`has_match`, `exclude_similar`) aborts on the very first verified witness in Best-First bucket or tile-by-tile CSA order (`shortCircuit_witness_exact`), while greedy sequential sphere exclusion (`sphere_exclude`) maintains exact incremental CSA / sorted-prefix + inline 64-bit OR-fold pruning with guaranteed pairwise separation, sequential coverage, and duplicate-free output (`TanimotoExclude.lean`).
6. **Semantics-preserving SIMD & parallelism (`backend="opt"`, default)**: Runtime-dispatched AVX-512 (`VPOPCNTDQ`, 512-bit `vpternlogq` CSA, exact `vdivpd`, `i32x16` Top-K filter) with AVX2/scalar fallbacks and a zero-dependency persistent thread pool. Set `backend="algo"` to run the pure scalar 1T Lean-verified algorithm directly.

### Usage (SMILES → Morgan Fingerprints & Tanimoto)

Pass raw SMILES strings directly — fingerprints are generated natively in Rust (100% bit-for-bit identical to RDKit `GetMorganGenerator(radius=2, fpSize=2048)` with transparent per-molecule RDKit fallback for exotic constructs) — or pass pre-computed RDKit bit vectors / packed `uint64` NumPy arrays:

```python
from approx_mces import (
    TanimotoIndex,
    morgan_fingerprints,
    tanimoto_similarity,
    bulk_tanimoto,
    all_pairs_tanimoto,
    exclude_similar,
    sphere_exclude,
)

smiles = ["CCO", "CC=O", "c1ccccc1", "c1ccccc1O"]

# Native Rust SMILES -> packed uint64 Morgan/ECFP fingerprints (RDKit bit-for-bit exact)
fps = morgan_fingerprints(smiles, radius=2, n_bits=2048)

# Direct SMILES (or packed uint64 / RDKit ExplicitBitVect) pairwise, bulk, and all-pairs
sim = tanimoto_similarity("CCO", "CC=O")
scores = bulk_tanimoto("CCO", smiles)
mat = all_pairs_tanimoto(smiles)

# Pre-indexed database built directly from SMILES (or TanimotoIndex.from_rdkit(rd_fps))
index = TanimotoIndex.from_smiles(smiles, radius=2, n_bits=2048)
all_scores = index.bulk_similarity("CCO")                           # 1-to-N exact float64 array
hit_ids, hit_scores = index.threshold_search("CCO", threshold=0.7)  # exact T >= 0.7
top_ids, top_scores = index.topk_search("CCO", k=10)                # exact Top-K descending
has_nbr = index.has_match("CCO", threshold=0.7)                     # first-witness short-circuit
keep_ids = index.exclude_similar(smiles, threshold=0.7)             # candidates with no match >= 0.7

# Cross-set exclusion and greedy sequential sphere exclusion (RDKit LeaderPicker semantics)
kept_cross = exclude_similar(smiles, smiles[:2], threshold=0.7)     # supports strict=True & return_mask=True
kept_diverse = sphere_exclude(smiles, threshold=0.7)                # pairwise T < 0.7, maximal coverage
```

`morgan_fingerprints` also accepts `FastMol`, RDKit `Chem.Mol`, `return_stats=True`, `backend="algo"|"opt"|"auto"`, and `threads=0|1` (plus `morgan_fingerprint_from_graph` for direct molecular graph arrays). Batch Tanimoto/exclusion variants (`tanimoto_pairwise_batch`, `all_pairs_tanimoto`, `index.batch_threshold_search`, `index.batch_topk_search`, `index.batch_has_match`, `index.all_pairs_threshold`, `exclude_similar`, `sphere_exclude`) accept `threads=0` (auto multi-thread) or `threads=1`, and bulk/all-pairs functions accept an optional pre-allocated `out=` `float64` buffer for zero-allocation reuse.

### Native Morgan/ECFP & End-to-End SMILES Benchmarks (vs RDKit)

The native SMILES → Morgan/ECFP pipeline pairs a zero-allocation Rust SMILES + RDKit-aromaticity parser (`rust/src/smiles.rs`), Lean-4-verified $O(V+E)$ Tarjan non-bridge ring detection (`ApproxMces/MorganRing.lean`), and Lean-4-verified `u64`/`u128` bitmask-neighborhood Morgan rounds with direct packed-word & index-permutation fusion (`ApproxMces/MorganFingerprint.lean`, `rust/src/morgan.rs`). Any exotic SMILES outside the verified fast path safely falls back per molecule to RDKit (`0` silent mismatches).

Measured on a 2C/4T AMD EPYC 9B45 against RDKit `2026.09.3` (`MolFromSmiles + GetMorganGenerator(radius=2, fpSize=2048)` + `BulkTanimotoSimilarity` / `LeaderPicker`; `benchmarks/morgan_e2e_results.json`, **93/93 checks passed**, **100.0% native Rust (`fallback=0`)** across all drug-like corpora):

| End-to-End SMILES Workload (2048-bit, `r=2`) | RDKit Baseline | Pure Algo (`algo`, 1T) | Optimized (`opt`, 1T) | Optimized (`opt`, MT) |
|---|---:|---:|---:|---:|
| **SMILES → Morgan FP** (`10k` unique drug-like) | `1,605.2 ms` (`160.5 µs/mol`) | `60.70 ms` (**26.4×**) | `40.14 ms` (**40.0×**) | `13.54 ms` (`1.35 µs/mol`, **118.5×**; **122.9×** packed) |
| **SMILES → Morgan FP** (`50k` SMILES) | `5,480.7 ms` (`109.6 µs/mol`) | — | `197.0 ms` (**27.8×**) | `67.11 ms` (`1.34 µs/mol`, **81.7×**; ~745k mol/s) |
| **SMILES → All-Pairs** (`1.5k` unique, **1,124,250 pairs**) | `287.33 ms` (`221.2` FP + `66.2` Tani) | `14.06 ms` (**20.4×**) | `8.69 ms` (**33.0×**) | `4.20 ms` (**68.4×**; FP `1.96 ms` = **112.7×**) |
| **Streaming SMILES `exclude_similar`** (`R=10k` indexed, `Q=500`, `τ=0.50 / 0.70 / 0.85`) | `380.9 / 392.5 / 427.8 ms` | `4.03 / 4.04 / 3.93 ms` (**94.5× / 97.1× / 109.0×**) | `3.34 / 2.99 / 2.91 ms` (**114.0× / 131.2× / 147.2×**) | `1.18 / 1.12 / 1.10 ms` (**324.1× / 351.3× / 388.0×**) |
| **One-Shot SMILES `exclude_similar`** (`R=10k, Q=500`, raw SMILES) | `1,577–1,624 ms` | — | — | `35.9–36.0 ms` (**43.8×–45.1×**) |
| **One-Shot SMILES `sphere_exclude`** (`10k` unique vs `LeaderPicker`, `τ=0.50 / 0.70 / 0.85`) | `1.26 / 1.61 / 2.70 s` | `94.0 / 90.4 / 88.0 ms` (**13.4× / 17.8× / 30.7×**) | `50.3 / 54.1 / 67.5 ms` (**25.1× / 29.8× / 40.0×**) | `23.9 / 29.1 / 55.9 ms` (**52.9× / 55.4× / 48.4×**) |

- **Explicit ≥ 1,000,000-pair 0-ULP RDKit parity verification**: Independently audited across **`0 / 1,124,250`** upper-triangle pairs (`1,500` unique drug-like SMILES, 25–30% non-canonical, `100.0%` native Rust), **`0 / 1,279,200`** upper-triangle / **`0 / 2,560,000`** full-matrix pairs (`1,600` unique drug-like + bridged-heterocycle SMILES), and **`0 / 1,000,000`** pairwise-batch pairs (`max_abs_err = 0.0`, bit-exact across `algo 1T`, `opt 1T`, and `opt MT`), plus **3,670** graph-isomorphism variants (random non-canonical SMILES, Kekule, explicit H/bonds, `AddHs`) and **2,500** adversarial & mutation fuzz cases (`0` silent mismatches).

### Tanimoto Benchmark Summary (vs RDKit)

Measured on a 2C/4T AMD EPYC 9B45 (AVX-512 `VPOPCNTDQ`) against idiomatic RDKit (`BulkTanimotoSimilarity`, list-comp threshold filter, `np.argpartition` Top-K, and C++ `LeaderPicker`) on 2048-bit Morgan-like fingerprints (`benchmarks/tanimoto_results_full.json` & `benchmarks/tanimoto_results_exclude.json`; **614/614 exactness checks passed, `max_abs_err = 0.0`, 72/72 `sphere_exclude` runs bit-for-bit identical to RDKit `LeaderPicker`**):

| Workload (2048-bit) | RDKit Baseline | Pure Algo (`algo`, 1T) | Optimized (`opt`, 1T) | Optimized (`opt`, MT) |
|---|---:|---:|---:|---:|
| **Pairwise Batch** (`10k` pairs) | `1,945 ns/pair` | `69.9 ns` (**27.8×**) | `7.63 ns` (**255×**) | `11.7 ns` (**166×**) |
| **Bulk 1-to-N** (`N=50k`, indexed) | `3.29 ms/q` | `139 µs` (**23.6×**) | `28.1 µs` (**117×** / **132×** `out=`) | `25.3 µs` (**130×**) |
| **Bulk 1-to-N** (`N=100k`, indexed) | `6.47 ms/q` | `328 µs` (**19.7×**) | `55.2 µs` (**117×** / **139×** `out=`) | *(1024b: **167×** `out=`)* |
| **Threshold 1-to-N** (`N=100k`, `τ=0.50`) | `8.19 ms/q` | `92.9 µs` (**88.1×**) | `36.3 µs` (**226×**) | `16.9 µs` (**486×**) |
| **Threshold 1-to-N** (`N=100k`, `τ=0.70`) | `8.34 ms/q` | `22.5 µs` (**370×**) | `14.9 µs` (**559×**) | `10.2 µs` (**815×**) |
| **Threshold 1-to-N** (`N=100k`, `τ=0.85`) | `8.84 ms/q` | `4.0 µs` (**2,231×**) | `3.8 µs` (**2,340×**) | `3.1 µs` (**2,814×**) |
| **Cross-Set Exclusion** (`R=100k`, `τ=0.50 / 0.70 / 0.85`) | `5.81–6.01 ms/q` | **158× / 478× / 1,974×** | **314× / 524× / 2,012×** | **650× / 852× / 4,357×** *(held-out: **588×–4,358×**)* |
| **Sphere Exclusion** (`N=50k`, vs `LeaderPicker`, `τ=0.50 / 0.70 / 0.85`) | `12.6 / 18.3 / 21.2 s` | **10.0× / 32.9× / 75.8×** | **51.4× / 33.7× / 106.5×** | **32.5× / 38.9× / 44.2×** *(one-shot, no index)* |
| **All-Pairs Threshold** (`N=5k`, `τ=0.70 / 0.85`) | `849 / 1,033 ms` | **103× / 302×** | **104× / 297×** | **211× / 687×** |
| **Top-K 1-to-N** (`N=100k`, `k=10`) | `17.77 ms/q` | `616 µs` (**28.9×**) | `154 µs` (**115×**, 1q) | `127 µs` (**140×**; **196×** vs `heapq`) |
| **All-Pairs Upper-Tri** (`N=5k`, `out=`) | `904 ms` | **24.7×** | **83.6×** | **83.1×** *(1024b `1k`: **134×**)* |

- **One-time index build**: `~2.0 µs/fp` (`218–223 ms` for 100k fingerprints — breaks even in ~27–39 queries vs RDKit).
- **Held-out query verification**: Independent tests on held-out queries outside the reference database confirmed 0-ULP exactness and **121×–127×** bulk (`50k`), **243×–1,424×** threshold (`50k`), **109×–122×** Top-K (`50k`), and **588×–4,358×** cross-set exclusion (`100k`) speedups over RDKit.

## Billion-Scale Library Exclusion (`|L| ≫ |E|`, 80M–1B Molecules)

For filtering ultra-large screening libraries (`L`, 80M–1B SMILES) against small exclusion sets (`E`, e.g., 10–1,000 known actives/patents), `approx-mces` provides three Lean-4-verified (`ApproxMces/MorganProgressive.lean`, 20 theorems), 64-bit (`u64`), 0-ULP RDKit-exact modes (`rust/src/scale_filter.rs`, `python/approx_mces/scale.py`):

1. **Streaming Chunked File / Iterable Filter (`filter_smiles_file`, `filter_smiles_iter`) — Constant `O(|E|)` RAM**: Reads arbitrarily large `.smi`/`.tsv`/`.csv` files in line-aligned byte chunks (default 8 MiB, preserving headers/CRLF/exact line order), never materializing a fingerprint matrix. Applies Lean-verified Stage-1 atom-count pre-skip (`atomCount_upper_bound_prune_sound`), progressive Round-0/Round-1 Union-Mask `U_E` early abort (`unionMask_progressive_prune_sound` & `popcount_progressive_prune_sound`), and first-witness short-circuit verification, with a main-thread GIL-safe RDKit fallback for exotic SMILES.
2. **Reusable On-Disk `ShardedTanimotoLibrary` — Sublinear `o(N)` Repeated Filtering**: Streams SMILES into versioned, little-endian `.amces` shards in either **`mode="full"`** (`720.7 B/mol`, partial-read `pread`/`Seek` prefix inverted index) or **`mode="compact"`** (`280.0 B/mol`, popcount-bucketed `Fold128` + packed FPs). Queries maintain a shared 1-bit/mol `excluded` bitset (`shared_excluded_skip_exact` & `sharded_library_filter_exact`) and emit surviving lines in a single sequential buffered pass.
3. **In-Memory Inverted `TanimotoIndex.filter_library`**: Queries an indexed library `L` with a small exclusion set `E` using a lock-free shared `excluded` bitset (`return_mask=True`, `return_bitset=True`, or keep indices).

### Usage (Billion-Scale Exclusion)

```python
from approx_mces import (
    TanimotoIndex,
    ShardedTanimotoLibrary,
    filter_smiles_file,
    filter_smiles_iter,
)

exclude = ["c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O"]

# 1. Constant-RAM streaming file-to-file filter (supports .smi, .tsv, .csv, headers, CRLF)
stats = filter_smiles_file(
    "library_80m.smi", "filtered.smi", exclude,
    threshold=0.70, smiles_col=0, delimiter=None, has_header=False, on_invalid="error",
)

# 2. Constant-RAM streaming over any Python iterable of SMILES
kept = list(filter_smiles_iter(smiles_stream, exclude, threshold=0.70))

# 3. Reusable on-disk sharded library ("full" for fastest queries, "compact" for 280 B/mol)
with ShardedTanimotoLibrary.build_from_smiles_file(
    "library_80m.smi", "library_shards/", shard_size=1_000_000, mode="compact"
) as lib:
    excluded_bits, qstats = lib.filter_bitset(exclude, threshold=0.85, return_stats=True)
    lib.filter_smiles_file("library_80m.smi", "filtered.smi", exclude, threshold=0.85)

# 4. In-memory inverted library exclusion on an existing TanimotoIndex
idx = TanimotoIndex.from_smiles(["CCO", "c1ccccc1O", "c1ccccc1"])
keep_ids = idx.filter_library(exclude, threshold=0.70)
```

### Billion-Scale Benchmark Summary (vs RDKit)

Measured on a 2C/4T AMD EPYC 9B45 on a real `1,000,000`-line `.smi` file (`68.83 MB`, 5 shards × 200k for sharded modes, `r=2, 2048b`; `benchmarks/scale_exclude_results.json`, **88/88 checks passed**, **30,000,000 `(L, E)` pairs audited with `FN = 0, FP = 0`**, **100.0% native Rust (`fallback=0`)**):

| Billion-Scale Workload (`r=2, 2048b`, `opt` MT 2C/4T) | Measured (1M / 100k) | Speedup vs RDKit | Peak RSS Delta / Disk | Projected 80M / 1B (2C/4T) |
|---|---:|---:|---:|---:|
| **Streaming `filter_smiles_file`** (`1M` lines, `\|E\|=10`, `τ=0.50 / 0.70 / 0.85`) | `2.09 / 1.74 / 1.58 s` (`479k–634k mol/s`; `61.1%` R1-pruned @ `0.85`) | **54× / 64× / 71×** | **`+13.7 MiB` RAM** (`64.4 MiB` `VmHWM`) | `2.1–2.8 min` / `26.3–34.8 min` *(64C NVMe: ~4–8 s / ~50–90 s)* |
| **Streaming `filter_smiles_file`** (`1M` lines, `\|E\|=100`, `τ=0.50 / 0.70 / 0.85`) | `2.19 / 2.39 / 2.07 s` (`418k–484k mol/s`) | **49×–57×** | **`+14.2 MiB` RAM** (`64.8 MiB` `VmHWM`) | `2.8–3.2 min` / `34.4–39.9 min` |
| **Streaming `filter_smiles_file`** (`1M` lines, `\|E\|=1000`, `τ=0.50 / 0.70 / 0.85`) | `2.15 / 2.86 / 2.40 s` (`350k–465k mol/s`) | **61×–81×** | **`+15.8 MiB` RAM** (`66.5 MiB` `VmHWM`) | `2.9–3.8 min` / `35.9–47.6 min` |
| **Sharded `Full` Query** (`1M` mols, `\|E\|=10`, `τ=0.70 / 0.85`) | `10.91 / 2.88 ms` (`6.17% / 2.25%` disk read) | **10,271× / 38,931×** | **`+5.6 MiB` RAM**; `720.7 B/mol` (`57.7 / 720.7 GB`) | `0.87 / 0.23 s` (80M) / `10.9 / 2.9 s` (1B) |
| **Sharded `Full` Query** (`1M` mols, `\|E\|=100`, `τ=0.50 / 0.70 / 0.85`) | `95.2 / 60.2 / 23.1 ms` (`6.59%` read @ `0.85`) | **1,233× / 1,950× / 5,090×** | build `2.67 s` (`375k mol/s`) | `1.8–7.6 s` (80M) / `23–95 s` (1B) |
| **Sharded `Compact` Query** (`1M` mols, `\|E\|=10`, `τ=0.70 / 0.85`) | `11.20 / 6.39 ms` (`13.8% / 8.0%` disk read) | **10,001× / 17,543×** | **`+6.2 MiB` RAM**; **`280.0 B/mol`** (`22.4 / 280.0 GB`) | `0.90 / 0.51 s` (80M) / `11.2 / 6.4 s` (1B) |
| **Sharded `Compact` Query** (`1M` mols, `\|E\|=100`, `τ=0.50 / 0.70 / 0.85`) | `93.0 / 57.3 / 30.2 ms` (`11.9%` read @ `0.85`) | **1,262× / 2,047× / 3,882×** | build `1.77 s` (`564k mol/s`) | `2.4–7.4 s` (80M) / `30–93 s` (1B) |
| **In-Memory `TanimotoIndex.filter_library`** (`N=100k`, `\|E\|=10 / 100 / 500`, `τ=0.85`) | `0.023 / 0.163 / 0.868 ms` | **2,815× / 4,161× / 3,921×** | *(τ=0.70: **442× / 572× / 827×**)* | — |

### Large-Scale Continuous Parity Verification (`3.50B` Live-RDKit Pairs)

Beyond Lean 4 formal proofs, the full SMILES → Morgan → Tanimoto/Exclusion stack was continuously differentially verified bit-for-bit against live RDKit `2026.09.3` across **`3,499,258,505` (`3.50B`) pairs** (`benchmarks/verify_1b_parity.py`, `benchmarks/parity_1b_results.json`) with **`0` mismatches (`0 ULP`, `0 FN`, `0 FP`)**:

| Verification Campaign | Molecules / Corpus | Pairs Verified | Engine Coverage | Mismatches |
|---|---|---:|---|---:|
| **Suite A — Exhaustive 0-ULP Float64 Tanimoto** (`verify_1b_parity.py`) | `50,000` canonical-unique valid SMILES (`30,185` canon, `12,450` random non-canon, `7,313` Kekule, `52` exotics; `97.54%` native Rust) | **`1,249,975,000`** *(all `50k×49,999/2` unordered pairs)* | `morgan_fingerprints` (`r=1,2,3`), `TanimotoIndex.bulk_similarity` (`opt` 44.6× faster live + `5.05M` `algo_1t`), `threshold_search` (`600`), `topk_search` (`400`) | **`0`** (`max_abs_err = 0.0`, `0 ULP`) |
| **Suite B — Billion-Scale Exclusion Parity** (`verify_1b_parity.py`) | `50,000` unique SMILES × `\|E\|=1,000` (`25` configs) | **`2,000,000,000`** | `filter_smiles_file` (`opt_mt`/`algo_1t`, `≥`/`>`, `τ=0.50/0.70/0.85`), 5-shard `ShardedTanimotoLibrary` (`full` & `compact`), `TanimotoIndex.filter_library`, `r=1/1024b` & `r=3/2048b` | **`0`** (`0 FN`, `0 FP`) |
| **Red-Team Adversarial Chemistry Fuzz** (independent campaign) | `70,062` adversarial synthetic & mutated SMILES (`40,037` hard fused/bridged/spiro/charged/macrocycle/directional-`[H]` valid + `30,025` wild mutations) | **`249,283,505`** | `80.07M` float64 bulk pairs + `160.15M` streaming/sharded/in-memory exclusion pairs (`±1 ULP`) + `4.06M` `sphere_exclude` vs `LeaderPicker` + `5.00M` regression | **`0`** (`0 FALSE_OK`, `0 FALSE_INV`, `0 FN`, `0 FP`) |
| **Combined Live-RDKit Total** | — | **`3,499,258,505`** | All engines (`algo` 1T & `opt` MT) | **`0`** |

## Development & Verification

```bash
# Run Rust unit, differential, and randomized stress tests (49 suites: MCES + Tanimoto + Exclusion + SMILES + Morgan + Scale)
cd rust && cargo test --release

# Verify all 208 Lean 4 headline theorems (73 MCES + 76 Tanimoto/Exclusion + 39 Morgan + 20 MorganProgressive) and kernel axioms
lake clean && lake build && lake env lean VerifyAxioms.lean

# Reproduce the Tanimoto, Exclusion, End-to-End Morgan/SMILES, Billion-Scale, and 3.25B-Pair Parity RDKit suites
python benchmarks/bench_tanimoto.py --quick
python benchmarks/bench_tanimoto_exclude.py
python benchmarks/bench_morgan_e2e.py
python benchmarks/bench_scale_exclude.py
python benchmarks/verify_1b_parity.py
```

## License

Licensed under the [GNU General Public License v3.0 or later (GPL-3.0-or-later)](LICENSE).
