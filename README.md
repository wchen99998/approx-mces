# Approx-MCES

Fast, certified approximate (and anytime-exact) solver for **weighted Maximum Common Edge Subgraph (MCES) distance** and **Bond-Johnson MCES similarity**, compatible with `myopic-mces 1.2.2` (Kretschmer et al.), together with a **provably exact, 0-ULP RDKit-compatible Tanimoto similarity & exclusion engine** delivering **100×–4,350× speedups over RDKit**.

Both engines run as a zero-dependency native Rust library called from Python, with all algorithmic soundness, monotonicity, pruning, and exactness guarantees formally verified in Lean 4 (**149 theorems**, `0 sorry`, standard axioms only).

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

`approx-mces` also provides a high-performance **exact Tanimoto similarity engine** for molecular fingerprints (RDKit `ExplicitBitVect`/`SparseBitVect`, NumPy bit arrays, or zero-copy packed `uint64` buffers), matching RDKit **bit-for-bit (0 ULP, including `T(∅, ∅) = 0.0`)** across pairwise, bulk 1-to-N, all-pairs, threshold screening, Top-K search, cross-set exclusion, and greedy sphere exclusion (`LeaderPicker`).

### Method Overview (Tanimoto)

All algorithmic pruning, exclusion, and bulk accumulation invariants are formally verified in Lean 4 (`ApproxMces/Tanimoto{Core,Metric,Pruning,Bulk,Exclude}.lean`) before layering hardware optimizations:

1. **Exact integer/rational arithmetic**: Division-free rational cross-multiplication (`c * q >= p * (a + b - c)` and strict `>` via `minInterGt_iff`), exact rational Top-K heap ordering, and 0-ULP tight IEEE-754 boundary thresholds (`TanimotoCore.lean`, `TanimotoExclude.lean`).
2. **Popcount-bucketed positional prefix inverted index**: Ascending document-frequency bit permutation (`bitPerm_tanimoto_invariant`), tight Swamidass-Baldi popcount windows, positional prefix posting lists sorted by descending remaining bits with exact early stop, and Best-First popcount-bucket Top-K termination (`TanimotoPruning.lean`).
3. **Multi-stage candidate pruning**: 128-bit parity OR-fold collision-slack upper bounds, Lipkus triangle-inequality multi-pivot bounds, and word-granular two-sided Hamming-budget early stop (`TanimotoMetric.lean`, `TanimotoPruning.lean`, `TanimotoBulk.lean`).
4. **Frequency-ordered hybrid CSA + sparse bulk engine**: Splits high-frequency bits into cache-tiled transposed bit-planes accumulated via a vertical 3:2 Carry-Save Adder (CSA) and rare bits into tiled CSR posting lists — proven work-optimal over arbitrary bit-frequency distributions (`TanimotoBulk.lean`).
5. **Short-circuit threshold exclusion & greedy sphere exclusion**: Cross-set exclusion (`has_match`, `exclude_similar`) aborts on the very first verified witness in Best-First bucket or tile-by-tile CSA order (`shortCircuit_witness_exact`), while greedy sequential sphere exclusion (`sphere_exclude`) maintains exact incremental CSA / sorted-prefix + inline 64-bit OR-fold pruning with guaranteed pairwise separation, sequential coverage, and duplicate-free output (`TanimotoExclude.lean`).
6. **Semantics-preserving SIMD & parallelism (`backend="opt"`, default)**: Runtime-dispatched AVX-512 (`VPOPCNTDQ`, 512-bit `vpternlogq` CSA, exact `vdivpd`, `i32x16` Top-K filter) with AVX2/scalar fallbacks and a zero-dependency persistent thread pool. Set `backend="algo"` to run the pure scalar 1T Lean-verified algorithm directly.

### Usage (Tanimoto)

```python
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from approx_mces import (
    TanimotoIndex,
    tanimoto_similarity,
    bulk_tanimoto,
    exclude_similar,
    sphere_exclude,
)

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in ["CCO", "CC=O", "c1ccccc1", "c1ccccc1O"]]

# Stateless pairwise and 1-to-N bulk similarity (RDKit bit-for-bit exact)
sim = tanimoto_similarity(fps[0], fps[1])
scores = bulk_tanimoto(fps[0], fps)

# Pre-indexed database for repeated bulk, threshold, Top-K, and cross-set exclusion
index = TanimotoIndex.from_rdkit(fps)
all_scores = index.bulk_similarity(fps[0])                          # 1-to-N exact float64 array
hit_ids, hit_scores = index.threshold_search(fps[0], threshold=0.7) # exact T >= 0.7
top_ids, top_scores = index.topk_search(fps[0], k=10)               # exact Top-K descending
has_nbr = index.has_match(fps[0], threshold=0.7)                    # first-witness short-circuit
keep_ids = index.exclude_similar(fps, threshold=0.7)                # candidates with no match >= 0.7

# Cross-set exclusion and greedy sequential sphere exclusion (RDKit LeaderPicker semantics)
kept_cross = exclude_similar(fps, fps[:2], threshold=0.7)           # supports strict=True & return_mask=True
kept_diverse = sphere_exclude(fps, threshold=0.7)                   # pairwise T < 0.7, maximal coverage
```

Batch variants (`tanimoto_pairwise_batch`, `all_pairs_tanimoto`, `index.batch_threshold_search`, `index.batch_topk_search`, `index.batch_has_match`, `index.all_pairs_threshold`, `exclude_similar`, `sphere_exclude`) accept `threads=0` (auto multi-thread) or `threads=1`, and bulk/all-pairs functions accept an optional pre-allocated `out=` `float64` buffer for zero-allocation reuse.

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

## Development & Verification

```bash
# Run Rust unit, differential, and randomized stress tests (15 suites: MCES + Tanimoto + Exclusion)
cd rust && cargo test --release

# Verify all 149 Lean 4 headline theorems (73 MCES + 76 Tanimoto) and kernel axioms
lake clean && lake build && lake env lean VerifyAxioms.lean

# Reproduce the Tanimoto & Exclusion RDKit benchmark suites (use --mode full for full tables)
python benchmarks/bench_tanimoto.py --quick
python benchmarks/bench_tanimoto_exclude.py
```

## License

Licensed under the [GNU General Public License v3.0 or later (GPL-3.0-or-later)](LICENSE).
