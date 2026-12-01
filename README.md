# Approx-MCES

Fast, certified approximate (and anytime-exact) solver for **weighted Maximum Common Edge Subgraph (MCES) distance** and **Bond-Johnson MCES similarity**, compatible with `myopic-mces 1.2.2` (Kretschmer et al.).

It runs as a zero-dependency native Rust library called from Python, with its soundness, monotonicity, and ILP-equivalence guarantees formally verified in Lean 4.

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

## Development & Verification

```bash
# Run Rust unit & randomized stress tests
cd rust && cargo test --release

# Verify all 73 Lean 4 headline theorems and kernel axioms
lake clean && lake build && lake env lean VerifyAxioms.lean
```

## License

Licensed under the [GNU General Public License v3.0 or later (GPL-3.0-or-later)](LICENSE).
