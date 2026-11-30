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

## Development & Verification

```bash
# Run Rust unit & randomized stress tests
cd rust && cargo test --release

# Verify all 73 Lean 4 headline theorems and kernel axioms
lake clean && lake build && lake env lean VerifyAxioms.lean
```

## License

Licensed under the [GNU General Public License v3.0 or later (GPL-3.0-or-later)](LICENSE).
