# Approx-MCES: Formally Verified Provably Convergent Approximation for Weighted MCES Distance

A zero-dependency Lean 4 (`v4.36.0`) formalization adapting the four architectural pillars of [`tautomer-pub`](/workspace/tautomer-pub) (exact static factorization, separation-logic local-frame invariance, order-invariant worklist certification with symmetry quotients, and bit-exact integer/SIMD primitives) to **weighted Maximum Common Edge Subgraph (MCES) distance** (Myopic-MCES / Kretschmer et al.).

## Key Proposals & Mathematical Guarantees

1. **Exact Static Reduction, Component Factorization & Cut-Budget Stability (`ApproxMces/ExactReduction.lean`)**
   - **Exact Unmatchable-Edge Pruning** (`unmatchable_edge_pruning`): Deleting bonds whose unordered endpoint element pair does not exist in the partner molecule shifts `mcesDist` by their exact weight sum with zero error.
   - **Exact Isolated-Vertex Elimination** (`isolated_vertex_elimination`): Dropping degree-0 atoms leaves `mcesDist` strictly invariant.
   - **Exact Label-Disjoint Component Factorization** (`label_disjoint_factorization`): On label-disjoint block graphs $A_1 \sqcup B_1$ and $A_2 \sqcup B_2$, `mcesDist` factorizes strictly additively ($d(A_1 \sqcup B_1, A_2 \sqcup B_2) = d(A_1, A_2) + d(B_1, B_2)$).
   - **Exact Edge-Cut Lipschitz Stability Sandwich** (`edge_cut_lipschitz_sandwich`): Deleting any edge cut-set $(B_1, B_2)$ with weight $\Delta = w(B_1) + w(B_2)$ perturbs `mcesDist` by at most $\Delta$ in either direction, converging to exactness as $\Delta \to 0$.
   - **Fragment-Stitching Upper Bound with Cross-Edge Recovery** (`fragment_stitching_upper_bound`): Stitching local fragment bijections produces a valid global bijection that recovers matched bridge bonds across cuts.

2. **Generalized $\alpha$-Split Star Bounds & Separation-Logic Conditional Local-Frame Bounds (`ApproxMces/LocalFrameBound.lean`)**
   - **Exact $\alpha$-Splitting Identity** (`alpha_star_splitting_identity`): Any label-pair split $\alpha(a, b) + \alpha(b, a) = K$ yields an exact star decomposition $2 \cdot \mathrm{globalStarCost}(\alpha, \pi) = K \cdot \mathrm{twoCost}(\pi)$, generalizing Kretschmer's symmetric `bound2` ($K=2, \alpha \equiv 1$) to heteroatom-concentrated splits (`SplitWeight.byHeavyAtom`) that charge 100% of hetero-bond costs to rarer heteroatoms.
   - **Strict Dominance Chain** (`degBound_le_symmStarBound`, `alphaStarBound_le_mces`): $\text{bound1} \le \text{bound2} \le \sup_\alpha L_{\mathrm{star}}(\alpha) \le d_{\mathrm{MCES}}$.
   - **Conditional Local-Frame Bound** (`condLowerBound_sound`, `condUpperBound_sound`): Given committed anchor state $\rho$, boundary edges enter the residual Linear Assignment Problem (LAP) at full weight (no $1/2$ dilution), while free-free edges use the residual $\alpha$-star bound—producing **both** a certified lower bound and a stitched primal upper bound from a single LAP.
   - **Exact Single-Vertex Monotonicity & Completion Exactness** (`condLowerBound_monotone_map`, `condLowerBound_monotone_unmap`, `condLowerBound_exact_of_complete`): Committing any free vertex $u^* \mapsto v^*$ or $u^* \mapsto \bot$ never decreases `condLowerBoundK`, and full commitment hits exact $K \cdot \mathrm{twoCost}(\rho)$.
   - **Separation-Logic Local-Frame Matrix Invariance** (`local_frame_matrix_invariance`): Committing $u^* \mapsto v^*$ leaves both boundary and residual-star LAP matrix entries bit-for-bit invariant for every $(x, y)$ not adjacent to $(u^*, v^*)$, limiting updates to at most $\deg(u^*) + \deg(v^*) \le 8$ rows/columns ($O(n^2)$ warm-started LAP updates instead of $O(n^3)$).

3. **Monotone Convergent Approximation Hierarchy, Anytime Certification & Symmetry Quotient (`ApproxMces/ConvergentHierarchy.lean`)**
   - **Order-Invariant Frontier Soundness & Monotonicity** (`frontier_inv_step`, `frontier_monotone_step`, `frontier_global_sandwich`): Expanding any active node in any pop order with exact bound pruning monotonically tightens $L_t \le L_{t+1} \le K \cdot d_{\mathrm{MCES}} \le K \cdot U_{t+1} \le K \cdot U_t$.
   - **Provable Finite Exact Convergence** (`level_hierarchy_monotone`, `finite_exact_convergence`): The depth-$k$ hierarchy monotonically tightens around $d_{\mathrm{MCES}}$ and converges to exact equality $L_{n_1} = K \cdot d_{\mathrm{MCES}} = K \cdot U_{n_1}$ at $k = n_1$.
   - **Instant Zero-Gap, Anytime $\varepsilon$-Approximation & Myopic-Threshold Certification** (`zero_gap_instant_exact`, `anytime_epsilon_certificate`, `myopic_threshold_sound`).
   - **Exact Automorphism / Terminal-Sibling Orbit Quotient** (`automorphism_orbit_pruning`): Pruning all but one representative per $\mathrm{Aut}_\rho(G_2)$-orbit is 100% lossless.

4. **Doubled-Integer Grid, 1D Sorting Rearrangement Optimality & Bitvector Primitives (`ApproxMces/ExactArithmetic.lean`)**
   - **Exact Half-Integer Doubling** (`doubledWeight_bounds`, `bond_johnson_num_antitone`): RDKit weights $\{1.0, 1.5, 2.0, 3.0\} \mapsto \{2, 3, 4, 6\} \subset \mathbb{N}$ eliminate floating-point drift.
   - **Hardy–Littlewood–Pólya 1D $\ell_1$ Rearrangement Optimality** (`rearrangement_l1_optimal`, `rearrangement_l1_optimal_desc`): Certifies $O(d \log d)$ sorting for optimal 1D star matching.
   - **Bit-Exact `BitVec 64` / `BitVec 8` Primitives** (`bitvec64_edge_compat_iff`, `bitvec64_frame_skip_iff`, `bitvec8_simd_bond_exact`).

## Reproducing the Lean 4 Build & Kernel Axiom Audit

```bash
lake clean && lake build && lake env lean VerifyAxioms.lean
```

All **132 theorems** across 5 zero-dependency modules (**46 headline theorems** audited in `VerifyAxioms.lean`) compile with zero errors, zero warnings, zero `sorryAx`, zero custom axioms, and zero compiler-trust escapes.

## Native Rust Prototype & Python Bindings

Build the zero-dependency Rust shared library (`libapprox_mces.so`) and run unit tests:

```bash
cd rust && RUSTFLAGS="-C target-cpu=native" cargo test --release && RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Invoke from Python (using `python/approx_mces/__init__.py` via `ctypes`):

```python
import sys
sys.path.insert(0, "/workspace/approx-mces/python")
from approx_mces import approx_mces, approx_mces_j

r = approx_mces("CCO", "CC=O", max_nodes=128)
print(r.d_est, r.lb, r.ub, r.status)  # 1.0 1.0 1.0 exact
```

Run the soundness and performance benchmark against `myopic-mces 1.2.2` (HiGHS MILP):

```bash
/workspace/MzKit/.venv/bin/python -u benchmarks/bench_vs_myopic.py
```

