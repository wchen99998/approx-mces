/-
  VerifyAxioms.lean

  Kernel axiom audit for all headline theorems across all 5 modules of ApproxMces.
  Run via: `lake env lean VerifyAxioms.lean`

  Verifies zero `sorryAx`, zero custom axioms, and zero `Lean.ofReduceBool` / `Lean.trustCompiler`.
-/

import ApproxMces

-- Module 1: GraphModel (Core Molecular Graph, Overlap Duality & Metric Properties)
#print axioms ApproxMces.absDiff_add_two_min
#print axioms ApproxMces.absDiff_swap_le
#print axioms ApproxMces.twoCost_overlap_duality
#print axioms ApproxMces.twoCost_even
#print axioms ApproxMces.twoCost_symm
#print axioms ApproxMces.twoCost_comp_triangle
#print axioms ApproxMces.mcesDist_even
#print axioms ApproxMces.mcesDist_symm
#print axioms ApproxMces.mcesDist_self
#print axioms ApproxMces.mcesDist_triangle
#print axioms ApproxMces.mcesDist_zero_of_iso

-- Module 2: ExactReduction (Pillar 1: Static Pruning, Factorization & Cut Stability)
#print axioms ApproxMces.unmatchable_edge_pruning
#print axioms ApproxMces.isolated_vertex_elimination
#print axioms ApproxMces.label_disjoint_factorization
#print axioms ApproxMces.edge_cut_lipschitz_sandwich
#print axioms ApproxMces.fragment_stitching_upper_bound

-- Module 3: LocalFrameBound (Pillar 2: α-Split Star Bounds, Conditional Monotonicity & Local Frame)
#print axioms ApproxMces.alpha_star_splitting_identity
#print axioms ApproxMces.deg_le_localStar
#print axioms ApproxMces.degBound_le_symmStarBound
#print axioms ApproxMces.alphaStarBound_le_mces
#print axioms ApproxMces.exact_frame_decomposition
#print axioms ApproxMces.condLowerBound_sound
#print axioms ApproxMces.condUpperBound_sound
#print axioms ApproxMces.condLowerBound_exact_of_complete
#print axioms ApproxMces.condLowerBound_monotone_map
#print axioms ApproxMces.condLowerBound_monotone_unmap
#print axioms ApproxMces.local_frame_matrix_invariance

-- Module 4: ConvergentHierarchy (Pillar 3: Monotone Convergence, Certification & Symmetry Quotient)
#print axioms ApproxMces.frontier_inv_init
#print axioms ApproxMces.frontier_global_sandwich
#print axioms ApproxMces.frontier_empty_exact
#print axioms ApproxMces.zero_gap_instant_exact
#print axioms ApproxMces.anytime_epsilon_certificate
#print axioms ApproxMces.myopic_threshold_sound
#print axioms ApproxMces.frontier_inv_step
#print axioms ApproxMces.frontier_monotone_step
#print axioms ApproxMces.level_hierarchy_monotone
#print axioms ApproxMces.finite_exact_convergence
#print axioms ApproxMces.twoCost_transportByAut
#print axioms ApproxMces.automorphism_orbit_pruning

-- Module 5: ExactArithmetic (Pillar 4: Doubled-Integer Grid, 1D Sorting Optimality & Bitmasks)
#print axioms ApproxMces.doubledWeight_bounds
#print axioms ApproxMces.bond_johnson_num_antitone
#print axioms ApproxMces.rearrangement_l1_optimal
#print axioms ApproxMces.rearrangement_l1_optimal_desc
#print axioms ApproxMces.bitvec64_edge_compat_iff
#print axioms ApproxMces.bitvec64_frame_skip_iff
#print axioms ApproxMces.bitvec8_simd_bond_exact
