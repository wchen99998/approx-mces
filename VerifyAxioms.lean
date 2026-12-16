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

-- Module 6: DualBounds (Square-LAP Exactness, O(1) Reduced-Cost Fixing, Warm-Start LAP, RLT-1 Dual Lifting)
#print axioms ApproxMces.condCell_le_unmap_sum
#print axioms ApproxMces.square_lap_exact
#print axioms ApproxMces.square_dual_to_canonical
#print axioms ApproxMces.condDual_weak_duality
#print axioms ApproxMces.reduced_cost_fixing_map
#print axioms ApproxMces.reduced_cost_fixing_unmap
#print axioms ApproxMces.reduced_cost_prune_sound_map
#print axioms ApproxMces.reduced_cost_prune_sound_unmap
#print axioms ApproxMces.incremental_dual_repair_feasible
#print axioms ApproxMces.incremental_dual_restrict_feasible
#print axioms ApproxMces.antisym_star_cancellation
#print axioms ApproxMces.antisym_dual_bound_sound
#print axioms ApproxMces.dual_slack_lift_monotone
#print axioms ApproxMces.sparse_tilted_star_eq_neighbors
#print axioms ApproxMces.tilted_reduced_cost_fixing_map
#print axioms ApproxMces.tilted_reduced_cost_fixing_unmap

-- Module 7: EquivAndBounds (Parity, Sibling Swap, OptCoverInv, Stitched UB, ILP Equiv, Clamped bound0)
#print axioms ApproxMces.twoCost_div_four_of_even_weights
#print axioms ApproxMces.mcesDist_div_four_of_even_weights
#print axioms ApproxMces.terminal_sibling_swap_is_aut
#print axioms ApproxMces.optCover_init
#print axioms ApproxMces.optCover_global_sandwich
#print axioms ApproxMces.optCover_step_complete
#print axioms ApproxMces.stitchedUpperBound_sound
#print axioms ApproxMces.stitchedUpperBound_exact_of_complete
#print axioms ApproxMces.running_hierarchy_monotone_and_exact
#print axioms ApproxMces.ilp_equiv_partial_bij
#print axioms ApproxMces.bound0_clamped_sound

-- Module 8: TanimotoCore (Exact RDKit Spec, Division-Free Arithmetic & Bit-Permutation Invariance)
#print axioms ApproxMces.inclusion_exclusion
#print axioms ApproxMces.symDiff_add_two_inter
#print axioms ApproxMces.tanimoto_eq_one_iff
#print axioms ApproxMces.tanimoto_cross_mul_iff
#print axioms ApproxMces.tanimoto_cross_mul_gt_iff
#print axioms ApproxMces.tanimotoGe_pos_iff
#print axioms ApproxMces.minInter_iff
#print axioms ApproxMces.minInterGt_iff
#print axioms ApproxMces.tanimoto_hamming_budget_iff
#print axioms ApproxMces.hamming_budget_minInter_iff
#print axioms ApproxMces.tanimoto_order_cross_mul_iff
#print axioms ApproxMces.tanimoto_order_lt_cross_mul_iff
#print axioms ApproxMces.tanimotoLe_trans
#print axioms ApproxMces.bitPerm_tanimoto_invariant
#print axioms ApproxMces.dedup_tanimoto_eq

-- Module 9: TanimotoMetric (Lipkus Tanimoto Triangle Inequality & Multi-Pivot Pruning)
#print axioms ApproxMces.tanimotoDist_self_zero
#print axioms ApproxMces.tanimotoDist_eq_zero_iff
#print axioms ApproxMces.tanimotoDist_symm
#print axioms ApproxMces.tanimotoDist_add_tanimoto_eq_den
#print axioms ApproxMces.lipkus_triangle_inequality
#print axioms ApproxMces.lipkus_reverse_triangle_inequality
#print axioms ApproxMces.pivot_tanimoto_diff_bound
#print axioms ApproxMces.pivot_threshold_prune_sound
#print axioms ApproxMces.multi_pivot_threshold_prune_sound
#print axioms ApproxMces.pivot_topk_prune_sound

-- Module 10: TanimotoPruning (Swamidass-Baldi, Positional Prefix, OR-Fold, Block-Popcount, Early Stop, Unified Pipeline)
#print axioms ApproxMces.cardinality_upper_bound
#print axioms ApproxMces.popcount_window_necessary
#print axioms ApproxMces.popcount_window_prune_sound
#print axioms ApproxMces.popcount_bucket_topk_stop
#print axioms ApproxMces.universal_min_inter
#print axioms ApproxMces.positional_prefix_filter_complete
#print axioms ApproxMces.threshold_prefix_index_complete
#print axioms ApproxMces.prefix_r_overlap_necessary
#print axioms ApproxMces.block_popcount_min_sum_bound
#print axioms ApproxMces.block_popcount_l1_duality
#print axioms ApproxMces.block_popcount_prune_sound
#print axioms ApproxMces.orFold_collision_slack_bound
#print axioms ApproxMces.orFold_prune_sound
#print axioms ApproxMces.suffix_early_stop_sound
#print axioms ApproxMces.hamming_early_stop_sound
#print axioms ApproxMces.hamming_early_stop_minInter_sound
#print axioms ApproxMces.unified_threshold_pipeline_exact

-- Module 11: TanimotoBulk (Packed BitVec 64, Occupancy Skip, OR-Fold64/128, CSA Bit-Plane Tree, CSR Hybrid & Optimality)
#print axioms ApproxMces.packed_popcount_exact
#print axioms ApproxMces.packed_inter_exact
#print axioms ApproxMces.packed_symDiff_exact
#print axioms ApproxMces.word_occupancy_skip_exact
#print axioms ApproxMces.query_nonzero_words_exact
#print axioms ApproxMces.packed_orFold64_bound
#print axioms ApproxMces.packed_orFold128_bound
#print axioms ApproxMces.word_prefix_hamming_early_stop
#print axioms ApproxMces.csa_halfAdder_exact
#print axioms ApproxMces.csa_fullAdder_exact
#print axioms ApproxMces.csaFullCarryFast_eq
#print axioms ApproxMces.bitSliced_addPlane_exact
#print axioms ApproxMces.bitSliced_addTwoPlanes_csa_exact
#print axioms ApproxMces.bitPlane_csa_bulk_exact
#print axioms ApproxMces.bitPlane_zero_skip_exact
#print axioms ApproxMces.postingList_accum_exact
#print axioms ApproxMces.hybrid_freq_split_bulk_exact
#print axioms ApproxMces.allPairs_hybrid_outerProduct_exact
#print axioms ApproxMces.allPairs_symmetry_diag_and_zero
#print axioms ApproxMces.rowPerm_and_dedup_exact
#print axioms ApproxMces.freq_ordered_split_optimal

-- Module 12: TanimotoExclude (Cross-Set Existential Short-Circuit & Greedy Sphere Exclusion)
#print axioms ApproxMces.minInterMode_iff
#print axioms ApproxMces.strict_popcount_window_necessary
#print axioms ApproxMces.strict_universal_min_inter
#print axioms ApproxMces.bitPerm_tanimotoMatches_invariant
#print axioms ApproxMces.exists_neighbor_above_iff
#print axioms ApproxMces.shortCircuit_witness_exact
#print axioms ApproxMces.exclusion_pipeline_exact
#print axioms ApproxMces.exclusion_edge_cases
#print axioms ApproxMces.greedySphere_diversity
#print axioms ApproxMces.greedySphere_maximal_coverage
#print axioms ApproxMces.greedySphere_nodup
#print axioms ApproxMces.greedySphere_pruned_oracle_equiv
#print axioms ApproxMces.greedySphere_bitPerm_invariant

-- Module 13: MorganRing (O(V+E) Non-Bridge Cycle Characterization & Tarjan Cut Criterion)
#print axioms ApproxMces.edge_in_cycle_iff_not_bridge
#print axioms ApproxMces.atom_in_cycle_iff_nonbridge
#print axioms ApproxMces.leaf_edge_is_bridge
#print axioms ApproxMces.leaf_not_in_cycle
#print axioms ApproxMces.leaf_incident_edge_not_in_cycle
#print axioms ApproxMces.backedge_endpoints_in_cycle
#print axioms ApproxMces.bridge_iff_unique_cut_edge
#print axioms ApproxMces.isNonBridge_iso_invariant
#print axioms ApproxMces.isInRing_iso_invariant

-- Module 14: MorganFingerprint (Exact RDKit 2026.09.3 Hashing, BitVec Bond-Masks, Saturation, Iso & Perm/Fold128 Fusion)
#print axioms ApproxMces.sortedHash_perm_invariant
#print axioms ApproxMces.any_sort_hash_eq
#print axioms ApproxMces.bondMask_union_exact
#print axioms ApproxMces.bondMaskW_exact
#print axioms ApproxMces.bondMaskW_eq_iff_bondBall_eq
#print axioms ApproxMces.bondMask_u64_exact
#print axioms ApproxMces.bondMask_u128_exact
#print axioms ApproxMces.bondBall_iff_edgeDist
#print axioms ApproxMces.bondBall_monotone
#print axioms ApproxMces.bondMask_monotone_and
#print axioms ApproxMces.bondBall_succ_determined_by_prev
#print axioms ApproxMces.isolated_atom_exact
#print axioms ApproxMces.bondMask_collision_propagates
#print axioms ApproxMces.deadAtom_stationary_exact
#print axioms ApproxMces.bondMask_r1_eq_implies_saturated
#print axioms ApproxMces.rdkit_dead_at_r1_never_novel
#print axioms ApproxMces.morgan_empty_mol_zero
#print axioms ApproxMces.rdkitInitInv_iso_invariant
#print axioms ApproxMces.bondBall_iso_invariant
#print axioms ApproxMces.morganInv_iso_invariant
#print axioms ApproxMces.morgan_iso_invariant
#print axioms ApproxMces.tanimoto_morgan_iso_invariant
#print axioms ApproxMces.div64_eq_shr6
#print axioms ApproxMces.mod64_eq_and63
#print axioms ApproxMces.morgan_fold_pow2_mask_exact
#print axioms ApproxMces.morgan_direct_pack_exact
#print axioms ApproxMces.morgan_graph_direct_pack_exact
#print axioms ApproxMces.morgan_perm_fusion_exact
#print axioms ApproxMces.morgan_perm_fusion_tanimoto_exact
#print axioms ApproxMces.rdkit_reference_vectors_exact

-- Module 15: MorganProgressive (Union-Mask Progressive Early Abort, Shared-Bitset & Sharded Billion-Scale Exclusion)
#print axioms ApproxMces.packed_diff_exact
#print axioms ApproxMces.morgan_round_monotone
#print axioms ApproxMces.isNovelBall_antitone
#print axioms ApproxMces.morgan_round_growth_bound
#print axioms ApproxMces.morgan_r0_popcount_le_atoms
#print axioms ApproxMces.morgan_popcount_le_radius_atoms
#print axioms ApproxMces.unionMask_eq_active_union
#print axioms ApproxMces.packedUnionMask_exact
#print axioms ApproxMces.empty_ref_never_matches_active
#print axioms ApproxMces.empty_active_set_never_matches
#print axioms ApproxMces.unionMask_miss_lower_bound
#print axioms ApproxMces.unionMask_inter_upper_bound
#print axioms ApproxMces.unionMask_progressive_prune_sound
#print axioms ApproxMces.morgan_unionMask_early_abort_sound
#print axioms ApproxMces.popcount_progressive_prune_sound
#print axioms ApproxMces.atomCount_upper_bound_prune_sound
#print axioms ApproxMces.shared_excluded_skip_exact
#print axioms ApproxMces.packed_shared_excluded_exact
#print axioms ApproxMces.sharded_library_filter_exact
#print axioms ApproxMces.contiguous_shards_order_exact
