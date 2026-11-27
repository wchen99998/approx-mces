/-
  ApproxMces/EquivAndBounds.lean

  Formal Soundness & Exact-Equivalence Closures:
  1. Even-Parity Divisibility (`twoCost_div_four_of_even_weights`,
     `mcesDist_div_four_of_even_weights`): certifies free +1 parity ceiling on non-aromatic pairs.
  2. Exact Terminal-Sibling Swap Automorphism (`terminal_sibling_swap_is_aut`):
     transposing two free degree-1 leaves with identical `(parent, label, bond_weight)`
     is ALWAYS a valid `FixesAnchor` `MolIso`, whether `parent` is free or committed.
  3. Unified Optimal-Cover Frontier Invariant (`OptCoverInv`, `optCover_global_sandwich`,
     `optCover_step_complete`): simultaneously certifies orbit pruning, O(1) reduced-cost
     pruning, conditional lower-bound pruning, and Myopic-MCES threshold pruning in
     arbitrary best-first expansion order.
  4. Genuine LAP-Stitched Primal Upper Bound & Running-Incumbent Convergence
     (`stitchedUpperBound_sound`, `running_hierarchy_monotone_and_exact`):
     replaces vacuous depth-0 `natMin` UB with genuine conditional-LAP stitched UB,
     proving monotone convergence to exact `mcesDist` at `k = n₁`.
  5. Exact Equivalence with `myopic-mces 1.2.2` Edge-Variable ILP (`ilp_equiv_partial_bij`):
     proves that Kretschmer et al.'s `build_ilp` (edge variables `c_{e1,e2}` + incidence
     constraint (5)) has minimum objective identically equal to `mcesDist G₁ G₂`.
  6. Unconditional Clamped `bound0` Soundness (`bound0_clamped_sound`):
     proves `min (4 * ((pos - (f₁ - 1)) + (neg - (f₂ - 1)))) (twoW G₁ + twoW G₂) ≤ mcesDist G₁ G₂`
     unconditionally via cut-connectedness induction (closing the unclamped `bound0 > W₁ + W₂` bug).

  Zero external dependencies (no Mathlib), zero `sorryAx`, zero custom axioms.
-/

import ApproxMces.GraphModel
import ApproxMces.ExactReduction
import ApproxMces.LocalFrameBound
import ApproxMces.ConvergentHierarchy
import ApproxMces.ExactArithmetic
import ApproxMces.DualBounds

namespace ApproxMces

/-! ## 1. Even-Parity Divisibility for Non-Aromatic Molecular Graphs -/

theorem sumFin_div_two {n : Nat} (f : Fin n → Nat) (heven : ∀ i, ∃ k, f i = 2 * k) :
    ∃ k, sumFin n f = 2 * k := by
  induction n with
  | zero => exact ⟨0, rfl⟩
  | succ n ih =>
    obtain ⟨k1, hk1⟩ := ih (fun i => f i.castSucc) (fun i => heven i.castSucc)
    obtain ⟨k2, hk2⟩ := heven ⟨n, Nat.lt_succ_self n⟩
    refine ⟨k1 + k2, ?_⟩
    simp only [sumFin]; omega

/-- Headline Theorem: If all bond weights in `G₁` and `G₂` are even (e.g., standard non-aromatic
    RDKit bonds `{2, 4, 6}`), then `twoCost G₁ G₂ π` is divisible by 4 for EVERY `π`. -/
theorem twoCost_div_four_of_even_weights {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (he1 : ∀ u v, ∃ k, G₁.w u v = 2 * k)
    (he2 : ∀ u v, ∃ k, G₂.w u v = 2 * k)
    (π : PartialBij G₁ G₂) :
    ∃ k, twoCost G₁ G₂ π = 4 * k := by
  have hd := twoCost_overlap_duality G₁ G₂ π
  have hw1 : ∃ k, twoW G₁ = 4 * k := by
    let M : Fin n₁ → Fin n₁ → Nat := fun u v => G₁.w u v / 2
    have hM_eq : ∀ u v, G₁.w u v = 2 * M u v := by
      intro u v; obtain ⟨k, hk⟩ := he1 u v; dsimp only [M]; omega
    have hsym : ∀ u v, M u v = M v u := by
      intro u v; dsimp only [M]; rw [G₁.symm]
    have hdiag : ∀ u, M u u = 0 := by
      intro u; dsimp only [M]; rw [G₁.loopless]
    obtain ⟨k, hk⟩ := sumFin_symm_loopless_even M hsym hdiag
    refine ⟨k, ?_⟩
    have hsum : twoW G₁ = 2 * sumFin n₁ (fun u => sumFin n₁ (fun v => M u v)) := by
      unfold twoW wdeg
      rw [← sumFin_mul_left]; apply sumFin_congr; intro u
      rw [← sumFin_mul_left]; apply sumFin_congr; intro v
      exact hM_eq u v
    omega
  have hw2 : ∃ k, twoW G₂ = 4 * k := by
    let M : Fin n₂ → Fin n₂ → Nat := fun u v => G₂.w u v / 2
    have hM_eq : ∀ u v, G₂.w u v = 2 * M u v := by
      intro u v; obtain ⟨k, hk⟩ := he2 u v; dsimp only [M]; omega
    have hsym : ∀ u v, M u v = M v u := by
      intro u v; dsimp only [M]; rw [G₂.symm]
    have hdiag : ∀ u, M u u = 0 := by
      intro u; dsimp only [M]; rw [G₂.loopless]
    obtain ⟨k, hk⟩ := sumFin_symm_loopless_even M hsym hdiag
    refine ⟨k, ?_⟩
    have hsum : twoW G₂ = 2 * sumFin n₂ (fun u => sumFin n₂ (fun v => M u v)) := by
      unfold twoW wdeg
      rw [← sumFin_mul_left]; apply sumFin_congr; intro u
      rw [← sumFin_mul_left]; apply sumFin_congr; intro v
      exact hM_eq u v
    omega
  have hov : ∃ k, twoOverlap G₁ G₂ π = 2 * k := by
    apply sumFin_symm_loopless_even
    · intro u₁ u₂
      cases π.fwd u₁ <;> cases π.fwd u₂ <;> simp [G₁.symm, G₂.symm]
    · intro u
      cases π.fwd u <;> simp [G₁.loopless, G₂.loopless]
  obtain ⟨k1, hk1⟩ := hw1
  obtain ⟨k2, hk2⟩ := hw2
  obtain ⟨ko, hko⟩ := hov
  refine ⟨k1 + k2 - ko, ?_⟩
  omega

/-- Corollary: `mcesDist G₁ G₂` is divisible by 4 on non-aromatic graphs (certifying +1 parity ceiling on `lb_2`). -/
theorem mcesDist_div_four_of_even_weights {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (he1 : ∀ u v, ∃ k, G₁.w u v = 2 * k)
    (he2 : ∀ u v, ∃ k, G₂.w u v = 2 * k) :
    ∃ k, mcesDist G₁ G₂ = 4 * k := by
  obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
  rw [← hπ]
  exact twoCost_div_four_of_even_weights G₁ G₂ he1 he2 π

/-! ## 2. Exact Terminal-Sibling Swap Automorphism (`terminal_sibling_swap_is_aut`) -/

/-- Headline Theorem: Transposing two distinct free degree-1 leaves `v₁, v₂` sharing the same
    `(parent, label, bond_weight)` is ALWAYS a valid `FixesAnchor ρ φ` graph automorphism
    (both when `parent` is free AND when `parent` is committed)! -/
theorem terminal_sibling_swap_is_aut {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (v₁ v₂ p : Fin n₂) (hne : v₁ ≠ v₂)
    (hlab : G₂.label v₁ = G₂.label v₂)
    (hw_pos : 0 < G₂.w v₁ p)
    (hw_eq : G₂.w v₁ p = G₂.w v₂ p)
    (hdeg₁ : ∀ z, z ≠ p → G₂.w v₁ z = 0)
    (hdeg₂ : ∀ z, z ≠ p → G₂.w v₂ z = 0)
    (hfree₁ : ρ.decided₂ v₁ = none)
    (hfree₂ : ρ.decided₂ v₂ = none) :
    ∃ φ : MolIso G₂ G₂, φ.toFun v₁ = v₂ ∧ FixesAnchor ρ φ := by
  have hp1 : p ≠ v₁ := by intro heq; subst heq; rw [G₂.loopless] at hw_pos; omega
  have hp2 : p ≠ v₂ := by intro heq; subst heq; rw [G₂.loopless] at hw_eq; omega
  let φ : MolIso G₂ G₂ := {
    toFun := swapFin v₁ v₂
    invFun := swapFin v₁ v₂
    left_inv := swapFin_invol v₁ v₂
    right_inv := swapFin_invol v₁ v₂
    label_eq := by
      intro x; unfold swapFin
      by_cases h1 : x = v₁
      · subst h1; simp [hlab]
      · by_cases h2 : x = v₂
        · subst h2; simp [h1, hlab]
        · simp [h1, h2]
    weight_eq := by
      intro x y
      unfold swapFin
      by_cases hx1 : x = v₁
      · subst x
        by_cases hy1 : y = v₁
        · subst y; simp [G₂.loopless]
        · by_cases hy2 : y = v₂
          · subst y
            have hv12 : G₂.w v₁ v₂ = 0 := hdeg₁ v₂ (fun h => hp2 h.symm)
            have hv21 : G₂.w v₂ v₁ = 0 := hdeg₂ v₁ (fun h => hp1 h.symm)
            simp [hne.symm, hv12, hv21]
          · simp only [↓reduceIte, hy1, hy2]
            by_cases hyp : y = p
            · subst y; exact hw_eq
            · rw [hdeg₁ y hyp, hdeg₂ y hyp]
      · by_cases hx2 : x = v₂
        · subst x
          by_cases hy1 : y = v₁
          · subst y
            have hv12 : G₂.w v₁ v₂ = 0 := hdeg₁ v₂ (fun h => hp2 h.symm)
            have hv21 : G₂.w v₂ v₁ = 0 := hdeg₂ v₁ (fun h => hp1 h.symm)
            simp [hne.symm, hv12, hv21]
          · by_cases hy2 : y = v₂
            · subst y; simp [hne.symm, G₂.loopless]
            · simp only [hx1, ↓reduceIte, hy1, hy2]
              by_cases hyp : y = p
              · subst y; exact hw_eq.symm
              · rw [hdeg₂ y hyp, hdeg₁ y hyp]
        · by_cases hy1 : y = v₁
          · subst y
            simp only [hx1, hx2, ↓reduceIte]
            rw [G₂.symm x v₁, G₂.symm x v₂]
            by_cases hxp : x = p
            · subst x; exact hw_eq
            · rw [hdeg₁ x hxp, hdeg₂ x hxp]
          · by_cases hy2 : y = v₂
            · subst y
              simp only [hx1, hx2, ↓reduceIte, hy1]
              rw [G₂.symm x v₂, G₂.symm x v₁]
              by_cases hxp : x = p
              · subst x; exact hw_eq.symm
              · rw [hdeg₂ x hxp, hdeg₁ x hxp]
            · simp [hx1, hx2, hy1, hy2]
  }
  refine ⟨φ, by simp [φ, swapFin], ?_⟩
  intro u v hd
  have hb := (ρ.consistent u v).mp hd
  have hv1 : v ≠ v₁ := by intro heq; subst heq; rw [hfree₁] at hb; cases hb
  have hv2 : v ≠ v₂ := by intro heq; subst heq; rw [hfree₂] at hb; cases hb
  simp [φ, swapFin, hv1, hv2]

/-! ## 3. Unified Optimal-Cover Invariant (Orbit + Reduced-Cost + Bound + Threshold Pruning) -/

/-- Optimal-Cover Frontier Invariant (`OptCoverInv`):
    Strengthens `FrontierInv` to simultaneously support exact orbit pruning (which drops
    non-representative twins while keeping at least one optimal extension!), O(1) reduced-cost
    variable fixing, conditional lower-bound pruning, and Myopic-MCES threshold pruning `τ`. -/
structure OptCoverInv {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (F : List (AnchorState G₁ G₂)) (U τ : Nat) : Prop where
  incumbent_sound : mcesDist G₁ G₂ ≤ U
  opt_cover : mcesDist G₁ G₂ < U → mcesDist G₁ G₂ ≤ τ →
    ∃ π : PartialBij G₁ G₂, twoCost G₁ G₂ π = mcesDist G₁ G₂ ∧ ∃ ρ ∈ F, ρ.Extends π

/-- Initial optimal-cover invariant at depth 0. -/
theorem optCover_init {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (U₀ τ : Nat) (hU : mcesDist G₁ G₂ ≤ U₀) :
    OptCoverInv G₁ G₂ [AnchorState.empty G₁ G₂] U₀ τ where
  incumbent_sound := hU
  opt_cover := by
    intro _ _
    obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
    exact ⟨π, hπ, AnchorState.empty G₁ G₂, List.Mem.head _, AnchorState.extends_empty π⟩

/-- Headline Theorem: Unified Two-Sided Sandwich & Termination Certification under `OptCoverInv`.
    1. `min (globalLB sw F U) (sw.K * (τ + 1)) ≤ sw.K * mcesDist G₁ G₂ ≤ sw.K * U`.
    2. When `F = []`, EITHER `U = mcesDist G₁ G₂` (EXACT) OR `τ < mcesDist G₁ G₂` (BELOW)! -/
theorem optCover_global_sandwich (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {F : List (AnchorState G₁ G₂)} {U τ : Nat}
    (hinv : OptCoverInv G₁ G₂ F U τ) :
    (min (globalLB sw F U) (sw.K * (τ + 1)) ≤ sw.K * mcesDist G₁ G₂ ∧
     sw.K * mcesDist G₁ G₂ ≤ sw.K * U) ∧
    (F = [] → U = mcesDist G₁ G₂ ∨ τ < mcesDist G₁ G₂) := by
  constructor
  · constructor
    · by_cases hlt : mcesDist G₁ G₂ < U
      · by_cases htau : mcesDist G₁ G₂ ≤ τ
        · obtain ⟨π, hπ, ρ, hmem, hext⟩ := hinv.opt_cover hlt htau
          have h1 : globalLB sw F U ≤ condLowerBoundK sw ρ :=
            listMinLB_le_mem sw F (sw.K * U) hmem
          have h2 : condLowerBoundK sw ρ ≤ sw.K * twoCost G₁ G₂ π :=
            condLowerBound_sound sw ρ π hext
          rw [hπ] at h2
          exact Nat.le_trans (Nat.min_le_left _ _) (Nat.le_trans h1 h2)
        · have hge : τ + 1 ≤ mcesDist G₁ G₂ := by omega
          exact Nat.le_trans (Nat.min_le_right _ _) (Nat.mul_le_mul_left sw.K hge)
      · have heq : mcesDist G₁ G₂ = U := by have := hinv.incumbent_sound; omega
        rw [heq]
        exact Nat.le_trans (Nat.min_le_left _ _) (listMinLB_le_acc sw F (sw.K * U))
    · exact Nat.mul_le_mul_left sw.K hinv.incumbent_sound
  · intro hnil
    by_cases hlt : mcesDist G₁ G₂ < U
    · by_cases htau : mcesDist G₁ G₂ ≤ τ
      · obtain ⟨_, _, _, hmem, _⟩ := hinv.opt_cover hlt htau
        rw [hnil] at hmem; cases hmem
      · right; omega
    · left; have := hinv.incumbent_sound; omega

/-- Headline Theorem: Unified Soundness of Orbit Pruning + O(1) Reduced-Cost Pruning +
    Conditional LB Pruning + Threshold Pruning in ANY Expansion Order!
    When expanding ANY node `ρ` in `F = pre ++ ρ :: post` on ANY free `uStar`, any kept child
    subset `kept` is 100% lossless as long as:
    - Every valid map candidate `v` is EITHER kept, OR `Aut_ρ(G₂)`-equivalent to a kept `v'`,
      OR pruned by a valid lower bound `≥ sw.K * U'` or `> sw.K * τ` (e.g., O(1) reduced cost
      `d.obj + d.rcMap u* v` OR `condLowerBoundK` OR `TiltedCondDual.obj`);
    - The unmap child `u* ↦ ⊥` is EITHER kept OR pruned by a valid lower bound `≥ sw.K * U'` or `> sw.K * τ`. -/
theorem optCover_step_complete {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (pre post : List (AnchorState G₁ G₂))
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none)
    (U U' τ : Nat) (hU'_le : U' ≤ U) (hU'_sound : mcesDist G₁ G₂ ≤ U')
    (kept : List (AnchorState G₁ G₂))
    (hmap_cover : ∀ (v : Fin n₂) (hv : ρ.decided₂ v = none) (hlab : G₁.label uStar = G₂.label v),
      (ρ.commitMap uStar v hu hv hlab ∈ kept) ∨
      (∃ (v' : Fin n₂) (hv' : ρ.decided₂ v' = none) (hlab' : G₁.label uStar = G₂.label v')
         (φ : MolIso G₂ G₂), FixesAnchor ρ φ ∧ φ.toFun v = v' ∧
         ρ.commitMap uStar v' hu hv' hlab' ∈ kept) ∨
      (∀ π : PartialBij G₁ G₂, (ρ.commitMap uStar v hu hv hlab).Extends π →
        U' ≤ twoCost G₁ G₂ π ∨ τ < twoCost G₁ G₂ π))
    (hunmap_cover :
      (ρ.commitUnmap uStar hu ∈ kept) ∨
      (∀ π : PartialBij G₁ G₂, (ρ.commitUnmap uStar hu).Extends π →
        U' ≤ twoCost G₁ G₂ π ∨ τ < twoCost G₁ G₂ π))
    (hinv : OptCoverInv G₁ G₂ (pre ++ ρ :: post) U τ) :
    OptCoverInv G₁ G₂ (pre ++ kept ++ post) U' τ where
  incumbent_sound := hU'_sound
  opt_cover := by
    intro hltU' hleτ
    have hltU : mcesDist G₁ G₂ < U := Nat.lt_of_lt_of_le hltU' hU'_le
    obtain ⟨π, hπ, r, hmem, hext⟩ := hinv.opt_cover hltU hleτ
    rw [List.mem_append] at hmem
    rcases hmem with hpre | hrest
    · exact ⟨π, hπ, r, List.mem_append_left post (List.mem_append_left kept hpre), hext⟩
    · cases hrest with
      | head =>
        cases hf : π.fwd uStar with
        | none =>
          have hext_u : (ρ.commitUnmap uStar hu).Extends π := by
            constructor
            · intro u v hd
              by_cases hu' : u = uStar
              · subst hu'; simp [AnchorState.commitUnmap] at hd
              · simp only [AnchorState.commitUnmap, hu', ↓reduceIte] at hd; exact hext.1 u v hd
            · intro u hd
              by_cases hu' : u = uStar
              · subst hu'; exact hf
              · simp only [AnchorState.commitUnmap, hu', ↓reduceIte] at hd; exact hext.2 u hd
          rcases hunmap_cover with hkept | hpruned
          · exact ⟨π, hπ, ρ.commitUnmap uStar hu,
                   List.mem_append_left post (List.mem_append_right pre hkept), hext_u⟩
          · rcases hpruned π hext_u with hge | hgt <;> omega
        | some vStar =>
          have hv : ρ.decided₂ vStar = none := ρ.extends_free_maps_free hext hu hf
          have hlab : G₁.label uStar = G₂.label vStar := π.label_pres uStar vStar hf
          have hext_m : (ρ.commitMap uStar vStar hu hv hlab).Extends π := by
            constructor
            · intro u v hd
              by_cases hu' : u = uStar
              · subst hu'; simp only [AnchorState.commitMap, ↓reduceIte, Option.some.injEq] at hd
                subst hd; exact hf
              · simp only [AnchorState.commitMap, hu', ↓reduceIte] at hd; exact hext.1 u v hd
            · intro u hd
              by_cases hu' : u = uStar
              · subst hu'; simp [AnchorState.commitMap] at hd
              · simp only [AnchorState.commitMap, hu', ↓reduceIte] at hd; exact hext.2 u hd
          rcases hmap_cover vStar hv hlab with hkept | ⟨v', hv', hlab', φ, hfix, horb, hkept'⟩ | hpruned
          · exact ⟨π, hπ, ρ.commitMap uStar vStar hu hv hlab,
                   List.mem_append_left post (List.mem_append_right pre hkept), hext_m⟩
          · obtain ⟨π', hext', hcost'⟩ :=
              automorphism_orbit_pruning ρ φ hfix uStar vStar v' hu hv hv' hlab hlab' horb π hext_m
            exact ⟨π', hcost'.trans hπ, ρ.commitMap uStar v' hu hv' hlab',
                   List.mem_append_left post (List.mem_append_right pre hkept'), hext'⟩
          · rcases hpruned π hext_m with hge | hgt <;> omega
      | tail _ hpost =>
        exact ⟨π, hπ, r, List.mem_append_right (pre ++ kept) hpost, hext⟩

/-! ## 4. Genuine LAP-Stitched Primal Upper Bound & Monotone Convergence Hierarchy -/

/-- Optimal residual assignment `σ*` attaining `condLowerBoundK sw ρ`. -/
noncomputable def optResAssign (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) : ResAssign ρ :=
  Classical.choose (condLowerBoundK_attained sw ρ)

theorem optResAssign_spec (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) :
    condAssignCostK sw ρ (optResAssign sw ρ) = condLowerBoundK sw ρ :=
  Classical.choose_spec (condLowerBoundK_attained sw ρ)

/-- Genuine primal upper bound obtained by stitching the optimal conditional LAP assignment
    `optResAssign sw ρ` with anchor state `ρ` (NOT `natMin` over all `π ⊇ ρ`!). -/
noncomputable def stitchedUpperBound (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) : Nat :=
  twoCost G₁ G₂ (optResAssign sw ρ).stitch

/-- Soundness of the genuine LAP-stitched primal upper bound. -/
theorem stitchedUpperBound_sound (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) :
    mcesDist G₁ G₂ ≤ stitchedUpperBound sw ρ ∧
    ρ.Extends (optResAssign sw ρ).stitch :=
  ⟨mcesDist_le G₁ G₂ (optResAssign sw ρ).stitch, (optResAssign sw ρ).stitch_extends⟩

/-- At a complete anchor state (`∀ u, ρ.decided₁ u ≠ none`), the stitched LAP assignment
    equals `ρ.toPartialBij` identically, so `stitchedUpperBound = twoCost(ρ.toPartialBij)`! -/
theorem stitchedUpperBound_exact_of_complete (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (hcomp : ∀ u : Fin n₁, ρ.decided₁ u ≠ none) :
    stitchedUpperBound sw ρ = twoCost G₁ G₂ ρ.toPartialBij := by
  unfold stitchedUpperBound
  have hfwd : ∀ u, (optResAssign sw ρ).stitch.fwd u = ρ.toPartialBij.fwd u := by
    intro u
    cases hu : ρ.decided₁ u with
    | none => exact False.elim (hcomp u hu)
    | some o => cases o <;> simp [ResAssign.stitch, AnchorState.toPartialBij, hu]
  have hov : twoOverlap G₁ G₂ (optResAssign sw ρ).stitch = twoOverlap G₁ G₂ ρ.toPartialBij := by
    unfold twoOverlap
    apply sumFin_congr; intro u₁; apply sumFin_congr; intro u₂
    rw [hfwd u₁, hfwd u₂]
  have hd1 := twoCost_overlap_duality G₁ G₂ (optResAssign sw ρ).stitch
  have hd2 := twoCost_overlap_duality G₁ G₂ ρ.toPartialBij
  omega

/-- Minimum stitched primal upper bound across a frontier list `F`. -/
noncomputable def listMinStitchedUB (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} : List (AnchorState G₁ G₂) → Nat → Nat
  | [], acc => acc
  | ρ :: rs, acc => listMinStitchedUB sw rs (min acc (stitchedUpperBound sw ρ))

theorem listMinStitchedUB_le_acc (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (F : List (AnchorState G₁ G₂)) (acc : Nat) :
    listMinStitchedUB sw F acc ≤ acc := by
  induction F generalizing acc with
  | nil => exact Nat.le_refl acc
  | cons ρ rs ih => exact Nat.le_trans (ih _) (Nat.min_le_left _ _)

theorem listMinStitchedUB_le_mem (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (F : List (AnchorState G₁ G₂)) (acc : Nat) {ρ : AnchorState G₁ G₂} (hmem : ρ ∈ F) :
    listMinStitchedUB sw F acc ≤ stitchedUpperBound sw ρ := by
  induction F generalizing acc with
  | nil => cases hmem
  | cons r rs ih =>
    cases hmem with
    | head => exact Nat.le_trans (listMinStitchedUB_le_acc sw rs _) (Nat.min_le_right _ _)
    | tail _ ht => exact ih _ ht

theorem le_listMinStitchedUB (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (F : List (AnchorState G₁ G₂)) (acc b : Nat)
    (hacc : b ≤ acc) (hmem : ∀ ρ ∈ F, b ≤ stitchedUpperBound sw ρ) :
    b ≤ listMinStitchedUB sw F acc := by
  induction F generalizing acc with
  | nil => exact hacc
  | cons r rs ih =>
    apply ih
    · have hr := hmem r (List.Mem.head rs); omega
    · intro ρ hρ; exact hmem ρ (List.Mem.tail r hρ)

/-- Running-incumbent genuine LAP-stitched upper bound at depth `k`:
    starts at the root LAP stitched UB (`depth = 0`) and takes the running minimum across
    all depth levels `0, 1, ..., k`. -/
noncomputable def runningDepthUB (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) : (k : Nat) → k ≤ n₁ → Nat
  | 0, _ => stitchedUpperBound sw (AnchorState.empty G₁ G₂)
  | k + 1, hk =>
    min (runningDepthUB sw G₁ G₂ k (Nat.le_of_succ_le hk))
        (listMinStitchedUB sw (depthFrontier G₁ G₂ (k + 1) hk) (twoW G₁ + twoW G₂))

/-- Running-incumbent depth-k certified lower bound paired with `runningDepthUB`. -/
noncomputable def runningDepthLB (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (k : Nat) (hk : k ≤ n₁) : Nat :=
  globalLB sw (depthFrontier G₁ G₂ k hk) (runningDepthUB sw G₁ G₂ k hk)

theorem runningDepthUB_sound (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (k : Nat) (hk : k ≤ n₁) :
    mcesDist G₁ G₂ ≤ runningDepthUB sw G₁ G₂ k hk := by
  induction k with
  | zero => exact (stitchedUpperBound_sound sw (AnchorState.empty G₁ G₂)).1
  | succ k ih =>
    unfold runningDepthUB
    have h1 := ih (Nat.le_of_succ_le hk)
    have h2 : mcesDist G₁ G₂ ≤ listMinStitchedUB sw (depthFrontier G₁ G₂ (k + 1) hk) (twoW G₁ + twoW G₂) := by
      apply le_listMinStitchedUB
      · have := mcesDist_le G₁ G₂ (PartialBij.empty G₁ G₂); rwa [twoCost_empty] at this
      · intro ρ _; exact (stitchedUpperBound_sound sw ρ).1
    omega

/-- Headline Theorem: Genuine Non-Trivial Two-Sided Monotone Convergence & Finite Exactness
    for the LAP-Stitched Primal Upper Bound + Conditional Local-Frame Lower Bound Hierarchy!
    1. `runningDepthLB(k) ≤ runningDepthLB(k+1) ≤ K * mcesDist ≤ K * runningDepthUB(k+1) ≤ K * runningDepthUB(k)`.
    2. At `k = n₁`: `runningDepthLB(n₁) = K * mcesDist` AND `runningDepthUB(n₁) = mcesDist`! -/
theorem running_hierarchy_monotone_and_exact (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    (∀ (k : Nat) (hk : k + 1 ≤ n₁),
      let hk0 := Nat.le_of_succ_le hk
      runningDepthLB sw G₁ G₂ k hk0 ≤ runningDepthLB sw G₁ G₂ (k + 1) hk ∧
      runningDepthLB sw G₁ G₂ (k + 1) hk ≤ sw.K * mcesDist G₁ G₂ ∧
      sw.K * mcesDist G₁ G₂ ≤ sw.K * runningDepthUB sw G₁ G₂ (k + 1) hk ∧
      sw.K * runningDepthUB sw G₁ G₂ (k + 1) hk ≤ sw.K * runningDepthUB sw G₁ G₂ k hk0) ∧
    (runningDepthLB sw G₁ G₂ n₁ (Nat.le_refl n₁) = sw.K * mcesDist G₁ G₂ ∧
     runningDepthUB sw G₁ G₂ n₁ (Nat.le_refl n₁) = mcesDist G₁ G₂) := by
  have hinv_all : ∀ k (hk : k ≤ n₁),
      FrontierInv G₁ G₂ (depthFrontier G₁ G₂ k hk) (runningDepthUB sw G₁ G₂ k hk) := fun k hk =>
    { incumbent_sound := runningDepthUB_sound sw G₁ G₂ k hk
      cover := fun π _ => depthFrontier_cover G₁ G₂ k hk π }
  constructor
  · intro k hk hk0
    have ⟨hL0, _⟩ := frontier_global_sandwich sw (hinv_all k hk0)
    have ⟨hL1, hU1⟩ := frontier_global_sandwich sw (hinv_all (k + 1) hk)
    have hUB_mono : runningDepthUB sw G₁ G₂ (k + 1) hk ≤ runningDepthUB sw G₁ G₂ k hk0 :=
      Nat.min_le_left _ _
    have hLB_mono : runningDepthLB sw G₁ G₂ k hk0 ≤ runningDepthLB sw G₁ G₂ (k + 1) hk := by
      unfold runningDepthLB globalLB
      apply le_listMinLB
      · exact Nat.le_trans hL0 hU1
      · intro ρ' hρ'
        obtain ⟨ρ, hρ, hle⟩ := expandFrontierOn_lb_ge sw ⟨k, hk⟩ (depthFrontier G₁ G₂ k hk0) ρ' hρ'
        exact Nat.le_trans (listMinLB_le_mem sw _ _ hρ) hle
    exact ⟨hLB_mono, hL1, hU1, Nat.mul_le_mul_left sw.K hUB_mono⟩
  · have ⟨hL, hU⟩ := frontier_global_sandwich sw (hinv_all n₁ (Nat.le_refl n₁))
    have hall_comp : ∀ ρ ∈ depthFrontier G₁ G₂ n₁ (Nat.le_refl n₁),
        ∀ u : Fin n₁, ρ.decided₁ u ≠ none :=
      fun ρ hρ u => depthFrontier_decided_below G₁ G₂ n₁ (Nat.le_refl n₁) ρ hρ u u.isLt
    have hLB_ge : sw.K * mcesDist G₁ G₂ ≤ runningDepthLB sw G₁ G₂ n₁ (Nat.le_refl n₁) := by
      unfold runningDepthLB globalLB
      apply le_listMinLB
      · exact hU
      · intro ρ hρ
        rw [condLowerBound_exact_of_complete sw ρ (hall_comp ρ hρ)]
        exact Nat.mul_le_mul_left sw.K (mcesDist_le G₁ G₂ ρ.toPartialBij)
    have hUB_le : runningDepthUB sw G₁ G₂ n₁ (Nat.le_refl n₁) ≤ mcesDist G₁ G₂ := by
      obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
      obtain ⟨ρ, hρ, hext⟩ := depthFrontier_cover G₁ G₂ n₁ (Nat.le_refl n₁) π
      -- Since ρ is complete and extends π, ρ.toPartialBij = π!
      have hsame_fwd : ∀ u, ρ.toPartialBij.fwd u = π.fwd u := by
        intro u
        cases hu : ρ.decided₁ u with
        | none => exact False.elim (hall_comp ρ hρ u hu)
        | some o =>
          cases o with
          | none => simp [AnchorState.toPartialBij, hu, hext.2 u hu]
          | some v => simp [AnchorState.toPartialBij, hu, hext.1 u v hu]
      have hov : twoOverlap G₁ G₂ ρ.toPartialBij = twoOverlap G₁ G₂ π := by
        unfold twoOverlap; apply sumFin_congr; intro u₁; apply sumFin_congr; intro u₂
        rw [hsame_fwd u₁, hsame_fwd u₂]
      have hd1 := twoCost_overlap_duality G₁ G₂ ρ.toPartialBij
      have hd2 := twoCost_overlap_duality G₁ G₂ π
      have hst : stitchedUpperBound sw ρ = mcesDist G₁ G₂ := by
        rw [stitchedUpperBound_exact_of_complete sw ρ (hall_comp ρ hρ)]; omega
      cases n₁ with
      | zero =>
        have hρ_eq : ρ = AnchorState.empty G₁ G₂ := by
          cases hρ with
          | head => rfl
          | tail _ h => cases h
        subst hρ_eq; unfold runningDepthUB; omega
      | succ m =>
        unfold runningDepthUB
        have hmem_le := listMinStitchedUB_le_mem sw (depthFrontier G₁ G₂ (m + 1) (Nat.le_refl _))
          (twoW G₁ + twoW G₂) hρ
        omega
    have hUB_ge := runningDepthUB_sound sw G₁ G₂ n₁ (Nat.le_refl n₁)
    exact ⟨Nat.le_antisymm hL hLB_ge, Nat.le_antisymm hUB_le hUB_ge⟩

/-! ## 5. Exact Equivalence with `myopic-mces 1.2.2` Edge-Variable ILP (`ilp_equiv_partial_bij`) -/

/-- Exact formal model of a feasible binary solution `(y, c)` to Kretschmer et al.'s
    `myopic-mces 1.2.2` ILP (`build_ilp`):
    - `y` is a label-preserving vertex matching `π : PartialBij G₁ G₂`.
    - `edgeMap` assigns each ordered edge `(u₁, u₂)` of `G₁` at most one partner edge
      `(v₁, v₂)` of `G₂` (`c_{e1,e2} = 1`), bijectively (`edgeInv`), symmetrically, and
      satisfying **Incidence Constraint (5)**: both endpoints of `e₁` must be mapped by `π`
      to the two endpoints of `e₂` (`π(u₁) ∈ {v₁, v₂}` and `π(u₂) ∈ {v₁, v₂}`)! -/
structure ValidIlpSol {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) where
  π : PartialBij G₁ G₂
  edgeMap : Fin n₁ → Fin n₁ → Option (Fin n₂ × Fin n₂)
  edgeInv : Fin n₂ → Fin n₂ → Option (Fin n₁ × Fin n₁)
  edge_bij : ∀ u₁ u₂ v₁ v₂, edgeMap u₁ u₂ = some (v₁, v₂) ↔ edgeInv v₁ v₂ = some (u₁, u₂)
  edge_pos : ∀ u₁ u₂ v₁ v₂, edgeMap u₁ u₂ = some (v₁, v₂) → G₁.w u₁ u₂ > 0 ∧ G₂.w v₁ v₂ > 0
  -- Kretschmer Incidence Constraint (5) on endpoints of matched edges:
  incidence₁ : ∀ u₁ u₂ v₁ v₂, edgeMap u₁ u₂ = some (v₁, v₂) →
    π.fwd u₁ = some v₁ ∨ π.fwd u₁ = some v₂
  incidence₂ : ∀ u₁ u₂ v₁ v₂, edgeMap u₁ u₂ = some (v₁, v₂) →
    π.fwd u₂ = some v₁ ∨ π.fwd u₂ = some v₂

/-- Exact doubled ILP objective (`2 * cost · x` in `build_ilp`):
    matched edge pairs pay `|w₁ - w₂|`, unmatched edges in `G₁` pay `w₁`, unmatched edges in `G₂` pay `w₂`. -/
def twoIlpCost {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (sol : ValidIlpSol G₁ G₂) : Nat :=
  sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match sol.edgeMap u₁ u₂ with
    | some (v₁, v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
    | none => G₁.w u₁ u₂)) +
  sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
    match sol.edgeInv v₁ v₂ with
    | some _ => 0
    | none => G₂.w v₁ v₂))

/-- Doubled edge overlap of an ILP solution. -/
def twoIlpOverlap {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (sol : ValidIlpSol G₁ G₂) : Nat :=
  sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match sol.edgeMap u₁ u₂ with
    | some (v₁, v₂) => min (G₁.w u₁ u₂) (G₂.w v₁ v₂)
    | none => 0))

/-- Exact overlap-cost duality for `ValidIlpSol`. -/
theorem twoIlpCost_overlap_duality {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (sol : ValidIlpSol G₁ G₂) :
    twoIlpCost G₁ G₂ sol + 2 * twoIlpOverlap G₁ G₂ sol = twoW G₁ + twoW G₂ := by
  unfold twoIlpCost twoIlpOverlap twoW wdeg
  -- Change of variables on matched G₂ edges via edgeMap/edgeInv:
  have hG2_match :
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match sol.edgeMap u₁ u₂ with | some (v₁, v₂) => G₂.w v₁ v₂ | none => 0)) =
      sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
        match sol.edgeInv v₁ v₂ with | some _ => G₂.w v₁ v₂ | none => 0)) := by
    have hL :
        sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
          match sol.edgeMap u₁ u₂ with | some (v₁, v₂) => G₂.w v₁ v₂ | none => 0)) =
        sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
          sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
            if sol.edgeMap u₁ u₂ = some (v₁, v₂) then G₂.w v₁ v₂ else 0)))) := by
      apply sumFin_congr; intro u₁; apply sumFin_congr; intro u₂
      cases hm : sol.edgeMap u₁ u₂ with
      | none => simp
      | some p =>
        rcases p with ⟨a, b⟩
        have h1 : sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
            if some (a, b) = some (v₁, v₂) then G₂.w v₁ v₂ else 0)) =
            sumFin n₂ (fun v₁ => if v₁ = a then sumFin n₂ (fun v₂ => if v₂ = b then G₂.w v₁ v₂ else 0) else 0) := by
          apply sumFin_congr; intro v₁
          by_cases hv1 : v₁ = a
          · subst hv1; simp only [↓reduceIte]
            apply sumFin_congr; intro v₂
            by_cases hv2 : v₂ = b
            · subst hv2; simp
            · have hv2' : b ≠ v₂ := fun h => hv2 h.symm
              simp [hv2, hv2']
          · have hv1' : a ≠ v₁ := fun h => hv1 h.symm
            simp only [hv1, ↓reduceIte]
            rw [← sumFin_zero n₂]; apply sumFin_congr; intro v₂; simp [hv1']
        rw [h1, sumFin_single_pred a, sumFin_single_pred b]
    have hR :
        sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
          match sol.edgeInv v₁ v₂ with | some _ => G₂.w v₁ v₂ | none => 0)) =
        sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
          sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
            if sol.edgeInv v₁ v₂ = some (u₁, u₂) then G₂.w v₁ v₂ else 0)))) := by
      apply sumFin_congr; intro v₁; apply sumFin_congr; intro v₂
      cases hm : sol.edgeInv v₁ v₂ with
      | none => simp
      | some p =>
        rcases p with ⟨a, b⟩
        have h1 : sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
            if some (a, b) = some (u₁, u₂) then G₂.w v₁ v₂ else 0)) =
            sumFin n₁ (fun u₁ => if u₁ = a then sumFin n₁ (fun u₂ => if u₂ = b then G₂.w v₁ v₂ else 0) else 0) := by
          apply sumFin_congr; intro u₁
          by_cases hu1 : u₁ = a
          · subst hu1; simp only [↓reduceIte]
            apply sumFin_congr; intro u₂
            by_cases hu2 : u₂ = b
            · subst hu2; simp
            · have hu2' : b ≠ u₂ := fun h => hu2 h.symm
              simp [hu2, hu2']
          · have hu1' : a ≠ u₁ := fun h => hu1 h.symm
            simp only [hu1, ↓reduceIte]
            rw [← sumFin_zero n₁]; apply sumFin_congr; intro u₂; simp [hu1']
        rw [h1, sumFin_single_pred a, sumFin_single_pred b]
    rw [hL, hR]
    -- Swap the 4 nested finite sums!
    have hsw1 :
        sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ => sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
          if sol.edgeMap u₁ u₂ = some (v₁, v₂) then G₂.w v₁ v₂ else 0)))) =
        sumFin n₂ (fun v₁ => sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ => sumFin n₂ (fun v₂ =>
          if sol.edgeMap u₁ u₂ = some (v₁, v₂) then G₂.w v₁ v₂ else 0)))) := by
      have hinner :
          sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ => sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
            if sol.edgeMap u₁ u₂ = some (v₁, v₂) then G₂.w v₁ v₂ else 0)))) =
          sumFin n₁ (fun u₁ => sumFin n₂ (fun v₁ => sumFin n₁ (fun u₂ => sumFin n₂ (fun v₂ =>
            if sol.edgeMap u₁ u₂ = some (v₁, v₂) then G₂.w v₁ v₂ else 0)))) := by
        apply sumFin_congr; intro u₁; exact sumFin_swap _
      rw [hinner, sumFin_swap]
    rw [hsw1]
    apply sumFin_congr; intro v₁
    have hsw2 :
        sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ => sumFin n₂ (fun v₂ =>
          if sol.edgeMap u₁ u₂ = some (v₁, v₂) then G₂.w v₁ v₂ else 0))) =
        sumFin n₂ (fun v₂ => sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
          if sol.edgeMap u₁ u₂ = some (v₁, v₂) then G₂.w v₁ v₂ else 0))) := by
      have hinner :
          sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ => sumFin n₂ (fun v₂ =>
            if sol.edgeMap u₁ u₂ = some (v₁, v₂) then G₂.w v₁ v₂ else 0))) =
          sumFin n₁ (fun u₁ => sumFin n₂ (fun v₂ => sumFin n₁ (fun u₂ =>
            if sol.edgeMap u₁ u₂ = some (v₁, v₂) then G₂.w v₁ v₂ else 0))) := by
        apply sumFin_congr; intro u₁; exact sumFin_swap _
      rw [hinner, sumFin_swap]
    rw [hsw2]
    apply sumFin_congr; intro v₂; apply sumFin_congr; intro u₁; apply sumFin_congr; intro u₂
    by_cases h : sol.edgeMap u₁ u₂ = some (v₁, v₂)
    · simp [h, (sol.edge_bij u₁ u₂ v₁ v₂).mp h]
    · have hb : sol.edgeInv v₁ v₂ ≠ some (u₁, u₂) := fun hb => h ((sol.edge_bij u₁ u₂ v₁ v₂).mpr hb)
      simp [h, hb]
  have h1 :
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match sol.edgeMap u₁ u₂ with
        | some (v₁, v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
        | none => G₁.w u₁ u₂)) +
      2 * sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match sol.edgeMap u₁ u₂ with
        | some (v₁, v₂) => min (G₁.w u₁ u₂) (G₂.w v₁ v₂)
        | none => 0)) =
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ => G₁.w u₁ u₂)) +
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match sol.edgeMap u₁ u₂ with | some (v₁, v₂) => G₂.w v₁ v₂ | none => 0)) := by
    rw [← sumFin_mul_left]
    have hmul : sumFin n₁ (fun u₁ => 2 * sumFin n₁ (fun u₂ =>
        match sol.edgeMap u₁ u₂ with | some (v₁, v₂) => min (G₁.w u₁ u₂) (G₂.w v₁ v₂) | none => 0)) =
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match sol.edgeMap u₁ u₂ with | some (v₁, v₂) => 2 * min (G₁.w u₁ u₂) (G₂.w v₁ v₂) | none => 0)) := by
      apply sumFin_congr; intro u₁; rw [← sumFin_mul_left]
      apply sumFin_congr; intro u₂; cases sol.edgeMap u₁ u₂ <;> simp
    rw [hmul, ← sumFin_add, ← sumFin_add]
    apply sumFin_congr; intro u₁; rw [← sumFin_add, ← sumFin_add]
    apply sumFin_congr; intro u₂
    cases sol.edgeMap u₁ u₂ with
    | none => simp
    | some p => rcases p with ⟨v₁, v₂⟩; exact absDiff_add_two_min (G₁.w u₁ u₂) (G₂.w v₁ v₂)
  have h2 :
      sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
        match sol.edgeInv v₁ v₂ with | some _ => G₂.w v₁ v₂ | none => 0)) +
      sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
        match sol.edgeInv v₁ v₂ with | some _ => 0 | none => G₂.w v₁ v₂)) =
      sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ => G₂.w v₁ v₂)) := by
    rw [← sumFin_add]; apply sumFin_congr; intro v₁
    rw [← sumFin_add]; apply sumFin_congr; intro v₂
    cases sol.edgeInv v₁ v₂ <;> simp
  omega

/-- Canonical ILP edge-matching induced by ANY `PartialBij G₁ G₂`. -/
def partialBijToIlp {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) : ValidIlpSol G₁ G₂ where
  π := π
  edgeMap := fun u₁ u₂ =>
    if G₁.w u₁ u₂ > 0 then
      match π.fwd u₁, π.fwd u₂ with
      | some v₁, some v₂ => if G₂.w v₁ v₂ > 0 then some (v₁, v₂) else none
      | _, _ => none
    else none
  edgeInv := fun v₁ v₂ =>
    if G₂.w v₁ v₂ > 0 then
      match π.bwd v₁, π.bwd v₂ with
      | some u₁, some u₂ => if G₁.w u₁ u₂ > 0 then some (u₁, u₂) else none
      | _, _ => none
    else none
  edge_bij := by
    intro u₁ u₂ v₁ v₂; constructor
    · intro h
      split at h
      · rename_i hw1
        cases hf1 : π.fwd u₁ with
        | none => simp [hf1] at h
        | some a =>
          cases hf2 : π.fwd u₂ with
          | none => simp [hf1, hf2] at h
          | some b =>
            simp only [hf1, hf2] at h
            split at h
            · rename_i hw2; cases h
              have hb1 := (π.fwd_bwd u₁ v₁).mp hf1
              have hb2 := (π.fwd_bwd u₂ v₂).mp hf2
              simp [hw1, hw2, hb1, hb2]
            · cases h
      · cases h
    · intro h
      split at h
      · rename_i hw2
        cases hb1 : π.bwd v₁ with
        | none => simp [hb1] at h
        | some a =>
          cases hb2 : π.bwd v₂ with
          | none => simp [hb1, hb2] at h
          | some b =>
            simp only [hb1, hb2] at h
            split at h
            · rename_i hw1; cases h
              have hf1 := (π.fwd_bwd u₁ v₁).mpr hb1
              have hf2 := (π.fwd_bwd u₂ v₂).mpr hb2
              simp [hw1, hw2, hf1, hf2]
            · cases h
      · cases h
  edge_pos := by
    intro u₁ u₂ v₁ v₂ h
    split at h
    · rename_i hw1
      cases hf1 : π.fwd u₁ with
      | none => simp [hf1] at h
      | some a =>
        cases hf2 : π.fwd u₂ with
        | none => simp [hf1, hf2] at h
        | some b =>
          simp only [hf1, hf2] at h
          split at h
          · rename_i hw2; cases h; exact ⟨hw1, hw2⟩
          · cases h
    · cases h
  incidence₁ := by
    intro u₁ u₂ v₁ v₂ h
    split at h
    · cases hf1 : π.fwd u₁ with
      | none => simp [hf1] at h
      | some a =>
        cases hf2 : π.fwd u₂ with
        | none => simp [hf1, hf2] at h
        | some b =>
          simp only [hf1, hf2] at h
          split at h
          · cases h; exact Or.inl rfl
          · cases h
    · cases h
  incidence₂ := by
    intro u₁ u₂ v₁ v₂ h
    split at h
    · cases hf1 : π.fwd u₁ with
      | none => simp [hf1] at h
      | some a =>
        cases hf2 : π.fwd u₂ with
        | none => simp [hf1, hf2] at h
        | some b =>
          simp only [hf1, hf2] at h
          split at h
          · cases h; exact Or.inr rfl
          · cases h
    · cases h

/-- Exact minimum of the `myopic-mces 1.2.2` edge-variable ILP. -/
noncomputable def ilpDist {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) : Nat :=
  natMin (fun d => ∃ sol : ValidIlpSol G₁ G₂, twoIlpCost G₁ G₂ sol = d) (twoW G₁ + twoW G₂)

/-- Headline Theorem: Exact Equivalence Between `myopic-mces 1.2.2` Edge-Variable ILP and `PartialBij`!
    1. Every feasible ILP solution `sol` satisfies `twoCost G₁ G₂ sol.π ≤ twoIlpCost G₁ G₂ sol`.
    2. Every `PartialBij π` induces a feasible ILP solution with `twoIlpCost = twoCost G₁ G₂ π`.
    3. Hence `ilpDist G₁ G₂ = mcesDist G₁ G₂` identically on all molecular graphs! -/
theorem ilp_equiv_partial_bij {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    (∀ sol : ValidIlpSol G₁ G₂, twoCost G₁ G₂ sol.π ≤ twoIlpCost G₁ G₂ sol) ∧
    (∀ π : PartialBij G₁ G₂, twoIlpCost G₁ G₂ (partialBijToIlp G₁ G₂ π) = twoCost G₁ G₂ π) ∧
    ilpDist G₁ G₂ = mcesDist G₁ G₂ := by
  have h1 : ∀ sol : ValidIlpSol G₁ G₂, twoCost G₁ G₂ sol.π ≤ twoIlpCost G₁ G₂ sol := by
    intro sol
    have hov : twoIlpOverlap G₁ G₂ sol ≤ twoOverlap G₁ G₂ sol.π := by
      unfold twoIlpOverlap twoOverlap
      apply sumFin_le; intro u₁; apply sumFin_le; intro u₂
      cases hm : sol.edgeMap u₁ u₂ with
      | none => exact Nat.zero_le _
      | some p =>
        rcases p with ⟨v₁, v₂⟩
        have ⟨hw1, _⟩ := sol.edge_pos u₁ u₂ v₁ v₂ hm
        have hne : u₁ ≠ u₂ := by intro heq; subst heq; rw [G₁.loopless] at hw1; omega
        have hi1 := sol.incidence₁ u₁ u₂ v₁ v₂ hm
        have hi2 := sol.incidence₂ u₁ u₂ v₁ v₂ hm
        rcases hi1 with h1a | h1b <;> rcases hi2 with h2a | h2b
        · exact False.elim (hne (sol.π.fwd_inj h1a h2a))
        · simp [h1a, h2b]
        · simp [h1b, h2a, G₂.symm]
        · exact False.elim (hne (sol.π.fwd_inj h1b h2b))
    have hd1 := twoCost_overlap_duality G₁ G₂ sol.π
    have hd2 := twoIlpCost_overlap_duality G₁ G₂ sol
    omega
  have h2 : ∀ π : PartialBij G₁ G₂, twoIlpCost G₁ G₂ (partialBijToIlp G₁ G₂ π) = twoCost G₁ G₂ π := by
    intro π
    have hov : twoIlpOverlap G₁ G₂ (partialBijToIlp G₁ G₂ π) = twoOverlap G₁ G₂ π := by
      unfold twoIlpOverlap twoOverlap partialBijToIlp; dsimp only
      apply sumFin_congr; intro u₁; apply sumFin_congr; intro u₂
      by_cases hw1 : G₁.w u₁ u₂ > 0
      · simp only [hw1, ↓reduceIte]
        cases π.fwd u₁ with
        | none => rfl
        | some v₁ =>
          cases π.fwd u₂ with
          | none => rfl
          | some v₂ =>
            by_cases hw2 : G₂.w v₁ v₂ > 0
            · simp [hw2]
            · simp only [hw2, ↓reduceIte]; omega
      · simp only [hw1, ↓reduceIte]
        cases π.fwd u₁ <;> cases π.fwd u₂ <;> simp <;> omega
    have hd1 := twoCost_overlap_duality G₁ G₂ π
    have hd2 := twoIlpCost_overlap_duality G₁ G₂ (partialBijToIlp G₁ G₂ π)
    omega
  refine ⟨h1, h2, ?_⟩
  have hle1 : mcesDist G₁ G₂ ≤ ilpDist G₁ G₂ := by
    have hat : ∃ sol : ValidIlpSol G₁ G₂, twoIlpCost G₁ G₂ sol = ilpDist G₁ G₂ := by
      unfold ilpDist
      exact natMin_spec (fun d => ∃ sol : ValidIlpSol G₁ G₂, twoIlpCost G₁ G₂ sol = d)
        ⟨partialBijToIlp G₁ G₂ (PartialBij.empty G₁ G₂), by rw [h2, twoCost_empty]⟩
    obtain ⟨sol, hsol⟩ := hat
    have := h1 sol
    have := mcesDist_le G₁ G₂ sol.π
    omega
  have hle2 : ilpDist G₁ G₂ ≤ mcesDist G₁ G₂ := by
    obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
    unfold ilpDist
    have := natMin_le (fun d => ∃ sol : ValidIlpSol G₁ G₂, twoIlpCost G₁ G₂ sol = d)
      (twoW G₁ + twoW G₂) ⟨partialBijToIlp G₁ G₂ π, h2 π⟩
    omega
  omega

/-! ## 6. Unconditional Clamped `bound0` Soundness (`bound0_clamped_sound`) -/

/-- Cut-connectedness decomposition of `G` into `f` connected components (`comp : Fin n → Fin f`):
    any non-trivial cut `S : Fin n → Bool` separating two vertices in the same component `c`
    must be crossed by at least one positive-weight bond inside `c`. -/
structure CompDecomp {n : Nat} (G : MolGraph n) (f : Nat) where
  comp : Fin n → Fin f
  cut_connected : ∀ (c : Fin f) (S : Fin n → Bool) (u₀ v₀ : Fin n),
    comp u₀ = c → S u₀ = true → comp v₀ = c → S v₀ = false →
    ∃ x y : Fin n, comp x = c ∧ comp y = c ∧ S x = true ∧ S y = false ∧ G.w x y > 0

/-- Count of vertices in component `c` with `M u = false`. -/
def compUnmapped {n f : Nat} (comp : Fin n → Fin f) (c : Fin f) (M : Fin n → Bool) : Nat :=
  sumFin n (fun u => if comp u = c ∧ M u = false then 1 else 0)

/-- Doubled weight of edges inside component `c` having at least one `M = false` endpoint. -/
def compUnmappedEdgeW {n f : Nat} (G : MolGraph n) (comp : Fin n → Fin f)
    (c : Fin f) (M : Fin n → Bool) : Nat :=
  sumFin n (fun u => if comp u = c then
    sumFin n (fun v => if comp v = c ∧ (M u = false ∨ M v = false) then G.w u v else 0)
  else 0)

theorem exists_comp_false_of_pos {n f : Nat} (comp : Fin n → Fin f) (c : Fin f)
    (M : Fin n → Bool) (hpos : 0 < compUnmapped comp c M) :
    ∃ v₀ : Fin n, comp v₀ = c ∧ M v₀ = false := by
  unfold compUnmapped at hpos
  induction n with
  | zero => simp [sumFin] at hpos
  | succ n ih =>
    simp only [sumFin] at hpos
    by_cases hlast : comp ⟨n, Nat.lt_succ_self n⟩ = c ∧ M ⟨n, Nat.lt_succ_self n⟩ = false
    · exact ⟨⟨n, Nat.lt_succ_self n⟩, hlast⟩
    · simp only [hlast, ↓reduceIte, Nat.add_zero] at hpos
      obtain ⟨v, hv⟩ := ih (fun i => comp i.castSucc) (fun i => M i.castSucc) hpos
      exact ⟨v.castSucc, hv⟩

/-- Spanning-tree cut lemma (Case A): if component `c` has at least one `M = true` vertex
    and every positive edge has weight ≥ 2, then `4 * compUnmapped c M ≤ compUnmappedEdgeW G c M`. -/
theorem comp_cut_edges_ge_mapped {n f : Nat} (G : MolGraph n) (D : CompDecomp G f)
    (hminw : ∀ x y, G.w x y > 0 → 2 ≤ G.w x y) (c : Fin f) :
    ∀ (k : Nat) (M : Fin n → Bool),
      compUnmapped D.comp c M = k →
      (∃ u₀ : Fin n, D.comp u₀ = c ∧ M u₀ = true) →
      4 * k ≤ compUnmappedEdgeW G D.comp c M := by
  intro k
  induction k with
  | zero => intro _ _ _; exact Nat.zero_le _
  | succ k ih =>
    intro M hk ⟨u₀, hu₀c, hu₀t⟩
    have hpos : 0 < compUnmapped D.comp c M := by omega
    obtain ⟨v₀, hv₀c, hv₀f⟩ := exists_comp_false_of_pos D.comp c M hpos
    obtain ⟨x, y, hxc, hyc, hxt, hyf, hxy_pos⟩ := D.cut_connected c M u₀ v₀ hu₀c hu₀t hv₀c hv₀f
    have hxy_ne : x ≠ y := by intro heq; subst heq; rw [hxt] at hyf; cases hyf
    let M' : Fin n → Bool := fun z => if z = y then true else M z
    have hk' : compUnmapped D.comp c M' = k := by
      have hsp1 := sumFin_split_at y (fun u => if D.comp u = c ∧ M u = false then 1 else 0)
      have hsp2 := sumFin_split_at y (fun u => if D.comp u = c ∧ M' u = false then 1 else 0)
      have hrest :
          sumFin n (fun u => if u = y then 0 else if D.comp u = c ∧ M' u = false then 1 else 0) =
          sumFin n (fun u => if u = y then 0 else if D.comp u = c ∧ M u = false then 1 else 0) := by
        apply sumFin_congr; intro u
        by_cases huy : u = y <;> simp [huy, M']
      have hM'y : M' y = true := by simp [M']
      unfold compUnmapped at hk ⊢
      simp only [hyc, hyf, hM'y, ↓reduceIte, Bool.true_eq_false, and_self, and_false, Nat.zero_add] at hsp1 hsp2
      rw [hrest] at hsp2
      omega
    have hih := ih M' hk' ⟨u₀, hu₀c, by dsimp [M']; split <;> simp [hu₀t]⟩
    -- Compare compUnmappedEdgeW for M vs M': both (x, y) and (y, x) drop out, each ≥ 2!
    have hw_xy : 2 ≤ G.w x y := hminw x y hxy_pos
    have hw_yx : 2 ≤ G.w y x := by rw [G.symm]; exact hw_xy
    have hdrop :
        compUnmappedEdgeW G D.comp c M' + G.w x y + G.w y x ≤
        compUnmappedEdgeW G D.comp c M := by
      let delta : Fin n → Fin n → Nat := fun a b =>
        if (a = x ∧ b = y) ∨ (a = y ∧ b = x) then G.w a b else 0
      have hdelta_sum : sumFin n (fun a => sumFin n (fun b => delta a b)) = G.w x y + G.w y x := by
        rw [sumFin_split_at x (fun a => sumFin n (fun b => delta a b))]
        rw [sumFin_split_at y (fun a => if a = x then 0 else sumFin n (fun b => delta a b))]
        have hzero : sumFin n (fun a => if a = y then 0 else if a = x then 0 else sumFin n (fun b => delta a b)) = 0 := by
          rw [← sumFin_zero n]; apply sumFin_congr; intro a
          by_cases hay : a = y
          · simp [hay]
          · by_cases hax : a = x
            · simp [hax]
            · simp only [hay, hax, ↓reduceIte]
              rw [← sumFin_zero n]; apply sumFin_congr; intro b
              simp [delta, hax, hay]
        have hx_row : sumFin n (fun b => delta x b) = G.w x y := by
          have heq : sumFin n (fun b => delta x b) = sumFin n (fun b => if b = y then G.w x b else 0) := by
            apply sumFin_congr; intro b
            by_cases hby : b = y <;> simp [delta, hby, hxy_ne]
          rw [heq, sumFin_single_pred y]
        have hy_row : sumFin n (fun b => delta y b) = G.w y x := by
          have heq : sumFin n (fun b => delta y b) = sumFin n (fun b => if b = x then G.w y b else 0) := by
            apply sumFin_congr; intro b
            by_cases hbx : b = x <;> simp [delta, hbx, hxy_ne.symm]
          rw [heq, sumFin_single_pred x]
        rw [hzero, hx_row]; simp only [hxy_ne.symm, ↓reduceIte, hy_row]; omega
      have hpoint :
          compUnmappedEdgeW G D.comp c M' + sumFin n (fun a => sumFin n (fun b => delta a b)) ≤
          compUnmappedEdgeW G D.comp c M := by
        unfold compUnmappedEdgeW
        rw [← sumFin_add]; apply sumFin_le; intro a
        by_cases hac : D.comp a = c
        · simp only [hac, ↓reduceIte]
          rw [← sumFin_add]; apply sumFin_le; intro b
          by_cases hbc : D.comp b = c
          · simp only [hbc, true_and]
            by_cases hpair : (a = x ∧ b = y) ∨ (a = y ∧ b = x)
            · rcases hpair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
              · simp [delta, M', hxt, hyf, hxy_ne]
              · simp [delta, M', hxt, hyf, hxy_ne.symm]
            · simp only [delta, hpair, ↓reduceIte, Nat.add_zero]
              by_cases hm' : M' a = false ∨ M' b = false
              · have hm : M a = false ∨ M b = false := by
                  rcases hm' with ha' | hb'
                  · left; dsimp [M'] at ha'; split at ha'
                    · cases ha'
                    · exact ha'
                  · right; dsimp [M'] at hb'; split at hb'
                    · cases hb'
                    · exact hb'
                simp [hm', hm]
              · simp [hm']
          · simp only [hbc, false_and, ↓reduceIte, Nat.zero_add]
            have hnotp : ¬ ((a = x ∧ b = y) ∨ (a = y ∧ b = x)) := by
              rintro (⟨_, rfl⟩ | ⟨_, rfl⟩) <;> exact hbc (by assumption)
            simp [delta, hnotp]
        · simp only [hac, ↓reduceIte, Nat.zero_add]
          have h0 : sumFin n (fun b => delta a b) = 0 := by
            rw [← sumFin_zero n]; apply sumFin_congr; intro b
            have hnotp : ¬ ((a = x ∧ b = y) ∨ (a = y ∧ b = x)) := by
              rintro (⟨rfl, _⟩ | ⟨rfl, _⟩) <;> exact hac (by assumption)
            simp [delta, hnotp]
          rw [h0]; exact Nat.le_refl 0
      omega
    omega

/-- Component cut lemma (Case B, unmapped component): `4 * (compUnmapped c M - 1) ≤ compUnmappedEdgeW`. -/
theorem comp_cut_edges_ge_any {n f : Nat} (G : MolGraph n) (D : CompDecomp G f)
    (hminw : ∀ x y, G.w x y > 0 → 2 ≤ G.w x y) (c : Fin f) (M : Fin n → Bool) :
    4 * (compUnmapped D.comp c M - 1) ≤ compUnmappedEdgeW G D.comp c M := by
  by_cases hhas : ∃ u₀ : Fin n, D.comp u₀ = c ∧ M u₀ = true
  · have h := comp_cut_edges_ge_mapped G D hminw c (compUnmapped D.comp c M) M rfl hhas
    omega
  · by_cases hz : compUnmapped D.comp c M = 0
    · rw [hz]; exact Nat.zero_le _
    · have hpos : 0 < compUnmapped D.comp c M := Nat.pos_of_ne_zero hz
      obtain ⟨v₀, hv₀c, hv₀f⟩ := exists_comp_false_of_pos D.comp c M hpos
      let M' : Fin n → Bool := fun z => if z = v₀ then true else M z
      have hk' : compUnmapped D.comp c M' = compUnmapped D.comp c M - 1 := by
        have hsp1 := sumFin_split_at v₀ (fun u => if D.comp u = c ∧ M u = false then 1 else 0)
        have hsp2 := sumFin_split_at v₀ (fun u => if D.comp u = c ∧ M' u = false then 1 else 0)
        have hrest :
            sumFin n (fun u => if u = v₀ then 0 else if D.comp u = c ∧ M' u = false then 1 else 0) =
            sumFin n (fun u => if u = v₀ then 0 else if D.comp u = c ∧ M u = false then 1 else 0) := by
          apply sumFin_congr; intro u; by_cases huv : u = v₀ <;> simp [huv, M']
        have hM'v : M' v₀ = true := by simp [M']
        unfold compUnmapped at hpos ⊢
        simp only [hv₀c, hv₀f, hM'v, ↓reduceIte, Bool.true_eq_false, and_self, and_false, Nat.zero_add] at hsp1 hsp2
        rw [hrest] at hsp2; omega
      have h1 := comp_cut_edges_ge_mapped G D hminw c (compUnmapped D.comp c M - 1) M' hk'
        ⟨v₀, hv₀c, by simp [M']⟩
      have hmono : compUnmappedEdgeW G D.comp c M' ≤ compUnmappedEdgeW G D.comp c M := by
        unfold compUnmappedEdgeW
        apply sumFin_le; intro a
        by_cases hac : D.comp a = c
        · simp only [hac, ↓reduceIte]; apply sumFin_le; intro b
          by_cases hbc : D.comp b = c
          · simp only [hbc, true_and]
            have hma : M a = false := by
              cases h : M a with
              | false => rfl
              | true => exact False.elim (hhas ⟨a, hac, h⟩)
            by_cases hm' : M' a = false ∨ M' b = false <;> simp [hma, hm']
          · simp [hbc]
        · simp [hac]
      omega

/-- Sum of `compUnmapped` across all `f` components equals total unmapped vertices. -/
theorem sum_compUnmapped_eq {n f : Nat} (comp : Fin n → Fin f) (M : Fin n → Bool) :
    sumFin f (fun c => compUnmapped comp c M) =
    sumFin n (fun u => if M u = false then 1 else 0) := by
  unfold compUnmapped
  rw [sumFin_swap]
  apply sumFin_congr; intro u
  have h1 : sumFin f (fun c => if comp u = c ∧ M u = false then 1 else 0) =
            sumFin f (fun c => if c = comp u then (if M u = false then 1 else 0) else 0) := by
    apply sumFin_congr; intro c
    by_cases hc : c = comp u
    · subst hc; simp
    · have hc' : comp u ≠ c := fun h => hc h.symm
      simp [hc, hc']
  rw [h1, sumFin_single]

/-- Sum of `compUnmappedEdgeW` across all `f` components is bounded by `unmatchedCost`. -/
theorem sum_compUnmappedEdgeW_le {n f : Nat} (G : MolGraph n) (comp : Fin n → Fin f)
    (M : Fin n → Bool) :
    sumFin f (fun c => compUnmappedEdgeW G comp c M) ≤
    sumFin n (fun u => sumFin n (fun v => if M u = false ∨ M v = false then G.w u v else 0)) := by
  unfold compUnmappedEdgeW
  rw [sumFin_swap]
  apply sumFin_le; intro u
  have h1 : sumFin f (fun c => if comp u = c then
        sumFin n (fun v => if comp v = c ∧ (M u = false ∨ M v = false) then G.w u v else 0) else 0) =
      sumFin n (fun v => if comp v = comp u ∧ (M u = false ∨ M v = false) then G.w u v else 0) := by
    have hcong : sumFin f (fun c => if comp u = c then
          sumFin n (fun v => if comp v = c ∧ (M u = false ∨ M v = false) then G.w u v else 0) else 0) =
        sumFin f (fun c => if c = comp u then
          sumFin n (fun v => if comp v = c ∧ (M u = false ∨ M v = false) then G.w u v else 0) else 0) := by
      apply sumFin_congr; intro c
      by_cases hc : c = comp u
      · subst hc; simp
      · have hc' : comp u ≠ c := fun h => hc h.symm; simp [hc, hc']
    rw [hcong, sumFin_single_pred (comp u)]
  rw [h1]
  apply sumFin_le; intro v
  by_cases hm : M u = false ∨ M v = false
  · by_cases hcv : comp v = comp u <;> simp [hm, hcv]
  · simp [hm]

/-- Graph-level spanning-tree lower bound: if at least one vertex is mapped (`M u₀ = true`),
    then `4 * (totalUnmapped - (f - 1)) ≤ totalUnmappedEdgeW`! -/
theorem graph_unmapped_edge_bound {n f : Nat} (G : MolGraph n) (D : CompDecomp G f)
    (hminw : ∀ x y, G.w x y > 0 → 2 ≤ G.w x y) (M : Fin n → Bool)
    (hhas : ∃ u₀ : Fin n, M u₀ = true) :
    4 * (sumFin n (fun u => if M u = false then 1 else 0) - (f - 1)) ≤
    sumFin n (fun u => sumFin n (fun v => if M u = false ∨ M v = false then G.w u v else 0)) := by
  obtain ⟨u₀, hu₀⟩ := hhas
  let c₀ := D.comp u₀
  have hbound :
      sumFin f (fun c => if c = c₀ then 4 * compUnmapped D.comp c M
                         else 4 * (compUnmapped D.comp c M - 1)) ≤
      sumFin f (fun c => compUnmappedEdgeW G D.comp c M) := by
    apply sumFin_le; intro c
    by_cases hc : c = c₀
    · subst hc; simp only [↓reduceIte]
      exact comp_cut_edges_ge_mapped G D hminw c₀ (compUnmapped D.comp c₀ M) M rfl ⟨u₀, rfl, hu₀⟩
    · simp only [hc, ↓reduceIte]
      exact comp_cut_edges_ge_any G D hminw c M
  have hsub_sum :
      4 * (sumFin f (fun c => compUnmapped D.comp c M) - (f - 1)) ≤
      sumFin f (fun c => if c = c₀ then 4 * compUnmapped D.comp c M
                         else 4 * (compUnmapped D.comp c M - 1)) := by
    have hadd :
        sumFin f (fun c => 4 * compUnmapped D.comp c M) ≤
        sumFin f (fun c => if c = c₀ then 4 * compUnmapped D.comp c M
                           else 4 * (compUnmapped D.comp c M - 1)) +
        sumFin f (fun c => if c = c₀ then 0 else 4) := by
      rw [← sumFin_add]; apply sumFin_le; intro c
      by_cases hc : c = c₀ <;> simp [hc] <;> omega
    have h4f : sumFin f (fun c => if c = c₀ then 0 else 4) = 4 * (f - 1) := by
      have hsp := sumFin_split_at c₀ (fun _ : Fin f => (4 : Nat))
      have hconst : sumFin f (fun _ : Fin f => (4 : Nat)) = 4 * f := by
        have h4 : sumFin f (fun _ : Fin f => (4 : Nat)) = sumFin f (fun _ : Fin f => 4 * 1) := rfl
        rw [h4, sumFin_mul_left 4, fin_sum_eq_card]
      have hfpos : 0 < f := Nat.lt_of_le_of_lt (Nat.zero_le _) c₀.isLt
      omega
    rw [sumFin_mul_left 4] at hadd
    rw [h4f] at hadd
    omega
  have htot := sum_compUnmapped_eq D.comp M
  have hle := sum_compUnmappedEdgeW_le G D.comp M
  omega

/-- Label-excess pigeonhole: for ANY `π : PartialBij G₁ G₂` and ANY list of distinct labels `ls`,
    the number of unmapped vertices in `G₁` is at least `∑_{ℓ ∈ ls} (count₁(ℓ) - count₂(ℓ))`. -/
def labelCount {n : Nat} (G : MolGraph n) (ℓ : Nat) : Nat :=
  sumFin n (fun u => if G.label u = ℓ then 1 else 0)

def excessOnLabels {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) : List Nat → Nat
  | [] => 0
  | ℓ :: ls => (labelCount G₁ ℓ - labelCount G₂ ℓ) + excessOnLabels G₁ G₂ ls

def listNoDup : List Nat → Prop
  | [] => True
  | a :: ls => (a ∉ ls) ∧ listNoDup ls

theorem unmapped_ge_excessOnLabels {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (π : PartialBij G₁ G₂)
    (ls : List Nat) (hnd : listNoDup ls) :
    excessOnLabels G₁ G₂ ls ≤
    sumFin n₁ (fun u => if (π.fwd u).isNone then 1 else 0) := by
  -- Prove stronger statement restricting RHS to vertices whose label is in `ls`!
  suffices h : excessOnLabels G₁ G₂ ls ≤
      sumFin n₁ (fun u => if (π.fwd u).isNone ∧ G₁.label u ∈ ls then 1 else 0) by
    refine Nat.le_trans h (sumFin_le (fun u => ?_))
    by_cases h1 : (π.fwd u).isNone <;> by_cases h2 : G₁.label u ∈ ls <;> simp [h1, h2]
  induction ls with
  | nil => exact Nat.zero_le _
  | cons ℓ ls ih =>
    obtain ⟨hnotmem, hnd'⟩ := hnd
    have hih := ih hnd'
    have hsingle : labelCount G₁ ℓ - labelCount G₂ ℓ ≤
        sumFin n₁ (fun u => if (π.fwd u).isNone ∧ G₁.label u = ℓ then 1 else 0) := by
      have hmap_le :
          sumFin n₁ (fun u => if (π.fwd u).isSome ∧ G₁.label u = ℓ then 1 else 0) ≤
          labelCount G₂ ℓ := by
        have hpb :
            sumFin n₁ (fun u => match π.fwd u with | some _ => if G₁.label u = ℓ then 1 else 0 | none => 0) =
            sumFin n₂ (fun v => match π.bwd v with | some u => if G₁.label u = ℓ then 1 else 0 | none => 0) :=
          sumFin_pbij π.fwd π.bwd π.fwd_bwd (fun u _ => if G₁.label u = ℓ then 1 else 0)
        have hL : sumFin n₁ (fun u => if (π.fwd u).isSome ∧ G₁.label u = ℓ then 1 else 0) =
            sumFin n₁ (fun u => match π.fwd u with | some _ => if G₁.label u = ℓ then 1 else 0 | none => 0) := by
          apply sumFin_congr; intro u; cases π.fwd u <;> simp
        rw [hL, hpb]; unfold labelCount
        apply sumFin_le; intro v
        cases hb : π.bwd v with
        | none => exact Nat.zero_le _
        | some u =>
          dsimp only
          have hl := π.label_pres u v ((π.fwd_bwd u v).mpr hb)
          rw [hl]; exact Nat.le_refl _
      have hsplit : labelCount G₁ ℓ =
          sumFin n₁ (fun u => if (π.fwd u).isSome ∧ G₁.label u = ℓ then 1 else 0) +
          sumFin n₁ (fun u => if (π.fwd u).isNone ∧ G₁.label u = ℓ then 1 else 0) := by
        unfold labelCount; rw [← sumFin_add]
        apply sumFin_congr; intro u
        cases π.fwd u <;> by_cases h : G₁.label u = ℓ <;> simp [h]
      omega
    have hdisj :
        sumFin n₁ (fun u => if (π.fwd u).isNone ∧ G₁.label u = ℓ then 1 else 0) +
        sumFin n₁ (fun u => if (π.fwd u).isNone ∧ G₁.label u ∈ ls then 1 else 0) =
        sumFin n₁ (fun u => if (π.fwd u).isNone ∧ G₁.label u ∈ ℓ :: ls then 1 else 0) := by
      rw [← sumFin_add]; apply sumFin_congr; intro u
      by_cases hnone : (π.fwd u).isNone
      · by_cases heq : G₁.label u = ℓ
        · subst heq; simp [hnone, hnotmem]
        · simp [hnone, heq]
      · simp [hnone]
    unfold excessOnLabels; omega

/-- Headline Theorem: Unconditional Clamped `bound0` Soundness (`bound0_clamped_sound`)!
    For ANY molecular graphs `G₁, G₂` with all positive bond weights ≥ 2 (`1.0` on the RDKit grid),
    component decompositions into `f₁, f₂` connected components, and any duplicate-free label
    list `ls`, the clamped Kretschmer `bound0`:
      `min (4 * ((pos - (f₁ - 1)) + (neg - (f₂ - 1)))) (twoW G₁ + twoW G₂)`
    is an UNCONDITIONAL lower bound on `mcesDist G₁ G₂` (no `threshold < W₁ + W₂` side-condition
    needed, and provably immune to the unclamped `bound0 > W₁ + W₂` soundness bug!). -/
theorem bound0_clamped_sound {n₁ n₂ f₁ f₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (D₁ : CompDecomp G₁ f₁) (D₂ : CompDecomp G₂ f₂)
    (hminw₁ : ∀ x y, G₁.w x y > 0 → 2 ≤ G₁.w x y)
    (hminw₂ : ∀ x y, G₂.w x y > 0 → 2 ≤ G₂.w x y)
    (ls : List Nat) (hnd : listNoDup ls) :
    let pos := excessOnLabels G₁ G₂ ls
    let neg := excessOnLabels G₂ G₁ ls
    min (4 * ((pos - (f₁ - 1)) + (neg - (f₂ - 1)))) (twoW G₁ + twoW G₂) ≤ mcesDist G₁ G₂ := by
  intro pos neg
  by_cases hfull : mcesDist G₁ G₂ = twoW G₁ + twoW G₂
  · rw [hfull]; exact Nat.min_le_right _ _
  · -- Strict overlap exists: mcesDist < twoW G₁ + twoW G₂ ⇒ twoOverlap(π*) > 0 ⇒ ≥1 mapped vertex in BOTH graphs!
    obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
    have hdu := twoCost_overlap_duality G₁ G₂ π
    have hle_max : mcesDist G₁ G₂ ≤ twoW G₁ + twoW G₂ := by
      have := mcesDist_le G₁ G₂ (PartialBij.empty G₁ G₂); rwa [twoCost_empty] at this
    have hov_pos : 0 < twoOverlap G₁ G₂ π := by omega
    -- Extract a mapped pair (u₀, v₀) from twoOverlap > 0!
    have hex_mapped : ∃ u₀ v₀, π.fwd u₀ = some v₀ := by
      apply Classical.byContradiction
      intro hnone
      have hov0 : twoOverlap G₁ G₂ π = 0 := by
        unfold twoOverlap
        rw [← sumFin_zero n₁]; apply sumFin_congr; intro u₁
        cases hf : π.fwd u₁ with
        | none => simp
        | some v₁ => exact False.elim (hnone ⟨u₁, v₁, hf⟩)
      omega
    obtain ⟨u₀, v₀, hmap₀⟩ := hex_mapped
    have hb₀ : π.bwd v₀ = some u₀ := (π.fwd_bwd u₀ v₀).mp hmap₀
    let M₁ : Fin n₁ → Bool := fun u => (π.fwd u).isSome
    let M₂ : Fin n₂ → Bool := fun v => (π.bwd v).isSome
    have hb1 := graph_unmapped_edge_bound G₁ D₁ hminw₁ M₁ ⟨u₀, by simp [M₁, hmap₀]⟩
    have hb2 := graph_unmapped_edge_bound G₂ D₂ hminw₂ M₂ ⟨v₀, by simp [M₂, hb₀]⟩
    have hex1 := unmapped_ge_excessOnLabels G₁ G₂ π ls hnd
    have hex2 := unmapped_ge_excessOnLabels G₂ G₁ π.symm ls hnd
    have hopt1 : ∀ {α : Type} (o : Option α),
        (if o.isSome = false then 1 else 0) = (if o.isNone = true then 1 else 0) :=
      fun o => by cases o <;> rfl
    have hm1_eq : sumFin n₁ (fun u => if M₁ u = false then 1 else 0) =
                  sumFin n₁ (fun u => if (π.fwd u).isNone then 1 else 0) :=
      sumFin_congr (fun u => hopt1 (π.fwd u))
    have hm2_eq : sumFin n₂ (fun v => if M₂ v = false then 1 else 0) =
                  sumFin n₂ (fun v => if (π.symm.fwd v).isNone then 1 else 0) :=
      sumFin_congr (fun v => hopt1 (π.bwd v))
    have hu1_eq : sumFin n₁ (fun u => sumFin n₁ (fun v => if M₁ u = false ∨ M₁ v = false then G₁.w u v else 0)) =
                  unmatchedCost₁ G₁ G₂ π := by
      unfold unmatchedCost₁
      apply sumFin_congr; intro u; apply sumFin_congr; intro v
      by_cases h1 : M₁ u = false
      · have hn : π.fwd u = none := by dsimp [M₁] at h1; cases h : π.fwd u <;> simp_all
        simp [h1, hn]
      · by_cases h2 : M₁ v = false
        · have hn : π.fwd v = none := by dsimp [M₁] at h2; cases h : π.fwd v <;> simp_all
          simp [h2, hn]
        · simp only [h1, h2, or_self]
          cases hfu : π.fwd u with
          | none => dsimp [M₁] at h1; simp [hfu] at h1
          | some _ =>
            cases hfv : π.fwd v with
            | none => dsimp [M₁] at h2; simp [hfv] at h2
            | some _ => rfl
    have hu2_eq : sumFin n₂ (fun u => sumFin n₂ (fun v => if M₂ u = false ∨ M₂ v = false then G₂.w u v else 0)) =
                  unmatchedCost₂ G₁ G₂ π := by
      unfold unmatchedCost₂
      apply sumFin_congr; intro u; apply sumFin_congr; intro v
      by_cases h1 : M₂ u = false
      · have hn : π.bwd u = none := by dsimp [M₂] at h1; cases h : π.bwd u <;> simp_all
        simp [h1, hn]
      · by_cases h2 : M₂ v = false
        · have hn : π.bwd v = none := by dsimp [M₂] at h2; cases h : π.bwd v <;> simp_all
          simp [h2, hn]
        · simp only [h1, h2, or_self]
          cases hbu : π.bwd u with
          | none => dsimp [M₂] at h1; simp [hbu] at h1
          | some _ =>
            cases hbv : π.bwd v with
            | none => dsimp [M₂] at h2; simp [hbv] at h2
            | some _ => rfl
    have hcost_ge : unmatchedCost₁ G₁ G₂ π + unmatchedCost₂ G₁ G₂ π ≤ mcesDist G₁ G₂ := by
      rw [← hπ]; unfold twoCost; omega
    dsimp only [pos, neg]
    rw [hm1_eq, hu1_eq] at hb1
    rw [hm2_eq, hu2_eq] at hb2
    omega

end ApproxMces
