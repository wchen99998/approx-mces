/-
  ApproxMces/ConvergentHierarchy.lean

  Pillar 3 (Direct Analogue of tautomer-pub's Order-Invariant Search & Sibling-Group Quotient):
  Provably monotone convergent approximation hierarchy, order-invariant frontier worklist
  certification, anytime ε-approximation and Myopic-MCES threshold soundness, finite exact
  convergence to exact mcesDist, and exact graph-automorphism / terminal-sibling orbit pruning.

  Key theorems:
  1. `frontier_global_sandwich`: Under FrontierInv(F, U),
     globalLB(F, U) ≤ K * mcesDist(G₁, G₂) ≤ K * U.
  2. `frontier_inv_step` & `frontier_monotone_step`: Expanding ANY active node in ANY order
     with sound pruning preserves FrontierInv and monotonically tightens BOTH bounds:
     globalLB(F, U) ≤ globalLB(F', U') ≤ K * mcesDist ≤ K * U' ≤ K * U.
  3. `level_hierarchy_monotone` & `finite_exact_convergence`:
     The depth-k certified hierarchy satisfies
       L₀ ≤ L₁ ≤ ... ≤ L_k ≤ K * mcesDist ≤ K * U_k ≤ ... ≤ K * U₁ ≤ K * U₀
     and converges FINITELY TO EXACT EQUALITY at k = n₁:
       L_{n₁} = K * mcesDist(G₁, G₂) = K * U_{n₁}.
  4. `zero_gap_instant_exact`, `anytime_epsilon_certificate`, `myopic_threshold_sound`:
     Instant exact certification when L = K*U, exact midpoint error ≤ (K*U - L)/(2K),
     and 100% sound Myopic-MCES threshold early stopping when L > K*τ.
  5. `automorphism_orbit_equivalence` & `automorphism_orbit_pruning`:
     Any Aut_ρ(G₂)-equivalent candidate v* ↦ φ(v*) yields identical optimal extension cost,
     justifying exact symmetry/sibling-group orbit pruning during branching.
-/

import ApproxMces.GraphModel
import ApproxMces.ExactReduction
import ApproxMces.LocalFrameBound

namespace ApproxMces

/-! ## 1. Frontier Minimum Lower Bound & Completeness Invariant -/

/-- Minimum of `condLowerBoundK sw ρ` across a frontier list `F`, capped by `acc`. -/
noncomputable def listMinLB (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} : List (AnchorState G₁ G₂) → Nat → Nat
  | [], acc => acc
  | ρ :: rs, acc => listMinLB sw rs (min acc (condLowerBoundK sw ρ))

theorem listMinLB_le_acc (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (F : List (AnchorState G₁ G₂)) (acc : Nat) :
    listMinLB sw F acc ≤ acc := by
  induction F generalizing acc with
  | nil => exact Nat.le_refl acc
  | cons ρ rs ih =>
    exact Nat.le_trans (ih (min acc (condLowerBoundK sw ρ))) (Nat.min_le_left _ _)

theorem listMinLB_le_mem (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (F : List (AnchorState G₁ G₂)) (acc : Nat) {ρ : AnchorState G₁ G₂} (hmem : ρ ∈ F) :
    listMinLB sw F acc ≤ condLowerBoundK sw ρ := by
  induction F generalizing acc with
  | nil => cases hmem
  | cons r rs ih =>
    cases hmem with
    | head =>
      exact Nat.le_trans (listMinLB_le_acc sw rs _) (Nat.min_le_right _ _)
    | tail _ htail =>
      exact ih (min acc (condLowerBoundK sw r)) htail

theorem le_listMinLB (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (F : List (AnchorState G₁ G₂)) (acc b : Nat)
    (hacc : b ≤ acc) (hmem : ∀ ρ ∈ F, b ≤ condLowerBoundK sw ρ) :
    b ≤ listMinLB sw F acc := by
  induction F generalizing acc with
  | nil => exact hacc
  | cons r rs ih =>
    apply ih
    · have hr := hmem r (List.Mem.head rs)
      omega
    · intro ρ hρ
      exact hmem ρ (List.Mem.tail r hρ)

/-- Global certified lower bound (at scale `sw.K * mcesDist`) of active frontier `(F, U)`. -/
noncomputable def globalLB (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (F : List (AnchorState G₁ G₂)) (U : Nat) : Nat :=
  listMinLB sw F (sw.K * U)

/-- Frontier completeness & incumbent soundness invariant (MCES analogue of `SearchInvariants.lean`):
    1. `U` is a valid upper bound on `mcesDist G₁ G₂`, and
    2. every partial bijection `π` strictly improving on `U` is covered by at least one active node `ρ ∈ F`. -/
structure FrontierInv {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (F : List (AnchorState G₁ G₂)) (U : Nat) : Prop where
  incumbent_sound : mcesDist G₁ G₂ ≤ U
  cover : ∀ π : PartialBij G₁ G₂, twoCost G₁ G₂ π < U → ∃ ρ ∈ F, ρ.Extends π

/-- Headline Theorem: Initial Frontier Invariant at depth 0. -/
theorem frontier_inv_init {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (U₀ : Nat) (hU : mcesDist G₁ G₂ ≤ U₀) :
    FrontierInv G₁ G₂ [AnchorState.empty G₁ G₂] U₀ where
  incumbent_sound := hU
  cover := fun π _ => ⟨AnchorState.empty G₁ G₂, List.Mem.head _, AnchorState.extends_empty π⟩

/-- Headline Theorem: Global Two-Sided Certified Sandwich.
    Under `FrontierInv G₁ G₂ F U`,
    `globalLB sw F U ≤ sw.K * mcesDist G₁ G₂ ≤ sw.K * U`. -/
theorem frontier_global_sandwich (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {F : List (AnchorState G₁ G₂)} {U : Nat}
    (hinv : FrontierInv G₁ G₂ F U) :
    globalLB sw F U ≤ sw.K * mcesDist G₁ G₂ ∧
    sw.K * mcesDist G₁ G₂ ≤ sw.K * U := by
  constructor
  · by_cases hlt : mcesDist G₁ G₂ < U
    · obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
      obtain ⟨ρ, hmem, hext⟩ := hinv.cover π (hπ ▸ hlt)
      have h1 : globalLB sw F U ≤ condLowerBoundK sw ρ :=
        listMinLB_le_mem sw F (sw.K * U) hmem
      have h2 : condLowerBoundK sw ρ ≤ sw.K * twoCost G₁ G₂ π :=
        condLowerBound_sound sw ρ π hext
      rw [hπ] at h2
      exact Nat.le_trans h1 h2
    · have heq : mcesDist G₁ G₂ = U := by have := hinv.incumbent_sound; omega
      rw [heq]
      exact listMinLB_le_acc sw F (sw.K * U)
  · exact Nat.mul_le_mul_left sw.K hinv.incumbent_sound

/-- Headline Theorem: Empty Frontier Certifies Exact Global Optimality. -/
theorem frontier_empty_exact {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {U : Nat} (hinv : FrontierInv G₁ G₂ [] U) :
    U = mcesDist G₁ G₂ := by
  obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
  have hle := hinv.incumbent_sound
  rcases Nat.eq_or_lt_of_le hle with heq | hlt
  · exact heq.symm
  · obtain ⟨_, hmem, _⟩ := hinv.cover π (hπ ▸ hlt)
    cases hmem

/-- Headline Theorem: Zero-Gap Instant Certification (works at ANY depth, including k = 0!).
    Whenever `globalLB sw F U = sw.K * U`, `U = mcesDist G₁ G₂` exactly. -/
theorem zero_gap_instant_exact (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {F : List (AnchorState G₁ G₂)} {U : Nat}
    (hinv : FrontierInv G₁ G₂ F U)
    (hgap : globalLB sw F U = sw.K * U) :
    U = mcesDist G₁ G₂ := by
  have ⟨hL, hU⟩ := frontier_global_sandwich sw hinv
  rw [hgap] at hL
  have hmul : sw.K * mcesDist G₁ G₂ = sw.K * U := Nat.le_antisymm hU hL
  exact (Nat.eq_of_mul_eq_mul_left sw.K_pos hmul).symm

/-- Headline Theorem: Anytime ε-Approximation Certificate (both incumbent and midpoint). -/
theorem anytime_epsilon_certificate (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {F : List (AnchorState G₁ G₂)} {U ε : Nat}
    (hinv : FrontierInv G₁ G₂ F U)
    (hgap : sw.K * U - globalLB sw F U ≤ sw.K * ε) :
    mcesDist G₁ G₂ ≤ U ∧
    U ≤ mcesDist G₁ G₂ + ε ∧
    absDiff (2 * (sw.K * mcesDist G₁ G₂)) (globalLB sw F U + sw.K * U) ≤
      sw.K * U - globalLB sw F U := by
  have ⟨hL, hU⟩ := frontier_global_sandwich sw hinv
  have hKpos := sw.K_pos
  refine ⟨hinv.incumbent_sound, ?_, ?_⟩
  · have hmul : sw.K * U ≤ sw.K * (mcesDist G₁ G₂ + ε) := by
      rw [Nat.mul_add]; omega
    exact Nat.le_of_mul_le_mul_left hmul hKpos
  · unfold absDiff; split <;> omega

/-- Headline Theorem: 100% Sound Myopic-MCES Threshold Early Termination.
    If `sw.K * τ < globalLB sw F U`, then `τ < mcesDist G₁ G₂` is provably certified. -/
theorem myopic_threshold_sound (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {F : List (AnchorState G₁ G₂)} {U τ : Nat}
    (hinv : FrontierInv G₁ G₂ F U)
    (hgt : sw.K * τ < globalLB sw F U) :
    τ < mcesDist G₁ G₂ := by
  have ⟨hL, _⟩ := frontier_global_sandwich sw hinv
  have hmul : sw.K * τ < sw.K * mcesDist G₁ G₂ := Nat.lt_of_lt_of_le hgt hL
  exact Nat.lt_of_mul_lt_mul_left hmul

/-! ## 2. Complete Single-Vertex Expansion, Order-Invariant Pruning & Monotonicity -/

/-- Enumerate all valid `commitMap` children of `ρ` on free vertex `uStar` for `v ∈ Fin n₂`,
    plus the `commitUnmap` child `uStar ↦ ⊥`. -/
def expandAux {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none) :
    (k : Nat) → k ≤ n₂ → List (AnchorState G₁ G₂)
  | 0, _ => [ρ.commitUnmap uStar hu]
  | k + 1, hk =>
    let v : Fin n₂ := ⟨k, hk⟩
    let rest := expandAux ρ uStar hu k (Nat.le_of_succ_le hk)
    match hv : ρ.decided₂ v with
    | some _ => rest
    | none =>
      if hlab : G₁.label uStar = G₂.label v then
        ρ.commitMap uStar v hu hv hlab :: rest
      else
        rest

/-- Complete list of child anchor states branching on free vertex `uStar`. -/
def childrenOf {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none) :
    List (AnchorState G₁ G₂) :=
  expandAux ρ uStar hu n₂ (Nat.le_refl n₂)

theorem mem_expandAux_unmap {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none)
    (k : Nat) (hk : k ≤ n₂) :
    ρ.commitUnmap uStar hu ∈ expandAux ρ uStar hu k hk := by
  induction k with
  | zero => exact List.Mem.head _
  | succ k ih =>
    unfold expandAux; dsimp only
    split
    · exact ih (Nat.le_of_succ_le hk)
    · split
      · exact List.Mem.tail _ (ih (Nat.le_of_succ_le hk))
      · exact ih (Nat.le_of_succ_le hk)

theorem mem_expandAux_map {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none)
    (k : Nat) (hk : k ≤ n₂) (v : Fin n₂) (hvlt : v.val < k)
    (hv : ρ.decided₂ v = none) (hlab : G₁.label uStar = G₂.label v) :
    ρ.commitMap uStar v hu hv hlab ∈ expandAux ρ uStar hu k hk := by
  induction k with
  | zero => omega
  | succ k ih =>
    unfold expandAux; dsimp only
    by_cases heq : v.val = k
    · have hveq : (⟨k, hk⟩ : Fin n₂) = v := Fin.ext heq.symm
      subst hveq
      split
      · rename_i hsome; rw [hv] at hsome; cases hsome
      · simp only [hlab, ↓reduceDIte]
        exact List.Mem.head _
    · have hlt : v.val < k := by omega
      have hmem := ih (Nat.le_of_succ_le hk) hlt
      split
      · exact hmem
      · split
        · exact List.Mem.tail _ hmem
        · exact hmem

theorem expandAux_prop {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none)
    (P : AnchorState G₁ G₂ → Prop)
    (hunmap : P (ρ.commitUnmap uStar hu))
    (hmap : ∀ (v : Fin n₂) (hv : ρ.decided₂ v = none) (hlab : G₁.label uStar = G₂.label v),
      P (ρ.commitMap uStar v hu hv hlab))
    (k : Nat) (hk : k ≤ n₂) :
    ∀ ρ' ∈ expandAux ρ uStar hu k hk, P ρ' := by
  induction k with
  | zero =>
    intro ρ' hmem; cases hmem with
    | head => exact hunmap
    | tail _ h => cases h
  | succ k ih =>
    intro ρ' hmem
    unfold expandAux at hmem; dsimp only at hmem
    split at hmem
    · exact ih (Nat.le_of_succ_le hk) ρ' hmem
    · rename_i hv
      split at hmem
      · rename_i hlab
        cases hmem with
        | head => exact hmap ⟨k, hk⟩ hv hlab
        | tail _ ht => exact ih (Nat.le_of_succ_le hk) ρ' ht
      · exact ih (Nat.le_of_succ_le hk) ρ' hmem

/-- Every extension `π ⊇ ρ` extends at least one child in `childrenOf ρ uStar hu`. -/
theorem childrenOf_complete {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none)
    (π : PartialBij G₁ G₂) (hext : ρ.Extends π) :
    ∃ ρ' ∈ childrenOf ρ uStar hu, ρ'.Extends π := by
  cases hf : π.fwd uStar with
  | none =>
    refine ⟨ρ.commitUnmap uStar hu, mem_expandAux_unmap ρ uStar hu n₂ (Nat.le_refl n₂), ?_⟩
    constructor
    · intro u v hd
      by_cases hu' : u = uStar
      · subst hu'; simp [AnchorState.commitUnmap] at hd
      · simp only [AnchorState.commitUnmap, hu', ↓reduceIte] at hd
        exact hext.1 u v hd
    · intro u hd
      by_cases hu' : u = uStar
      · subst hu'; exact hf
      · simp only [AnchorState.commitUnmap, hu', ↓reduceIte] at hd
        exact hext.2 u hd
  | some vStar =>
    have hv : ρ.decided₂ vStar = none := ρ.extends_free_maps_free hext hu hf
    have hlab : G₁.label uStar = G₂.label vStar := π.label_pres uStar vStar hf
    refine ⟨ρ.commitMap uStar vStar hu hv hlab,
            mem_expandAux_map ρ uStar hu n₂ (Nat.le_refl n₂) vStar vStar.isLt hv hlab, ?_⟩
    constructor
    · intro u v hd
      by_cases hu' : u = uStar
      · subst hu'; simp [AnchorState.commitMap] at hd; subst hd; exact hf
      · simp only [AnchorState.commitMap, hu', ↓reduceIte] at hd
        exact hext.1 u v hd
    · intro u hd
      by_cases hu' : u = uStar
      · subst hu'; simp [AnchorState.commitMap] at hd
      · simp only [AnchorState.commitMap, hu', ↓reduceIte] at hd
        exact hext.2 u hd

/-- Every child in `childrenOf ρ uStar hu` has `condLowerBoundK ≥ condLowerBoundK ρ`. -/
theorem childrenOf_monotone (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none) :
    ∀ ρ' ∈ childrenOf ρ uStar hu, condLowerBoundK sw ρ ≤ condLowerBoundK sw ρ' :=
  expandAux_prop ρ uStar hu (fun ρ' => condLowerBoundK sw ρ ≤ condLowerBoundK sw ρ')
    (condLowerBound_monotone_unmap sw ρ uStar hu)
    (fun v hv hlab => condLowerBound_monotone_map sw ρ uStar v hu hv hlab)
    n₂ (Nat.le_refl n₂)

/-- Every child in `childrenOf ρ uStar hu` decides `uStar` (and preserves all previously decided vertices). -/
theorem childrenOf_decides {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none) :
    ∀ ρ' ∈ childrenOf ρ uStar hu,
      ρ'.decided₁ uStar ≠ none ∧
      (∀ u, ρ.decided₁ u ≠ none → ρ'.decided₁ u ≠ none) :=
  expandAux_prop ρ uStar hu
    (fun ρ' => ρ'.decided₁ uStar ≠ none ∧ (∀ u, ρ.decided₁ u ≠ none → ρ'.decided₁ u ≠ none))
    ⟨by simp [AnchorState.commitUnmap],
     fun u hne => by by_cases h : u = uStar <;> simp [AnchorState.commitUnmap, h, hne]⟩
    (fun v hv hlab =>
      ⟨by simp [AnchorState.commitMap],
       fun u hne => by by_cases h : u = uStar <;> simp [AnchorState.commitMap, h, hne]⟩)
    n₂ (Nat.le_refl n₂)

/-- Pruned children: keep only children whose conditional lower bound is strictly below `sw.K * U'`. -/
noncomputable def prunedChildren (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none) (U' : Nat) :
    List (AnchorState G₁ G₂) :=
  (childrenOf ρ uStar hu).filter (fun ρ' => decide (condLowerBoundK sw ρ' < sw.K * U'))

/-- Headline Theorem: Order-Invariant Branch-and-Bound Frontier Preservation.
    Expanding ANY node `ρ` at ANY position in `F = pre ++ [ρ] ++ post` on ANY free vertex `uStar`,
    with ANY improved valid incumbent `U' ≤ U` and exact bound pruning `condLowerBoundK < K * U'`,
    preserves `FrontierInv`! -/
theorem frontier_inv_step (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (pre post : List (AnchorState G₁ G₂))
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none)
    (U U' : Nat) (hU'_le : U' ≤ U) (hU'_sound : mcesDist G₁ G₂ ≤ U')
    (hinv : FrontierInv G₁ G₂ (pre ++ ρ :: post) U) :
    FrontierInv G₁ G₂ (pre ++ prunedChildren sw ρ uStar hu U' ++ post) U' where
  incumbent_sound := hU'_sound
  cover := by
    intro π hlt
    have hltU : twoCost G₁ G₂ π < U := Nat.lt_of_lt_of_le hlt hU'_le
    obtain ⟨r, hmem, hext⟩ := hinv.cover π hltU
    rw [List.mem_append] at hmem
    rcases hmem with hpre | hrest
    · exact ⟨r, List.mem_append_left post (List.mem_append_left _ hpre), hext⟩
    · cases hrest with
      | head =>
        obtain ⟨ρ', hchild, hext'⟩ := childrenOf_complete ρ uStar hu π hext
        have hlb : condLowerBoundK sw ρ' ≤ sw.K * twoCost G₁ G₂ π :=
          condLowerBound_sound sw ρ' π hext'
        have hstrict : condLowerBoundK sw ρ' < sw.K * U' :=
          Nat.lt_of_le_of_lt hlb (Nat.mul_lt_mul_of_pos_left hlt sw.K_pos)
        have hkept : ρ' ∈ prunedChildren sw ρ uStar hu U' := by
          unfold prunedChildren
          rw [List.mem_filter]
          exact ⟨hchild, decide_eq_true hstrict⟩
        exact ⟨ρ', List.mem_append_left post (List.mem_append_right pre hkept), hext'⟩
      | tail _ hpost =>
        exact ⟨r, List.mem_append_right _ hpost, hext⟩

/-- Headline Theorem: Exact Monotonicity of the Two-Sided Sandwich Under Any Expansion Step.
    Every branch-and-bound refinement step monotonically tightens BOTH bounds:
    `globalLB(F, U) ≤ globalLB(F', U') ≤ K * mcesDist ≤ K * U' ≤ K * U`. -/
theorem frontier_monotone_step (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (pre post : List (AnchorState G₁ G₂))
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none)
    (U U' : Nat) (hU'_le : U' ≤ U) (hU'_sound : mcesDist G₁ G₂ ≤ U')
    (hinv : FrontierInv G₁ G₂ (pre ++ ρ :: post) U) :
    let F  := pre ++ ρ :: post
    let F' := pre ++ prunedChildren sw ρ uStar hu U' ++ post
    globalLB sw F U ≤ globalLB sw F' U' ∧
    globalLB sw F' U' ≤ sw.K * mcesDist G₁ G₂ ∧
    sw.K * mcesDist G₁ G₂ ≤ sw.K * U' ∧
    sw.K * U' ≤ sw.K * U := by
  intro F F'
  have hinv' := frontier_inv_step sw pre post ρ uStar hu U U' hU'_le hU'_sound hinv
  have ⟨hL', hU'⟩ := frontier_global_sandwich sw hinv'
  have hL_sand := (frontier_global_sandwich sw hinv).1
  refine ⟨?_, hL', hU', Nat.mul_le_mul_left sw.K hU'_le⟩
  unfold globalLB
  apply le_listMinLB
  · -- globalLB sw F U ≤ sw.K * U' (since globalLB sw F U ≤ sw.K * mcesDist ≤ sw.K * U')
    exact Nat.le_trans hL_sand hU'
  · intro r hr
    dsimp only [F'] at hr
    rw [List.mem_append, List.mem_append] at hr
    rcases hr with (hpre | hchild) | hpost
    · exact listMinLB_le_mem sw F (sw.K * U) (List.mem_append_left _ hpre)
    · unfold prunedChildren at hchild
      rw [List.mem_filter] at hchild
      have hρ_mem : ρ ∈ F := List.mem_append_right pre (List.Mem.head post)
      have h1 : globalLB sw F U ≤ condLowerBoundK sw ρ :=
        listMinLB_le_mem sw F (sw.K * U) hρ_mem
      have h2 : condLowerBoundK sw ρ ≤ condLowerBoundK sw r :=
        childrenOf_monotone sw ρ uStar hu r hchild.1
      exact Nat.le_trans h1 h2
    · exact listMinLB_le_mem sw F (sw.K * U) (List.mem_append_right pre (List.Mem.tail ρ hpost))

/-! ## 3. Depth-k Certified Approximation Hierarchy & Finite Exact Convergence -/

/-- Expand every node in a frontier list on vertex `uStar` (leaving already-decided nodes intact). -/
def expandFrontierOn {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (uStar : Fin n₁) : List (AnchorState G₁ G₂) → List (AnchorState G₁ G₂)
  | [] => []
  | ρ :: rs =>
    let tail := expandFrontierOn uStar rs
    match hu : ρ.decided₁ uStar with
    | none => childrenOf ρ uStar hu ++ tail
    | some _ => ρ :: tail

/-- Depth-k complete anchor frontier: decides vertices `0, 1, ..., k-1` of `G₁`. -/
def depthFrontier {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    (k : Nat) → k ≤ n₁ → List (AnchorState G₁ G₂)
  | 0, _ => [AnchorState.empty G₁ G₂]
  | k + 1, hk => expandFrontierOn ⟨k, hk⟩ (depthFrontier G₁ G₂ k (Nat.le_of_succ_le hk))

/-- Minimum primal upper bound across all nodes of a frontier list. -/
noncomputable def listMinUB (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} : List (AnchorState G₁ G₂) → Nat → Nat
  | [], acc => acc
  | ρ :: rs, acc => listMinUB sw rs (min acc (condUpperBound sw ρ))

theorem listMinUB_le_acc (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (F : List (AnchorState G₁ G₂)) (acc : Nat) :
    listMinUB sw F acc ≤ acc := by
  induction F generalizing acc with
  | nil => exact Nat.le_refl acc
  | cons ρ rs ih => exact Nat.le_trans (ih _) (Nat.min_le_left _ _)

theorem listMinUB_le_mem (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (F : List (AnchorState G₁ G₂)) (acc : Nat) {ρ : AnchorState G₁ G₂} (hmem : ρ ∈ F) :
    listMinUB sw F acc ≤ condUpperBound sw ρ := by
  induction F generalizing acc with
  | nil => cases hmem
  | cons r rs ih =>
    cases hmem with
    | head => exact Nat.le_trans (listMinUB_le_acc sw rs _) (Nat.min_le_right _ _)
    | tail _ ht => exact ih _ ht

theorem le_listMinUB (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (F : List (AnchorState G₁ G₂)) (acc b : Nat)
    (hacc : b ≤ acc) (hmem : ∀ ρ ∈ F, b ≤ condUpperBound sw ρ) :
    b ≤ listMinUB sw F acc := by
  induction F generalizing acc with
  | nil => exact hacc
  | cons r rs ih =>
    apply ih
    · have hr := hmem r (List.Mem.head rs); omega
    · intro ρ hρ; exact hmem ρ (List.Mem.tail r hρ)

/-- Depth-k certified upper bound `U_k`. -/
noncomputable def depthUB (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (k : Nat) (hk : k ≤ n₁) : Nat :=
  listMinUB sw (depthFrontier G₁ G₂ k hk) (twoW G₁ + twoW G₂)

/-- Depth-k certified lower bound `L_k` (at scale `sw.K * mcesDist`). -/
noncomputable def depthLB (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (k : Nat) (hk : k ≤ n₁) : Nat :=
  globalLB sw (depthFrontier G₁ G₂ k hk) (depthUB sw G₁ G₂ k hk)

theorem expandFrontierOn_cover {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (uStar : Fin n₁) (F : List (AnchorState G₁ G₂)) (π : PartialBij G₁ G₂)
    (hcov : ∃ ρ ∈ F, ρ.Extends π) :
    ∃ ρ' ∈ expandFrontierOn uStar F, ρ'.Extends π := by
  induction F with
  | nil => obtain ⟨_, h, _⟩ := hcov; cases h
  | cons r rs ih =>
    obtain ⟨ρ, hmem, hext⟩ := hcov
    unfold expandFrontierOn; dsimp only
    cases hmem with
    | head =>
      split
      · rename_i hu
        obtain ⟨ρ', hch, hext'⟩ := childrenOf_complete r uStar hu π hext
        exact ⟨ρ', List.mem_append_left _ hch, hext'⟩
      · exact ⟨r, List.Mem.head _, hext⟩
    | tail _ ht =>
      obtain ⟨ρ', hmem', hext'⟩ := ih ⟨ρ, ht, hext⟩
      split
      · exact ⟨ρ', List.mem_append_right _ hmem', hext'⟩
      · exact ⟨ρ', List.Mem.tail _ hmem', hext'⟩

theorem depthFrontier_cover {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (k : Nat) (hk : k ≤ n₁) (π : PartialBij G₁ G₂) :
    ∃ ρ ∈ depthFrontier G₁ G₂ k hk, ρ.Extends π := by
  induction k with
  | zero => exact ⟨AnchorState.empty G₁ G₂, List.Mem.head _, AnchorState.extends_empty π⟩
  | succ k ih =>
    exact expandFrontierOn_cover ⟨k, hk⟩ _ π (ih (Nat.le_of_succ_le hk))

theorem depthFrontier_decided_below {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (k : Nat) (hk : k ≤ n₁) :
    ∀ ρ ∈ depthFrontier G₁ G₂ k hk, ∀ u : Fin n₁, u.val < k → ρ.decided₁ u ≠ none := by
  induction k with
  | zero => intro _ _ _ hlt; omega
  | succ k ih =>
    have ih' := ih (Nat.le_of_succ_le hk)
    -- Prove by induction on the frontier list F = depthFrontier G₁ G₂ k _
    suffices ∀ F : List (AnchorState G₁ G₂),
        (∀ r ∈ F, ∀ u : Fin n₁, u.val < k → r.decided₁ u ≠ none) →
        ∀ ρ' ∈ expandFrontierOn ⟨k, hk⟩ F, ∀ u : Fin n₁, u.val < k + 1 → ρ'.decided₁ u ≠ none by
      exact this (depthFrontier G₁ G₂ k (Nat.le_of_succ_le hk)) ih'
    intro F hF
    induction F with
    | nil => intro _ hmem; cases hmem
    | cons r rs ihrs =>
      intro ρ' hmem u hu
      unfold expandFrontierOn at hmem; dsimp only at hmem
      split at hmem
      · rename_i hr
        rw [List.mem_append] at hmem
        rcases hmem with hch | htail
        · have ⟨hdec_k, hpres⟩ := childrenOf_decides r ⟨k, hk⟩ hr ρ' hch
          by_cases heq : u.val = k
          · have hueq : u = ⟨k, hk⟩ := Fin.ext heq
            subst hueq; exact hdec_k
          · exact hpres u (hF r (List.Mem.head rs) u (by omega))
        · exact ihrs (fun x hx => hF x (List.Mem.tail r hx)) ρ' htail u hu
      · rename_i v hr
        cases hmem with
        | head =>
          by_cases heq : u.val = k
          · have hueq : u = ⟨k, hk⟩ := Fin.ext heq
            subst hueq; simp [hr]
          · exact hF r (List.Mem.head rs) u (by omega)
        | tail _ htail =>
          exact ihrs (fun x hx => hF x (List.Mem.tail r hx)) ρ' htail u hu

theorem depthFrontier_inv (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (k : Nat) (hk : k ≤ n₁) :
    FrontierInv G₁ G₂ (depthFrontier G₁ G₂ k hk) (depthUB sw G₁ G₂ k hk) where
  incumbent_sound := by
    unfold depthUB
    apply le_listMinUB
    · have := mcesDist_le G₁ G₂ (PartialBij.empty G₁ G₂)
      rwa [twoCost_empty] at this
    · intro ρ _; exact (condUpperBound_sound sw ρ).1
  cover := fun π _ => depthFrontier_cover G₁ G₂ k hk π

/-- Helper: Every node in `expandFrontierOn uStar F` has a parent in `F` with ≤ `condLowerBoundK`. -/
theorem expandFrontierOn_lb_ge (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (uStar : Fin n₁) (F : List (AnchorState G₁ G₂)) :
    ∀ ρ' ∈ expandFrontierOn uStar F, ∃ ρ ∈ F, condLowerBoundK sw ρ ≤ condLowerBoundK sw ρ' := by
  induction F with
  | nil => intro _ h; cases h
  | cons r rs ih =>
    intro ρ' hmem
    unfold expandFrontierOn at hmem; dsimp only at hmem
    split at hmem
    · rename_i hr
      rw [List.mem_append] at hmem
      rcases hmem with hch | htail
      · exact ⟨r, List.Mem.head rs, childrenOf_monotone sw r uStar hr ρ' hch⟩
      · obtain ⟨ρ, hρ, hle⟩ := ih ρ' htail
        exact ⟨ρ, List.Mem.tail r hρ, hle⟩
    · cases hmem with
      | head => exact ⟨r, List.Mem.head rs, Nat.le_refl _⟩
      | tail _ htail =>
        obtain ⟨ρ, hρ, hle⟩ := ih ρ' htail
        exact ⟨ρ, List.Mem.tail r hρ, hle⟩

/-- Helper: Every node `ρ ∈ F` has a child in `expandFrontierOn uStar F` with ≤ `condUpperBound`. -/
theorem expandFrontierOn_ub_le (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (uStar : Fin n₁) (F : List (AnchorState G₁ G₂)) :
    ∀ ρ ∈ F, ∃ ρ' ∈ expandFrontierOn uStar F, condUpperBound sw ρ' ≤ condUpperBound sw ρ := by
  induction F with
  | nil => intro _ h; cases h
  | cons r rs ih =>
    intro ρ hmem
    unfold expandFrontierOn; dsimp only
    cases hmem with
    | head =>
      split
      · rename_i hr
        obtain ⟨π, hext, hπ⟩ := (condUpperBound_sound sw r).2
        obtain ⟨ρ', hch, hext'⟩ := childrenOf_complete r uStar hr π hext
        have hle : condUpperBound sw ρ' ≤ twoCost G₁ G₂ π :=
          natMin_le (fun d => ∃ π : PartialBij G₁ G₂, ρ'.Extends π ∧ twoCost G₁ G₂ π = d) _
            ⟨π, hext', rfl⟩
        exact ⟨ρ', List.mem_append_left _ hch, hπ ▸ hle⟩
      · exact ⟨r, List.Mem.head _, Nat.le_refl _⟩
    | tail _ ht =>
      obtain ⟨ρ', hmem', hle⟩ := ih ρ ht
      split
      · exact ⟨ρ', List.mem_append_right _ hmem', hle⟩
      · exact ⟨ρ', List.Mem.tail _ hmem', hle⟩

/-- Headline Theorem: Monotone Two-Sided Convergence Hierarchy Across Depth Levels.
    For EVERY level `k < n₁`, refining from depth `k` to `k + 1` monotonically tightens
    BOTH the certified lower bound and the certified upper bound around `mcesDist`:
    `depthLB(k) ≤ depthLB(k+1) ≤ K * mcesDist(G₁, G₂) ≤ K * depthUB(k+1) ≤ K * depthUB(k)`. -/
theorem level_hierarchy_monotone (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (k : Nat) (hk : k + 1 ≤ n₁) :
    let hk0 := Nat.le_of_succ_le hk
    depthLB sw G₁ G₂ k hk0 ≤ depthLB sw G₁ G₂ (k + 1) hk ∧
    depthLB sw G₁ G₂ (k + 1) hk ≤ sw.K * mcesDist G₁ G₂ ∧
    sw.K * mcesDist G₁ G₂ ≤ sw.K * depthUB sw G₁ G₂ (k + 1) hk ∧
    sw.K * depthUB sw G₁ G₂ (k + 1) hk ≤ sw.K * depthUB sw G₁ G₂ k hk0 := by
  intro hk0
  have hinv0 := depthFrontier_inv sw G₁ G₂ k hk0
  have hinv1 := depthFrontier_inv sw G₁ G₂ (k + 1) hk
  have ⟨hL0, _⟩ := frontier_global_sandwich sw hinv0
  have ⟨hL1, hU1⟩ := frontier_global_sandwich sw hinv1
  have hUB_mono : depthUB sw G₁ G₂ (k + 1) hk ≤ depthUB sw G₁ G₂ k hk0 := by
    unfold depthUB
    apply le_listMinUB
    · exact listMinUB_le_acc sw _ _
    · intro ρ hρ
      obtain ⟨ρ', hρ', hle⟩ := expandFrontierOn_ub_le sw ⟨k, hk⟩ (depthFrontier G₁ G₂ k hk0) ρ hρ
      exact Nat.le_trans (listMinUB_le_mem sw _ _ hρ') hle
  have hLB_mono : depthLB sw G₁ G₂ k hk0 ≤ depthLB sw G₁ G₂ (k + 1) hk := by
    unfold depthLB globalLB
    apply le_listMinLB
    · exact Nat.le_trans hL0 hU1
    · intro ρ' hρ'
      obtain ⟨ρ, hρ, hle⟩ := expandFrontierOn_lb_ge sw ⟨k, hk⟩ (depthFrontier G₁ G₂ k hk0) ρ' hρ'
      exact Nat.le_trans (listMinLB_le_mem sw _ _ hρ) hle
  exact ⟨hLB_mono, hL1, hU1, Nat.mul_le_mul_left sw.K hUB_mono⟩

/-- Headline Theorem: Provable Finite Exact Convergence to Exact MCES Distance!
    At depth `k = n₁`, BOTH the certified lower bound `depthLB` and the certified upper bound
    `depthUB` converge to the EXACT MCES distance with zero approximation gap:
    `depthLB(n₁) = sw.K * mcesDist(G₁, G₂) = sw.K * depthUB(n₁)`. -/
theorem finite_exact_convergence (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    depthLB sw G₁ G₂ n₁ (Nat.le_refl n₁) = sw.K * mcesDist G₁ G₂ ∧
    depthUB sw G₁ G₂ n₁ (Nat.le_refl n₁) = mcesDist G₁ G₂ := by
  have hinv := depthFrontier_inv sw G₁ G₂ n₁ (Nat.le_refl n₁)
  have ⟨hL, hU⟩ := frontier_global_sandwich sw hinv
  -- Every leaf ρ ∈ depthFrontier n₁ has ALL vertices of G₁ decided!
  have hall_comp : ∀ ρ ∈ depthFrontier G₁ G₂ n₁ (Nat.le_refl n₁),
      ∀ u : Fin n₁, ρ.decided₁ u ≠ none :=
    fun ρ hρ u => depthFrontier_decided_below G₁ G₂ n₁ (Nat.le_refl n₁) ρ hρ u u.isLt
  -- Hence every leaf satisfies condLowerBoundK sw ρ = sw.K * twoCost(ρ.toPartialBij) ≥ sw.K * mcesDist!
  have hLB_ge : sw.K * mcesDist G₁ G₂ ≤ depthLB sw G₁ G₂ n₁ (Nat.le_refl n₁) := by
    unfold depthLB globalLB
    apply le_listMinLB
    · exact hU
    · intro ρ hρ
      rw [condLowerBound_exact_of_complete sw ρ (hall_comp ρ hρ)]
      exact Nat.mul_le_mul_left sw.K (mcesDist_le G₁ G₂ ρ.toPartialBij)
  -- And for the optimal bijection π* attaining mcesDist, its covering leaf ρ* has
  -- condUpperBound sw ρ* ≤ twoCost π* = mcesDist, so depthUB ≤ mcesDist!
  have hUB_le : depthUB sw G₁ G₂ n₁ (Nat.le_refl n₁) ≤ mcesDist G₁ G₂ := by
    obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
    obtain ⟨ρ, hρ, hext⟩ := depthFrontier_cover G₁ G₂ n₁ (Nat.le_refl n₁) π
    have h1 : depthUB sw G₁ G₂ n₁ (Nat.le_refl n₁) ≤ condUpperBound sw ρ :=
      listMinUB_le_mem sw _ _ hρ
    have h2 : condUpperBound sw ρ ≤ twoCost G₁ G₂ π :=
      natMin_le (fun d => ∃ π : PartialBij G₁ G₂, ρ.Extends π ∧ twoCost G₁ G₂ π = d) _
        ⟨π, hext, rfl⟩
    omega
  have hUB_ge := hinv.incumbent_sound
  exact ⟨Nat.le_antisymm hL hLB_ge, Nat.le_antisymm hUB_le hUB_ge⟩

/-! ## 4. Exact Automorphism & Terminal-Sibling Orbit Quotient Pruning -/

/-- Graph automorphism `φ ∈ Aut(G₂)` fixing every committed anchor vertex in `ρ`. -/
def FixesAnchor {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (φ : MolIso G₂ G₂) : Prop :=
  ∀ u v, ρ.decided₁ u = some (some v) → φ.toFun v = v

/-- Transport a partial bijection `π : PartialBij G₁ G₂` by post-composing with an automorphism `φ ∈ Aut(G₂)`. -/
def transportByAut {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (π : PartialBij G₁ G₂) (φ : MolIso G₂ G₂) : PartialBij G₁ G₂ where
  fwd := fun u => match π.fwd u with | some v => some (φ.toFun v) | none => none
  bwd := fun v => π.bwd (φ.invFun v)
  fwd_bwd := by
    intro u v; constructor
    · intro hf
      cases h1 : π.fwd u with
      | none => simp [h1] at hf
      | some v0 =>
        simp only [h1, Option.some.injEq] at hf
        subst hf
        rw [φ.left_inv]
        exact (π.fwd_bwd u v0).mp h1
    · intro hb
      have hf := (π.fwd_bwd u (φ.invFun v)).mpr hb
      simp [hf, φ.right_inv]
  label_pres := by
    intro u v hf
    cases h1 : π.fwd u with
    | none => simp [h1] at hf
    | some v0 =>
      simp only [h1, Option.some.injEq] at hf
      subst hf
      exact (π.label_pres u v0 h1).trans (φ.label_eq v0)

/-- Headline Theorem: Exact Cost Invariance Under Graph Automorphism Transport.
    Post-composing ANY partial bijection `π` with ANY `φ ∈ Aut(G₂)` preserves `twoCost` identically. -/
theorem twoCost_transportByAut {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (π : PartialBij G₁ G₂) (φ : MolIso G₂ G₂) :
    twoCost G₁ G₂ (transportByAut π φ) = twoCost G₁ G₂ π := by
  have hov : twoOverlap G₁ G₂ (transportByAut π φ) = twoOverlap G₁ G₂ π := by
    unfold twoOverlap transportByAut; dsimp only
    apply sumFin_congr; intro u₁; apply sumFin_congr; intro u₂
    cases π.fwd u₁ with
    | none => rfl
    | some v₁ =>
      cases π.fwd u₂ with
      | none => rfl
      | some v₂ => simp [← φ.weight_eq v₁ v₂]
  have hd1 := twoCost_overlap_duality G₁ G₂ (transportByAut π φ)
  have hd2 := twoCost_overlap_duality G₁ G₂ π
  omega

/-- Headline Theorem: Exact Automorphism / Terminal-Sibling Orbit Pruning Soundness
    (Direct MCES Analogue of `tautomer-pub`'s Terminal Sibling-Group Quotient).
    If `φ ∈ Aut(G₂)` fixes all committed anchors of `ρ` and maps `v₁ ↦ v₂` (e.g. swapping
    two equivalent terminal methyls, oxygens, or halogens), then EVERY extension `π` mapping
    `u* ↦ v₁` has an exact cost-preserving twin `π' = φ ∘ π` mapping `u* ↦ v₂`.
    Consequently, branching on only ONE representative per `Aut_ρ(G₂)`-orbit is 100% lossless! -/
theorem automorphism_orbit_pruning {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (φ : MolIso G₂ G₂) (hfix : FixesAnchor ρ φ)
    (uStar : Fin n₁) (v₁ v₂ : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hv₁ : ρ.decided₂ v₁ = none) (hv₂ : ρ.decided₂ v₂ = none)
    (hlab₁ : G₁.label uStar = G₂.label v₁) (hlab₂ : G₁.label uStar = G₂.label v₂)
    (horbit : φ.toFun v₁ = v₂)
    (π : PartialBij G₁ G₂)
    (hext : (ρ.commitMap uStar v₁ hu hv₁ hlab₁).Extends π) :
    ∃ π' : PartialBij G₁ G₂,
      (ρ.commitMap uStar v₂ hu hv₂ hlab₂).Extends π' ∧
      twoCost G₁ G₂ π' = twoCost G₁ G₂ π := by
  refine ⟨transportByAut π φ, ?_, twoCost_transportByAut π φ⟩
  constructor
  · intro u v hd
    by_cases hu' : u = uStar
    · subst u
      simp only [AnchorState.commitMap, ↓reduceIte, Option.some.injEq] at hd
      cases hd
      have hf1 : π.fwd uStar = some v₁ := hext.1 uStar v₁ (by simp [AnchorState.commitMap])
      simp [transportByAut, hf1, horbit]
    · simp only [AnchorState.commitMap, hu', ↓reduceIte] at hd
      have hf : π.fwd u = some v := hext.1 u v (by simp [AnchorState.commitMap, hu', hd])
      simp [transportByAut, hf, hfix u v hd]
  · intro u hd
    by_cases hu' : u = uStar
    · subst hu'; simp [AnchorState.commitMap] at hd
    · simp only [AnchorState.commitMap, hu', ↓reduceIte] at hd
      have hf : π.fwd u = none := hext.2 u (by simp [AnchorState.commitMap, hu', hd])
      simp [transportByAut, hf]

end ApproxMces
