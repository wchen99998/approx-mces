/-
  ApproxMces/ExactReduction.lean

  Pillar 1 (Direct Analogue of tautomer-pub's Permanent Locking & Component Factorization):
  Exact static preprocessing reductions, exact component factorization,
  exact edge-cut Lipschitz stability sandwich, and fragment-stitching upper bounds.

  Key theorems:
  1. `unmatchable_edge_pruning`: Deleting statically unmatchable edges (whose endpoint
     element pair does not occur in the partner molecule) shifts mcesDist by their
     exact weight sum, with zero approximation error.
  2. `isolated_vertex_elimination`: Deleting isolated (degree-0) atoms leaves mcesDist
     strictly invariant.
  3. `label_disjoint_factorization`: For label-disjoint block graphs A₁ ⊔ B₁ and A₂ ⊔ B₂,
     mcesDist factorizes strictly additively: mcesDist (A₁ ⊔ B₁) (A₂ ⊔ B₂) =
     mcesDist A₁ A₂ + mcesDist B₁ B₂.
  4. `edge_cut_lipschitz_sandwich`: Deleting any edge cut-sets B₁ ⊆ E₁, B₂ ⊆ E₂ changes
     mcesDist by at most Δ = w(B₁) + w(B₂) in either direction.
  5. `fragment_stitching_upper_bound`: Stitching local bijections on vertex-disjoint
     fragments yields a valid global bijection recovering cross-cut overlap.
-/

import ApproxMces.GraphModel

namespace ApproxMces

/-! ## Helper Lemmas for Block Indexing on `Fin (n₁ + n₂)` -/

theorem not_natAdd_lt {n m : Nat} (j : Fin m) : ¬ ((Fin.natAdd n j).val < n) := by
  simp [Fin.natAdd]

theorem not_add_lt_left (n k : Nat) : ¬ (n + k < n) := by omega

theorem natAdd_sub_eq {n m : Nat} (j : Fin m) :
    (⟨(Fin.natAdd n j).val - n, by simp [Fin.natAdd]⟩ : Fin m) = j := by
  ext; simp [Fin.natAdd]

theorem castAdd_mk_eq {n m : Nat} (i : Fin n) :
    (⟨(Fin.castAdd m i).val, i.isLt⟩ : Fin n) = i := by
  ext; rfl

theorem add_eq_left_of_zero {a b c : Nat} (h1 : a = c) (h2 : b = 0) : a + b = c := by omega
theorem add_eq_right_of_zero {a b c : Nat} (h1 : a = 0) (h2 : b = c) : a + b = c := by omega

/-! ## 1. Exact Static Unmatchable-Edge Pruning -/

/-- Predicate: `G` contains at least one positive-weight bond between atoms of labels `a` and `b`. -/
def edgeTypeExists {n : Nat} (G : MolGraph n) (a b : Nat) : Prop :=
  ∃ x y : Fin n, G.w x y > 0 ∧ G.label x = a ∧ G.label y = b

theorem edgeTypeExists_symm {n : Nat} (G : MolGraph n) (a b : Nat) :
    edgeTypeExists G a b ↔ edgeTypeExists G b a := by
  constructor
  · rintro ⟨x, y, hw, hx, hy⟩
    exact ⟨y, x, by rwa [G.symm], hy, hx⟩
  · rintro ⟨x, y, hw, hx, hy⟩
    exact ⟨y, x, by rwa [G.symm], hy, hx⟩

/-- Prune every bond of `G₁` whose endpoint-label pair does not appear in `G₂`. -/
noncomputable def pruneGraph {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) : MolGraph n₁ where
  label := G₁.label
  w := fun u₁ u₂ =>
    match Classical.propDecidable (edgeTypeExists G₂ (G₁.label u₁) (G₁.label u₂)) with
    | isTrue _ => G₁.w u₁ u₂
    | isFalse _ => 0
  symm := by
    intro u₁ u₂
    cases Classical.propDecidable (edgeTypeExists G₂ (G₁.label u₁) (G₁.label u₂)) with
    | isTrue h =>
      cases Classical.propDecidable (edgeTypeExists G₂ (G₁.label u₂) (G₁.label u₁)) with
      | isTrue _ => exact G₁.symm u₁ u₂
      | isFalse h' => exact False.elim (h' ((edgeTypeExists_symm G₂ _ _).mp h))
    | isFalse h =>
      cases Classical.propDecidable (edgeTypeExists G₂ (G₁.label u₂) (G₁.label u₁)) with
      | isTrue h' => exact False.elim (h ((edgeTypeExists_symm G₂ _ _).mpr h'))
      | isFalse _ => rfl
  loopless := by
    intro u
    cases Classical.propDecidable (edgeTypeExists G₂ (G₁.label u) (G₁.label u)) with
    | isTrue _ => exact G₁.loopless u
    | isFalse _ => rfl

theorem pruneGraph_w_le {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (u₁ u₂ : Fin n₁) :
    (pruneGraph G₁ G₂).w u₁ u₂ ≤ G₁.w u₁ u₂ := by
  unfold pruneGraph; dsimp only
  cases Classical.propDecidable (edgeTypeExists G₂ (G₁.label u₁) (G₁.label u₂)) with
  | isTrue _ => exact Nat.le_refl _
  | isFalse _ => exact Nat.zero_le _

theorem twoW_prune_le {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    twoW (pruneGraph G₁ G₂) ≤ twoW G₁ := by
  unfold twoW wdeg
  apply sumFin_le; intro u₁
  apply sumFin_le; intro u₂
  exact pruneGraph_w_le G₁ G₂ u₁ u₂

/-- Exact doubled weight of statically unmatchable edges removed from `G₁`. -/
noncomputable def deadWeight {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) : Nat :=
  twoW G₁ - twoW (pruneGraph G₁ G₂)

/-- Transport a partial bijection between graphs with identical atom labels. -/
def PartialBij.relabelSame {n₁ n₂ : Nat}
    {G₁ G₁' : MolGraph n₁} {G₂ G₂' : MolGraph n₂}
    (π : PartialBij G₁ G₂)
    (h1 : G₁.label = G₁'.label) (h2 : G₂.label = G₂'.label) : PartialBij G₁' G₂' where
  fwd := π.fwd
  bwd := π.bwd
  fwd_bwd := π.fwd_bwd
  label_pres := by
    intro u v hf
    have := π.label_pres u v hf
    rw [← h1, ← h2]
    exact this

theorem twoOverlap_prune_eq {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) :
    twoOverlap G₁ G₂ π =
    twoOverlap (pruneGraph G₁ G₂) (pruneGraph G₂ G₁) (π.relabelSame rfl rfl) := by
  unfold twoOverlap PartialBij.relabelSame
  dsimp only
  apply sumFin_congr; intro u₁
  apply sumFin_congr; intro u₂
  cases h1 : π.fwd u₁ with
  | none => rfl
  | some v₁ =>
    cases h2 : π.fwd u₂ with
    | none => rfl
    | some v₂ =>
      have hl1 := π.label_pres u₁ v₁ h1
      have hl2 := π.label_pres u₂ v₂ h2
      unfold pruneGraph; dsimp only
      cases Classical.propDecidable (edgeTypeExists G₂ (G₁.label u₁) (G₁.label u₂)) with
      | isTrue he1 =>
        cases Classical.propDecidable (edgeTypeExists G₁ (G₂.label v₁) (G₂.label v₂)) with
        | isTrue he2 => rfl
        | isFalse he2 =>
          have hw1 : G₁.w u₁ u₂ = 0 := by
            rcases Nat.eq_zero_or_pos (G₁.w u₁ u₂) with hz | hpos
            · exact hz
            · exact False.elim (he2 ⟨u₁, u₂, hpos, hl1, hl2⟩)
          simp [hw1]
      | isFalse he1 =>
        have hw2 : G₂.w v₁ v₂ = 0 := by
          rcases Nat.eq_zero_or_pos (G₂.w v₁ v₂) with hz | hpos
          · exact hz
          · exact False.elim (he1 ⟨v₁, v₂, hpos, hl1.symm, hl2.symm⟩)
        cases Classical.propDecidable (edgeTypeExists G₁ (G₂.label v₁) (G₂.label v₂)) <;> simp [hw2]

theorem twoCost_prune_exact {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) :
    twoCost G₁ G₂ π =
    deadWeight G₁ G₂ + deadWeight G₂ G₁ +
    twoCost (pruneGraph G₁ G₂) (pruneGraph G₂ G₁) (π.relabelSame rfl rfl) := by
  have hd1 := twoCost_overlap_duality G₁ G₂ π
  have hd2 := twoCost_overlap_duality (pruneGraph G₁ G₂) (pruneGraph G₂ G₁) (π.relabelSame rfl rfl)
  have hov := twoOverlap_prune_eq G₁ G₂ π
  have hle1 := twoW_prune_le G₁ G₂
  have hle2 := twoW_prune_le G₂ G₁
  unfold deadWeight
  omega

/-- Headline Theorem: Exact Static Unmatchable-Edge Pruning.
    Deleting all bonds whose endpoint element pairs never occur in the partner molecule
    decomposes `mcesDist` additively with zero error. -/
theorem unmatchable_edge_pruning {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    mcesDist G₁ G₂ =
    deadWeight G₁ G₂ + deadWeight G₂ G₁ + mcesDist (pruneGraph G₁ G₂) (pruneGraph G₂ G₁) := by
  obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
  obtain ⟨π', hπ'⟩ := mcesDist_attained (pruneGraph G₁ G₂) (pruneGraph G₂ G₁)
  have h1 : deadWeight G₁ G₂ + deadWeight G₂ G₁ + mcesDist (pruneGraph G₁ G₂) (pruneGraph G₂ G₁) ≤
            mcesDist G₁ G₂ := by
    rw [← hπ, twoCost_prune_exact G₁ G₂ π]
    have hle := mcesDist_le (pruneGraph G₁ G₂) (pruneGraph G₂ G₁) (π.relabelSame rfl rfl)
    omega
  have h2 : mcesDist G₁ G₂ ≤
            deadWeight G₁ G₂ + deadWeight G₂ G₁ + mcesDist (pruneGraph G₁ G₂) (pruneGraph G₂ G₁) := by
    let π_orig : PartialBij G₁ G₂ := π'.relabelSame rfl rfl
    have hle := mcesDist_le G₁ G₂ π_orig
    have hex := twoCost_prune_exact G₁ G₂ π_orig
    have hsame : (π_orig.relabelSame (G₁' := pruneGraph G₁ G₂) (G₂' := pruneGraph G₂ G₁) rfl rfl) = π' := by
      cases π'; rfl
    rw [hsame, hπ'] at hex
    omega
  omega

/-! ## 2. Exact Isolated-Vertex Elimination -/

/-- Append `k` isolated (degree-0) vertices with arbitrary element labels to `G`. -/
def addIsolated {n k : Nat} (G : MolGraph n) (isoLabels : Fin k → Nat) : MolGraph (n + k) where
  label := fun i =>
    if h : i.val < n then G.label ⟨i.val, h⟩
    else isoLabels ⟨i.val - n, by omega⟩
  w := fun u v =>
    if hu : u.val < n then
      if hv : v.val < n then G.w ⟨u.val, hu⟩ ⟨v.val, hv⟩ else 0
    else 0
  symm := by
    intro u v
    by_cases hu : u.val < n <;> by_cases hv : v.val < n <;> simp [hu, hv, G.symm]
  loopless := by
    intro u
    by_cases hu : u.val < n <;> simp [hu, G.loopless]

theorem twoW_addIsolated {n k : Nat} (G : MolGraph n) (isoLabels : Fin k → Nat) :
    twoW (addIsolated G isoLabels) = twoW G := by
  unfold twoW wdeg addIsolated
  dsimp only
  rw [sumFin_add_split]
  have hright : sumFin k (fun j => sumFin (n + k) (fun v =>
      if hu : (Fin.natAdd n j).val < n then
        if hv : v.val < n then G.w ⟨(Fin.natAdd n j).val, hu⟩ ⟨v.val, hv⟩ else 0
      else 0)) = 0 := by
    rw [← sumFin_zero k]
    apply sumFin_congr; intro j
    simp [not_add_lt_left]
  rw [hright, Nat.add_zero]
  apply sumFin_congr; intro u
  rw [sumFin_add_split]
  have hr2 : sumFin k (fun j =>
      if hu : (Fin.castAdd k u).val < n then
        if hv : (Fin.natAdd n j).val < n then
          G.w ⟨(Fin.castAdd k u).val, hu⟩ ⟨(Fin.natAdd n j).val, hv⟩
        else 0
      else 0) = 0 := by
    rw [← sumFin_zero k]
    apply sumFin_congr; intro j
    simp [not_add_lt_left]
  rw [hr2, Nat.add_zero]
  apply sumFin_congr; intro v
  simp [u.isLt, v.isLt]

/-- Headline Theorem: Exact Isolated-Vertex Elimination.
    Adding or removing degree-0 atoms leaves exact MCES distance strictly invariant. -/
theorem isolated_vertex_elimination {n₁ k n₂ : Nat}
    (G₁ : MolGraph n₁) (isoLabels : Fin k → Nat) (G₂ : MolGraph n₂) :
    mcesDist (addIsolated G₁ isoLabels) G₂ = mcesDist G₁ G₂ := by
  have h1 : mcesDist G₁ G₂ ≤ mcesDist (addIsolated G₁ isoLabels) G₂ := by
    obtain ⟨π, hπ⟩ := mcesDist_attained (addIsolated G₁ isoLabels) G₂
    let π' : PartialBij G₁ G₂ := {
      fwd := fun u => π.fwd (Fin.castAdd k u)
      bwd := fun v => match π.bwd v with
        | some i => if h : i.val < n₁ then some ⟨i.val, h⟩ else none
        | none => none
      fwd_bwd := by
        intro u v; constructor
        · intro hf
          have hb := (π.fwd_bwd (Fin.castAdd k u) v).mp hf
          simp [hb, u.isLt]
        · intro hb
          cases hbw : π.bwd v with
          | none => simp [hbw] at hb
          | some i =>
            simp only [hbw] at hb
            by_cases hi : i.val < n₁
            · simp only [hi, ↓reduceDIte, Option.some.injEq] at hb
              have hiu : i = Fin.castAdd k u := Fin.ext (by simpa using congrArg Fin.val hb)
              subst hiu
              exact (π.fwd_bwd (Fin.castAdd k u) v).mpr hbw
            · simp [hi] at hb
      label_pres := by
        intro u v hf
        have hl := π.label_pres (Fin.castAdd k u) v hf
        simpa [addIsolated, u.isLt] using hl
    }
    have hov : twoOverlap (addIsolated G₁ isoLabels) G₂ π = twoOverlap G₁ G₂ π' := by
      unfold twoOverlap
      rw [sumFin_add_split]
      apply add_eq_left_of_zero
      · apply sumFin_congr; intro u₁
        rw [sumFin_add_split]
        apply add_eq_left_of_zero
        · apply sumFin_congr; intro u₂
          dsimp only [π']
          cases π.fwd (Fin.castAdd k u₁) <;> cases π.fwd (Fin.castAdd k u₂) <;>
            simp [addIsolated, u₁.isLt, u₂.isLt]
        · rw [← sumFin_zero k]; apply sumFin_congr; intro j
          cases π.fwd (Fin.castAdd k u₁) <;> cases π.fwd (Fin.natAdd n₁ j) <;>
            simp [addIsolated, u₁.isLt, not_add_lt_left]
      · rw [← sumFin_zero k]; apply sumFin_congr; intro j
        rw [← sumFin_zero (n₁ + k)]; apply sumFin_congr; intro u₂
        cases π.fwd (Fin.natAdd n₁ j) <;> cases π.fwd u₂ <;>
          simp [addIsolated, not_add_lt_left]
    have hd1 := twoCost_overlap_duality (addIsolated G₁ isoLabels) G₂ π
    have hd2 := twoCost_overlap_duality G₁ G₂ π'
    have hW := twoW_addIsolated G₁ isoLabels
    have hle := mcesDist_le G₁ G₂ π'
    omega
  have h2 : mcesDist (addIsolated G₁ isoLabels) G₂ ≤ mcesDist G₁ G₂ := by
    obtain ⟨π', hπ'⟩ := mcesDist_attained G₁ G₂
    let π : PartialBij (addIsolated G₁ isoLabels) G₂ := {
      fwd := fun i => if h : i.val < n₁ then π'.fwd ⟨i.val, h⟩ else none
      bwd := fun v => match π'.bwd v with | some u => some (Fin.castAdd k u) | none => none
      fwd_bwd := by
        intro i v; constructor
        · intro hf
          by_cases hi : i.val < n₁
          · simp only [hi, ↓reduceDIte] at hf
            have hb := (π'.fwd_bwd ⟨i.val, hi⟩ v).mp hf
            simp only [hb, Option.some.injEq]
            ext; rfl
          · simp [hi] at hf
        · intro hb
          cases hbw : π'.bwd v with
          | none => simp [hbw] at hb
          | some u =>
            simp only [hbw, Option.some.injEq] at hb
            subst hb
            have hf := (π'.fwd_bwd u v).mpr hbw
            simp [u.isLt, hf]
      label_pres := by
        intro i v hf
        by_cases hi : i.val < n₁
        · simp only [hi, ↓reduceDIte] at hf
          simpa [addIsolated, hi] using π'.label_pres ⟨i.val, hi⟩ v hf
        · simp [hi] at hf
    }
    have hov : twoOverlap (addIsolated G₁ isoLabels) G₂ π = twoOverlap G₁ G₂ π' := by
      unfold twoOverlap
      rw [sumFin_add_split]
      apply add_eq_left_of_zero
      · apply sumFin_congr; intro u₁
        rw [sumFin_add_split]
        apply add_eq_left_of_zero
        · apply sumFin_congr; intro u₂
          simp only [π, addIsolated, Fin.val_castAdd, u₁.isLt, u₂.isLt, ↓reduceDIte, Fin.eta]
        · rw [← sumFin_zero k]; apply sumFin_congr; intro j
          simp [π, not_add_lt_left]
      · rw [← sumFin_zero k]; apply sumFin_congr; intro j
        rw [← sumFin_zero (n₁ + k)]; apply sumFin_congr; intro u₂
        simp [π, not_add_lt_left]
    have hd1 := twoCost_overlap_duality (addIsolated G₁ isoLabels) G₂ π
    have hd2 := twoCost_overlap_duality G₁ G₂ π'
    have hW := twoW_addIsolated G₁ isoLabels
    have hle := mcesDist_le (addIsolated G₁ isoLabels) G₂ π
    omega
  omega

/-! ## 3. Exact Label-Disjoint Component Factorization -/

/-- Disjoint union `A ⊔ B` of two molecular graphs (block-diagonal weight matrix). -/
def disjointUnion {nA nB : Nat} (A : MolGraph nA) (B : MolGraph nB) : MolGraph (nA + nB) where
  label := fun i =>
    if h : i.val < nA then A.label ⟨i.val, h⟩
    else B.label ⟨i.val - nA, by omega⟩
  w := fun u v =>
    if hu : u.val < nA then
      if hv : v.val < nA then A.w ⟨u.val, hu⟩ ⟨v.val, hv⟩ else 0
    else
      if hv : v.val < nA then 0 else B.w ⟨u.val - nA, by omega⟩ ⟨v.val - nA, by omega⟩
  symm := by
    intro u v
    by_cases hu : u.val < nA <;> by_cases hv : v.val < nA
    · simp [hu, hv, A.symm]
    · simp [hu, hv]
    · simp [hu, hv]
    · simp only [hu, hv, ↓reduceDIte]; exact B.symm _ _
  loopless := by
    intro u
    by_cases hu : u.val < nA <;> simp [hu, A.loopless, B.loopless]

theorem twoW_disjointUnion {nA nB : Nat} (A : MolGraph nA) (B : MolGraph nB) :
    twoW (disjointUnion A B) = twoW A + twoW B := by
  unfold twoW wdeg disjointUnion; dsimp only
  rw [sumFin_add_split]
  congr 1
  · apply sumFin_congr; intro u
    rw [sumFin_add_split]
    have hzr : sumFin nB (fun j =>
        if hu : (Fin.castAdd nB u).val < nA then
          if hv : (Fin.natAdd nA j).val < nA then
            A.w ⟨(Fin.castAdd nB u).val, hu⟩ ⟨(Fin.natAdd nA j).val, hv⟩
          else 0
        else
          if hv : (Fin.natAdd nA j).val < nA then 0
          else B.w ⟨(Fin.castAdd nB u).val - nA, by omega⟩ ⟨(Fin.natAdd nA j).val - nA, by omega⟩) = 0 := by
      rw [← sumFin_zero nB]; apply sumFin_congr; intro j
      simp [u.isLt, not_add_lt_left]
    rw [hzr, Nat.add_zero]
    apply sumFin_congr; intro v
    simp only [Fin.val_castAdd, u.isLt, v.isLt, ↓reduceDIte, Fin.eta]
  · apply sumFin_congr; intro u
    rw [sumFin_add_split]
    have hzl : sumFin nA (fun i =>
        if hu : (Fin.natAdd nA u).val < nA then
          if hv : (Fin.castAdd nB i).val < nA then
            A.w ⟨(Fin.natAdd nA u).val, hu⟩ ⟨(Fin.castAdd nB i).val, hv⟩
          else 0
        else
          if hv : (Fin.castAdd nB i).val < nA then 0
          else B.w ⟨(Fin.natAdd nA u).val - nA, by omega⟩ ⟨(Fin.castAdd nB i).val - nA, by omega⟩) = 0 := by
      rw [← sumFin_zero nA]; apply sumFin_congr; intro i
      simp [not_add_lt_left, i.isLt]
    rw [hzl, Nat.zero_add]
    apply sumFin_congr; intro v
    simp only [not_natAdd_lt u, not_natAdd_lt v, ↓reduceDIte, natAdd_sub_eq u, natAdd_sub_eq v]

/-- Stitch two partial bijections on block graphs `G₁` and `G₂` whose vertex sets
    split into `Fin (nA₁ + nB₁)` and `Fin (nA₂ + nB₂)`. -/
def stitchPartialBij {nA₁ nB₁ nA₂ nB₂ : Nat}
    {A₁ : MolGraph nA₁} {B₁ : MolGraph nB₁}
    {A₂ : MolGraph nA₂} {B₂ : MolGraph nB₂}
    {G₁ : MolGraph (nA₁ + nB₁)} {G₂ : MolGraph (nA₂ + nB₂)}
    (hL₁A : ∀ u : Fin nA₁, G₁.label (Fin.castAdd nB₁ u) = A₁.label u)
    (hL₁B : ∀ u : Fin nB₁, G₁.label (Fin.natAdd nA₁ u) = B₁.label u)
    (hL₂A : ∀ v : Fin nA₂, G₂.label (Fin.castAdd nB₂ v) = A₂.label v)
    (hL₂B : ∀ v : Fin nB₂, G₂.label (Fin.natAdd nA₂ v) = B₂.label v)
    (πA : PartialBij A₁ A₂) (πB : PartialBij B₁ B₂) : PartialBij G₁ G₂ where
  fwd := fun i =>
    if h : i.val < nA₁ then
      match πA.fwd ⟨i.val, h⟩ with | some v => some (Fin.castAdd nB₂ v) | none => none
    else
      match πB.fwd ⟨i.val - nA₁, by omega⟩ with | some v => some (Fin.natAdd nA₂ v) | none => none
  bwd := fun j =>
    if h : j.val < nA₂ then
      match πA.bwd ⟨j.val, h⟩ with | some u => some (Fin.castAdd nB₁ u) | none => none
    else
      match πB.bwd ⟨j.val - nA₂, by omega⟩ with | some u => some (Fin.natAdd nA₁ u) | none => none
  fwd_bwd := by
    intro i j; constructor
    · intro hf
      by_cases hi : i.val < nA₁
      · simp only [hi, ↓reduceDIte] at hf
        cases hfa : πA.fwd ⟨i.val, hi⟩ with
        | none => simp [hfa] at hf
        | some v =>
          simp only [hfa, Option.some.injEq] at hf
          subst hf
          have hb := (πA.fwd_bwd ⟨i.val, hi⟩ v).mp hfa
          simp only [Fin.val_castAdd, v.isLt, ↓reduceDIte, Fin.eta, hb, Option.some.injEq]
          ext; rfl
      · simp only [hi, ↓reduceDIte] at hf
        cases hfb : πB.fwd ⟨i.val - nA₁, by omega⟩ with
        | none => simp [hfb] at hf
        | some v =>
          simp only [hfb, Option.some.injEq] at hf
          subst hf
          have hb := (πB.fwd_bwd ⟨i.val - nA₁, by omega⟩ v).mp hfb
          simp only [not_natAdd_lt v, ↓reduceDIte, natAdd_sub_eq v, hb, Option.some.injEq]
          ext; simp [Fin.natAdd]; omega
    · intro hb
      by_cases hj : j.val < nA₂
      · simp only [hj, ↓reduceDIte] at hb
        cases hba : πA.bwd ⟨j.val, hj⟩ with
        | none => simp [hba] at hb
        | some u =>
          simp only [hba, Option.some.injEq] at hb
          subst hb
          have hf := (πA.fwd_bwd u ⟨j.val, hj⟩).mpr hba
          simp only [Fin.val_castAdd, u.isLt, ↓reduceDIte, Fin.eta, hf, Option.some.injEq]
          ext; rfl
      · simp only [hj, ↓reduceDIte] at hb
        cases hbb : πB.bwd ⟨j.val - nA₂, by omega⟩ with
        | none => simp [hbb] at hb
        | some u =>
          simp only [hbb, Option.some.injEq] at hb
          subst hb
          have hf := (πB.fwd_bwd u ⟨j.val - nA₂, by omega⟩).mpr hbb
          simp only [not_natAdd_lt u, ↓reduceDIte, natAdd_sub_eq u, hf, Option.some.injEq]
          ext; simp [Fin.natAdd]; omega
  label_pres := by
    intro i j hf
    by_cases hi : i.val < nA₁
    · simp only [hi, ↓reduceDIte] at hf
      cases hfa : πA.fwd ⟨i.val, hi⟩ with
      | none => simp [hfa] at hf
      | some v =>
        simp only [hfa, Option.some.injEq] at hf
        subst hf
        have hi_eq : i = Fin.castAdd nB₁ ⟨i.val, hi⟩ := by ext; rfl
        rw [hi_eq, hL₁A, hL₂A]
        exact πA.label_pres _ _ hfa
    · simp only [hi, ↓reduceDIte] at hf
      cases hfb : πB.fwd ⟨i.val - nA₁, by omega⟩ with
      | none => simp [hfb] at hf
      | some v =>
        simp only [hfb, Option.some.injEq] at hf
        subst hf
        have hi_eq : i = Fin.natAdd nA₁ ⟨i.val - nA₁, by omega⟩ := by ext; simp [Fin.natAdd]; omega
        rw [hi_eq, hL₁B, hL₂B]
        exact πB.label_pres _ _ hfb

/-- Headline Theorem: Exact Label-Disjoint Component Factorization
    (direct MCES analogue of `tautomer-pub` Theorem 1).
    When cross-component atom label palettes are disjoint, `mcesDist` factorizes
    strictly additively across components, reducing joint search from multiplicative
    to additive complexity with zero error. -/
theorem label_disjoint_factorization {nA₁ nB₁ nA₂ nB₂ : Nat}
    (A₁ : MolGraph nA₁) (B₁ : MolGraph nB₁)
    (A₂ : MolGraph nA₂) (B₂ : MolGraph nB₂)
    (hAB : ∀ u : Fin nA₁, ∀ v : Fin nB₂, A₁.label u ≠ B₂.label v)
    (hBA : ∀ u : Fin nB₁, ∀ v : Fin nA₂, B₁.label u ≠ A₂.label v) :
    mcesDist (disjointUnion A₁ B₁) (disjointUnion A₂ B₂) =
    mcesDist A₁ A₂ + mcesDist B₁ B₂ := by
  have h1 : mcesDist (disjointUnion A₁ B₁) (disjointUnion A₂ B₂) ≤
            mcesDist A₁ A₂ + mcesDist B₁ B₂ := by
    obtain ⟨πA, hπA⟩ := mcesDist_attained A₁ A₂
    obtain ⟨πB, hπB⟩ := mcesDist_attained B₁ B₂
    let π := stitchPartialBij
      (G₁ := disjointUnion A₁ B₁) (G₂ := disjointUnion A₂ B₂)
      (fun u => by simp [disjointUnion, u.isLt])
      (fun u => by simp only [disjointUnion, not_natAdd_lt u, ↓reduceDIte, natAdd_sub_eq u])
      (fun v => by simp [disjointUnion, v.isLt])
      (fun v => by simp only [disjointUnion, not_natAdd_lt v, ↓reduceDIte, natAdd_sub_eq v])
      πA πB
    have hov : twoOverlap (disjointUnion A₁ B₁) (disjointUnion A₂ B₂) π =
               twoOverlap A₁ A₂ πA + twoOverlap B₁ B₂ πB := by
      unfold twoOverlap
      rw [sumFin_add_split]
      congr 1
      · apply sumFin_congr; intro u₁
        rw [sumFin_add_split]
        apply add_eq_left_of_zero
        · apply sumFin_congr; intro u₂
          simp only [π, stitchPartialBij, Fin.val_castAdd, u₁.isLt, u₂.isLt, ↓reduceDIte, Fin.eta]
          cases πA.fwd u₁ with
          | none => rfl
          | some v₁ =>
            cases πA.fwd u₂ with
            | none => rfl
            | some v₂ => simp [disjointUnion, u₁.isLt, u₂.isLt, v₁.isLt, v₂.isLt]
        · rw [← sumFin_zero nB₁]; apply sumFin_congr; intro j
          cases π.fwd (Fin.castAdd nB₁ u₁) <;> cases π.fwd (Fin.natAdd nA₁ j) <;>
            simp [disjointUnion, u₁.isLt, not_add_lt_left]
      · apply sumFin_congr; intro u₁
        rw [sumFin_add_split]
        apply add_eq_right_of_zero
        · rw [← sumFin_zero nA₁]; apply sumFin_congr; intro i
          cases π.fwd (Fin.natAdd nA₁ u₁) <;> cases π.fwd (Fin.castAdd nB₁ i) <;>
            simp [disjointUnion, not_add_lt_left, i.isLt]
        · apply sumFin_congr; intro u₂
          simp only [π, stitchPartialBij, not_natAdd_lt u₁, not_natAdd_lt u₂, ↓reduceDIte,
            natAdd_sub_eq u₁, natAdd_sub_eq u₂]
          cases πB.fwd u₁ with
          | none => rfl
          | some v₁ =>
            cases πB.fwd u₂ with
            | none => rfl
            | some v₂ =>
              simp only [disjointUnion, not_natAdd_lt u₁, not_natAdd_lt u₂,
                not_natAdd_lt v₁, not_natAdd_lt v₂, ↓reduceDIte,
                natAdd_sub_eq u₁, natAdd_sub_eq u₂, natAdd_sub_eq v₁, natAdd_sub_eq v₂]
    have hd := twoCost_overlap_duality (disjointUnion A₁ B₁) (disjointUnion A₂ B₂) π
    have hdA := twoCost_overlap_duality A₁ A₂ πA
    have hdB := twoCost_overlap_duality B₁ B₂ πB
    have hW1 := twoW_disjointUnion A₁ B₁
    have hW2 := twoW_disjointUnion A₂ B₂
    have hle := mcesDist_le (disjointUnion A₁ B₁) (disjointUnion A₂ B₂) π
    omega
  have h2 : mcesDist A₁ A₂ + mcesDist B₁ B₂ ≤
            mcesDist (disjointUnion A₁ B₁) (disjointUnion A₂ B₂) := by
    obtain ⟨π, hπ⟩ := mcesDist_attained (disjointUnion A₁ B₁) (disjointUnion A₂ B₂)
    have hA_in : ∀ (u : Fin nA₁) (j : Fin (nA₂ + nB₂)),
        π.fwd (Fin.castAdd nB₁ u) = some j → j.val < nA₂ := by
      intro u j hf
      rcases Nat.lt_or_ge j.val nA₂ with hlt | hge
      · exact hlt
      · have hnot : ¬ (j.val < nA₂) := Nat.not_lt.mpr hge
        have hl := π.label_pres (Fin.castAdd nB₁ u) j hf
        simp only [disjointUnion, Fin.val_castAdd, u.isLt, ↓reduceDIte, Fin.eta, hnot] at hl
        exact False.elim (hAB u ⟨j.val - nA₂, by omega⟩ hl)
    have hB_in : ∀ (u : Fin nB₁) (j : Fin (nA₂ + nB₂)),
        π.fwd (Fin.natAdd nA₁ u) = some j → ¬ (j.val < nA₂) := by
      intro u j hf hj
      have hl := π.label_pres (Fin.natAdd nA₁ u) j hf
      simp only [disjointUnion, not_natAdd_lt u, ↓reduceDIte, natAdd_sub_eq u, hj] at hl
      exact hBA u ⟨j.val, hj⟩ hl
    let πA : PartialBij A₁ A₂ := {
      fwd := fun u => match π.fwd (Fin.castAdd nB₁ u) with
        | some j => if hj : j.val < nA₂ then some ⟨j.val, hj⟩ else none
        | none => none
      bwd := fun v => match π.bwd (Fin.castAdd nB₂ v) with
        | some i => if hi : i.val < nA₁ then some ⟨i.val, hi⟩ else none
        | none => none
      fwd_bwd := by
        intro u v; constructor
        · intro hf
          cases h1 : π.fwd (Fin.castAdd nB₁ u) with
          | none => simp [h1] at hf
          | some j =>
            have hjlt := hA_in u j h1
            simp only [h1, hjlt, ↓reduceDIte, Option.some.injEq] at hf
            have hj : j = Fin.castAdd nB₂ v := Fin.ext (by simpa using congrArg Fin.val hf)
            subst hj
            have hb := (π.fwd_bwd (Fin.castAdd nB₁ u) (Fin.castAdd nB₂ v)).mp h1
            simp [hb, u.isLt]
        · intro hb
          cases h1 : π.bwd (Fin.castAdd nB₂ v) with
          | none => simp [h1] at hb
          | some i =>
            simp only [h1] at hb
            by_cases hi : i.val < nA₁
            · simp only [hi, ↓reduceDIte, Option.some.injEq] at hb
              have hiu : i = Fin.castAdd nB₁ u := Fin.ext (by simpa using congrArg Fin.val hb)
              subst hiu
              have hf := (π.fwd_bwd (Fin.castAdd nB₁ u) (Fin.castAdd nB₂ v)).mpr h1
              simp [hf, v.isLt]
            · simp [hi] at hb
      label_pres := by
        intro u v hf
        cases h1 : π.fwd (Fin.castAdd nB₁ u) with
        | none => simp [h1] at hf
        | some j =>
          have hjlt := hA_in u j h1
          simp only [h1, hjlt, ↓reduceDIte, Option.some.injEq] at hf
          have hj : j = Fin.castAdd nB₂ v := Fin.ext (by simpa using congrArg Fin.val hf)
          subst hj
          have hl := π.label_pres (Fin.castAdd nB₁ u) (Fin.castAdd nB₂ v) h1
          simpa [disjointUnion, u.isLt, v.isLt] using hl
    }
    let πB : PartialBij B₁ B₂ := {
      fwd := fun u => match π.fwd (Fin.natAdd nA₁ u) with
        | some j => if _ : j.val < nA₂ then none else some ⟨j.val - nA₂, by omega⟩
        | none => none
      bwd := fun v => match π.bwd (Fin.natAdd nA₂ v) with
        | some i => if _ : i.val < nA₁ then none else some ⟨i.val - nA₁, by omega⟩
        | none => none
      fwd_bwd := by
        intro u v; constructor
        · intro hf
          cases h1 : π.fwd (Fin.natAdd nA₁ u) with
          | none => simp [h1] at hf
          | some j =>
            have hge := hB_in u j h1
            simp only [h1, hge, ↓reduceDIte, Option.some.injEq] at hf
            have hj : j = Fin.natAdd nA₂ v := by
              ext; simp [Fin.natAdd]; have := congrArg Fin.val hf; dsimp at this; omega
            subst hj
            have hb := (π.fwd_bwd (Fin.natAdd nA₁ u) (Fin.natAdd nA₂ v)).mp h1
            simp only [hb, not_natAdd_lt u, ↓reduceDIte, natAdd_sub_eq u]
        · intro hb
          cases h1 : π.bwd (Fin.natAdd nA₂ v) with
          | none => simp [h1] at hb
          | some i =>
            simp only [h1] at hb
            by_cases hi : i.val < nA₁
            · simp [hi] at hb
            · simp only [hi, ↓reduceDIte, Option.some.injEq] at hb
              have hiu : i = Fin.natAdd nA₁ u := by
                ext; simp [Fin.natAdd]; have := congrArg Fin.val hb; dsimp at this; omega
              subst hiu
              have hf := (π.fwd_bwd (Fin.natAdd nA₁ u) (Fin.natAdd nA₂ v)).mpr h1
              simp only [hf, not_natAdd_lt v, ↓reduceDIte, natAdd_sub_eq v]
      label_pres := by
        intro u v hf
        cases h1 : π.fwd (Fin.natAdd nA₁ u) with
        | none => simp [h1] at hf
        | some j =>
          have hge := hB_in u j h1
          simp only [h1, hge, ↓reduceDIte, Option.some.injEq] at hf
          have hj : j = Fin.natAdd nA₂ v := by
            ext; simp [Fin.natAdd]; have := congrArg Fin.val hf; dsimp at this; omega
          subst hj
          have hl := π.label_pres (Fin.natAdd nA₁ u) (Fin.natAdd nA₂ v) h1
          simp only [disjointUnion, not_natAdd_lt u, not_natAdd_lt v, ↓reduceDIte,
            natAdd_sub_eq u, natAdd_sub_eq v] at hl
          exact hl
    }
    have hov : twoOverlap (disjointUnion A₁ B₁) (disjointUnion A₂ B₂) π =
               twoOverlap A₁ A₂ πA + twoOverlap B₁ B₂ πB := by
      unfold twoOverlap
      rw [sumFin_add_split]
      congr 1
      · apply sumFin_congr; intro u₁
        rw [sumFin_add_split]
        apply add_eq_left_of_zero
        · apply sumFin_congr; intro u₂
          dsimp only [πA]
          cases h1 : π.fwd (Fin.castAdd nB₁ u₁) with
          | none => simp
          | some j₁ =>
            cases h2 : π.fwd (Fin.castAdd nB₁ u₂) with
            | none => simp
            | some j₂ =>
              have hj₁ := hA_in u₁ j₁ h1
              have hj₂ := hA_in u₂ j₂ h2
              simp [disjointUnion, u₁.isLt, u₂.isLt, hj₁, hj₂]
        · rw [← sumFin_zero nB₁]; apply sumFin_congr; intro j
          cases π.fwd (Fin.castAdd nB₁ u₁) <;> cases π.fwd (Fin.natAdd nA₁ j) <;>
            simp [disjointUnion, u₁.isLt, not_add_lt_left]
      · apply sumFin_congr; intro u₁
        rw [sumFin_add_split]
        apply add_eq_right_of_zero
        · rw [← sumFin_zero nA₁]; apply sumFin_congr; intro i
          cases π.fwd (Fin.natAdd nA₁ u₁) <;> cases π.fwd (Fin.castAdd nB₁ i) <;>
            simp [disjointUnion, not_add_lt_left, i.isLt]
        · apply sumFin_congr; intro u₂
          dsimp only [πB]
          cases h1 : π.fwd (Fin.natAdd nA₁ u₁) with
          | none => simp
          | some j₁ =>
            cases h2 : π.fwd (Fin.natAdd nA₁ u₂) with
            | none => simp
            | some j₂ =>
              have hj₁ := hB_in u₁ j₁ h1
              have hj₂ := hB_in u₂ j₂ h2
              simp only [disjointUnion, not_natAdd_lt u₁, not_natAdd_lt u₂, hj₁, hj₂,
                ↓reduceDIte, natAdd_sub_eq u₁, natAdd_sub_eq u₂]
    have hd := twoCost_overlap_duality (disjointUnion A₁ B₁) (disjointUnion A₂ B₂) π
    have hdA := twoCost_overlap_duality A₁ A₂ πA
    have hdB := twoCost_overlap_duality B₁ B₂ πB
    have hW1 := twoW_disjointUnion A₁ B₁
    have hW2 := twoW_disjointUnion A₂ B₂
    have hleA := mcesDist_le A₁ A₂ πA
    have hleB := mcesDist_le B₁ B₂ πB
    omega
  omega

/-! ## 4. Exact Edge-Cut Lipschitz Stability Sandwich -/

theorem min_sub_le {a a' b b' : Nat} (ha : a' ≤ a) (hb : b' ≤ b) :
    min a' b' ≤ min a b ∧ min a b ≤ min a' b' + (a - a') + (b - b') := by
  omega

/-- Headline Theorem: Exact Edge-Cut Lipschitz Stability Sandwich.
    Deleting or reducing any cut-set of edges `B₁ ⊆ E₁`, `B₂ ⊆ E₂` with total doubled weight
    `Δ = (twoW G₁ - twoW G₁') + (twoW G₂ - twoW G₂')` perturbs `mcesDist` by at most `Δ`
    in either direction. In particular, as `Δ → 0` (cut refinement), `mcesDist(G₁', G₂') → mcesDist(G₁, G₂)`. -/
theorem edge_cut_lipschitz_sandwich {n₁ n₂ : Nat}
    (G₁ G₁' : MolGraph n₁) (G₂ G₂' : MolGraph n₂)
    (hL1 : G₁.label = G₁'.label) (hL2 : G₂.label = G₂'.label)
    (hW1 : ∀ u v, G₁'.w u v ≤ G₁.w u v)
    (hW2 : ∀ u v, G₂'.w u v ≤ G₂.w u v) :
    let Δ := (twoW G₁ - twoW G₁') + (twoW G₂ - twoW G₂')
    mcesDist G₁' G₂' ≤ mcesDist G₁ G₂ + Δ ∧
    mcesDist G₁ G₂ ≤ mcesDist G₁' G₂' + Δ := by
  intro Δ
  have htwoW1 : twoW G₁' ≤ twoW G₁ :=
    sumFin_le (fun u => sumFin_le (fun v => hW1 u v))
  have htwoW2 : twoW G₂' ≤ twoW G₂ :=
    sumFin_le (fun u => sumFin_le (fun v => hW2 u v))
  have hpointwise : ∀ (π : PartialBij G₁ G₂),
      twoCost G₁' G₂' (π.relabelSame hL1 hL2) ≤ twoCost G₁ G₂ π + Δ ∧
      twoCost G₁ G₂ π ≤ twoCost G₁' G₂' (π.relabelSame hL1 hL2) + Δ := by
    intro π
    let π' := π.relabelSame hL1 hL2
    have hov_le : twoOverlap G₁' G₂' π' ≤ twoOverlap G₁ G₂ π := by
      unfold twoOverlap
      apply sumFin_le; intro u₁; apply sumFin_le; intro u₂
      dsimp only [π', PartialBij.relabelSame]
      cases π.fwd u₁ with
      | none => exact Nat.le_refl 0
      | some v₁ =>
        cases π.fwd u₂ with
        | none => exact Nat.le_refl 0
        | some v₂ => exact (min_sub_le (hW1 u₁ u₂) (hW2 v₁ v₂)).1
    have hov_diff : twoOverlap G₁ G₂ π ≤ twoOverlap G₁' G₂' π' + Δ := by
      let sub1 := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with
        | some _, some _ => G₁.w u₁ u₂ - G₁'.w u₁ u₂
        | _, _ => 0))
      let sub2 := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with
        | some v₁, some v₂ => G₂.w v₁ v₂ - G₂'.w v₁ v₂
        | _, _ => 0))
      have hsub1 : sub1 ≤ twoW G₁ - twoW G₁' := by
        have h1 : sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ => G₁.w u₁ u₂ - G₁'.w u₁ u₂)) +
                  twoW G₁' = twoW G₁ := by
          unfold twoW wdeg
          rw [← sumFin_add]; apply sumFin_congr; intro u₁
          rw [← sumFin_add]; apply sumFin_congr; intro u₂
          have := hW1 u₁ u₂; omega
        have h2 : sub1 ≤
          sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ => G₁.w u₁ u₂ - G₁'.w u₁ u₂)) := by
          apply sumFin_le; intro u₁; apply sumFin_le; intro u₂
          cases π.fwd u₁ <;> cases π.fwd u₂ <;> simp
        omega
      have hsub2 : sub2 ≤ twoW G₂ - twoW G₂' := by
        have hch : sub2 = sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
            match π.bwd v₁, π.bwd v₂ with
            | some _, some _ => G₂.w v₁ v₂ - G₂'.w v₁ v₂
            | _, _ => 0)) :=
          sumFin_pbij_pair π.fwd π.bwd π.fwd_bwd (fun _ _ v₁ v₂ => G₂.w v₁ v₂ - G₂'.w v₁ v₂)
        have h1 : sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ => G₂.w v₁ v₂ - G₂'.w v₁ v₂)) +
                  twoW G₂' = twoW G₂ := by
          unfold twoW wdeg
          rw [← sumFin_add]; apply sumFin_congr; intro v₁
          rw [← sumFin_add]; apply sumFin_congr; intro v₂
          have := hW2 v₁ v₂; omega
        have h2 : sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
            match π.bwd v₁, π.bwd v₂ with
            | some _, some _ => G₂.w v₁ v₂ - G₂'.w v₁ v₂
            | _, _ => 0)) ≤
          sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ => G₂.w v₁ v₂ - G₂'.w v₁ v₂)) := by
          apply sumFin_le; intro v₁; apply sumFin_le; intro v₂
          cases π.bwd v₁ <;> cases π.bwd v₂ <;> simp
        omega
      have hstep : twoOverlap G₁ G₂ π ≤ twoOverlap G₁' G₂' π' + sub1 + sub2 := by
        unfold twoOverlap; dsimp only [π', PartialBij.relabelSame, sub1, sub2]
        rw [← sumFin_add, ← sumFin_add]
        apply sumFin_le; intro u₁
        rw [← sumFin_add, ← sumFin_add]
        apply sumFin_le; intro u₂
        cases π.fwd u₁ with
        | none => simp
        | some v₁ =>
          cases π.fwd u₂ with
          | none => simp
          | some v₂ => exact (min_sub_le (hW1 u₁ u₂) (hW2 v₁ v₂)).2
      omega
    have hd1 := twoCost_overlap_duality G₁ G₂ π
    have hd2 := twoCost_overlap_duality G₁' G₂' π'
    dsimp only [Δ, π'] at *
    omega
  constructor
  · obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
    have hle := mcesDist_le G₁' G₂' (π.relabelSame hL1 hL2)
    have hp := (hpointwise π).1
    omega
  · obtain ⟨π', hπ'⟩ := mcesDist_attained G₁' G₂'
    let π : PartialBij G₁ G₂ := π'.relabelSame hL1.symm hL2.symm
    have hsame : π.relabelSame hL1 hL2 = π' := by cases π'; rfl
    have hle := mcesDist_le G₁ G₂ π
    have hp := (hpointwise π).2
    rw [hsame, hπ'] at hp
    omega

/-! ## 5. Fragment-Stitching Upper Bound with Cross-Edge Recovery -/

/-- Exact doubled weight of cross-block bridge edges in `G : MolGraph (nA + nB)`. -/
def crossCutWeight {nA nB : Nat} (G : MolGraph (nA + nB)) : Nat :=
  sumFin nA (fun u => sumFin nB (fun v => G.w (Fin.castAdd nB u) (Fin.natAdd nA v))) +
  sumFin nB (fun u => sumFin nA (fun v => G.w (Fin.natAdd nA u) (Fin.castAdd nB v)))

/-- Exact cross-block overlap recovered when stitching `πA` and `πB`. -/
def crossStitchOverlap {nA₁ nB₁ nA₂ nB₂ : Nat}
    (G₁ : MolGraph (nA₁ + nB₁)) (G₂ : MolGraph (nA₂ + nB₂))
    {A₁ : MolGraph nA₁} {B₁ : MolGraph nB₁}
    {A₂ : MolGraph nA₂} {B₂ : MolGraph nB₂}
    (πA : PartialBij A₁ A₂) (πB : PartialBij B₁ B₂) : Nat :=
  sumFin nA₁ (fun u => sumFin nB₁ (fun v =>
    match πA.fwd u, πB.fwd v with
    | some u', some v' =>
      min (G₁.w (Fin.castAdd nB₁ u) (Fin.natAdd nA₁ v))
          (G₂.w (Fin.castAdd nB₂ u') (Fin.natAdd nA₂ v'))
    | _, _ => 0)) +
  sumFin nB₁ (fun u => sumFin nA₁ (fun v =>
    match πB.fwd u, πA.fwd v with
    | some u', some v' =>
      min (G₁.w (Fin.natAdd nA₁ u) (Fin.castAdd nB₁ v))
          (G₂.w (Fin.natAdd nA₂ u') (Fin.castAdd nB₂ v'))
    | _, _ => 0))

/-- Headline Theorem: Exact Fragment-Stitching Upper Bound with Cross-Cut Recovery.
    Stitching fragment bijections `πA`, `πB` on vertex-disjoint molecular blocks yields
    a valid global partial bijection whose exact MCES cost equals the fragment sum plus
    bridge cut weights minus twice the recovered cross-bridge overlap. -/
theorem fragment_stitching_upper_bound {nA₁ nB₁ nA₂ nB₂ : Nat}
    (A₁ : MolGraph nA₁) (B₁ : MolGraph nB₁)
    (A₂ : MolGraph nA₂) (B₂ : MolGraph nB₂)
    (G₁ : MolGraph (nA₁ + nB₁)) (G₂ : MolGraph (nA₂ + nB₂))
    (hL₁A : ∀ u, G₁.label (Fin.castAdd nB₁ u) = A₁.label u)
    (hL₁B : ∀ u, G₁.label (Fin.natAdd nA₁ u) = B₁.label u)
    (hL₂A : ∀ v, G₂.label (Fin.castAdd nB₂ v) = A₂.label v)
    (hL₂B : ∀ v, G₂.label (Fin.natAdd nA₂ v) = B₂.label v)
    (hW₁A : ∀ u₁ u₂, G₁.w (Fin.castAdd nB₁ u₁) (Fin.castAdd nB₁ u₂) = A₁.w u₁ u₂)
    (hW₁B : ∀ u₁ u₂, G₁.w (Fin.natAdd nA₁ u₁) (Fin.natAdd nA₁ u₂) = B₁.w u₁ u₂)
    (hW₂A : ∀ v₁ v₂, G₂.w (Fin.castAdd nB₂ v₁) (Fin.castAdd nB₂ v₂) = A₂.w v₁ v₂)
    (hW₂B : ∀ v₁ v₂, G₂.w (Fin.natAdd nA₂ v₁) (Fin.natAdd nA₂ v₂) = B₂.w v₁ v₂)
    (πA : PartialBij A₁ A₂) (πB : PartialBij B₁ B₂) :
    let π := stitchPartialBij hL₁A hL₁B hL₂A hL₂B πA πB
    mcesDist G₁ G₂ ≤ twoCost G₁ G₂ π ∧
    twoCost G₁ G₂ π + 2 * crossStitchOverlap G₁ G₂ πA πB =
      twoCost A₁ A₂ πA + twoCost B₁ B₂ πB + crossCutWeight G₁ + crossCutWeight G₂ := by
  intro π
  constructor
  · exact mcesDist_le G₁ G₂ π
  · have hW1 : twoW G₁ = twoW A₁ + twoW B₁ + crossCutWeight G₁ := by
      unfold twoW wdeg crossCutWeight
      rw [sumFin_add_split]
      have hA : sumFin nA₁ (fun u => sumFin (nA₁ + nB₁) (fun v => G₁.w (Fin.castAdd nB₁ u) v)) =
          sumFin nA₁ (fun u => sumFin nA₁ (fun v => A₁.w u v)) +
          sumFin nA₁ (fun u => sumFin nB₁ (fun v => G₁.w (Fin.castAdd nB₁ u) (Fin.natAdd nA₁ v))) := by
        rw [← sumFin_add]; apply sumFin_congr; intro u
        rw [sumFin_add_split]; congr 1
        apply sumFin_congr; intro v; exact hW₁A u v
      have hB : sumFin nB₁ (fun u => sumFin (nA₁ + nB₁) (fun v => G₁.w (Fin.natAdd nA₁ u) v)) =
          sumFin nB₁ (fun u => sumFin nA₁ (fun v => G₁.w (Fin.natAdd nA₁ u) (Fin.castAdd nB₁ v))) +
          sumFin nB₁ (fun u => sumFin nB₁ (fun v => B₁.w u v)) := by
        rw [← sumFin_add]; apply sumFin_congr; intro u
        rw [sumFin_add_split]; congr 1
        apply sumFin_congr; intro v; exact hW₁B u v
      rw [hA, hB]; omega
    have hW2 : twoW G₂ = twoW A₂ + twoW B₂ + crossCutWeight G₂ := by
      unfold twoW wdeg crossCutWeight
      rw [sumFin_add_split]
      have hA : sumFin nA₂ (fun u => sumFin (nA₂ + nB₂) (fun v => G₂.w (Fin.castAdd nB₂ u) v)) =
          sumFin nA₂ (fun u => sumFin nA₂ (fun v => A₂.w u v)) +
          sumFin nA₂ (fun u => sumFin nB₂ (fun v => G₂.w (Fin.castAdd nB₂ u) (Fin.natAdd nA₂ v))) := by
        rw [← sumFin_add]; apply sumFin_congr; intro u
        rw [sumFin_add_split]; congr 1
        apply sumFin_congr; intro v; exact hW₂A u v
      have hB : sumFin nB₂ (fun u => sumFin (nA₂ + nB₂) (fun v => G₂.w (Fin.natAdd nA₂ u) v)) =
          sumFin nB₂ (fun u => sumFin nA₂ (fun v => G₂.w (Fin.natAdd nA₂ u) (Fin.castAdd nB₂ v))) +
          sumFin nB₂ (fun u => sumFin nB₂ (fun v => B₂.w u v)) := by
        rw [← sumFin_add]; apply sumFin_congr; intro u
        rw [sumFin_add_split]; congr 1
        apply sumFin_congr; intro v; exact hW₂B u v
      rw [hA, hB]; omega
    have hov : twoOverlap G₁ G₂ π =
        twoOverlap A₁ A₂ πA + twoOverlap B₁ B₂ πB + crossStitchOverlap G₁ G₂ πA πB := by
      let cAB := sumFin nA₁ (fun u₁ => sumFin nB₁ (fun u₂ =>
        match πA.fwd u₁, πB.fwd u₂ with
        | some v₁, some v₂ =>
          min (G₁.w (Fin.castAdd nB₁ u₁) (Fin.natAdd nA₁ u₂))
              (G₂.w (Fin.castAdd nB₂ v₁) (Fin.natAdd nA₂ v₂))
        | _, _ => 0))
      let cBA := sumFin nB₁ (fun u₁ => sumFin nA₁ (fun u₂ =>
        match πB.fwd u₁, πA.fwd u₂ with
        | some v₁, some v₂ =>
          min (G₁.w (Fin.natAdd nA₁ u₁) (Fin.castAdd nB₁ u₂))
              (G₂.w (Fin.natAdd nA₂ v₁) (Fin.castAdd nB₂ v₂))
        | _, _ => 0))
      have hc : crossStitchOverlap G₁ G₂ πA πB = cAB + cBA := rfl
      have hA : sumFin nA₁ (fun u₁ => sumFin (nA₁ + nB₁) (fun u₂ =>
          match π.fwd (Fin.castAdd nB₁ u₁), π.fwd u₂ with
          | some v₁, some v₂ => min (G₁.w (Fin.castAdd nB₁ u₁) u₂) (G₂.w v₁ v₂)
          | _, _ => 0)) = twoOverlap A₁ A₂ πA + cAB := by
        unfold twoOverlap; dsimp only [cAB]
        rw [← sumFin_add]; apply sumFin_congr; intro u₁
        rw [sumFin_add_split]; congr 1
        · apply sumFin_congr; intro u₂
          simp only [π, stitchPartialBij, Fin.val_castAdd, u₁.isLt, u₂.isLt, ↓reduceDIte, Fin.eta]
          cases πA.fwd u₁ <;> cases πA.fwd u₂ <;> simp [hW₁A, hW₂A]
        · apply sumFin_congr; intro u₂
          simp only [π, stitchPartialBij, Fin.val_castAdd, u₁.isLt, not_natAdd_lt u₂, ↓reduceDIte,
            Fin.eta, natAdd_sub_eq u₂]
          cases πA.fwd u₁ <;> cases πB.fwd u₂ <;> simp
      have hB : sumFin nB₁ (fun u₁ => sumFin (nA₁ + nB₁) (fun u₂ =>
          match π.fwd (Fin.natAdd nA₁ u₁), π.fwd u₂ with
          | some v₁, some v₂ => min (G₁.w (Fin.natAdd nA₁ u₁) u₂) (G₂.w v₁ v₂)
          | _, _ => 0)) = cBA + twoOverlap B₁ B₂ πB := by
        unfold twoOverlap; dsimp only [cBA]
        rw [← sumFin_add]; apply sumFin_congr; intro u₁
        rw [sumFin_add_split]; congr 1
        · apply sumFin_congr; intro u₂
          simp only [π, stitchPartialBij, Fin.val_castAdd, not_natAdd_lt u₁, u₂.isLt, ↓reduceDIte,
            Fin.eta, natAdd_sub_eq u₁]
          cases πB.fwd u₁ <;> cases πA.fwd u₂ <;> simp
        · apply sumFin_congr; intro u₂
          simp only [π, stitchPartialBij, not_natAdd_lt u₁, not_natAdd_lt u₂, ↓reduceDIte,
            natAdd_sub_eq u₁, natAdd_sub_eq u₂]
          cases πB.fwd u₁ <;> cases πB.fwd u₂ <;> simp [hW₁B, hW₂B]
      have hsplit : twoOverlap G₁ G₂ π =
          sumFin nA₁ (fun u₁ => sumFin (nA₁ + nB₁) (fun u₂ =>
            match π.fwd (Fin.castAdd nB₁ u₁), π.fwd u₂ with
            | some v₁, some v₂ => min (G₁.w (Fin.castAdd nB₁ u₁) u₂) (G₂.w v₁ v₂)
            | _, _ => 0)) +
          sumFin nB₁ (fun u₁ => sumFin (nA₁ + nB₁) (fun u₂ =>
            match π.fwd (Fin.natAdd nA₁ u₁), π.fwd u₂ with
            | some v₁, some v₂ => min (G₁.w (Fin.natAdd nA₁ u₁) u₂) (G₂.w v₁ v₂)
            | _, _ => 0)) := by
        unfold twoOverlap
        rw [sumFin_add_split]
        congr 1
        · apply sumFin_congr; intro u₁; apply sumFin_congr; intro u₂
          cases π.fwd (Fin.castAdd nB₁ u₁) <;> cases π.fwd u₂ <;> rfl
        · apply sumFin_congr; intro u₁; apply sumFin_congr; intro u₂
          cases π.fwd (Fin.natAdd nA₁ u₁) <;> cases π.fwd u₂ <;> rfl
      rw [hsplit, hA, hB, hc]
      omega
    have hd := twoCost_overlap_duality G₁ G₂ π
    have hdA := twoCost_overlap_duality A₁ A₂ πA
    have hdB := twoCost_overlap_duality B₁ B₂ πB
    omega

end ApproxMces
