/-
  ApproxMces/LocalFrameBound.lean

  Pillar 2 (Direct Analogue of tautomer-pub's Separation-Logic Local Frame & Delta Scoring):
  Generalized α-split star lower bounds (strictly generalizing Kretschmer et al.'s
  bound1 and bound2), conditional local-frame bounds under committed anchor states,
  exact monotonicity under single-vertex refinement, exactness at completion, and the
  Separation-Logic Local-Frame Matrix Invariance Theorem (proving only O(deg) rows/columns
  change per refinement step).

  Key theorems:
  1. `alpha_star_splitting_identity`: 2 * globalStarCost(sw, π) = sw.K * twoCost(π).
  2. `degBound_le_symmStarBound` & `alphaStarBound_le_mces`:
     bound1 ≤ bound2 ≤ sup_α alphaStarBound(α) ≤ mcesDist.
  3. `condLowerBound_sound` & `condUpperBound_sound`:
     condLowerBoundK(ρ) ≤ sw.K * twoCost(π) for every extension π ⊇ ρ, and
     mcesDist ≤ condUpperBound(ρ).
  4. `condLowerBound_monotone_map` & `condLowerBound_monotone_unmap`:
     Committing ANY free vertex u* ↦ v* or u* ↦ ⊥ never decreases condLowerBoundK.
  5. `condLowerBound_exact_of_complete`:
     When all vertices of G₁ are decided, condLowerBoundK(ρ) = sw.K * twoCost(ρ).
  6. `local_frame_matrix_invariance`:
     Committing u* ↦ v* leaves bndPairCostK(x, y) and resStarPairCostK(x, y) bit-for-bit
     unchanged for every residual pair (x, y) with w₁(u*, x) = 0 and w₂(v*, y) = 0.
-/

import ApproxMces.GraphModel
import ApproxMces.ExactReduction

namespace ApproxMces

/-! ## 1. Generalized α-Split Edge Weighting -/

/-- A label-pair edge-splitting scheme: every bond between labels `(a, b)` splits
    total weight `K > 0` into `α a b` at the `a`-endpoint and `α b a` at the `b`-endpoint. -/
structure SplitWeight where
  K : Nat
  K_pos : 0 < K
  α : Nat → Nat → Nat
  split_sum : ∀ a b, α a b + α b a = K

/-- Standard symmetric 50/50 split (`K = 2, α ≡ 1`), recovering Kretschmer et al.'s `bound2`. -/
def SplitWeight.symmetric : SplitWeight where
  K := 2
  K_pos := by omega
  α := fun _ _ => 1
  split_sum := fun _ _ => rfl

/-- Heteroatom-concentrated split (`K = 2`): charges 100% of every hetero-bond
    (e.g. C–O, C–N, C–F, C–S, C–Cl, C–P) to the rarer higher-atomic-number atom,
    while splitting homonuclear bonds (C–C) 50/50. -/
def SplitWeight.byHeavyAtom : SplitWeight where
  K := 2
  K_pos := by omega
  α := fun a b => if a > b then 2 else if a < b then 0 else 1
  split_sum := by
    intro a b
    split <;> split <;> omega

theorem SplitWeight.two_mul_split (sw : SplitWeight) (a b c : Nat) :
    2 * (sw.α b a * c) + 2 * sw.α a b * c = 2 * sw.K * c := by
  have hs := sw.split_sum a b
  rw [← Nat.mul_assoc 2 (sw.α b a) c, ← Nat.add_mul, ← Nat.mul_add, Nat.add_comm (sw.α b a), hs]

/-- Fundamental symmetrization identity for α-weighted sums over symmetric matrices:
    `2 * ∑_i ∑_j α(L i, L j) * M(i, j) = K * ∑_i ∑_j M(i, j)`. -/
theorem sumFin_alpha_symm (sw : SplitWeight) {n : Nat}
    (L : Fin n → Nat) (M : Fin n → Fin n → Nat)
    (hsymm : ∀ i j, M i j = M j i) :
    2 * sumFin n (fun i => sumFin n (fun j => sw.α (L i) (L j) * M i j)) =
    sw.K * sumFin n (fun i => sumFin n (fun j => M i j)) := by
  have hswap : sumFin n (fun i => sumFin n (fun j => sw.α (L i) (L j) * M i j)) =
               sumFin n (fun i => sumFin n (fun j => sw.α (L j) (L i) * M i j)) := by
    rw [sumFin_swap]
    apply sumFin_congr; intro i
    apply sumFin_congr; intro j
    rw [hsymm j i]
  have h2 : 2 * sumFin n (fun i => sumFin n (fun j => sw.α (L i) (L j) * M i j)) =
            sumFin n (fun i => sumFin n (fun j => sw.α (L i) (L j) * M i j)) +
            sumFin n (fun i => sumFin n (fun j => sw.α (L j) (L i) * M i j)) := by
    omega
  rw [h2, ← sumFin_add, ← sumFin_mul_left]
  apply sumFin_congr; intro i
  rw [← sumFin_add, ← sumFin_mul_left]
  apply sumFin_congr; intro j
  have hs := sw.split_sum (L i) (L j)
  rw [← Nat.add_mul, hs]

/-! ## 2. Local Star Costs, Exact Splitting Identity, and Bound1 ≤ Bound2 ≤ MCES -/

/-- α-weighted degree of atom `u` in `G`. -/
def alphaWdeg (sw : SplitWeight) {n : Nat} (G : MolGraph n) (u : Fin n) : Nat :=
  sumFin n (fun x => sw.α (G.label u) (G.label x) * G.w u x)

/-- Local α-weighted star mismatch cost between `u ∈ G₁` and `v ∈ G₂` under a local
    label-preserving partial bijection `μ`. -/
def localStarCost (sw : SplitWeight) {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (u : Fin n₁) (v : Fin n₂) (μ : PartialBij G₁ G₂) : Nat :=
  sumFin n₁ (fun x => match μ.fwd x with
    | some y => sw.α (G₁.label u) (G₁.label x) * absDiff (G₁.w u x) (G₂.w v y)
    | none => sw.α (G₁.label u) (G₁.label x) * G₁.w u x) +
  sumFin n₂ (fun y => match μ.bwd y with
    | some _ => 0
    | none => sw.α (G₂.label v) (G₂.label y) * G₂.w v y)

theorem localStarCost_empty (sw : SplitWeight) {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (u : Fin n₁) (v : Fin n₂) :
    localStarCost sw G₁ G₂ u v (PartialBij.empty G₁ G₂) = alphaWdeg sw G₁ u + alphaWdeg sw G₂ v := by
  rfl

/-- Global α-star cost induced by a single coherent partial bijection `π`. -/
def globalStarCost (sw : SplitWeight) {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) : Nat :=
  sumFin n₁ (fun u => match π.fwd u with
    | some v => localStarCost sw G₁ G₂ u v π
    | none => alphaWdeg sw G₁ u) +
  sumFin n₂ (fun v => match π.bwd v with
    | some _ => 0
    | none => alphaWdeg sw G₂ v)

/-- Headline Theorem: Exact α-Splitting Star Identity.
    For ANY label-pair split `sw` (`α a b + α b a = K`) and ANY partial bijection `π`,
    `2 * globalStarCost sw G₁ G₂ π = sw.K * twoCost G₁ G₂ π`. -/
theorem alpha_star_splitting_identity (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (π : PartialBij G₁ G₂) :
    2 * globalStarCost sw G₁ G₂ π = sw.K * twoCost G₁ G₂ π := by
  -- Split globalStarCost into matched, G₁-unmatched, and G₂-unmatched α-weighted double sums.
  let M_match : Fin n₁ → Fin n₁ → Nat := fun u₁ u₂ =>
    match π.fwd u₁, π.fwd u₂ with
    | some v₁, some v₂ => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
    | _, _ => 0
  let M_un1 : Fin n₁ → Fin n₁ → Nat := fun u₁ u₂ =>
    match π.fwd u₁, π.fwd u₂ with
    | some _, some _ => 0
    | _, _ => G₁.w u₁ u₂
  let M_un2 : Fin n₂ → Fin n₂ → Nat := fun v₁ v₂ =>
    match π.bwd v₁, π.bwd v₂ with
    | some _, some _ => 0
    | _, _ => G₂.w v₁ v₂
  have hM_symm : ∀ u₁ u₂, M_match u₁ u₂ = M_match u₂ u₁ := by
    intro u₁ u₂; dsimp only [M_match]
    cases π.fwd u₁ <;> cases π.fwd u₂ <;> simp [G₁.symm, G₂.symm]
  have hU1_symm : ∀ u₁ u₂, M_un1 u₁ u₂ = M_un1 u₂ u₁ := by
    intro u₁ u₂; dsimp only [M_un1]
    cases π.fwd u₁ <;> cases π.fwd u₂ <;> simp [G₁.symm]
  have hU2_symm : ∀ v₁ v₂, M_un2 v₁ v₂ = M_un2 v₂ v₁ := by
    intro v₁ v₂; dsimp only [M_un2]
    cases π.bwd v₁ <;> cases π.bwd v₂ <;> simp [G₂.symm]
  have hG1_part :
      sumFin n₁ (fun u => match π.fwd u with
        | some v => sumFin n₁ (fun x => match π.fwd x with
            | some y => sw.α (G₁.label u) (G₁.label x) * absDiff (G₁.w u x) (G₂.w v y)
            | none => sw.α (G₁.label u) (G₁.label x) * G₁.w u x)
        | none => alphaWdeg sw G₁ u) =
      sumFin n₁ (fun u => sumFin n₁ (fun x => sw.α (G₁.label u) (G₁.label x) * M_match u x)) +
      sumFin n₁ (fun u => sumFin n₁ (fun x => sw.α (G₁.label u) (G₁.label x) * M_un1 u x)) := by
    rw [← sumFin_add]; apply sumFin_congr; intro u
    rw [← sumFin_add]
    cases h1 : π.fwd u with
    | none =>
      unfold alphaWdeg; apply sumFin_congr; intro x
      dsimp only [M_match, M_un1]; simp [h1]
    | some v =>
      apply sumFin_congr; intro x
      dsimp only [M_match, M_un1]
      cases h2 : π.fwd x <;> simp [h1]
  have hG2_part :
      sumFin n₁ (fun u => match π.fwd u with
        | some v => sumFin n₂ (fun y => match π.bwd y with
            | some _ => 0
            | none => sw.α (G₂.label v) (G₂.label y) * G₂.w v y)
        | none => 0) +
      sumFin n₂ (fun v => match π.bwd v with
        | some _ => 0
        | none => alphaWdeg sw G₂ v) =
      sumFin n₂ (fun v => sumFin n₂ (fun y => sw.α (G₂.label v) (G₂.label y) * M_un2 v y)) := by
    have hpb := sumFin_pbij π.fwd π.bwd π.fwd_bwd (fun _ v =>
      sumFin n₂ (fun y => match π.bwd y with
        | some _ => 0
        | none => sw.α (G₂.label v) (G₂.label y) * G₂.w v y))
    have hstep :
        sumFin n₁ (fun u => match π.fwd u with
          | some v => sumFin n₂ (fun y => match π.bwd y with
              | some _ => 0
              | none => sw.α (G₂.label v) (G₂.label y) * G₂.w v y)
          | none => 0) =
        sumFin n₂ (fun v => match π.bwd v with
          | some _ => sumFin n₂ (fun y => match π.bwd y with
              | some _ => 0
              | none => sw.α (G₂.label v) (G₂.label y) * G₂.w v y)
          | none => 0) := by
      refine Eq.trans ?_ hpb
      apply sumFin_congr; intro u
      cases π.fwd u <;> rfl
    refine Eq.trans (congrArg (· + _) hstep) ?_
    rw [← sumFin_add]
    apply sumFin_congr; intro v
    cases hb : π.bwd v with
    | none =>
      simp only [Nat.zero_add]; unfold alphaWdeg
      apply sumFin_congr; intro y
      dsimp only [M_un2]; simp [hb]
    | some u =>
      simp only [Nat.add_zero]
      apply sumFin_congr; intro y
      dsimp only [M_un2]
      cases hb2 : π.bwd y <;> simp [hb]
  have hglob : globalStarCost sw G₁ G₂ π =
      sumFin n₁ (fun u => sumFin n₁ (fun x => sw.α (G₁.label u) (G₁.label x) * M_match u x)) +
      sumFin n₁ (fun u => sumFin n₁ (fun x => sw.α (G₁.label u) (G₁.label x) * M_un1 u x)) +
      sumFin n₂ (fun v => sumFin n₂ (fun y => sw.α (G₂.label v) (G₂.label y) * M_un2 v y)) := by
    unfold globalStarCost localStarCost
    have hsplit1 :
        sumFin n₁ (fun u => match π.fwd u with
          | some v =>
            sumFin n₁ (fun x => match π.fwd x with
              | some y => sw.α (G₁.label u) (G₁.label x) * absDiff (G₁.w u x) (G₂.w v y)
              | none => sw.α (G₁.label u) (G₁.label x) * G₁.w u x) +
            sumFin n₂ (fun y => match π.bwd y with
              | some _ => 0
              | none => sw.α (G₂.label v) (G₂.label y) * G₂.w v y)
          | none => alphaWdeg sw G₁ u) =
        sumFin n₁ (fun u => match π.fwd u with
          | some v => sumFin n₁ (fun x => match π.fwd x with
              | some y => sw.α (G₁.label u) (G₁.label x) * absDiff (G₁.w u x) (G₂.w v y)
              | none => sw.α (G₁.label u) (G₁.label x) * G₁.w u x)
          | none => alphaWdeg sw G₁ u) +
        sumFin n₁ (fun u => match π.fwd u with
          | some v => sumFin n₂ (fun y => match π.bwd y with
              | some _ => 0
              | none => sw.α (G₂.label v) (G₂.label y) * G₂.w v y)
          | none => 0) := by
      rw [← sumFin_add]; apply sumFin_congr; intro u
      cases π.fwd u <;> simp
    rw [hsplit1]
    omega
  have hs1 := sumFin_alpha_symm sw G₁.label M_match hM_symm
  have hs2 := sumFin_alpha_symm sw G₁.label M_un1 hU1_symm
  have hs3 := sumFin_alpha_symm sw G₂.label M_un2 hU2_symm
  have htc : twoCost G₁ G₂ π =
      sumFin n₁ (fun u => sumFin n₁ (fun x => M_match u x)) +
      sumFin n₁ (fun u => sumFin n₁ (fun x => M_un1 u x)) +
      sumFin n₂ (fun v => sumFin n₂ (fun y => M_un2 v y)) := by
    unfold twoCost matchedPairCost unmatchedCost₁ unmatchedCost₂
    rfl
  rw [hglob, htc]
  rw [Nat.mul_add, Nat.mul_add, Nat.mul_add, Nat.mul_add, hs1, hs2, hs3]

/-- Optimal local α-star mismatch cost between `u ∈ G₁` and `v ∈ G₂`
    (computable in O(d log d) via sorting incident bond weights per neighbor element). -/
noncomputable def optStarCost (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (u : Fin n₁) (v : Fin n₂) : Nat :=
  natMin (fun c => ∃ μ : PartialBij G₁ G₂, localStarCost sw G₁ G₂ u v μ = c)
    (alphaWdeg sw G₁ u + alphaWdeg sw G₂ v)

theorem optStarCost_attained (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (u : Fin n₁) (v : Fin n₂) :
    ∃ μ : PartialBij G₁ G₂, localStarCost sw G₁ G₂ u v μ = optStarCost sw G₁ G₂ u v :=
  natMin_spec (fun c => ∃ μ : PartialBij G₁ G₂, localStarCost sw G₁ G₂ u v μ = c)
    ⟨PartialBij.empty G₁ G₂, localStarCost_empty sw G₁ G₂ u v⟩

theorem optStarCost_le (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (u : Fin n₁) (v : Fin n₂)
    (μ : PartialBij G₁ G₂) :
    optStarCost sw G₁ G₂ u v ≤ localStarCost sw G₁ G₂ u v μ :=
  natMin_le (fun c => ∃ μ : PartialBij G₁ G₂, localStarCost sw G₁ G₂ u v μ = c) _ ⟨μ, rfl⟩

/-- Linear assignment objective for weighted-degree bound (`bound1`). -/
def degAssignCost {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (σ : PartialBij G₁ G₂) : Nat :=
  sumFin n₁ (fun u => match σ.fwd u with
    | some v => absDiff (wdeg G₁ u) (wdeg G₂ v)
    | none => wdeg G₁ u) +
  sumFin n₂ (fun v => match σ.bwd v with
    | some _ => 0
    | none => wdeg G₂ v)

/-- Linear assignment objective for generalized α-star bound (generalizing `bound2`). -/
noncomputable def starAssignCost (sw : SplitWeight) {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (σ : PartialBij G₁ G₂) : Nat :=
  sumFin n₁ (fun u => match σ.fwd u with
    | some v => optStarCost sw G₁ G₂ u v
    | none => alphaWdeg sw G₁ u) +
  sumFin n₂ (fun v => match σ.bwd v with
    | some _ => 0
    | none => alphaWdeg sw G₂ v)

/-- Exact minimum of the weighted-degree LAP (`2 * bound1`). -/
noncomputable def degBound {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) : Nat :=
  natMin (fun c => ∃ σ : PartialBij G₁ G₂, degAssignCost G₁ G₂ σ = c) (twoW G₁ + twoW G₂)

/-- Exact minimum of the generalized α-star LAP (`K * bound_α`). -/
noncomputable def alphaStarBound (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) : Nat :=
  natMin (fun c => ∃ σ : PartialBij G₁ G₂, starAssignCost sw G₁ G₂ σ = c)
    (sumFin n₁ (alphaWdeg sw G₁) + sumFin n₂ (alphaWdeg sw G₂))

theorem absDiff_sumFin_le {n : Nat} (f g : Fin n → Nat) :
    absDiff (sumFin n f) (sumFin n g) ≤ sumFin n (fun i => absDiff (f i) (g i)) := by
  induction n with
  | zero => simp [sumFin, absDiff]
  | succ n ih =>
    simp only [sumFin]
    have h1 := ih (fun i => f i.castSucc) (fun i => g i.castSucc)
    unfold absDiff at *
    split <;> split at h1 <;> split <;> omega

/-- Headline Lemma: Degree difference ≤ Symmetric local star cost (`bound1 ≤ bound2` cellwise). -/
theorem deg_le_localStar {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (u : Fin n₁) (v : Fin n₂) (μ : PartialBij G₁ G₂) :
    absDiff (wdeg G₁ u) (wdeg G₂ v) ≤ localStarCost SplitWeight.symmetric G₁ G₂ u v μ := by
  let S1m := sumFin n₁ (fun x => match μ.fwd x with | some _ => G₁.w u x | none => 0)
  let S1u := sumFin n₁ (fun x => match μ.fwd x with | some _ => 0 | none => G₁.w u x)
  let S2m := sumFin n₁ (fun x => match μ.fwd x with | some y => G₂.w v y | none => 0)
  let S2u := sumFin n₂ (fun y => match μ.bwd y with | some _ => 0 | none => G₂.w v y)
  have hw1 : wdeg G₁ u = S1m + S1u := by
    unfold wdeg; dsimp only [S1m, S1u]
    rw [← sumFin_add]; apply sumFin_congr; intro x
    cases μ.fwd x <;> simp
  have hw2 : wdeg G₂ v = S2m + S2u := by
    have hpb : S2m = sumFin n₂ (fun y => match μ.bwd y with | some _ => G₂.w v y | none => 0) :=
      sumFin_pbij μ.fwd μ.bwd μ.fwd_bwd (fun _ y => G₂.w v y)
    unfold wdeg; rw [hpb]; dsimp only [S2u]
    rw [← sumFin_add]; apply sumFin_congr; intro y
    cases μ.bwd y <;> simp
  have hdiff : absDiff S1m S2m ≤
      sumFin n₁ (fun x => match μ.fwd x with | some y => absDiff (G₁.w u x) (G₂.w v y) | none => 0) := by
    have h := absDiff_sumFin_le
      (fun x => match μ.fwd x with | some _ => G₁.w u x | none => 0)
      (fun x => match μ.fwd x with | some y => G₂.w v y | none => 0)
    refine Nat.le_trans h ?_
    apply sumFin_le; intro x
    cases μ.fwd x <;> simp
  have hloc : localStarCost SplitWeight.symmetric G₁ G₂ u v μ =
      sumFin n₁ (fun x => match μ.fwd x with | some y => absDiff (G₁.w u x) (G₂.w v y) | none => 0) +
      S1u + S2u := by
    unfold localStarCost SplitWeight.symmetric; dsimp only [S1u, S2u]
    have hsp : sumFin n₁ (fun x => match μ.fwd x with
        | some y => 1 * absDiff (G₁.w u x) (G₂.w v y)
        | none => 1 * G₁.w u x) =
      sumFin n₁ (fun x => match μ.fwd x with | some y => absDiff (G₁.w u x) (G₂.w v y) | none => 0) +
      sumFin n₁ (fun x => match μ.fwd x with | some _ => 0 | none => G₁.w u x) := by
      rw [← sumFin_add]; apply sumFin_congr; intro x
      cases μ.fwd x <;> simp
    have h2 : sumFin n₂ (fun y => match μ.bwd y with | some _ => 0 | none => 1 * G₂.w v y) =
              sumFin n₂ (fun y => match μ.bwd y with | some _ => 0 | none => G₂.w v y) := by
      apply sumFin_congr; intro y; cases μ.bwd y <;> simp
    rw [hsp, h2]
  rw [hw1, hw2, hloc]
  unfold absDiff at *; split <;> split at hdiff <;> omega

/-- Headline Theorem: Exact Dominance `bound1 ≤ bound2` (weighted-degree LAP ≤ symmetric star LAP). -/
theorem degBound_le_symmStarBound {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    degBound G₁ G₂ ≤ alphaStarBound SplitWeight.symmetric G₁ G₂ := by
  have hex : ∃ σ : PartialBij G₁ G₂,
      starAssignCost SplitWeight.symmetric G₁ G₂ σ = alphaStarBound SplitWeight.symmetric G₁ G₂ :=
    natMin_spec (fun c => ∃ σ : PartialBij G₁ G₂, starAssignCost SplitWeight.symmetric G₁ G₂ σ = c)
      ⟨PartialBij.empty G₁ G₂, by simp [starAssignCost, PartialBij.empty]⟩
  obtain ⟨σ, hσ⟩ := hex
  have hle : degBound G₁ G₂ ≤ degAssignCost G₁ G₂ σ :=
    natMin_le (fun c => ∃ σ : PartialBij G₁ G₂, degAssignCost G₁ G₂ σ = c) _ ⟨σ, rfl⟩
  have hcell : degAssignCost G₁ G₂ σ ≤ starAssignCost SplitWeight.symmetric G₁ G₂ σ := by
    unfold degAssignCost starAssignCost
    have h1 : sumFin n₁ (fun u => match σ.fwd u with
          | some v => absDiff (wdeg G₁ u) (wdeg G₂ v)
          | none => wdeg G₁ u) ≤
        sumFin n₁ (fun u => match σ.fwd u with
          | some v => optStarCost SplitWeight.symmetric G₁ G₂ u v
          | none => alphaWdeg SplitWeight.symmetric G₁ u) := by
      apply sumFin_le; intro u
      cases σ.fwd u with
      | none =>
        unfold wdeg alphaWdeg SplitWeight.symmetric
        apply sumFin_le; intro x; simp
      | some v =>
        dsimp only
        obtain ⟨μ, hμ⟩ := optStarCost_attained SplitWeight.symmetric G₁ G₂ u v
        have hdl := deg_le_localStar G₁ G₂ u v μ
        omega
    have h2 : sumFin n₂ (fun v => match σ.bwd v with | some _ => 0 | none => wdeg G₂ v) ≤
        sumFin n₂ (fun v => match σ.bwd v with | some _ => 0 | none => alphaWdeg SplitWeight.symmetric G₂ v) := by
      apply sumFin_le; intro v
      cases σ.bwd v with
      | some _ => exact Nat.le_refl 0
      | none =>
        unfold wdeg alphaWdeg SplitWeight.symmetric
        apply sumFin_le; intro y; simp
    omega
  omega

/-- Headline Theorem: Soundness of EVERY Generalized α-Split Star Lower Bound.
    For ANY label-pair split `sw` (`α a b + α b a = K`, including both Kretschmer's symmetric
    `bound2` and heteroatom-concentrated `byHeavyAtom`),
    `2 * alphaStarBound sw G₁ G₂ ≤ sw.K * mcesDist G₁ G₂`. -/
theorem alphaStarBound_le_mces (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    2 * alphaStarBound sw G₁ G₂ ≤ sw.K * mcesDist G₁ G₂ := by
  obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
  have hlap : alphaStarBound sw G₁ G₂ ≤ starAssignCost sw G₁ G₂ π :=
    natMin_le _ _ ⟨π, rfl⟩
  have hstar : starAssignCost sw G₁ G₂ π ≤ globalStarCost sw G₁ G₂ π := by
    unfold starAssignCost globalStarCost
    have h1 : sumFin n₁ (fun u => match π.fwd u with
          | some v => optStarCost sw G₁ G₂ u v
          | none => alphaWdeg sw G₁ u) ≤
        sumFin n₁ (fun u => match π.fwd u with
          | some v => localStarCost sw G₁ G₂ u v π
          | none => alphaWdeg sw G₁ u) := by
      apply sumFin_le; intro u
      cases π.fwd u with
      | none => exact Nat.le_refl _
      | some v => exact optStarCost_le sw G₁ G₂ u v π
    omega
  have hid := alpha_star_splitting_identity sw G₁ G₂ π
  rw [hπ] at hid
  omega

/-! ## 3. Conditional Local-Frame Anchor States & Residual Decomposition -/

/-- A partial decision state `ρ` fixing a subset of vertices of `G₁` as either
    committed to a partner in `G₂` (`some (some v)`) or committed unmatched (`some none`),
    leaving all other vertices free (`none`). -/
structure AnchorState {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) where
  decided₁ : Fin n₁ → Option (Option (Fin n₂))
  decided₂ : Fin n₂ → Option (Fin n₁)
  consistent : ∀ u v, decided₁ u = some (some v) ↔ decided₂ v = some u
  label_pres : ∀ u v, decided₁ u = some (some v) → G₁.label u = G₂.label v

namespace AnchorState

/-- Root anchor state with all vertices free. -/
def empty {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) : AnchorState G₁ G₂ where
  decided₁ := fun _ => none
  decided₂ := fun _ => none
  consistent := by intro u v; simp
  label_pres := by intro u v h; cases h

/-- Predicate: global partial bijection `π` extends anchor state `ρ`. -/
def Extends {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (π : PartialBij G₁ G₂) : Prop :=
  (∀ u v, ρ.decided₁ u = some (some v) → π.fwd u = some v) ∧
  (∀ u, ρ.decided₁ u = some none → π.fwd u = none)

theorem extends_empty {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (π : PartialBij G₁ G₂) : (AnchorState.empty G₁ G₂).Extends π := by
  constructor <;> (intro u; simp [AnchorState.empty])

theorem extends_bwd {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {ρ : AnchorState G₁ G₂} {π : PartialBij G₁ G₂} (hext : ρ.Extends π)
    {u : Fin n₁} {v : Fin n₂} (hd : ρ.decided₂ v = some u) : π.bwd v = some u :=
  (π.fwd_bwd u v).mp (hext.1 u v ((ρ.consistent u v).mpr hd))

theorem extends_free_maps_free {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {ρ : AnchorState G₁ G₂} {π : PartialBij G₁ G₂} (hext : ρ.Extends π)
    {u : Fin n₁} {v : Fin n₂} (hu : ρ.decided₁ u = none) (hf : π.fwd u = some v) :
    ρ.decided₂ v = none := by
  cases h2 : ρ.decided₂ v with
  | none => rfl
  | some u' =>
    have hf' : π.fwd u' = some v := hext.1 u' v ((ρ.consistent u' v).mpr h2)
    have heq : u = u' := π.fwd_inj hf hf'
    subst heq
    have h1 := (ρ.consistent u v).mpr h2
    rw [hu] at h1; cases h1

theorem extends_free_bwd_free {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {ρ : AnchorState G₁ G₂} {π : PartialBij G₁ G₂} (hext : ρ.Extends π)
    {u : Fin n₁} {v : Fin n₂} (hv : ρ.decided₂ v = none) (hb : π.bwd v = some u) :
    ρ.decided₁ u = none := by
  have hf := (π.fwd_bwd u v).mpr hb
  cases h1 : ρ.decided₁ u with
  | none => rfl
  | some o =>
    cases o with
    | none =>
      have := hext.2 u h1; rw [hf] at this; cases this
    | some v' =>
      have hf' := hext.1 u v' h1
      rw [hf] at hf'; cases hf'
      have h2 := (ρ.consistent u v).mp h1
      rw [hv] at h2; cases h2

/-- Commit a free vertex `u* ∈ R₁` to a free compatible vertex `v* ∈ R₂`. -/
def commitMap {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (vStar : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hv : ρ.decided₂ vStar = none)
    (hlab : G₁.label uStar = G₂.label vStar) : AnchorState G₁ G₂ where
  decided₁ := fun u => if u = uStar then some (some vStar) else ρ.decided₁ u
  decided₂ := fun v => if v = vStar then some uStar else ρ.decided₂ v
  consistent := by
    intro u v; constructor
    · intro h1
      by_cases hu' : u = uStar
      · subst hu'; simp at h1; subst h1; simp
      · simp only [hu', ↓reduceIte] at h1
        have h2 := (ρ.consistent u v).mp h1
        have hv' : v ≠ vStar := by intro heq; subst heq; rw [hv] at h2; cases h2
        simp [hv', h2]
    · intro h2
      by_cases hv' : v = vStar
      · subst hv'; simp at h2; subst h2; simp
      · simp only [hv', ↓reduceIte] at h2
        have h1 := (ρ.consistent u v).mpr h2
        have hu' : u ≠ uStar := by intro heq; subst heq; rw [hu] at h1; cases h1
        simp [hu', h1]
  label_pres := by
    intro u v h1
    by_cases hu' : u = uStar
    · subst hu'; simp at h1; subst h1; exact hlab
    · simp only [hu', ↓reduceIte] at h1; exact ρ.label_pres u v h1

/-- Commit a free vertex `u* ∈ R₁` as permanently unmatched (`u* ↦ ⊥`). -/
def commitUnmap {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁)
    (hu : ρ.decided₁ uStar = none) : AnchorState G₁ G₂ where
  decided₁ := fun u => if u = uStar then some none else ρ.decided₁ u
  decided₂ := ρ.decided₂
  consistent := by
    intro u v; constructor
    · intro h1
      by_cases hu' : u = uStar
      · subst hu'; simp at h1
      · simp only [hu', ↓reduceIte] at h1; exact (ρ.consistent u v).mp h1
    · intro h2
      have h1 := (ρ.consistent u v).mpr h2
      have hu' : u ≠ uStar := by intro heq; subst heq; rw [hu] at h1; cases h1
      simp [hu', h1]
  label_pres := by
    intro u v h1
    by_cases hu' : u = uStar
    · subst hu'; simp at h1
    · simp only [hu', ↓reduceIte] at h1; exact ρ.label_pres u v h1

/-- Extract the committed partial bijection of `ρ` (ignoring free vertices). -/
def toPartialBij {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) : PartialBij G₁ G₂ where
  fwd := fun u => match ρ.decided₁ u with | some (some v) => some v | _ => none
  bwd := ρ.decided₂
  fwd_bwd := by
    intro u v; constructor
    · intro hf
      cases h1 : ρ.decided₁ u with
      | none => simp [h1] at hf
      | some o =>
        cases o with
        | none => simp [h1] at hf
        | some v' =>
          simp only [h1, Option.some.injEq] at hf
          cases hf; exact (ρ.consistent u v).mp h1
    · intro hb
      have h1 := (ρ.consistent u v).mpr hb
      simp [h1]
  label_pres := by
    intro u v hf
    cases h1 : ρ.decided₁ u with
    | none => simp [h1] at hf
    | some o =>
      cases o with
      | none => simp [h1] at hf
      | some v' =>
        simp only [h1, Option.some.injEq] at hf
        cases hf; exact ρ.label_pres u v h1

/-- Count of free (undecided) vertices remaining in `G₁`. -/
def freeCount {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) : Nat :=
  sumFin n₁ (fun u => match ρ.decided₁ u with | none => 1 | some _ => 0)

theorem freeCount_commitMap {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (vStar : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hv : ρ.decided₂ vStar = none)
    (hlab : G₁.label uStar = G₂.label vStar) :
    (ρ.commitMap uStar vStar hu hv hlab).freeCount + 1 = ρ.freeCount := by
  unfold freeCount commitMap; dsimp only
  rw [sumFin_split_at uStar (fun u => match ρ.decided₁ u with | none => 1 | some _ => 0)]
  rw [sumFin_split_at uStar (fun u => match (if u = uStar then some (some vStar) else ρ.decided₁ u) with | none => 1 | some _ => 0)]
  simp only [hu, ↓reduceIte]
  have heq : sumFin n₁ (fun i => if i = uStar then 0 else
      match (if i = uStar then some (some vStar) else ρ.decided₁ i) with | none => 1 | some _ => 0) =
    sumFin n₁ (fun i => if i = uStar then 0 else match ρ.decided₁ i with | none => 1 | some _ => 0) := by
    apply sumFin_congr; intro i
    by_cases hi : i = uStar <;> simp [hi]
  rw [heq]; omega

theorem freeCount_commitUnmap {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none) :
    (ρ.commitUnmap uStar hu).freeCount + 1 = ρ.freeCount := by
  unfold freeCount commitUnmap; dsimp only
  rw [sumFin_split_at uStar (fun u => match ρ.decided₁ u with | none => 1 | some _ => 0)]
  rw [sumFin_split_at uStar (fun u => match (if u = uStar then some none else ρ.decided₁ u) with | none => 1 | some _ => 0)]
  simp only [hu, ↓reduceIte]
  have heq : sumFin n₁ (fun i => if i = uStar then 0 else
      match (if i = uStar then some none else ρ.decided₁ i) with | none => 1 | some _ => 0) =
    sumFin n₁ (fun i => if i = uStar then 0 else match ρ.decided₁ i with | none => 1 | some _ => 0) := by
    apply sumFin_congr; intro i
    by_cases hi : i = uStar <;> simp [hi]
  rw [heq]; omega

end AnchorState

/-! ## 4. Residual Subgraphs, Residual Assignments, and Stitching -/

/-- Residual subgraph of `G₁` keeping only edges between free (`decided₁ = none`) vertices. -/
def resGraph₁ {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) : MolGraph n₁ where
  label := G₁.label
  w := fun u₁ u₂ =>
    match ρ.decided₁ u₁, ρ.decided₁ u₂ with
    | none, none => G₁.w u₁ u₂
    | _, _ => 0
  symm := by
    intro u₁ u₂
    cases ρ.decided₁ u₁ <;> cases ρ.decided₁ u₂ <;> simp [G₁.symm]
  loopless := by
    intro u
    cases ρ.decided₁ u <;> simp [G₁.loopless]

/-- Residual subgraph of `G₂` keeping only edges between free (`decided₂ = none`) vertices. -/
def resGraph₂ {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) : MolGraph n₂ where
  label := G₂.label
  w := fun v₁ v₂ =>
    match ρ.decided₂ v₁, ρ.decided₂ v₂ with
    | none, none => G₂.w v₁ v₂
    | _, _ => 0
  symm := by
    intro v₁ v₂
    cases ρ.decided₂ v₁ <;> cases ρ.decided₂ v₂ <;> simp [G₂.symm]
  loopless := by
    intro v
    cases ρ.decided₂ v <;> simp [G₂.loopless]

/-- A label-preserving partial bijection restricted strictly to free residual vertices `(R₁, R₂)`. -/
structure ResAssign {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) where
  pb : PartialBij (resGraph₁ ρ) (resGraph₂ ρ)
  dom_free : ∀ u v, pb.fwd u = some v → ρ.decided₁ u = none
  ran_free : ∀ u v, pb.fwd u = some v → ρ.decided₂ v = none

namespace ResAssign

def empty {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) : ResAssign ρ where
  pb := PartialBij.empty (resGraph₁ ρ) (resGraph₂ ρ)
  dom_free := by intro u v h; cases h
  ran_free := by intro u v h; cases h

/-- Stitch anchor state `ρ` with residual assignment `σ` into a full global `PartialBij G₁ G₂`. -/
def stitch {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {ρ : AnchorState G₁ G₂} (σ : ResAssign ρ) : PartialBij G₁ G₂ where
  fwd := fun u => match ρ.decided₁ u with
    | some (some v) => some v
    | some none => none
    | none => σ.pb.fwd u
  bwd := fun v => match ρ.decided₂ v with
    | some u => some u
    | none => σ.pb.bwd v
  fwd_bwd := by
    intro u v; constructor
    · intro hf
      cases h1 : ρ.decided₁ u with
      | some o =>
        cases o with
        | none => simp [h1] at hf
        | some v' =>
          simp only [h1, Option.some.injEq] at hf; cases hf
          have h2 := (ρ.consistent u v).mp h1
          simp [h2]
      | none =>
        simp only [h1] at hf
        have h2 := σ.ran_free u v hf
        have hb := (σ.pb.fwd_bwd u v).mp hf
        simp [h2, hb]
    · intro hb
      cases h2 : ρ.decided₂ v with
      | some u' =>
        simp only [h2, Option.some.injEq] at hb; cases hb
        have h1 := (ρ.consistent u v).mpr h2
        simp [h1]
      | none =>
        simp only [h2] at hb
        have hf := (σ.pb.fwd_bwd u v).mpr hb
        have h1 := σ.dom_free u v hf
        simp [h1, hf]
  label_pres := by
    intro u v hf
    cases h1 : ρ.decided₁ u with
    | some o =>
      cases o with
      | none => simp [h1] at hf
      | some v' =>
        simp only [h1, Option.some.injEq] at hf; cases hf
        exact ρ.label_pres u v h1
    | none =>
      simp only [h1] at hf
      exact σ.pb.label_pres u v hf

theorem stitch_extends {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    {ρ : AnchorState G₁ G₂} (σ : ResAssign ρ) : ρ.Extends σ.stitch := by
  constructor
  · intro u v h1; simp [stitch, h1]
  · intro u h1; simp [stitch, h1]

/-- Restrict any global extension `π ⊇ ρ` to its residual assignment on `(R₁, R₂)`. -/
def restrict {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (π : PartialBij G₁ G₂) (hext : ρ.Extends π) : ResAssign ρ where
  pb := {
    fwd := fun u => match ρ.decided₁ u with | none => π.fwd u | some _ => none
    bwd := fun v => match ρ.decided₂ v with | none => π.bwd v | some _ => none
    fwd_bwd := by
      intro u v; constructor
      · intro hf
        cases h1 : ρ.decided₁ u with
        | some _ => simp [h1] at hf
        | none =>
          simp only [h1] at hf
          have h2 := ρ.extends_free_maps_free hext h1 hf
          have hb := (π.fwd_bwd u v).mp hf
          simp [h2, hb]
      · intro hb
        cases h2 : ρ.decided₂ v with
        | some _ => simp [h2] at hb
        | none =>
          simp only [h2] at hb
          have h1 := ρ.extends_free_bwd_free hext h2 hb
          have hf := (π.fwd_bwd u v).mpr hb
          simp [h1, hf]
    label_pres := by
      intro u v hf
      cases h1 : ρ.decided₁ u with
      | some _ => simp [h1] at hf
      | none =>
        simp only [h1] at hf
        exact π.label_pres u v hf
  }
  dom_free := by
    intro u v hf
    cases h1 : ρ.decided₁ u with
    | none => rfl
    | some _ => simp [h1] at hf
  ran_free := by
    intro u v hf
    cases h1 : ρ.decided₁ u with
    | some _ => simp [h1] at hf
    | none =>
      simp only [h1] at hf
      exact ρ.extends_free_maps_free hext h1 hf

end ResAssign

/-! ## 5. Conditional Local-Frame Cost, Soundness, Exactness, and Monotonicity -/

/-- Exact `K`-scaled cost on all edges already determined by `ρ`:
    (i) both endpoints decided in `G₁`/`G₂`, plus
    (ii) edges in `G₁` incident to any committed-unmatched vertex `decided₁ = some none`. -/
def intCostK (sw : SplitWeight) {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) : Nat :=
  sw.K * sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match ρ.decided₁ u₁, ρ.decided₁ u₂ with
    | some (some v₁), some (some v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
    | some none, _ => G₁.w u₁ u₂
    | _, some none => G₁.w u₁ u₂
    | _, _ => 0))

/-- Exact `K`-scaled boundary mismatch cost for mapping free `u ∈ R₁` to free `v ∈ R₂`
    against all already-committed anchor pairs `s ↦ ρ(s)` (full weight `2 * K`, no 1/2 loss!). -/
def bndPairCostK (sw : SplitWeight) {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (u : Fin n₁) (v : Fin n₂) : Nat :=
  2 * sw.K * sumFin n₁ (fun s => match ρ.decided₁ s with
    | some (some t) => absDiff (G₁.w s u) (G₂.w t v)
    | _ => 0)

/-- Exact `K`-scaled boundary cost for leaving free `u ∈ R₁` unmatched against committed anchors. -/
def bndUnmap1CostK (sw : SplitWeight) {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (u : Fin n₁) : Nat :=
  2 * sw.K * sumFin n₁ (fun s => match ρ.decided₁ s with
    | some (some _) => G₁.w s u
    | _ => 0)

/-- Exact `K`-scaled boundary cost for leaving free `v ∈ R₂` unmatched against committed anchors. -/
def bndUnmap2CostK (sw : SplitWeight) {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (v : Fin n₂) : Nat :=
  2 * sw.K * sumFin n₂ (fun t => match ρ.decided₂ t with
    | some _ => G₂.w t v
    | none => 0)

/-- Residual `2 * optStarCost` cell cost inside the free subgraph `(resGraph₁ ρ, resGraph₂ ρ)`. -/
noncomputable def resStarPairCostK (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (u : Fin n₁) (v : Fin n₂) : Nat :=
  2 * optStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) u v

/-- Full conditional linear assignment objective for a residual assignment `σ : ResAssign ρ`. -/
noncomputable def condAssignCostK (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (σ : ResAssign ρ) : Nat :=
  intCostK sw ρ +
  sumFin n₁ (fun u => match ρ.decided₁ u with
    | some _ => 0
    | none => match σ.pb.fwd u with
      | some v => bndPairCostK sw ρ u v + resStarPairCostK sw ρ u v
      | none => bndUnmap1CostK sw ρ u + 2 * alphaWdeg sw (resGraph₁ ρ) u) +
  sumFin n₂ (fun v => match ρ.decided₂ v with
    | some _ => 0
    | none => match σ.pb.bwd v with
      | some _ => 0
      | none => bndUnmap2CostK sw ρ v + 2 * alphaWdeg sw (resGraph₂ ρ) v)

/-- Conditional Local-Frame Lower Bound `condLowerBoundK sw ρ` (exact minimum of the
    conditional residual LAP, at scale `sw.K * twoCost`). -/
noncomputable def condLowerBoundK (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) : Nat :=
  natMin (fun c => ∃ σ : ResAssign ρ, condAssignCostK sw ρ σ = c)
    (condAssignCostK sw ρ (ResAssign.empty ρ))

theorem condLowerBoundK_attained (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) :
    ∃ σ : ResAssign ρ, condAssignCostK sw ρ σ = condLowerBoundK sw ρ :=
  natMin_spec (fun c => ∃ σ : ResAssign ρ, condAssignCostK sw ρ σ = c) ⟨ResAssign.empty ρ, rfl⟩

theorem condLowerBoundK_le (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) (σ : ResAssign ρ) :
    condLowerBoundK sw ρ ≤ condAssignCostK sw ρ σ :=
  natMin_le (fun c => ∃ σ : ResAssign ρ, condAssignCostK sw ρ σ = c) _ ⟨σ, rfl⟩

/-- Exact decomposition of `sw.K * twoCost G₁ G₂ π` into internal + boundary + residual parts
    for any global extension `π ⊇ ρ`. -/
theorem exact_frame_decomposition (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (π : PartialBij G₁ G₂) (hext : ρ.Extends π) :
    let σ := ResAssign.restrict ρ π hext
    sw.K * twoCost G₁ G₂ π =
      intCostK sw ρ +
      sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => bndPairCostK sw ρ u v
          | none => bndUnmap1CostK sw ρ u) +
      sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => bndUnmap2CostK sw ρ v) +
      sw.K * twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb := by
  intro σ
  -- Partition ordered pairs of G₁ into: decided-decided / dead, boundary (one anchor, one free), residual (both free).
  -- Partition ordered pairs of G₂ into: anchor-anchor (matched), boundary-unmapped (one anchor, one free unmatched), residual (both free).
  let P_int := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match ρ.decided₁ u₁, ρ.decided₁ u₂ with
    | some (some v₁), some (some v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
    | some none, _ => G₁.w u₁ u₂
    | _, some none => G₁.w u₁ u₂
    | _, _ => 0))
  let P_bnd_m := sumFin n₁ (fun u => match ρ.decided₁ u with
    | some _ => 0
    | none => match σ.pb.fwd u with
      | some v => sumFin n₁ (fun s => match ρ.decided₁ s with
          | some (some t) => absDiff (G₁.w s u) (G₂.w t v)
          | _ => 0)
      | none => 0)
  let P_bnd_u1 := sumFin n₁ (fun u => match ρ.decided₁ u with
    | some _ => 0
    | none => match σ.pb.fwd u with
      | some _ => 0
      | none => sumFin n₁ (fun s => match ρ.decided₁ s with
          | some (some _) => G₁.w s u
          | _ => 0))
  let P_bnd_u2 := sumFin n₂ (fun v => match ρ.decided₂ v with
    | some _ => 0
    | none => match σ.pb.bwd v with
      | some _ => 0
      | none => sumFin n₂ (fun t => match ρ.decided₂ t with
          | some _ => G₂.w t v
          | none => 0))
  -- Prove: twoCost G₁ G₂ π = P_int + 2 * P_bnd_m + 2 * P_bnd_u1 + 2 * P_bnd_u2 + twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb
  have h1_split : matchedPairCost G₁ G₂ π + unmatchedCost₁ G₁ G₂ π =
      P_int + 2 * P_bnd_m + 2 * P_bnd_u1 +
      matchedPairCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb +
      unmatchedCost₁ (resGraph₁ ρ) (resGraph₂ ρ) σ.pb := by
    let F_bnd_L := sumFin n₁ (fun s => sumFin n₁ (fun u =>
      match ρ.decided₁ s, ρ.decided₁ u with
      | some (some t), none =>
        match π.fwd u with
        | some v => absDiff (G₁.w s u) (G₂.w t v)
        | none => G₁.w s u
      | _, _ => 0))
    let F_bnd_R := sumFin n₁ (fun u => sumFin n₁ (fun s =>
      match ρ.decided₁ u, ρ.decided₁ s with
      | none, some (some t) =>
        match π.fwd u with
        | some v => absDiff (G₁.w u s) (G₂.w v t)
        | none => G₁.w u s
      | _, _ => 0))
    have hLR : F_bnd_L = F_bnd_R := by
      dsimp only [F_bnd_L, F_bnd_R]
      rw [sumFin_swap]
      apply sumFin_congr; intro u; apply sumFin_congr; intro s
      cases ρ.decided₁ u with
      | some o => cases o <;> cases ρ.decided₁ s <;> simp
      | none =>
        cases ρ.decided₁ s with
        | none => rfl
        | some o =>
          cases o with
          | none => rfl
          | some t => cases π.fwd u <;> simp [G₁.symm, G₂.symm]
    have hFL_eq : F_bnd_L = P_bnd_m + P_bnd_u1 := by
      dsimp only [F_bnd_L, P_bnd_m, P_bnd_u1]
      rw [sumFin_swap, ← sumFin_add]
      apply sumFin_congr; intro u
      cases hu : ρ.decided₁ u with
      | some _ =>
        simp only [Nat.add_zero]
        rw [← sumFin_zero n₁]; apply sumFin_congr; intro s
        cases ρ.decided₁ s with
        | none => simp
        | some o => cases o <;> simp
      | none =>
        have hσu : σ.pb.fwd u = π.fwd u := by simp [σ, ResAssign.restrict, hu]
        rw [hσu]
        cases hfu : π.fwd u with
        | none =>
          simp only [Nat.zero_add]
          apply sumFin_congr; intro s
          cases ρ.decided₁ s with
          | none => rfl
          | some o => cases o <;> rfl
        | some v =>
          simp only [Nat.add_zero]
          apply sumFin_congr; intro s
          cases ρ.decided₁ s with
          | none => rfl
          | some o => cases o <;> rfl
    have hall : matchedPairCost G₁ G₂ π + unmatchedCost₁ G₁ G₂ π =
        P_int + F_bnd_L + F_bnd_R +
        (matchedPairCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb +
         unmatchedCost₁ (resGraph₁ ρ) (resGraph₂ ρ) σ.pb) := by
      unfold matchedPairCost unmatchedCost₁
      dsimp only [P_int, F_bnd_L, F_bnd_R]
      rw [← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add]
      apply sumFin_congr; intro u₁
      rw [← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add]
      apply sumFin_congr; intro u₂
      cases h1 : ρ.decided₁ u₁ with
      | some o1 =>
        cases o1 with
        | none =>
          have hf1 := hext.2 u₁ h1
          simp [hf1, resGraph₁, h1, σ, ResAssign.restrict]
        | some v1 =>
          have hf1 := hext.1 u₁ v1 h1
          cases h2 : ρ.decided₁ u₂ with
          | some o2 =>
            cases o2 with
            | none =>
              have hf2 := hext.2 u₂ h2
              simp [hf1, hf2, resGraph₁, h1, h2, σ, ResAssign.restrict]
            | some v2 =>
              have hf2 := hext.1 u₂ v2 h2
              simp [hf1, hf2, resGraph₁, h1, h2, σ, ResAssign.restrict]
          | none =>
            simp only [hf1, resGraph₁, h1, h2, σ, ResAssign.restrict]
            cases π.fwd u₂ <;> simp
      | none =>
        cases h2 : ρ.decided₁ u₂ with
        | some o2 =>
          cases o2 with
          | none =>
            have hf2 := hext.2 u₂ h2
            simp [hf2, resGraph₁, h1, h2, σ, ResAssign.restrict]
          | some v2 =>
            have hf2 := hext.1 u₂ v2 h2
            simp only [hf2, resGraph₁, h1, h2, σ, ResAssign.restrict]
            cases π.fwd u₁ <;> simp
        | none =>
          have hσ1 : σ.pb.fwd u₁ = π.fwd u₁ := by simp [σ, ResAssign.restrict, h1]
          have hσ2 : σ.pb.fwd u₂ = π.fwd u₂ := by simp [σ, ResAssign.restrict, h2]
          simp only [hσ1, hσ2, resGraph₁, resGraph₂, h1, h2]
          cases hf1 : π.fwd u₁ with
          | none => simp
          | some v1 =>
            have hv1 := ρ.extends_free_maps_free hext h1 hf1
            cases hf2 : π.fwd u₂ with
            | none => simp
            | some v2 =>
              have hv2 := ρ.extends_free_maps_free hext h2 hf2
              simp [hv1, hv2]
    omega
  have h2_split : unmatchedCost₂ G₁ G₂ π =
      2 * P_bnd_u2 + unmatchedCost₂ (resGraph₁ ρ) (resGraph₂ ρ) σ.pb := by
    let U2_L := sumFin n₂ (fun t => sumFin n₂ (fun v =>
      match ρ.decided₂ t, ρ.decided₂ v with
      | some _, none => match π.bwd v with | some _ => 0 | none => G₂.w t v
      | _, _ => 0))
    let U2_R := sumFin n₂ (fun v => sumFin n₂ (fun t =>
      match ρ.decided₂ v, ρ.decided₂ t with
      | none, some _ => match π.bwd v with | some _ => 0 | none => G₂.w v t
      | _, _ => 0))
    have hLR : U2_L = U2_R := by
      dsimp only [U2_L, U2_R]; rw [sumFin_swap]
      apply sumFin_congr; intro v; apply sumFin_congr; intro t
      cases ρ.decided₂ v <;> cases ρ.decided₂ t <;> simp
      cases π.bwd v <;> simp [G₂.symm]
    have hUL_eq : U2_L = P_bnd_u2 := by
      dsimp only [U2_L, P_bnd_u2]; rw [sumFin_swap]
      apply sumFin_congr; intro v
      cases hv : ρ.decided₂ v with
      | some _ =>
        rw [← sumFin_zero n₂]; apply sumFin_congr; intro t
        cases ρ.decided₂ t <;> simp
      | none =>
        have hσv : σ.pb.bwd v = π.bwd v := by simp [σ, ResAssign.restrict, hv]
        rw [hσv]
        cases hbv : π.bwd v with
        | some _ =>
          rw [← sumFin_zero n₂]; apply sumFin_congr; intro t
          cases ρ.decided₂ t <;> simp
        | none =>
          apply sumFin_congr; intro t
          cases ρ.decided₂ t <;> simp
    have hall : unmatchedCost₂ G₁ G₂ π =
        U2_L + U2_R + unmatchedCost₂ (resGraph₁ ρ) (resGraph₂ ρ) σ.pb := by
      unfold unmatchedCost₂; dsimp only [U2_L, U2_R]
      rw [← sumFin_add, ← sumFin_add]
      apply sumFin_congr; intro v₁
      rw [← sumFin_add, ← sumFin_add]
      apply sumFin_congr; intro v₂
      cases h1 : ρ.decided₂ v₁ with
      | some u1 =>
        have hb1 := ρ.extends_bwd hext h1
        have hσ1 : σ.pb.bwd v₁ = none := by simp [σ, ResAssign.restrict, h1]
        cases h2 : ρ.decided₂ v₂ with
        | some u2 =>
          have hb2 := ρ.extends_bwd hext h2
          simp [hb1, hb2, hσ1, resGraph₂, h1, h2]
        | none =>
          simp only [hb1, hσ1, resGraph₂, h1, h2]
          cases π.bwd v₂ <;> simp
      | none =>
        cases h2 : ρ.decided₂ v₂ with
        | some u2 =>
          have hb2 := ρ.extends_bwd hext h2
          have hσ2 : σ.pb.bwd v₂ = none := by simp [σ, ResAssign.restrict, h2]
          simp only [hb2, hσ2, resGraph₂, h1, h2]
          cases π.bwd v₁ <;> simp
        | none =>
          have hσ1 : σ.pb.bwd v₁ = π.bwd v₁ := by simp [σ, ResAssign.restrict, h1]
          have hσ2 : σ.pb.bwd v₂ = π.bwd v₂ := by simp [σ, ResAssign.restrict, h2]
          simp only [hσ1, hσ2, resGraph₂, h1, h2]
          cases π.bwd v₁ <;> cases π.bwd v₂ <;> simp
    omega
  -- Combine with sw.K multiplication!
  have hbnd1 :
      sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => bndPairCostK sw ρ u v
          | none => bndUnmap1CostK sw ρ u) =
      sw.K * (2 * P_bnd_m) + sw.K * (2 * P_bnd_u1) := by
    have hsp : sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => bndPairCostK sw ρ u v
          | none => bndUnmap1CostK sw ρ u) =
      sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => bndPairCostK sw ρ u v | none => 0) +
      sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some _ => 0 | none => bndUnmap1CostK sw ρ u) := by
      rw [← sumFin_add]; apply sumFin_congr; intro u
      cases ρ.decided₁ u <;> simp
      cases σ.pb.fwd u <;> simp
    rw [hsp]
    congr 1
    · dsimp only [P_bnd_m]; rw [← Nat.mul_assoc, Nat.mul_comm sw.K 2, ← sumFin_mul_left]
      apply sumFin_congr; intro u
      cases ρ.decided₁ u <;> simp
      cases σ.pb.fwd u <;> simp [bndPairCostK]
    · dsimp only [P_bnd_u1]; rw [← Nat.mul_assoc, Nat.mul_comm sw.K 2, ← sumFin_mul_left]
      apply sumFin_congr; intro u
      cases ρ.decided₁ u <;> simp
      cases σ.pb.fwd u <;> simp [bndUnmap1CostK]
  have hbnd2 :
      sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => bndUnmap2CostK sw ρ v) =
      sw.K * (2 * P_bnd_u2) := by
    dsimp only [P_bnd_u2]; rw [← Nat.mul_assoc, Nat.mul_comm sw.K 2, ← sumFin_mul_left]
    apply sumFin_congr; intro v
    cases ρ.decided₂ v <;> simp
    cases σ.pb.bwd v <;> simp [bndUnmap2CostK]
  have hint : intCostK sw ρ = sw.K * P_int := rfl
  have htc : twoCost G₁ G₂ π =
      P_int + 2 * P_bnd_m + 2 * P_bnd_u1 + 2 * P_bnd_u2 +
      twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb := by
    unfold twoCost at *; omega
  rw [htc, hint, hbnd1, hbnd2]
  simp only [Nat.mul_add]
  omega

/-- Helper: Residual `alphaWdeg` vanishes on already-decided vertices. -/
theorem alphaWdeg_resGraph1_decided (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    {u : Fin n₁} (h : ρ.decided₁ u ≠ none) :
    alphaWdeg sw (resGraph₁ ρ) u = 0 := by
  unfold alphaWdeg resGraph₁; dsimp only
  rw [← sumFin_zero n₁]; apply sumFin_congr; intro x
  cases hu : ρ.decided₁ u with
  | none => exact False.elim (h hu)
  | some _ => simp

theorem alphaWdeg_resGraph2_decided (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    {v : Fin n₂} (h : ρ.decided₂ v ≠ none) :
    alphaWdeg sw (resGraph₂ ρ) v = 0 := by
  unfold alphaWdeg resGraph₂; dsimp only
  rw [← sumFin_zero n₂]; apply sumFin_congr; intro y
  cases hv : ρ.decided₂ v with
  | none => exact False.elim (h hv)
  | some _ => simp

/-- Headline Theorem: Soundness of the Conditional Local-Frame Lower Bound.
    For ANY anchor state `ρ` and ANY global extension `π ⊇ ρ`,
    `condLowerBoundK sw ρ ≤ sw.K * twoCost G₁ G₂ π`. -/
theorem condLowerBound_sound (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (π : PartialBij G₁ G₂) (hext : ρ.Extends π) :
    condLowerBoundK sw ρ ≤ sw.K * twoCost G₁ G₂ π := by
  let σ := ResAssign.restrict ρ π hext
  have hle := condLowerBoundK_le sw ρ σ
  have hdec := exact_frame_decomposition sw ρ π hext
  have hres_id := alpha_star_splitting_identity sw (resGraph₁ ρ) (resGraph₂ ρ) σ.pb
  -- Compare residual star terms in condAssignCostK vs 2 * globalStarCost on (resGraph₁ ρ, resGraph₂ ρ)
  have hres_le :
      sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => resStarPairCostK sw ρ u v
          | none => 2 * alphaWdeg sw (resGraph₁ ρ) u) +
      sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => 2 * alphaWdeg sw (resGraph₂ ρ) v) ≤
      2 * globalStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) σ.pb := by
    unfold globalStarCost resStarPairCostK
    rw [Nat.mul_add, ← sumFin_mul_left, ← sumFin_mul_left]
    have h1 : sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => 2 * optStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) u v
          | none => 2 * alphaWdeg sw (resGraph₁ ρ) u) ≤
      sumFin n₁ (fun u => 2 * match σ.pb.fwd u with
        | some v => localStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
        | none => alphaWdeg sw (resGraph₁ ρ) u) := by
      apply sumFin_le; intro u
      cases hu : ρ.decided₁ u with
      | some _ => exact Nat.zero_le _
      | none =>
        cases σ.pb.fwd u with
        | none => exact Nat.le_refl _
        | some v => exact Nat.mul_le_mul_left 2 (optStarCost_le sw _ _ u v σ.pb)
    have h2 : sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => 2 * alphaWdeg sw (resGraph₂ ρ) v) ≤
      sumFin n₂ (fun v => 2 * match σ.pb.bwd v with
        | some _ => 0
        | none => alphaWdeg sw (resGraph₂ ρ) v) := by
      apply sumFin_le; intro v
      cases ρ.decided₂ v with
      | some _ => exact Nat.zero_le _
      | none => cases σ.pb.bwd v <;> simp
    omega
  -- Split condAssignCostK sw ρ σ into int + bnd + res
  have hcond_split : condAssignCostK sw ρ σ =
      intCostK sw ρ +
      sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => bndPairCostK sw ρ u v
          | none => bndUnmap1CostK sw ρ u) +
      sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => bndUnmap2CostK sw ρ v) +
      (sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => resStarPairCostK sw ρ u v
          | none => 2 * alphaWdeg sw (resGraph₁ ρ) u) +
       sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => 2 * alphaWdeg sw (resGraph₂ ρ) v)) := by
    unfold condAssignCostK
    have hs1 : sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => bndPairCostK sw ρ u v + resStarPairCostK sw ρ u v
          | none => bndUnmap1CostK sw ρ u + 2 * alphaWdeg sw (resGraph₁ ρ) u) =
      sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => bndPairCostK sw ρ u v | none => bndUnmap1CostK sw ρ u) +
      sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => resStarPairCostK sw ρ u v | none => 2 * alphaWdeg sw (resGraph₁ ρ) u) := by
      rw [← sumFin_add]; apply sumFin_congr; intro u
      cases ρ.decided₁ u <;> simp
      cases σ.pb.fwd u <;> simp
    have hs2 : sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => bndUnmap2CostK sw ρ v + 2 * alphaWdeg sw (resGraph₂ ρ) v) =
      sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => 0 | none => bndUnmap2CostK sw ρ v) +
      sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => 0 | none => 2 * alphaWdeg sw (resGraph₂ ρ) v) := by
      rw [← sumFin_add]; apply sumFin_congr; intro v
      cases ρ.decided₂ v <;> simp
      cases σ.pb.bwd v <;> simp
    rw [hs1, hs2]; omega
  dsimp only [σ] at *
  omega

/-- Primal Upper Bound extracted directly from the optimal conditional LAP assignment of `ρ`. -/
noncomputable def condUpperBound (_sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) : Nat :=
  natMin (fun d => ∃ π : PartialBij G₁ G₂, ρ.Extends π ∧ twoCost G₁ G₂ π = d)
    (twoCost G₁ G₂ (ResAssign.empty ρ).stitch)

/-- Headline Theorem: Soundness of Conditional Primal Upper Bound. -/
theorem condUpperBound_sound (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) :
    mcesDist G₁ G₂ ≤ condUpperBound sw ρ ∧
    ∃ π : PartialBij G₁ G₂, ρ.Extends π ∧ twoCost G₁ G₂ π = condUpperBound sw ρ := by
  have hat : ∃ π : PartialBij G₁ G₂, ρ.Extends π ∧ twoCost G₁ G₂ π = condUpperBound sw ρ :=
    natMin_spec (fun d => ∃ π : PartialBij G₁ G₂, ρ.Extends π ∧ twoCost G₁ G₂ π = d)
      ⟨(ResAssign.empty ρ).stitch, (ResAssign.empty ρ).stitch_extends, rfl⟩
  obtain ⟨π, hπ_ext, hπ⟩ := hat
  exact ⟨hπ ▸ mcesDist_le G₁ G₂ π, ⟨π, hπ_ext, hπ⟩⟩

/-- Any stitched residual assignment `σ` provides a concrete upper bound on `condUpperBound`. -/
theorem condUpperBound_le_stitch (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) (σ : ResAssign ρ) :
    condUpperBound sw ρ ≤ twoCost G₁ G₂ σ.stitch :=
  natMin_le (fun d => ∃ π : PartialBij G₁ G₂, ρ.Extends π ∧ twoCost G₁ G₂ π = d) _
    ⟨σ.stitch, σ.stitch_extends, rfl⟩

/-- Headline Theorem: Exactness at Complete Assignment.
    Once every vertex of `G₁` is decided (`∀ u, ρ.decided₁ u ≠ none`),
    `condLowerBoundK sw ρ = sw.K * twoCost G₁ G₂ ρ.toPartialBij` with zero gap! -/
theorem condLowerBound_exact_of_complete (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (hcomp : ∀ u : Fin n₁, ρ.decided₁ u ≠ none) :
    condLowerBoundK sw ρ = sw.K * twoCost G₁ G₂ ρ.toPartialBij := by
  have hext : ρ.Extends ρ.toPartialBij := by
    constructor
    · intro u v h1; simp [AnchorState.toPartialBij, h1]
    · intro u h1; simp [AnchorState.toPartialBij, h1]
  have hle := condLowerBound_sound sw ρ ρ.toPartialBij hext
  -- Conversely, for ANY residual assignment σ : ResAssign ρ, σ.pb must be empty!
  obtain ⟨σ, hσ⟩ := condLowerBoundK_attained sw ρ
  have hσ_fwd : ∀ u, σ.pb.fwd u = none := by
    intro u
    cases hf : σ.pb.fwd u with
    | none => rfl
    | some v => exact False.elim (hcomp u (σ.dom_free u v hf))
  have hσ_bwd : ∀ v, σ.pb.bwd v = none := by
    intro v
    cases hb : σ.pb.bwd v with
    | none => rfl
    | some u =>
      have hf := (σ.pb.fwd_bwd u v).mpr hb
      rw [hσ_fwd u] at hf; cases hf
  -- On complete ρ, resGraph₁ has 0 edges, and every edge in G₂ with both free endpoints
  -- contributes 2 * alphaWdeg sw (resGraph₂ ρ) v which sums to sw.K * twoW (resGraph₂ ρ).
  have hdec := exact_frame_decomposition sw ρ ρ.toPartialBij hext
  have hres1_zero : twoW (resGraph₁ ρ) = 0 := by
    unfold twoW wdeg resGraph₁; dsimp only
    rw [← sumFin_zero n₁]; apply sumFin_congr; intro u₁
    rw [← sumFin_zero n₁]; apply sumFin_congr; intro u₂
    cases hu : ρ.decided₁ u₁ with
    | none => exact False.elim (hcomp u₁ hu)
    | some _ => simp
  have hres_pb_empty : twoCost (resGraph₁ ρ) (resGraph₂ ρ) (ResAssign.restrict ρ ρ.toPartialBij hext).pb =
      twoW (resGraph₂ ρ) := by
    have hd := twoCost_overlap_duality (resGraph₁ ρ) (resGraph₂ ρ) (ResAssign.restrict ρ ρ.toPartialBij hext).pb
    have hov : twoOverlap (resGraph₁ ρ) (resGraph₂ ρ) (ResAssign.restrict ρ ρ.toPartialBij hext).pb = 0 := by
      unfold twoOverlap; rw [← sumFin_zero n₁]; apply sumFin_congr; intro u₁
      rw [← sumFin_zero n₁]; apply sumFin_congr; intro u₂
      cases hu : ρ.decided₁ u₁ with
      | none => exact False.elim (hcomp u₁ hu)
      | some _ => simp [ResAssign.restrict, hu]
    omega
  have hres2_sum :
      sumFin n₂ (fun v => match ρ.decided₂ v with | some _ => 0 | none => 2 * alphaWdeg sw (resGraph₂ ρ) v) =
      sw.K * twoW (resGraph₂ ρ) := by
    have hall : sumFin n₂ (fun v => match ρ.decided₂ v with | some _ => 0 | none => 2 * alphaWdeg sw (resGraph₂ ρ) v) =
        2 * sumFin n₂ (fun v => alphaWdeg sw (resGraph₂ ρ) v) := by
      rw [← sumFin_mul_left]; apply sumFin_congr; intro v
      cases hv : ρ.decided₂ v with
      | none => rfl
      | some u =>
        rw [alphaWdeg_resGraph2_decided sw ρ (by simp [hv])]
    rw [hall]
    exact sumFin_alpha_symm sw (resGraph₂ ρ).label (resGraph₂ ρ).w (resGraph₂ ρ).symm
  have h1_zero : sumFin n₁ (fun u => match ρ.decided₁ u with
      | some _ => 0
      | none => match σ.pb.fwd u with
        | some v => bndPairCostK sw ρ u v + resStarPairCostK sw ρ u v
        | none => bndUnmap1CostK sw ρ u + 2 * alphaWdeg sw (resGraph₁ ρ) u) = 0 := by
    rw [← sumFin_zero n₁]; apply sumFin_congr; intro u
    cases hu : ρ.decided₁ u with
    | none => exact False.elim (hcomp u hu)
    | some _ => simp
  have h1_zero' : sumFin n₁ (fun u => match ρ.decided₁ u with
      | some _ => 0
      | none => match (ResAssign.restrict ρ ρ.toPartialBij hext).pb.fwd u with
        | some v => bndPairCostK sw ρ u v
        | none => bndUnmap1CostK sw ρ u) = 0 := by
    rw [← sumFin_zero n₁]; apply sumFin_congr; intro u
    cases hu : ρ.decided₁ u with
    | none => exact False.elim (hcomp u hu)
    | some _ => simp
  have h2_eq : sumFin n₂ (fun v => match ρ.decided₂ v with
      | some _ => 0
      | none => match σ.pb.bwd v with
        | some _ => 0
        | none => bndUnmap2CostK sw ρ v + 2 * alphaWdeg sw (resGraph₂ ρ) v) =
    sumFin n₂ (fun v => match ρ.decided₂ v with
      | some _ => 0
      | none => match (ResAssign.restrict ρ ρ.toPartialBij hext).pb.bwd v with
        | some _ => 0
        | none => bndUnmap2CostK sw ρ v) +
    sw.K * twoW (resGraph₂ ρ) := by
    rw [← hres2_sum, ← sumFin_add]
    apply sumFin_congr; intro v
    cases hv : ρ.decided₂ v with
    | some _ => simp
    | none =>
      have hr : (ResAssign.restrict ρ ρ.toPartialBij hext).pb.bwd v = none := by
        simp [ResAssign.restrict, AnchorState.toPartialBij, hv]
      rw [hσ_bwd v, hr]
  have hcond_eq : condAssignCostK sw ρ σ = sw.K * twoCost G₁ G₂ ρ.toPartialBij := by
    unfold condAssignCostK
    rw [h1_zero, h2_eq, hdec, h1_zero', hres_pb_empty]
    omega
  omega

/-! ## 6. Crown-Jewel Monotonicity Theorems & Separation-Logic Local-Frame Invariance -/

/-- Local α-weighted star overlap of `(u, v)` under local matching `μ`. -/
def localStarOverlap (sw : SplitWeight) {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (u : Fin n₁) (v : Fin n₂) (μ : PartialBij G₁ G₂) : Nat :=
  sumFin n₁ (fun x => match μ.fwd x with
    | some y => sw.α (G₁.label u) (G₁.label x) * min (G₁.w u x) (G₂.w v y)
    | none => 0)

/-- Exact overlap-cost duality for local α-weighted stars (whenever `G₁.label u = G₂.label v`). -/
theorem localStarCost_overlap_duality (sw : SplitWeight) {n₁ n₂ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (u : Fin n₁) (v : Fin n₂)
    (hlab : G₁.label u = G₂.label v) (μ : PartialBij G₁ G₂) :
    localStarCost sw G₁ G₂ u v μ + 2 * localStarOverlap sw G₁ G₂ u v μ =
    alphaWdeg sw G₁ u + alphaWdeg sw G₂ v := by
  unfold localStarCost localStarOverlap alphaWdeg
  have h1 :
      sumFin n₁ (fun x => match μ.fwd x with
        | some y => sw.α (G₁.label u) (G₁.label x) * absDiff (G₁.w u x) (G₂.w v y)
        | none => sw.α (G₁.label u) (G₁.label x) * G₁.w u x) +
      2 * sumFin n₁ (fun x => match μ.fwd x with
        | some y => sw.α (G₁.label u) (G₁.label x) * min (G₁.w u x) (G₂.w v y)
        | none => 0) =
      sumFin n₁ (fun x => sw.α (G₁.label u) (G₁.label x) * G₁.w u x) +
      sumFin n₁ (fun x => match μ.fwd x with
        | some y => sw.α (G₂.label v) (G₂.label y) * G₂.w v y
        | none => 0) := by
    rw [← sumFin_mul_left, ← sumFin_add, ← sumFin_add]
    apply sumFin_congr; intro x
    cases hf : μ.fwd x with
    | none => simp
    | some y =>
      have hlx := μ.label_pres x y hf
      have hmin := absDiff_add_two_min (G₁.w u x) (G₂.w v y)
      simp only [hlab, hlx]
      have hmul : sw.α (G₂.label v) (G₂.label y) * absDiff (G₁.w u x) (G₂.w v y) +
          2 * (sw.α (G₂.label v) (G₂.label y) * min (G₁.w u x) (G₂.w v y)) =
          sw.α (G₂.label v) (G₂.label y) * (absDiff (G₁.w u x) (G₂.w v y) + 2 * min (G₁.w u x) (G₂.w v y)) := by
        rw [Nat.mul_add]; congr 1; rw [Nat.mul_left_comm]
      rw [hmul, hmin, Nat.mul_add]
  have h2 :
      sumFin n₁ (fun x => match μ.fwd x with
        | some y => sw.α (G₂.label v) (G₂.label y) * G₂.w v y
        | none => 0) +
      sumFin n₂ (fun y => match μ.bwd y with
        | some _ => 0
        | none => sw.α (G₂.label v) (G₂.label y) * G₂.w v y) =
      sumFin n₂ (fun y => sw.α (G₂.label v) (G₂.label y) * G₂.w v y) := by
    have hpb := sumFin_pbij μ.fwd μ.bwd μ.fwd_bwd (fun _ y => sw.α (G₂.label v) (G₂.label y) * G₂.w v y)
    refine Eq.trans (congrArg (· + _) hpb) ?_
    rw [← sumFin_add]; apply sumFin_congr; intro y
    cases μ.bwd y <;> simp
  omega

/-- Helper: Extending a local star matching `μ'` on `(resGraph₁ ρ', resGraph₂ ρ')`
    by pairing `u* ↦ v*` bounds `optStarCost` in `ρ` by `optStarCost` in `ρ'` plus
    the single edge mismatch `α(l x, l u*) * |w₁(x, u*) - w₂(y, v*)|`. -/
theorem optStarCost_commitMap_le (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (vStar : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hv : ρ.decided₂ vStar = none)
    (hlab : G₁.label uStar = G₂.label vStar)
    (x : Fin n₁) (y : Fin n₂) (hx : x ≠ uStar) (hy : y ≠ vStar)
    (hxf : ρ.decided₁ x = none) (hyf : ρ.decided₂ y = none)
    (hxy_lab : G₁.label x = G₂.label y) :
    let ρ' := ρ.commitMap uStar vStar hu hv hlab
    optStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) x y ≤
      optStarCost sw (resGraph₁ ρ') (resGraph₂ ρ') x y +
      sw.α (G₁.label x) (G₁.label uStar) * absDiff (G₁.w x uStar) (G₂.w y vStar) := by
  intro ρ'
  obtain ⟨μ', hμ'⟩ := optStarCost_attained sw (resGraph₁ ρ') (resGraph₂ ρ') x y
  let μ : PartialBij (resGraph₁ ρ) (resGraph₂ ρ) := {
    fwd := fun z =>
      if z = uStar then some vStar
      else match ρ'.decided₁ z with
        | some _ => none
        | none => match μ'.fwd z with
          | some w => if ρ'.decided₂ w = none then some w else none
          | none => none
    bwd := fun w =>
      if w = vStar then some uStar
      else match ρ'.decided₂ w with
        | some _ => none
        | none => match μ'.bwd w with
          | some z => if ρ'.decided₁ z = none then some z else none
          | none => none
    fwd_bwd := by
      intro z w; constructor
      · intro hf
        by_cases hz : z = uStar
        · subst hz; simp at hf; subst hf; simp
        · simp only [hz, ↓reduceIte] at hf
          cases hdz : ρ'.decided₁ z with
          | some _ => simp [hdz] at hf
          | none =>
            simp only [hdz] at hf
            cases hfm : μ'.fwd z with
            | none => simp [hfm] at hf
            | some w0 =>
              simp only [hfm] at hf
              by_cases hdw0 : ρ'.decided₂ w0 = none
              · simp only [hdw0, ↓reduceIte, Option.some.injEq] at hf
                cases hf
                have hwne : w ≠ vStar := by
                  intro heq; subst heq; simp [ρ', AnchorState.commitMap] at hdw0
                have hbm := (μ'.fwd_bwd z w).mp hfm
                simp [hwne, hdw0, hbm, hdz]
              · simp [hdw0] at hf
      · intro hb
        by_cases hw : w = vStar
        · subst hw; simp at hb; cases hb; simp
        · simp only [hw, ↓reduceIte] at hb
          cases hdw : ρ'.decided₂ w with
          | some _ => simp [hdw] at hb
          | none =>
            simp only [hdw] at hb
            cases hbm : μ'.bwd w with
            | none => simp [hbm] at hb
            | some z0 =>
              simp only [hbm] at hb
              by_cases hdz0 : ρ'.decided₁ z0 = none
              · simp only [hdz0, ↓reduceIte, Option.some.injEq] at hb
                cases hb
                have hzne : z ≠ uStar := by
                  intro heq; subst heq; simp [ρ', AnchorState.commitMap] at hdz0
                have hfm := (μ'.fwd_bwd z w).mpr hbm
                simp [hzne, hdz0, hfm, hdw]
              · simp [hdz0] at hb
    label_pres := by
      intro z w hf
      by_cases hz : z = uStar
      · subst hz; simp at hf; cases hf; exact hlab
      · simp only [hz, ↓reduceIte] at hf
        cases hdz : ρ'.decided₁ z with
        | some _ => simp [hdz] at hf
        | none =>
          simp only [hdz] at hf
          cases hfm : μ'.fwd z with
          | none => simp [hfm] at hf
          | some w0 =>
            simp only [hfm] at hf
            by_cases hdw0 : ρ'.decided₂ w0 = none
            · simp only [hdw0, ↓reduceIte, Option.some.injEq] at hf
              cases hf; exact μ'.label_pres z w hfm
            · simp [hdw0] at hf
  }
  have hdx' : ρ'.decided₁ x = none := by simp [ρ', AnchorState.commitMap, hx, hxf]
  have hdy' : ρ'.decided₂ y = none := by simp [ρ', AnchorState.commitMap, hy, hyf]
  have hdeg1 : alphaWdeg sw (resGraph₁ ρ) x =
      alphaWdeg sw (resGraph₁ ρ') x + sw.α (G₁.label x) (G₁.label uStar) * G₁.w x uStar := by
    unfold alphaWdeg
    rw [sumFin_split_at uStar (fun z => sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label z) * (resGraph₁ ρ).w x z)]
    rw [sumFin_split_at uStar (fun z => sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label z) * (resGraph₁ ρ').w x z)]
    have hrest : sumFin n₁ (fun z => if z = uStar then 0 else
        sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label z) * (resGraph₁ ρ).w x z) =
      sumFin n₁ (fun z => if z = uStar then 0 else
        sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label z) * (resGraph₁ ρ').w x z) := by
      apply sumFin_congr; intro z
      by_cases hzu : z = uStar
      · simp [hzu]
      · have hdz : ρ'.decided₁ z = ρ.decided₁ z := by simp [ρ', AnchorState.commitMap, hzu]
        simp only [hzu, ↓reduceIte, resGraph₁, hxf, hdx', hdz]
    rw [hrest]
    simp [resGraph₁, hxf, hu, ρ', AnchorState.commitMap]; omega
  have hdeg2 : alphaWdeg sw (resGraph₂ ρ) y =
      alphaWdeg sw (resGraph₂ ρ') y + sw.α (G₁.label x) (G₁.label uStar) * G₂.w y vStar := by
    unfold alphaWdeg
    rw [sumFin_split_at vStar (fun w => sw.α ((resGraph₂ ρ).label y) ((resGraph₂ ρ).label w) * (resGraph₂ ρ).w y w)]
    rw [sumFin_split_at vStar (fun w => sw.α ((resGraph₂ ρ').label y) ((resGraph₂ ρ').label w) * (resGraph₂ ρ').w y w)]
    have hrest : sumFin n₂ (fun w => if w = vStar then 0 else
        sw.α ((resGraph₂ ρ).label y) ((resGraph₂ ρ).label w) * (resGraph₂ ρ).w y w) =
      sumFin n₂ (fun w => if w = vStar then 0 else
        sw.α ((resGraph₂ ρ').label y) ((resGraph₂ ρ').label w) * (resGraph₂ ρ').w y w) := by
      apply sumFin_congr; intro w
      by_cases hwv : w = vStar
      · simp [hwv]
      · have hdw : ρ'.decided₂ w = ρ.decided₂ w := by simp [ρ', AnchorState.commitMap, hwv]
        simp only [hwv, ↓reduceIte, resGraph₂, hyf, hdy', hdw]
    rw [hrest]
    simp [resGraph₂, hyf, hv, ρ', AnchorState.commitMap, hxy_lab, hlab]; omega
  have hov : localStarOverlap sw (resGraph₁ ρ) (resGraph₂ ρ) x y μ =
      localStarOverlap sw (resGraph₁ ρ') (resGraph₂ ρ') x y μ' +
      sw.α (G₁.label x) (G₁.label uStar) * min (G₁.w x uStar) (G₂.w y vStar) := by
    unfold localStarOverlap
    rw [sumFin_split_at uStar (fun z => match μ.fwd z with
        | some w => sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label z) * min ((resGraph₁ ρ).w x z) ((resGraph₂ ρ).w y w)
        | none => 0)]
    rw [sumFin_split_at uStar (fun z => match μ'.fwd z with
        | some w => sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label z) * min ((resGraph₁ ρ').w x z) ((resGraph₂ ρ').w y w)
        | none => 0)]
    have hat1 : (match μ.fwd uStar with
        | some w => sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label uStar) * min ((resGraph₁ ρ).w x uStar) ((resGraph₂ ρ).w y w)
        | none => 0) = sw.α (G₁.label x) (G₁.label uStar) * min (G₁.w x uStar) (G₂.w y vStar) := by
      simp [μ, resGraph₁, resGraph₂, hxf, hu, hyf, hv]
    have hat2 : (match μ'.fwd uStar with
        | some w => sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label uStar) * min ((resGraph₁ ρ').w x uStar) ((resGraph₂ ρ').w y w)
        | none => 0) = 0 := by
      cases μ'.fwd uStar <;> simp [resGraph₁, ρ', AnchorState.commitMap]
    have hrest : sumFin n₁ (fun z => if z = uStar then 0 else match μ.fwd z with
        | some w => sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label z) * min ((resGraph₁ ρ).w x z) ((resGraph₂ ρ).w y w)
        | none => 0) =
      sumFin n₁ (fun z => if z = uStar then 0 else match μ'.fwd z with
        | some w => sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label z) * min ((resGraph₁ ρ').w x z) ((resGraph₂ ρ').w y w)
        | none => 0) := by
      apply sumFin_congr; intro z
      by_cases hzu : z = uStar
      · simp [hzu]
      · simp only [hzu, ↓reduceIte]
        have hdz_eq : ρ'.decided₁ z = ρ.decided₁ z := by simp [ρ', AnchorState.commitMap, hzu]
        cases hdz : ρ.decided₁ z with
        | some _ =>
          have hdz' : ρ'.decided₁ z = ρ.decided₁ z := hdz_eq
          simp only [μ, hzu, ↓reduceIte, hdz', hdz]
          cases μ'.fwd z <;> simp [resGraph₁, hdz', hdz]
        | none =>
          have hdz' : ρ'.decided₁ z = none := by rw [hdz_eq, hdz]
          simp only [μ, hzu, ↓reduceIte, hdz']
          cases hfm : μ'.fwd z with
          | none => rfl
          | some w0 =>
            by_cases hdw0 : ρ'.decided₂ w0 = none
            · simp only [hdw0, ↓reduceIte]
              have hw0ne : w0 ≠ vStar := by intro h; subst h; simp [ρ', AnchorState.commitMap] at hdw0
              have hdw0_orig : ρ.decided₂ w0 = none := by
                have : ρ'.decided₂ w0 = ρ.decided₂ w0 := by simp [ρ', AnchorState.commitMap, hw0ne]
                rwa [← this]
              simp [resGraph₁, resGraph₂, hxf, hdz, hdx', hdz', hyf, hdw0_orig, hdy', hdw0]
            · simp only [hdw0, ↓reduceIte]
              have hw0_zero : (resGraph₂ ρ').w y w0 = 0 := by
                unfold resGraph₂; dsimp only
                cases h : ρ'.decided₂ w0 with
                | none => exact False.elim (hdw0 h)
                | some _ => cases ρ'.decided₂ y <;> rfl
              simp [hw0_zero]
    rw [hat1, hat2, hrest]; omega
  have hd1 := localStarCost_overlap_duality sw (resGraph₁ ρ) (resGraph₂ ρ) x y hxy_lab μ
  have hd2 := localStarCost_overlap_duality sw (resGraph₁ ρ') (resGraph₂ ρ') x y hxy_lab μ'
  have hle := optStarCost_le sw (resGraph₁ ρ) (resGraph₂ ρ) x y μ
  have hmin := absDiff_add_two_min (G₁.w x uStar) (G₂.w y vStar)
  have hmul : sw.α (G₁.label x) (G₁.label uStar) * absDiff (G₁.w x uStar) (G₂.w y vStar) +
      2 * (sw.α (G₁.label x) (G₁.label uStar) * min (G₁.w x uStar) (G₂.w y vStar)) =
      sw.α (G₁.label x) (G₁.label uStar) * G₁.w x uStar +
      sw.α (G₁.label x) (G₁.label uStar) * G₂.w y vStar := by
    have : sw.α (G₁.label x) (G₁.label uStar) * (absDiff (G₁.w x uStar) (G₂.w y vStar) + 2 * min (G₁.w x uStar) (G₂.w y vStar)) =
           sw.α (G₁.label x) (G₁.label uStar) * (G₁.w x uStar + G₂.w y vStar) := congrArg _ hmin
    rw [Nat.mul_add, Nat.mul_add, ← Nat.mul_left_comm] at this
    exact this
  omega

/-- Helper: For `commitUnmap`, `optStarCost` in `ρ` is bounded by `optStarCost` in `ρ'` plus
    the single unmatched edge weight `α(l x, l u*) * G₁.w x u*`. -/
theorem optStarCost_commitUnmap_le (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none)
    (x : Fin n₁) (y : Fin n₂) (hx : x ≠ uStar)
    (hxf : ρ.decided₁ x = none) (_hyf : ρ.decided₂ y = none)
    (hxy_lab : G₁.label x = G₂.label y) :
    let ρ' := ρ.commitUnmap uStar hu
    optStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) x y ≤
      optStarCost sw (resGraph₁ ρ') (resGraph₂ ρ') x y +
      sw.α (G₁.label x) (G₁.label uStar) * G₁.w x uStar := by
  intro ρ'
  obtain ⟨μ', hμ'⟩ := optStarCost_attained sw (resGraph₁ ρ') (resGraph₂ ρ') x y
  let μ : PartialBij (resGraph₁ ρ) (resGraph₂ ρ) := μ'.relabelSame rfl rfl
  have hdx' : ρ'.decided₁ x = none := by simp [ρ', AnchorState.commitUnmap, hx, hxf]
  have hdeg1 : alphaWdeg sw (resGraph₁ ρ) x =
      alphaWdeg sw (resGraph₁ ρ') x + sw.α (G₁.label x) (G₁.label uStar) * G₁.w x uStar := by
    unfold alphaWdeg
    rw [sumFin_split_at uStar (fun z => sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label z) * (resGraph₁ ρ).w x z)]
    rw [sumFin_split_at uStar (fun z => sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label z) * (resGraph₁ ρ').w x z)]
    have hrest : sumFin n₁ (fun z => if z = uStar then 0 else
        sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label z) * (resGraph₁ ρ).w x z) =
      sumFin n₁ (fun z => if z = uStar then 0 else
        sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label z) * (resGraph₁ ρ').w x z) := by
      apply sumFin_congr; intro z
      by_cases hzu : z = uStar
      · simp [hzu]
      · have hdz : ρ'.decided₁ z = ρ.decided₁ z := by simp [ρ', AnchorState.commitUnmap, hzu]
        simp only [hzu, ↓reduceIte, resGraph₁, hxf, hdx', hdz]
    rw [hrest]
    simp [resGraph₁, hxf, hu, ρ', AnchorState.commitUnmap]; omega
  have hdeg2 : alphaWdeg sw (resGraph₂ ρ) y = alphaWdeg sw (resGraph₂ ρ') y := by
    unfold alphaWdeg resGraph₂; rfl
  have hov : localStarOverlap sw (resGraph₁ ρ') (resGraph₂ ρ') x y μ' ≤
      localStarOverlap sw (resGraph₁ ρ) (resGraph₂ ρ) x y μ := by
    unfold localStarOverlap
    apply sumFin_le; intro z
    dsimp only [μ, PartialBij.relabelSame]
    cases μ'.fwd z with
    | none => exact Nat.le_refl 0
    | some w =>
      apply Nat.mul_le_mul_left
      have hw1 : (resGraph₁ ρ').w x z ≤ (resGraph₁ ρ).w x z := by
        unfold resGraph₁; dsimp only
        by_cases hzu : z = uStar
        · subst hzu; simp [ρ', AnchorState.commitUnmap]
        · have hdz : ρ'.decided₁ z = ρ.decided₁ z := by simp [ρ', AnchorState.commitUnmap, hzu]
          simp [hxf, hdx', hdz]
      have hw2 : (resGraph₂ ρ').w y w = (resGraph₂ ρ).w y w := rfl
      rw [hw2]; omega
  have hd1 := localStarCost_overlap_duality sw (resGraph₁ ρ) (resGraph₂ ρ) x y hxy_lab μ
  have hd2 := localStarCost_overlap_duality sw (resGraph₁ ρ') (resGraph₂ ρ') x y hxy_lab μ'
  have hle := optStarCost_le sw (resGraph₁ ρ) (resGraph₂ ρ) x y μ
  omega

/-- Helper: Exact delta of `intCostK` under `commitMap u* ↦ v*`. -/
theorem intCostK_commitMap (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (vStar : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hv : ρ.decided₂ vStar = none)
    (hlab : G₁.label uStar = G₂.label vStar) :
    intCostK sw (ρ.commitMap uStar vStar hu hv hlab) =
    intCostK sw ρ + bndPairCostK sw ρ uStar vStar := by
  let ρ' := ρ.commitMap uStar vStar hu hv hlab
  unfold intCostK bndPairCostK
  have hterm :
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match ρ'.decided₁ u₁, ρ'.decided₁ u₂ with
        | some (some v₁), some (some v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
        | some none, _ => G₁.w u₁ u₂
        | _, some none => G₁.w u₁ u₂
        | _, _ => 0)) =
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match ρ.decided₁ u₁, ρ.decided₁ u₂ with
        | some (some v₁), some (some v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
        | some none, _ => G₁.w u₁ u₂
        | _, some none => G₁.w u₁ u₂
        | _, _ => 0)) +
      2 * sumFin n₁ (fun s => match ρ.decided₁ s with
        | some (some t) => absDiff (G₁.w s uStar) (G₂.w t vStar)
        | _ => 0) := by
    let D1 := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
      if u₁ = uStar then
        match ρ.decided₁ u₂ with | some (some t) => absDiff (G₁.w uStar u₂) (G₂.w vStar t) | _ => 0
      else 0))
    let D2 := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
      if u₂ = uStar then
        match ρ.decided₁ u₁ with | some (some t) => absDiff (G₁.w u₁ uStar) (G₂.w t vStar) | _ => 0
      else 0))
    have hD1 : D1 = sumFin n₁ (fun s => match ρ.decided₁ s with
        | some (some t) => absDiff (G₁.w s uStar) (G₂.w t vStar) | _ => 0) := by
      have hp : D1 = sumFin n₁ (fun u₁ => if u₁ = uStar then
          sumFin n₁ (fun u₂ => match ρ.decided₁ u₂ with | some (some t) => absDiff (G₁.w uStar u₂) (G₂.w vStar t) | _ => 0)
        else 0) := by
        dsimp only [D1]; apply sumFin_congr; intro u₁
        by_cases h : u₁ = uStar <;> simp [h]
      rw [hp, sumFin_single_pred uStar]
      apply sumFin_congr; intro s
      cases ρ.decided₁ s with
      | none => rfl
      | some o => cases o <;> simp [G₁.symm, G₂.symm]
    have hD2 : D2 = sumFin n₁ (fun s => match ρ.decided₁ s with
        | some (some t) => absDiff (G₁.w s uStar) (G₂.w t vStar) | _ => 0) := by
      have hp : D2 = sumFin n₁ (fun u₂ => if u₂ = uStar then
          sumFin n₁ (fun u₁ => match ρ.decided₁ u₁ with | some (some t) => absDiff (G₁.w u₁ uStar) (G₂.w t vStar) | _ => 0)
        else 0) := by
        dsimp only [D2]; rw [sumFin_swap]; apply sumFin_congr; intro u₂
        by_cases h : u₂ = uStar <;> simp [h]
      rw [hp, sumFin_single_pred uStar]
    have hsum :
        sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
          match ρ'.decided₁ u₁, ρ'.decided₁ u₂ with
          | some (some v₁), some (some v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
          | some none, _ => G₁.w u₁ u₂
          | _, some none => G₁.w u₁ u₂
          | _, _ => 0)) =
        sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
          match ρ.decided₁ u₁, ρ.decided₁ u₂ with
          | some (some v₁), some (some v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
          | some none, _ => G₁.w u₁ u₂
          | _, some none => G₁.w u₁ u₂
          | _, _ => 0)) + D1 + D2 := by
      dsimp only [D1, D2]
      rw [← sumFin_add, ← sumFin_add]; apply sumFin_congr; intro u₁
      rw [← sumFin_add, ← sumFin_add]; apply sumFin_congr; intro u₂
      by_cases h1 : u₁ = uStar <;> by_cases h2 : u₂ = uStar
      · subst h1; subst h2; simp [ρ', AnchorState.commitMap, hu, G₁.loopless, G₂.loopless]
      · subst h1
        have hd2 : ρ'.decided₁ u₂ = ρ.decided₁ u₂ := by simp [ρ', AnchorState.commitMap, h2]
        simp only [ρ', AnchorState.commitMap, ↓reduceIte, h2, hu]
        cases ρ.decided₁ u₂ with
        | none => simp
        | some o => cases o <;> simp
      · subst h2
        have hd1 : ρ'.decided₁ u₁ = ρ.decided₁ u₁ := by simp [ρ', AnchorState.commitMap, h1]
        simp only [ρ', AnchorState.commitMap, ↓reduceIte, h1, hu]
        cases ρ.decided₁ u₁ with
        | none => simp
        | some o => cases o <;> simp
      · simp [ρ', AnchorState.commitMap, h1, h2]
    omega
  rw [hterm, Nat.mul_add]
  congr 1; rw [← Nat.mul_assoc, Nat.mul_comm sw.K 2]

/-- Headline Theorem: Exact Monotonicity Under Single-Vertex Mapping Refinement (`u* ↦ v*`).
    Committing ANY free vertex `u* ∈ R₁` to ANY compatible free vertex `v* ∈ R₂`
    provably NEVER decreases the conditional local-frame lower bound:
    `condLowerBoundK sw ρ ≤ condLowerBoundK sw (ρ.commitMap u* v* ...)`. -/
theorem condLowerBound_monotone_map (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (vStar : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hv : ρ.decided₂ vStar = none)
    (hlab : G₁.label uStar = G₂.label vStar) :
    condLowerBoundK sw ρ ≤ condLowerBoundK sw (ρ.commitMap uStar vStar hu hv hlab) := by
  let ρ' := ρ.commitMap uStar vStar hu hv hlab
  obtain ⟨σ', hσ'⟩ := condLowerBoundK_attained sw ρ'
  -- Lift σ' : ResAssign ρ' to σ : ResAssign ρ by adjoining uStar ↦ vStar!
  have hσ'_u : σ'.pb.fwd uStar = none := by
    cases hf : σ'.pb.fwd uStar with
    | none => rfl
    | some w =>
      have := σ'.dom_free uStar w hf
      simp [ρ', AnchorState.commitMap] at this
  have hσ'_v : σ'.pb.bwd vStar = none := by
    cases hb : σ'.pb.bwd vStar with
    | none => rfl
    | some z =>
      have hf := (σ'.pb.fwd_bwd z vStar).mpr hb
      have := σ'.ran_free z vStar hf
      simp [ρ', AnchorState.commitMap] at this
  let σ : ResAssign ρ := {
    pb := {
      fwd := fun u => if u = uStar then some vStar else σ'.pb.fwd u
      bwd := fun v => if v = vStar then some uStar else σ'.pb.bwd v
      fwd_bwd := by
        intro u v; constructor
        · intro hf
          by_cases hu' : u = uStar
          · subst hu'; simp at hf; subst hf; simp
          · simp only [hu', ↓reduceIte] at hf
            have hvn : v ≠ vStar := by
              intro h; rw [h] at hf; have := σ'.ran_free u vStar hf; simp [ρ', AnchorState.commitMap] at this
            simp [hvn, (σ'.pb.fwd_bwd u v).mp hf]
        · intro hb
          by_cases hv' : v = vStar
          · subst hv'; simp at hb; cases hb; simp
          · simp only [hv', ↓reduceIte] at hb
            have hun : u ≠ uStar := by
              intro h; rw [h] at hb; have := σ'.dom_free uStar v ((σ'.pb.fwd_bwd uStar v).mpr hb)
              simp [ρ', AnchorState.commitMap] at this
            simp [hun, (σ'.pb.fwd_bwd u v).mpr hb]
      label_pres := by
        intro u v hf
        by_cases hu' : u = uStar
        · subst hu'; simp at hf; subst hf; exact hlab
        · simp only [hu', ↓reduceIte] at hf; exact σ'.pb.label_pres u v hf
    }
    dom_free := by
      intro u v hf
      by_cases hu' : u = uStar
      · subst hu'; exact hu
      · simp only [hu', ↓reduceIte] at hf
        have h := σ'.dom_free u v hf
        simpa [ρ', AnchorState.commitMap, hu'] using h
    ran_free := by
      intro u v hf
      by_cases hu' : u = uStar
      · subst hu'; simp at hf; subst hf; exact hv
      · simp only [hu', ↓reduceIte] at hf
        have h := σ'.ran_free u v hf
        have hvn : v ≠ vStar := by intro heq; subst heq; simp [ρ', AnchorState.commitMap] at h
        simpa [ρ', AnchorState.commitMap, hvn] using h
  }
  have hle_lb := condLowerBoundK_le sw ρ σ
  -- Now prove: condAssignCostK sw ρ σ ≤ condAssignCostK sw ρ' σ'!
  -- Notice σ'.pb is a valid local matching on (resGraph₁ ρ, resGraph₂ ρ), giving upper bound on optStarCost(uStar, vStar)!
  let μStar : PartialBij (resGraph₁ ρ) (resGraph₂ ρ) := σ'.pb.relabelSame rfl rfl
  have hstar_uStar : resStarPairCostK sw ρ uStar vStar ≤
      2 * localStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) uStar vStar μStar :=
    Nat.mul_le_mul_left 2 (optStarCost_le sw (resGraph₁ ρ) (resGraph₂ ρ) uStar vStar μStar)
  -- Expand 2 * localStarCost(uStar, vStar, μStar) into sums over R₁' and R₂'
  have hloc_uStar :
      2 * localStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) uStar vStar μStar =
      sumFin n₁ (fun x => if x = uStar then 0 else match ρ.decided₁ x with
        | some _ => 0
        | none => match σ'.pb.fwd x with
          | some y => 2 * sw.α (G₁.label uStar) (G₁.label x) * absDiff (G₁.w uStar x) (G₂.w vStar y)
          | none => 2 * sw.α (G₁.label uStar) (G₁.label x) * G₁.w uStar x) +
      sumFin n₂ (fun y => if y = vStar then 0 else match ρ.decided₂ y with
        | some _ => 0
        | none => match σ'.pb.bwd y with
          | some _ => 0
          | none => 2 * sw.α (G₂.label vStar) (G₂.label y) * G₂.w vStar y) := by
    unfold localStarCost
    rw [Nat.mul_add, ← sumFin_mul_left, ← sumFin_mul_left]
    congr 1
    · apply sumFin_congr; intro x
      by_cases hxu : x = uStar
      · subst hxu; simp [μStar, PartialBij.relabelSame, hσ'_u, resGraph₁, hu, G₁.loopless]
      · simp only [hxu, ↓reduceIte, μStar, PartialBij.relabelSame]
        cases hdx : ρ.decided₁ x with
        | some _ =>
          cases hf : σ'.pb.fwd x with
          | none => simp [resGraph₁, hdx]
          | some y =>
            have := σ'.dom_free x y hf
            simp [ρ', AnchorState.commitMap, hxu, hdx] at this
        | none =>
          cases hf : σ'.pb.fwd x with
          | none => simp [resGraph₁, hu, hdx, Nat.mul_assoc]
          | some y =>
            have hdy' := σ'.ran_free x y hf
            have hyn : y ≠ vStar := by intro h; subst h; simp [ρ', AnchorState.commitMap] at hdy'
            have hdy : ρ.decided₂ y = none := by simpa [ρ', AnchorState.commitMap, hyn] using hdy'
            simp [resGraph₁, resGraph₂, hu, hdx, hv, hdy, Nat.mul_assoc]
    · apply sumFin_congr; intro y
      by_cases hyv : y = vStar
      · subst hyv; simp [μStar, PartialBij.relabelSame, hσ'_v, resGraph₂, hv, G₂.loopless]
      · simp only [hyv, ↓reduceIte, μStar, PartialBij.relabelSame]
        cases hdy : ρ.decided₂ y with
        | some _ =>
          cases hb : σ'.pb.bwd y with
          | some _ => simp
          | none => simp [resGraph₂, hdy]
        | none =>
          cases σ'.pb.bwd y <;> simp [resGraph₂, hv, hdy, Nat.mul_assoc]
  -- Now compare the sum over x ≠ uStar in condAssignCostK sw ρ σ plus uStar's share vs condAssignCostK sw ρ' σ'!
  have hsum1 :
      sumFin n₁ (fun x => if x = uStar then 0 else match ρ.decided₁ x with
        | some _ => 0
        | none => match σ.pb.fwd x with
          | some y => bndPairCostK sw ρ x y + resStarPairCostK sw ρ x y
          | none => bndUnmap1CostK sw ρ x + 2 * alphaWdeg sw (resGraph₁ ρ) x) +
      sumFin n₁ (fun x => if x = uStar then 0 else match ρ.decided₁ x with
        | some _ => 0
        | none => match σ'.pb.fwd x with
          | some y => 2 * sw.α (G₁.label uStar) (G₁.label x) * absDiff (G₁.w uStar x) (G₂.w vStar y)
          | none => 2 * sw.α (G₁.label uStar) (G₁.label x) * G₁.w uStar x) ≤
      sumFin n₁ (fun x => match ρ'.decided₁ x with
        | some _ => 0
        | none => match σ'.pb.fwd x with
          | some y => bndPairCostK sw ρ' x y + resStarPairCostK sw ρ' x y
          | none => bndUnmap1CostK sw ρ' x + 2 * alphaWdeg sw (resGraph₁ ρ') x) := by
    rw [← sumFin_add]
    apply sumFin_le; intro x
    by_cases hxu : x = uStar
    · subst hxu; simp [ρ', AnchorState.commitMap]
    · simp only [hxu, ↓reduceIte]
      have hdx_eq : ρ'.decided₁ x = ρ.decided₁ x := by simp [ρ', AnchorState.commitMap, hxu]
      rw [hdx_eq]
      cases hdx : ρ.decided₁ x with
      | some _ => simp
      | none =>
        have hσx : σ.pb.fwd x = σ'.pb.fwd x := by simp [σ, hxu]
        rw [hσx]
        cases hfx : σ'.pb.fwd x with
        | none =>
          -- Compare bndUnmap1CostK + 2*alphaWdeg(ρ) + 2*α(u*,x)*w₁(u*,x) = bndUnmap1CostK(ρ') + 2*alphaWdeg(ρ')
          have hbnd_delta : bndUnmap1CostK sw ρ' x = bndUnmap1CostK sw ρ x + 2 * sw.K * G₁.w uStar x := by
            unfold bndUnmap1CostK
            rw [sumFin_split_at uStar (fun s => match ρ'.decided₁ s with | some (some _) => G₁.w s x | _ => 0)]
            rw [sumFin_split_at uStar (fun s => match ρ.decided₁ s with | some (some _) => G₁.w s x | _ => 0)]
            have hr : sumFin n₁ (fun s => if s = uStar then 0 else match ρ'.decided₁ s with | some (some _) => G₁.w s x | _ => 0) =
                      sumFin n₁ (fun s => if s = uStar then 0 else match ρ.decided₁ s with | some (some _) => G₁.w s x | _ => 0) := by
              apply sumFin_congr; intro s; by_cases hs : s = uStar <;> simp [hs, ρ', AnchorState.commitMap]
            rw [hr]; simp [ρ', AnchorState.commitMap, hu, Nat.mul_add]; omega
          have hdeg_delta : alphaWdeg sw (resGraph₁ ρ) x =
              alphaWdeg sw (resGraph₁ ρ') x + sw.α (G₁.label x) (G₁.label uStar) * G₁.w x uStar := by
            unfold alphaWdeg
            have hdx' : ρ'.decided₁ x = none := by rw [hdx_eq, hdx]
            rw [sumFin_split_at uStar (fun z => sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label z) * (resGraph₁ ρ).w x z)]
            rw [sumFin_split_at uStar (fun z => sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label z) * (resGraph₁ ρ').w x z)]
            have hr : sumFin n₁ (fun z => if z = uStar then 0 else sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label z) * (resGraph₁ ρ).w x z) =
                      sumFin n₁ (fun z => if z = uStar then 0 else sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label z) * (resGraph₁ ρ').w x z) := by
              apply sumFin_congr; intro z; by_cases hz : z = uStar
              · simp [hz]
              · have hdz : ρ'.decided₁ z = ρ.decided₁ z := by simp [ρ', AnchorState.commitMap, hz]
                simp only [hz, ↓reduceIte, resGraph₁, hdx, hdx', hdz]
            rw [hr]; simp [resGraph₁, hdx, hu, ρ', AnchorState.commitMap]; omega
          have hsym : G₁.w x uStar = G₁.w uStar x := G₁.symm x uStar
          have halg := sw.two_mul_split (G₁.label uStar) (G₁.label x) (G₁.w uStar x)
          dsimp only
          rw [hbnd_delta, hdeg_delta, hsym, Nat.mul_add]; omega
        | some y =>
          have hdy' := σ'.ran_free x y hfx
          have hyv : y ≠ vStar := by intro h; subst h; simp [ρ', AnchorState.commitMap] at hdy'
          have hdy : ρ.decided₂ y = none := by simpa [ρ', AnchorState.commitMap, hyv] using hdy'
          have hxy_lab : G₁.label x = G₂.label y := σ'.pb.label_pres x y hfx
          have hbnd_delta : bndPairCostK sw ρ' x y =
              bndPairCostK sw ρ x y + 2 * sw.K * absDiff (G₁.w uStar x) (G₂.w vStar y) := by
            unfold bndPairCostK
            rw [sumFin_split_at uStar (fun s => match ρ'.decided₁ s with | some (some t) => absDiff (G₁.w s x) (G₂.w t y) | _ => 0)]
            rw [sumFin_split_at uStar (fun s => match ρ.decided₁ s with | some (some t) => absDiff (G₁.w s x) (G₂.w t y) | _ => 0)]
            have hr : sumFin n₁ (fun s => if s = uStar then 0 else match ρ'.decided₁ s with | some (some t) => absDiff (G₁.w s x) (G₂.w t y) | _ => 0) =
                      sumFin n₁ (fun s => if s = uStar then 0 else match ρ.decided₁ s with | some (some t) => absDiff (G₁.w s x) (G₂.w t y) | _ => 0) := by
              apply sumFin_congr; intro s; by_cases hs : s = uStar <;> simp [hs, ρ', AnchorState.commitMap]
            rw [hr]; simp [ρ', AnchorState.commitMap, hu, Nat.mul_add]; omega
          have hres_le := optStarCost_commitMap_le sw ρ uStar vStar hu hv hlab x y hxu hyv hdx hdy hxy_lab
          have hsym1 : G₁.w x uStar = G₁.w uStar x := G₁.symm x uStar
          have hsym2 : G₂.w y vStar = G₂.w vStar y := G₂.symm y vStar
          have halg := sw.two_mul_split (G₁.label uStar) (G₁.label x) (absDiff (G₁.w uStar x) (G₂.w vStar y))
          dsimp only [resStarPairCostK] at *
          dsimp only [ρ'] at hres_le hbnd_delta ⊢
          rw [hsym1, hsym2] at hres_le
          rw [hbnd_delta]; omega
  -- Compare the sum over y ≠ vStar in condAssignCostK sw ρ σ plus vStar's share vs condAssignCostK sw ρ' σ'!
  have hsum2 :
      sumFin n₂ (fun y => if y = vStar then 0 else match ρ.decided₂ y with
        | some _ => 0
        | none => match σ.pb.bwd y with
          | some _ => 0
          | none => bndUnmap2CostK sw ρ y + 2 * alphaWdeg sw (resGraph₂ ρ) y) +
      sumFin n₂ (fun y => if y = vStar then 0 else match ρ.decided₂ y with
        | some _ => 0
        | none => match σ'.pb.bwd y with
          | some _ => 0
          | none => 2 * sw.α (G₂.label vStar) (G₂.label y) * G₂.w vStar y) ≤
      sumFin n₂ (fun y => match ρ'.decided₂ y with
        | some _ => 0
        | none => match σ'.pb.bwd y with
          | some _ => 0
          | none => bndUnmap2CostK sw ρ' y + 2 * alphaWdeg sw (resGraph₂ ρ') y) := by
    rw [← sumFin_add]
    apply sumFin_le; intro y
    by_cases hyv : y = vStar
    · subst hyv; simp [ρ', AnchorState.commitMap]
    · simp only [hyv, ↓reduceIte]
      have hdy_eq : ρ'.decided₂ y = ρ.decided₂ y := by simp [ρ', AnchorState.commitMap, hyv]
      rw [hdy_eq]
      cases hdy : ρ.decided₂ y with
      | some _ => simp
      | none =>
        have hσy : σ.pb.bwd y = σ'.pb.bwd y := by simp [σ, hyv]
        rw [hσy]
        cases σ'.pb.bwd y with
        | some _ => simp
        | none =>
          have hbnd_delta : bndUnmap2CostK sw ρ' y = bndUnmap2CostK sw ρ y + 2 * sw.K * G₂.w vStar y := by
            unfold bndUnmap2CostK
            rw [sumFin_split_at vStar (fun t => match ρ'.decided₂ t with | some _ => G₂.w t y | none => 0)]
            rw [sumFin_split_at vStar (fun t => match ρ.decided₂ t with | some _ => G₂.w t y | none => 0)]
            have hr : sumFin n₂ (fun t => if t = vStar then 0 else match ρ'.decided₂ t with | some _ => G₂.w t y | none => 0) =
                      sumFin n₂ (fun t => if t = vStar then 0 else match ρ.decided₂ t with | some _ => G₂.w t y | none => 0) := by
              apply sumFin_congr; intro t; by_cases ht : t = vStar <;> simp [ht, ρ', AnchorState.commitMap]
            rw [hr]; simp [ρ', AnchorState.commitMap, hv, Nat.mul_add]; omega
          have hdeg_delta : alphaWdeg sw (resGraph₂ ρ) y =
              alphaWdeg sw (resGraph₂ ρ') y + sw.α (G₂.label y) (G₂.label vStar) * G₂.w y vStar := by
            unfold alphaWdeg
            have hdy' : ρ'.decided₂ y = none := by rw [hdy_eq, hdy]
            rw [sumFin_split_at vStar (fun w => sw.α ((resGraph₂ ρ).label y) ((resGraph₂ ρ).label w) * (resGraph₂ ρ).w y w)]
            rw [sumFin_split_at vStar (fun w => sw.α ((resGraph₂ ρ').label y) ((resGraph₂ ρ').label w) * (resGraph₂ ρ').w y w)]
            have hr : sumFin n₂ (fun w => if w = vStar then 0 else sw.α ((resGraph₂ ρ).label y) ((resGraph₂ ρ).label w) * (resGraph₂ ρ).w y w) =
                      sumFin n₂ (fun w => if w = vStar then 0 else sw.α ((resGraph₂ ρ').label y) ((resGraph₂ ρ').label w) * (resGraph₂ ρ').w y w) := by
              apply sumFin_congr; intro w; by_cases hw : w = vStar
              · simp [hw]
              · have hdw : ρ'.decided₂ w = ρ.decided₂ w := by simp [ρ', AnchorState.commitMap, hw]
                simp only [hw, ↓reduceIte, resGraph₂, hdy, hdy', hdw]
            rw [hr]; simp [resGraph₂, hdy, hv, ρ', AnchorState.commitMap]; omega
          have hsym : G₂.w y vStar = G₂.w vStar y := G₂.symm y vStar
          have halg := sw.two_mul_split (G₂.label vStar) (G₂.label y) (G₂.w vStar y)
          dsimp only
          rw [hbnd_delta, hdeg_delta, hsym, Nat.mul_add]; omega
  -- Finally split condAssignCostK sw ρ σ at uStar and vStar and combine with intCostK_commitMap!
  have hcond_split : condAssignCostK sw ρ σ =
      intCostK sw ρ + bndPairCostK sw ρ uStar vStar + resStarPairCostK sw ρ uStar vStar +
      sumFin n₁ (fun x => if x = uStar then 0 else match ρ.decided₁ x with
        | some _ => 0
        | none => match σ.pb.fwd x with
          | some y => bndPairCostK sw ρ x y + resStarPairCostK sw ρ x y
          | none => bndUnmap1CostK sw ρ x + 2 * alphaWdeg sw (resGraph₁ ρ) x) +
      sumFin n₂ (fun y => if y = vStar then 0 else match ρ.decided₂ y with
        | some _ => 0
        | none => match σ.pb.bwd y with
          | some _ => 0
          | none => bndUnmap2CostK sw ρ y + 2 * alphaWdeg sw (resGraph₂ ρ) y) := by
    unfold condAssignCostK
    rw [sumFin_split_at uStar (fun u => match ρ.decided₁ u with
          | some _ => 0
          | none => match σ.pb.fwd u with
            | some v => bndPairCostK sw ρ u v + resStarPairCostK sw ρ u v
            | none => bndUnmap1CostK sw ρ u + 2 * alphaWdeg sw (resGraph₁ ρ) u)]
    rw [sumFin_split_at vStar (fun v => match ρ.decided₂ v with
          | some _ => 0
          | none => match σ.pb.bwd v with
            | some _ => 0
            | none => bndUnmap2CostK sw ρ v + 2 * alphaWdeg sw (resGraph₂ ρ) v)]
    simp only [hu, hv, σ, ↓reduceIte]
    omega
  have hint := intCostK_commitMap sw ρ uStar vStar hu hv hlab
  have hfinal : condAssignCostK sw ρ σ ≤ condAssignCostK sw ρ' σ' := by
    rw [hcond_split]
    unfold condAssignCostK
    dsimp only [ρ'] at hint hsum1 hsum2 ⊢
    omega
  rw [← hσ']
  exact Nat.le_trans hle_lb hfinal

/-- Helper: Exact delta of `intCostK` under `commitUnmap u* ↦ ⊥`. -/
theorem intCostK_commitUnmap (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none) :
    intCostK sw (ρ.commitUnmap uStar hu) =
    intCostK sw ρ + bndUnmap1CostK sw ρ uStar +
    2 * sw.K * sumFin n₁ (fun x => match ρ.decided₁ x with | none => G₁.w uStar x | some _ => 0) := by
  let ρ' := ρ.commitUnmap uStar hu
  unfold intCostK bndUnmap1CostK
  have hterm :
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match ρ'.decided₁ u₁, ρ'.decided₁ u₂ with
        | some (some v₁), some (some v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
        | some none, _ => G₁.w u₁ u₂
        | _, some none => G₁.w u₁ u₂
        | _, _ => 0)) =
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match ρ.decided₁ u₁, ρ.decided₁ u₂ with
        | some (some v₁), some (some v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
        | some none, _ => G₁.w u₁ u₂
        | _, some none => G₁.w u₁ u₂
        | _, _ => 0)) +
      2 * sumFin n₁ (fun s => match ρ.decided₁ s with | some (some _) => G₁.w s uStar | _ => 0) +
      2 * sumFin n₁ (fun x => match ρ.decided₁ x with | none => G₁.w uStar x | some _ => 0) := by
    let D1 := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
      if u₁ = uStar then
        match ρ.decided₁ u₂ with | some none => 0 | _ => G₁.w uStar u₂
      else 0))
    let D2 := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
      if u₂ = uStar then
        match ρ.decided₁ u₁ with | some none => 0 | _ => G₁.w u₁ uStar
      else 0))
    have hD1 : D1 =
        sumFin n₁ (fun s => match ρ.decided₁ s with | some (some _) => G₁.w s uStar | _ => 0) +
        sumFin n₁ (fun x => match ρ.decided₁ x with | none => G₁.w uStar x | some _ => 0) := by
      have hp : D1 = sumFin n₁ (fun u₁ => if u₁ = uStar then
          sumFin n₁ (fun u₂ => match ρ.decided₁ u₂ with | some none => 0 | _ => G₁.w uStar u₂)
        else 0) := by
        dsimp only [D1]; apply sumFin_congr; intro u₁
        by_cases h : u₁ = uStar <;> simp [h]
      rw [hp, sumFin_single_pred uStar, ← sumFin_add]
      apply sumFin_congr; intro s
      cases ρ.decided₁ s with
      | none => simp
      | some o => cases o <;> simp [G₁.symm]
    have hD2 : D2 =
        sumFin n₁ (fun s => match ρ.decided₁ s with | some (some _) => G₁.w s uStar | _ => 0) +
        sumFin n₁ (fun x => match ρ.decided₁ x with | none => G₁.w uStar x | some _ => 0) := by
      have hp : D2 = sumFin n₁ (fun u₂ => if u₂ = uStar then
          sumFin n₁ (fun u₁ => match ρ.decided₁ u₁ with | some none => 0 | _ => G₁.w u₁ uStar)
        else 0) := by
        dsimp only [D2]; rw [sumFin_swap]; apply sumFin_congr; intro u₂
        by_cases h : u₂ = uStar <;> simp [h]
      rw [hp, sumFin_single_pred uStar, ← sumFin_add]
      apply sumFin_congr; intro s
      cases ρ.decided₁ s with
      | none => simp [G₁.symm]
      | some o => cases o <;> simp
    have hsum :
        sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
          match ρ'.decided₁ u₁, ρ'.decided₁ u₂ with
          | some (some v₁), some (some v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
          | some none, _ => G₁.w u₁ u₂
          | _, some none => G₁.w u₁ u₂
          | _, _ => 0)) =
        sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
          match ρ.decided₁ u₁, ρ.decided₁ u₂ with
          | some (some v₁), some (some v₂) => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
          | some none, _ => G₁.w u₁ u₂
          | _, some none => G₁.w u₁ u₂
          | _, _ => 0)) + D1 + D2 := by
      dsimp only [D1, D2]
      rw [← sumFin_add, ← sumFin_add]; apply sumFin_congr; intro u₁
      rw [← sumFin_add, ← sumFin_add]; apply sumFin_congr; intro u₂
      by_cases h1 : u₁ = uStar <;> by_cases h2 : u₂ = uStar
      · subst h1; subst h2; simp [ρ', AnchorState.commitUnmap, hu, G₁.loopless]
      · subst h1
        simp only [ρ', AnchorState.commitUnmap, ↓reduceIte, h2, hu]
        cases ρ.decided₁ u₂ with
        | none => simp
        | some o => cases o <;> simp
      · subst h2
        simp only [ρ', AnchorState.commitUnmap, ↓reduceIte, h1, hu]
        cases ρ.decided₁ u₁ with
        | none => simp
        | some o => cases o <;> simp
      · simp [ρ', AnchorState.commitUnmap, h1, h2]
    omega
  rw [hterm, Nat.mul_add, Nat.mul_add]
  have h1 : sw.K * (2 * sumFin n₁ (fun s => match ρ.decided₁ s with | some (some _) => G₁.w s uStar | _ => 0)) =
            2 * sw.K * sumFin n₁ (fun s => match ρ.decided₁ s with | some (some _) => G₁.w s uStar | _ => 0) := by
    rw [← Nat.mul_assoc, Nat.mul_comm sw.K 2]
  have h2 : sw.K * (2 * sumFin n₁ (fun x => match ρ.decided₁ x with | none => G₁.w uStar x | some _ => 0)) =
            2 * sw.K * sumFin n₁ (fun x => match ρ.decided₁ x with | none => G₁.w uStar x | some _ => 0) := by
    rw [← Nat.mul_assoc, Nat.mul_comm sw.K 2]
  omega

/-- Headline Theorem: Exact Monotonicity Under Single-Vertex Unmap Refinement (`u* ↦ ⊥`).
    Committing ANY free vertex `u* ∈ R₁` as permanently unmatched
    provably NEVER decreases the conditional local-frame lower bound:
    `condLowerBoundK sw ρ ≤ condLowerBoundK sw (ρ.commitUnmap u* hu)`. -/
theorem condLowerBound_monotone_unmap (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none) :
    condLowerBoundK sw ρ ≤ condLowerBoundK sw (ρ.commitUnmap uStar hu) := by
  let ρ' := ρ.commitUnmap uStar hu
  obtain ⟨σ', hσ'⟩ := condLowerBoundK_attained sw ρ'
  have hσ'_u : σ'.pb.fwd uStar = none := by
    cases hf : σ'.pb.fwd uStar with
    | none => rfl
    | some w =>
      have := σ'.dom_free uStar w hf
      simp [ρ', AnchorState.commitUnmap] at this
  let σ : ResAssign ρ := {
    pb := σ'.pb.relabelSame rfl rfl
    dom_free := by
      intro u v hf
      have h := σ'.dom_free u v hf
      have hun : u ≠ uStar := by intro heq; subst heq; simp [ρ', AnchorState.commitUnmap] at h
      simpa [ρ', AnchorState.commitUnmap, hun] using h
    ran_free := by
      intro u v hf
      exact σ'.ran_free u v hf
  }
  have hle_lb := condLowerBoundK_le sw ρ σ
  have hsum1 :
      sumFin n₁ (fun x => if x = uStar then 0 else match ρ.decided₁ x with
        | some _ => 0
        | none => match σ.pb.fwd x with
          | some y => bndPairCostK sw ρ x y + resStarPairCostK sw ρ x y
          | none => bndUnmap1CostK sw ρ x + 2 * alphaWdeg sw (resGraph₁ ρ) x) +
      2 * alphaWdeg sw (resGraph₁ ρ) uStar ≤
      sumFin n₁ (fun x => match ρ'.decided₁ x with
        | some _ => 0
        | none => match σ'.pb.fwd x with
          | some y => bndPairCostK sw ρ' x y + resStarPairCostK sw ρ' x y
          | none => bndUnmap1CostK sw ρ' x + 2 * alphaWdeg sw (resGraph₁ ρ') x) +
      2 * sw.K * sumFin n₁ (fun x => match ρ.decided₁ x with | none => G₁.w uStar x | some _ => 0) := by
    have hdeg_u : 2 * alphaWdeg sw (resGraph₁ ρ) uStar =
        sumFin n₁ (fun x => if x = uStar then 0 else match ρ.decided₁ x with
          | some _ => 0
          | none => 2 * sw.α (G₁.label uStar) (G₁.label x) * G₁.w uStar x) := by
      unfold alphaWdeg; rw [← sumFin_mul_left]
      apply sumFin_congr; intro x
      by_cases hxu : x = uStar
      · subst hxu; simp [resGraph₁, hu, G₁.loopless]
      · simp only [hxu, ↓reduceIte]
        cases hdx : ρ.decided₁ x <;> simp [resGraph₁, hu, hdx, Nat.mul_assoc]
    have hKsum : 2 * sw.K * sumFin n₁ (fun x => match ρ.decided₁ x with | none => G₁.w uStar x | some _ => 0) =
        sumFin n₁ (fun x => if x = uStar then 0 else match ρ.decided₁ x with
          | some _ => 0
          | none => 2 * sw.K * G₁.w uStar x) := by
      rw [← sumFin_mul_left]; apply sumFin_congr; intro x
      by_cases hxu : x = uStar
      · subst hxu; simp only [↓reduceIte, G₁.loopless]; cases ρ.decided₁ x <;> simp
      · simp only [hxu, ↓reduceIte]
        cases ρ.decided₁ x <;> simp
    rw [hdeg_u, hKsum, ← sumFin_add, ← sumFin_add]
    apply sumFin_le; intro x
    by_cases hxu : x = uStar
    · subst hxu; simp [ρ', AnchorState.commitUnmap]
    · simp only [hxu, ↓reduceIte]
      have hdx_eq : ρ'.decided₁ x = ρ.decided₁ x := by simp [ρ', AnchorState.commitUnmap, hxu]
      rw [hdx_eq]
      cases hdx : ρ.decided₁ x with
      | some _ => simp
      | none =>
        have hbnd_p : ∀ y, bndPairCostK sw ρ' x y = bndPairCostK sw ρ x y := by
          intro y; unfold bndPairCostK; congr 1; apply sumFin_congr; intro s
          by_cases hs : s = uStar <;> simp [hs, ρ', AnchorState.commitUnmap, hu]
        have hbnd_u : bndUnmap1CostK sw ρ' x = bndUnmap1CostK sw ρ x := by
          unfold bndUnmap1CostK; congr 1; apply sumFin_congr; intro s
          by_cases hs : s = uStar <;> simp [hs, ρ', AnchorState.commitUnmap, hu]
        have hsym : G₁.w x uStar = G₁.w uStar x := G₁.symm x uStar
        have halg := sw.two_mul_split (G₁.label uStar) (G₁.label x) (G₁.w uStar x)
        dsimp only [σ, PartialBij.relabelSame]
        cases hfx : σ'.pb.fwd x with
        | none =>
          have hdeg_delta : alphaWdeg sw (resGraph₁ ρ) x =
              alphaWdeg sw (resGraph₁ ρ') x + sw.α (G₁.label x) (G₁.label uStar) * G₁.w x uStar := by
            unfold alphaWdeg
            have hdx' : ρ'.decided₁ x = none := by rw [hdx_eq, hdx]
            rw [sumFin_split_at uStar (fun z => sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label z) * (resGraph₁ ρ).w x z)]
            rw [sumFin_split_at uStar (fun z => sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label z) * (resGraph₁ ρ').w x z)]
            have hr : sumFin n₁ (fun z => if z = uStar then 0 else sw.α ((resGraph₁ ρ).label x) ((resGraph₁ ρ).label z) * (resGraph₁ ρ).w x z) =
                      sumFin n₁ (fun z => if z = uStar then 0 else sw.α ((resGraph₁ ρ').label x) ((resGraph₁ ρ').label z) * (resGraph₁ ρ').w x z) := by
              apply sumFin_congr; intro z; by_cases hz : z = uStar
              · simp [hz]
              · have hdz : ρ'.decided₁ z = ρ.decided₁ z := by simp [ρ', AnchorState.commitUnmap, hz]
                simp only [hz, ↓reduceIte, resGraph₁, hdx, hdx', hdz]
            rw [hr]; simp [resGraph₁, hdx, hu, ρ', AnchorState.commitUnmap]; omega
          dsimp only
          rw [hbnd_u, hdeg_delta, hsym, Nat.mul_add]; omega
        | some y =>
          have hdy : ρ.decided₂ y = none := σ'.ran_free x y hfx
          have hxy_lab : G₁.label x = G₂.label y := σ'.pb.label_pres x y hfx
          have hres_le := optStarCost_commitUnmap_le sw ρ uStar hu x y hxu hdx hdy hxy_lab
          dsimp only [resStarPairCostK] at *
          dsimp only [ρ'] at hres_le hbnd_p ⊢
          rw [hsym] at hres_le
          rw [hbnd_p y]; omega
  have hsum2 :
      sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => bndUnmap2CostK sw ρ v + 2 * alphaWdeg sw (resGraph₂ ρ) v) =
      sumFin n₂ (fun v => match ρ'.decided₂ v with
        | some _ => 0
        | none => match σ'.pb.bwd v with
          | some _ => 0
          | none => bndUnmap2CostK sw ρ' v + 2 * alphaWdeg sw (resGraph₂ ρ') v) := rfl
  have hcond_split : condAssignCostK sw ρ σ =
      intCostK sw ρ + bndUnmap1CostK sw ρ uStar + 2 * alphaWdeg sw (resGraph₁ ρ) uStar +
      sumFin n₁ (fun x => if x = uStar then 0 else match ρ.decided₁ x with
        | some _ => 0
        | none => match σ.pb.fwd x with
          | some y => bndPairCostK sw ρ x y + resStarPairCostK sw ρ x y
          | none => bndUnmap1CostK sw ρ x + 2 * alphaWdeg sw (resGraph₁ ρ) x) +
      sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => bndUnmap2CostK sw ρ v + 2 * alphaWdeg sw (resGraph₂ ρ) v) := by
    unfold condAssignCostK
    rw [sumFin_split_at uStar (fun u => match ρ.decided₁ u with
          | some _ => 0
          | none => match σ.pb.fwd u with
            | some v => bndPairCostK sw ρ u v + resStarPairCostK sw ρ u v
            | none => bndUnmap1CostK sw ρ u + 2 * alphaWdeg sw (resGraph₁ ρ) u)]
    simp only [hu, σ, PartialBij.relabelSame, hσ'_u]
    omega
  have hint := intCostK_commitUnmap sw ρ uStar hu
  have hfinal : condAssignCostK sw ρ σ ≤ condAssignCostK sw ρ' σ' := by
    rw [hcond_split]
    unfold condAssignCostK
    dsimp only [ρ'] at hint hsum1 hsum2 ⊢
    omega
  rw [← hσ']
  exact Nat.le_trans hle_lb hfinal

/-! ## 7. Separation-Logic Local-Frame Matrix Invariance Theorem -/

/-- Headline Theorem: Separation-Logic Local-Frame Matrix Invariance for MCES
    (Direct MCES Analogue of `tautomer-pub` Theorem 2: Fused-Ring Aromaticity Frame Theorem).

    When refining `ρ` by committing `u* ↦ v*`, for EVERY residual pair `(x, y)` NOT adjacent
    to `u*` in `G₁` (`G₁.w u* x = 0`) and NOT adjacent to `v*` in `G₂` (`G₂.w v* y = 0`),
    BOTH the boundary cost `bndPairCostK(x, y)` AND the residual star cost `resStarPairCostK(x, y)`
    are BIT-FOR-BIT INVARIANT!

    Algorithmic consequence: on organic molecules (max heavy-atom degree ≤ 4), only at most
    `deg(u*) + deg(v*) ≤ 8` rows/columns of the assignment cost matrix change per refinement step,
    enabling O(n²) warm-started LAP updates instead of O(n³) recomputation from scratch. -/
theorem local_frame_matrix_invariance (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (ρ : AnchorState G₁ G₂) (uStar : Fin n₁) (vStar : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hv : ρ.decided₂ vStar = none)
    (hlab : G₁.label uStar = G₂.label vStar)
    (x : Fin n₁) (y : Fin n₂) (hx : x ≠ uStar) (hy : y ≠ vStar)
    (hxf : ρ.decided₁ x = none) (hyf : ρ.decided₂ y = none)
    (hdisj1 : G₁.w uStar x = 0) (hdisj2 : G₂.w vStar y = 0) :
    let ρ' := ρ.commitMap uStar vStar hu hv hlab
    bndPairCostK sw ρ' x y = bndPairCostK sw ρ x y ∧
    resStarPairCostK sw ρ' x y = resStarPairCostK sw ρ x y := by
  intro ρ'
  constructor
  · unfold bndPairCostK
    congr 1
    apply sumFin_congr; intro s
    by_cases hs : s = uStar
    · subst hs; simp [ρ', AnchorState.commitMap, hu, hdisj1, hdisj2]
    · simp [ρ', AnchorState.commitMap, hs]
  · unfold resStarPairCostK
    congr 1
    have hdx' : ρ'.decided₁ x = none := by simp [ρ', AnchorState.commitMap, hx, hxf]
    have hdy' : ρ'.decided₂ y = none := by simp [ρ', AnchorState.commitMap, hy, hyf]
    have hw1_eq : ∀ z : Fin n₁, (resGraph₁ ρ').w x z = (resGraph₁ ρ).w x z := by
      intro z
      by_cases hzu : z = uStar
      · subst z
        have hsym : G₁.w x uStar = 0 := by rw [G₁.symm, hdisj1]
        simp [resGraph₁, ρ', AnchorState.commitMap, hxf, hu, hsym]
      · have hdz : ρ'.decided₁ z = ρ.decided₁ z := by simp [ρ', AnchorState.commitMap, hzu]
        simp [resGraph₁, hxf, hdx', hdz]
    have hw2_eq : ∀ w : Fin n₂, (resGraph₂ ρ').w y w = (resGraph₂ ρ).w y w := by
      intro w
      by_cases hwv : w = vStar
      · subst w
        have hsym : G₂.w y vStar = 0 := by rw [G₂.symm, hdisj2]
        simp [resGraph₂, ρ', AnchorState.commitMap, hyf, hv, hsym]
      · have hdw : ρ'.decided₂ w = ρ.decided₂ w := by simp [ρ', AnchorState.commitMap, hwv]
        simp [resGraph₂, hyf, hdy', hdw]
    have hloc_eq : ∀ (μ : PartialBij (resGraph₁ ρ') (resGraph₂ ρ')),
        localStarCost sw (resGraph₁ ρ') (resGraph₂ ρ') x y μ =
        localStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) x y (μ.relabelSame rfl rfl) := by
      intro μ
      unfold localStarCost PartialBij.relabelSame; dsimp only
      congr 1
      · apply sumFin_congr; intro z
        cases μ.fwd z with
        | none => dsimp only; rw [hw1_eq z]; rfl
        | some w => dsimp only; rw [hw1_eq z, hw2_eq w]; rfl
      · apply sumFin_congr; intro w
        cases μ.bwd w with
        | some _ => rfl
        | none => dsimp only; rw [hw2_eq w]; rfl
    obtain ⟨μ', hμ'⟩ := optStarCost_attained sw (resGraph₁ ρ') (resGraph₂ ρ') x y
    obtain ⟨μ, hμ⟩ := optStarCost_attained sw (resGraph₁ ρ) (resGraph₂ ρ) x y
    have hle1 : optStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) x y ≤
                optStarCost sw (resGraph₁ ρ') (resGraph₂ ρ') x y := by
      rw [← hμ', hloc_eq μ']
      exact optStarCost_le sw (resGraph₁ ρ) (resGraph₂ ρ) x y (μ'.relabelSame rfl rfl)
    have hle2 : optStarCost sw (resGraph₁ ρ') (resGraph₂ ρ') x y ≤
                optStarCost sw (resGraph₁ ρ) (resGraph₂ ρ) x y := by
      let μ_tr : PartialBij (resGraph₁ ρ') (resGraph₂ ρ') := μ.relabelSame rfl rfl
      have hsame : μ_tr.relabelSame (G₁' := resGraph₁ ρ) (G₂' := resGraph₂ ρ) rfl rfl = μ := by
        cases μ; rfl
      have h := optStarCost_le sw (resGraph₁ ρ') (resGraph₂ ρ') x y μ_tr
      rw [hloc_eq μ_tr, hsame, hμ] at h
      exact h
    omega

end ApproxMces

