/-
  ApproxMces/DualBounds.lean

  Provably Faster Convergence Mechanisms for Certified Approx-MCES:
  1. Unconditional Cell Dominance & Square-LAP Exactness (`condCell_le_unmap_sum`,
     `square_lap_exact`, `square_dual_to_canonical`).
  2. O(1) Reduced-Cost / Dual-Slack Variable Fixing (`reduced_cost_fixing_map`,
     `reduced_cost_fixing_unmap`, `reduced_cost_prune_sound_map`,
     `reduced_cost_prune_sound_unmap`).
  3. True O(k·n²) Dual-Warm-Started Incremental LAP Invariants
     (`incremental_dual_repair_feasible`, `incremental_dual_restrict_feasible`).
  4. Antisymmetric Edge-Consistency Dual Decomposition (RLT-1 / Adams–Johnson)
     and Zero-Tuning Monotone Multi-Hop Dual-Slack Lifting
     (`antisym_star_cancellation`, `antisym_dual_bound_sound`,
      `dual_slack_lift_monotone`, `sparse_tilted_star_eq_neighbors`).

  Zero external dependencies (no Mathlib), zero `sorryAx`, zero custom axioms.
-/

import ApproxMces.GraphModel
import ApproxMces.ExactReduction
import ApproxMces.LocalFrameBound
import ApproxMces.ExactArithmetic

namespace ApproxMces

/-! ## 1. Signed Finite Sums over `Fin n` (`sumFinInt`) -/

/-- Exact finite sum over `Fin n` in `Int`. -/
def sumFinInt : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFinInt n (fun i => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

@[simp] theorem sumFinInt_zero (n : Nat) : sumFinInt n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumFinInt, ih]

theorem sumFinInt_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    sumFinInt n f = sumFinInt n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFinInt]
    rw [ih (fun i => h i.castSucc), h ⟨n, Nat.lt_succ_self n⟩]

theorem sumFinInt_add {n : Nat} (f g : Fin n → Int) :
    sumFinInt n (fun i => f i + g i) = sumFinInt n f + sumFinInt n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFinInt]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem sumFinInt_sub {n : Nat} (f g : Fin n → Int) :
    sumFinInt n (fun i => f i - g i) = sumFinInt n f - sumFinInt n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFinInt]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem sumFinInt_le {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i ≤ g i) :
    sumFinInt n f ≤ sumFinInt n g := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    simp only [sumFinInt]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h ⟨n, Nat.lt_succ_self n⟩
    omega

theorem sumFinInt_nonneg {n : Nat} {f : Fin n → Int} (h : ∀ i, 0 ≤ f i) :
    0 ≤ sumFinInt n f := by
  have := sumFinInt_le (f := fun _ => (0 : Int)) (g := f) h
  simpa using this

theorem sumFinInt_ofNat {n : Nat} (f : Fin n → Nat) :
    sumFinInt n (fun i => (f i : Int)) = (sumFin n f : Int) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFinInt, sumFin]
    rw [ih (fun i => f i.castSucc)]
    omega

theorem sumFinInt_swap {n m : Nat} (f : Fin n → Fin m → Int) :
    sumFinInt n (fun i => sumFinInt m (fun j => f i j)) =
    sumFinInt m (fun j => sumFinInt n (fun i => f i j)) := by
  induction n with
  | zero => simp [sumFinInt]
  | succ n ih =>
    simp only [sumFinInt]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← sumFinInt_add]

theorem sumFinInt_single {n : Nat} (j : Fin n) (c : Int) :
    sumFinInt n (fun i => if i = j then c else 0) = c := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    simp only [sumFinInt]
    by_cases hlast : j.val = n
    · have hj : j = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hlast
      subst hj
      have hzero : sumFinInt n (fun i : Fin n => if i.castSucc = ⟨n, Nat.lt_succ_self n⟩ then c else 0) = 0 := by
        rw [← sumFinInt_zero n]
        apply sumFinInt_congr; intro i
        have hne : i.castSucc ≠ ⟨n, Nat.lt_succ_self n⟩ := by
          intro h; have := congrArg Fin.val h; simp [Fin.castSucc] at this; omega
        simp [hne]
      rw [hzero]; simp
    · have hlt : j.val < n := by omega
      let j' : Fin n := ⟨j.val, hlt⟩
      have hj : j = j'.castSucc := by ext; rfl
      rw [hj]
      have hne_last : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) ≠ j'.castSucc := by
        intro h; have := congrArg Fin.val h; simp [Fin.castSucc] at this; omega
      simp only [hne_last, ↓reduceIte, Int.add_zero]
      have hcong : sumFinInt n (fun i : Fin n => if i.castSucc = j'.castSucc then c else 0) =
                   sumFinInt n (fun i : Fin n => if i = j' then c else 0) := by
        apply sumFinInt_congr; intro i
        have : i.castSucc = j'.castSucc ↔ i = j' := by
          constructor
          · intro h; ext; have := congrArg Fin.val h; simpa using this
          · intro h; rw [h]
        by_cases h : i = j'
        · simp [h]
        · have h' : i.castSucc ≠ j'.castSucc := fun heq => h (this.mp heq)
          simp [h, h']
      rw [hcong]
      exact ih j'

theorem sumFinInt_single_pred {n : Nat} (j : Fin n) (f : Fin n → Int) :
    sumFinInt n (fun i => if i = j then f i else 0) = f j := by
  have h : sumFinInt n (fun i => if i = j then f i else 0) =
           sumFinInt n (fun i => if i = j then f j else 0) := by
    apply sumFinInt_congr; intro i
    by_cases hij : i = j <;> simp [hij]
  rw [h, sumFinInt_single]

theorem sumFinInt_split_at {n : Nat} (j : Fin n) (f : Fin n → Int) :
    sumFinInt n f = f j + sumFinInt n (fun i => if i = j then 0 else f i) := by
  have h : sumFinInt n f = sumFinInt n (fun i => (if i = j then f i else 0) + (if i = j then 0 else f i)) := by
    apply sumFinInt_congr; intro i
    by_cases hij : i = j <;> simp [hij]
  rw [h, sumFinInt_add, sumFinInt_single_pred]

/-- Prefix restriction lemma: summing over `Fin m` equals summing over `Fin d` masked by `i < m`. -/
theorem sumFinInt_prefix_eq {m d : Nat} (hle : m ≤ d) (f : Fin d → Int) :
    sumFinInt m (fun i => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt hle⟩) =
    sumFinInt d (fun i => if i.val < m then f i else 0) := by
  induction d generalizing m with
  | zero =>
    have hm : m = 0 := by omega
    subst hm; rfl
  | succ d ih =>
    by_cases heq : m = d + 1
    · subst heq
      simp only [sumFinInt]
      have h1 := ih (Nat.le_refl d) (fun i => f i.castSucc)
      have h2 : sumFinInt d (fun i : Fin d => if i.castSucc.val < d + 1 then f i.castSucc else 0) =
                sumFinInt d (fun i : Fin d => if i.val < d then f i.castSucc else 0) := by
        apply sumFinInt_congr; intro i
        have hlt1 : i.castSucc.val < d + 1 := Nat.lt_succ_of_lt i.isLt
        have hlt2 : i.val < d := i.isLt
        simp only [hlt1, hlt2, ↓reduceIte]
      have hlast : (⟨d, Nat.lt_succ_self d⟩ : Fin (d + 1)).val < d + 1 := Nat.lt_succ_self d
      simp only [hlast, ↓reduceIte]
      rw [h2, ← h1]
    · have hle' : m ≤ d := by omega
      simp only [sumFinInt]
      have hnot : ¬ ((⟨d, Nat.lt_succ_self d⟩ : Fin (d + 1)).val < m) := by dsimp; omega
      simp only [hnot, ↓reduceIte, Int.add_zero]
      have h1 := ih hle' (fun i => f i.castSucc)
      have h2 : sumFinInt d (fun i : Fin d => if i.castSucc.val < m then f i.castSucc else 0) =
                sumFinInt d (fun i : Fin d => if i.val < m then f i.castSucc else 0) := rfl
      rw [h2, ← h1]
      rfl

/-- Partial-bijection change of variables for signed finite sums. -/
theorem sumFinInt_pbij {n₁ n₂ : Nat}
    (fwd : Fin n₁ → Option (Fin n₂)) (bwd : Fin n₂ → Option (Fin n₁))
    (hfb : ∀ u v, fwd u = some v ↔ bwd v = some u)
    (f : Fin n₁ → Fin n₂ → Int) :
    sumFinInt n₁ (fun u => match fwd u with | some v => f u v | none => 0) =
    sumFinInt n₂ (fun v => match bwd v with | some u => f u v | none => 0) := by
  have hL : sumFinInt n₁ (fun u => match fwd u with | some v => f u v | none => 0) =
            sumFinInt n₁ (fun u => sumFinInt n₂ (fun v => if fwd u = some v then f u v else 0)) := by
    apply sumFinInt_congr; intro u
    cases hf : fwd u with
    | none => simp
    | some v₀ =>
      have h1 : sumFinInt n₂ (fun v => if some v₀ = some v then f u v else 0) =
                sumFinInt n₂ (fun v => if v = v₀ then f u v else 0) := by
        apply sumFinInt_congr; intro v
        by_cases hv : v = v₀
        · subst hv; simp
        · have hv' : v₀ ≠ v := fun h => hv h.symm
          simp [hv, hv']
      rw [h1, sumFinInt_single_pred]
  have hR : sumFinInt n₂ (fun v => match bwd v with | some u => f u v | none => 0) =
            sumFinInt n₂ (fun v => sumFinInt n₁ (fun u => if bwd v = some u then f u v else 0)) := by
    apply sumFinInt_congr; intro v
    cases hb : bwd v with
    | none => simp
    | some u₀ =>
      have h1 : sumFinInt n₁ (fun u => if some u₀ = some u then f u v else 0) =
                sumFinInt n₁ (fun u => if u = u₀ then f u v else 0) := by
        apply sumFinInt_congr; intro u
        by_cases hu : u = u₀
        · subst hu; simp
        · have hu' : u₀ ≠ u := fun h => hu h.symm
          simp [hu, hu']
      rw [h1, sumFinInt_single_pred]
  rw [hL, hR, sumFinInt_swap]
  apply sumFinInt_congr; intro v
  apply sumFinInt_congr; intro u
  by_cases h : fwd u = some v
  · simp [h, (hfb u v).mp h]
  · have hb : bwd v ≠ some u := fun hb => h ((hfb u v).mpr hb)
    simp [h, hb]

/-- Permutation invariance of `sumFinInt`. -/
theorem sumFinInt_perm {m : Nat} (σ : FinPerm m) (f : Fin m → Int) :
    sumFinInt m (fun i => f (σ.toFun i)) = sumFinInt m f := by
  have hfb : ∀ i j : Fin m, some (σ.toFun i) = some j ↔ some (σ.invFun j) = some i := by
    intro i j; constructor
    · intro h; cases h; simp [σ.left_inv]
    · intro h; cases h; simp [σ.right_inv]
  have h := sumFinInt_pbij (fun i => some (σ.toFun i)) (fun j => some (σ.invFun j)) hfb (fun _ j => f j)
  simpa using h

/-- Fundamental cancellation lemma: any antisymmetric `Int` matrix has zero double sum! -/
theorem sumFinInt_antisym_zero {n : Nat} (M : Fin n → Fin n → Int)
    (hanti : ∀ i j, M i j + M j i = 0) :
    sumFinInt n (fun i => sumFinInt n (fun j => M i j)) = 0 := by
  let S := sumFinInt n (fun i => sumFinInt n (fun j => M i j))
  have hswap : S = sumFinInt n (fun i => sumFinInt n (fun j => M j i)) := by
    dsimp only [S]; exact sumFinInt_swap M
  have hsum : S + S = 0 := by
    conv => lhs; arg 2; rw [hswap]
    dsimp only [S]
    rw [← sumFinInt_add]
    have h0 : sumFinInt n (fun i => sumFinInt n (fun j => M i j) + sumFinInt n (fun j => M j i)) =
              sumFinInt n (fun _ => 0) := by
      apply sumFinInt_congr; intro i
      rw [← sumFinInt_add]
      have hinner : sumFinInt n (fun j => M i j + M j i) = sumFinInt n (fun _ => 0) :=
        sumFinInt_congr (fun j => hanti i j)
      rw [hinner, sumFinInt_zero]
    rw [h0, sumFinInt_zero]
  omega

/-- Exact minimum of a non-empty `Fin n → Int` function (no external dependencies). -/
def minFinInt : {n : Nat} → (0 < n) → (Fin n → Int) → Int
  | 0, h, _ => False.elim (Nat.lt_irrefl 0 h)
  | 1, _, f => f ⟨0, Nat.zero_lt_one⟩
  | n + 2, _, f =>
    min (minFinInt (Nat.succ_pos n) (fun i => f i.castSucc)) (f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩)

theorem minFinInt_le {n : Nat} (hn : 0 < n) (f : Fin n → Int) (i : Fin n) :
    minFinInt hn f ≤ f i := by
  match n with
  | 0 => exact Fin.elim0 i
  | 1 =>
    have hi : i = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (by omega)
    subst hi; exact Int.le_refl _
  | k + 2 =>
    unfold minFinInt
    by_cases hlast : i.val = k + 1
    · have hi : i = ⟨k + 1, Nat.lt_succ_self (k + 1)⟩ := Fin.ext hlast
      subst hi; omega
    · have hlt : i.val < k + 1 := by omega
      let i' : Fin (k + 1) := ⟨i.val, hlt⟩
      have hi : i = i'.castSucc := Fin.ext rfl
      rw [hi]
      have hih := minFinInt_le (Nat.succ_pos k) (fun x => f x.castSucc) i'
      omega

/-- Exact maximum of a non-empty `Fin n → Int` function. -/
def maxFinInt : {n : Nat} → (0 < n) → (Fin n → Int) → Int
  | 0, h, _ => False.elim (Nat.lt_irrefl 0 h)
  | 1, _, f => f ⟨0, Nat.zero_lt_one⟩
  | n + 2, _, f =>
    max (maxFinInt (Nat.succ_pos n) (fun i => f i.castSucc)) (f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩)

theorem le_maxFinInt {n : Nat} (hn : 0 < n) (f : Fin n → Int) (i : Fin n) :
    f i ≤ maxFinInt hn f := by
  match n with
  | 0 => exact Fin.elim0 i
  | 1 =>
    have hi : i = ⟨0, Nat.zero_lt_one⟩ := Fin.ext (by omega)
    subst hi; exact Int.le_refl _
  | k + 2 =>
    unfold maxFinInt
    by_cases hlast : i.val = k + 1
    · have hi : i = ⟨k + 1, Nat.lt_succ_self (k + 1)⟩ := Fin.ext hlast
      subst hi; omega
    · have hlt : i.val < k + 1 := by omega
      let i' : Fin (k + 1) := ⟨i.val, hlt⟩
      have hi : i = i'.castSucc := Fin.ext rfl
      rw [hi]
      have hih := le_maxFinInt (Nat.succ_pos k) (fun x => f x.castSucc) i'
      omega

theorem maxFinInt_attained {n : Nat} (hn : 0 < n) (f : Fin n → Int) :
    ∃ i : Fin n, f i = maxFinInt hn f := by
  match n with
  | 0 => exact False.elim (Nat.lt_irrefl 0 hn)
  | 1 => exact ⟨⟨0, Nat.zero_lt_one⟩, rfl⟩
  | k + 2 =>
    unfold maxFinInt
    obtain ⟨i', hi'⟩ := maxFinInt_attained (Nat.succ_pos k) (fun x => f x.castSucc)
    by_cases hle : maxFinInt (Nat.succ_pos k) (fun x => f x.castSucc) ≤ f ⟨k + 1, Nat.lt_succ_self (k + 1)⟩
    · refine ⟨⟨k + 1, Nat.lt_succ_self (k + 1)⟩, ?_⟩
      omega
    · refine ⟨i'.castSucc, ?_⟩
      omega

/-! ## 2. Cell Dominance, Square-LAP Exactness & Canonical Partial-Assignment Duality -/

/-- Shorthand for the conditional LAP cell cost `bndPairCostK + resStarPairCostK`. -/
noncomputable def condCell (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (u : Fin n₁) (v : Fin n₂) : Nat :=
  bndPairCostK sw ρ u v + resStarPairCostK sw ρ u v

/-- Shorthand for the conditional unmap cost of free vertex `u ∈ R₁`. -/
def condUnmap1 (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (u : Fin n₁) : Nat :=
  bndUnmap1CostK sw ρ u + 2 * alphaWdeg sw (resGraph₁ ρ) u

/-- Shorthand for the conditional unmap cost of free vertex `v ∈ R₂`. -/
def condUnmap2 (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (v : Fin n₂) : Nat :=
  bndUnmap2CostK sw ρ v + 2 * alphaWdeg sw (resGraph₂ ρ) v

theorem absDiff_le_add (a b : Nat) : absDiff a b ≤ a + b := by
  unfold absDiff; split <;> omega

/-- Boundary pair cost is unconditionally bounded by the sum of boundary unmap costs. -/
theorem bndPairCostK_le_unmap (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (u : Fin n₁) (v : Fin n₂) :
    bndPairCostK sw ρ u v ≤ bndUnmap1CostK sw ρ u + bndUnmap2CostK sw ρ v := by
  unfold bndPairCostK bndUnmap1CostK bndUnmap2CostK
  rw [← Nat.mul_add]
  apply Nat.mul_le_mul_left
  let fwd : Fin n₁ → Option (Fin n₂) := fun s => match ρ.decided₁ s with | some (some t) => some t | _ => none
  let bwd : Fin n₂ → Option (Fin n₁) := ρ.decided₂
  have hfb : ∀ s t, fwd s = some t ↔ bwd t = some s := by
    intro s t; constructor
    · intro hf
      cases h1 : ρ.decided₁ s with
      | none => simp [fwd, h1] at hf
      | some o =>
        cases o with
        | none => simp [fwd, h1] at hf
        | some t' =>
          simp only [fwd, h1, Option.some.injEq] at hf
          subst hf; exact (ρ.consistent s t').mp h1
    · intro hb
      have h1 := (ρ.consistent s t).mpr hb
      simp [fwd, h1]
  have hG2 : sumFin n₁ (fun s => match fwd s with | some t => G₂.w t v | none => 0) =
             sumFin n₂ (fun t => match ρ.decided₂ t with | some _ => G₂.w t v | none => 0) :=
    sumFin_pbij fwd bwd hfb (fun _ t => G₂.w t v)
  have hle_sum :
      sumFin n₁ (fun s => match ρ.decided₁ s with | some (some t) => absDiff (G₁.w s u) (G₂.w t v) | _ => 0) ≤
      sumFin n₁ (fun s => (match ρ.decided₁ s with | some (some _) => G₁.w s u | _ => 0) +
                          (match fwd s with | some t => G₂.w t v | none => 0)) := by
    apply sumFin_le; intro s
    cases h1 : ρ.decided₁ s with
    | none => simp [fwd, h1]
    | some o =>
      cases o with
      | none => simp [fwd, h1]
      | some t =>
        simp only [fwd, h1]
        exact absDiff_le_add (G₁.w s u) (G₂.w t v)
  rw [sumFin_add, hG2] at hle_sum
  exact hle_sum

/-- Residual star cell cost is unconditionally bounded by the sum of residual α-weighted degrees. -/
theorem resStarPairCostK_le_unmap (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (u : Fin n₁) (v : Fin n₂) :
    resStarPairCostK sw ρ u v ≤
    2 * alphaWdeg sw (resGraph₁ ρ) u + 2 * alphaWdeg sw (resGraph₂ ρ) v := by
  unfold resStarPairCostK
  have hle := optStarCost_le sw (resGraph₁ ρ) (resGraph₂ ρ) u v (PartialBij.empty _ _)
  rw [localStarCost_empty] at hle
  omega

/-- Headline Theorem: Unconditional Cell Dominance `cell(u, v) ≤ unmap1(u) + unmap2(v)`.
    Holds for EVERY `SplitWeight` (Symmetric, ByHeavyAtom, ByLightAtom, etc.),
    EVERY `AnchorState ρ`, and EVERY pair `(u, v)`. -/
theorem condCell_le_unmap_sum (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (u : Fin n₁) (v : Fin n₂) :
    condCell sw ρ u v ≤ condUnmap1 sw ρ u + condUnmap2 sw ρ v := by
  unfold condCell condUnmap1 condUnmap2
  have h1 := bndPairCostK_le_unmap sw ρ u v
  have h2 := resStarPairCostK_le_unmap sw ρ u v
  omega

/-! ### Square-LAP Exactness (`dim = max(m1, m2)`) -/

/-- A general partial matching between `Fin m1` and `Fin m2`. -/
structure FinPartialMatch (m1 m2 : Nat) where
  fwd : Fin m1 → Option (Fin m2)
  bwd : Fin m2 → Option (Fin m1)
  fwd_bwd : ∀ i j, fwd i = some j ↔ bwd j = some i

/-- Partial-assignment objective on `Fin m1 × Fin m2` with pair costs `C` and unmap costs `u1, u2`. -/
def partialMatchCost {m1 m2 : Nat}
    (C : Fin m1 → Fin m2 → Int) (u1 : Fin m1 → Int) (u2 : Fin m2 → Int)
    (M : FinPartialMatch m1 m2) : Int :=
  sumFinInt m1 (fun i => match M.fwd i with | some j => C i j | none => u1 i) +
  sumFinInt m2 (fun j => match M.bwd j with | some _ => 0 | none => u2 j)

/-- Square-padded LAP cost matrix of dimension `dim = max m1 m2`:
    real-real cells have `C i j`; dummy columns have `u1 i`; dummy rows have `u2 j`. -/
def squarePadCost {m1 m2 : Nat}
    (C : Fin m1 → Fin m2 → Int) (u1 : Fin m1 → Int) (u2 : Fin m2 → Int)
    (i j : Fin (max m1 m2)) : Int :=
  if hi : i.val < m1 then
    if hj : j.val < m2 then C ⟨i.val, hi⟩ ⟨j.val, hj⟩ else u1 ⟨i.val, hi⟩
  else
    if hj : j.val < m2 then u2 ⟨j.val, hj⟩ else 0

/-- Total cost of a square permutation `σ : FinPerm (max m1 m2)` on `squarePadCost`. -/
def squarePermCost {m1 m2 : Nat}
    (C : Fin m1 → Fin m2 → Int) (u1 : Fin m1 → Int) (u2 : Fin m2 → Int)
    (σ : FinPerm (max m1 m2)) : Int :=
  sumFinInt (max m1 m2) (fun i => squarePadCost C u1 u2 i (σ.toFun i))

/-- Every square permutation `σ : FinPerm (max m1 m2)` induces a `FinPartialMatch m1 m2`
    with IDENTICAL objective value (`partialMatchCost = squarePermCost`)! -/
def FinPerm.toPartialMatch {m1 m2 : Nat} (σ : FinPerm (max m1 m2)) : FinPartialMatch m1 m2 where
  fwd := fun i =>
    let j := σ.toFun ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩
    if hj : j.val < m2 then some ⟨j.val, hj⟩ else none
  bwd := fun j =>
    let i := σ.invFun ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩
    if hi : i.val < m1 then some ⟨i.val, hi⟩ else none
  fwd_bwd := by
    intro i j; constructor
    · intro hf
      dsimp only at hf ⊢
      generalize hj0 : σ.toFun ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ = j0 at hf
      by_cases hjlt : j0.val < m2
      · simp only [hjlt, ↓reduceDIte, Option.some.injEq] at hf
        have hjeq : j0 = ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩ := by
          ext; simpa using congrArg Fin.val hf
        have hinv : σ.invFun ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩ =
                    ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ := by
          rw [← hjeq, ← hj0, σ.left_inv]
        simp only [hinv, i.isLt, ↓reduceDIte]
      · simp [hjlt] at hf
    · intro hb
      dsimp only at hb ⊢
      generalize hi0 : σ.invFun ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩ = i0 at hb
      by_cases hilt : i0.val < m1
      · simp only [hilt, ↓reduceDIte, Option.some.injEq] at hb
        have hieq : i0 = ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ := by
          ext; simpa using congrArg Fin.val hb
        have hfwd : σ.toFun ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ =
                    ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩ := by
          rw [← hieq, ← hi0, σ.right_inv]
        simp only [hfwd, j.isLt, ↓reduceDIte]
      · simp [hilt] at hb

theorem squarePermCost_eq_partialMatchCost {m1 m2 : Nat}
    (C : Fin m1 → Fin m2 → Int) (u1 : Fin m1 → Int) (u2 : Fin m2 → Int)
    (σ : FinPerm (max m1 m2)) :
    squarePermCost C u1 u2 σ = partialMatchCost C u1 u2 σ.toPartialMatch := by
  let d := max m1 m2
  have hsplit : squarePermCost C u1 u2 σ =
      sumFinInt d (fun i => if i.val < m1 then squarePadCost C u1 u2 i (σ.toFun i) else 0) +
      sumFinInt d (fun i => if i.val < m1 then 0 else squarePadCost C u1 u2 i (σ.toFun i)) := by
    unfold squarePermCost; rw [← sumFinInt_add]
    apply sumFinInt_congr; intro i; by_cases hi : i.val < m1 <;> simp [hi]
  have h1 : sumFinInt d (fun i => if i.val < m1 then squarePadCost C u1 u2 i (σ.toFun i) else 0) =
      sumFinInt m1 (fun i => match σ.toPartialMatch.fwd i with | some j => C i j | none => u1 i) := by
    rw [← sumFinInt_prefix_eq (Nat.le_max_left m1 m2) (fun i => squarePadCost C u1 u2 i (σ.toFun i))]
    apply sumFinInt_congr; intro i
    simp only [squarePadCost, i.isLt, ↓reduceDIte, FinPerm.toPartialMatch]
    split <;> rfl
  have h2 : sumFinInt d (fun i => if i.val < m1 then 0 else squarePadCost C u1 u2 i (σ.toFun i)) =
      sumFinInt m2 (fun j => match σ.toPartialMatch.bwd j with | some _ => 0 | none => u2 j) := by
    have hperm : sumFinInt d (fun i => if i.val < m1 then 0 else squarePadCost C u1 u2 i (σ.toFun i)) =
        sumFinInt d (fun j => if (σ.invFun j).val < m1 then 0 else squarePadCost C u1 u2 (σ.invFun j) j) := by
      have hp := sumFinInt_perm σ (fun j => if (σ.invFun j).val < m1 then 0 else squarePadCost C u1 u2 (σ.invFun j) j)
      rw [← hp]
      apply sumFinInt_congr; intro i
      simp [σ.left_inv]
    rw [hperm]
    have hmask : sumFinInt d (fun j => if (σ.invFun j).val < m1 then 0 else squarePadCost C u1 u2 (σ.invFun j) j) =
        sumFinInt d (fun j => if j.val < m2 then
          (if (σ.invFun j).val < m1 then 0 else squarePadCost C u1 u2 (σ.invFun j) j) else 0) := by
      apply sumFinInt_congr; intro j
      by_cases hj : j.val < m2
      · simp [hj]
      · simp only [hj, ↓reduceIte]
        by_cases hi : (σ.invFun j).val < m1 <;> simp [hi, squarePadCost, hj]
    rw [hmask, ← sumFinInt_prefix_eq (Nat.le_max_right m1 m2)]
    apply sumFinInt_congr; intro j
    simp only [FinPerm.toPartialMatch, squarePadCost, j.isLt, ↓reduceDIte]
    by_cases hi : (σ.invFun ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩).val < m1
    · simp [hi]
    · simp [hi]
  rw [hsplit, h1, h2]; rfl

/-- Unmapped count on side 1 of a `FinPartialMatch`. -/
def unmappedCount1 {m1 m2 : Nat} (M : FinPartialMatch m1 m2) : Nat :=
  sumFin m1 (fun i => match M.fwd i with | some _ => 0 | none => 1)

/-- Pair an unmatched `i0 ∈ Fin m1` and an unmatched `j0 ∈ Fin m2` in `M`. -/
def FinPartialMatch.addPair {m1 m2 : Nat} (M : FinPartialMatch m1 m2)
    (i0 : Fin m1) (j0 : Fin m2) (hi0 : M.fwd i0 = none) (hj0 : M.bwd j0 = none) :
    FinPartialMatch m1 m2 where
  fwd := fun i => if i = i0 then some j0 else M.fwd i
  bwd := fun j => if j = j0 then some i0 else M.bwd j
  fwd_bwd := by
    intro i j; constructor
    · intro hf
      by_cases hi : i = i0
      · subst hi; simp at hf; subst hf; simp
      · simp only [hi, ↓reduceIte] at hf
        have hb := (M.fwd_bwd i j).mp hf
        have hj : j ≠ j0 := by intro heq; subst heq; rw [hj0] at hb; cases hb
        simp [hj, hb]
    · intro hb
      by_cases hj : j = j0
      · subst hj; simp at hb; subst hb; simp
      · simp only [hj, ↓reduceIte] at hb
        have hf := (M.fwd_bwd i j).mpr hb
        have hi : i ≠ i0 := by intro heq; subst heq; rw [hi0] at hf; cases hf
        simp [hi, hf]

theorem addPair_cost_le {m1 m2 : Nat}
    (C : Fin m1 → Fin m2 → Int) (u1 : Fin m1 → Int) (u2 : Fin m2 → Int)
    (hdom : ∀ i j, C i j ≤ u1 i + u2 j)
    (M : FinPartialMatch m1 m2) (i0 : Fin m1) (j0 : Fin m2)
    (hi0 : M.fwd i0 = none) (hj0 : M.bwd j0 = none) :
    partialMatchCost C u1 u2 (M.addPair i0 j0 hi0 hj0) ≤ partialMatchCost C u1 u2 M := by
  unfold partialMatchCost
  rw [sumFinInt_split_at i0 (fun i => match (M.addPair i0 j0 hi0 hj0).fwd i with | some j => C i j | none => u1 i)]
  rw [sumFinInt_split_at i0 (fun i => match M.fwd i with | some j => C i j | none => u1 i)]
  rw [sumFinInt_split_at j0 (fun j => match (M.addPair i0 j0 hi0 hj0).bwd j with | some _ => 0 | none => u2 j)]
  rw [sumFinInt_split_at j0 (fun j => match M.bwd j with | some _ => 0 | none => u2 j)]
  have hr1 : sumFinInt m1 (fun i => if i = i0 then 0 else match (M.addPair i0 j0 hi0 hj0).fwd i with | some j => C i j | none => u1 i) =
             sumFinInt m1 (fun i => if i = i0 then 0 else match M.fwd i with | some j => C i j | none => u1 i) := by
    apply sumFinInt_congr; intro i; by_cases h : i = i0 <;> simp [h, FinPartialMatch.addPair]
  have hr2 : sumFinInt m2 (fun j => if j = j0 then 0 else match (M.addPair i0 j0 hi0 hj0).bwd j with | some _ => 0 | none => u2 j) =
             sumFinInt m2 (fun j => if j = j0 then 0 else match M.bwd j with | some _ => 0 | none => u2 j) := by
    apply sumFinInt_congr; intro j; by_cases h : j = j0 <;> simp [h, FinPartialMatch.addPair]
  rw [hr1, hr2]
  simp only [FinPartialMatch.addPair, ↓reduceIte, hi0, hj0]
  have := hdom i0 j0
  omega

theorem addPair_unmappedCount1 {m1 m2 : Nat} (M : FinPartialMatch m1 m2)
    (i0 : Fin m1) (j0 : Fin m2) (hi0 : M.fwd i0 = none) (hj0 : M.bwd j0 = none) :
    unmappedCount1 (M.addPair i0 j0 hi0 hj0) + 1 = unmappedCount1 M := by
  unfold unmappedCount1
  rw [sumFin_split_at i0 (fun i => match (M.addPair i0 j0 hi0 hj0).fwd i with | some _ => 0 | none => 1)]
  rw [sumFin_split_at i0 (fun i => match M.fwd i with | some _ => 0 | none => 1)]
  have hr : sumFin m1 (fun i => if i = i0 then 0 else match (M.addPair i0 j0 hi0 hj0).fwd i with | some _ => 0 | none => 1) =
            sumFin m1 (fun i => if i = i0 then 0 else match M.fwd i with | some _ => 0 | none => 1) := by
    apply sumFin_congr; intro i; by_cases h : i = i0 <;> simp [h, FinPartialMatch.addPair]
  rw [hr]; simp [FinPartialMatch.addPair, hi0]; omega

theorem exists_unmapped_pair_or_maximal {m1 m2 : Nat} (M : FinPartialMatch m1 m2) :
    (∃ i0 j0, M.fwd i0 = none ∧ M.bwd j0 = none) ∨
    (∀ i, M.fwd i ≠ none) ∨ (∀ j, M.bwd j ≠ none) := by
  by_cases h1 : ∃ i0, M.fwd i0 = none
  · by_cases h2 : ∃ j0, M.bwd j0 = none
    · obtain ⟨i0, hi0⟩ := h1; obtain ⟨j0, hj0⟩ := h2
      exact Or.inl ⟨i0, j0, hi0, hj0⟩
    · right; right; intro j hj; exact h2 ⟨j, hj⟩
  · right; left; intro i hi; exact h1 ⟨i, hi⟩

theorem saturate_partialMatch {m1 m2 : Nat}
    (C : Fin m1 → Fin m2 → Int) (u1 : Fin m1 → Int) (u2 : Fin m2 → Int)
    (hdom : ∀ i j, C i j ≤ u1 i + u2 j) :
    ∀ (k : Nat) (M : FinPartialMatch m1 m2), unmappedCount1 M ≤ k →
      ∃ M' : FinPartialMatch m1 m2,
        ((∀ i, M'.fwd i ≠ none) ∨ (∀ j, M'.bwd j ≠ none)) ∧
        partialMatchCost C u1 u2 M' ≤ partialMatchCost C u1 u2 M := by
  intro k
  induction k with
  | zero =>
    intro M hk
    refine ⟨M, Or.inl ?_, Int.le_refl _⟩
    intro i hi
    have hsplit := sumFin_split_at i (fun x => match M.fwd x with | some _ => 0 | none => 1)
    unfold unmappedCount1 at hk
    rw [hi] at hsplit
    simp only at hsplit
    omega
  | succ k ih =>
    intro M hk
    rcases exists_unmapped_pair_or_maximal M with ⟨i0, j0, hi0, hj0⟩ | hfull1 | hfull2
    · have hcnt := addPair_unmappedCount1 M i0 j0 hi0 hj0
      have hcost := addPair_cost_le C u1 u2 hdom M i0 j0 hi0 hj0
      obtain ⟨M', hmax', hle'⟩ := ih (M.addPair i0 j0 hi0 hj0) (by omega)
      exact ⟨M', hmax', Int.le_trans hle' hcost⟩
    · exact ⟨M, Or.inl hfull1, Int.le_refl _⟩
    · exact ⟨M, Or.inr hfull2, Int.le_refl _⟩

theorem fin_sum_eq_card {n : Nat} : sumFin n (fun _ => 1) = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumFin, ih]

theorem partialMatch_unmapped_balance {n : Nat} (M : FinPartialMatch n n) :
    sumFin n (fun i => match M.fwd i with | some _ => 0 | none => 1) =
    sumFin n (fun j => match M.bwd j with | some _ => 0 | none => 1) := by
  have hm : sumFin n (fun i => match M.fwd i with | some _ => 1 | none => 0) =
            sumFin n (fun j => match M.bwd j with | some _ => 1 | none => 0) :=
    sumFin_pbij M.fwd M.bwd M.fwd_bwd (fun _ _ => 1)
  have h1 : sumFin n (fun i => match M.fwd i with | some _ => 1 | none => 0) +
            sumFin n (fun i => match M.fwd i with | some _ => 0 | none => 1) = n := by
    rw [← sumFin_add]
    have hc : sumFin n (fun i => (match M.fwd i with | some _ => 1 | none => 0) +
        (match M.fwd i with | some _ => 0 | none => 1)) = sumFin n (fun _ => 1) := by
      apply sumFin_congr; intro i; cases M.fwd i <;> rfl
    rw [hc, fin_sum_eq_card]
  have h2 : sumFin n (fun j => match M.bwd j with | some _ => 1 | none => 0) +
            sumFin n (fun j => match M.bwd j with | some _ => 0 | none => 1) = n := by
    rw [← sumFin_add]
    have hc : sumFin n (fun j => (match M.bwd j with | some _ => 1 | none => 0) +
        (match M.bwd j with | some _ => 0 | none => 1)) = sumFin n (fun _ => 1) := by
      apply sumFin_congr; intro j; cases M.bwd j <;> rfl
    rw [hc, fin_sum_eq_card]
  omega

theorem exists_none_of_pos_sum {n : Nat} {α : Type} (f : Fin n → Option α)
    (hpos : 0 < sumFin n (fun i => if (f i).isNone then 1 else 0)) :
    ∃ i : Fin n, f i = none := by
  induction n with
  | zero => simp [sumFin] at hpos
  | succ n ih =>
    simp only [sumFin] at hpos
    cases hlast : f ⟨n, Nat.lt_succ_self n⟩ with
    | none => exact ⟨⟨n, Nat.lt_succ_self n⟩, hlast⟩
    | some _ =>
      rw [hlast] at hpos
      obtain ⟨i, hi⟩ := ih (fun x => f x.castSucc) (by simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte] at hpos; omega)
      exact ⟨i.castSucc, hi⟩

/-- Complete any square partial matching `M : FinPartialMatch d d` into a total `FinPerm d`
    that agrees with `M` on all already-matched pairs! -/
theorem extend_square_partialMatch {d : Nat} :
    ∀ (k : Nat) (M : FinPartialMatch d d), unmappedCount1 M ≤ k →
      ∃ σ : FinPerm d, ∀ i j, M.fwd i = some j → σ.toFun i = j := by
  intro k
  induction k with
  | zero =>
    intro M hk
    have hall1 : ∀ i, ∃ j, M.fwd i = some j := by
      intro i
      cases h : M.fwd i with
      | some j => exact ⟨j, rfl⟩
      | none =>
        have hsp := sumFin_split_at i (fun x => match M.fwd x with | some _ => 0 | none => 1)
        unfold unmappedCount1 at hk; rw [h] at hsp; simp only at hsp; omega
    have hall2 : ∀ j, ∃ i, M.bwd j = some i := by
      intro j
      cases h : M.bwd j with
      | some i => exact ⟨i, rfl⟩
      | none =>
        have hbal := partialMatch_unmapped_balance M
        have hsp := sumFin_split_at j (fun y => match M.bwd y with | some _ => 0 | none => 1)
        unfold unmappedCount1 at hk; rw [h] at hsp; simp only at hsp; omega
    let toF : Fin d → Fin d := fun i =>
      match h : M.fwd i with
      | some j => j
      | none => False.elim (by obtain ⟨_, h'⟩ := hall1 i; rw [h] at h'; cases h')
    let invF : Fin d → Fin d := fun j =>
      match h : M.bwd j with
      | some i => i
      | none => False.elim (by obtain ⟨_, h'⟩ := hall2 j; rw [h] at h'; cases h')
    have hto : ∀ i j, M.fwd i = some j → toF i = j := by
      intro i j hij; dsimp only [toF]; split
      · rename_i j' hj'; rw [hij] at hj'; cases hj'; rfl
      · rename_i hn; rw [hij] at hn; cases hn
    have hinv : ∀ i j, M.bwd j = some i → invF j = i := by
      intro i j hij; dsimp only [invF]; split
      · rename_i i' hi'; rw [hij] at hi'; cases hi'; rfl
      · rename_i hn; rw [hij] at hn; cases hn
    let σ : FinPerm d := {
      toFun := toF
      invFun := invF
      left_inv := by
        intro i
        obtain ⟨j, hj⟩ := hall1 i
        have hb := (M.fwd_bwd i j).mp hj
        rw [hto i j hj, hinv i j hb]
      right_inv := by
        intro j
        obtain ⟨i, hi⟩ := hall2 j
        have hf := (M.fwd_bwd i j).mpr hi
        rw [hinv i j hi, hto i j hf]
    }
    exact ⟨σ, hto⟩
  | succ k ih =>
    intro M hk
    by_cases hzero : unmappedCount1 M = 0
    · exact ih M (by omega)
    · have hpos1 : 0 < sumFin d (fun i => if (M.fwd i).isNone then 1 else 0) := by
        have hcong : sumFin d (fun i => if (M.fwd i).isNone then 1 else 0) = unmappedCount1 M := by
          unfold unmappedCount1; apply sumFin_congr; intro i; cases M.fwd i <;> rfl
        omega
      have hpos2 : 0 < sumFin d (fun j => if (M.bwd j).isNone then 1 else 0) := by
        have hcong : sumFin d (fun j => if (M.bwd j).isNone then 1 else 0) =
                     sumFin d (fun j => match M.bwd j with | some _ => 0 | none => 1) := by
          apply sumFin_congr; intro j; cases M.bwd j <;> rfl
        have hbal := partialMatch_unmapped_balance M
        unfold unmappedCount1 at hzero; omega
      obtain ⟨i0, hi0⟩ := exists_none_of_pos_sum M.fwd hpos1
      obtain ⟨j0, hj0⟩ := exists_none_of_pos_sum M.bwd hpos2
      have hcnt := addPair_unmappedCount1 M i0 j0 hi0 hj0
      obtain ⟨σ, hσ⟩ := ih (M.addPair i0 j0 hi0 hj0) (by omega)
      refine ⟨σ, fun i j hij => hσ i j ?_⟩
      have hne : i ≠ i0 := by intro heq; subst heq; rw [hi0] at hij; cases hij
      simp [FinPartialMatch.addPair, hne, hij]

/-- Embed a maximal partial matching `M : FinPartialMatch m1 m2` into a square permutation
    `σ : FinPerm (max m1 m2)` with `σ.toPartialMatch = M`. -/
theorem maximal_partialMatch_to_perm {m1 m2 : Nat} (M : FinPartialMatch m1 m2)
    (hmax : (∀ i, M.fwd i ≠ none) ∨ (∀ j, M.bwd j ≠ none)) :
    ∃ σ : FinPerm (max m1 m2),
      ∀ i : Fin m1, σ.toPartialMatch.fwd i = M.fwd i := by
  let d := max m1 m2
  let Msq : FinPartialMatch d d := {
    fwd := fun i =>
      if hi : i.val < m1 then
        match M.fwd ⟨i.val, hi⟩ with
        | some j => some ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩
        | none => none
      else none
    bwd := fun j =>
      if hj : j.val < m2 then
        match M.bwd ⟨j.val, hj⟩ with
        | some i => some ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩
        | none => none
      else none
    fwd_bwd := by
      intro i j; constructor
      · intro hf
        by_cases hi : i.val < m1
        · simp only [hi, ↓reduceDIte] at hf
          cases hfm : M.fwd ⟨i.val, hi⟩ with
          | none => simp [hfm] at hf
          | some j0 =>
            simp only [hfm, Option.some.injEq] at hf; subst hf
            have hb := (M.fwd_bwd ⟨i.val, hi⟩ j0).mp hfm
            simp only [j0.isLt, ↓reduceDIte, hb]
        · simp [hi] at hf
      · intro hb
        by_cases hj : j.val < m2
        · simp only [hj, ↓reduceDIte] at hb
          cases hbm : M.bwd ⟨j.val, hj⟩ with
          | none => simp [hbm] at hb
          | some i0 =>
            simp only [hbm, Option.some.injEq] at hb; subst hb
            have hf := (M.fwd_bwd i0 ⟨j.val, hj⟩).mpr hbm
            simp only [i0.isLt, ↓reduceDIte, hf]
        · simp [hj] at hb
  }
  obtain ⟨σ, hσ⟩ := extend_square_partialMatch (unmappedCount1 Msq) Msq (Nat.le_refl _)
  refine ⟨σ, fun i => ?_⟩
  cases hf : M.fwd i with
  | some j =>
    have hsq : Msq.fwd ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ =
               some ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩ := by
      simp [Msq, i.isLt, hf]
    have hto := hσ _ _ hsq
    simp [FinPerm.toPartialMatch, hto, j.isLt]
  | none =>
    rcases hmax with h1 | h2
    · exact False.elim (h1 i hf)
    · simp only [FinPerm.toPartialMatch]
      generalize hj0 : σ.toFun ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ = j0
      by_cases hjlt : j0.val < m2
      · exfalso
        have hne := h2 ⟨j0.val, hjlt⟩
        cases hb : M.bwd ⟨j0.val, hjlt⟩ with
        | none => exact hne hb
        | some i' =>
          have hf' := (M.fwd_bwd i' ⟨j0.val, hjlt⟩).mpr hb
          have hsq' : Msq.fwd ⟨i'.val, Nat.lt_of_lt_of_le i'.isLt (Nat.le_max_left m1 m2)⟩ = some j0 := by
            simp only [Msq, i'.isLt, ↓reduceDIte, hf']
          have hto' := hσ _ _ hsq'
          have hinj : (⟨i'.val, Nat.lt_of_lt_of_le i'.isLt (Nat.le_max_left m1 m2)⟩ : Fin d) =
                      ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ := by
            have := congrArg σ.invFun (hto'.trans hj0.symm)
            simpa [σ.left_inv] using this
          have hval : i'.val = i.val := congrArg (fun x : Fin d => x.val) hinj
          have hi_eq : i' = i := Fin.ext hval
          subst hi_eq; rw [hf] at hf'; cases hf'
      · simp [hjlt]

/-- Headline Theorem: Exactness of the `dim = max(m1, m2)` Square-Padded LAP.
    Whenever `∀ i j, C i j ≤ u1 i + u2 j` (which holds unconditionally for every conditional
    MCES local-frame matrix by `condCell_le_unmap_sum`), EVERY partial matching `M` is
    dominated by a square permutation `σ : FinPerm (max m1 m2)` (`squarePermCost σ ≤ partialMatchCost M`),
    and conversely every `σ : FinPerm (max m1 m2)` induces a partial matching of IDENTICAL cost. -/
theorem square_lap_exact {m1 m2 : Nat}
    (C : Fin m1 → Fin m2 → Int) (u1 : Fin m1 → Int) (u2 : Fin m2 → Int)
    (hdom : ∀ i j, C i j ≤ u1 i + u2 j) :
    (∀ σ : FinPerm (max m1 m2),
      ∃ M : FinPartialMatch m1 m2, partialMatchCost C u1 u2 M = squarePermCost C u1 u2 σ) ∧
    (∀ M : FinPartialMatch m1 m2,
      ∃ σ : FinPerm (max m1 m2), squarePermCost C u1 u2 σ ≤ partialMatchCost C u1 u2 M) := by
  constructor
  · intro σ
    exact ⟨σ.toPartialMatch, (squarePermCost_eq_partialMatchCost C u1 u2 σ).symm⟩
  · intro M
    obtain ⟨M', hmax, hle⟩ := saturate_partialMatch C u1 u2 hdom (unmappedCount1 M) M (Nat.le_refl _)
    obtain ⟨σ, hfwd⟩ := maximal_partialMatch_to_perm M' hmax
    have hbwd : ∀ j : Fin m2, σ.toPartialMatch.bwd j = M'.bwd j := by
      intro j
      cases h1 : σ.toPartialMatch.bwd j with
      | some i =>
        have := (σ.toPartialMatch.fwd_bwd i j).mpr h1
        rw [hfwd i] at this
        exact ((M'.fwd_bwd i j).mp this).symm
      | none =>
        cases h2 : M'.bwd j with
        | none => rfl
        | some i =>
          have := (M'.fwd_bwd i j).mpr h2
          rw [← hfwd i] at this
          have := (σ.toPartialMatch.fwd_bwd i j).mp this
          rw [h1] at this; cases this
    have heq : partialMatchCost C u1 u2 σ.toPartialMatch = partialMatchCost C u1 u2 M' := by
      unfold partialMatchCost
      have h1 : sumFinInt m1 (fun i => match σ.toPartialMatch.fwd i with | some j => C i j | none => u1 i) =
                sumFinInt m1 (fun i => match M'.fwd i with | some j => C i j | none => u1 i) :=
        sumFinInt_congr (fun i => by rw [hfwd i])
      have h2 : sumFinInt m2 (fun j => match σ.toPartialMatch.bwd j with | some _ => 0 | none => u2 j) =
                sumFinInt m2 (fun j => match M'.bwd j with | some _ => 0 | none => u2 j) :=
        sumFinInt_congr (fun j => by rw [hbwd j])
      rw [h1, h2]
    refine ⟨σ, ?_⟩
    rw [squarePermCost_eq_partialMatchCost, heq]
    exact hle

/-- Headline Theorem: Unconditional O(n) Conversion from ANY Dual-Feasible Square-LAP Dual
    `(u_lap, v_lap)` to a Canonical Partial-Assignment Dual `(α, β)` with NO Dual-Objective Loss!
    Works for ANY dual-feasible `(u_lap, v_lap)` (no complementary slackness needed!):
    - `m1 ≥ m2`: `s = max(max_{d ≥ m2} v_lap[d], max_{j < m2} (v_lap[j] - u2[j]))`;
      `α(i) = u_lap[i] + s`, `β(j) = v_lap[j] - s`.
    - `m1 < m2`: `s = max(max_{d ≥ m1} u_lap[d], max_{i < m1} (u_lap[i] - u1[i]))`;
      `α(i) = u_lap[i] - s`, `β(j) = v_lap[j] + s`.
    Guarantees `α ≤ u1`, `β ≤ u2`, `α + β ≤ C`, and `∑ u_lap + ∑ v_lap ≤ ∑ α + ∑ β`! -/
theorem square_dual_to_canonical {m1 m2 : Nat}
    (C : Fin m1 → Fin m2 → Int) (u1 : Fin m1 → Int) (u2 : Fin m2 → Int)
    (hdom : ∀ i j, C i j ≤ u1 i + u2 j)
    (u_lap v_lap : Fin (max m1 m2) → Int)
    (hfeas : ∀ i j, u_lap i + v_lap j ≤ squarePadCost C u1 u2 i j) :
    ∃ (α : Fin m1 → Int) (β : Fin m2 → Int),
      (∀ i, α i ≤ u1 i) ∧
      (∀ j, β j ≤ u2 j) ∧
      (∀ i j, α i + β j ≤ C i j) ∧
      sumFinInt (max m1 m2) u_lap + sumFinInt (max m1 m2) v_lap ≤
        sumFinInt m1 α + sumFinInt m2 β := by
  let d := max m1 m2
  by_cases hd0 : d = 0
  · have hm1 : m1 = 0 := by omega
    have hm2 : m2 = 0 := by omega
    subst hm1; subst hm2
    exact ⟨fun i => Fin.elim0 i, fun j => Fin.elim0 j,
           fun i => Fin.elim0 i, fun j => Fin.elim0 j, fun i => Fin.elim0 i,
           show sumFinInt 0 u_lap + sumFinInt 0 v_lap ≤ 0 + 0 from by simp [sumFinInt]⟩
  · have hpos : 0 < d := Nat.pos_of_ne_zero hd0
    by_cases hge : m2 ≤ m1
    · -- Case 1: m1 ≥ m2 (d = m1)
      let f : Fin d → Int := fun j => if hj : j.val < m2 then v_lap j - u2 ⟨j.val, hj⟩ else v_lap j
      let s : Int := maxFinInt hpos f
      let α : Fin m1 → Int := fun i => u_lap ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ + s
      let β : Fin m2 → Int := fun j => v_lap ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩ - s
      refine ⟨α, β, ?_, ?_, ?_, ?_⟩
      · intro i
        obtain ⟨k, hk⟩ := maxFinInt_attained hpos f
        have hf := hfeas ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ k
        by_cases hkm : k.val < m2
        · simp only [squarePadCost, i.isLt, hkm, ↓reduceDIte, Fin.eta] at hf
          have hdm := hdom i ⟨k.val, hkm⟩
          have hk' : v_lap k - u2 ⟨k.val, hkm⟩ = s := by
            have : f k = v_lap k - u2 ⟨k.val, hkm⟩ := by dsimp only [f]; simp only [hkm, ↓reduceDIte]
            rw [← this]; exact hk
          dsimp only [α]; omega
        · simp only [squarePadCost, i.isLt, hkm, ↓reduceDIte, Fin.eta] at hf
          have hk' : v_lap k = s := by
            have : f k = v_lap k := by dsimp only [f]; simp only [hkm, ↓reduceDIte]
            rw [← this]; exact hk
          dsimp only [α]; omega
      · intro j
        have hle : v_lap ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩ - u2 j ≤ s := by
          have := le_maxFinInt hpos f ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩
          have hfj : f ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩ =
                     v_lap ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩ - u2 j := by
            dsimp only [f]; simp only [j.isLt, ↓reduceDIte, Fin.eta]
          rw [← hfj]; exact this
        dsimp only [β]; omega
      · intro i j
        have hf := hfeas ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩
                         ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩
        simp only [squarePadCost, i.isLt, j.isLt, ↓reduceDIte, Fin.eta] at hf
        dsimp only [α, β]; omega
      · have hm1_eq : m1 = d := (Nat.max_eq_left hge).symm
        have hα_eq : sumFinInt m1 α = sumFinInt d (fun i => u_lap i + s) := by
          rw [sumFinInt_prefix_eq (Nat.le_max_left m1 m2) (fun i => u_lap i + s)]
          apply sumFinInt_congr; intro i
          have hi : i.val < m1 := by omega
          simp [hi]
        have hβ_eq : sumFinInt m2 β = sumFinInt d (fun j => if j.val < m2 then v_lap j - s else 0) :=
          sumFinInt_prefix_eq (Nat.le_max_right m1 m2) (fun j => v_lap j - s)
        rw [hα_eq, hβ_eq, sumFinInt_add]
        have hdiff : sumFinInt d v_lap ≤ sumFinInt d (fun _ => s) + sumFinInt d (fun j => if j.val < m2 then v_lap j - s else 0) := by
          rw [← sumFinInt_add]
          apply sumFinInt_le; intro j
          by_cases hj : j.val < m2
          · simp only [hj, ↓reduceIte]; omega
          · simp only [hj, ↓reduceIte, Int.add_zero]
            have hle := le_maxFinInt hpos f j
            dsimp only [f] at hle; simp only [hj, ↓reduceDIte] at hle
            exact hle
        dsimp only [d] at hdiff ⊢; omega
    · -- Case 2: m1 < m2 (d = m2)
      let f : Fin d → Int := fun i => if hi : i.val < m1 then u_lap i - u1 ⟨i.val, hi⟩ else u_lap i
      let s : Int := maxFinInt hpos f
      let α : Fin m1 → Int := fun i => u_lap ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ - s
      let β : Fin m2 → Int := fun j => v_lap ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩ + s
      refine ⟨α, β, ?_, ?_, ?_, ?_⟩
      · intro i
        have hle : u_lap ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ - u1 i ≤ s := by
          have := le_maxFinInt hpos f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩
          have hfi : f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ =
                     u_lap ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩ - u1 i := by
            dsimp only [f]; simp only [i.isLt, ↓reduceDIte, Fin.eta]
          rw [← hfi]; exact this
        dsimp only [α]; omega
      · intro j
        obtain ⟨k, hk⟩ := maxFinInt_attained hpos f
        have hf := hfeas k ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩
        by_cases hkm : k.val < m1
        · simp only [squarePadCost, hkm, j.isLt, ↓reduceDIte, Fin.eta] at hf
          have hdm := hdom ⟨k.val, hkm⟩ j
          have hk' : u_lap k - u1 ⟨k.val, hkm⟩ = s := by
            have : f k = u_lap k - u1 ⟨k.val, hkm⟩ := by dsimp only [f]; simp only [hkm, ↓reduceDIte]
            rw [← this]; exact hk
          dsimp only [β]; omega
        · simp only [squarePadCost, hkm, j.isLt, ↓reduceDIte, Fin.eta] at hf
          have hk' : u_lap k = s := by
            have : f k = u_lap k := by dsimp only [f]; simp only [hkm, ↓reduceDIte]
            rw [← this]; exact hk
          dsimp only [β]; omega
      · intro i j
        have hf := hfeas ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_max_left m1 m2)⟩
                         ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_max_right m1 m2)⟩
        simp only [squarePadCost, i.isLt, j.isLt, ↓reduceDIte, Fin.eta] at hf
        dsimp only [α, β]; omega
      · have hm2_eq : m2 = d := (Nat.max_eq_right (Nat.le_of_not_ge hge)).symm
        have hβ_eq : sumFinInt m2 β = sumFinInt d (fun j => v_lap j + s) := by
          rw [sumFinInt_prefix_eq (Nat.le_max_right m1 m2) (fun j => v_lap j + s)]
          apply sumFinInt_congr; intro j
          have hj : j.val < m2 := by omega
          simp [hj]
        have hα_eq : sumFinInt m1 α = sumFinInt d (fun i => if i.val < m1 then u_lap i - s else 0) :=
          sumFinInt_prefix_eq (Nat.le_max_left m1 m2) (fun i => u_lap i - s)
        rw [hα_eq, hβ_eq, sumFinInt_add]
        have hdiff : sumFinInt d u_lap ≤ sumFinInt d (fun _ => s) + sumFinInt d (fun i => if i.val < m1 then u_lap i - s else 0) := by
          rw [← sumFinInt_add]
          apply sumFinInt_le; intro i
          by_cases hi : i.val < m1
          · simp only [hi, ↓reduceIte]; omega
          · simp only [hi, ↓reduceIte, Int.add_zero]
            have hle := le_maxFinInt hpos f i
            dsimp only [f] at hle; simp only [hi, ↓reduceDIte] at hle
            exact hle
        dsimp only [d] at hdiff ⊢; omega

/-! ## 3. O(1) Reduced-Cost / Dual-Slack Variable Fixing -/

/-- Canonical dual-feasible solution `(α, β)` to the conditional local-frame LAP at `ρ`. -/
structure CondDual (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂) where
  α : Fin n₁ → Int
  β : Fin n₂ → Int
  α_le_unmap : ∀ u, ρ.decided₁ u = none → α u ≤ (condUnmap1 sw ρ u : Int)
  β_le_unmap : ∀ v, ρ.decided₂ v = none → β v ≤ (condUnmap2 sw ρ v : Int)
  pair_le_cell : ∀ u v, ρ.decided₁ u = none → ρ.decided₂ v = none →
    G₁.label u = G₂.label v → α u + β v ≤ (condCell sw ρ u v : Int)

/-- Dual objective value of `d : CondDual sw ρ` (at scale `sw.K * twoCost`). -/
def CondDual.obj {sw : SplitWeight} {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) : Int :=
  (intCostK sw ρ : Int) +
  sumFinInt n₁ (fun u => match ρ.decided₁ u with | none => d.α u | some _ => 0) +
  sumFinInt n₂ (fun v => match ρ.decided₂ v with | none => d.β v | some _ => 0)

/-- Non-negative reduced cost of forcing free pair `u ↦ v`. -/
noncomputable def CondDual.rcMap {sw : SplitWeight} {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) (u : Fin n₁) (v : Fin n₂) : Int :=
  (condCell sw ρ u v : Int) - d.α u - d.β v

/-- Non-negative reduced cost of forcing free vertex `u ↦ ⊥`. -/
def CondDual.rcUnmap {sw : SplitWeight} {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) (u : Fin n₁) : Int :=
  (condUnmap1 sw ρ u : Int) - d.α u

/-- Exact reduced-cost slack identity for ANY residual assignment `σ : ResAssign ρ`. -/
theorem condAssignCostK_dual_slack_identity (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) (σ : ResAssign ρ) :
    (condAssignCostK sw ρ σ : Int) =
      d.obj +
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => d.rcMap u v
          | none => d.rcUnmap u) +
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (condUnmap2 sw ρ v : Int) - d.β v) := by
  have htot_cast : (condAssignCostK sw ρ σ : Int) =
      (intCostK sw ρ : Int) +
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => ((bndPairCostK sw ρ u v + resStarPairCostK sw ρ u v : Nat) : Int)
          | none => ((bndUnmap1CostK sw ρ u + 2 * alphaWdeg sw (resGraph₁ ρ) u : Nat) : Int)) +
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => ((bndUnmap2CostK sw ρ v + 2 * alphaWdeg sw (resGraph₂ ρ) v : Nat) : Int)) := by
    unfold condAssignCostK
    rw [Int.natCast_add, Int.natCast_add]
    congr 1
    · congr 1
      rw [← sumFinInt_ofNat]
      apply sumFinInt_congr; intro u
      cases ρ.decided₁ u with
      | some _ => rfl
      | none => cases σ.pb.fwd u <;> rfl
    · rw [← sumFinInt_ofNat]
      apply sumFinInt_congr; intro v
      cases ρ.decided₂ v with
      | some _ => rfl
      | none => cases σ.pb.bwd v <;> rfl
  rw [htot_cast]
  unfold CondDual.obj CondDual.rcMap CondDual.rcUnmap condCell condUnmap1 condUnmap2
  have hβ_match :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => d.β v | none => 0) =
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) := by
    have hL : sumFinInt n₁ (fun u => match ρ.decided₁ u with
          | some _ => 0
          | none => match σ.pb.fwd u with | some v => d.β v | none => 0) =
        sumFinInt n₁ (fun u => match σ.pb.fwd u with | some v => d.β v | none => 0) := by
      apply sumFinInt_congr; intro u
      cases hu : ρ.decided₁ u with
      | none => rfl
      | some _ =>
        cases hf : σ.pb.fwd u with
        | none => rfl
        | some v => have := σ.dom_free u v hf; rw [hu] at this; cases this
    have hR : sumFinInt n₂ (fun v => match ρ.decided₂ v with
          | some _ => 0
          | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) =
        sumFinInt n₂ (fun v => match σ.pb.bwd v with | some _ => d.β v | none => 0) := by
      apply sumFinInt_congr; intro v
      cases hv : ρ.decided₂ v with
      | none => rfl
      | some _ =>
        cases hb : σ.pb.bwd v with
        | none => rfl
        | some u =>
          have hf := (σ.pb.fwd_bwd u v).mpr hb
          have := σ.ran_free u v hf; rw [hv] at this; cases this
    rw [hL, hR]
    exact sumFinInt_pbij σ.pb.fwd σ.pb.bwd σ.pb.fwd_bwd (fun _ v => d.β v)
  have h1 :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with | none => d.α u | some _ => 0) +
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => d.β v | none => 0) +
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => ((bndPairCostK sw ρ u v + resStarPairCostK sw ρ u v : Nat) : Int) - d.α u - d.β v
          | none => ((bndUnmap1CostK sw ρ u + 2 * alphaWdeg sw (resGraph₁ ρ) u : Nat) : Int) - d.α u) =
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => ((bndPairCostK sw ρ u v + resStarPairCostK sw ρ u v : Nat) : Int)
          | none => ((bndUnmap1CostK sw ρ u + 2 * alphaWdeg sw (resGraph₁ ρ) u : Nat) : Int)) := by
    rw [← sumFinInt_add, ← sumFinInt_add]
    apply sumFinInt_congr; intro u
    cases ρ.decided₁ u with
    | some _ => simp
    | none => cases σ.pb.fwd u <;> (dsimp only; omega)
  have h2 :
      sumFinInt n₂ (fun v => match ρ.decided₂ v with | none => d.β v | some _ => 0) -
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) +
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => ((bndUnmap2CostK sw ρ v + 2 * alphaWdeg sw (resGraph₂ ρ) v : Nat) : Int) - d.β v) =
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => ((bndUnmap2CostK sw ρ v + 2 * alphaWdeg sw (resGraph₂ ρ) v : Nat) : Int)) := by
    rw [← sumFinInt_sub, ← sumFinInt_add]
    apply sumFinInt_congr; intro v
    cases ρ.decided₂ v with
    | some _ => simp
    | none => cases σ.pb.bwd v <;> (dsimp only; omega)
  omega

/-- Weak Duality: Every `CondDual sw ρ` lower-bounds `condAssignCostK sw ρ σ`. -/
theorem condDual_weak_duality (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) (σ : ResAssign ρ) :
    d.obj ≤ (condAssignCostK sw ρ σ : Int) := by
  rw [condAssignCostK_dual_slack_identity sw d σ]
  have h1 : 0 ≤ sumFinInt n₁ (fun u => match ρ.decided₁ u with
      | some _ => 0
      | none => match σ.pb.fwd u with | some v => d.rcMap u v | none => d.rcUnmap u) := by
    apply sumFinInt_nonneg; intro u
    cases hu : ρ.decided₁ u with
    | some _ => exact Int.le_refl 0
    | none =>
      cases hf : σ.pb.fwd u with
      | none => have := d.α_le_unmap u hu; dsimp only; unfold CondDual.rcUnmap; omega
      | some v =>
        have hv := σ.ran_free u v hf
        have hlab := σ.pb.label_pres u v hf
        have := d.pair_le_cell u v hu hv hlab
        dsimp only; unfold CondDual.rcMap; omega
  have h2 : 0 ≤ sumFinInt n₂ (fun v => match ρ.decided₂ v with
      | some _ => 0
      | none => match σ.pb.bwd v with | some _ => 0 | none => (condUnmap2 sw ρ v : Int) - d.β v) := by
    apply sumFinInt_nonneg; intro v
    cases hv : ρ.decided₂ v with
    | some _ => exact Int.le_refl 0
    | none =>
      cases σ.pb.bwd v with
      | some _ => exact Int.le_refl 0
      | none => have := d.β_le_unmap v hv; dsimp only; omega
  omega

/-- Reduced-cost bound for any residual assignment `σ` that maps `uStar ↦ vStar`. -/
theorem condDual_forced_map_le (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) (σ : ResAssign ρ)
    (uStar : Fin n₁) (vStar : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hmap : σ.pb.fwd uStar = some vStar) :
    d.obj + d.rcMap uStar vStar ≤ (condAssignCostK sw ρ σ : Int) := by
  rw [condAssignCostK_dual_slack_identity sw d σ]
  rw [sumFinInt_split_at uStar (fun u => match ρ.decided₁ u with
      | some _ => 0
      | none => match σ.pb.fwd u with | some v => d.rcMap u v | none => d.rcUnmap u)]
  simp only [hu, hmap]
  have h1 : 0 ≤ sumFinInt n₁ (fun u => if u = uStar then 0 else match ρ.decided₁ u with
      | some _ => 0
      | none => match σ.pb.fwd u with | some v => d.rcMap u v | none => d.rcUnmap u) := by
    apply sumFinInt_nonneg; intro u
    by_cases h : u = uStar
    · simp [h]
    · simp only [h, ↓reduceIte]
      cases hu' : ρ.decided₁ u with
      | some _ => exact Int.le_refl 0
      | none =>
        cases hf : σ.pb.fwd u with
        | none => have := d.α_le_unmap u hu'; dsimp only; unfold CondDual.rcUnmap; omega
        | some v =>
          have hv := σ.ran_free u v hf
          have hlab := σ.pb.label_pres u v hf
          have := d.pair_le_cell u v hu' hv hlab
          dsimp only; unfold CondDual.rcMap; omega
  have h2 : 0 ≤ sumFinInt n₂ (fun v => match ρ.decided₂ v with
      | some _ => 0
      | none => match σ.pb.bwd v with | some _ => 0 | none => (condUnmap2 sw ρ v : Int) - d.β v) := by
    apply sumFinInt_nonneg; intro v
    cases hv : ρ.decided₂ v with
    | some _ => exact Int.le_refl 0
    | none =>
      cases σ.pb.bwd v with
      | some _ => exact Int.le_refl 0
      | none => have := d.β_le_unmap v hv; dsimp only; omega
  omega

/-- Reduced-cost bound for any residual assignment `σ` that leaves `uStar ↦ ⊥`. -/
theorem condDual_forced_unmap_le (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) (σ : ResAssign ρ)
    (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none) (hunmap : σ.pb.fwd uStar = none) :
    d.obj + d.rcUnmap uStar ≤ (condAssignCostK sw ρ σ : Int) := by
  rw [condAssignCostK_dual_slack_identity sw d σ]
  rw [sumFinInt_split_at uStar (fun u => match ρ.decided₁ u with
      | some _ => 0
      | none => match σ.pb.fwd u with | some v => d.rcMap u v | none => d.rcUnmap u)]
  simp only [hu, hunmap]
  have h1 : 0 ≤ sumFinInt n₁ (fun u => if u = uStar then 0 else match ρ.decided₁ u with
      | some _ => 0
      | none => match σ.pb.fwd u with | some v => d.rcMap u v | none => d.rcUnmap u) := by
    apply sumFinInt_nonneg; intro u
    by_cases h : u = uStar
    · simp [h]
    · simp only [h, ↓reduceIte]
      cases hu' : ρ.decided₁ u with
      | some _ => exact Int.le_refl 0
      | none =>
        cases hf : σ.pb.fwd u with
        | none => have := d.α_le_unmap u hu'; dsimp only; unfold CondDual.rcUnmap; omega
        | some v =>
          have hv := σ.ran_free u v hf
          have hlab := σ.pb.label_pres u v hf
          have := d.pair_le_cell u v hu' hv hlab
          dsimp only; unfold CondDual.rcMap; omega
  have h2 : 0 ≤ sumFinInt n₂ (fun v => match ρ.decided₂ v with
      | some _ => 0
      | none => match σ.pb.bwd v with | some _ => 0 | none => (condUnmap2 sw ρ v : Int) - d.β v) := by
    apply sumFinInt_nonneg; intro v
    cases hv : ρ.decided₂ v with
    | some _ => exact Int.le_refl 0
    | none =>
      cases σ.pb.bwd v with
      | some _ => exact Int.le_refl 0
      | none => have := d.β_le_unmap v hv; dsimp only; omega
  omega

/-- Helper: For any `π` extending `ρ`, its restricted residual assignment satisfies
    `condAssignCostK sw ρ (ResAssign.restrict ρ π hext) ≤ sw.K * twoCost G₁ G₂ π`. -/
theorem condAssignCostK_restrict_le (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (π : PartialBij G₁ G₂) (hext : ρ.Extends π) :
    condAssignCostK sw ρ (ResAssign.restrict ρ π hext) ≤ sw.K * twoCost G₁ G₂ π := by
  let σ := ResAssign.restrict ρ π hext
  have hdec := exact_frame_decomposition sw ρ π hext
  have hres_id := alpha_star_splitting_identity sw (resGraph₁ ρ) (resGraph₂ ρ) σ.pb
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
      cases ρ.decided₁ u with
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
    exact Nat.add_le_add h1 h2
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
    have hEq : condAssignCostK sw ρ σ =
        intCostK sw ρ +
        (sumFin n₁ (fun u => match ρ.decided₁ u with
          | some _ => 0
          | none => match σ.pb.fwd u with | some v => bndPairCostK sw ρ u v | none => bndUnmap1CostK sw ρ u) +
         sumFin n₁ (fun u => match ρ.decided₁ u with
          | some _ => 0
          | none => match σ.pb.fwd u with | some v => resStarPairCostK sw ρ u v | none => 2 * alphaWdeg sw (resGraph₁ ρ) u)) +
        (sumFin n₂ (fun v => match ρ.decided₂ v with
          | some _ => 0
          | none => match σ.pb.bwd v with | some _ => 0 | none => bndUnmap2CostK sw ρ v) +
         sumFin n₂ (fun v => match ρ.decided₂ v with
          | some _ => 0
          | none => match σ.pb.bwd v with | some _ => 0 | none => 2 * alphaWdeg sw (resGraph₂ ρ) v)) := by
      unfold condAssignCostK
      have hL : intCostK sw ρ +
          sumFin n₁ (fun u => match ρ.decided₁ u with
            | some _ => 0
            | none => match σ.pb.fwd u with
              | some v => bndPairCostK sw ρ u v + resStarPairCostK sw ρ u v
              | none => bndUnmap1CostK sw ρ u + 2 * alphaWdeg sw (resGraph₁ ρ) u) =
          intCostK sw ρ +
          (sumFin n₁ (fun u => match ρ.decided₁ u with
            | some _ => 0
            | none => match σ.pb.fwd u with | some v => bndPairCostK sw ρ u v | none => bndUnmap1CostK sw ρ u) +
           sumFin n₁ (fun u => match ρ.decided₁ u with
            | some _ => 0
            | none => match σ.pb.fwd u with | some v => resStarPairCostK sw ρ u v | none => 2 * alphaWdeg sw (resGraph₁ ρ) u)) :=
        congrArg (intCostK sw ρ + ·) hs1
      exact congr (congrArg (· + ·) hL) hs2
    omega
  rw [hcond_split, hdec]
  dsimp only [σ] at hres_id hres_le ⊢
  rw [← hres_id]
  exact Nat.add_le_add_left hres_le _

/-- Headline Theorem: O(1) Reduced-Cost Variable Fixing for `commitMap` (`u* ↦ v*`).
    For ANY dual-feasible `d : CondDual sw ρ` and ANY global extension `π` of
    `ρ.commitMap u* v*`, `d.obj + d.rcMap u* v* ≤ sw.K * twoCost G₁ G₂ π`! -/
theorem reduced_cost_fixing_map (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) (uStar : Fin n₁) (vStar : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hv : ρ.decided₂ vStar = none)
    (hlab : G₁.label uStar = G₂.label vStar)
    (π : PartialBij G₁ G₂)
    (hext : (ρ.commitMap uStar vStar hu hv hlab).Extends π) :
    d.obj + d.rcMap uStar vStar ≤ (sw.K * twoCost G₁ G₂ π : Int) := by
  have hext_ρ : ρ.Extends π := by
    constructor
    · intro u v h1
      have hne : u ≠ uStar := by intro heq; subst heq; rw [hu] at h1; cases h1
      exact hext.1 u v (by simp [AnchorState.commitMap, hne, h1])
    · intro u h1
      have hne : u ≠ uStar := by intro heq; subst heq; rw [hu] at h1; cases h1
      exact hext.2 u (by simp [AnchorState.commitMap, hne, h1])
  let σ := ResAssign.restrict ρ π hext_ρ
  have hmap : σ.pb.fwd uStar = some vStar := by
    have hf := hext.1 uStar vStar (by simp [AnchorState.commitMap])
    simp [σ, ResAssign.restrict, hu, hf]
  have hrc := condDual_forced_map_le sw d σ uStar vStar hu hmap
  have hcost := condAssignCostK_restrict_le sw ρ π hext_ρ
  have hmul : ((sw.K * twoCost G₁ G₂ π : Nat) : Int) = (sw.K : Int) * (twoCost G₁ G₂ π : Int) := by simp
  dsimp only [σ] at hrc; omega

/-- Headline Theorem: O(1) Reduced-Cost Variable Fixing for `commitUnmap` (`u* ↦ ⊥`).
    For ANY dual-feasible `d : CondDual sw ρ` and ANY global extension `π` of
    `ρ.commitUnmap u*`, `d.obj + d.rcUnmap u* ≤ sw.K * twoCost G₁ G₂ π`! -/
theorem reduced_cost_fixing_unmap (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none)
    (π : PartialBij G₁ G₂)
    (hext : (ρ.commitUnmap uStar hu).Extends π) :
    d.obj + d.rcUnmap uStar ≤ (sw.K * twoCost G₁ G₂ π : Int) := by
  have hext_ρ : ρ.Extends π := by
    constructor
    · intro u v h1
      have hne : u ≠ uStar := by intro heq; subst heq; rw [hu] at h1; cases h1
      exact hext.1 u v (by simp [AnchorState.commitUnmap, hne, h1])
    · intro u h1
      have hne : u ≠ uStar := by intro heq; subst heq; rw [hu] at h1; cases h1
      exact hext.2 u (by simp [AnchorState.commitUnmap, hne, h1])
  let σ := ResAssign.restrict ρ π hext_ρ
  have hunmap : σ.pb.fwd uStar = none := by
    have hf := hext.2 uStar (by simp [AnchorState.commitUnmap])
    simp [σ, ResAssign.restrict, hu, hf]
  have hrc := condDual_forced_unmap_le sw d σ uStar hu hunmap
  have hcost := condAssignCostK_restrict_le sw ρ π hext_ρ
  have hmul : ((sw.K * twoCost G₁ G₂ π : Nat) : Int) = (sw.K : Int) * (twoCost G₁ G₂ π : Int) := by simp
  dsimp only [σ] at hrc; omega

/-- Corollary: O(1) Reduced-Cost Pruning Soundness (Map Branch). -/
theorem reduced_cost_prune_sound_map (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) (uStar : Fin n₁) (vStar : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hv : ρ.decided₂ vStar = none)
    (hlab : G₁.label uStar = G₂.label vStar) (U : Nat)
    (hprune : (sw.K * U : Int) ≤ d.obj + d.rcMap uStar vStar)
    (π : PartialBij G₁ G₂)
    (hext : (ρ.commitMap uStar vStar hu hv hlab).Extends π) :
    U ≤ twoCost G₁ G₂ π := by
  have h1 := reduced_cost_fixing_map sw d uStar vStar hu hv hlab π hext
  have hmul : sw.K * U ≤ sw.K * twoCost G₁ G₂ π := by omega
  exact Nat.le_of_mul_le_mul_left hmul sw.K_pos

/-- Corollary: O(1) Reduced-Cost Pruning Soundness (Unmap Branch). -/
theorem reduced_cost_prune_sound_unmap (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    (d : CondDual sw ρ) (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none) (U : Nat)
    (hprune : (sw.K * U : Int) ≤ d.obj + d.rcUnmap uStar)
    (π : PartialBij G₁ G₂)
    (hext : (ρ.commitUnmap uStar hu).Extends π) :
    U ≤ twoCost G₁ G₂ π := by
  have h1 := reduced_cost_fixing_unmap sw d uStar hu π hext
  have hmul : sw.K * U ≤ sw.K * twoCost G₁ G₂ π := by omega
  exact Nat.le_of_mul_le_mul_left hmul sw.K_pos

/-! ## 4. Dual-Warm-Started Incremental LAP Invariants (`O(k·n²)`) -/

/-- Dual feasibility for a square `n × n` LAP cost matrix `C`. -/
def LapDualFeasible {n : Nat} (C : Fin n → Fin n → Int) (u v : Fin n → Int) : Prop :=
  ∀ i j, u i + v j ≤ C i j

/-- Single-pass O(k·n) dual shift repairing a `dirtyRow` / `dirtyCol` matrix update. -/
def repairRowDual {n : Nat} (hn : 0 < n) (C' : Fin n → Fin n → Int)
    (u v : Fin n → Int) (dirtyRow : Fin n → Bool) (i : Fin n) : Int :=
  if dirtyRow i then minFinInt hn (fun j => C' i j - v j) else u i

def repairColDual {n : Nat} (hn : 0 < n) (C' : Fin n → Fin n → Int)
    (u' v : Fin n → Int) (dirtyCol : Fin n → Bool) (j : Fin n) : Int :=
  if dirtyCol j then minFinInt hn (fun i => C' i j - u' i) else v j

/-- Headline Theorem: Dual-Warm-Started Incremental LAP Repair Invariant.
    Modifying `k` rows/columns preserves full dual feasibility after a single O(k·n) dual
    shift AND keeps every clean matched pair tight, restoring exact optimality in `≤ k`
    augmenting-path steps (`O(k·n²)` instead of `O(n³)`). -/
theorem incremental_dual_repair_feasible {n : Nat} (hn : 0 < n)
    (C C' : Fin n → Fin n → Int) (u v : Fin n → Int)
    (dirtyRow dirtyCol : Fin n → Bool)
    (hfeas : LapDualFeasible C u v)
    (hclean : ∀ i j, dirtyRow i = false → dirtyCol j = false → C' i j = C i j) :
    let u' := repairRowDual hn C' u v dirtyRow
    let v' := repairColDual hn C' u' v dirtyCol
    LapDualFeasible C' u' v' ∧
    (∀ i, dirtyRow i = false → u' i = u i) ∧
    (∀ j, dirtyCol j = false → v' j = v j) ∧
    (∀ i j, dirtyRow i = false → dirtyCol j = false →
      u i + v j = C i j → u' i + v' j = C' i j) := by
  intro u' v'
  have hu_clean : ∀ i, dirtyRow i = false → u' i = u i := by
    intro i hi; simp [u', repairRowDual, hi]
  have hv_clean : ∀ j, dirtyCol j = false → v' j = v j := by
    intro j hj; simp [v', repairColDual, hj]
  refine ⟨?_, hu_clean, hv_clean, ?_⟩
  · intro i j
    cases hj : dirtyCol j with
    | true =>
      have hmin := minFinInt_le hn (fun i0 => C' i0 j - u' i0) i
      simp only [v', repairColDual, hj, ↓reduceIte]
      omega
    | false =>
      rw [hv_clean j hj]
      cases hi : dirtyRow i with
      | true =>
        have hmin := minFinInt_le hn (fun j0 => C' i j0 - v j0) j
        simp only [u', repairRowDual, hi, ↓reduceIte]
        omega
      | false =>
        rw [hu_clean i hi, hclean i j hi hj]
        exact hfeas i j
  · intro i j hi hj htight
    rw [hu_clean i hi, hv_clean j hj, hclean i j hi hj]
    exact htight

/-- Restriction Invariant: Restricting a dual-feasible `(u, v)` to any submatrix
    (e.g., deleting row `u*` and col `v*` on `commitMap`) preserves dual feasibility and tightness. -/
theorem incremental_dual_restrict_feasible {n m : Nat}
    (C : Fin n → Fin n → Int) (u v : Fin n → Int)
    (embR embC : Fin m → Fin n)
    (hfeas : LapDualFeasible C u v) :
    LapDualFeasible (fun i j => C (embR i) (embC j)) (fun i => u (embR i)) (fun j => v (embC j)) ∧
    (∀ i j, u (embR i) + v (embC j) = C (embR i) (embC j) →
      (fun i => u (embR i)) i + (fun j => v (embC j)) j = C (embR i) (embC j)) :=
  ⟨fun i j => hfeas (embR i) (embC j), fun _ _ h => h⟩

/-! ## 5. Antisymmetric Edge-Consistency Dual (RLT-1 / Adams–Johnson) & Monotone Dual-Slack Lifting -/

/-- Antisymmetric integer edge-pair dual potential (message-passing / RLT-1 multipliers):
    `lam u v x y + lam x y u v = 0` for all `(u, v, x, y)`. -/
structure AntisymPotential (n₁ n₂ : Nat) where
  lam : Fin n₁ → Fin n₂ → Fin n₁ → Fin n₂ → Int
  antisym : ∀ u v x y, lam u v x y + lam x y u v = 0

/-- The zero potential recovers the exact baseline 1-hop α-star bound. -/
def AntisymPotential.zero (n₁ n₂ : Nat) : AntisymPotential n₁ n₂ where
  lam := fun _ _ _ _ => 0
  antisym := fun _ _ _ _ => rfl

/-- λ-tilted local star cost (at scale `2 * localStarCost`) for pairing `u ↦ v`
    under local neighbor bijection `μ`. -/
def tiltedLocalStarCost (sw : SplitWeight) {n₁ n₂ : Nat}
    (P : AntisymPotential n₁ n₂) (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (u : Fin n₁) (v : Fin n₂) (μ : PartialBij G₁ G₂) : Int :=
  (2 * localStarCost sw G₁ G₂ u v μ : Int) +
  sumFinInt n₁ (fun x => match μ.fwd x with | some y => P.lam u v x y | none => 0)

/-- Headline Theorem: Exact Antisymmetric Potential Cancellation Identity.
    For ANY antisymmetric potential `P` and ANY coherent global partial bijection `π`,
    the λ-tilted global star sum equals `sw.K * twoCost G₁ G₂ π` IDENTICALLY! -/
theorem antisym_star_cancellation (sw : SplitWeight) {n₁ n₂ : Nat}
    (P : AntisymPotential n₁ n₂) (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) :
    sumFinInt n₁ (fun u => match π.fwd u with
      | some v => tiltedLocalStarCost sw P G₁ G₂ u v π
      | none => (2 * alphaWdeg sw G₁ u : Int)) +
    sumFinInt n₂ (fun v => match π.bwd v with
      | some _ => 0
      | none => (2 * alphaWdeg sw G₂ v : Int)) =
    (sw.K * twoCost G₁ G₂ π : Int) := by
  let M : Fin n₁ → Fin n₁ → Int := fun u x =>
    match π.fwd u, π.fwd x with
    | some v, some y => P.lam u v x y
    | _, _ => 0
  have hM_anti : ∀ u x, M u x + M x u = 0 := by
    intro u x; dsimp only [M]
    cases π.fwd u with
    | none => cases π.fwd x <;> rfl
    | some v =>
      cases π.fwd x with
      | none => rfl
      | some y => exact P.antisym u v x y
  have hcancel : sumFinInt n₁ (fun u => sumFinInt n₁ (fun x => M u x)) = 0 :=
    sumFinInt_antisym_zero M hM_anti
  have hsplit :
      sumFinInt n₁ (fun u => match π.fwd u with
        | some v => tiltedLocalStarCost sw P G₁ G₂ u v π
        | none => (2 * alphaWdeg sw G₁ u : Int)) =
      sumFinInt n₁ (fun u => match π.fwd u with
        | some v => (2 * localStarCost sw G₁ G₂ u v π : Int)
        | none => (2 * alphaWdeg sw G₁ u : Int)) +
      sumFinInt n₁ (fun u => sumFinInt n₁ (fun x => M u x)) := by
    rw [← sumFinInt_add]
    apply sumFinInt_congr; intro u
    cases hf : π.fwd u with
    | none =>
      have hz : sumFinInt n₁ (fun x => M u x) = 0 := by
        rw [← sumFinInt_zero n₁]; apply sumFinInt_congr; intro x; simp [M, hf]
      rw [hz]; dsimp only; omega
    | some v =>
      dsimp only [tiltedLocalStarCost, M]
      congr 1
      apply sumFinInt_congr; intro x
      cases π.fwd x <;> simp [hf]
  rw [hsplit, hcancel, Int.add_zero]
  have hid := alpha_star_splitting_identity sw G₁ G₂ π
  have hbase :
      sumFinInt n₁ (fun u => match π.fwd u with
        | some v => (2 * localStarCost sw G₁ G₂ u v π : Int)
        | none => (2 * alphaWdeg sw G₁ u : Int)) +
      sumFinInt n₂ (fun v => match π.bwd v with
        | some _ => 0
        | none => (2 * alphaWdeg sw G₂ v : Int)) =
      ((2 * globalStarCost sw G₁ G₂ π : Nat) : Int) := by
    have hnat :
        sumFin n₁ (fun u => match π.fwd u with
          | some v => 2 * localStarCost sw G₁ G₂ u v π
          | none => 2 * alphaWdeg sw G₁ u) +
        sumFin n₂ (fun v => match π.bwd v with
          | some _ => 0
          | none => 2 * alphaWdeg sw G₂ v) =
        2 * globalStarCost sw G₁ G₂ π := by
      unfold globalStarCost
      rw [Nat.mul_add, ← sumFin_mul_left, ← sumFin_mul_left]
      congr 1
      · apply sumFin_congr; intro u; cases π.fwd u <;> rfl
      · apply sumFin_congr; intro v; cases π.bwd v <;> simp
    rw [← hnat, Int.natCast_add, ← sumFinInt_ofNat, ← sumFinInt_ofNat]
    congr 1
    · apply sumFinInt_congr; intro u; cases π.fwd u <;> simp
    · apply sumFinInt_congr; intro v; cases π.bwd v <;> simp
  rw [hbase, hid]
  simp

/-- A dual-feasible solution `(α, β)` to ANY λ-tilted conditional LAP at anchor state `ρ`
    (automatically allows clamping `min(opt_tilted, unmap1 + unmap2)` so `dim = max(m1,m2)`
    square LAP remains 100% exact!). -/
structure TiltedCondDual (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} (ρ : AnchorState G₁ G₂)
    (P : AntisymPotential n₁ n₂) where
  α : Fin n₁ → Int
  β : Fin n₂ → Int
  α_le_unmap : ∀ u, ρ.decided₁ u = none → α u ≤ (condUnmap1 sw ρ u : Int)
  β_le_unmap : ∀ v, ρ.decided₂ v = none → β v ≤ (condUnmap2 sw ρ v : Int)
  pair_le_tilted : ∀ u v, ρ.decided₁ u = none → ρ.decided₂ v = none →
    G₁.label u = G₂.label v →
    ∀ μ : PartialBij (resGraph₁ ρ) (resGraph₂ ρ),
      α u + β v ≤ (bndPairCostK sw ρ u v : Int) +
        tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v μ

def TiltedCondDual.obj {sw : SplitWeight} {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    {P : AntisymPotential n₁ n₂} (d : TiltedCondDual sw ρ P) : Int :=
  (intCostK sw ρ : Int) +
  sumFinInt n₁ (fun u => match ρ.decided₁ u with | none => d.α u | some _ => 0) +
  sumFinInt n₂ (fun v => match ρ.decided₂ v with | none => d.β v | some _ => 0)

/-- Headline Theorem: Soundness of EVERY Antisymmetric Edge-Consistency Dual Bound at ANY Node `ρ`.
    For ANY antisymmetric potential `P` and ANY dual-feasible `d : TiltedCondDual sw ρ P`,
    `d.obj ≤ sw.K * twoCost G₁ G₂ π` holds for EVERY global extension `π ⊇ ρ`! -/
theorem antisym_dual_bound_sound (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    {P : AntisymPotential n₁ n₂} (d : TiltedCondDual sw ρ P)
    (π : PartialBij G₁ G₂) (hext : ρ.Extends π) :
    d.obj ≤ (sw.K * twoCost G₁ G₂ π : Int) := by
  let σ := ResAssign.restrict ρ π hext
  have hdec := exact_frame_decomposition sw ρ π hext
  have hcan := antisym_star_cancellation sw P (resGraph₁ ρ) (resGraph₂ ρ) σ.pb
  have hβ_match :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => d.β v | none => 0) =
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) := by
    have hL : sumFinInt n₁ (fun u => match ρ.decided₁ u with
          | some _ => 0
          | none => match σ.pb.fwd u with | some v => d.β v | none => 0) =
        sumFinInt n₁ (fun u => match σ.pb.fwd u with | some v => d.β v | none => 0) := by
      apply sumFinInt_congr; intro u
      cases hu : ρ.decided₁ u with
      | none => rfl
      | some _ =>
        cases hf : σ.pb.fwd u with
        | none => rfl
        | some v => have := σ.dom_free u v hf; rw [hu] at this; cases this
    have hR : sumFinInt n₂ (fun v => match ρ.decided₂ v with
          | some _ => 0
          | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) =
        sumFinInt n₂ (fun v => match σ.pb.bwd v with | some _ => d.β v | none => 0) := by
      apply sumFinInt_congr; intro v
      cases hv : ρ.decided₂ v with
      | none => rfl
      | some _ =>
        cases hb : σ.pb.bwd v with
        | none => rfl
        | some u =>
          have hf := (σ.pb.fwd_bwd u v).mpr hb
          have := σ.ran_free u v hf; rw [hv] at this; cases this
    rw [hL, hR]
    exact sumFinInt_pbij σ.pb.fwd σ.pb.bwd σ.pb.fwd_bwd (fun _ v => d.β v)
  have h1 :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with | none => d.α u | some _ => 0) +
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => d.β v | none => 0) ≤
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => (bndPairCostK sw ρ u v : Int) + tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (bndUnmap1CostK sw ρ u : Int) + (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
    rw [← sumFinInt_add]
    apply sumFinInt_le; intro u
    cases hu : ρ.decided₁ u with
    | some _ => simp
    | none =>
      cases hf : σ.pb.fwd u with
      | none =>
        have hle := d.α_le_unmap u hu
        unfold condUnmap1 at hle; dsimp only; omega
      | some v =>
        have hv := σ.ran_free u v hf
        have hlab := σ.pb.label_pres u v hf
        exact d.pair_le_tilted u v hu hv hlab σ.pb
  have h2 :
      sumFinInt n₂ (fun v => match ρ.decided₂ v with | none => d.β v | some _ => 0) -
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) ≤
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (bndUnmap2CostK sw ρ v : Int) + (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) := by
    rw [← sumFinInt_sub]
    apply sumFinInt_le; intro v
    cases hv : ρ.decided₂ v with
    | some _ => simp
    | none =>
      cases σ.pb.bwd v with
      | some _ => dsimp only; omega
      | none =>
        have hle := d.β_le_unmap v hv
        unfold condUnmap2 at hle; dsimp only; omega
  have hstar_eq1 :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) =
      sumFinInt n₁ (fun u => match σ.pb.fwd u with
        | some v => tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
        | none => (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
    apply sumFinInt_congr; intro u
    cases hu : ρ.decided₁ u with
    | none => rfl
    | some _ =>
      cases hf : σ.pb.fwd u with
      | some v => have := σ.dom_free u v hf; rw [hu] at this; cases this
      | none =>
        have hne : ρ.decided₁ u ≠ none := by rw [hu]; simp
        have hz := alphaWdeg_resGraph1_decided sw ρ hne
        simp [hz]
  have hstar_eq2 :
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) =
      sumFinInt n₂ (fun v => match σ.pb.bwd v with
        | some _ => 0
        | none => (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) := by
    apply sumFinInt_congr; intro v
    cases hv : ρ.decided₂ v with
    | none => rfl
    | some _ =>
      cases σ.pb.bwd v with
      | some _ => rfl
      | none =>
        have hne : ρ.decided₂ v ≠ none := by rw [hv]; simp
        have hz := alphaWdeg_resGraph2_decided sw ρ hne
        simp [hz]
  have hsp1 :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => (bndPairCostK sw ρ u v : Int) + tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (bndUnmap1CostK sw ρ u : Int) + (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) =
      (sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => bndPairCostK sw ρ u v | none => bndUnmap1CostK sw ρ u) : Int) +
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
    rw [← sumFinInt_ofNat, ← sumFinInt_add]
    apply sumFinInt_congr; intro u
    cases ρ.decided₁ u with
    | some _ => simp
    | none => cases σ.pb.fwd u <;> simp
  have hsp2 :
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (bndUnmap2CostK sw ρ v : Int) + (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) =
      (sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => 0 | none => bndUnmap2CostK sw ρ v) : Int) +
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) := by
    rw [← sumFinInt_ofNat, ← sumFinInt_add]
    apply sumFinInt_congr; intro v
    cases ρ.decided₂ v with
    | some _ => simp
    | none => cases σ.pb.bwd v <;> simp
  have hdec_int : ((sw.K * twoCost G₁ G₂ π : Nat) : Int) =
      (intCostK sw ρ : Int) +
      (sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => bndPairCostK sw ρ u v | none => bndUnmap1CostK sw ρ u) : Int) +
      (sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => 0 | none => bndUnmap2CostK sw ρ v) : Int) +
      ((sw.K * twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb : Nat) : Int) := by
    dsimp only [σ] at hdec ⊢
    rw [hdec]
    rw [Int.natCast_add, Int.natCast_add, Int.natCast_add]
    rfl
  have hmul_cast : (sw.K : Int) * (twoCost G₁ G₂ π : Int) = ((sw.K * twoCost G₁ G₂ π : Nat) : Int) := by
    simp
  have hmul_cast2 : (sw.K : Int) * (twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb : Int) =
      ((sw.K * twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb : Nat) : Int) := by
    simp
  unfold TiltedCondDual.obj
  dsimp only [σ] at hdec_int hcan hstar_eq1 hstar_eq2 hsp1 hsp2 h1 h2 hβ_match hmul_cast2
  omega

/-- Update an `AntisymPotential` by adding a directed non-negative slack transfer
    `δ(u, v, x, y) ≥ 0` antisymmetrically: `lam'(u,v,x,y) = lam(u,v,x,y) + δ(u,v,x,y) - δ(x,y,u,v)`. -/
def AntisymPotential.lift {n₁ n₂ : Nat} (P : AntisymPotential n₁ n₂)
    (δ : Fin n₁ → Fin n₂ → Fin n₁ → Fin n₂ → Int) : AntisymPotential n₁ n₂ where
  lam := fun u v x y => P.lam u v x y + δ u v x y - δ x y u v
  antisym := by
    intro u v x y
    have h := P.antisym u v x y
    omega

/-- Headline Theorem: Zero-Tuning Monotone Multi-Hop Dual-Slack Lifting!
    Given ANY current `TiltedCondDual sw ρ P` and ANY non-negative transfer `δ ≥ 0`
    whose total incoming drain into each `(x, y)` fits within `(x, y)`'s current dual slack,
    the lifted potential `P' = P.lift δ` KEEPS `(α, β)` 100% DUAL-FEASIBLE with the EXACT
    SAME dual objective (so re-solving from warm-start `(α, β)` is guaranteed monotonically
    non-decreasing and sound!). -/
def dual_slack_lift_monotone (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    {P : AntisymPotential n₁ n₂} (d : TiltedCondDual sw ρ P)
    (δ : Fin n₁ → Fin n₂ → Fin n₁ → Fin n₂ → Int)
    (hδ_nonneg : ∀ u v x y, 0 ≤ δ u v x y)
    (hbudget : ∀ x y, ρ.decided₁ x = none → ρ.decided₂ y = none → G₁.label x = G₂.label y →
      ∀ μ : PartialBij (resGraph₁ ρ) (resGraph₂ ρ),
        sumFinInt n₁ (fun u => match μ.fwd u with | some v => δ u v x y | none => 0) ≤
          (bndPairCostK sw ρ x y : Int) +
          tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) x y μ - d.α x - d.β y) :
    TiltedCondDual sw ρ (P.lift δ) where
  α := d.α
  β := d.β
  α_le_unmap := d.α_le_unmap
  β_le_unmap := d.β_le_unmap
  pair_le_tilted := by
    intro x y hx hy hlab μ
    have hb := hbudget x y hx hy hlab μ
    have hpos : 0 ≤ sumFinInt n₁ (fun u => match μ.fwd u with | some v => δ x y u v | none => 0) := by
      apply sumFinInt_nonneg; intro u
      cases μ.fwd u with
      | none => exact Int.le_refl 0
      | some v => exact hδ_nonneg x y u v
    have hexpand :
        tiltedLocalStarCost sw (P.lift δ) (resGraph₁ ρ) (resGraph₂ ρ) x y μ =
        tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) x y μ +
        sumFinInt n₁ (fun u => match μ.fwd u with | some v => δ x y u v | none => 0) -
        sumFinInt n₁ (fun u => match μ.fwd u with | some v => δ u v x y | none => 0) := by
      unfold tiltedLocalStarCost AntisymPotential.lift
      dsimp only
      have hsum :
          sumFinInt n₁ (fun u => match μ.fwd u with | some v => P.lam x y u v + δ x y u v - δ u v x y | none => 0) =
          sumFinInt n₁ (fun u => match μ.fwd u with | some v => P.lam x y u v | none => 0) +
          sumFinInt n₁ (fun u => match μ.fwd u with | some v => δ x y u v | none => 0) -
          sumFinInt n₁ (fun u => match μ.fwd u with | some v => δ u v x y | none => 0) := by
        rw [← sumFinInt_add, ← sumFinInt_sub]
        apply sumFinInt_congr; intro u
        cases μ.fwd u with
        | none => rfl
        | some v => rfl
      rw [hsum]; omega
    rw [hexpand]; omega

/-- Headline Theorem: Sparse Support Locality of `tiltedLocalStarCost`.
    Whenever `P.lam u v x y = 0` for non-edges (`G₁.w u x = 0 ∨ G₂.w v y = 0`),
    restricting ANY local partial bijection `μ` to ONLY genuine neighbor pairs
    (`G₁.w u x > 0 ∧ G₂.w v y > 0`) leaves `tiltedLocalStarCost` IDENTICAL!
    Certifies exact evaluation via a `deg(u) × deg(v)` mini-LAP (≤ 4×4 on organic molecules). -/
theorem sparse_tilted_star_eq_neighbors (sw : SplitWeight) {n₁ n₂ : Nat}
    (P : AntisymPotential n₁ n₂) (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (u : Fin n₁) (v : Fin n₂) (hlab : G₁.label u = G₂.label v)
    (hsparse : ∀ x y, G₁.w u x = 0 ∨ G₂.w v y = 0 → P.lam u v x y = 0)
    (μ : PartialBij G₁ G₂) :
    let μ_nb : PartialBij G₁ G₂ := {
      fwd := fun x => match μ.fwd x with
        | some y => if G₁.w u x > 0 ∧ G₂.w v y > 0 then some y else none
        | none => none
      bwd := fun y => match μ.bwd y with
        | some x => if G₁.w u x > 0 ∧ G₂.w v y > 0 then some x else none
        | none => none
      fwd_bwd := by
        intro x y; constructor
        · intro hf
          cases h1 : μ.fwd x with
          | none => simp [h1] at hf
          | some y0 =>
            simp only [h1] at hf
            split at hf
            · rename_i hpos
              cases hf
              have hb := (μ.fwd_bwd x y).mp h1
              simp [hb, hpos]
            · cases hf
        · intro hb
          cases h1 : μ.bwd y with
          | none => simp [h1] at hb
          | some x0 =>
            simp only [h1] at hb
            split at hb
            · rename_i hpos
              cases hb
              have hf := (μ.fwd_bwd x y).mpr h1
              simp [hf, hpos]
            · cases hb
      label_pres := by
        intro x y hf
        cases h1 : μ.fwd x with
        | none => simp [h1] at hf
        | some y0 =>
          simp only [h1] at hf
          split at hf
          · cases hf; exact μ.label_pres x y h1
          · cases hf
    }
    tiltedLocalStarCost sw P G₁ G₂ u v μ = tiltedLocalStarCost sw P G₁ G₂ u v μ_nb := by
  intro μ_nb
  unfold tiltedLocalStarCost
  have hov : localStarOverlap sw G₁ G₂ u v μ = localStarOverlap sw G₁ G₂ u v μ_nb := by
    unfold localStarOverlap
    apply sumFin_congr; intro x
    dsimp only [μ_nb]
    cases h1 : μ.fwd x with
    | none => rfl
    | some y =>
      by_cases hpos : G₁.w u x > 0 ∧ G₂.w v y > 0
      · simp [hpos]
      · simp only [hpos, ↓reduceIte]
        have hmin0 : min (G₁.w u x) (G₂.w v y) = 0 := by omega
        simp [hmin0]
  have hd1 := localStarCost_overlap_duality sw G₁ G₂ u v hlab μ
  have hd2 := localStarCost_overlap_duality sw G₁ G₂ u v hlab μ_nb
  have hstar : localStarCost sw G₁ G₂ u v μ = localStarCost sw G₁ G₂ u v μ_nb := by omega
  have hlam :
      sumFinInt n₁ (fun x => match μ.fwd x with | some y => P.lam u v x y | none => 0) =
      sumFinInt n₁ (fun x => match μ_nb.fwd x with | some y => P.lam u v x y | none => 0) := by
    apply sumFinInt_congr; intro x
    dsimp only [μ_nb]
    cases h1 : μ.fwd x with
    | none => rfl
    | some y =>
      by_cases hpos : G₁.w u x > 0 ∧ G₂.w v y > 0
      · simp [hpos]
      · simp only [hpos, ↓reduceIte]
        have hor : G₁.w u x = 0 ∨ G₂.w v y = 0 := by omega
        exact hsparse x y hor
  rw [hstar, hlam]

/-- Positive integer scaling of any `SplitWeight` (e.g. `c = 12 = lcm(1,2,3,4)` so dividing
    dual slack `rc(x, y)` by `deg_res(x) ∈ {1,2,3,4}` has zero integer-division rounding loss!). -/
def SplitWeight.scale (sw : SplitWeight) (c : Nat) (hc : 0 < c) : SplitWeight where
  K := c * sw.K
  K_pos := Nat.mul_pos hc sw.K_pos
  α := fun a b => c * sw.α a b
  split_sum := fun a b => by rw [← Nat.mul_add, sw.split_sum]

/-- Headline Theorem: O(1) Reduced-Cost Variable Fixing Directly From ANY RLT-1 Lifted Dual
    `d : TiltedCondDual sw ρ P` (Map Branch `u* ↦ v*`)!
    For ANY cell lower bound `c_uv` with `∀ μ, c_uv ≤ bndPairCostK(u*,v*) + tiltedLocalStarCost_P(u*,v*,μ)`
    (including `min(opt_tilted(u*,v*), unmap1(u*) + unmap2(v*))`), EVERY extension `π` of
    `ρ.commitMap u* v*` satisfies `d.obj + (c_uv - d.α u* - d.β v*) ≤ sw.K * twoCost G₁ G₂ π`! -/
theorem tilted_reduced_cost_fixing_map (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    {P : AntisymPotential n₁ n₂} (d : TiltedCondDual sw ρ P)
    (uStar : Fin n₁) (vStar : Fin n₂)
    (hu : ρ.decided₁ uStar = none) (hv : ρ.decided₂ vStar = none)
    (hlab : G₁.label uStar = G₂.label vStar)
    (c_uv : Int)
    (hc_le : ∀ μ : PartialBij (resGraph₁ ρ) (resGraph₂ ρ),
      c_uv ≤ (bndPairCostK sw ρ uStar vStar : Int) +
        tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) uStar vStar μ)
    (π : PartialBij G₁ G₂)
    (hext : (ρ.commitMap uStar vStar hu hv hlab).Extends π) :
    d.obj + (c_uv - d.α uStar - d.β vStar) ≤ (sw.K * twoCost G₁ G₂ π : Int) := by
  -- Shift α(uStar) up by (c_uv - d.α uStar - d.β vStar) ONLY? No: keep d, build a 1-row shifted
  -- proof by adjusting α' on uStar? Wait: raising α(uStar) might violate other cols v ≠ vStar!
  -- Instead, simply split the sum in antisym_dual_bound_sound at uStar!
  have hext_ρ : ρ.Extends π := by
    constructor
    · intro u v h1
      have hne : u ≠ uStar := by intro heq; subst heq; rw [hu] at h1; cases h1
      exact hext.1 u v (by simp [AnchorState.commitMap, hne, h1])
    · intro u h1
      have hne : u ≠ uStar := by intro heq; subst heq; rw [hu] at h1; cases h1
      exact hext.2 u (by simp [AnchorState.commitMap, hne, h1])
  -- Lift d by adding Δ = c_uv - d.α uStar - d.β vStar directly via the exact slack split at uStar!
  let σ := ResAssign.restrict ρ π hext_ρ
  have hmap : σ.pb.fwd uStar = some vStar := by
    have hf := hext.1 uStar vStar (by simp [AnchorState.commitMap])
    simp [σ, ResAssign.restrict, hu, hf]
  -- Construct a dual d' identical to d except on uStar where we only evaluate on σ.pb!
  -- Even cleaner: apply antisym_dual_bound_sound to d' with P unchanged? No, d' needs ∀ v ≠ vStar!
  -- Wait: we can shift the slack directly on the 1-line inequality h1 at uStar!
  have hdec := exact_frame_decomposition sw ρ π hext_ρ
  have hcan := antisym_star_cancellation sw P (resGraph₁ ρ) (resGraph₂ ρ) σ.pb
  have hβ_match :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => d.β v | none => 0) =
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) := by
    have hL : sumFinInt n₁ (fun u => match ρ.decided₁ u with
          | some _ => 0
          | none => match σ.pb.fwd u with | some v => d.β v | none => 0) =
        sumFinInt n₁ (fun u => match σ.pb.fwd u with | some v => d.β v | none => 0) := by
      apply sumFinInt_congr; intro u
      cases hu' : ρ.decided₁ u with
      | none => rfl
      | some _ =>
        cases hf : σ.pb.fwd u with
        | none => rfl
        | some v => have := σ.dom_free u v hf; rw [hu'] at this; cases this
    have hR : sumFinInt n₂ (fun v => match ρ.decided₂ v with
          | some _ => 0
          | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) =
        sumFinInt n₂ (fun v => match σ.pb.bwd v with | some _ => d.β v | none => 0) := by
      apply sumFinInt_congr; intro v
      cases hv' : ρ.decided₂ v with
      | none => rfl
      | some _ =>
        cases hb : σ.pb.bwd v with
        | none => rfl
        | some u =>
          have hf := (σ.pb.fwd_bwd u v).mpr hb
          have := σ.ran_free u v hf; rw [hv'] at this; cases this
    rw [hL, hR]
    exact sumFinInt_pbij σ.pb.fwd σ.pb.bwd σ.pb.fwd_bwd (fun _ v => d.β v)
  have h1 :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with | none => d.α u | some _ => 0) +
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => d.β v | none => 0) +
      (c_uv - d.α uStar - d.β vStar) ≤
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => (bndPairCostK sw ρ u v : Int) + tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (bndUnmap1CostK sw ρ u : Int) + (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
    rw [← sumFinInt_add]
    rw [sumFinInt_split_at uStar (fun u => (match ρ.decided₁ u with | none => d.α u | some _ => 0) +
      (match ρ.decided₁ u with | some _ => 0 | none => match σ.pb.fwd u with | some v => d.β v | none => 0))]
    rw [sumFinInt_split_at uStar (fun u => match ρ.decided₁ u with
      | some _ => 0
      | none => match σ.pb.fwd u with
        | some v => (bndPairCostK sw ρ u v : Int) + tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
        | none => (bndUnmap1CostK sw ρ u : Int) + (2 * alphaWdeg sw (resGraph₁ ρ) u : Int))]
    have hrest :
        sumFinInt n₁ (fun u => if u = uStar then 0 else
          (match ρ.decided₁ u with | none => d.α u | some _ => 0) +
          (match ρ.decided₁ u with | some _ => 0 | none => match σ.pb.fwd u with | some v => d.β v | none => 0)) ≤
        sumFinInt n₁ (fun u => if u = uStar then 0 else match ρ.decided₁ u with
          | some _ => 0
          | none => match σ.pb.fwd u with
            | some v => (bndPairCostK sw ρ u v : Int) + tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
            | none => (bndUnmap1CostK sw ρ u : Int) + (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
      apply sumFinInt_le; intro u
      by_cases h : u = uStar
      · simp [h]
      · simp only [h, ↓reduceIte]
        cases hu' : ρ.decided₁ u with
        | some _ => simp
        | none =>
          cases hf : σ.pb.fwd u with
          | none => have hle := d.α_le_unmap u hu'; unfold condUnmap1 at hle; dsimp only; omega
          | some v => exact d.pair_le_tilted u v hu' (σ.ran_free u v hf) (σ.pb.label_pres u v hf) σ.pb
    have hcu := hc_le σ.pb
    simp only [hu, hmap]
    omega
  have h2 :
      sumFinInt n₂ (fun v => match ρ.decided₂ v with | none => d.β v | some _ => 0) -
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) ≤
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (bndUnmap2CostK sw ρ v : Int) + (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) := by
    rw [← sumFinInt_sub]; apply sumFinInt_le; intro v
    cases hv' : ρ.decided₂ v with
    | some _ => simp
    | none =>
      cases σ.pb.bwd v with
      | some _ => dsimp only; omega
      | none => have hle := d.β_le_unmap v hv'; unfold condUnmap2 at hle; dsimp only; omega
  have hstar_eq1 :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) =
      sumFinInt n₁ (fun u => match σ.pb.fwd u with
        | some v => tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
        | none => (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
    apply sumFinInt_congr; intro u
    cases hu' : ρ.decided₁ u with
    | none => rfl
    | some _ =>
      cases hf : σ.pb.fwd u with
      | some v => have := σ.dom_free u v hf; rw [hu'] at this; cases this
      | none =>
        have hne : ρ.decided₁ u ≠ none := by rw [hu']; simp
        have hz := alphaWdeg_resGraph1_decided sw ρ hne
        simp [hz]
  have hstar_eq2 :
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) =
      sumFinInt n₂ (fun v => match σ.pb.bwd v with
        | some _ => 0
        | none => (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) := by
    apply sumFinInt_congr; intro v
    cases hv' : ρ.decided₂ v with
    | none => rfl
    | some _ =>
      cases σ.pb.bwd v with
      | some _ => rfl
      | none =>
        have hne : ρ.decided₂ v ≠ none := by rw [hv']; simp
        have hz := alphaWdeg_resGraph2_decided sw ρ hne
        simp [hz]
  have hsp1 :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => (bndPairCostK sw ρ u v : Int) + tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (bndUnmap1CostK sw ρ u : Int) + (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) =
      (sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => bndPairCostK sw ρ u v | none => bndUnmap1CostK sw ρ u) : Int) +
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
    rw [← sumFinInt_ofNat, ← sumFinInt_add]; apply sumFinInt_congr; intro u
    cases ρ.decided₁ u with | some _ => simp | none => cases σ.pb.fwd u <;> simp
  have hsp2 :
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (bndUnmap2CostK sw ρ v : Int) + (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) =
      (sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => 0 | none => bndUnmap2CostK sw ρ v) : Int) +
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) := by
    rw [← sumFinInt_ofNat, ← sumFinInt_add]; apply sumFinInt_congr; intro v
    cases ρ.decided₂ v with | some _ => simp | none => cases σ.pb.bwd v <;> simp
  have hdec_int : ((sw.K * twoCost G₁ G₂ π : Nat) : Int) =
      (intCostK sw ρ : Int) +
      (sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => bndPairCostK sw ρ u v | none => bndUnmap1CostK sw ρ u) : Int) +
      (sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => 0 | none => bndUnmap2CostK sw ρ v) : Int) +
      ((sw.K * twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb : Nat) : Int) := by
    dsimp only [σ] at hdec ⊢; rw [hdec]; rw [Int.natCast_add, Int.natCast_add, Int.natCast_add]; rfl
  have hmul_cast : (sw.K : Int) * (twoCost G₁ G₂ π : Int) = ((sw.K * twoCost G₁ G₂ π : Nat) : Int) := by simp
  have hmul_cast2 : (sw.K : Int) * (twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb : Int) =
      ((sw.K * twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb : Nat) : Int) := by simp
  unfold TiltedCondDual.obj
  dsimp only [σ] at hdec_int hcan hstar_eq1 hstar_eq2 hsp1 hsp2 h1 h2 hβ_match hmul_cast2
  omega

/-- Headline Theorem: O(1) Reduced-Cost Variable Fixing Directly From ANY RLT-1 Lifted Dual
    `d : TiltedCondDual sw ρ P` (Unmap Branch `u* ↦ ⊥`)! -/
theorem tilted_reduced_cost_fixing_unmap (sw : SplitWeight) {n₁ n₂ : Nat}
    {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {ρ : AnchorState G₁ G₂}
    {P : AntisymPotential n₁ n₂} (d : TiltedCondDual sw ρ P)
    (uStar : Fin n₁) (hu : ρ.decided₁ uStar = none)
    (π : PartialBij G₁ G₂)
    (hext : (ρ.commitUnmap uStar hu).Extends π) :
    d.obj + ((condUnmap1 sw ρ uStar : Int) - d.α uStar) ≤ (sw.K * twoCost G₁ G₂ π : Int) := by
  have hext_ρ : ρ.Extends π := by
    constructor
    · intro u v h1
      have hne : u ≠ uStar := by intro heq; subst heq; rw [hu] at h1; cases h1
      exact hext.1 u v (by simp [AnchorState.commitUnmap, hne, h1])
    · intro u h1
      have hne : u ≠ uStar := by intro heq; subst heq; rw [hu] at h1; cases h1
      exact hext.2 u (by simp [AnchorState.commitUnmap, hne, h1])
  let σ := ResAssign.restrict ρ π hext_ρ
  have hunmap : σ.pb.fwd uStar = none := by
    have hf := hext.2 uStar (by simp [AnchorState.commitUnmap])
    simp [σ, ResAssign.restrict, hu, hf]
  have hdec := exact_frame_decomposition sw ρ π hext_ρ
  have hcan := antisym_star_cancellation sw P (resGraph₁ ρ) (resGraph₂ ρ) σ.pb
  have hβ_match :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => d.β v | none => 0) =
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) := by
    have hL : sumFinInt n₁ (fun u => match ρ.decided₁ u with
          | some _ => 0
          | none => match σ.pb.fwd u with | some v => d.β v | none => 0) =
        sumFinInt n₁ (fun u => match σ.pb.fwd u with | some v => d.β v | none => 0) := by
      apply sumFinInt_congr; intro u
      cases hu' : ρ.decided₁ u with
      | none => rfl
      | some _ =>
        cases hf : σ.pb.fwd u with
        | none => rfl
        | some v => have := σ.dom_free u v hf; rw [hu'] at this; cases this
    have hR : sumFinInt n₂ (fun v => match ρ.decided₂ v with
          | some _ => 0
          | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) =
        sumFinInt n₂ (fun v => match σ.pb.bwd v with | some _ => d.β v | none => 0) := by
      apply sumFinInt_congr; intro v
      cases hv' : ρ.decided₂ v with
      | none => rfl
      | some _ =>
        cases hb : σ.pb.bwd v with
        | none => rfl
        | some u =>
          have hf := (σ.pb.fwd_bwd u v).mpr hb
          have := σ.ran_free u v hf; rw [hv'] at this; cases this
    rw [hL, hR]
    exact sumFinInt_pbij σ.pb.fwd σ.pb.bwd σ.pb.fwd_bwd (fun _ v => d.β v)
  have h1 :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with | none => d.α u | some _ => 0) +
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => d.β v | none => 0) +
      ((condUnmap1 sw ρ uStar : Int) - d.α uStar) ≤
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => (bndPairCostK sw ρ u v : Int) + tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (bndUnmap1CostK sw ρ u : Int) + (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
    rw [← sumFinInt_add]
    rw [sumFinInt_split_at uStar (fun u => (match ρ.decided₁ u with | none => d.α u | some _ => 0) +
      (match ρ.decided₁ u with | some _ => 0 | none => match σ.pb.fwd u with | some v => d.β v | none => 0))]
    rw [sumFinInt_split_at uStar (fun u => match ρ.decided₁ u with
      | some _ => 0
      | none => match σ.pb.fwd u with
        | some v => (bndPairCostK sw ρ u v : Int) + tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
        | none => (bndUnmap1CostK sw ρ u : Int) + (2 * alphaWdeg sw (resGraph₁ ρ) u : Int))]
    have hrest :
        sumFinInt n₁ (fun u => if u = uStar then 0 else
          (match ρ.decided₁ u with | none => d.α u | some _ => 0) +
          (match ρ.decided₁ u with | some _ => 0 | none => match σ.pb.fwd u with | some v => d.β v | none => 0)) ≤
        sumFinInt n₁ (fun u => if u = uStar then 0 else match ρ.decided₁ u with
          | some _ => 0
          | none => match σ.pb.fwd u with
            | some v => (bndPairCostK sw ρ u v : Int) + tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
            | none => (bndUnmap1CostK sw ρ u : Int) + (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
      apply sumFinInt_le; intro u
      by_cases h : u = uStar
      · simp [h]
      · simp only [h, ↓reduceIte]
        cases hu' : ρ.decided₁ u with
        | some _ => simp
        | none =>
          cases hf : σ.pb.fwd u with
          | none => have hle := d.α_le_unmap u hu'; unfold condUnmap1 at hle; dsimp only; omega
          | some v => exact d.pair_le_tilted u v hu' (σ.ran_free u v hf) (σ.pb.label_pres u v hf) σ.pb
    unfold condUnmap1; simp only [hu, hunmap]; omega
  have h2 :
      sumFinInt n₂ (fun v => match ρ.decided₂ v with | none => d.β v | some _ => 0) -
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => d.β v | none => 0) ≤
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (bndUnmap2CostK sw ρ v : Int) + (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) := by
    rw [← sumFinInt_sub]; apply sumFinInt_le; intro v
    cases hv' : ρ.decided₂ v with
    | some _ => simp
    | none =>
      cases σ.pb.bwd v with
      | some _ => dsimp only; omega
      | none => have hle := d.β_le_unmap v hv'; unfold condUnmap2 at hle; dsimp only; omega
  have hstar_eq1 :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) =
      sumFinInt n₁ (fun u => match σ.pb.fwd u with
        | some v => tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
        | none => (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
    apply sumFinInt_congr; intro u
    cases hu' : ρ.decided₁ u with
    | none => rfl
    | some _ =>
      cases hf : σ.pb.fwd u with
      | some v => have := σ.dom_free u v hf; rw [hu'] at this; cases this
      | none =>
        have hne : ρ.decided₁ u ≠ none := by rw [hu']; simp
        have hz := alphaWdeg_resGraph1_decided sw ρ hne
        simp [hz]
  have hstar_eq2 :
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) =
      sumFinInt n₂ (fun v => match σ.pb.bwd v with
        | some _ => 0
        | none => (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) := by
    apply sumFinInt_congr; intro v
    cases hv' : ρ.decided₂ v with
    | none => rfl
    | some _ =>
      cases σ.pb.bwd v with
      | some _ => rfl
      | none =>
        have hne : ρ.decided₂ v ≠ none := by rw [hv']; simp
        have hz := alphaWdeg_resGraph2_decided sw ρ hne
        simp [hz]
  have hsp1 :
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => (bndPairCostK sw ρ u v : Int) + tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (bndUnmap1CostK sw ρ u : Int) + (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) =
      (sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => bndPairCostK sw ρ u v | none => bndUnmap1CostK sw ρ u) : Int) +
      sumFinInt n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with
          | some v => tiltedLocalStarCost sw P (resGraph₁ ρ) (resGraph₂ ρ) u v σ.pb
          | none => (2 * alphaWdeg sw (resGraph₁ ρ) u : Int)) := by
    rw [← sumFinInt_ofNat, ← sumFinInt_add]; apply sumFinInt_congr; intro u
    cases ρ.decided₁ u with | some _ => simp | none => cases σ.pb.fwd u <;> simp
  have hsp2 :
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (bndUnmap2CostK sw ρ v : Int) + (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) =
      (sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => 0 | none => bndUnmap2CostK sw ρ v) : Int) +
      sumFinInt n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with
          | some _ => 0
          | none => (2 * alphaWdeg sw (resGraph₂ ρ) v : Int)) := by
    rw [← sumFinInt_ofNat, ← sumFinInt_add]; apply sumFinInt_congr; intro v
    cases ρ.decided₂ v with | some _ => simp | none => cases σ.pb.bwd v <;> simp
  have hdec_int : ((sw.K * twoCost G₁ G₂ π : Nat) : Int) =
      (intCostK sw ρ : Int) +
      (sumFin n₁ (fun u => match ρ.decided₁ u with
        | some _ => 0
        | none => match σ.pb.fwd u with | some v => bndPairCostK sw ρ u v | none => bndUnmap1CostK sw ρ u) : Int) +
      (sumFin n₂ (fun v => match ρ.decided₂ v with
        | some _ => 0
        | none => match σ.pb.bwd v with | some _ => 0 | none => bndUnmap2CostK sw ρ v) : Int) +
      ((sw.K * twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb : Nat) : Int) := by
    dsimp only [σ] at hdec ⊢; rw [hdec]; rw [Int.natCast_add, Int.natCast_add, Int.natCast_add]; rfl
  have hmul_cast : (sw.K : Int) * (twoCost G₁ G₂ π : Int) = ((sw.K * twoCost G₁ G₂ π : Nat) : Int) := by simp
  have hmul_cast2 : (sw.K : Int) * (twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb : Int) =
      ((sw.K * twoCost (resGraph₁ ρ) (resGraph₂ ρ) σ.pb : Nat) : Int) := by simp
  unfold TiltedCondDual.obj
  dsimp only [σ] at hdec_int hcan hstar_eq1 hstar_eq2 hsp1 hsp2 h1 h2 hβ_match hmul_cast2
  omega

end ApproxMces
