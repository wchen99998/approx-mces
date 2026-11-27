/-
  ApproxMces/GraphModel.lean

  Core mathematical model of labeled, integer-weighted molecular graphs and
  exact weighted Maximum Common Edge Subgraph (MCES) distance on the doubled
  integer grid (RDKit bond weights {1.0, 1.5, 2.0, 3.0} ↦ {2, 3, 4, 6} ⊂ ℕ).

  Key results formalized in this module:
  - Exact overlap-distance duality: twoCost(π) + 2 * twoOverlap(π) = twoW(G₁) + twoW(G₂)
  - Evenness of doubled-edge cost (every undirected edge counted symmetrically)
  - Exact pseudometric axioms for MCES distance:
      * non-negativity (intrinsic in Nat)
      * self-distance zero & isomorphism invariance
      * symmetry: mcesDist G₁ G₂ = mcesDist G₂ G₁
      * triangle inequality: mcesDist G₁ G₃ ≤ mcesDist G₁ G₂ + mcesDist G₂ G₃
-/

namespace ApproxMces

/-! ## Elementary Nat Absolute Difference -/

/-- Absolute difference `|a - b|` on natural numbers. -/
def absDiff (a b : Nat) : Nat :=
  if a ≤ b then b - a else a - b

@[simp] theorem absDiff_self (a : Nat) : absDiff a a = 0 := by
  simp [absDiff]

theorem absDiff_comm (a b : Nat) : absDiff a b = absDiff b a := by
  unfold absDiff; split <;> split <;> omega

@[simp] theorem absDiff_zero_right (a : Nat) : absDiff a 0 = a := by
  unfold absDiff; split <;> omega

@[simp] theorem absDiff_zero_left (b : Nat) : absDiff 0 b = b := by
  unfold absDiff; split <;> omega

theorem absDiff_eq_zero (a b : Nat) : absDiff a b = 0 ↔ a = b := by
  unfold absDiff; split <;> omega

theorem absDiff_add_two_min (a b : Nat) : absDiff a b + 2 * min a b = a + b := by
  unfold absDiff; split <;> omega

theorem absDiff_triangle (a b c : Nat) : absDiff a c ≤ absDiff a b + absDiff b c := by
  unfold absDiff; split <;> split <;> split <;> omega

theorem absDiff_mul_left (k a b : Nat) : k * absDiff a b = absDiff (k * a) (k * b) := by
  unfold absDiff
  by_cases h : a ≤ b
  · have hk : k * a ≤ k * b := Nat.mul_le_mul_left k h
    simp [h, hk, Nat.mul_sub]
  · have hk : ¬(k * a ≤ k * b) ∨ k = 0 := by
      by_cases hz : k = 0
      · exact Or.inr hz
      · left; intro hle; exact h (Nat.le_of_mul_le_mul_left hle (Nat.pos_of_ne_zero hz))
    rcases hk with hgt | rfl
    · simp [h, hgt, Nat.mul_sub]
    · simp

theorem absDiff_swap_le {a₁ a₂ b₁ b₂ : Nat} (ha : a₁ ≤ a₂) (hb : b₁ ≤ b₂) :
    absDiff a₁ b₁ + absDiff a₂ b₂ ≤ absDiff a₁ b₂ + absDiff a₂ b₁ := by
  unfold absDiff; split <;> split <;> split <;> split <;> omega

theorem le_absDiff_add (a b : Nat) : a ≤ absDiff a b + b := by
  unfold absDiff; split <;> omega

theorem le_add_absDiff (a b : Nat) : b ≤ a + absDiff a b := by
  unfold absDiff; split <;> omega

/-! ## Finite Sums over `Fin n` -/

/-- Exact finite sum over `Fin n` without external dependencies. -/
def sumFin : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumFin n (fun i => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

@[simp] theorem sumFin_zero (n : Nat) : sumFin n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumFin, ih]

theorem sumFin_congr {n : Nat} {f g : Fin n → Nat} (h : ∀ i, f i = g i) :
    sumFin n f = sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => h i.castSucc), h ⟨n, Nat.lt_succ_self n⟩]

theorem sumFin_add {n : Nat} (f g : Fin n → Nat) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem sumFin_mul_left {n : Nat} (c : Nat) (f : Fin n → Nat) :
    sumFin n (fun i => c * f i) = c * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc), Nat.mul_add]

theorem sumFin_le {n : Nat} {f g : Fin n → Nat} (h : ∀ i, f i ≤ g i) :
    sumFin n f ≤ sumFin n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [sumFin]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h ⟨n, Nat.lt_succ_self n⟩
    omega

theorem sumFin_swap {n m : Nat} (f : Fin n → Fin m → Nat) :
    sumFin n (fun i => sumFin m (fun j => f i j)) =
    sumFin m (fun j => sumFin n (fun i => f i j)) := by
  induction n with
  | zero =>
    simp [sumFin]
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← sumFin_add]

theorem sumFin_single {n : Nat} (j : Fin n) (c : Nat) :
    sumFin n (fun i => if i = j then c else 0) = c := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    simp only [sumFin]
    by_cases hlast : j.val = n
    · have hj : j = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hlast
      subst hj
      have hzero : sumFin n (fun i : Fin n => if i.castSucc = ⟨n, Nat.lt_succ_self n⟩ then c else 0) = 0 := by
        rw [← sumFin_zero n]
        apply sumFin_congr
        intro i
        have hne : i.castSucc ≠ ⟨n, Nat.lt_succ_self n⟩ := by
          intro h; have := congrArg Fin.val h; simp [Fin.castSucc] at this; omega
        simp [hne]
      rw [hzero]
      simp
    · have hlt : j.val < n := by omega
      let j' : Fin n := ⟨j.val, hlt⟩
      have hj : j = j'.castSucc := by ext; rfl
      rw [hj]
      have hne_last : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) ≠ j'.castSucc := by
        intro h; have := congrArg Fin.val h; simp [Fin.castSucc] at this; omega
      simp only [hne_last, ↓reduceIte, Nat.add_zero]
      have hcong : sumFin n (fun i : Fin n => if i.castSucc = j'.castSucc then c else 0) =
                   sumFin n (fun i : Fin n => if i = j' then c else 0) := by
        apply sumFin_congr
        intro i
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

theorem sumFin_single_pred {n : Nat} (j : Fin n) (f : Fin n → Nat) :
    sumFin n (fun i => if i = j then f i else 0) = f j := by
  have h : sumFin n (fun i => if i = j then f i else 0) =
           sumFin n (fun i => if i = j then f j else 0) := by
    apply sumFin_congr
    intro i
    by_cases hij : i = j <;> simp [hij]
  rw [h, sumFin_single]

theorem sumFin_split_at {n : Nat} (j : Fin n) (f : Fin n → Nat) :
    sumFin n f = f j + sumFin n (fun i => if i = j then 0 else f i) := by
  have h : sumFin n f = sumFin n (fun i => (if i = j then f i else 0) + (if i = j then 0 else f i)) := by
    apply sumFin_congr
    intro i
    by_cases hij : i = j <;> simp [hij]
  rw [h, sumFin_add, sumFin_single_pred]

/-- Partial-bijection change of variables for finite sums. -/
theorem sumFin_pbij {n₁ n₂ : Nat}
    (fwd : Fin n₁ → Option (Fin n₂)) (bwd : Fin n₂ → Option (Fin n₁))
    (hfb : ∀ u v, fwd u = some v ↔ bwd v = some u)
    (f : Fin n₁ → Fin n₂ → Nat) :
    sumFin n₁ (fun u => match fwd u with | some v => f u v | none => 0) =
    sumFin n₂ (fun v => match bwd v with | some u => f u v | none => 0) := by
  have hL : sumFin n₁ (fun u => match fwd u with | some v => f u v | none => 0) =
            sumFin n₁ (fun u => sumFin n₂ (fun v => if fwd u = some v then f u v else 0)) := by
    apply sumFin_congr
    intro u
    cases hf : fwd u with
    | none =>
      simp
    | some v₀ =>
      have h1 : sumFin n₂ (fun v => if some v₀ = some v then f u v else 0) =
                sumFin n₂ (fun v => if v = v₀ then f u v else 0) := by
        apply sumFin_congr
        intro v
        by_cases hv : v = v₀
        · subst hv; simp
        · have hv' : v₀ ≠ v := fun h => hv h.symm
          simp [hv, hv']
      rw [h1, sumFin_single_pred]
  have hR : sumFin n₂ (fun v => match bwd v with | some u => f u v | none => 0) =
            sumFin n₂ (fun v => sumFin n₁ (fun u => if bwd v = some u then f u v else 0)) := by
    apply sumFin_congr
    intro v
    cases hb : bwd v with
    | none =>
      simp
    | some u₀ =>
      have h1 : sumFin n₁ (fun u => if some u₀ = some u then f u v else 0) =
                sumFin n₁ (fun u => if u = u₀ then f u v else 0) := by
        apply sumFin_congr
        intro u
        by_cases hu : u = u₀
        · subst hu; simp
        · have hu' : u₀ ≠ u := fun h => hu h.symm
          simp [hu, hu']
      rw [h1, sumFin_single_pred]
  rw [hL, hR, sumFin_swap]
  apply sumFin_congr
  intro v
  apply sumFin_congr
  intro u
  by_cases h : fwd u = some v
  · simp [h, (hfb u v).mp h]
  · have hb : bwd v ≠ some u := fun hb => h ((hfb u v).mpr hb)
    simp [h, hb]

/-- Double-sum partial-bijection change of variables. -/
theorem sumFin_pbij_pair {n₁ n₂ : Nat}
    (fwd : Fin n₁ → Option (Fin n₂)) (bwd : Fin n₂ → Option (Fin n₁))
    (hfb : ∀ u v, fwd u = some v ↔ bwd v = some u)
    (f : Fin n₁ → Fin n₁ → Fin n₂ → Fin n₂ → Nat) :
    sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
      match fwd u₁, fwd u₂ with
      | some v₁, some v₂ => f u₁ u₂ v₁ v₂
      | _, _ => 0)) =
    sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
      match bwd v₁, bwd v₂ with
      | some u₁, some u₂ => f u₁ u₂ v₁ v₂
      | _, _ => 0)) := by
  have hstep1 :
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match fwd u₁, fwd u₂ with
        | some v₁, some v₂ => f u₁ u₂ v₁ v₂
        | _, _ => 0)) =
      sumFin n₁ (fun u₁ => match fwd u₁ with
        | some v₁ => sumFin n₁ (fun u₂ => match fwd u₂ with | some v₂ => f u₁ u₂ v₁ v₂ | none => 0)
        | none => 0) := by
    apply sumFin_congr
    intro u₁
    cases fwd u₁ with
    | none => simp
    | some v₁ =>
      apply sumFin_congr; intro u₂
      cases fwd u₂ <;> rfl
  rw [hstep1]
  rw [sumFin_pbij fwd bwd hfb (fun u₁ v₁ =>
        sumFin n₁ (fun u₂ => match fwd u₂ with | some v₂ => f u₁ u₂ v₁ v₂ | none => 0))]
  apply sumFin_congr
  intro v₁
  cases hb₁ : bwd v₁ with
  | none =>
    simp
  | some u₁ =>
    dsimp only
    rw [sumFin_pbij fwd bwd hfb (fun u₂ v₂ => f u₁ u₂ v₁ v₂)]
    apply sumFin_congr; intro v₂
    cases bwd v₂ <;> rfl

/-- Split sum over `Fin (n₁ + n₂)` into left and right blocks. -/
theorem sumFin_add_split {n₁ n₂ : Nat} (f : Fin (n₁ + n₂) → Nat) :
    sumFin (n₁ + n₂) f =
    sumFin n₁ (fun i => f (Fin.castAdd n₂ i)) +
    sumFin n₂ (fun j => f (Fin.natAdd n₁ j)) := by
  induction n₂ with
  | zero =>
    simp [sumFin]
  | succ n₂ ih =>
    show sumFin (n₁ + n₂ + 1) f = _
    simp only [sumFin]
    have h1 := ih (fun k => f k.castSucc)
    have hcast : ∀ i : Fin n₁, (Fin.castAdd n₂ i).castSucc = Fin.castAdd (n₂ + 1) i := by
      intro i; ext; rfl
    have hnat : ∀ j : Fin n₂, (Fin.natAdd n₁ j).castSucc = Fin.natAdd n₁ j.castSucc := by
      intro j; ext; rfl
    have hlast : (⟨n₁ + n₂, Nat.lt_succ_self (n₁ + n₂)⟩ : Fin (n₁ + n₂ + 1)) =
                 Fin.natAdd n₁ ⟨n₂, Nat.lt_succ_self n₂⟩ := by
      ext; rfl
    rw [h1]
    rw [sumFin_congr (fun i => congrArg f (hcast i))]
    rw [sumFin_congr (fun j => congrArg f (hnat j))]
    rw [hlast]
    omega

/-- Any symmetric, loopless `Nat` matrix has an even sum over all ordered pairs. -/
theorem sumFin_symm_loopless_even {n : Nat} (M : Fin n → Fin n → Nat)
    (hsymm : ∀ i j, M i j = M j i) (hdiag : ∀ i, M i i = 0) :
    ∃ k, sumFin n (fun i => sumFin n (fun j => M i j)) = 2 * k := by
  induction n with
  | zero => exact ⟨0, by simp [sumFin]⟩
  | succ n ih =>
    let M' : Fin n → Fin n → Nat := fun i j => M i.castSucc j.castSucc
    obtain ⟨k', hk'⟩ := ih M' (fun i j => hsymm _ _) (fun i => hdiag _)
    let last : Fin (n + 1) := ⟨n, Nat.lt_succ_self n⟩
    let rowSum := sumFin n (fun i => M i.castSucc last)
    refine ⟨k' + rowSum, ?_⟩
    simp only [sumFin]
    have h1 : sumFin n (fun i => sumFin n (fun j => M i.castSucc j.castSucc) + M i.castSucc last) =
              sumFin n (fun i => sumFin n (fun j => M' i j)) + rowSum := by
      rw [sumFin_add]
    have h2 : sumFin n (fun j => M last j.castSucc) = rowSum := by
      apply sumFin_congr
      intro j
      exact hsymm last j.castSucc
    rw [h1, hk', h2, hdiag last]
    omega

/-! ## Labeled Weighted Molecular Graphs -/

/-- A simple, undirected, vertex-labeled, integer-weighted molecular graph on `Fin n`.
    Bond weights are stored as exact natural numbers (e.g., doubled RDKit weights:
    0 = no bond, 2 = single, 3 = aromatic, 4 = double, 6 = triple). -/
structure MolGraph (n : Nat) where
  label : Fin n → Nat
  w : Fin n → Fin n → Nat
  symm : ∀ u v, w u v = w v u
  loopless : ∀ u, w u u = 0

/-- Weighted degree of vertex `u` in `G`. -/
def wdeg {n : Nat} (G : MolGraph n) (u : Fin n) : Nat :=
  sumFin n (fun v => G.w u v)

/-- Doubled total edge weight `2 * W(G) = ∑_u ∑_v w(u, v) = ∑_u wdeg(u)`. -/
def twoW {n : Nat} (G : MolGraph n) : Nat :=
  sumFin n (fun u => wdeg G u)

theorem twoW_even {n : Nat} (G : MolGraph n) : ∃ k, twoW G = 2 * k :=
  sumFin_symm_loopless_even G.w G.symm G.loopless

/-! ## Label-Preserving Partial Bijections -/

/-- A label-preserving partial bijection `π : V₁ ⇀ V₂` between molecular graphs. -/
structure PartialBij {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) where
  fwd : Fin n₁ → Option (Fin n₂)
  bwd : Fin n₂ → Option (Fin n₁)
  fwd_bwd : ∀ u v, fwd u = some v ↔ bwd v = some u
  label_pres : ∀ u v, fwd u = some v → G₁.label u = G₂.label v

namespace PartialBij

/-- The empty partial bijection (leaves all atoms unmatched). -/
def empty {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) : PartialBij G₁ G₂ where
  fwd := fun _ => none
  bwd := fun _ => none
  fwd_bwd := by intro u v; simp
  label_pres := by intro u v h; cases h

/-- The identity bijection on a graph `G`. -/
def id {n : Nat} (G : MolGraph n) : PartialBij G G where
  fwd := some
  bwd := some
  fwd_bwd := by intro u v; simp [eq_comm]
  label_pres := by intro u v h; cases h; rfl

/-- Inverse of a partial bijection. -/
def symm {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (π : PartialBij G₁ G₂) : PartialBij G₂ G₁ where
  fwd := π.bwd
  bwd := π.fwd
  fwd_bwd := fun v u => (π.fwd_bwd u v).symm
  label_pres := fun v u h => (π.label_pres u v ((π.fwd_bwd u v).mpr h)).symm

/-- Composition of compatible partial bijections. -/
def comp {n₁ n₂ n₃ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {G₃ : MolGraph n₃}
    (π₁₂ : PartialBij G₁ G₂) (π₂₃ : PartialBij G₂ G₃) : PartialBij G₁ G₃ where
  fwd := fun u => match π₁₂.fwd u with | some v => π₂₃.fwd v | none => none
  bwd := fun w => match π₂₃.bwd w with | some v => π₁₂.bwd v | none => none
  fwd_bwd := by
    intro u w
    constructor
    · intro h
      cases h1 : π₁₂.fwd u with
      | none => simp [h1] at h
      | some v =>
        simp [h1] at h
        have hb2 := (π₂₃.fwd_bwd v w).mp h
        have hb1 := (π₁₂.fwd_bwd u v).mp h1
        simp [hb2, hb1]
    · intro h
      cases h2 : π₂₃.bwd w with
      | none => simp [h2] at h
      | some v =>
        simp [h2] at h
        have hf1 := (π₁₂.fwd_bwd u v).mpr h
        have hf2 := (π₂₃.fwd_bwd v w).mpr h2
        simp [hf1, hf2]
  label_pres := by
    intro u w h
    cases h1 : π₁₂.fwd u with
    | none => simp [h1] at h
    | some v =>
      simp [h1] at h
      exact (π₁₂.label_pres u v h1).trans (π₂₃.label_pres v w h)

theorem fwd_inj {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (π : PartialBij G₁ G₂) {u₁ u₂ : Fin n₁} {v : Fin n₂}
    (h1 : π.fwd u₁ = some v) (h2 : π.fwd u₂ = some v) : u₁ = u₂ := by
  have hb1 := (π.fwd_bwd u₁ v).mp h1
  have hb2 := (π.fwd_bwd u₂ v).mp h2
  rw [hb1] at hb2
  cases hb2
  rfl

theorem bwd_inj {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (π : PartialBij G₁ G₂) {v₁ v₂ : Fin n₂} {u : Fin n₁}
    (h1 : π.bwd v₁ = some u) (h2 : π.bwd v₂ = some u) : v₁ = v₂ := by
  have hf1 := (π.fwd_bwd u v₁).mpr h1
  have hf2 := (π.fwd_bwd u v₂).mpr h2
  rw [hf1] at hf2
  cases hf2
  rfl

end PartialBij

/-! ## Exact MCES Objective and Overlap-Distance Duality -/

/-- Doubled mismatch cost across pairs mapped by `π`. -/
def matchedPairCost {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) : Nat :=
  sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match π.fwd u₁, π.fwd u₂ with
    | some v₁, some v₂ => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
    | _, _ => 0))

/-- Doubled cost of edges in `G₁` with at least one unmapped endpoint. -/
def unmatchedCost₁ {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) : Nat :=
  sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match π.fwd u₁, π.fwd u₂ with
    | some _, some _ => 0
    | _, _ => G₁.w u₁ u₂))

/-- Doubled cost of edges in `G₂` with at least one unmapped endpoint. -/
def unmatchedCost₂ {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) : Nat :=
  sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
    match π.bwd v₁, π.bwd v₂ with
    | some _, some _ => 0
    | _, _ => G₂.w v₁ v₂))

/-- Exact doubled MCES distance of a label-preserving partial bijection `π`
    (equals `2 * D(π)`, where every undirected edge is counted symmetrically). -/
def twoCost {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) : Nat :=
  matchedPairCost G₁ G₂ π + unmatchedCost₁ G₁ G₂ π + unmatchedCost₂ G₁ G₂ π

/-- Doubled common-edge overlap `2 * Overlap(π)` induced by `π`. -/
def twoOverlap {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) : Nat :=
  sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match π.fwd u₁, π.fwd u₂ with
    | some v₁, some v₂ => min (G₁.w u₁ u₂) (G₂.w v₁ v₂)
    | _, _ => 0))

/-- Headline Theorem: Exact Overlap-Distance Duality.
    For every partial bijection `π`,
    `twoCost G₁ G₂ π + 2 * twoOverlap G₁ G₂ π = twoW G₁ + twoW G₂`. -/
theorem twoCost_overlap_duality {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) :
    twoCost G₁ G₂ π + 2 * twoOverlap G₁ G₂ π = twoW G₁ + twoW G₂ := by
  unfold twoCost matchedPairCost unmatchedCost₁ unmatchedCost₂ twoOverlap twoW wdeg
  have h1 :
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with
        | some v₁, some v₂ => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
        | _, _ => 0)) +
      2 * sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with
        | some v₁, some v₂ => min (G₁.w u₁ u₂) (G₂.w v₁ v₂)
        | _, _ => 0)) =
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with
        | some v₁, some v₂ => G₁.w u₁ u₂ + G₂.w v₁ v₂
        | _, _ => 0)) := by
    rw [← sumFin_mul_left]
    have hmul : sumFin n₁ (fun u₁ => 2 * sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with
        | some v₁, some v₂ => min (G₁.w u₁ u₂) (G₂.w v₁ v₂)
        | _, _ => 0)) =
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with
        | some v₁, some v₂ => 2 * min (G₁.w u₁ u₂) (G₂.w v₁ v₂)
        | _, _ => 0)) := by
      apply sumFin_congr; intro u₁
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro u₂
      cases π.fwd u₁ <;> cases π.fwd u₂ <;> simp
    rw [hmul, ← sumFin_add]
    apply sumFin_congr; intro u₁
    rw [← sumFin_add]
    apply sumFin_congr; intro u₂
    cases π.fwd u₁ <;> cases π.fwd u₂ <;> simp [absDiff_add_two_min]
  have hsplit :
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with
        | some v₁, some v₂ => G₁.w u₁ u₂ + G₂.w v₁ v₂
        | _, _ => 0)) =
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with
        | some _, some _ => G₁.w u₁ u₂
        | _, _ => 0)) +
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with
        | some v₁, some v₂ => G₂.w v₁ v₂
        | _, _ => 0)) := by
    rw [← sumFin_add]
    apply sumFin_congr; intro u₁
    rw [← sumFin_add]
    apply sumFin_congr; intro u₂
    cases π.fwd u₁ <;> cases π.fwd u₂ <;> simp
  have hG1 :
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with | some _, some _ => G₁.w u₁ u₂ | _, _ => 0)) +
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with | some _, some _ => 0 | _, _ => G₁.w u₁ u₂)) =
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ => G₁.w u₁ u₂)) := by
    rw [← sumFin_add]
    apply sumFin_congr; intro u₁
    rw [← sumFin_add]
    apply sumFin_congr; intro u₂
    cases π.fwd u₁ <;> cases π.fwd u₂ <;> simp
  have hG2_change :
      sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match π.fwd u₁, π.fwd u₂ with | some v₁, some v₂ => G₂.w v₁ v₂ | _, _ => 0)) =
      sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
        match π.bwd v₁, π.bwd v₂ with | some _, some _ => G₂.w v₁ v₂ | _, _ => 0)) :=
    sumFin_pbij_pair π.fwd π.bwd π.fwd_bwd (fun _ _ v₁ v₂ => G₂.w v₁ v₂)
  have hG2 :
      sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
        match π.bwd v₁, π.bwd v₂ with | some _, some _ => G₂.w v₁ v₂ | _, _ => 0)) +
      sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
        match π.bwd v₁, π.bwd v₂ with | some _, some _ => 0 | _, _ => G₂.w v₁ v₂)) =
      sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ => G₂.w v₁ v₂)) := by
    rw [← sumFin_add]
    apply sumFin_congr; intro v₁
    rw [← sumFin_add]
    apply sumFin_congr; intro v₂
    cases π.bwd v₁ <;> cases π.bwd v₂ <;> simp
  omega

/-- Every doubled MCES cost is even (counting each undirected edge twice). -/
theorem twoCost_even {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) : ∃ k, twoCost G₁ G₂ π = 2 * k := by
  have hd := twoCost_overlap_duality G₁ G₂ π
  obtain ⟨k1, hk1⟩ := twoW_even G₁
  obtain ⟨k2, hk2⟩ := twoW_even G₂
  have hov : ∃ ko, twoOverlap G₁ G₂ π = 2 * ko := by
    apply sumFin_symm_loopless_even
    · intro u₁ u₂
      cases π.fwd u₁ <;> cases π.fwd u₂ <;> simp [G₁.symm, G₂.symm]
    · intro u
      cases π.fwd u <;> simp [G₁.loopless, G₂.loopless]
  obtain ⟨ko, hko⟩ := hov
  refine ⟨k1 + k2 - 2 * ko, ?_⟩
  omega

theorem twoCost_symm {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) : twoCost G₁ G₂ π = twoCost G₂ G₁ π.symm := by
  unfold twoCost matchedPairCost unmatchedCost₁ unmatchedCost₂ PartialBij.symm
  dsimp only
  have hm := sumFin_pbij_pair π.fwd π.bwd π.fwd_bwd
    (fun u₁ u₂ v₁ v₂ => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂))
  have hm2 : sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
      match π.bwd v₁, π.bwd v₂ with
      | some u₁, some u₂ => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
      | _, _ => 0)) =
    sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
      match π.bwd v₁, π.bwd v₂ with
      | some u₁, some u₂ => absDiff (G₂.w v₁ v₂) (G₁.w u₁ u₂)
      | _, _ => 0)) := by
    apply sumFin_congr; intro v₁
    apply sumFin_congr; intro v₂
    cases π.bwd v₁ <;> cases π.bwd v₂ <;> simp [absDiff_comm]
  omega

theorem twoCost_id {n : Nat} (G : MolGraph n) : twoCost G G (PartialBij.id G) = 0 := by
  simp [twoCost, matchedPairCost, unmatchedCost₁, unmatchedCost₂, PartialBij.id]

theorem twoCost_empty {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    twoCost G₁ G₂ (PartialBij.empty G₁ G₂) = twoW G₁ + twoW G₂ := by
  simp [twoCost, matchedPairCost, unmatchedCost₁, unmatchedCost₂, PartialBij.empty, twoW, wdeg]

/-- Triangle inequality at the level of partial bijections. -/
theorem twoCost_comp_triangle {n₁ n₂ n₃ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (G₃ : MolGraph n₃)
    (π₁₂ : PartialBij G₁ G₂) (π₂₃ : PartialBij G₂ G₃) :
    twoCost G₁ G₃ (π₁₂.comp π₂₃) ≤ twoCost G₁ G₂ π₁₂ + twoCost G₂ G₃ π₂₃ := by
  -- Split G₁-pairs into: (a) mapped by both, (b) mapped by π₁₂ only, (c) unmapped by π₁₂.
  -- Split G₂-pairs into: (a') from G₁ and to G₃, (b') from G₁ only, (c') to G₃ only, (d') neither.
  -- Split G₃-pairs into: (a'') from both, (c'') from π₂₃ only, (e'') unmapped by π₂₃.
  let c13_both := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match π₁₂.fwd u₁, π₁₂.fwd u₂ with
    | some v₁, some v₂ =>
      match π₂₃.fwd v₁, π₂₃.fwd v₂ with
      | some w₁, some w₂ => absDiff (G₁.w u₁ u₂) (G₃.w w₁ w₂)
      | _, _ => 0
    | _, _ => 0))
  let c13_u1_mid := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match π₁₂.fwd u₁, π₁₂.fwd u₂ with
    | some v₁, some v₂ =>
      match π₂₃.fwd v₁, π₂₃.fwd v₂ with
      | some _, some _ => 0
      | _, _ => G₁.w u₁ u₂
    | _, _ => 0))
  let c13_u1_far := unmatchedCost₁ G₁ G₂ π₁₂
  let c13_u3_mid := sumFin n₃ (fun w₁ => sumFin n₃ (fun w₂ =>
    match π₂₃.bwd w₁, π₂₃.bwd w₂ with
    | some v₁, some v₂ =>
      match π₁₂.bwd v₁, π₁₂.bwd v₂ with
      | some _, some _ => 0
      | _, _ => G₃.w w₁ w₂
    | _, _ => 0))
  let c13_u3_far := unmatchedCost₂ G₂ G₃ π₂₃
  -- Decompose LHS = c13_both + c13_u1_mid + c13_u1_far + c13_u3_mid + c13_u3_far
  have hLHS : twoCost G₁ G₃ (π₁₂.comp π₂₃) =
      c13_both + c13_u1_mid + c13_u1_far + c13_u3_mid + c13_u3_far := by
    unfold twoCost matchedPairCost unmatchedCost₁ unmatchedCost₂ PartialBij.comp
    dsimp only [c13_both, c13_u1_mid, c13_u1_far, c13_u3_mid, c13_u3_far]
    have hM : sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match (match π₁₂.fwd u₁ with | some v => π₂₃.fwd v | none => none),
              (match π₁₂.fwd u₂ with | some v => π₂₃.fwd v | none => none) with
        | some w₁, some w₂ => absDiff (G₁.w u₁ u₂) (G₃.w w₁ w₂)
        | _, _ => 0)) = c13_both := by
      apply sumFin_congr; intro u₁; apply sumFin_congr; intro u₂
      cases π₁₂.fwd u₁ <;> cases π₁₂.fwd u₂ <;> simp
    have hU1 : sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
        match (match π₁₂.fwd u₁ with | some v => π₂₃.fwd v | none => none),
              (match π₁₂.fwd u₂ with | some v => π₂₃.fwd v | none => none) with
        | some _, some _ => 0
        | _, _ => G₁.w u₁ u₂)) = c13_u1_mid + c13_u1_far := by
      dsimp only [c13_u1_mid, c13_u1_far, unmatchedCost₁]
      rw [← sumFin_add]
      apply sumFin_congr; intro u₁
      rw [← sumFin_add]
      apply sumFin_congr; intro u₂
      cases h1 : π₁₂.fwd u₁ <;> cases h2 : π₁₂.fwd u₂ <;> simp
      all_goals
        try (rename_i v₁ v₂; cases π₂₃.fwd v₁ <;> cases π₂₃.fwd v₂ <;> simp)
    have hU3 : sumFin n₃ (fun w₁ => sumFin n₃ (fun w₂ =>
        match (match π₂₃.bwd w₁ with | some v => π₁₂.bwd v | none => none),
              (match π₂₃.bwd w₂ with | some v => π₁₂.bwd v | none => none) with
        | some _, some _ => 0
        | _, _ => G₃.w w₁ w₂)) = c13_u3_mid + c13_u3_far := by
      dsimp only [c13_u3_mid, c13_u3_far, unmatchedCost₂]
      rw [← sumFin_add]
      apply sumFin_congr; intro w₁
      rw [← sumFin_add]
      apply sumFin_congr; intro w₂
      cases h1 : π₂₃.bwd w₁ <;> cases h2 : π₂₃.bwd w₂ <;> simp
      all_goals
        try (rename_i v₁ v₂; cases π₁₂.bwd v₁ <;> cases π₁₂.bwd v₂ <;> simp)
    rw [hM, hU1, hU3]; omega
  -- Now bound each piece using matchedPairCost / unmatchedCost pieces of π₁₂ and π₂₃!
  -- Piece 1: c13_both ≤ m12_both + m23_both
  let m12_both := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match π₁₂.fwd u₁, π₁₂.fwd u₂ with
    | some v₁, some v₂ =>
      match π₂₃.fwd v₁, π₂₃.fwd v₂ with
      | some _, some _ => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
      | _, _ => 0
    | _, _ => 0))
  let m12_mid := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match π₁₂.fwd u₁, π₁₂.fwd u₂ with
    | some v₁, some v₂ =>
      match π₂₃.fwd v₁, π₂₃.fwd v₂ with
      | some _, some _ => 0
      | _, _ => absDiff (G₁.w u₁ u₂) (G₂.w v₁ v₂)
    | _, _ => 0))
  have hm12_split : matchedPairCost G₁ G₂ π₁₂ = m12_both + m12_mid := by
    unfold matchedPairCost; dsimp only [m12_both, m12_mid]
    rw [← sumFin_add]; apply sumFin_congr; intro u₁
    rw [← sumFin_add]; apply sumFin_congr; intro u₂
    cases h1 : π₁₂.fwd u₁ <;> cases h2 : π₁₂.fwd u₂ <;> simp
    rename_i v₁ v₂; cases π₂₃.fwd v₁ <;> cases π₂₃.fwd v₂ <;> simp
  let m23_both_via_G1 := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match π₁₂.fwd u₁, π₁₂.fwd u₂ with
    | some v₁, some v₂ =>
      match π₂₃.fwd v₁, π₂₃.fwd v₂ with
      | some w₁, some w₂ => absDiff (G₂.w v₁ v₂) (G₃.w w₁ w₂)
      | _, _ => 0
    | _, _ => 0))
  let m23_both := sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
    match π₁₂.bwd v₁, π₁₂.bwd v₂ with
    | some _, some _ =>
      match π₂₃.fwd v₁, π₂₃.fwd v₂ with
      | some w₁, some w₂ => absDiff (G₂.w v₁ v₂) (G₃.w w₁ w₂)
      | _, _ => 0
    | _, _ => 0))
  let m23_mid := sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
    match π₁₂.bwd v₁, π₁₂.bwd v₂ with
    | some _, some _ => 0
    | _, _ =>
      match π₂₃.fwd v₁, π₂₃.fwd v₂ with
      | some w₁, some w₂ => absDiff (G₂.w v₁ v₂) (G₃.w w₁ w₂)
      | _, _ => 0))
  have hm23_eq : m23_both_via_G1 = m23_both :=
    sumFin_pbij_pair π₁₂.fwd π₁₂.bwd π₁₂.fwd_bwd (fun _ _ v₁ v₂ =>
      match π₂₃.fwd v₁, π₂₃.fwd v₂ with
      | some w₁, some w₂ => absDiff (G₂.w v₁ v₂) (G₃.w w₁ w₂)
      | _, _ => 0)
  have hm23_split : matchedPairCost G₂ G₃ π₂₃ = m23_both + m23_mid := by
    unfold matchedPairCost; dsimp only [m23_both, m23_mid]
    rw [← sumFin_add]; apply sumFin_congr; intro v₁
    rw [← sumFin_add]; apply sumFin_congr; intro v₂
    cases π₁₂.bwd v₁ <;> cases π₁₂.bwd v₂ <;> cases π₂₃.fwd v₁ <;> cases π₂₃.fwd v₂ <;> simp
  have hbound_both : c13_both ≤ m12_both + m23_both_via_G1 := by
    dsimp only [c13_both, m12_both, m23_both_via_G1]
    rw [← sumFin_add]
    apply sumFin_le; intro u₁
    rw [← sumFin_add]
    apply sumFin_le; intro u₂
    cases h1 : π₁₂.fwd u₁ <;> cases h2 : π₁₂.fwd u₂ <;> simp
    rename_i v₁ v₂
    cases π₂₃.fwd v₁ <;> cases π₂₃.fwd v₂ <;> simp [absDiff_triangle]
  -- Piece 2: c13_u1_mid ≤ m12_mid + u2_from_G1_unmapped_23 ≤ m12_mid + unmatchedCost₁ G₂ G₃ π₂₃
  let u2_mid1_via_G1 := sumFin n₁ (fun u₁ => sumFin n₁ (fun u₂ =>
    match π₁₂.fwd u₁, π₁₂.fwd u₂ with
    | some v₁, some v₂ =>
      match π₂₃.fwd v₁, π₂₃.fwd v₂ with
      | some _, some _ => 0
      | _, _ => G₂.w v₁ v₂
    | _, _ => 0))
  have hbound_u1_mid : c13_u1_mid ≤ m12_mid + u2_mid1_via_G1 := by
    dsimp only [c13_u1_mid, m12_mid, u2_mid1_via_G1]
    rw [← sumFin_add]; apply sumFin_le; intro u₁
    rw [← sumFin_add]; apply sumFin_le; intro u₂
    cases h1 : π₁₂.fwd u₁ <;> cases h2 : π₁₂.fwd u₂ <;> simp
    rename_i v₁ v₂
    cases π₂₃.fwd v₁ <;> cases π₂₃.fwd v₂ <;> simp [le_absDiff_add]
  have hu2_mid1_le : u2_mid1_via_G1 ≤ unmatchedCost₁ G₂ G₃ π₂₃ := by
    have heq : u2_mid1_via_G1 = sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
        match π₁₂.bwd v₁, π₁₂.bwd v₂ with
        | some _, some _ =>
          match π₂₃.fwd v₁, π₂₃.fwd v₂ with
          | some _, some _ => 0
          | _, _ => G₂.w v₁ v₂
        | _, _ => 0)) :=
      sumFin_pbij_pair π₁₂.fwd π₁₂.bwd π₁₂.fwd_bwd (fun _ _ v₁ v₂ =>
        match π₂₃.fwd v₁, π₂₃.fwd v₂ with | some _, some _ => 0 | _, _ => G₂.w v₁ v₂)
    rw [heq]
    unfold unmatchedCost₁
    apply sumFin_le; intro v₁; apply sumFin_le; intro v₂
    cases π₁₂.bwd v₁ <;> cases π₁₂.bwd v₂ <;> cases π₂₃.fwd v₁ <;> cases π₂₃.fwd v₂ <;> simp
  -- Piece 3: c13_u3_mid ≤ u2_mid3_via_G3 + m23_mid_via_G3
  have hm23_mid_eq : m23_mid = sumFin n₃ (fun w₁ => sumFin n₃ (fun w₂ =>
      match π₂₃.bwd w₁, π₂₃.bwd w₂ with
      | some v₁, some v₂ =>
        match π₁₂.bwd v₁, π₁₂.bwd v₂ with
        | some _, some _ => 0
        | _, _ => absDiff (G₂.w v₁ v₂) (G₃.w w₁ w₂)
      | _, _ => 0)) := by
    have hreorder : m23_mid = sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
        match π₂₃.fwd v₁, π₂₃.fwd v₂ with
        | some w₁, some w₂ =>
          match π₁₂.bwd v₁, π₁₂.bwd v₂ with
          | some _, some _ => 0
          | _, _ => absDiff (G₂.w v₁ v₂) (G₃.w w₁ w₂)
        | _, _ => 0)) := by
      dsimp only [m23_mid]
      apply sumFin_congr; intro v₁; apply sumFin_congr; intro v₂
      cases π₁₂.bwd v₁ <;> cases π₁₂.bwd v₂ <;> cases π₂₃.fwd v₁ <;> cases π₂₃.fwd v₂ <;> rfl
    rw [hreorder]
    exact sumFin_pbij_pair π₂₃.fwd π₂₃.bwd π₂₃.fwd_bwd (fun v₁ v₂ w₁ w₂ =>
      match π₁₂.bwd v₁, π₁₂.bwd v₂ with
      | some _, some _ => 0
      | _, _ => absDiff (G₂.w v₁ v₂) (G₃.w w₁ w₂))
  let u2_mid3_via_G3 := sumFin n₃ (fun w₁ => sumFin n₃ (fun w₂ =>
    match π₂₃.bwd w₁, π₂₃.bwd w₂ with
    | some v₁, some v₂ =>
      match π₁₂.bwd v₁, π₁₂.bwd v₂ with
      | some _, some _ => 0
      | _, _ => G₂.w v₁ v₂
    | _, _ => 0))
  have hbound_u3_mid : c13_u3_mid ≤ u2_mid3_via_G3 + m23_mid := by
    rw [hm23_mid_eq]
    dsimp only [c13_u3_mid, u2_mid3_via_G3]
    rw [← sumFin_add]; apply sumFin_le; intro w₁
    rw [← sumFin_add]; apply sumFin_le; intro w₂
    cases h1 : π₂₃.bwd w₁ <;> cases h2 : π₂₃.bwd w₂ <;> simp
    all_goals
      try (rename_i v₁ v₂; cases π₁₂.bwd v₁ <;> cases π₁₂.bwd v₂ <;> simp [le_add_absDiff])
  have hu2_mid3_le : u2_mid3_via_G3 ≤ unmatchedCost₂ G₁ G₂ π₁₂ := by
    have heq : sumFin n₂ (fun v₁ => sumFin n₂ (fun v₂ =>
        match π₂₃.fwd v₁, π₂₃.fwd v₂ with
        | some _, some _ =>
          match π₁₂.bwd v₁, π₁₂.bwd v₂ with
          | some _, some _ => 0
          | _, _ => G₂.w v₁ v₂
        | _, _ => 0)) = u2_mid3_via_G3 :=
      sumFin_pbij_pair π₂₃.fwd π₂₃.bwd π₂₃.fwd_bwd (fun v₁ v₂ _ _ =>
        match π₁₂.bwd v₁, π₁₂.bwd v₂ with | some _, some _ => 0 | _, _ => G₂.w v₁ v₂)
    rw [← heq]
    unfold unmatchedCost₂
    apply sumFin_le; intro v₁; apply sumFin_le; intro v₂
    cases π₁₂.bwd v₁ <;> cases π₁₂.bwd v₂ <;> cases π₂₃.fwd v₁ <;> cases π₂₃.fwd v₂ <;> simp
  unfold twoCost at *
  omega

/-! ## Bounded Exact Minimum on `Nat` (Zero-Dependency Well-Ordering) -/

/-- Least natural number `k ≤ cur + fuel` satisfying `P`, returning `cur + fuel` if none < it. -/
noncomputable def natMinFrom (P : Nat → Prop) : Nat → Nat → Nat
  | cur, 0 => cur
  | cur, fuel + 1 =>
    match Classical.propDecidable (P cur) with
    | isTrue _ => cur
    | isFalse _ => natMinFrom P (cur + 1) fuel

theorem natMinFrom_spec (P : Nat → Prop) :
    ∀ cur fuel, (∃ k, cur ≤ k ∧ k ≤ cur + fuel ∧ P k) → P (natMinFrom P cur fuel) := by
  intro cur fuel
  induction fuel generalizing cur with
  | zero =>
    rintro ⟨k, h1, h2, hk⟩
    have : k = cur := Nat.le_antisymm h2 h1
    subst this; exact hk
  | succ fuel ih =>
    rintro ⟨k, h1, h2, hk⟩
    unfold natMinFrom
    cases Classical.propDecidable (P cur) with
    | isTrue hcur => exact hcur
    | isFalse hcur =>
      have hne : cur ≠ k := fun heq => hcur (heq ▸ hk)
      have hlt : cur < k := Nat.lt_of_le_of_ne h1 hne
      have h2' : k ≤ cur + 1 + fuel := by rw [Nat.add_right_comm]; exact h2
      exact ih (cur + 1) ⟨k, hlt, h2', hk⟩

theorem natMinFrom_le (P : Nat → Prop) :
    ∀ cur fuel k, cur ≤ k → P k → natMinFrom P cur fuel ≤ k := by
  intro cur fuel
  induction fuel generalizing cur with
  | zero =>
    intro k hle _; exact hle
  | succ fuel ih =>
    intro k hle hk
    unfold natMinFrom
    cases Classical.propDecidable (P cur) with
    | isTrue _ => exact hle
    | isFalse hcur =>
      have hne : cur ≠ k := fun heq => hcur (heq ▸ hk)
      exact ih (cur + 1) k (Nat.lt_of_le_of_ne hle hne) hk

/-- Least natural number satisfying `P` given an explicit upper bound `B` with `P B`. -/
noncomputable def natMin (P : Nat → Prop) (B : Nat) : Nat :=
  natMinFrom P 0 B

theorem natMin_spec (P : Nat → Prop) {B : Nat} (hB : P B) : P (natMin P B) :=
  natMinFrom_spec P 0 B ⟨B, Nat.zero_le B, by rw [Nat.zero_add]; exact Nat.le_refl B, hB⟩

theorem natMin_le (P : Nat → Prop) (B : Nat) {k : Nat} (hk : P k) : natMin P B ≤ k :=
  natMinFrom_le P 0 B k (Nat.zero_le k) hk

/-! ## Exact MCES Distance and Metric Theorems -/

/-- Exact doubled MCES distance between `G₁` and `G₂`:
    the minimum of `twoCost G₁ G₂ π` over all label-preserving partial bijections `π`. -/
noncomputable def mcesDist {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) : Nat :=
  natMin (fun d => ∃ π : PartialBij G₁ G₂, twoCost G₁ G₂ π = d) (twoW G₁ + twoW G₂)

theorem mcesDist_attained {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    ∃ π : PartialBij G₁ G₂, twoCost G₁ G₂ π = mcesDist G₁ G₂ :=
  natMin_spec (fun d => ∃ π : PartialBij G₁ G₂, twoCost G₁ G₂ π = d)
    ⟨PartialBij.empty G₁ G₂, twoCost_empty G₁ G₂⟩

theorem mcesDist_le {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂)
    (π : PartialBij G₁ G₂) : mcesDist G₁ G₂ ≤ twoCost G₁ G₂ π :=
  natMin_le (fun d => ∃ π : PartialBij G₁ G₂, twoCost G₁ G₂ π = d) (twoW G₁ + twoW G₂) ⟨π, rfl⟩

theorem mcesDist_eq_of_bounds {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂} {d : Nat}
    (hle : ∀ π : PartialBij G₁ G₂, d ≤ twoCost G₁ G₂ π)
    (hat : ∃ π : PartialBij G₁ G₂, twoCost G₁ G₂ π = d) :
    mcesDist G₁ G₂ = d := by
  obtain ⟨π₀, hπ₀⟩ := hat
  obtain ⟨πm, hπm⟩ := mcesDist_attained G₁ G₂
  have h1 : mcesDist G₁ G₂ ≤ d := hπ₀ ▸ mcesDist_le G₁ G₂ π₀
  have h2 : d ≤ mcesDist G₁ G₂ := hπm ▸ hle πm
  omega

/-- Headline Theorem: Exact MCES distance is even (in doubled-edge units). -/
theorem mcesDist_even {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    ∃ k, mcesDist G₁ G₂ = 2 * k := by
  obtain ⟨π, hπ⟩ := mcesDist_attained G₁ G₂
  rw [← hπ]
  exact twoCost_even G₁ G₂ π

/-- Headline Theorem: Symmetry of exact MCES distance. -/
theorem mcesDist_symm {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) :
    mcesDist G₁ G₂ = mcesDist G₂ G₁ := by
  obtain ⟨π₁, hπ₁⟩ := mcesDist_attained G₁ G₂
  obtain ⟨π₂, hπ₂⟩ := mcesDist_attained G₂ G₁
  have h1 : mcesDist G₂ G₁ ≤ mcesDist G₁ G₂ := by
    rw [← hπ₁, twoCost_symm]; exact mcesDist_le G₂ G₁ π₁.symm
  have h2 : mcesDist G₁ G₂ ≤ mcesDist G₂ G₁ := by
    rw [← hπ₂, twoCost_symm]; exact mcesDist_le G₁ G₂ π₂.symm
  omega

/-- Headline Theorem: Zero self-distance. -/
theorem mcesDist_self {n : Nat} (G : MolGraph n) : mcesDist G G = 0 := by
  have h := mcesDist_le G G (PartialBij.id G)
  rw [twoCost_id] at h
  omega

/-- Headline Theorem: Triangle inequality for exact weighted MCES distance. -/
theorem mcesDist_triangle {n₁ n₂ n₃ : Nat}
    (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) (G₃ : MolGraph n₃) :
    mcesDist G₁ G₃ ≤ mcesDist G₁ G₂ + mcesDist G₂ G₃ := by
  obtain ⟨π₁₂, h12⟩ := mcesDist_attained G₁ G₂
  obtain ⟨π₂₃, h23⟩ := mcesDist_attained G₂ G₃
  have h := mcesDist_le G₁ G₃ (π₁₂.comp π₂₃)
  have ht := twoCost_comp_triangle G₁ G₂ G₃ π₁₂ π₂₃
  omega

/-- Label- and weight-preserving graph isomorphism. -/
structure MolIso {n₁ n₂ : Nat} (G₁ : MolGraph n₁) (G₂ : MolGraph n₂) where
  toFun : Fin n₁ → Fin n₂
  invFun : Fin n₂ → Fin n₁
  left_inv : ∀ u, invFun (toFun u) = u
  right_inv : ∀ v, toFun (invFun v) = v
  label_eq : ∀ u, G₁.label u = G₂.label (toFun u)
  weight_eq : ∀ u₁ u₂, G₁.w u₁ u₂ = G₂.w (toFun u₁) (toFun u₂)

/-- Headline Theorem: Isomorphic molecular graphs have exact MCES distance zero. -/
theorem mcesDist_zero_of_iso {n₁ n₂ : Nat} {G₁ : MolGraph n₁} {G₂ : MolGraph n₂}
    (iso : MolIso G₁ G₂) : mcesDist G₁ G₂ = 0 := by
  let π : PartialBij G₁ G₂ := {
    fwd := fun u => some (iso.toFun u)
    bwd := fun v => some (iso.invFun v)
    fwd_bwd := by
      intro u v; constructor
      · intro h; cases h; simp [iso.left_inv]
      · intro h; cases h; simp [iso.right_inv]
    label_pres := by
      intro u v h; cases h; exact iso.label_eq u
  }
  have hcost : twoCost G₁ G₂ π = 0 := by
    simp [twoCost, matchedPairCost, unmatchedCost₁, unmatchedCost₂, π, iso.weight_eq]
  have hle := mcesDist_le G₁ G₂ π
  omega

end ApproxMces
