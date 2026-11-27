/-
  ApproxMces/ExactArithmetic.lean

  Pillar 4 (Direct Analogue of tautomer-pub's BitVecSimd.lean):
  Doubled-integer RDKit bond-weight arithmetic (zero float rounding on the 0.5-grid),
  the Hardy-Littlewood-Pólya 1D Sorted-Array ℓ₁ Rearrangement Optimality Theorem
  (certifying O(d log d) sorting for bound1, bound2, and resStarCost), and bit-exact
  BitVec 64 / BitVec 8 hardware primitives for static pruning and local-frame skips.

  Key theorems:
  1. `rearrangement_l1_optimal` & `rearrangement_l1_optimal_desc`:
     For any two sorted sequences a, b : Fin m → Nat and ANY bijection σ : Fin m → Fin m,
     ∑_i |a_i - b_i| ≤ ∑_i |a_i - b_{σ(i)}|.
     (Rigorous proof that sorting incident bond weights computes exact 1D star costs in O(d log d).)
  2. `doubledWeight_bounds` & `bond_johnson_monotone`:
     RDKit bond weights {1.0, 1.5, 2.0, 3.0} map faithfully into {2, 3, 4, 6} ⊂ ℕ,
     and larger distance lower bounds yield monotonically tighter Johnson similarity ceilings.
  3. `bitvec64_edge_compat_iff` & `bitvec64_frame_skip_iff`:
     Bit-exact 64-bit mask intersection for O(1) static edge-type compatibility filtering
     and O(1) separation-logic local-frame adjacency skip tests.
  4. `bitvec8_absDiff_exact` & `bitvec8_min_exact`:
     Bit-exact SIMD byte-lane equivalence for branchless bond-weight difference and overlap.
-/

import ApproxMces.GraphModel

namespace ApproxMces

/-! ## 1. Doubled-Integer RDKit Bond-Weight Grid & Johnson Similarity Monotonicity -/

/-- Standard RDKit bond types appearing in Myopic-MCES (`myopic-mces 1.2.2`). -/
inductive RdkitBondType where
  | none     -- 0.0 (no bond)
  | single   -- 1.0
  | aromatic -- 1.5
  | double   -- 2.0
  | triple   -- 3.0
  deriving DecidableEq, Repr

/-- Exact doubled integer bond weights (`2 * w`), eliminating floating-point rounding. -/
def doubledWeight : RdkitBondType → Nat
  | .none     => 0
  | .single   => 2
  | .aromatic => 3
  | .double   => 4
  | .triple   => 6

/-- Every real RDKit bond has doubled weight in [2, 6], fitting cleanly in 3 bits (`< 256`). -/
theorem doubledWeight_bounds (b : RdkitBondType) :
    doubledWeight b ≤ 6 ∧ (b ≠ .none → 2 ≤ doubledWeight b) := by
  cases b <;> simp [doubledWeight]

/-- Exact monotonicity of the common-edge numerator `(e₁ + e₂ - d)` used in Bond-Johnson
    similarity `J = e_c² / (e₁ e₂)`: any tighter lower bound `d₁ ≤ d₂` gives a tighter ceiling. -/
theorem bond_johnson_num_antitone {e₁ e₂ d₁ d₂ : Nat} (hle : d₁ ≤ d₂) :
    (e₁ + e₂ - d₂) * (e₁ + e₂ - d₂) ≤ (e₁ + e₂ - d₁) * (e₁ + e₂ - d₁) := by
  have hsub : e₁ + e₂ - d₂ ≤ e₁ + e₂ - d₁ := by omega
  exact Nat.mul_le_mul hsub hsub

/-! ## 2. Hardy-Littlewood-Pólya 1D Sorted-Array ℓ₁ Rearrangement Optimality -/

/-- A total bijection (permutation) on `Fin m`. -/
structure FinPerm (m : Nat) where
  toFun : Fin m → Fin m
  invFun : Fin m → Fin m
  left_inv : ∀ i, invFun (toFun i) = i
  right_inv : ∀ i, toFun (invFun i) = i

/-- Transposition swapping indices `i₀` and `j₀` in `Fin m`. -/
def swapFin {m : Nat} (i₀ j₀ : Fin m) (i : Fin m) : Fin m :=
  if i = i₀ then j₀ else if i = j₀ then i₀ else i

theorem swapFin_invol {m : Nat} (i₀ j₀ i : Fin m) :
    swapFin i₀ j₀ (swapFin i₀ j₀ i) = i := by
  unfold swapFin
  by_cases h1 : i = i₀
  · subst i; by_cases h2 : j₀ = i₀ <;> simp [h2]
  · by_cases h2 : i = j₀
    · subst i; simp [h1]
    · simp [h1, h2]

/-- Compose a permutation `σ` with a transposition on its domain: `σ'(i) = σ(swapFin i₀ j₀ i)`. -/
def FinPerm.compSwap {m : Nat} (σ : FinPerm m) (i₀ j₀ : Fin m) : FinPerm m where
  toFun := fun i => σ.toFun (swapFin i₀ j₀ i)
  invFun := fun k => swapFin i₀ j₀ (σ.invFun k)
  left_inv := fun i => by simp [σ.left_inv, swapFin_invol]
  right_inv := fun k => by simp [swapFin_invol, σ.right_inv]

/-- Restrict a permutation `σ : FinPerm (m + 1)` that fixes `last = ⟨m, _⟩` to `FinPerm m`. -/
def FinPerm.restrictLast {m : Nat} (σ : FinPerm (m + 1))
    (hfix : σ.toFun ⟨m, Nat.lt_succ_self m⟩ = ⟨m, Nat.lt_succ_self m⟩) : FinPerm m where
  toFun := fun i =>
    have hlt : (σ.toFun i.castSucc).val < m := by
      have hne : σ.toFun i.castSucc ≠ ⟨m, Nat.lt_succ_self m⟩ := by
        intro heq
        have h1 : σ.invFun (σ.toFun i.castSucc) = σ.invFun ⟨m, Nat.lt_succ_self m⟩ := congrArg σ.invFun heq
        have h2 : σ.invFun ⟨m, Nat.lt_succ_self m⟩ = ⟨m, Nat.lt_succ_self m⟩ := by
          have := congrArg σ.invFun hfix; rw [σ.left_inv] at this; exact this.symm
        rw [σ.left_inv, h2] at h1
        have := congrArg Fin.val h1; simp [Fin.castSucc] at this; omega
      have hle := (σ.toFun i.castSucc).isLt
      have hvalne : (σ.toFun i.castSucc).val ≠ m := fun hv => hne (Fin.ext hv)
      omega
    ⟨(σ.toFun i.castSucc).val, hlt⟩
  invFun := fun k =>
    have hlt : (σ.invFun k.castSucc).val < m := by
      have hne : σ.invFun k.castSucc ≠ ⟨m, Nat.lt_succ_self m⟩ := by
        intro heq
        have h1 : σ.toFun (σ.invFun k.castSucc) = σ.toFun ⟨m, Nat.lt_succ_self m⟩ := congrArg σ.toFun heq
        rw [σ.right_inv, hfix] at h1
        have := congrArg Fin.val h1; simp [Fin.castSucc] at this; omega
      have hle := (σ.invFun k.castSucc).isLt
      have hvalne : (σ.invFun k.castSucc).val ≠ m := fun hv => hne (Fin.ext hv)
      omega
    ⟨(σ.invFun k.castSucc).val, hlt⟩
  left_inv := by
    intro i; ext; dsimp only
    have hcast : ∀ (h : (σ.toFun i.castSucc).val < m),
        (⟨(σ.toFun i.castSucc).val, h⟩ : Fin m).castSucc = σ.toFun i.castSucc :=
      fun _ => Fin.ext rfl
    rw [hcast, σ.left_inv]; rfl
  right_inv := by
    intro k; ext; dsimp only
    have hcast : ∀ (h : (σ.invFun k.castSucc).val < m),
        (⟨(σ.invFun k.castSucc).val, h⟩ : Fin m).castSucc = σ.invFun k.castSucc :=
      fun _ => Fin.ext rfl
    rw [hcast, σ.right_inv]; rfl

/-- Headline Theorem: Hardy-Littlewood-Pólya 1D Sorted-Array ℓ₁ Rearrangement Optimality.
    For ANY two non-decreasing sequences `a, b : Fin m → Nat` and ANY permutation `σ : FinPerm m`,
    matching in sorted order minimizes `∑_i |a_i - b_{σ(i)}|`.
    This formally certifies computing `bound1`, `bound2`, and `resStarCost` via O(d log d) sorting. -/
theorem rearrangement_l1_optimal :
    ∀ {m : Nat} (a b : Fin m → Nat),
      (∀ i j : Fin m, i.val ≤ j.val → a i ≤ a j) →
      (∀ i j : Fin m, i.val ≤ j.val → b i ≤ b j) →
      ∀ (σ : FinPerm m),
      sumFin m (fun i => absDiff (a i) (b i)) ≤
      sumFin m (fun i => absDiff (a i) (b (σ.toFun i))) := by
  intro m
  induction m with
  | zero => intro _ _ _ _ _; exact Nat.le_refl 0
  | succ m ih =>
    intro a b ha hb σ
    let last : Fin (m + 1) := ⟨m, Nat.lt_succ_self m⟩
    let j : Fin (m + 1) := σ.invFun last
    let σ' : FinPerm (m + 1) := σ.compSwap j last
    have hfix : σ'.toFun last = last := by
      dsimp only [σ', FinPerm.compSwap, swapFin, j]
      split
      · rename_i hjl
        have := congrArg σ.toFun hjl
        rw [σ.right_inv] at this; exact this
      · simp [σ.right_inv]
    -- Step 1: Swapping (j, last) never increases the ℓ₁ sum (by absDiff_swap_le!).
    have hswap_le :
        sumFin (m + 1) (fun i => absDiff (a i) (b (σ'.toFun i))) ≤
        sumFin (m + 1) (fun i => absDiff (a i) (b (σ.toFun i))) := by
      by_cases hjl : j = last
      · -- σ already fixes last, so σ' = σ pointwise!
        have heq : ∀ i, σ'.toFun i = σ.toFun i := by
          intro i; dsimp only [σ', FinPerm.compSwap, swapFin]
          rw [hjl]; by_cases hi : i = last <;> simp [hi]
        have hcongr := sumFin_congr (n := m + 1)
          (fun i => congrArg (fun k => absDiff (a i) (b k)) (heq i))
        omega
      · -- j ≠ last: split both sums at `last` and then at `j`!
        rw [sumFin_split_at last (fun i => absDiff (a i) (b (σ'.toFun i)))]
        rw [sumFin_split_at last (fun i => absDiff (a i) (b (σ.toFun i)))]
        rw [sumFin_split_at j (fun i => if i = last then 0 else absDiff (a i) (b (σ'.toFun i)))]
        rw [sumFin_split_at j (fun i => if i = last then 0 else absDiff (a i) (b (σ.toFun i)))]
        have hrest :
            sumFin (m + 1) (fun i => if i = j then 0 else if i = last then 0 else absDiff (a i) (b (σ'.toFun i))) =
            sumFin (m + 1) (fun i => if i = j then 0 else if i = last then 0 else absDiff (a i) (b (σ.toFun i))) := by
          apply sumFin_congr; intro i
          by_cases hij : i = j
          · simp [hij]
          · by_cases hil : i = last
            · simp [hil]
            · simp [hij, hil, σ', FinPerm.compSwap, swapFin]
        rw [hrest]
        simp only [hjl, ↓reduceIte]
        have hσ'j : σ'.toFun j = σ.toFun last := by
          dsimp only [σ', FinPerm.compSwap, swapFin]; simp
        have hσj : σ.toFun j = last := σ.right_inv last
        rw [hfix, hσ'j, hσj]
        have ha_le : a j ≤ a last := ha j last (Nat.le_of_lt_succ j.isLt)
        have hb_le : b (σ.toFun last) ≤ b last := hb (σ.toFun last) last (Nat.le_of_lt_succ (σ.toFun last).isLt)
        have h2x2 := absDiff_swap_le ha_le hb_le
        omega
    -- Step 2: Restrict σ' (which fixes `last`) to Fin m and apply IH!
    let σm := σ'.restrictLast hfix
    have hih := ih (fun i => a i.castSucc) (fun i => b i.castSucc)
      (fun i j hij => ha i.castSucc j.castSucc hij)
      (fun i j hij => hb i.castSucc j.castSucc hij)
      σm
    have hmatch :
        sumFin m (fun i => absDiff (a i.castSucc) (b (σm.toFun i).castSucc)) =
        sumFin m (fun i => absDiff (a i.castSucc) (b (σ'.toFun i.castSucc))) := by
      apply sumFin_congr; intro i
      have hcast : (σm.toFun i).castSucc = σ'.toFun i.castSucc := Fin.ext rfl
      rw [hcast]
    simp only [sumFin] at hswap_le ⊢
    dsimp only [last] at hfix hswap_le
    rw [hfix] at hswap_le
    omega

/-- Corollary: Rearrangement Optimality for Non-Increasing (Descending) Arrays
    (matching `myopic-mces` / `mces.py`'s `np.sort(...)[::-1]` convention). -/
theorem rearrangement_l1_optimal_desc {m : Nat} (a b : Fin m → Nat)
    (ha : ∀ i j : Fin m, i.val ≤ j.val → a j ≤ a i)
    (hb : ∀ i j : Fin m, i.val ≤ j.val → b j ≤ b i)
    (σ : FinPerm m) :
    sumFin m (fun i => absDiff (a i) (b i)) ≤
    sumFin m (fun i => absDiff (a i) (b (σ.toFun i))) := by
  -- Reverse indices via rev(i) = m - 1 - i, turning non-increasing into non-decreasing!
  let rev : Fin m → Fin m := fun i => ⟨m - 1 - i.val, by omega⟩
  have hrev_invol : ∀ i : Fin m, rev (rev i) = i := by
    intro i; ext; dsimp only [rev]; omega
  let a' : Fin m → Nat := fun i => a (rev i)
  let b' : Fin m → Nat := fun i => b (rev i)
  let σ' : FinPerm m := {
    toFun := fun i => rev (σ.toFun (rev i))
    invFun := fun k => rev (σ.invFun (rev k))
    left_inv := fun i => by simp [hrev_invol, σ.left_inv]
    right_inv := fun k => by simp [hrev_invol, σ.right_inv]
  }
  have hopt := rearrangement_l1_optimal a' b'
    (fun i j hij => ha (rev j) (rev i) (by dsimp only [rev]; omega))
    (fun i j hij => hb (rev j) (rev i) (by dsimp only [rev]; omega))
    σ'
  -- Change of variables via bijection `rev` on both sums!
  have hfb : ∀ u v : Fin m, some (rev u) = some v ↔ some (rev v) = some u := by
    intro u v; constructor
    · intro h; cases h; simp [hrev_invol]
    · intro h; cases h; simp [hrev_invol]
  have hL : sumFin m (fun i => absDiff (a' i) (b' i)) = sumFin m (fun i => absDiff (a i) (b i)) := by
    have hpb := sumFin_pbij (fun u => some (rev u)) (fun v => some (rev v)) hfb
      (fun _ v => absDiff (a v) (b v))
    simpa [a', b'] using hpb
  have hR : sumFin m (fun i => absDiff (a' i) (b' (σ'.toFun i))) =
            sumFin m (fun i => absDiff (a i) (b (σ.toFun i))) := by
    have hpb := sumFin_pbij (fun u => some (rev u)) (fun v => some (rev v)) hfb
      (fun _ v => absDiff (a v) (b (σ.toFun v)))
    simpa [a', b', σ', hrev_invol] using hpb
  omega

/-! ## 3. Bit-Exact `BitVec 64` & `BitVec 8` Hardware Primitives -/

/-- Headline Theorem: Bit-exact 64-bit mask intersection for O(1) static edge-type compatibility
    filtering (`(m1 &&& m2) != 0 ↔ ∃ k < 64, m1[k] ∧ m2[k]`). -/
theorem bitvec64_edge_compat_iff (m1 m2 : BitVec 64) :
    (m1 &&& m2) ≠ 0#64 ↔ ∃ (k : Nat) (hk : k < 64), m1[k] = true ∧ m2[k] = true := by
  constructor
  · intro hne
    -- Prove by contradiction using BitVec.eq_of_getElem_eq
    apply Classical.byContradiction
    intro hnot
    apply hne
    apply BitVec.eq_of_getElem_eq
    intro i hi
    simp only [BitVec.getElem_and, BitVec.getElem_zero, Bool.and_eq_false_iff]
    cases hm1 : m1[i] with
    | false => exact Or.inl rfl
    | true =>
      cases hm2 : m2[i] with
      | false => exact Or.inr rfl
      | true => exact False.elim (hnot ⟨i, hi, hm1, hm2⟩)
  · rintro ⟨k, hk, h1, h2⟩ heq
    have hbit := congrArg (fun v : BitVec 64 => v[k]) heq
    simp [h1, h2] at hbit

/-- Headline Theorem: Bit-exact 64-bit separation-logic local-frame adjacency skip test.
    `adjMask &&& dirtyMask = 0` holds if and only if no neighbor in `adjMask` lies in `dirtyMask`,
    certifying O(1) hardware-instruction frame skipping for `local_frame_matrix_invariance`. -/
theorem bitvec64_frame_skip_iff (adjMask dirtyMask : BitVec 64) :
    (adjMask &&& dirtyMask) = 0#64 ↔
    ∀ (k : Nat) (hk : k < 64), adjMask[k] = true → dirtyMask[k] = false := by
  constructor
  · intro heq k hk hadj
    have hbit := congrArg (fun v : BitVec 64 => v[k]) heq
    simp only [BitVec.getElem_and, BitVec.getElem_zero, hadj, Bool.true_and] at hbit
    exact hbit
  · intro hall
    apply BitVec.eq_of_getElem_eq
    intro i hi
    simp only [BitVec.getElem_and, BitVec.getElem_zero]
    cases ha : adjMask[i] with
    | false => simp
    | true => simp [hall i hi ha]

/-- Branchless byte-lane absolute difference on `BitVec 8` (models AVX2 `vpsubusb` + `vpor`). -/
def bv8AbsDiff (a b : BitVec 8) : BitVec 8 :=
  if a ≤ b then b - a else a - b

/-- Branchless byte-lane minimum on `BitVec 8` (models AVX2 `vpminub`). -/
def bv8Min (a b : BitVec 8) : BitVec 8 :=
  if a ≤ b then a else b

/-- Headline Theorem: Bit-exact byte-lane SIMD equivalence for doubled bond weights (`< 256`).
    `(bv8AbsDiff a b).toNat = absDiff a.toNat b.toNat` and
    `(bv8Min a b).toNat = min a.toNat b.toNat` unconditionally for all `a, b : BitVec 8`. -/
theorem bitvec8_simd_bond_exact (a b : BitVec 8) :
    (bv8AbsDiff a b).toNat = absDiff a.toNat b.toNat ∧
    (bv8Min a b).toNat = min a.toNat b.toNat ∧
    (bv8AbsDiff a b).toNat + 2 * (bv8Min a b).toNat = a.toNat + b.toNat := by
  have ha := a.isLt
  have hb := b.isLt
  have habs : (bv8AbsDiff a b).toNat = absDiff a.toNat b.toNat := by
    unfold bv8AbsDiff absDiff
    by_cases h : a ≤ b
    · have hnat : a.toNat ≤ b.toNat := h
      simp only [h, hnat, ↓reduceIte, BitVec.toNat_sub]
      omega
    · have hnat : ¬ (a.toNat ≤ b.toNat) := h
      simp only [h, hnat, ↓reduceIte, BitVec.toNat_sub]
      omega
  have hmin : (bv8Min a b).toNat = min a.toNat b.toNat := by
    unfold bv8Min
    by_cases h : a ≤ b
    · have hnat : a.toNat ≤ b.toNat := h
      simp only [h, ↓reduceIte]; omega
    · have hnat : ¬ (a.toNat ≤ b.toNat) := h
      simp only [h, ↓reduceIte]; omega
  refine ⟨habs, hmin, ?_⟩
  rw [habs, hmin]
  exact absDiff_add_two_min a.toNat b.toNat

end ApproxMces
