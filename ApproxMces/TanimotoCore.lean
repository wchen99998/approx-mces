/-
  ApproxMces/TanimotoCore.lean

  Exact mathematical specification of RDKit Tanimoto similarity on finite bitsets,
  division-free integer/rational arithmetic for thresholds, Hamming budgets, and
  Top-K pairwise ordering, plus arbitrary bit-permutation invariance.

  Matches RDKit's exact `TanimotoSimilarity` / `BulkTanimotoSimilarity` semantics:
  - `T_RDKit(A, B) = |A ∩ B| / (|A| + |B| - |A ∩ B|)` whenever `|A| + |B| > 0`
  - `T_RDKit(∅, ∅) = 0` (and `T_RDKit(∅, B) = T_RDKit(A, ∅) = 0`)

  Key headline theorems:
  1. `inclusion_exclusion` & `symDiff_add_two_inter`:
     Exact finite-bitset cardinality identities linking intersection, union, and Hamming distance.
  2. `tanimoto_cross_mul_iff` & `tanimoto_cross_mul_gt_iff`:
     Division-free threshold equivalence: for non-empty `A ∪ B`,
     `T(A, B) ≥ p / q ↔ (p + q) * |A ∩ B| ≥ p * (|A| + |B|)` (and strict `>`).
  3. `minInter_iff` & `minInterGt_iff`:
     Exact integer ceiling overlap threshold `c_min(a, b, p, q) = ⌈p(a+b)/(p+q)⌉`.
  4. `tanimoto_hamming_budget_iff` & `hamming_budget_minInter_iff`:
     Exact division-free Hamming budget: `T(A, B) ≥ p / q ↔ (p + q) * |A △ B| ≤ (q - p) * (|A| + |B|)`.
  5. `tanimoto_order_cross_mul_iff` & `tanimoto_order_lt_cross_mul_iff`:
     Division-free Top-K comparison: `T(A₁, B₁) ≤ T(A₂, B₂) ↔ c₁ * (a₂ + b₂) ≤ c₂ * (a₁ + b₁)`.
  6. `bitPerm_tanimoto_invariant`:
     Arbitrary bit-universe permutation invariance (certifies frequency reordering).
  7. `tanimoto_eq_one_iff` & `dedup_tanimoto_eq`:
     Exact characterization of similarity `1` (`A = B` on non-empty bitsets) and deduplication invariance.
-/

import ApproxMces.ExactArithmetic

namespace ApproxMces

/-! ## 1. Finite Bitsets & Exact Cardinalities -/

/-- A finite bitset / molecular fingerprint of length `M`. -/
abbrev BitSet (M : Nat) := Fin M → Bool

/-- Empty (all-zero) fingerprint of length `M`. -/
def emptyBitSet (M : Nat) : BitSet M := fun _ => false

/-- Indicator `0/1` value for a Boolean bit. -/
@[inline] def boolNat (b : Bool) : Nat := if b then 1 else 0

@[simp] theorem boolNat_false : boolNat false = 0 := rfl
@[simp] theorem boolNat_true : boolNat true = 1 := rfl

theorem boolNat_le_one (b : Bool) : boolNat b ≤ 1 := by
  cases b <;> decide

/-- Exact population count `|A|`. -/
def popcount {M : Nat} (A : BitSet M) : Nat :=
  sumFin M (fun i => boolNat (A i))

/-- Exact intersection cardinality `|A ∩ B|`. -/
def interCount {M : Nat} (A B : BitSet M) : Nat :=
  sumFin M (fun i => boolNat (A i && B i))

/-- Exact union cardinality `|A ∪ B|`. -/
def unionCount {M : Nat} (A B : BitSet M) : Nat :=
  sumFin M (fun i => boolNat (A i || B i))

/-- Exact symmetric difference (Hamming distance) `|A △ B|`. -/
def symDiffCount {M : Nat} (A B : BitSet M) : Nat :=
  sumFin M (fun i => boolNat (A i != B i))

theorem sumFin_boolNat_eq_zero_iff {M : Nat} (f : Fin M → Bool) :
    sumFin M (fun i => boolNat (f i)) = 0 ↔ ∀ i, f i = false := by
  induction M with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ M ih =>
    simp only [sumFin]
    constructor
    · intro h i
      have h1 : sumFin M (fun j => boolNat (f j.castSucc)) = 0 := by omega
      have h2 : boolNat (f ⟨M, Nat.lt_succ_self M⟩) = 0 := by omega
      by_cases hlast : i.val = M
      · have hi : i = ⟨M, Nat.lt_succ_self M⟩ := Fin.ext hlast
        rw [hi]
        cases hf : f ⟨M, Nat.lt_succ_self M⟩ <;> simp [hf, boolNat] at h2 ⊢
      · have hlt : i.val < M := by omega
        have hi : i = (⟨i.val, hlt⟩ : Fin M).castSucc := Fin.ext rfl
        rw [hi]
        exact (ih (fun j => f j.castSucc)).mp h1 ⟨i.val, hlt⟩
    · intro hall
      have h1 : sumFin M (fun j => boolNat (f j.castSucc)) = 0 :=
        (ih (fun j => f j.castSucc)).mpr (fun j => hall j.castSucc)
      have h2 : f ⟨M, Nat.lt_succ_self M⟩ = false := hall ⟨M, Nat.lt_succ_self M⟩
      rw [h1, h2]
      rfl

theorem popcount_eq_zero_iff {M : Nat} (A : BitSet M) :
    popcount A = 0 ↔ ∀ i, A i = false :=
  sumFin_boolNat_eq_zero_iff A

theorem popcount_empty (M : Nat) : popcount (emptyBitSet M) = 0 :=
  (popcount_eq_zero_iff (emptyBitSet M)).mpr (fun _ => rfl)

theorem popcount_le_len {M : Nat} (A : BitSet M) : popcount A ≤ M := by
  have h1 : sumFin M (fun i => boolNat (A i)) ≤ sumFin M (fun _ => 1) :=
    sumFin_le (fun i => boolNat_le_one (A i))
  have h2 : ∀ n, sumFin n (fun _ => 1) = n := by
    intro n; induction n with
    | zero => rfl
    | succ n ih => simp [sumFin, ih]
  rw [h2] at h1
  exact h1

theorem interCount_comm {M : Nat} (A B : BitSet M) :
    interCount A B = interCount B A := by
  unfold interCount
  apply sumFin_congr; intro i
  cases A i <;> cases B i <;> rfl

theorem unionCount_comm {M : Nat} (A B : BitSet M) :
    unionCount A B = unionCount B A := by
  unfold unionCount
  apply sumFin_congr; intro i
  cases A i <;> cases B i <;> rfl

theorem symDiffCount_comm {M : Nat} (A B : BitSet M) :
    symDiffCount A B = symDiffCount B A := by
  unfold symDiffCount
  apply sumFin_congr; intro i
  cases A i <;> cases B i <;> rfl

theorem interCount_self {M : Nat} (A : BitSet M) :
    interCount A A = popcount A := by
  unfold interCount popcount
  apply sumFin_congr; intro i
  cases A i <;> rfl

theorem unionCount_self {M : Nat} (A : BitSet M) :
    unionCount A A = popcount A := by
  unfold unionCount popcount
  apply sumFin_congr; intro i
  cases A i <;> rfl

theorem symDiffCount_self {M : Nat} (A : BitSet M) :
    symDiffCount A A = 0 := by
  unfold symDiffCount
  rw [← sumFin_zero M]
  apply sumFin_congr; intro i
  cases A i <;> rfl

theorem symDiffCount_eq_zero_iff {M : Nat} (A B : BitSet M) :
    symDiffCount A B = 0 ↔ A = B := by
  unfold symDiffCount
  rw [sumFin_boolNat_eq_zero_iff]
  constructor
  · intro h; funext i
    have hi := h i
    cases ha : A i <;> cases hb : B i <;> simp [ha, hb] at hi ⊢
  · intro h i; subst h; cases A i <;> rfl

theorem interCount_le_left {M : Nat} (A B : BitSet M) :
    interCount A B ≤ popcount A := by
  unfold interCount popcount
  apply sumFin_le; intro i
  cases A i <;> cases B i <;> simp [boolNat]

theorem interCount_le_right {M : Nat} (A B : BitSet M) :
    interCount A B ≤ popcount B := by
  rw [interCount_comm]; exact interCount_le_left B A

theorem interCount_le_min {M : Nat} (A B : BitSet M) :
    interCount A B ≤ min (popcount A) (popcount B) :=
  Nat.le_min.mpr ⟨interCount_le_left A B, interCount_le_right A B⟩

theorem left_le_unionCount {M : Nat} (A B : BitSet M) :
    popcount A ≤ unionCount A B := by
  unfold popcount unionCount
  apply sumFin_le; intro i
  cases A i <;> cases B i <;> simp [boolNat]

theorem right_le_unionCount {M : Nat} (A B : BitSet M) :
    popcount B ≤ unionCount A B := by
  rw [unionCount_comm]; exact left_le_unionCount B A

theorem max_le_unionCount {M : Nat} (A B : BitSet M) :
    max (popcount A) (popcount B) ≤ unionCount A B :=
  Nat.max_le.mpr ⟨left_le_unionCount A B, right_le_unionCount A B⟩

theorem interCount_le_unionCount {M : Nat} (A B : BitSet M) :
    interCount A B ≤ unionCount A B :=
  Nat.le_trans (interCount_le_left A B) (left_le_unionCount A B)

/-- Headline Theorem: Exact inclusion-exclusion identity `|A ∩ B| + |A ∪ B| = |A| + |B|`. -/
theorem inclusion_exclusion {M : Nat} (A B : BitSet M) :
    interCount A B + unionCount A B = popcount A + popcount B := by
  unfold interCount unionCount popcount
  rw [← sumFin_add, ← sumFin_add]
  apply sumFin_congr; intro i
  cases A i <;> cases B i <;> rfl

/-- Headline Theorem: Exact Hamming-overlap identity `|A △ B| + 2 * |A ∩ B| = |A| + |B|`. -/
theorem symDiff_add_two_inter {M : Nat} (A B : BitSet M) :
    symDiffCount A B + 2 * interCount A B = popcount A + popcount B := by
  unfold symDiffCount interCount popcount
  rw [← sumFin_mul_left, ← sumFin_add, ← sumFin_add]
  apply sumFin_congr; intro i
  cases A i <;> cases B i <;> rfl

/-- Exact union decomposition `|A △ B| + |A ∩ B| = |A ∪ B|`. -/
theorem symDiff_add_inter {M : Nat} (A B : BitSet M) :
    symDiffCount A B + interCount A B = unionCount A B := by
  have h1 := inclusion_exclusion A B
  have h2 := symDiff_add_two_inter A B
  omega

theorem unionCount_eq_popcount_sub_inter {M : Nat} (A B : BitSet M) :
    unionCount A B = popcount A + popcount B - interCount A B := by
  have h := inclusion_exclusion A B
  omega

theorem unionCount_eq_zero_iff {M : Nat} (A B : BitSet M) :
    unionCount A B = 0 ↔ popcount A = 0 ∧ popcount B = 0 := by
  have h1 := inclusion_exclusion A B
  have h2 := interCount_le_left A B
  have h3 := interCount_le_right A B
  omega

theorem unionCount_pos_iff {M : Nat} (A B : BitSet M) :
    0 < unionCount A B ↔ 0 < popcount A ∨ 0 < popcount B := by
  have h := unionCount_eq_zero_iff A B
  omega

theorem interCount_zero_of_left_empty {M : Nat} {A B : BitSet M} (hA : popcount A = 0) :
    interCount A B = 0 := by
  have h := interCount_le_left A B
  omega

theorem interCount_zero_of_right_empty {M : Nat} {A B : BitSet M} (hB : popcount B = 0) :
    interCount A B = 0 := by
  have h := interCount_le_right A B
  omega

/-! ## 2. Exact RDKit Tanimoto Specification (Rational Pair Representation) -/

/-- Exact numerator of RDKit Tanimoto similarity `T_RDKit(A, B)`.
    Matches RDKit's verified convention: `T_RDKit(∅, ∅) = 0 / 1 = 0`. -/
def tanimotoNum {M : Nat} (A B : BitSet M) : Nat :=
  if unionCount A B = 0 then 0 else interCount A B

/-- Exact positive denominator of RDKit Tanimoto similarity `T_RDKit(A, B)`. -/
def tanimotoDen {M : Nat} (A B : BitSet M) : Nat :=
  if unionCount A B = 0 then 1 else unionCount A B

theorem tanimotoDen_pos {M : Nat} (A B : BitSet M) : 0 < tanimotoDen A B := by
  unfold tanimotoDen
  split <;> omega

theorem tanimotoNum_le_den {M : Nat} (A B : BitSet M) :
    tanimotoNum A B ≤ tanimotoDen A B := by
  unfold tanimotoNum tanimotoDen
  split
  · omega
  · exact interCount_le_unionCount A B

theorem tanimotoNum_eq_inter {M : Nat} (A B : BitSet M) :
    tanimotoNum A B = interCount A B := by
  unfold tanimotoNum
  split
  · rename_i hz
    have ⟨hA, _⟩ := (unionCount_eq_zero_iff A B).mp hz
    exact (interCount_zero_of_left_empty hA).symm
  · rfl

theorem tanimoto_symm {M : Nat} (A B : BitSet M) :
    tanimotoNum A B = tanimotoNum B A ∧ tanimotoDen A B = tanimotoDen B A := by
  unfold tanimotoNum tanimotoDen
  rw [unionCount_comm, interCount_comm]
  exact ⟨rfl, rfl⟩

theorem tanimoto_empty_left {M : Nat} {A B : BitSet M} (hA : popcount A = 0) :
    tanimotoNum A B = 0 := by
  rw [tanimotoNum_eq_inter]
  exact interCount_zero_of_left_empty hA

theorem tanimoto_empty_right {M : Nat} {A B : BitSet M} (hB : popcount B = 0) :
    tanimotoNum A B = 0 := by
  rw [tanimotoNum_eq_inter]
  exact interCount_zero_of_right_empty hB

theorem tanimoto_self_nonempty {M : Nat} {A : BitSet M} (hA : 0 < popcount A) :
    tanimotoNum A A = popcount A ∧ tanimotoDen A A = popcount A := by
  unfold tanimotoNum tanimotoDen
  rw [unionCount_self, interCount_self]
  have hne : popcount A ≠ 0 := by omega
  simp [hne]

/-- Exact characterization of `T_RDKit(A, B) = 1`: holds iff `A = B` and `A` is non-empty. -/
theorem tanimoto_eq_one_iff {M : Nat} (A B : BitSet M) :
    tanimotoNum A B = tanimotoDen A B ↔ A = B ∧ 0 < popcount A := by
  unfold tanimotoNum tanimotoDen
  split
  · rename_i hz
    have ⟨hA, _⟩ := (unionCount_eq_zero_iff A B).mp hz
    omega
  · rename_i hnz
    have hs := symDiff_add_inter A B
    have heq : interCount A B = unionCount A B ↔ symDiffCount A B = 0 := by omega
    rw [heq, symDiffCount_eq_zero_iff]
    constructor
    · intro h; subst h
      rw [unionCount_self] at hnz
      exact ⟨rfl, by omega⟩
    · rintro ⟨h, _⟩; exact h

/-- Exact predicate `T_RDKit(A, B) ≥ p / q` for rational threshold `p / q` (`q > 0`). -/
def tanimotoGe {M : Nat} (A B : BitSet M) (p q : Nat) : Prop :=
  p * tanimotoDen A B ≤ q * tanimotoNum A B

/-- Exact predicate `T_RDKit(A, B) > p / q` for rational threshold `p / q` (`q > 0`). -/
def tanimotoGt {M : Nat} (A B : BitSet M) (p q : Nat) : Prop :=
  p * tanimotoDen A B < q * tanimotoNum A B

/-- Exact predicate `T_RDKit(A₁, B₁) ≤ T_RDKit(A₂, B₂)`. -/
def tanimotoLe {M : Nat} (A₁ B₁ A₂ B₂ : BitSet M) : Prop :=
  tanimotoNum A₁ B₁ * tanimotoDen A₂ B₂ ≤ tanimotoNum A₂ B₂ * tanimotoDen A₁ B₁

/-- Exact predicate `T_RDKit(A₁, B₁) < T_RDKit(A₂, B₂)`. -/
def tanimotoLt {M : Nat} (A₁ B₁ A₂ B₂ : BitSet M) : Prop :=
  tanimotoNum A₁ B₁ * tanimotoDen A₂ B₂ < tanimotoNum A₂ B₂ * tanimotoDen A₁ B₁

theorem tanimotoGe_zero_threshold {M : Nat} (A B : BitSet M) (q : Nat) :
    tanimotoGe A B 0 q := by
  unfold tanimotoGe; simp

theorem tanimotoGe_pos_requires_both_nonempty {M : Nat} {A B : BitSet M} {p q : Nat}
    (hp : 0 < p) (hge : tanimotoGe A B p q) :
    0 < popcount A ∧ 0 < popcount B := by
  unfold tanimotoGe at hge
  have hden := tanimotoDen_pos A B
  have hpos_lhs : 0 < p * tanimotoDen A B := Nat.mul_pos hp hden
  have hnum_pos : 0 < tanimotoNum A B := by
    by_cases h0 : tanimotoNum A B = 0
    · rw [h0, Nat.mul_zero] at hge; omega
    · omega
  rw [tanimotoNum_eq_inter] at hnum_pos
  have h1 := interCount_le_left A B
  have h2 := interCount_le_right A B
  omega

/-! ## 3. Exact Division-Free Integer/Rational Arithmetic -/

/-- Headline Theorem: Exact Division-Free Threshold Equivalence.
    For any pair with non-empty union `|A ∪ B| > 0`,
    `T_RDKit(A, B) ≥ p / q ↔ (p + q) * |A ∩ B| ≥ p * (|A| + |B|)`.
    Eliminates floating-point division and rounding error completely. -/
theorem tanimoto_cross_mul_iff {M : Nat} {A B : BitSet M} {p q : Nat}
    (hU : 0 < unionCount A B) :
    tanimotoGe A B p q ↔ p * (popcount A + popcount B) ≤ (p + q) * interCount A B := by
  unfold tanimotoGe tanimotoNum tanimotoDen
  have hne : unionCount A B ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  have hie := inclusion_exclusion A B
  have hmul : p * interCount A B + p * unionCount A B = p * (popcount A + popcount B) := by
    rw [← Nat.mul_add, hie]
  have hrhs : (p + q) * interCount A B = p * interCount A B + q * interCount A B :=
    Nat.add_mul p q (interCount A B)
  omega

/-- Headline Theorem: Exact Division-Free Strict Threshold Equivalence.
    For any pair with non-empty union `|A ∪ B| > 0`,
    `T_RDKit(A, B) > p / q ↔ (p + q) * |A ∩ B| > p * (|A| + |B|)`. -/
theorem tanimoto_cross_mul_gt_iff {M : Nat} {A B : BitSet M} {p q : Nat}
    (hU : 0 < unionCount A B) :
    tanimotoGt A B p q ↔ p * (popcount A + popcount B) < (p + q) * interCount A B := by
  unfold tanimotoGt tanimotoNum tanimotoDen
  have hne : unionCount A B ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  have hie := inclusion_exclusion A B
  have hmul : p * interCount A B + p * unionCount A B = p * (popcount A + popcount B) := by
    rw [← Nat.mul_add, hie]
  have hrhs : (p + q) * interCount A B = p * interCount A B + q * interCount A B :=
    Nat.add_mul p q (interCount A B)
  omega

/-- For any positive threshold `p > 0`, `T_RDKit(A, B) ≥ p / q` is unconditionally equivalent
    to `0 < |A| ∧ 0 < |B| ∧ (p + q) * |A ∩ B| ≥ p * (|A| + |B|)`. -/
theorem tanimotoGe_pos_iff {M : Nat} {A B : BitSet M} {p q : Nat} (hp : 0 < p) :
    tanimotoGe A B p q ↔
    0 < popcount A ∧ 0 < popcount B ∧ p * (popcount A + popcount B) ≤ (p + q) * interCount A B := by
  constructor
  · intro hge
    have ⟨hA, hB⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
    have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
    exact ⟨hA, hB, (tanimoto_cross_mul_iff hU).mp hge⟩
  · rintro ⟨hA, _, hmul⟩
    have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
    exact (tanimoto_cross_mul_iff hU).mpr hmul

/-- Exact integer ceiling `⌈num / den⌉` for `den > 0`. -/
def ceilDiv (num den : Nat) : Nat :=
  (num + den - 1) / den

theorem ceilDiv_le_iff {num den c : Nat} (hd : 0 < den) :
    ceilDiv num den ≤ c ↔ num ≤ den * c := by
  unfold ceilDiv
  have hdiv := Nat.div_add_mod (num + den - 1) den
  have hmod := Nat.mod_lt (num + den - 1) hd
  constructor
  · intro hle
    have h1 : den * ((num + den - 1) / den) ≤ den * c := Nat.mul_le_mul_left den hle
    omega
  · intro hle
    by_cases hlt : c < (num + den - 1) / den
    · have hc1 : c + 1 ≤ (num + den - 1) / den := hlt
      have h1 : den * (c + 1) ≤ den * ((num + den - 1) / den) := Nat.mul_le_mul_left den hc1
      have h2 : den * (c + 1) = den * c + den := Nat.mul_succ den c
      omega
    · omega

theorem le_floorDiv_iff {num den c : Nat} (hd : 0 < den) :
    c ≤ num / den ↔ den * c ≤ num := by
  have hdiv := Nat.div_add_mod num den
  have hmod := Nat.mod_lt num hd
  constructor
  · intro hle
    have h1 : den * c ≤ den * (num / den) := Nat.mul_le_mul_left den hle
    omega
  · intro hle
    by_cases hlt : num / den < c
    · have hc1 : num / den + 1 ≤ c := hlt
      have h1 : den * (num / den + 1) ≤ den * c := Nat.mul_le_mul_left den hc1
      have h2 : den * (num / den + 1) = den * (num / den) + den := Nat.mul_succ den (num / den)
      omega
    · omega

/-- Exact minimum required intersection `c_min(a, b, p, q) = ⌈p * (a + b) / (p + q)⌉`. -/
def minInter (a b p q : Nat) : Nat :=
  ceilDiv (p * (a + b)) (p + q)

/-- Exact minimum intersection for STRICT inequality `T(A, B) > p / q`:
    `c_min_gt(a, b, p, q) = ⌊p * (a + b) / (p + q)⌋ + 1`. -/
def minInterGt (a b p q : Nat) : Nat :=
  (p * (a + b)) / (p + q) + 1

/-- Headline Theorem: Exact integer threshold `c_min(a, b, p, q)`.
    For `p + q > 0` and `|A ∪ B| > 0`, `T(A, B) ≥ p / q ↔ |A ∩ B| ≥ minInter |A| |B| p q`. -/
theorem minInter_iff {M : Nat} {A B : BitSet M} {p q : Nat}
    (hpq : 0 < p + q) (hU : 0 < unionCount A B) :
    tanimotoGe A B p q ↔ minInter (popcount A) (popcount B) p q ≤ interCount A B := by
  rw [tanimoto_cross_mul_iff hU, ← ceilDiv_le_iff hpq]
  rfl

/-- Headline Theorem: Exact integer strict threshold `c_min_gt(a, b, p, q)` (for Top-K improvement). -/
theorem minInterGt_iff {M : Nat} {A B : BitSet M} {p q : Nat}
    (hpq : 0 < p + q) (hU : 0 < unionCount A B) :
    tanimotoGt A B p q ↔ minInterGt (popcount A) (popcount B) p q ≤ interCount A B := by
  rw [tanimoto_cross_mul_gt_iff hU]
  unfold minInterGt
  have hdiv := Nat.div_add_mod (p * (popcount A + popcount B)) (p + q)
  have hmod := Nat.mod_lt (p * (popcount A + popcount B)) hpq
  constructor
  · intro hlt
    by_cases hbad : interCount A B ≤ (p * (popcount A + popcount B)) / (p + q)
    · have h1 := Nat.mul_le_mul_left (p + q) hbad
      omega
    · omega
  · intro hle
    have h1 := Nat.mul_le_mul_left (p + q) hle
    have h2 : (p + q) * ((p * (popcount A + popcount B)) / (p + q) + 1) =
              (p + q) * ((p * (popcount A + popcount B)) / (p + q)) + (p + q) :=
      Nat.mul_succ (p + q) _
    omega

/-- Exact maximum allowed Hamming distance `H_max(a, b, p, q) = ⌊(q - p) * (a + b) / (p + q)⌋`. -/
def maxHamming (a b p q : Nat) : Nat :=
  ((q - p) * (a + b)) / (p + q)

/-- Headline Theorem: Exact Division-Free Hamming-Budget Threshold Equivalence.
    For `p ≤ q`, `p + q > 0`, and `|A ∪ B| > 0`,
    `T(A, B) ≥ p / q ↔ (p + q) * |A △ B| ≤ (q - p) * (|A| + |B|) ↔ |A △ B| ≤ maxHamming |A| |B| p q`. -/
theorem tanimoto_hamming_budget_iff {M : Nat} {A B : BitSet M} {p q : Nat}
    (hle : p ≤ q) (hpq : 0 < p + q) (hU : 0 < unionCount A B) :
    tanimotoGe A B p q ↔ symDiffCount A B ≤ maxHamming (popcount A) (popcount B) p q := by
  rw [tanimoto_cross_mul_iff hU]
  unfold maxHamming
  rw [le_floorDiv_iff hpq]
  have hsd := symDiff_add_two_inter A B
  have hqp : p + (q - p) = q := Nat.add_sub_of_le hle
  have h2p : 2 * p + (q - p) = p + q := by omega
  have hsum : (p + q) * symDiffCount A B + 2 * ((p + q) * interCount A B) =
              (p + q) * (popcount A + popcount B) := by
    have h1 : (p + q) * symDiffCount A B + (p + q) * (2 * interCount A B) =
              (p + q) * (symDiffCount A B + 2 * interCount A B) := (Nat.mul_add _ _ _).symm
    have h2 : (p + q) * (2 * interCount A B) = 2 * ((p + q) * interCount A B) := by
      rw [← Nat.mul_assoc, Nat.mul_comm (p + q) 2, Nat.mul_assoc]
    rw [← h2, h1, hsd]
  have hsplit : 2 * (p * (popcount A + popcount B)) + (q - p) * (popcount A + popcount B) =
                (p + q) * (popcount A + popcount B) := by
    have h1 : 2 * (p * (popcount A + popcount B)) = (2 * p) * (popcount A + popcount B) := by
      rw [Nat.mul_assoc]
    rw [h1, ← Nat.add_mul, h2p]
  omega

/-- Exact parity-tight Hamming budget in terms of `c_min`:
    `|A ∩ B| ≥ c_min ↔ |A △ B| + 2 * c_min ≤ |A| + |B|`. -/
theorem hamming_budget_minInter_iff {M : Nat} (A B : BitSet M) (c_min : Nat) :
    c_min ≤ interCount A B ↔ symDiffCount A B + 2 * c_min ≤ popcount A + popcount B := by
  have hsd := symDiff_add_two_inter A B
  omega

/-- Headline Theorem: Exact Division-Free Pairwise Tanimoto Ordering (for Top-K heaps).
    For any two pairs with non-empty unions, the `-c₁ * c₂` terms cancel identically:
    `T(A₁, B₁) ≤ T(A₂, B₂) ↔ |A₁ ∩ B₁| * (|A₂| + |B₂|) ≤ |A₂ ∩ B₂| * (|A₁| + |B₁|)`. -/
theorem tanimoto_order_cross_mul_iff {M : Nat} {A₁ B₁ A₂ B₂ : BitSet M}
    (hU₁ : 0 < unionCount A₁ B₁) (hU₂ : 0 < unionCount A₂ B₂) :
    tanimotoLe A₁ B₁ A₂ B₂ ↔
    interCount A₁ B₁ * (popcount A₂ + popcount B₂) ≤
    interCount A₂ B₂ * (popcount A₁ + popcount B₁) := by
  unfold tanimotoLe tanimotoNum tanimotoDen
  have hne₁ : unionCount A₁ B₁ ≠ 0 := by omega
  have hne₂ : unionCount A₂ B₂ ≠ 0 := by omega
  simp only [hne₁, hne₂, ↓reduceIte]
  have hie₁ := inclusion_exclusion A₁ B₁
  have hie₂ := inclusion_exclusion A₂ B₂
  have h1 : interCount A₁ B₁ * interCount A₂ B₂ + interCount A₁ B₁ * unionCount A₂ B₂ =
            interCount A₁ B₁ * (popcount A₂ + popcount B₂) := by
    rw [← Nat.mul_add, hie₂]
  have h2 : interCount A₂ B₂ * interCount A₁ B₁ + interCount A₂ B₂ * unionCount A₁ B₁ =
            interCount A₂ B₂ * (popcount A₁ + popcount B₁) := by
    rw [← Nat.mul_add, hie₁]
  have hcomm : interCount A₁ B₁ * interCount A₂ B₂ = interCount A₂ B₂ * interCount A₁ B₁ :=
    Nat.mul_comm _ _
  omega

/-- Headline Theorem: Strict Division-Free Pairwise Tanimoto Ordering (`<`). -/
theorem tanimoto_order_lt_cross_mul_iff {M : Nat} {A₁ B₁ A₂ B₂ : BitSet M}
    (hU₁ : 0 < unionCount A₁ B₁) (hU₂ : 0 < unionCount A₂ B₂) :
    tanimotoLt A₁ B₁ A₂ B₂ ↔
    interCount A₁ B₁ * (popcount A₂ + popcount B₂) <
    interCount A₂ B₂ * (popcount A₁ + popcount B₁) := by
  unfold tanimotoLt tanimotoNum tanimotoDen
  have hne₁ : unionCount A₁ B₁ ≠ 0 := by omega
  have hne₂ : unionCount A₂ B₂ ≠ 0 := by omega
  simp only [hne₁, hne₂, ↓reduceIte]
  have hie₁ := inclusion_exclusion A₁ B₁
  have hie₂ := inclusion_exclusion A₂ B₂
  have h1 : interCount A₁ B₁ * interCount A₂ B₂ + interCount A₁ B₁ * unionCount A₂ B₂ =
            interCount A₁ B₁ * (popcount A₂ + popcount B₂) := by
    rw [← Nat.mul_add, hie₂]
  have h2 : interCount A₂ B₂ * interCount A₁ B₁ + interCount A₂ B₂ * unionCount A₁ B₁ =
            interCount A₂ B₂ * (popcount A₁ + popcount B₁) := by
    rw [← Nat.mul_add, hie₁]
  have hcomm : interCount A₁ B₁ * interCount A₂ B₂ = interCount A₂ B₂ * interCount A₁ B₁ :=
    Nat.mul_comm _ _
  omega

/-- Transitivity of exact Tanimoto ordering `tanimotoLe` across ALL pairs (including empty sets). -/
theorem tanimotoLe_trans {M : Nat} {A₁ B₁ A₂ B₂ A₃ B₃ : BitSet M}
    (h12 : tanimotoLe A₁ B₁ A₂ B₂) (h23 : tanimotoLe A₂ B₂ A₃ B₃) :
    tanimotoLe A₁ B₁ A₃ B₃ := by
  unfold tanimotoLe at *
  have hd₂ : 0 < tanimotoDen A₂ B₂ := tanimotoDen_pos A₂ B₂
  have hmul1 : tanimotoNum A₁ B₁ * tanimotoDen A₂ B₂ * tanimotoDen A₃ B₃ ≤
               tanimotoNum A₂ B₂ * tanimotoDen A₁ B₁ * tanimotoDen A₃ B₃ :=
    Nat.mul_le_mul_right _ h12
  have hmul2 : tanimotoNum A₂ B₂ * tanimotoDen A₃ B₃ * tanimotoDen A₁ B₁ ≤
               tanimotoNum A₃ B₃ * tanimotoDen A₂ B₂ * tanimotoDen A₁ B₁ :=
    Nat.mul_le_mul_right _ h23
  have hr1 : tanimotoNum A₂ B₂ * tanimotoDen A₁ B₁ * tanimotoDen A₃ B₃ =
             tanimotoNum A₂ B₂ * tanimotoDen A₃ B₃ * tanimotoDen A₁ B₁ := by
    rw [Nat.mul_assoc, Nat.mul_comm (tanimotoDen A₁ B₁), ← Nat.mul_assoc]
  have hchain : tanimotoDen A₂ B₂ * (tanimotoNum A₁ B₁ * tanimotoDen A₃ B₃) ≤
                tanimotoDen A₂ B₂ * (tanimotoNum A₃ B₃ * tanimotoDen A₁ B₁) := by
    have hL : tanimotoDen A₂ B₂ * (tanimotoNum A₁ B₁ * tanimotoDen A₃ B₃) =
              tanimotoNum A₁ B₁ * tanimotoDen A₂ B₂ * tanimotoDen A₃ B₃ := by
      rw [Nat.mul_comm (tanimotoDen A₂ B₂), Nat.mul_assoc,
          Nat.mul_comm (tanimotoDen A₃ B₃), ← Nat.mul_assoc]
    have hR : tanimotoDen A₂ B₂ * (tanimotoNum A₃ B₃ * tanimotoDen A₁ B₁) =
              tanimotoNum A₃ B₃ * tanimotoDen A₂ B₂ * tanimotoDen A₁ B₁ := by
      rw [Nat.mul_comm (tanimotoDen A₂ B₂), Nat.mul_assoc,
          Nat.mul_comm (tanimotoDen A₁ B₁), ← Nat.mul_assoc]
    rw [hL, hR]
    exact Nat.le_trans hmul1 (hr1 ▸ hmul2)
  exact Nat.le_of_mul_le_mul_left hchain hd₂

/-! ## 4. Arbitrary Bit-Permutation Invariance (Certifies Frequency Reordering) -/

/-- Permute a bitset by any bijection `π : FinPerm M`. -/
def permuteBitSet {M : Nat} (π : FinPerm M) (A : BitSet M) : BitSet M :=
  fun i => A (π.toFun i)

theorem sumFin_perm {M : Nat} (π : FinPerm M) (f : Fin M → Nat) :
    sumFin M (fun i => f (π.toFun i)) = sumFin M f := by
  have hfb : ∀ u v : Fin M, some (π.toFun u) = some v ↔ some (π.invFun v) = some u := by
    intro u v; constructor
    · intro h; cases h; simp [π.left_inv]
    · intro h; cases h; simp [π.right_inv]
  have hpb := sumFin_pbij (fun u => some (π.toFun u)) (fun v => some (π.invFun v)) hfb
    (fun _ v => f v)
  simpa using hpb

/-- Headline Theorem: Complete invariance of popcount, intersection, union, symmetric difference,
    and exact RDKit Tanimoto similarity under ANY permutation `π : FinPerm M` of bit positions.
    Formally certifies frequency-ordered bit permutation for prefix filtering & dense/sparse splits. -/
theorem bitPerm_tanimoto_invariant {M : Nat} (π : FinPerm M) (A B : BitSet M) :
    popcount (permuteBitSet π A) = popcount A ∧
    interCount (permuteBitSet π A) (permuteBitSet π B) = interCount A B ∧
    unionCount (permuteBitSet π A) (permuteBitSet π B) = unionCount A B ∧
    symDiffCount (permuteBitSet π A) (permuteBitSet π B) = symDiffCount A B ∧
    tanimotoNum (permuteBitSet π A) (permuteBitSet π B) = tanimotoNum A B ∧
    tanimotoDen (permuteBitSet π A) (permuteBitSet π B) = tanimotoDen A B := by
  have hp : popcount (permuteBitSet π A) = popcount A :=
    sumFin_perm π (fun i => boolNat (A i))
  have hi : interCount (permuteBitSet π A) (permuteBitSet π B) = interCount A B :=
    sumFin_perm π (fun i => boolNat (A i && B i))
  have hu : unionCount (permuteBitSet π A) (permuteBitSet π B) = unionCount A B :=
    sumFin_perm π (fun i => boolNat (A i || B i))
  have hs : symDiffCount (permuteBitSet π A) (permuteBitSet π B) = symDiffCount A B :=
    sumFin_perm π (fun i => boolNat (A i != B i))
  refine ⟨hp, hi, hu, hs, ?_, ?_⟩
  · unfold tanimotoNum; rw [hu, hi]
  · unfold tanimotoDen; rw [hu]

/-- Exact deduplication invariance: identical fingerprints have identical Tanimoto similarity
    to every query `Q`. -/
theorem dedup_tanimoto_eq {M : Nat} (Q A B : BitSet M) (h : A = B) :
    tanimotoNum Q A = tanimotoNum Q B ∧ tanimotoDen Q A = tanimotoDen Q B := by
  subst h; exact ⟨rfl, rfl⟩

end ApproxMces
