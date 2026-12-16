/-
  ApproxMces/TanimotoMetric.lean

  Exact formal proof that Tanimoto distance `d_T(A, B) = |A △ B| / |A ∪ B|`
  (with `d_T(∅, ∅) = 0`) is a true metric on finite bitsets (Lipkus 1999),
  together with exact division-free integer reverse-triangle-inequality bounds
  for single-pivot, multi-pivot, threshold, and Top-K pruning.

  Note on RDKit empty-set semantics:
  RDKit defines `T_RDKit(∅, ∅) = 0.0` (verified on RDKit 2026.09.3). On all
  non-empty unions (`|A ∪ B| > 0`), `d_T(A, B) = 1 - T_RDKit(A, B)` identically.
  For any non-empty pivot `P` (`|P| > 0`), `|A ∪ P| > 0` and `|B ∪ P| > 0` hold
  for ALL `A, B`, so pivot threshold and Top-K pruning theorems hold unconditionally!

  Key headline theorems:
  1. `tanimotoDist_self_zero`, `tanimotoDist_eq_zero_iff`, `tanimotoDist_symm`:
     Identity of indiscernibles and symmetry of Tanimoto distance.
  2. `lipkus_triangle_inequality`:
     Exact cross-multiplied integer Lipkus triangle inequality for ALL bitsets `A, B, C`:
     `d_num(A,C) * d_den(A,B) * d_den(B,C) ≤
      d_num(A,B) * d_den(A,C) * d_den(B,C) + d_num(B,C) * d_den(A,C) * d_den(A,B)`.
  3. `lipkus_reverse_triangle_inequality`:
     Exact integer reverse triangle inequality for any pivot `P`.
  4. `pivot_tanimoto_diff_bound`:
     Direct Tanimoto-similarity pivot bound `|c_AP * u_BP - c_BP * u_AP| * u_AB ≤ (u_AB - c_AB) * u_AP * u_BP`.
  5. `pivot_threshold_prune_sound` & `multi_pivot_threshold_prune_sound`:
     Exact division-free single-pivot and multi-pivot threshold pruning soundness.
  6. `pivot_topk_prune_sound`:
     Exact division-free Top-K pivot pruning soundness against current K-th best `(c_k, u_k)`.
-/

import ApproxMces.TanimotoCore

namespace ApproxMces

/-! ## 1. Exact Tanimoto Metric Numerator & Denominator -/

/-- Exact numerator of Tanimoto metric distance `d_T(A, B) = |A △ B| / |A ∪ B|`. -/
def tanimotoDistNum {M : Nat} (A B : BitSet M) : Nat :=
  symDiffCount A B

/-- Exact positive denominator of Tanimoto metric distance (`1` when `A = B = ∅`). -/
def tanimotoDistDen {M : Nat} (A B : BitSet M) : Nat :=
  if unionCount A B = 0 then 1 else unionCount A B

theorem tanimotoDistDen_pos {M : Nat} (A B : BitSet M) : 0 < tanimotoDistDen A B := by
  unfold tanimotoDistDen; split <;> omega

theorem tanimotoDist_self_zero {M : Nat} (A : BitSet M) :
    tanimotoDistNum A A = 0 :=
  symDiffCount_self A

theorem tanimotoDist_eq_zero_iff {M : Nat} (A B : BitSet M) :
    tanimotoDistNum A B = 0 ↔ A = B :=
  symDiffCount_eq_zero_iff A B

theorem tanimotoDist_symm {M : Nat} (A B : BitSet M) :
    tanimotoDistNum A B = tanimotoDistNum B A ∧ tanimotoDistDen A B = tanimotoDistDen B A := by
  unfold tanimotoDistNum tanimotoDistDen
  rw [symDiffCount_comm, unionCount_comm]
  exact ⟨rfl, rfl⟩

theorem tanimotoDistNum_le_den {M : Nat} (A B : BitSet M) :
    tanimotoDistNum A B ≤ tanimotoDistDen A B := by
  unfold tanimotoDistNum tanimotoDistDen
  split
  · rename_i hz
    have hs := symDiff_add_inter A B
    omega
  · have hs := symDiff_add_inter A B
    omega

/-- Exact complement relation `d_T(A, B) = 1 - T_RDKit(A, B)` on every non-empty union. -/
theorem tanimotoDist_add_tanimoto_eq_den {M : Nat} {A B : BitSet M}
    (hU : 0 < unionCount A B) :
    tanimotoDistNum A B + tanimotoNum A B = tanimotoDen A B ∧
    tanimotoDistDen A B = tanimotoDen A B := by
  unfold tanimotoDistNum tanimotoDistDen tanimotoNum tanimotoDen
  have hne : unionCount A B ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  exact ⟨symDiff_add_inter A B, trivial⟩

/-! ## 2. Exact Lipkus Triangle Inequality (7-Region Venn Proof in Pure `Nat`) -/

/-- Core raw Lipkus inequality in terms of `symDiffCount` and `unionCount` (no division, no case split). -/
theorem lipkus_raw_inequality {M : Nat} (A B C : BitSet M) :
    symDiffCount A C * unionCount A B * unionCount B C ≤
    symDiffCount A B * unionCount A C * unionCount B C +
    symDiffCount B C * unionCount A C * unionCount A B := by
  -- Decompose into the 7 non-zero Venn regions of (A, B, C):
  let n100 := sumFin M (fun i => boolNat (A i && !B i && !C i))
  let n010 := sumFin M (fun i => boolNat (!A i && B i && !C i))
  let n001 := sumFin M (fun i => boolNat (!A i && !B i && C i))
  let n110 := sumFin M (fun i => boolNat (A i && B i && !C i))
  let n011 := sumFin M (fun i => boolNat (!A i && B i && C i))
  let n101 := sumFin M (fun i => boolNat (A i && !B i && C i))
  let n111 := sumFin M (fun i => boolNat (A i && B i && C i))
  let X := n100 + n011
  let Y := n001 + n110
  let W := n110 + n011 + n101 + n111
  have hdAC : symDiffCount A C = X + Y := by
    show sumFin M (fun i => boolNat (A i != C i)) = (n100 + n011) + (n001 + n110)
    dsimp only [n100, n011, n001, n110]
    rw [← sumFin_add, ← sumFin_add, ← sumFin_add]
    apply sumFin_congr; intro i
    cases A i <;> cases B i <;> cases C i <;> rfl
  have hdAB : symDiffCount A B = X + n010 + n101 := by
    show sumFin M (fun i => boolNat (A i != B i)) = (n100 + n011) + n010 + n101
    dsimp only [n100, n011, n010, n101]
    rw [← sumFin_add, ← sumFin_add, ← sumFin_add]
    apply sumFin_congr; intro i
    cases A i <;> cases B i <;> cases C i <;> rfl
  have hdBC : symDiffCount B C = Y + n010 + n101 := by
    show sumFin M (fun i => boolNat (B i != C i)) = (n001 + n110) + n010 + n101
    dsimp only [n001, n110, n010, n101]
    rw [← sumFin_add, ← sumFin_add, ← sumFin_add]
    apply sumFin_congr; intro i
    cases A i <;> cases B i <;> cases C i <;> rfl
  have huAC : unionCount A C = n100 + n001 + W := by
    show sumFin M (fun i => boolNat (A i || C i)) = n100 + n001 + (n110 + n011 + n101 + n111)
    dsimp only [n100, n001, n110, n011, n101, n111]
    rw [← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add]
    apply sumFin_congr; intro i
    cases A i <;> cases B i <;> cases C i <;> rfl
  have huAB : unionCount A B = n100 + n010 + W := by
    show sumFin M (fun i => boolNat (A i || B i)) = n100 + n010 + (n110 + n011 + n101 + n111)
    dsimp only [n100, n010, n110, n011, n101, n111]
    rw [← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add]
    apply sumFin_congr; intro i
    cases A i <;> cases B i <;> cases C i <;> rfl
  have huBC : unionCount B C = n010 + n001 + W := by
    show sumFin M (fun i => boolNat (B i || C i)) = n010 + n001 + (n110 + n011 + n101 + n111)
    dsimp only [n010, n001, n110, n011, n101, n111]
    rw [← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add]
    apply sumFin_congr; intro i
    cases A i <;> cases B i <;> cases C i <;> rfl
  -- Part 1: X * uAB ≤ dAB * uAC
  have hX_le_uAC : X ≤ unionCount A C := by
    dsimp only [X, W] at huAC ⊢; omega
  have huAB_le : unionCount A B ≤ unionCount A C + n010 := by
    dsimp only [W] at huAB huAC ⊢; omega
  have hpart1 : X * unionCount A B ≤ symDiffCount A B * unionCount A C := by
    have h1 : X * unionCount A B ≤ X * (unionCount A C + n010) :=
      Nat.mul_le_mul_left X huAB_le
    have h2 : X * (unionCount A C + n010) = X * unionCount A C + X * n010 :=
      Nat.mul_add X (unionCount A C) n010
    have h3 : X * n010 ≤ unionCount A C * n010 :=
      Nat.mul_le_mul_right n010 hX_le_uAC
    have h4 : X * unionCount A C + unionCount A C * n010 = (X + n010) * unionCount A C := by
      rw [Nat.mul_comm (unionCount A C) n010, ← Nat.add_mul]
    have h5 : (X + n010) * unionCount A C ≤ symDiffCount A B * unionCount A C :=
      Nat.mul_le_mul_right (unionCount A C) (by omega)
    omega
  -- Part 2: Y * uBC ≤ dBC * uAC
  have hY_le_uAC : Y ≤ unionCount A C := by
    dsimp only [Y, W] at huAC ⊢; omega
  have huBC_le : unionCount B C ≤ unionCount A C + n010 := by
    dsimp only [W] at huBC huAC ⊢; omega
  have hpart2 : Y * unionCount B C ≤ symDiffCount B C * unionCount A C := by
    have h1 : Y * unionCount B C ≤ Y * (unionCount A C + n010) :=
      Nat.mul_le_mul_left Y huBC_le
    have h2 : Y * (unionCount A C + n010) = Y * unionCount A C + Y * n010 :=
      Nat.mul_add Y (unionCount A C) n010
    have h3 : Y * n010 ≤ unionCount A C * n010 :=
      Nat.mul_le_mul_right n010 hY_le_uAC
    have h4 : Y * unionCount A C + unionCount A C * n010 = (Y + n010) * unionCount A C := by
      rw [Nat.mul_comm (unionCount A C) n010, ← Nat.add_mul]
    have h5 : (Y + n010) * unionCount A C ≤ symDiffCount B C * unionCount A C :=
      Nat.mul_le_mul_right (unionCount A C) (by omega)
    omega
  -- Multiply Part 1 by uBC, Part 2 by uAB, and add!
  have h1m : X * unionCount A B * unionCount B C ≤ symDiffCount A B * unionCount A C * unionCount B C :=
    Nat.mul_le_mul_right (unionCount B C) hpart1
  have h2m : Y * unionCount B C * unionCount A B ≤ symDiffCount B C * unionCount A C * unionCount A B :=
    Nat.mul_le_mul_right (unionCount A B) hpart2
  have h2comm : Y * unionCount B C * unionCount A B = Y * unionCount A B * unionCount B C := by
    rw [Nat.mul_assoc, Nat.mul_comm (unionCount B C) (unionCount A B), ← Nat.mul_assoc]
  have hsplit : symDiffCount A C * unionCount A B * unionCount B C =
                X * unionCount A B * unionCount B C + Y * unionCount A B * unionCount B C := by
    rw [hdAC, Nat.add_mul, Nat.add_mul]
  omega

/-- Headline Theorem: Exact Lipkus Tanimoto Triangle Inequality for ALL finite bitsets `A, B, C`
    (unconditional, including all empty-set edge cases).
    In rational form: `d_T(A, C) ≤ d_T(A, B) + d_T(B, C)`. -/
theorem lipkus_triangle_inequality {M : Nat} (A B C : BitSet M) :
    tanimotoDistNum A C * tanimotoDistDen A B * tanimotoDistDen B C ≤
    tanimotoDistNum A B * tanimotoDistDen A C * tanimotoDistDen B C +
    tanimotoDistNum B C * tanimotoDistDen A C * tanimotoDistDen A B := by
  unfold tanimotoDistNum tanimotoDistDen
  by_cases hAC : unionCount A C = 0
  · have hsd : symDiffCount A C = 0 := by
      have h := symDiff_add_inter A C; omega
    simp [hAC, hsd]
  · by_cases hAB : unionCount A B = 0
    · -- A = B = ∅, C ≠ ∅: symDiff A C = union A C = symDiff B C = union B C > 0
      have ⟨hA0, hB0⟩ := (unionCount_eq_zero_iff A B).mp hAB
      have hAC_eq : symDiffCount A C = unionCount A C := by
        have h1 := symDiff_add_inter A C
        have h2 := interCount_zero_of_left_empty (B := C) hA0
        omega
      have hBC_eq : symDiffCount B C = unionCount B C := by
        have h1 := symDiff_add_inter B C
        have h2 := interCount_zero_of_left_empty (B := C) hB0
        omega
      have huBC_eq : unionCount B C = popcount C := by
        have h1 := inclusion_exclusion B C
        have h2 := interCount_zero_of_left_empty (B := C) hB0
        omega
      have huAC_eq : unionCount A C = popcount C := by
        have h1 := inclusion_exclusion A C
        have h2 := interCount_zero_of_left_empty (B := C) hA0
        omega
      have hBC : unionCount B C ≠ 0 := by omega
      simp only [hAC, hAB, hBC, ↓reduceIte]
      rw [hAC_eq, hBC_eq, huBC_eq, huAC_eq]
      simp
    · by_cases hBC : unionCount B C = 0
      · -- B = C = ∅, A ≠ ∅: symmetric case
        have ⟨hB0, hC0⟩ := (unionCount_eq_zero_iff B C).mp hBC
        have hAC_eq : symDiffCount A C = unionCount A C := by
          have h1 := symDiff_add_inter A C
          have h2 := interCount_zero_of_right_empty (A := A) hC0
          omega
        have hAB_eq : symDiffCount A B = unionCount A B := by
          have h1 := symDiff_add_inter A B
          have h2 := interCount_zero_of_right_empty (A := A) hB0
          omega
        have huAB_eq : unionCount A B = popcount A := by
          have h1 := inclusion_exclusion A B
          have h2 := interCount_zero_of_right_empty (A := A) hB0
          omega
        have huAC_eq : unionCount A C = popcount A := by
          have h1 := inclusion_exclusion A C
          have h2 := interCount_zero_of_right_empty (A := A) hC0
          omega
        simp only [hAC, hAB, hBC, ↓reduceIte]
        rw [hAC_eq, hAB_eq, huAB_eq, huAC_eq]
        simp
      · simp only [hAC, hAB, hBC, ↓reduceIte]
        exact lipkus_raw_inequality A B C

/-! ## 3. Reverse Triangle Inequality & Exact Division-Free Multi-Pivot Pruning -/

/-- Headline Theorem: Exact Reverse Triangle Inequality for ANY pivot `P`.
    In rational form: `|d_T(A, P) - d_T(B, P)| ≤ d_T(A, B)`. -/
theorem lipkus_reverse_triangle_inequality {M : Nat} (A B P : BitSet M) :
    absDiff (tanimotoDistNum A P * tanimotoDistDen B P)
            (tanimotoDistNum B P * tanimotoDistDen A P) * tanimotoDistDen A B ≤
    tanimotoDistNum A B * tanimotoDistDen A P * tanimotoDistDen B P := by
  have h1 := lipkus_triangle_inequality A B P
  have h2 := lipkus_triangle_inequality B A P
  have ⟨hsymN, hsymD⟩ := tanimotoDist_symm B A
  rw [hsymN, hsymD] at h2
  unfold absDiff
  by_cases hle : tanimotoDistNum A P * tanimotoDistDen B P ≤
                 tanimotoDistNum B P * tanimotoDistDen A P
  · simp only [hle, ↓reduceIte]
    rw [Nat.sub_mul]
    have hL : tanimotoDistNum B P * tanimotoDistDen A P * tanimotoDistDen A B =
              tanimotoDistNum B P * tanimotoDistDen A B * tanimotoDistDen A P := by
      rw [Nat.mul_assoc, Nat.mul_comm (tanimotoDistDen A P), ← Nat.mul_assoc]
    have hR1 : tanimotoDistNum A B * tanimotoDistDen B P * tanimotoDistDen A P =
               tanimotoDistNum A B * tanimotoDistDen A P * tanimotoDistDen B P := by
      rw [Nat.mul_assoc, Nat.mul_comm (tanimotoDistDen B P), ← Nat.mul_assoc]
    have hR2 : tanimotoDistNum A P * tanimotoDistDen B P * tanimotoDistDen A B =
               tanimotoDistNum A P * tanimotoDistDen B P * tanimotoDistDen A B := rfl
    rw [hL]
    omega
  · simp only [hle, ↓reduceIte]
    rw [Nat.sub_mul]
    have hL : tanimotoDistNum A P * tanimotoDistDen B P * tanimotoDistDen A B =
              tanimotoDistNum A P * tanimotoDistDen A B * tanimotoDistDen B P := by
      rw [Nat.mul_assoc, Nat.mul_comm (tanimotoDistDen B P), ← Nat.mul_assoc]
    have hR2 : tanimotoDistNum B P * tanimotoDistDen A P * tanimotoDistDen A B =
               tanimotoDistNum B P * tanimotoDistDen A P * tanimotoDistDen A B := rfl
    rw [hL]
    omega

/-- Helper: `|(u₁ - c₁)*u₂ - (u₂ - c₂)*u₁| = |c₁*u₂ - c₂*u₁|` whenever `c₁ ≤ u₁` and `c₂ ≤ u₂`. -/
private theorem absDiff_complement_mul {c₁ u₁ c₂ u₂ : Nat} (h1 : c₁ ≤ u₁) (h2 : c₂ ≤ u₂) :
    absDiff ((u₁ - c₁) * u₂) ((u₂ - c₂) * u₁) = absDiff (c₁ * u₂) (c₂ * u₁) := by
  have heq1 : (u₁ - c₁) * u₂ + c₁ * u₂ = u₁ * u₂ := by
    rw [← Nat.add_mul, Nat.sub_add_cancel h1]
  have heq2 : (u₂ - c₂) * u₁ + c₂ * u₁ = u₁ * u₂ := by
    rw [← Nat.add_mul, Nat.sub_add_cancel h2, Nat.mul_comm]
  unfold absDiff
  split <;> split <;> omega

/-- Headline Theorem: Exact Pivot Bound directly in Tanimoto Similarity coordinates `(c, u)`.
    For ANY non-empty pivot `P` (`0 < |P|`) and any `A, B` with `|A ∪ B| > 0`:
    `|c_AP * u_BP - c_BP * u_AP| * u_AB ≤ (u_AB - c_AB) * u_AP * u_BP`.
    Equivalently: `T(A, B) ≤ 1 - |T(A, P) - T(B, P)|`. -/
theorem pivot_tanimoto_diff_bound {M : Nat} {A B P : BitSet M}
    (hP : 0 < popcount P) (hU : 0 < unionCount A B) :
    absDiff (interCount A P * unionCount B P) (interCount B P * unionCount A P) * unionCount A B ≤
    (unionCount A B - interCount A B) * unionCount A P * unionCount B P := by
  have hrev := lipkus_reverse_triangle_inequality A B P
  have hUAP : 0 < unionCount A P := (unionCount_pos_iff A P).mpr (Or.inr hP)
  have hUBP : 0 < unionCount B P := (unionCount_pos_iff B P).mpr (Or.inr hP)
  have hneAB : unionCount A B ≠ 0 := by omega
  have hneAP : unionCount A P ≠ 0 := by omega
  have hneBP : unionCount B P ≠ 0 := by omega
  unfold tanimotoDistNum tanimotoDistDen at hrev
  simp only [hneAB, hneAP, hneBP, ↓reduceIte] at hrev
  have hsAB := symDiff_add_inter A B
  have hsAP := symDiff_add_inter A P
  have hsBP := symDiff_add_inter B P
  have hsdAB : symDiffCount A B = unionCount A B - interCount A B := by omega
  have hsdAP : symDiffCount A P = unionCount A P - interCount A P := by omega
  have hsdBP : symDiffCount B P = unionCount B P - interCount B P := by omega
  rw [hsdAB, hsdAP, hsdBP] at hrev
  rw [absDiff_complement_mul (interCount_le_unionCount A P) (interCount_le_unionCount B P)] at hrev
  exact hrev

/-- Headline Theorem: Exact Division-Free Single-Pivot Threshold Pruning Soundness.
    For ANY non-empty pivot `P` (`0 < |P|`) and threshold `0 < p ≤ q`:
    if `(q - p) * u_AP * u_BP < q * |c_AP * u_BP - c_BP * u_AP|`,
    then PROVABLY `¬ tanimotoGe A B p q` (zero false negatives, unconditional on `A, B`). -/
theorem pivot_threshold_prune_sound {M : Nat} {A B P : BitSet M} {p q : Nat}
    (hP : 0 < popcount P) (hp : 0 < p) (hle : p ≤ q)
    (hprune : (q - p) * unionCount A P * unionCount B P <
              q * absDiff (interCount A P * unionCount B P) (interCount B P * unionCount A P)) :
    ¬ tanimotoGe A B p q := by
  intro hge
  have ⟨hA, _⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hne : unionCount A B ≠ 0 := by omega
  unfold tanimotoGe tanimotoNum tanimotoDen at hge
  simp only [hne, ↓reduceIte] at hge
  -- From `p * u_AB ≤ q * c_AB` we get `q * (u_AB - c_AB) ≤ (q - p) * u_AB`
  have hdist : q * (unionCount A B - interCount A B) ≤ (q - p) * unionCount A B := by
    have hsub1 : q * (unionCount A B - interCount A B) + q * interCount A B = q * unionCount A B := by
      rw [← Nat.mul_add, Nat.sub_add_cancel (interCount_le_unionCount A B)]
    have hsub2 : (q - p) * unionCount A B + p * unionCount A B = q * unionCount A B := by
      rw [← Nat.add_mul, Nat.sub_add_cancel hle]
    omega
  have hpiv := pivot_tanimoto_diff_bound hP hU
  -- Multiply hpiv by q:
  have h1 : q * (absDiff (interCount A P * unionCount B P) (interCount B P * unionCount A P) * unionCount A B) ≤
            q * ((unionCount A B - interCount A B) * unionCount A P * unionCount B P) :=
    Nat.mul_le_mul_left q hpiv
  -- Rearrange RHS: `q * ((u_AB - c_AB) * u_AP * u_BP) = (q * (u_AB - c_AB)) * (u_AP * u_BP) ≤ ((q - p) * u_AB) * (u_AP * u_BP)`
  have h2 : q * ((unionCount A B - interCount A B) * unionCount A P * unionCount B P) ≤
            (q - p) * unionCount A P * unionCount B P * unionCount A B := by
    have hL : q * ((unionCount A B - interCount A B) * unionCount A P * unionCount B P) =
              (q * (unionCount A B - interCount A B)) * (unionCount A P * unionCount B P) := by
      rw [Nat.mul_assoc, Nat.mul_assoc]
    have hR : (q - p) * unionCount A P * unionCount B P * unionCount A B =
              ((q - p) * unionCount A B) * (unionCount A P * unionCount B P) := by
      rw [Nat.mul_assoc (q - p), Nat.mul_assoc (q - p),
          Nat.mul_comm (unionCount A P * unionCount B P) (unionCount A B),
          ← Nat.mul_assoc (q - p)]
    rw [hL, hR]
    exact Nat.mul_le_mul_right (unionCount A P * unionCount B P) hdist
  have h3 : (q * absDiff (interCount A P * unionCount B P) (interCount B P * unionCount A P)) * unionCount A B ≤
            ((q - p) * unionCount A P * unionCount B P) * unionCount A B := by
    rw [Nat.mul_assoc]
    exact Nat.le_trans h1 h2
  have h4 := Nat.le_of_mul_le_mul_right h3 hU
  omega

/-- Headline Theorem: Multi-Pivot Threshold Pruning Soundness.
    Given ANY family of `R` non-empty pivots, if ANY pivot rejects `(A, B)`, then `T(A, B) < p / q`. -/
theorem multi_pivot_threshold_prune_sound {M R : Nat} {A B : BitSet M}
    (pivots : Fin R → BitSet M) (hP : ∀ r, 0 < popcount (pivots r))
    {p q : Nat} (hp : 0 < p) (hle : p ≤ q)
    (hex : ∃ r : Fin R,
      (q - p) * unionCount A (pivots r) * unionCount B (pivots r) <
      q * absDiff (interCount A (pivots r) * unionCount B (pivots r))
                  (interCount B (pivots r) * unionCount A (pivots r))) :
    ¬ tanimotoGe A B p q := by
  rcases hex with ⟨r, hr⟩
  exact pivot_threshold_prune_sound (hP r) hp hle hr

/-- Headline Theorem: Exact Division-Free Top-K Pivot Pruning Soundness.
    Given any non-empty pivot `P` and current K-th best pair `(A_k, B_k)` with `c_k > 0`:
    if `(u_k - c_k) * u_AP * u_BP < u_k * |c_AP * u_BP - c_BP * u_AP|`,
    then PROVABLY `T(A, B) < T(A_k, B_k)` (cannot improve or tie the K-th best!). -/
theorem pivot_topk_prune_sound {M : Nat} {A B P A_k B_k : BitSet M}
    (hP : 0 < popcount P) (hck : 0 < interCount A_k B_k)
    (hprune : (unionCount A_k B_k - interCount A_k B_k) * unionCount A P * unionCount B P <
              unionCount A_k B_k *
              absDiff (interCount A P * unionCount B P) (interCount B P * unionCount A P)) :
    tanimotoLt A B A_k B_k := by
  have hUk : 0 < unionCount A_k B_k :=
    Nat.lt_of_lt_of_le hck (interCount_le_unionCount A_k B_k)
  have hnotGe : ¬ tanimotoGe A B (interCount A_k B_k) (unionCount A_k B_k) :=
    pivot_threshold_prune_sound hP hck (interCount_le_unionCount A_k B_k) hprune
  unfold tanimotoGe at hnotGe
  unfold tanimotoLt
  have hne : unionCount A_k B_k ≠ 0 := by omega
  have hnumk : tanimotoNum A_k B_k = interCount A_k B_k := tanimotoNum_eq_inter A_k B_k
  have hdenk : tanimotoDen A_k B_k = unionCount A_k B_k := by
    unfold tanimotoDen; simp [hne]
  rw [hnumk, hdenk]
  have hcomm1 : tanimotoNum A B * unionCount A_k B_k = unionCount A_k B_k * tanimotoNum A B :=
    Nat.mul_comm _ _
  have hcomm2 : interCount A_k B_k * tanimotoDen A B = interCount A_k B_k * tanimotoDen A B := rfl
  omega

end ApproxMces
