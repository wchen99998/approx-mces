/-
  ApproxMces/TanimotoPruning.lean

  Multi-stage provably exact pruning & acceleration framework for Tanimoto
  threshold screening, all-pairs similarity join, and Top-K search:

  - Stage 0: Swamidass-Baldi tight integer cardinality window & Best-First Top-K
             popcount-bucket global stopping criterion.
  - Stage 1: Frequency-ordered positional prefix filtering & inverted-index
             candidate completeness (both query-side prefix truncation `|A| - c_min + 1`
             and target-side descending-`rem_B` posting-list early stop + All-Pairs
             index-side prefix truncation `|B| - ⌈p|B|/q⌉ + 1`).
  - Stage 2: Hierarchical sketches — arbitrary OR-Fold Collision-Slack Upper Bound
             `|A ∩ B| ≤ |orFold_f(A) ∩ orFold_f(B)| + min(slack_f(A), slack_f(B))`
             and Coarse Block-Popcount Min-Sum Upper Bound with L1 duality.
  - Stage 3: Dynamic early termination during exact verification (one-sided suffix
             budget and two-sided Hamming-budget abort).
  - Stage 4: Unified 5-Stage Pipeline Soundness & Completeness (`↔ tanimotoGe`).
-/

import ApproxMces.TanimotoMetric

namespace ApproxMces

/-! ## 1. Stage 0: Swamidass-Baldi Cardinality Window & Best-First Top-K Stopping -/

/-- Headline Theorem: Exact Swamidass-Baldi Cardinality Upper Bound.
    `T(A, B) ≤ min(|A|, |B|) / max(|A|, |B|)` in division-free integer form. -/
theorem cardinality_upper_bound {M : Nat} (A B : BitSet M) :
    interCount A B * max (popcount A) (popcount B) ≤
    min (popcount A) (popcount B) * unionCount A B := by
  have hie := inclusion_exclusion A B
  have hleA := interCount_le_left A B
  have hleB := interCount_le_right A B
  by_cases hab : popcount A ≤ popcount B
  · have hmin : min (popcount A) (popcount B) = popcount A := Nat.min_eq_left hab
    have hmax : max (popcount A) (popcount B) = popcount B := Nat.max_eq_right hab
    rw [hmin, hmax]
    have hL : interCount A B * popcount A + interCount A B * popcount B =
              interCount A B * (popcount A + popcount B) := (Nat.mul_add _ _ _).symm
    have hR : popcount A * interCount A B + popcount A * unionCount A B =
              popcount A * (popcount A + popcount B) := by
      rw [← Nat.mul_add, hie]
    have hmul : interCount A B * (popcount A + popcount B) ≤
                popcount A * (popcount A + popcount B) :=
      Nat.mul_le_mul_right _ hleA
    have hcomm : interCount A B * popcount A = popcount A * interCount A B := Nat.mul_comm _ _
    omega
  · have hba : popcount B ≤ popcount A := by omega
    have hmin : min (popcount A) (popcount B) = popcount B := Nat.min_eq_right hba
    have hmax : max (popcount A) (popcount B) = popcount A := Nat.max_eq_left hba
    rw [hmin, hmax]
    have hL : interCount A B * popcount A + interCount A B * popcount B =
              interCount A B * (popcount A + popcount B) := (Nat.mul_add _ _ _).symm
    have hR : popcount B * interCount A B + popcount B * unionCount A B =
              popcount B * (popcount A + popcount B) := by
      rw [← Nat.mul_add, hie]
    have hmul : interCount A B * (popcount A + popcount B) ≤
                popcount B * (popcount A + popcount B) :=
      Nat.mul_le_mul_right _ hleB
    have hcomm : interCount A B * popcount B = popcount B * interCount A B := Nat.mul_comm _ _
    omega

/-- Headline Theorem: Exact Swamidass-Baldi Tight Integer Popcount Window.
    For `0 < p ≤ q`, `T(A, B) ≥ p / q` implies `⌈p * |A| / q⌉ ≤ |B| ≤ ⌊q * |A| / p⌋`. -/
theorem popcount_window_necessary {M : Nat} {A B : BitSet M} {p q : Nat}
    (hp : 0 < p) (hq : 0 < q) (hge : tanimotoGe A B p q) :
    ceilDiv (p * popcount A) q ≤ popcount B ∧ popcount B ≤ (q * popcount A) / p := by
  have ⟨hA, _⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hne : unionCount A B ≠ 0 := by omega
  unfold tanimotoGe tanimotoNum tanimotoDen at hge
  simp only [hne, ↓reduceIte] at hge
  have hcard := cardinality_upper_bound A B
  have h1 : p * unionCount A B * max (popcount A) (popcount B) ≤
            q * interCount A B * max (popcount A) (popcount B) :=
    Nat.mul_le_mul_right _ hge
  have h2 : q * interCount A B * max (popcount A) (popcount B) ≤
            q * (min (popcount A) (popcount B) * unionCount A B) := by
    rw [Nat.mul_assoc]
    exact Nat.mul_le_mul_left q hcard
  have h3 : (p * max (popcount A) (popcount B)) * unionCount A B ≤
            (q * min (popcount A) (popcount B)) * unionCount A B := by
    have hL : (p * max (popcount A) (popcount B)) * unionCount A B =
              p * unionCount A B * max (popcount A) (popcount B) := by
      rw [Nat.mul_assoc, Nat.mul_comm (max _ _) (unionCount A B), ← Nat.mul_assoc]
    have hR : (q * min (popcount A) (popcount B)) * unionCount A B =
              q * (min (popcount A) (popcount B) * unionCount A B) := by
      rw [Nat.mul_assoc]
    rw [hL, hR]
    exact Nat.le_trans h1 h2
  have h4 : p * max (popcount A) (popcount B) ≤ q * min (popcount A) (popcount B) :=
    Nat.le_of_mul_le_mul_right h3 hU
  have hpa : p * popcount A ≤ q * popcount B := by
    have h1a : p * popcount A ≤ p * max (popcount A) (popcount B) :=
      Nat.mul_le_mul_left p (Nat.le_max_left _ _)
    have h1b : q * min (popcount A) (popcount B) ≤ q * popcount B :=
      Nat.mul_le_mul_left q (Nat.min_le_right _ _)
    omega
  have hpb : p * popcount B ≤ q * popcount A := by
    have h2a : p * popcount B ≤ p * max (popcount A) (popcount B) :=
      Nat.mul_le_mul_left p (Nat.le_max_right _ _)
    have h2b : q * min (popcount A) (popcount B) ≤ q * popcount A :=
      Nat.mul_le_mul_left q (Nat.min_le_left _ _)
    omega
  exact ⟨(ceilDiv_le_iff hq).mpr hpa, (le_floorDiv_iff hp).mpr hpb⟩

/-- Soundness of Stage 0 Popcount-Window pruning. -/
theorem popcount_window_prune_sound {M : Nat} {A B : BitSet M} {p q : Nat}
    (hp : 0 < p) (hq : 0 < q)
    (hout : popcount B < ceilDiv (p * popcount A) q ∨ (q * popcount A) / p < popcount B) :
    ¬ tanimotoGe A B p q := by
  intro hge
  have ⟨hlo, hhi⟩ := popcount_window_necessary hp hq hge
  omega

/-- Headline Theorem: Exact Best-First Popcount-Bucket Global Stopping for Top-K Search.
    If the current K-th best has `(c_k, u_k)` with `c_k > 0`, and bucket `b = |B|` has
    `min(|A|, |B|) * u_k < c_k * max(|A|, |B|)`, then EVERY `B` in bucket `b` satisfies
    `T(A, B) < T(A_k, B_k)` (strictly worse than the K-th best). -/
theorem popcount_bucket_topk_stop {M : Nat} {A B A_k B_k : BitSet M}
    (hck : 0 < interCount A_k B_k)
    (hstop : min (popcount A) (popcount B) * unionCount A_k B_k <
             interCount A_k B_k * max (popcount A) (popcount B)) :
    tanimotoLt A B A_k B_k := by
  unfold tanimotoLt
  have hUk : 0 < unionCount A_k B_k :=
    Nat.lt_of_lt_of_le hck (interCount_le_unionCount A_k B_k)
  have hne_k : unionCount A_k B_k ≠ 0 := by omega
  have hnum_k : tanimotoNum A_k B_k = interCount A_k B_k := tanimotoNum_eq_inter A_k B_k
  have hden_k : tanimotoDen A_k B_k = unionCount A_k B_k := by
    unfold tanimotoDen; simp [hne_k]
  rw [hnum_k, hden_k]
  by_cases hU : unionCount A B = 0
  · have ⟨hA0, _⟩ := (unionCount_eq_zero_iff A B).mp hU
    rw [tanimoto_empty_left hA0, Nat.zero_mul]
    exact Nat.mul_pos hck (tanimotoDen_pos A B)
  · have hden : tanimotoDen A B = unionCount A B := by
      unfold tanimotoDen; simp [hU]
    rw [tanimotoNum_eq_inter, hden]
    have hcard := cardinality_upper_bound A B
    have h1 : interCount A B * unionCount A_k B_k * max (popcount A) (popcount B) ≤
              min (popcount A) (popcount B) * unionCount A B * unionCount A_k B_k := by
      have hL : interCount A B * unionCount A_k B_k * max (popcount A) (popcount B) =
                (interCount A B * max (popcount A) (popcount B)) * unionCount A_k B_k := by
        rw [Nat.mul_assoc, Nat.mul_comm (unionCount A_k B_k), ← Nat.mul_assoc]
      rw [hL]
      exact Nat.mul_le_mul_right _ hcard
    have h2 : min (popcount A) (popcount B) * unionCount A B * unionCount A_k B_k <
              interCount A_k B_k * unionCount A B * max (popcount A) (popcount B) := by
      have hL : min (popcount A) (popcount B) * unionCount A B * unionCount A_k B_k =
                (min (popcount A) (popcount B) * unionCount A_k B_k) * unionCount A B := by
        rw [Nat.mul_assoc, Nat.mul_comm (unionCount A B), ← Nat.mul_assoc]
      have hR : interCount A_k B_k * unionCount A B * max (popcount A) (popcount B) =
                (interCount A_k B_k * max (popcount A) (popcount B)) * unionCount A B := by
        rw [Nat.mul_assoc, Nat.mul_comm (unionCount A B), ← Nat.mul_assoc]
      rw [hL, hR]
      exact Nat.mul_lt_mul_of_pos_right hstop (by omega)
    have hlt : (interCount A B * unionCount A_k B_k) * max (popcount A) (popcount B) <
               (interCount A_k B_k * unionCount A B) * max (popcount A) (popcount B) :=
      Nat.lt_of_le_of_lt h1 h2
    exact Nat.lt_of_mul_lt_mul_right hlt

/-! ## 2. Stage 1: Positional Prefix Filtering & Inverted-Index Completeness -/

/-- Number of set bits of `A` strictly before index `k`. -/
def prefixCount {M : Nat} (A : BitSet M) (k : Nat) : Nat :=
  sumFin M (fun i => if i.val < k then boolNat (A i) else 0)

/-- Number of set bits of `A` at or after index `k` (`rem_A(k)`). -/
def suffixCount {M : Nat} (A : BitSet M) (k : Nat) : Nat :=
  sumFin M (fun i => if k ≤ i.val then boolNat (A i) else 0)

/-- Intersection count of `A` and `B` strictly before index `k`. -/
def interPrefix {M : Nat} (A B : BitSet M) (k : Nat) : Nat :=
  sumFin M (fun i => if i.val < k then boolNat (A i && B i) else 0)

/-- Intersection count of `A` and `B` at or after index `k`. -/
def interSuffix {M : Nat} (A B : BitSet M) (k : Nat) : Nat :=
  sumFin M (fun i => if k ≤ i.val then boolNat (A i && B i) else 0)

theorem prefix_add_suffix {M : Nat} (A : BitSet M) (k : Nat) :
    prefixCount A k + suffixCount A k = popcount A := by
  unfold prefixCount suffixCount popcount
  rw [← sumFin_add]
  apply sumFin_congr; intro i
  by_cases h : i.val < k
  · have h2 : ¬ (k ≤ i.val) := by omega
    simp [h, h2]
  · have h2 : k ≤ i.val := by omega
    simp [h, h2]

theorem inter_prefix_add_suffix {M : Nat} (A B : BitSet M) (k : Nat) :
    interPrefix A B k + interSuffix A B k = interCount A B := by
  unfold interPrefix interSuffix interCount
  rw [← sumFin_add]
  apply sumFin_congr; intro i
  by_cases h : i.val < k
  · have h2 : ¬ (k ≤ i.val) := by omega
    simp [h, h2]
  · have h2 : k ≤ i.val := by omega
    simp [h, h2]

theorem interSuffix_le_left {M : Nat} (A B : BitSet M) (k : Nat) :
    interSuffix A B k ≤ suffixCount A k := by
  unfold interSuffix suffixCount
  apply sumFin_le; intro i
  split
  · cases A i <;> cases B i <;> simp [boolNat]
  · exact Nat.le_refl 0

theorem interSuffix_le_right {M : Nat} (A B : BitSet M) (k : Nat) :
    interSuffix A B k ≤ suffixCount B k := by
  unfold interSuffix suffixCount
  apply sumFin_le; intro i
  split
  · cases A i <;> cases B i <;> simp [boolNat]
  · exact Nat.le_refl 0

theorem interSuffix_le_min {M : Nat} (A B : BitSet M) (k : Nat) :
    interSuffix A B k ≤ min (suffixCount A k) (suffixCount B k) :=
  Nat.le_min.mpr ⟨interSuffix_le_left A B k, interSuffix_le_right A B k⟩

/-- Headline Theorem: Universal Popcount-Independent Minimum Overlap.
    For `0 < p ≤ q`, `T(A, B) ≥ p / q` implies BOTH `|A ∩ B| ≥ ⌈p * |A| / q⌉`
    and `|A ∩ B| ≥ ⌈p * |B| / q⌉` (certifying All-Pairs index-side prefix truncation). -/
theorem universal_min_inter {M : Nat} {A B : BitSet M} {p q : Nat}
    (hp : 0 < p) (hq : 0 < q) (hge : tanimotoGe A B p q) :
    ceilDiv (p * popcount A) q ≤ interCount A B ∧
    ceilDiv (p * popcount B) q ≤ interCount A B := by
  have ⟨hA, _⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hne : unionCount A B ≠ 0 := by omega
  unfold tanimotoGe tanimotoNum tanimotoDen at hge
  simp only [hne, ↓reduceIte] at hge
  have h1 : p * popcount A ≤ q * interCount A B :=
    Nat.le_trans (Nat.mul_le_mul_left p (left_le_unionCount A B)) hge
  have h2 : p * popcount B ≤ q * interCount A B :=
    Nat.le_trans (Nat.mul_le_mul_left p (right_le_unionCount A B)) hge
  exact ⟨(ceilDiv_le_iff hq).mpr h1, (ceilDiv_le_iff hq).mpr h2⟩

/-- Helper: Any `Fin M → Bool` with positive sum has a smallest index where it is `true`. -/
private theorem exists_min_true : ∀ {M : Nat} (f : Fin M → Bool),
    0 < sumFin M (fun i => boolNat (f i)) →
    ∃ k₀ : Fin M, f k₀ = true ∧ ∀ i : Fin M, i.val < k₀.val → f i = false := by
  intro M
  induction M with
  | zero => intro _ h; simp [sumFin] at h
  | succ M ih =>
    intro f hpos
    simp only [sumFin] at hpos
    by_cases hpre : 0 < sumFin M (fun i => boolNat (f i.castSucc))
    · obtain ⟨k₀, hktrue, hkmin⟩ := ih (fun i => f i.castSucc) hpre
      refine ⟨k₀.castSucc, hktrue, ?_⟩
      intro i hlt
      have hi_lt : i.val < M := Nat.lt_trans hlt k₀.isLt
      have hcast : i = (⟨i.val, hi_lt⟩ : Fin M).castSucc := Fin.ext rfl
      rw [hcast]
      exact hkmin ⟨i.val, hi_lt⟩ hlt
    · have hzero : sumFin M (fun i => boolNat (f i.castSucc)) = 0 := by omega
      have hall := (sumFin_boolNat_eq_zero_iff (fun i : Fin M => f i.castSucc)).mp hzero
      have hlast : f ⟨M, Nat.lt_succ_self M⟩ = true := by
        rw [hzero, Nat.zero_add] at hpos
        cases hf : f ⟨M, Nat.lt_succ_self M⟩
        · simp [hf, boolNat] at hpos
        · rfl
      refine ⟨⟨M, Nat.lt_succ_self M⟩, hlast, ?_⟩
      intro i hlt
      have hcast : i = (⟨i.val, hlt⟩ : Fin M).castSucc := Fin.ext rfl
      rw [hcast]
      exact hall ⟨i.val, hlt⟩

/-- Headline Theorem: Exact Positional Prefix-Filtering Completeness (AllPairs / PPJoin).
    For ANY `c_min > 0`, if `|A ∩ B| ≥ c_min`, then the SMALLEST shared bit `k₀` satisfies:
    1. `A k₀ = true ∧ B k₀ = true`
    2. `c_min ≤ suffixCount A k₀.val` (`k₀` lies in `A`'s prefix of length `|A| - c_min + 1`)
    3. `c_min ≤ suffixCount B k₀.val` (`k₀` lies in `B`'s prefix of length `|B| - c_min + 1`
       AND passes descending-`rem_B` early stop inside `(bit k₀, bucket |B|)`!)
    4. `∀ i < k₀, (A i && B i) = false` (`k₀` is genuinely the earliest shared bit). -/
theorem positional_prefix_filter_complete {M : Nat} {A B : BitSet M} {c_min : Nat}
    (hc : 0 < c_min) (hinter : c_min ≤ interCount A B) :
    ∃ k₀ : Fin M,
      A k₀ = true ∧
      B k₀ = true ∧
      c_min ≤ suffixCount A k₀.val ∧
      c_min ≤ suffixCount B k₀.val ∧
      (∀ i : Fin M, i.val < k₀.val → (A i && B i) = false) := by
  have hpos : 0 < interCount A B := Nat.lt_of_lt_of_le hc hinter
  obtain ⟨k₀, hboth, hmin⟩ := exists_min_true (fun i => A i && B i) hpos
  have hpre0 : interPrefix A B k₀.val = 0 := by
    unfold interPrefix
    rw [← sumFin_zero M]
    apply sumFin_congr; intro i
    by_cases hlt : i.val < k₀.val
    · simp [hlt, hmin i hlt, boolNat]
    · simp [hlt]
  have hsplit := inter_prefix_add_suffix A B k₀.val
  have hsuff_eq : interSuffix A B k₀.val = interCount A B := by omega
  have hA_ge : c_min ≤ suffixCount A k₀.val := by
    have := interSuffix_le_left A B k₀.val; omega
  have hB_ge : c_min ≤ suffixCount B k₀.val := by
    have := interSuffix_le_right A B k₀.val; omega
  have hA_true : A k₀ = true := by
    cases ha : A k₀ <;> simp [ha] at hboth; rfl
  have hB_true : B k₀ = true := by
    cases hb : B k₀ <;> simp [hb] at hboth; rfl
  exact ⟨k₀, hA_true, hB_true, hA_ge, hB_ge, hmin⟩

/-- Headline Corollary: Complete Zero-False-Negative Inverted-Index Candidate Guarantee
    for Threshold Screening (`T(A, B) ≥ p / q`) AND All-Pairs Threshold Join!
    Certifies BOTH query prefix truncation (`rem_A ≥ c_min(a,b)`), target-bucket
    descending-`rem_B` early stop (`rem_B ≥ c_min(a,b)`), and index-side prefix
    truncation (`rem_B ≥ ⌈p * |B| / q⌉`). -/
theorem threshold_prefix_index_complete {M : Nat} {A B : BitSet M} {p q : Nat}
    (hp : 0 < p) (hq : 0 < q) (hge : tanimotoGe A B p q) :
    ∃ k₀ : Fin M,
      A k₀ = true ∧
      B k₀ = true ∧
      minInter (popcount A) (popcount B) p q ≤ suffixCount A k₀.val ∧
      minInter (popcount A) (popcount B) p q ≤ suffixCount B k₀.val ∧
      ceilDiv (p * popcount B) q ≤ suffixCount B k₀.val := by
  have ⟨hA, hB⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hpq : 0 < p + q := by omega
  have hcmin_le : minInter (popcount A) (popcount B) p q ≤ interCount A B :=
    (minInter_iff hpq hU).mp hge
  have hcmin_pos : 0 < minInter (popcount A) (popcount B) p q := by
    unfold minInter ceilDiv
    have hmul_pos : 0 < p * (popcount A + popcount B) := Nat.mul_pos hp (by omega)
    have hge1 : (p + q) * 1 ≤ p * (popcount A + popcount B) + (p + q) - 1 := by omega
    have hdiv := (le_floorDiv_iff hpq).mpr hge1
    omega
  obtain ⟨k₀, hAk, hBk, hremA, hremB, hmin⟩ := positional_prefix_filter_complete hcmin_pos hcmin_le
  have ⟨_, huniB⟩ := universal_min_inter hp hq hge
  have hpre0 : interPrefix A B k₀.val = 0 := by
    unfold interPrefix
    rw [← sumFin_zero M]
    apply sumFin_congr; intro i
    by_cases hlt : i.val < k₀.val
    · simp [hlt, hmin i hlt, boolNat]
    · simp [hlt]
  have hsplit := inter_prefix_add_suffix A B k₀.val
  have hle_sufB := interSuffix_le_right A B k₀.val
  have hremB_uni : ceilDiv (p * popcount B) q ≤ suffixCount B k₀.val := by omega
  exact ⟨k₀, hAk, hBk, hremA, hremB, hremB_uni⟩

/-- Generalized r-overlap prefix filter: for ANY prefix split `k`,
    `|A ∩ B| ≤ interPrefix A B k + min(suffixCount A k, suffixCount B k)`. -/
theorem prefix_r_overlap_necessary {M : Nat} (A B : BitSet M) (k : Nat) :
    interCount A B ≤ interPrefix A B k + min (suffixCount A k) (suffixCount B k) := by
  have hsplit := inter_prefix_add_suffix A B k
  have hsuff := interSuffix_le_min A B k
  omega

/-! ## 3. Stage 2: Hierarchical Sketches (OR-Fold Collision-Slack & Block-Popcount Bounds) -/

/-- Exact popcount of `A` inside fiber `f⁻¹(y)` for any partition/folding map `f : Fin M → Fin L`. -/
def bucketCount {M L : Nat} (f : Fin M → Fin L) (A : BitSet M) (y : Fin L) : Nat :=
  sumFin M (fun x => if f x = y then boolNat (A x) else 0)

/-- Exact intersection count of `A ∩ B` inside fiber `f⁻¹(y)`. -/
def bucketInter {M L : Nat} (f : Fin M → Fin L) (A B : BitSet M) (y : Fin L) : Nat :=
  sumFin M (fun x => if f x = y then boolNat (A x && B x) else 0)

theorem sum_bucketCount {M L : Nat} (f : Fin M → Fin L) (A : BitSet M) :
    sumFin L (bucketCount f A) = popcount A := by
  unfold bucketCount popcount
  rw [sumFin_swap]
  apply sumFin_congr; intro x
  have hswap : sumFin L (fun y => if f x = y then boolNat (A x) else 0) =
               sumFin L (fun y => if y = f x then boolNat (A x) else 0) := by
    apply sumFin_congr; intro y
    by_cases h : y = f x
    · subst h; simp
    · have h' : f x ≠ y := fun heq => h heq.symm
      simp [h, h']
  rw [hswap, sumFin_single]

theorem sum_bucketInter {M L : Nat} (f : Fin M → Fin L) (A B : BitSet M) :
    sumFin L (bucketInter f A B) = interCount A B := by
  unfold bucketInter interCount
  rw [sumFin_swap]
  apply sumFin_congr; intro x
  have hswap : sumFin L (fun y => if f x = y then boolNat (A x && B x) else 0) =
               sumFin L (fun y => if y = f x then boolNat (A x && B x) else 0) := by
    apply sumFin_congr; intro y
    by_cases h : y = f x
    · subst h; simp
    · have h' : f x ≠ y := fun heq => h heq.symm
      simp [h, h']
  rw [hswap, sumFin_single]

theorem bucketInter_le_left {M L : Nat} (f : Fin M → Fin L) (A B : BitSet M) (y : Fin L) :
    bucketInter f A B y ≤ bucketCount f A y := by
  unfold bucketInter bucketCount
  apply sumFin_le; intro x
  split
  · cases A x <;> cases B x <;> simp [boolNat]
  · exact Nat.le_refl 0

theorem bucketInter_le_right {M L : Nat} (f : Fin M → Fin L) (A B : BitSet M) (y : Fin L) :
    bucketInter f A B y ≤ bucketCount f B y := by
  unfold bucketInter bucketCount
  apply sumFin_le; intro x
  split
  · cases A x <;> cases B x <;> simp [boolNat]
  · exact Nat.le_refl 0

theorem bucketInter_le_min {M L : Nat} (f : Fin M → Fin L) (A B : BitSet M) (y : Fin L) :
    bucketInter f A B y ≤ min (bucketCount f A y) (bucketCount f B y) :=
  Nat.le_min.mpr ⟨bucketInter_le_left f A B y, bucketInter_le_right f A B y⟩

/-- Headline Theorem: Coarse Block-Popcount Min-Sum Upper Bound.
    For ANY partition `f : Fin M → Fin L`,
    `|A ∩ B| ≤ ∑_y min(|A ∩ f⁻¹(y)|, |B ∩ f⁻¹(y)|)`. -/
theorem block_popcount_min_sum_bound {M L : Nat} (f : Fin M → Fin L) (A B : BitSet M) :
    interCount A B ≤ sumFin L (fun y => min (bucketCount f A y) (bucketCount f B y)) := by
  rw [← sum_bucketInter f A B]
  exact sumFin_le (fun y => bucketInter_le_min f A B y)

/-- Headline Theorem: Exact L1-Overlap Duality for Block-Popcount Sketches. -/
theorem block_popcount_l1_duality {M L : Nat} (f : Fin M → Fin L) (A B : BitSet M) :
    sumFin L (fun y => absDiff (bucketCount f A y) (bucketCount f B y)) +
    2 * sumFin L (fun y => min (bucketCount f A y) (bucketCount f B y)) =
    popcount A + popcount B := by
  rw [← sumFin_mul_left, ← sumFin_add, ← sum_bucketCount f A, ← sum_bucketCount f B, ← sumFin_add]
  apply sumFin_congr; intro y
  exact absDiff_add_two_min (bucketCount f A y) (bucketCount f B y)

/-- Soundness of Coarse Block-Popcount Min-Sum pruning. -/
theorem block_popcount_prune_sound {M L : Nat} (f : Fin M → Fin L) {A B : BitSet M} {p q : Nat}
    (hp : 0 < p)
    (hprune : sumFin L (fun y => min (bucketCount f A y) (bucketCount f B y)) <
              minInter (popcount A) (popcount B) p q) :
    ¬ tanimotoGe A B p q := by
  intro hge
  have ⟨hA, _⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hcmin := (minInter_iff (by omega) hU).mp hge
  have hub := block_popcount_min_sum_bound f A B
  omega

/-- Arbitrary OR-folding of `A : BitSet M` into `BitSet L` under `f : Fin M → Fin L`:
    slot `y` is set iff at least one bit `x` of `A` maps to `y`. -/
def orFold {M L : Nat} (f : Fin M → Fin L) (A : BitSet M) : BitSet L :=
  fun y => decide (0 < bucketCount f A y)

/-- Collision slack `Δ_f(A) = |A| - |orFold_f(A)|`: exact number of extra colliding bits. -/
def foldSlack {M L : Nat} (f : Fin M → Fin L) (A : BitSet M) : Nat :=
  popcount A - popcount (orFold f A)

theorem orFold_eq_true_iff_exists {M L : Nat} (f : Fin M → Fin L) (A : BitSet M) (y : Fin L) :
    orFold f A y = true ↔ ∃ x : Fin M, f x = y ∧ A x = true := by
  unfold orFold bucketCount
  simp only [decide_eq_true_eq]
  have hrewrite : sumFin M (fun x => if f x = y then boolNat (A x) else 0) =
                  sumFin M (fun x => boolNat (decide (f x = y) && A x)) := by
    apply sumFin_congr; intro x
    by_cases h : f x = y
    · simp [h, boolNat]
    · simp [h, boolNat]
  rw [hrewrite]
  constructor
  · intro hpos
    obtain ⟨x, hx, _⟩ := exists_min_true (fun x => decide (f x = y) && A x) hpos
    have h1 : decide (f x = y) = true := by
      cases hd : decide (f x = y) <;> simp [hd] at hx; rfl
    have h2 : A x = true := by
      cases ha : A x <;> simp [ha] at hx; rfl
    exact ⟨x, of_decide_eq_true h1, h2⟩
  · rintro ⟨x, hfx, hAx⟩
    have hsplit := sumFin_split_at x (fun z => boolNat (decide (f z = y) && A z))
    have hxval : boolNat (decide (f x = y) && A x) = 1 := by simp [hfx, hAx]
    omega

theorem boolNat_orFold_le_bucketCount {M L : Nat} (f : Fin M → Fin L) (A : BitSet M) (y : Fin L) :
    boolNat (orFold f A y) ≤ bucketCount f A y := by
  unfold orFold
  by_cases h : 0 < bucketCount f A y
  · simp [h, boolNat]; omega
  · simp [h, boolNat]

theorem popcount_orFold_le {M L : Nat} (f : Fin M → Fin L) (A : BitSet M) :
    popcount (orFold f A) ≤ popcount A := by
  rw [← sum_bucketCount f A]
  unfold popcount
  exact sumFin_le (fun y => boolNat_orFold_le_bucketCount f A y)

/-- Helper: One-sided OR-Fold collision-slack bound. -/
private theorem orFold_inter_le_left {M L : Nat} (f : Fin M → Fin L) (A B : BitSet M) :
    interCount A B ≤ interCount (orFold f A) (orFold f B) + foldSlack f A := by
  unfold foldSlack
  have hle := popcount_orFold_le f A
  -- Show `interCount A B + popcount (orFold f A) ≤ interCount (orFold f A) (orFold f B) + popcount A`
  have hsum : interCount A B + popcount (orFold f A) ≤
              interCount (orFold f A) (orFold f B) + popcount A := by
    rw [← sum_bucketInter f A B, ← sum_bucketCount f A]
    unfold popcount interCount
    rw [← sumFin_add, ← sumFin_add]
    apply sumFin_le; intro y
    have hbiA := bucketInter_le_left f A B y
    have hbiB := bucketInter_le_right f A B y
    unfold orFold
    by_cases ha : 0 < bucketCount f A y
    · by_cases hb : 0 < bucketCount f B y
      · simp [ha, hb, boolNat]; omega
      · have hbi0 : bucketInter f A B y = 0 := by omega
        simp [ha, hb, boolNat, hbi0]; omega
    · have hbi0 : bucketInter f A B y = 0 := by omega
      simp [ha, boolNat, hbi0]
  omega

/-- Headline Theorem (Novel): Arbitrary OR-Fold Collision-Slack Upper Bound.
    For ANY folding map `f : Fin M → Fin L` (e.g., 64-bit `i mod 64` or 128-bit `i mod 128`),
    `|A ∩ B| ≤ |orFold_f(A) ∩ orFold_f(B)| + min(|A| - |orFold_f(A)|, |B| - |orFold_f(B)|)`.
    Enables 1-word (64-bit) or 2-word (128-bit) provably exact candidate rejection! -/
theorem orFold_collision_slack_bound {M L : Nat} (f : Fin M → Fin L) (A B : BitSet M) :
    interCount A B ≤
    interCount (orFold f A) (orFold f B) + min (foldSlack f A) (foldSlack f B) := by
  have hL := orFold_inter_le_left f A B
  have hR : interCount A B ≤ interCount (orFold f A) (orFold f B) + foldSlack f B := by
    rw [interCount_comm A B, interCount_comm (orFold f A) (orFold f B)]
    exact orFold_inter_le_left f B A
  omega

/-- Headline Theorem: Soundness of OR-Fold Collision-Slack Pruning. -/
theorem orFold_prune_sound {M L : Nat} (f : Fin M → Fin L) {A B : BitSet M} {p q : Nat}
    (hp : 0 < p)
    (hprune : interCount (orFold f A) (orFold f B) + min (foldSlack f A) (foldSlack f B) <
              minInter (popcount A) (popcount B) p q) :
    ¬ tanimotoGe A B p q := by
  intro hge
  have ⟨hA, _⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hcmin := (minInter_iff (by omega) hU).mp hge
  have hub := orFold_collision_slack_bound f A B
  omega

/-! ## 4. Stage 3: Dynamic Early Termination (Suffix Budget & Two-Sided Hamming Budget) -/

/-- Headline Theorem: One-Sided / Two-Sided Suffix-Budget Dynamic Early Termination.
    At ANY step `k ≤ M` during sequential verification, if
    `interPrefix A B k + min(suffixCount A k, suffixCount B k) < c_min`,
    then PROVABLY `¬ tanimotoGe A B p q`. -/
theorem suffix_early_stop_sound {M : Nat} {A B : BitSet M} {k p q : Nat}
    (hp : 0 < p)
    (hstop : interPrefix A B k + min (suffixCount A k) (suffixCount B k) <
             minInter (popcount A) (popcount B) p q) :
    ¬ tanimotoGe A B p q := by
  intro hge
  have ⟨hA, _⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hcmin := (minInter_iff (by omega) hU).mp hge
  have hub := prefix_r_overlap_necessary A B k
  omega

/-- Partial Hamming distance accumulated strictly before index `k`. -/
def symDiffPrefix {M : Nat} (A B : BitSet M) (k : Nat) : Nat :=
  sumFin M (fun i => if i.val < k then boolNat (A i != B i) else 0)

theorem symDiffPrefix_le {M : Nat} (A B : BitSet M) (k : Nat) :
    symDiffPrefix A B k ≤ symDiffCount A B := by
  unfold symDiffPrefix symDiffCount
  apply sumFin_le; intro i
  split
  · exact Nat.le_refl _
  · exact Nat.zero_le _

/-- Headline Theorem: Two-Sided Hamming-Budget Dynamic Early Termination.
    At ANY step `k ≤ M` during word/bit verification, if the partial XOR popcount
    `symDiffPrefix A B k` exceeds `maxHamming |A| |B| p q` (or `|A| + |B| - 2 * c_min`),
    then PROVABLY `¬ tanimotoGe A B p q` (aborts twice as fast as one-sided miss counting!). -/
theorem hamming_early_stop_sound {M : Nat} {A B : BitSet M} {k p q : Nat}
    (hp : 0 < p) (hle : p ≤ q)
    (hstop : maxHamming (popcount A) (popcount B) p q < symDiffPrefix A B k) :
    ¬ tanimotoGe A B p q := by
  intro hge
  have ⟨hA, _⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hhb := (tanimoto_hamming_budget_iff hle (by omega) hU).mp hge
  have hpre := symDiffPrefix_le A B k
  omega

/-- Parity-tight variant of Hamming early termination directly against `c_min`. -/
theorem hamming_early_stop_minInter_sound {M : Nat} {A B : BitSet M} {k p q : Nat}
    (hp : 0 < p)
    (hstop : popcount A + popcount B <
             symDiffPrefix A B k + 2 * minInter (popcount A) (popcount B) p q) :
    ¬ tanimotoGe A B p q := by
  intro hge
  have ⟨hA, _⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hcmin := (minInter_iff (by omega) hU).mp hge
  have hhb := (hamming_budget_minInter_iff A B _).mp hcmin
  have hpre := symDiffPrefix_le A B k
  omega

/-! ## 5. Stage 4: End-to-End Unified 5-Stage Exact Pipeline Soundness & Completeness -/

/-- Complete 5-Stage Multi-Filter Exact Threshold Predicate combining:
    - Stage 0: Swamidass-Baldi tight popcount window
    - Stage 1: Positional prefix inverted-index witness (`rem_A ≥ c_min ∧ rem_B ≥ c_min`)
    - Stage 2: Multi-pivot Lipkus metric filter (all `R` pivots)
    - Stage 3: OR-fold collision-slack bound AND block-popcount min-sum bound
    - Stage 4: Exact division-free integer intersection check (`|A ∩ B| ≥ c_min`). -/
def passesUnifiedPipeline {M R L K : Nat}
    (A B : BitSet M) (p q : Nat)
    (pivots : Fin R → BitSet M)
    (fFold : Fin M → Fin L)
    (fBlock : Fin M → Fin K) : Prop :=
  let a := popcount A
  let b := popcount B
  let c_min := minInter a b p q
  -- Stage 0: non-empty & Swamidass-Baldi popcount window
  0 < a ∧ 0 < b ∧
  ceilDiv (p * a) q ≤ b ∧ b ≤ (q * a) / p ∧
  -- Stage 1: positional prefix inverted-index candidate existence
  (∃ k₀ : Fin M, A k₀ = true ∧ B k₀ = true ∧ c_min ≤ suffixCount A k₀.val ∧ c_min ≤ suffixCount B k₀.val) ∧
  -- Stage 2: multi-pivot Lipkus metric bound
  (∀ r : Fin R, q * absDiff (interCount A (pivots r) * unionCount B (pivots r))
                            (interCount B (pivots r) * unionCount A (pivots r)) ≤
                (q - p) * unionCount A (pivots r) * unionCount B (pivots r)) ∧
  -- Stage 3: OR-fold collision-slack + block-popcount min-sum upper bounds
  c_min ≤ interCount (orFold fFold A) (orFold fFold B) + min (foldSlack fFold A) (foldSlack fFold B) ∧
  c_min ≤ sumFin K (fun y => min (bucketCount fBlock A y) (bucketCount fBlock B y)) ∧
  -- Stage 4: exact division-free verification
  c_min ≤ interCount A B

/-- Headline Theorem: End-to-End Unified 5-Stage Pipeline Exactness.
    For ANY positive rational threshold `0 < p ≤ q`, ANY non-empty pivots, ANY OR-folding
    map, and ANY block partition, `passesUnifiedPipeline ↔ tanimotoGe` (ZERO false positives
    and ZERO false negatives across the entire multi-stage pruning cascade!). -/
theorem unified_threshold_pipeline_exact {M R L K : Nat}
    (A B : BitSet M) {p q : Nat} (hp : 0 < p) (hle : p ≤ q)
    (pivots : Fin R → BitSet M) (hP : ∀ r, 0 < popcount (pivots r))
    (fFold : Fin M → Fin L) (fBlock : Fin M → Fin K) :
    passesUnifiedPipeline A B p q pivots fFold fBlock ↔ tanimotoGe A B p q := by
  have hq : 0 < q := by omega
  have hpq : 0 < p + q := by omega
  constructor
  · -- Soundness (zero false positives)
    rintro ⟨hA, _, _, _, _, _, _, _, hcmin⟩
    have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
    exact (minInter_iff hpq hU).mpr hcmin
  · -- Completeness (zero false negatives across ALL 5 stages!)
    intro hge
    have ⟨hA, hB⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
    have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
    have ⟨hlo, hhi⟩ := popcount_window_necessary hp hq hge
    have hcmin := (minInter_iff hpq hU).mp hge
    obtain ⟨k₀, hAk, hBk, hremA, hremB, _⟩ := threshold_prefix_index_complete hp hq hge
    have hpiv : ∀ r : Fin R,
        q * absDiff (interCount A (pivots r) * unionCount B (pivots r))
                    (interCount B (pivots r) * unionCount A (pivots r)) ≤
        (q - p) * unionCount A (pivots r) * unionCount B (pivots r) := by
      intro r
      by_cases hbad : (q - p) * unionCount A (pivots r) * unionCount B (pivots r) <
                      q * absDiff (interCount A (pivots r) * unionCount B (pivots r))
                                  (interCount B (pivots r) * unionCount A (pivots r))
      · exact False.elim (pivot_threshold_prune_sound (hP r) hp hle hbad hge)
      · omega
    have hfold : minInter (popcount A) (popcount B) p q ≤
                 interCount (orFold fFold A) (orFold fFold B) +
                 min (foldSlack fFold A) (foldSlack fFold B) :=
      Nat.le_trans hcmin (orFold_collision_slack_bound fFold A B)
    have hblk : minInter (popcount A) (popcount B) p q ≤
                sumFin K (fun y => min (bucketCount fBlock A y) (bucketCount fBlock B y)) :=
      Nat.le_trans hcmin (block_popcount_min_sum_bound fBlock A B)
    exact ⟨hA, hB, hlo, hhi, ⟨k₀, hAk, hBk, hremA, hremB⟩, hpiv, hfold, hblk, hcmin⟩

end ApproxMces
