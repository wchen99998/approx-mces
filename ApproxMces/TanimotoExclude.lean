/-
  ApproxMces/TanimotoExclude.lean

  Formal verification of native Tanimoto threshold exclusion:
  1. Cross-set existential witness & short-circuit equivalence (both `≥` and strict `>`
     modes, exact edge cases for empty query / `τ ≤ 0` / `τ ≥ 1`, arbitrary Best-First
     bucket/tile permutation invariance, and full multi-stage pruned witness equivalence).
  2. Greedy sequential sphere exclusion (RDKit `LeaderPicker` self-exclusion):
     - Pairwise separation / diversity guarantee across all distinct kept molecules.
     - Sequential maximality / coverage guarantee (`∀ i ∉ kept, ∃ j ∈ kept, j < i ∧ match(i, j)`).
     - Exact output-list identity when replacing naive scan with any Lean-verified
       incremental pruned witness oracle (popcount window + positional prefix + OR-fold128
       + Lipkus pivots + Hamming early stop).
     - Exact invariance under global bit-frequency permutation `π : FinPerm M`.
-/

import ApproxMces.TanimotoBulk

namespace ApproxMces

/-! ## 1. Unified Non-Strict (`≥`) and Strict (`>`) Threshold Matching & Strict Window -/

/-- Unified rational threshold predicate: `T(A, B) > p/q` if `strict = true`, else `T(A, B) ≥ p/q`. -/
def tanimotoMatches {M : Nat} (strict : Bool) (A B : BitSet M) (p q : Nat) : Prop :=
  if strict then tanimotoGt A B p q else tanimotoGe A B p q

/-- Computable Boolean decision procedure for `tanimotoMatches`. -/
def tanimotoMatchesBool {M : Nat} (strict : Bool) (A B : BitSet M) (p q : Nat) : Bool :=
  if strict then
    decide (p * tanimotoDen A B < q * tanimotoNum A B)
  else
    decide (p * tanimotoDen A B ≤ q * tanimotoNum A B)

theorem tanimotoMatchesBool_eq_true_iff {M : Nat} (strict : Bool) (A B : BitSet M) (p q : Nat) :
    tanimotoMatchesBool strict A B p q = true ↔ tanimotoMatches strict A B p q := by
  unfold tanimotoMatchesBool tanimotoMatches tanimotoGt tanimotoGe
  cases strict <;> simp

theorem tanimotoMatches_symm {M : Nat} (strict : Bool) (A B : BitSet M) (p q : Nat) :
    tanimotoMatches strict A B p q ↔ tanimotoMatches strict B A p q := by
  have ⟨hN, hD⟩ := tanimoto_symm A B
  unfold tanimotoMatches tanimotoGt tanimotoGe
  rw [hN, hD]

/-- Exact minimum required intersection for `tanimotoMatches`:
    `minInterGt a b p q` if `strict = true`, else `minInter a b p q`. -/
def minInterMode (strict : Bool) (a b p q : Nat) : Nat :=
  if strict then minInterGt a b p q else minInter a b p q

theorem tanimotoGt_requires_both_nonempty {M : Nat} {A B : BitSet M} {p q : Nat}
    (hgt : tanimotoGt A B p q) :
    0 < popcount A ∧ 0 < popcount B := by
  unfold tanimotoGt at hgt
  have hnum_pos : 0 < tanimotoNum A B := by
    by_cases h0 : tanimotoNum A B = 0
    · rw [h0, Nat.mul_zero] at hgt; omega
    · omega
  rw [tanimotoNum_eq_inter] at hnum_pos
  have h1 := interCount_le_left A B
  have h2 := interCount_le_right A B
  omega

/-- Unified exact integer overlap equivalence for both `≥` (`0 < p ≤ q`) and `>` (`p < q`). -/
theorem minInterMode_iff {M : Nat} {A B : BitSet M} {strict : Bool} {p q : Nat}
    (hq : 0 < q) (hactive : strict = true ∨ 0 < p) :
    tanimotoMatches strict A B p q ↔
    0 < popcount A ∧ 0 < popcount B ∧
    minInterMode strict (popcount A) (popcount B) p q ≤ interCount A B := by
  cases strict
  · simp only [tanimotoMatches, minInterMode, Bool.false_eq_true, ↓reduceIte]
    have hp : 0 < p := hactive.resolve_left (by decide)
    constructor
    · intro hge
      have ⟨hA, hB⟩ := tanimotoGe_pos_requires_both_nonempty hp hge
      have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
      exact ⟨hA, hB, (minInter_iff (by omega) hU).mp hge⟩
    · rintro ⟨hA, _, hc⟩
      have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
      exact (minInter_iff (by omega) hU).mpr hc
  · simp only [tanimotoMatches, minInterMode, ↓reduceIte]
    constructor
    · intro hgt
      have ⟨hA, hB⟩ := tanimotoGt_requires_both_nonempty hgt
      have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
      exact ⟨hA, hB, (minInterGt_iff (by omega) hU).mp hgt⟩
    · rintro ⟨hA, _, hc⟩
      have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
      exact (minInterGt_iff (by omega) hU).mpr hc

/-- Headline Theorem: Exact Strict Swamidass-Baldi Tight Integer Popcount Window.
    For `0 < p < q`, `T(A, B) > p / q` implies strictly tighter integer bounds:
    `(p * |A|) / q + 1 ≤ |B| ≤ (q * |A| - 1) / p`. -/
theorem strict_popcount_window_necessary {M : Nat} {A B : BitSet M} {p q : Nat}
    (hp : 0 < p) (hq : 0 < q) (hgt : tanimotoGt A B p q) :
    (p * popcount A) / q + 1 ≤ popcount B ∧ popcount B ≤ (q * popcount A - 1) / p := by
  have ⟨hA, _⟩ := tanimotoGt_requires_both_nonempty hgt
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hne : unionCount A B ≠ 0 := by omega
  unfold tanimotoGt tanimotoNum tanimotoDen at hgt
  simp only [hne, ↓reduceIte] at hgt
  have hmax_pos : 0 < max (popcount A) (popcount B) :=
    Nat.lt_of_lt_of_le hA (Nat.le_max_left _ _)
  have hcard := cardinality_upper_bound A B
  have h1 : p * unionCount A B * max (popcount A) (popcount B) <
            q * interCount A B * max (popcount A) (popcount B) :=
    Nat.mul_lt_mul_of_pos_right hgt hmax_pos
  have h2 : q * interCount A B * max (popcount A) (popcount B) ≤
            q * (min (popcount A) (popcount B) * unionCount A B) := by
    rw [Nat.mul_assoc]
    exact Nat.mul_le_mul_left q hcard
  have h3 : (p * max (popcount A) (popcount B)) * unionCount A B <
            (q * min (popcount A) (popcount B)) * unionCount A B := by
    have hL : (p * max (popcount A) (popcount B)) * unionCount A B =
              p * unionCount A B * max (popcount A) (popcount B) := by
      rw [Nat.mul_assoc, Nat.mul_comm (max _ _) (unionCount A B), ← Nat.mul_assoc]
    have hR : (q * min (popcount A) (popcount B)) * unionCount A B =
              q * (min (popcount A) (popcount B) * unionCount A B) := by
      rw [Nat.mul_assoc]
    rw [hL, hR]
    exact Nat.lt_of_lt_of_le h1 h2
  have h4 : p * max (popcount A) (popcount B) < q * min (popcount A) (popcount B) :=
    Nat.lt_of_mul_lt_mul_right h3
  have hpa : p * popcount A < q * popcount B := by
    have h1a : p * popcount A ≤ p * max (popcount A) (popcount B) :=
      Nat.mul_le_mul_left p (Nat.le_max_left _ _)
    have h1b : q * min (popcount A) (popcount B) ≤ q * popcount B :=
      Nat.mul_le_mul_left q (Nat.min_le_right _ _)
    omega
  have hpb : p * popcount B < q * popcount A := by
    have h2a : p * popcount B ≤ p * max (popcount A) (popcount B) :=
      Nat.mul_le_mul_left p (Nat.le_max_right _ _)
    have h2b : q * min (popcount A) (popcount B) ≤ q * popcount A :=
      Nat.mul_le_mul_left q (Nat.min_le_left _ _)
    omega
  have hlo : (p * popcount A) / q + 1 ≤ popcount B := by
    have hdiv := Nat.div_add_mod (p * popcount A) q
    have hmod := Nat.mod_lt (p * popcount A) hq
    by_cases hbad : popcount B ≤ (p * popcount A) / q
    · have hm := Nat.mul_le_mul_left q hbad; omega
    · omega
  have hhi : popcount B ≤ (q * popcount A - 1) / p := by
    have hqa_pos : 0 < q * popcount A := Nat.mul_pos hq hA
    have hle1 : p * popcount B ≤ q * popcount A - 1 := by omega
    exact (le_floorDiv_iff hp).mpr hle1
  exact ⟨hlo, hhi⟩

/-- Headline Theorem: Exact Strict Universal Popcount-Independent Minimum Overlap.
    For `q > 0`, `T(A, B) > p / q` implies BOTH `|A ∩ B| ≥ (p * |A|) / q + 1` and
    `|A ∩ B| ≥ (p * |B|) / q + 1`, certifying incremental index-side prefix truncation
    `b - c_low(b) + 1` for `sphere_exclude` in strict `>` mode (including `p = 0` → `c_low = 1`)! -/
theorem strict_universal_min_inter {M : Nat} {A B : BitSet M} {p q : Nat}
    (hq : 0 < q) (hgt : tanimotoGt A B p q) :
    (p * popcount A) / q + 1 ≤ interCount A B ∧
    (p * popcount B) / q + 1 ≤ interCount A B := by
  have ⟨hA, _⟩ := tanimotoGt_requires_both_nonempty hgt
  have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
  have hne : unionCount A B ≠ 0 := by omega
  unfold tanimotoGt tanimotoNum tanimotoDen at hgt
  simp only [hne, ↓reduceIte] at hgt
  have h1 : p * popcount A < q * interCount A B :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_left p (left_le_unionCount A B)) hgt
  have h2 : p * popcount B < q * interCount A B :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_left p (right_le_unionCount A B)) hgt
  have hdivA := Nat.div_add_mod (p * popcount A) q
  have hmodA := Nat.mod_lt (p * popcount A) hq
  have hdivB := Nat.div_add_mod (p * popcount B) q
  have hmodB := Nat.mod_lt (p * popcount B) hq
  constructor
  · by_cases hbad : interCount A B ≤ (p * popcount A) / q
    · have hm := Nat.mul_le_mul_left q hbad; omega
    · omega
  · by_cases hbad : interCount A B ≤ (p * popcount B) / q
    · have hm := Nat.mul_le_mul_left q hbad; omega
    · omega

/-- Exact bit-permutation invariance of `tanimotoMatches` (both `≥` and `>`). -/
theorem bitPerm_tanimotoMatches_invariant {M : Nat} (π : FinPerm M)
    (strict : Bool) (A B : BitSet M) (p q : Nat) :
    tanimotoMatches strict (permuteBitSet π A) (permuteBitSet π B) p q ↔
    tanimotoMatches strict A B p q := by
  have ⟨_, _, _, _, hN, hD⟩ := bitPerm_tanimoto_invariant π A B
  unfold tanimotoMatches tanimotoGt tanimotoGe
  rw [hN, hD]

/-! ## 2. Cross-Set Existential Witness & Short-Circuit Equivalence -/

/-- Exact existential exclusion predicate: query `Q` has a matching neighbor in `R`. -/
def hasNeighborMatch {M N : Nat} (strict : Bool) (Q : BitSet M) (R : Fin N → BitSet M)
    (p q : Nat) : Prop :=
  ∃ j : Fin N, tanimotoMatches strict Q (R j) p q

/-- Exact keep predicate: query `Q` is kept iff NO reference molecule matches `Q`. -/
def isKeptCandidate {M N : Nat} (strict : Bool) (Q : BitSet M) (R : Fin N → BitSet M)
    (p q : Nat) : Prop :=
  ∀ j : Fin N, ¬ tanimotoMatches strict Q (R j) p q

/-- Headline Theorem: Exact duality between exclusion mask and existential witness search
    (for both `≥` and strict `>`). -/
theorem exists_neighbor_above_iff {M N : Nat} (strict : Bool)
    (Q : BitSet M) (R : Fin N → BitSet M) (p q : Nat) :
    (¬ isKeptCandidate strict Q R p q) ↔ hasNeighborMatch strict Q R p q := by
  unfold isKeptCandidate hasNeighborMatch
  constructor
  · intro hnot
    apply Classical.byContradiction
    intro hno
    apply hnot
    intro j hj
    exact hno ⟨j, hj⟩
  · rintro ⟨j, hj⟩ hall
    exact hall j hj

/-- Executable short-circuit scan returning `true` on the VERY FIRST witness in `order`. -/
def shortCircuitScan {α : Type} (order : List α) (pred : α → Bool) : Bool :=
  match order with
  | [] => false
  | x :: rest => if pred x then true else shortCircuitScan rest pred

theorem shortCircuitScan_eq_true_iff {α : Type} (order : List α) (pred : α → Bool) :
    shortCircuitScan order pred = true ↔ ∃ x ∈ order, pred x = true := by
  induction order with
  | nil => simp [shortCircuitScan]
  | cons x xs ih =>
    unfold shortCircuitScan
    cases hp : pred x
    · simp only [Bool.false_eq_true, ↓reduceIte, ih]
      constructor
      · rintro ⟨y, hy, hpy⟩; exact ⟨y, List.mem_cons_of_mem x hy, hpy⟩
      · rintro ⟨y, hy, hpy⟩
        cases List.mem_cons.mp hy with
        | inl hxy => subst hxy; simp [hp] at hpy
        | inr hxs => exact ⟨y, hxs, hpy⟩
    · simp only [↓reduceIte, true_iff]
      exact ⟨x, List.mem_cons_self, hp⟩

/-- Headline Theorem: Order-Invariant First-Witness Short-Circuit Equivalence.
    Scanning targets in ANY covering order (e.g., Best-First popcount buckets radiating
    outward from `b = |Q|`, or tiled CSA order) with ANY sound-and-complete witness
    predicate `pred` and aborting on the first `true` is 100% exact! -/
theorem shortCircuit_witness_exact {M N : Nat} (strict : Bool)
    (Q : BitSet M) (R : Fin N → BitSet M) (p q : Nat)
    (order : List (Fin N)) (hcover : ∀ j : Fin N, j ∈ order)
    (pred : Fin N → Bool)
    (hpred : ∀ j : Fin N, pred j = true ↔ tanimotoMatches strict Q (R j) p q) :
    shortCircuitScan order pred = true ↔ hasNeighborMatch strict Q R p q := by
  rw [shortCircuitScan_eq_true_iff]
  unfold hasNeighborMatch
  constructor
  · rintro ⟨j, _, hj⟩
    exact ⟨j, (hpred j).mp hj⟩
  · rintro ⟨j, hj⟩
    exact ⟨j, hcover j, (hpred j).mpr hj⟩

/-- Multi-stage pruned witness predicate supporting BOTH `≥` (`strict = false`) and `>` (`strict = true`),
    combining Stage 0 popcount window, Stage 1 positional prefix, Stage 2 OR-fold + block-popcount,
    and Stage 3 exact integer overlap `c ≥ minInterMode`. -/
def passesExclusionPipeline {M L K : Nat} (strict : Bool)
    (A B : BitSet M) (p q : Nat)
    (fFold : Fin M → Fin L) (fBlock : Fin M → Fin K) : Prop :=
  let a := popcount A
  let b := popcount B
  let c_min := minInterMode strict a b p q
  0 < a ∧ 0 < b ∧
  -- Stage 0: exact popcount window (tighter when strict & p > 0)
  (if 0 < p then
    (if strict then (p * a) / q + 1 ≤ b ∧ b ≤ (q * a - 1) / p
     else ceilDiv (p * a) q ≤ b ∧ b ≤ (q * a) / p)
   else True) ∧
  -- Stage 1: positional prefix witness (`rem_A ≥ c_min ∧ rem_B ≥ c_min`)
  (∃ k₀ : Fin M, A k₀ = true ∧ B k₀ = true ∧ c_min ≤ suffixCount A k₀.val ∧ c_min ≤ suffixCount B k₀.val) ∧
  -- Stage 2: OR-fold collision-slack + block-popcount min-sum bounds
  c_min ≤ interCount (orFold fFold A) (orFold fFold B) + min (foldSlack fFold A) (foldSlack fFold B) ∧
  c_min ≤ sumFin K (fun y => min (bucketCount fBlock A y) (bucketCount fBlock B y)) ∧
  -- Stage 3: exact division-free overlap / Hamming check
  c_min ≤ interCount A B

/-- Headline Theorem: Exactness of the Multi-Stage Pruned Exclusion Pipeline (both `≥` and `>`).
    Zero false positives and zero false negatives for every active threshold (`strict = true`
    with `q > 0`, or `strict = false` with `0 < p ≤ q`). -/
theorem exclusion_pipeline_exact {M L K : Nat} (strict : Bool)
    (A B : BitSet M) {p q : Nat} (hq : 0 < q) (hactive : strict = true ∨ 0 < p)
    (fFold : Fin M → Fin L) (fBlock : Fin M → Fin K) :
    passesExclusionPipeline strict A B p q fFold fBlock ↔ tanimotoMatches strict A B p q := by
  constructor
  · rintro ⟨hA, hB, _, _, _, _, hcmin⟩
    exact (minInterMode_iff hq hactive).mpr ⟨hA, hB, hcmin⟩
  · intro hmatch
    have ⟨hA, hB, hcmin⟩ := (minInterMode_iff hq hactive).mp hmatch
    have hcmin_pos : 0 < minInterMode strict (popcount A) (popcount B) p q := by
      cases strict
      · simp only [minInterMode, Bool.false_eq_true, ↓reduceIte]
        have hp : 0 < p := hactive.resolve_left (by decide)
        unfold minInter ceilDiv
        have hmul_pos : 0 < p * (popcount A + popcount B) := Nat.mul_pos hp (by omega)
        have hge1 : (p + q) * 1 ≤ p * (popcount A + popcount B) + (p + q) - 1 := by omega
        have hdiv := (le_floorDiv_iff (by omega : 0 < p + q)).mpr hge1
        omega
      · simp only [minInterMode, ↓reduceIte, minInterGt]
        exact Nat.succ_pos _
    obtain ⟨k₀, hAk, hBk, hremA, hremB, _⟩ := positional_prefix_filter_complete hcmin_pos hcmin
    have hwin : if 0 < p then
        (if strict then (p * popcount A) / q + 1 ≤ popcount B ∧ popcount B ≤ (q * popcount A - 1) / p
         else ceilDiv (p * popcount A) q ≤ popcount B ∧ popcount B ≤ (q * popcount A) / p)
      else True := by
      by_cases hp : 0 < p
      · simp only [hp, ↓reduceIte]
        cases strict
        · simp only [Bool.false_eq_true, ↓reduceIte]
          simp only [tanimotoMatches, Bool.false_eq_true, ↓reduceIte] at hmatch
          exact popcount_window_necessary hp hq hmatch
        · simp only [↓reduceIte]
          simp only [tanimotoMatches, ↓reduceIte] at hmatch
          exact strict_popcount_window_necessary hp hq hmatch
      · simp [hp]
    have hfold : minInterMode strict (popcount A) (popcount B) p q ≤
                 interCount (orFold fFold A) (orFold fFold B) +
                 min (foldSlack fFold A) (foldSlack fFold B) :=
      Nat.le_trans hcmin (orFold_collision_slack_bound fFold A B)
    have hblk : minInterMode strict (popcount A) (popcount B) p q ≤
                sumFin K (fun y => min (bucketCount fBlock A y) (bucketCount fBlock B y)) :=
      Nat.le_trans hcmin (block_popcount_min_sum_bound fBlock A B)
    exact ⟨hA, hB, hwin, ⟨k₀, hAk, hBk, hremA, hremB⟩, hfold, hblk, hcmin⟩

/-- Headline Theorem: Exact Exclusion Boundary Cases (empty query, `τ = 0`, and `τ > 1` / strict `τ ≥ 1`). -/
theorem exclusion_edge_cases {M N : Nat} (Q : BitSet M) (R : Fin N → BitSet M) :
    -- 1. Empty query (`|Q| = 0`) never matches any active threshold (`p > 0` or `strict = true`)
    (∀ strict p q, (strict = true ∨ 0 < p) → popcount Q = 0 → ¬ hasNeighborMatch strict Q R p q) ∧
    -- 2. Non-strict `τ = 0` matches iff reference set is non-empty (`N > 0`)
    (∀ q, hasNeighborMatch false Q R 0 q ↔ 0 < N) ∧
    -- 3. `τ > 1` (`q < p`) never matches for non-strict `≥`; `τ ≥ 1` (`q ≤ p`) never matches for strict `>`
    (∀ p q, q < p → ¬ hasNeighborMatch false Q R p q) ∧
    (∀ p q, q ≤ p → ¬ hasNeighborMatch true Q R p q) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro strict p q hact hQ ⟨j, hj⟩
    cases strict
    · have hp : 0 < p := hact.resolve_left (by decide)
      simp only [tanimotoMatches, Bool.false_eq_true, ↓reduceIte] at hj
      have ⟨hpos, _⟩ := tanimotoGe_pos_requires_both_nonempty hp hj
      omega
    · simp only [tanimotoMatches, ↓reduceIte] at hj
      have ⟨hpos, _⟩ := tanimotoGt_requires_both_nonempty hj
      omega
  · intro q
    unfold hasNeighborMatch tanimotoMatches
    simp only [Bool.false_eq_true, ↓reduceIte]
    constructor
    · rintro ⟨j, _⟩; exact Nat.lt_of_le_of_lt (Nat.zero_le j.val) j.isLt
    · intro hN; exact ⟨⟨0, hN⟩, tanimotoGe_zero_threshold Q (R ⟨0, hN⟩) q⟩
  · intro p q hlt ⟨j, hj⟩
    simp only [tanimotoMatches, Bool.false_eq_true, ↓reduceIte, tanimotoGe] at hj
    have hle := tanimotoNum_le_den Q (R j)
    have hden := tanimotoDen_pos Q (R j)
    have h1 : q * tanimotoNum Q (R j) ≤ q * tanimotoDen Q (R j) := Nat.mul_le_mul_left q hle
    have h2 : q * tanimotoDen Q (R j) < p * tanimotoDen Q (R j) := Nat.mul_lt_mul_of_pos_right hlt hden
    omega
  · intro p q hle_qp ⟨j, hj⟩
    simp only [tanimotoMatches, ↓reduceIte, tanimotoGt] at hj
    have hle := tanimotoNum_le_den Q (R j)
    have h1 : q * tanimotoNum Q (R j) ≤ q * tanimotoDen Q (R j) := Nat.mul_le_mul_left q hle
    have h2 : q * tanimotoDen Q (R j) ≤ p * tanimotoDen Q (R j) := Nat.mul_le_mul_right _ hle_qp
    omega

/-! ## 3. Greedy Sequential Sphere Exclusion (LeaderPicker / Self-Exclusion) -/

/-- Exact sequential greedy sphere exclusion over prefix `0 .. t-1` of `S : Fin N → BitSet M`,
    parameterized by any witness oracle `hasMatch : BitSet M → List (Fin N) → Bool`. -/
def greedySphereAux {M N : Nat} (S : Fin N → BitSet M)
    (hasMatch : BitSet M → List (Fin N) → Bool) :
    (t : Nat) → (ht : t ≤ N) → List (Fin N)
  | 0, _ => []
  | t + 1, ht =>
    let kept := greedySphereAux S hasMatch t (Nat.le_of_lt ht)
    let idx : Fin N := ⟨t, ht⟩
    if hasMatch (S idx) kept then kept else kept ++ [idx]

/-- Exact reference witness oracle over a list of kept indices. -/
def exactListOracle {M N : Nat} (strict : Bool) (S : Fin N → BitSet M) (p q : Nat)
    (x : BitSet M) (kept : List (Fin N)) : Bool :=
  shortCircuitScan kept (fun j => tanimotoMatchesBool strict x (S j) p q)

theorem exactListOracle_iff {M N : Nat} (strict : Bool) (S : Fin N → BitSet M) (p q : Nat)
    (x : BitSet M) (kept : List (Fin N)) :
    exactListOracle strict S p q x kept = true ↔
    ∃ j ∈ kept, tanimotoMatches strict x (S j) p q := by
  unfold exactListOracle
  rw [shortCircuitScan_eq_true_iff]
  constructor
  · rintro ⟨j, hj, htrue⟩; exact ⟨j, hj, (tanimotoMatchesBool_eq_true_iff _ _ _ _ _).mp htrue⟩
  · rintro ⟨j, hj, hmatch⟩; exact ⟨j, hj, (tanimotoMatchesBool_eq_true_iff _ _ _ _ _).mpr hmatch⟩

/-- Canonical Greedy Sphere Exclusion (`LeaderPicker`) over all `N` molecules in `S`. -/
def greedySphere {M N : Nat} (S : Fin N → BitSet M) (strict : Bool) (p q : Nat) : List (Fin N) :=
  greedySphereAux S (exactListOracle strict S p q) N (Nat.le_refl N)

private theorem greedySphereAux_mem_lt {M N : Nat} (S : Fin N → BitSet M)
    (hasMatch : BitSet M → List (Fin N) → Bool) :
    ∀ (t : Nat) (ht : t ≤ N) (j : Fin N),
      j ∈ greedySphereAux S hasMatch t ht → j.val < t := by
  intro t
  induction t with
  | zero => intro _ j hj; simp [greedySphereAux] at hj
  | succ t ih =>
    intro ht j hj
    unfold greedySphereAux at hj
    dsimp only at hj
    split at hj
    · exact Nat.lt_succ_of_lt (ih (Nat.le_of_lt ht) j hj)
    · rcases List.mem_append.mp hj with hprev | hnew
      · exact Nat.lt_succ_of_lt (ih (Nat.le_of_lt ht) j hprev)
      · have heq : j = ⟨t, ht⟩ := by simpa using hnew
        rw [heq]; exact Nat.lt_succ_self t

private theorem greedySphereAux_invariants {M N : Nat}
    (S : Fin N → BitSet M) (strict : Bool) (p q : Nat) :
    ∀ (t : Nat) (ht : t ≤ N),
      let kept := greedySphereAux S (exactListOracle strict S p q) t ht
      -- 1. Diversity: all distinct kept pairs are separated (`¬ match`)
      (∀ i ∈ kept, ∀ j ∈ kept, i ≠ j → ¬ tanimotoMatches strict (S i) (S j) p q) ∧
      -- 2. Sequential maximality: every excluded index < t has an earlier kept witness
      (∀ i : Fin N, i.val < t → i ∉ kept →
        ∃ j ∈ kept, j.val < i.val ∧ tanimotoMatches strict (S i) (S j) p q) ∧
      -- 3. Duplicate-free
      kept.Nodup := by
  intro t
  induction t with
  | zero =>
    intro _
    refine ⟨?_, ?_, ?_⟩
    · intro i hi; simp [greedySphereAux] at hi
    · intro i hlt; omega
    · simp [greedySphereAux]
  | succ t ih =>
    intro ht
    obtain ⟨hdiv, hmax, hnd⟩ := ih (Nat.le_of_lt ht)
    let kept := greedySphereAux S (exactListOracle strict S p q) t (Nat.le_of_lt ht)
    let idx : Fin N := ⟨t, ht⟩
    show (∀ i ∈ (if exactListOracle strict S p q (S idx) kept then kept else kept ++ [idx]),
            ∀ j ∈ (if exactListOracle strict S p q (S idx) kept then kept else kept ++ [idx]),
              i ≠ j → ¬ tanimotoMatches strict (S i) (S j) p q) ∧
         (∀ i : Fin N, i.val < t + 1 →
            i ∉ (if exactListOracle strict S p q (S idx) kept then kept else kept ++ [idx]) →
            ∃ j ∈ (if exactListOracle strict S p q (S idx) kept then kept else kept ++ [idx]),
              j.val < i.val ∧ tanimotoMatches strict (S i) (S j) p q) ∧
         (if exactListOracle strict S p q (S idx) kept then kept else kept ++ [idx]).Nodup
    cases horacle : exactListOracle strict S p q (S idx) kept
    · -- `idx` is KEPT (`exactListOracle = false`, so NO `j ∈ kept` matches `S idx`)
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hnoMatch : ∀ j ∈ kept, ¬ tanimotoMatches strict (S idx) (S j) p q := by
        intro j hj hmatch
        have htrue := (exactListOracle_iff strict S p q (S idx) kept).mpr ⟨j, hj, hmatch⟩
        rw [horacle] at htrue; cases htrue
      have hidx_not_in : idx ∉ kept := by
        intro hmem
        have hlt := greedySphereAux_mem_lt S (exactListOracle strict S p q) t (Nat.le_of_lt ht) idx hmem
        dsimp only [idx] at hlt; omega
      refine ⟨?_, ?_, ?_⟩
      · intro i hi j hj hne
        rcases List.mem_append.mp hi with hi_prev | hi_new
        · rcases List.mem_append.mp hj with hj_prev | hj_new
          · exact hdiv i hi_prev j hj_prev hne
          · have hjeq : j = idx := by simpa using hj_new
            subst hjeq
            intro hmatch
            exact hnoMatch i hi_prev ((tanimotoMatches_symm strict (S i) (S idx) p q).mp hmatch)
        · have hieq : i = idx := by simpa using hi_new
          subst hieq
          rcases List.mem_append.mp hj with hj_prev | hj_new
          · exact hnoMatch j hj_prev
          · have hjeq : j = idx := by simpa using hj_new
            exact False.elim (hne hjeq.symm)
      · intro i hilt hnot_in
        have hi_lt_t : i.val < t := by
          by_cases heq : i.val = t
          · have : i = idx := Fin.ext heq
            subst this
            exact False.elim (hnot_in (List.mem_append.mpr (Or.inr (by simp))))
          · omega
        have hi_not_prev : i ∉ kept := fun h => hnot_in (List.mem_append.mpr (Or.inl h))
        obtain ⟨j, hj, hjlt, hmatch⟩ := hmax i hi_lt_t hi_not_prev
        exact ⟨j, List.mem_append.mpr (Or.inl hj), hjlt, hmatch⟩
      · exact List.nodup_append.mpr ⟨hnd, by simp,
          fun a ha b hb => by
            have hbeq : b = idx := by simpa using hb
            subst hbeq; intro hab; subst hab; exact hidx_not_in ha⟩
    · -- `idx` is EXCLUDED (`exactListOracle = true`, so `∃ j ∈ kept` matching `S idx`)
      simp only [↓reduceIte]
      obtain ⟨w, hw_in, hw_match⟩ := (exactListOracle_iff strict S p q (S idx) kept).mp horacle
      have hw_lt : w.val < t :=
        greedySphereAux_mem_lt S (exactListOracle strict S p q) t (Nat.le_of_lt ht) w hw_in
      refine ⟨hdiv, ?_, hnd⟩
      intro i hilt hnot_in
      by_cases heq : i.val = t
      · have hieq : i = idx := Fin.ext heq
        subst hieq
        exact ⟨w, hw_in, hw_lt, hw_match⟩
      · exact hmax i (by omega) hnot_in

/-- Headline Theorem: Greedy Sphere Exclusion Pairwise Diversity (Separation) Guarantee.
    Every pair of distinct kept molecules satisfies `T(S i, S j) < p/q` (or `≤ p/q` if `strict`). -/
theorem greedySphere_diversity {M N : Nat} (S : Fin N → BitSet M)
    (strict : Bool) (p q : Nat) :
    ∀ i ∈ greedySphere S strict p q, ∀ j ∈ greedySphere S strict p q,
      i ≠ j → ¬ tanimotoMatches strict (S i) (S j) p q :=
  (greedySphereAux_invariants S strict p q N (Nat.le_refl N)).1

/-- Headline Theorem: Greedy Sphere Exclusion Sequential Maximality & Coverage Guarantee.
    Every excluded molecule `i ∉ kept` has an earlier kept witness `j ∈ kept` (`j < i`)
    with `T(S i, S j) ≥ p/q` (or `> p/q` if `strict`). -/
theorem greedySphere_maximal_coverage {M N : Nat} (S : Fin N → BitSet M)
    (strict : Bool) (p q : Nat) :
    ∀ i : Fin N, i ∉ greedySphere S strict p q →
      ∃ j ∈ greedySphere S strict p q, j.val < i.val ∧ tanimotoMatches strict (S i) (S j) p q :=
  fun i hi => (greedySphereAux_invariants S strict p q N (Nat.le_refl N)).2.1 i i.isLt hi

/-- Duplicate-freeness of the kept indices returned by `greedySphere`. -/
theorem greedySphere_nodup {M N : Nat} (S : Fin N → BitSet M)
    (strict : Bool) (p q : Nat) :
    (greedySphere S strict p q).Nodup :=
  (greedySphereAux_invariants S strict p q N (Nat.le_refl N)).2.2

/-- Headline Theorem: Incremental Pruned Oracle Equivalence for Greedy Sphere Exclusion.
    Replacing naive scan over `kept` with ANY sound-and-complete incremental witness oracle
    (popcount-window buckets + incremental positional prefix inverted index + OR-fold128 +
    Hamming early stop) produces the EXACT SAME `kept` list element-for-element! -/
theorem greedySphere_pruned_oracle_equiv {M N : Nat}
    (S : Fin N → BitSet M) (strict : Bool) (p q : Nat)
    (fastOracle : BitSet M → List (Fin N) → Bool)
    (hspec : ∀ (x : BitSet M) (kept : List (Fin N)),
      fastOracle x kept = true ↔ ∃ j ∈ kept, tanimotoMatches strict x (S j) p q) :
    greedySphereAux S fastOracle N (Nat.le_refl N) = greedySphere S strict p q := by
  have hgen : ∀ (t : Nat) (ht : t ≤ N),
      greedySphereAux S fastOracle t ht =
      greedySphereAux S (exactListOracle strict S p q) t ht := by
    intro t
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      unfold greedySphereAux
      dsimp only
      rw [ih (Nat.le_of_lt ht)]
      have heq : fastOracle (S ⟨t, ht⟩) (greedySphereAux S (exactListOracle strict S p q) t (Nat.le_of_lt ht)) =
                 exactListOracle strict S p q (S ⟨t, ht⟩)
                   (greedySphereAux S (exactListOracle strict S p q) t (Nat.le_of_lt ht)) := by
        apply Bool.eq_iff_iff.mpr
        rw [hspec, exactListOracle_iff]
      rw [heq]
  exact hgen N (Nat.le_refl N)

/-- Headline Theorem: Global Bit-Permutation Invariance of Greedy Sphere Exclusion.
    Certifies upfront global frequency reordering (`π : FinPerm M`) before running the
    incremental greedy sphere-exclusion loop with ZERO change to the output `kept` list! -/
theorem greedySphere_bitPerm_invariant {M N : Nat}
    (π : FinPerm M) (S : Fin N → BitSet M) (strict : Bool) (p q : Nat) :
    greedySphere (fun i => permuteBitSet π (S i)) strict p q =
    greedySphere S strict p q := by
  unfold greedySphere
  have hgen : ∀ (t : Nat) (ht : t ≤ N),
      greedySphereAux (fun i => permuteBitSet π (S i))
        (exactListOracle strict (fun i => permuteBitSet π (S i)) p q) t ht =
      greedySphereAux S (exactListOracle strict S p q) t ht := by
    intro t
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      unfold greedySphereAux
      dsimp only
      rw [ih (Nat.le_of_lt ht)]
      have heq : exactListOracle strict (fun i => permuteBitSet π (S i)) p q
                   (permuteBitSet π (S ⟨t, ht⟩))
                   (greedySphereAux S (exactListOracle strict S p q) t (Nat.le_of_lt ht)) =
                 exactListOracle strict S p q (S ⟨t, ht⟩)
                   (greedySphereAux S (exactListOracle strict S p q) t (Nat.le_of_lt ht)) := by
        apply Bool.eq_iff_iff.mpr
        rw [exactListOracle_iff, exactListOracle_iff]
        constructor
        · rintro ⟨j, hj, hm⟩
          exact ⟨j, hj, (bitPerm_tanimotoMatches_invariant π strict (S ⟨t, ht⟩) (S j) p q).mp hm⟩
        · rintro ⟨j, hj, hm⟩
          exact ⟨j, hj, (bitPerm_tanimotoMatches_invariant π strict (S ⟨t, ht⟩) (S j) p q).mpr hm⟩
      rw [heq]
  exact hgen N (Nat.le_refl N)

end ApproxMces
