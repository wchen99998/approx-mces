/-
  ApproxMces/MorganProgressive.lean

  Formal verification of Billion-Scale (`|L| ≫ |E|`) Library Exclusion algorithms:
  1. Progressive Morgan Circular Fingerprint Monotonicity & Remaining-Growth Bounds:
     - `morgan_round_monotone`: `FP_k(L) ⊆ FP_R(L)` for `k ≤ R`.
     - `isNovelBall_antitone`: once an atom's bond-neighborhood ceases to be novel at
       round `k ≥ 1`, it can NEVER produce a novel bond-neighborhood at any `r > k`.
     - `morgan_round_growth_bound` & `morgan_popcount_le_radius_atoms`:
       `|FP_R(L) \ FP_k(L)| ≤ (R - k) * n_alive_k` (certifying both `n_alive_0 = |{v | deg(v) > 0}|`
       and RDKit's deduplicated `deadAtoms` survivor count `n_alive_k`!) and `|FP_R(L)| ≤ (R + 1) * V`.
  2. Union-Mask (`U_E = ⋃_{r ∈ E_active} r`) Progressive Early-Abort Soundness:
     - `empty_ref_never_matches_active`: empty references (`|r| = 0`) never match any active threshold.
     - `unionMask_miss_lower_bound`: `∀ r ∈ E, |FP_R(L) \ r| ≥ |FP_k(L) \ U_E|`.
     - `unionMask_inter_upper_bound`: `∀ r ∈ E_active, |FP_R(L) ∩ r| ≤ min(b_max, |FP_k(L) ∩ U_E| + Δ)`.
     - `unionMask_progressive_prune_sound` & `morgan_unionMask_early_abort_sound`:
       exact division-free integer rejection `(q - p) * c_max < p * miss_k` (non-strict `≥`) or
       `(q - p) * c_max ≤ p * miss_k` (strict `>`, plus `c_max = 0`), with ZERO false negatives
       across ALL `r ∈ E` simultaneously.
     - `popcount_progressive_prune_sound` & `atomCount_upper_bound_prune_sound`:
       exact progressive popcount-window rejection (`p_k` too large or `p_k + Δ` too small) and
       Stage-1 lexical SMILES atom-count pre-skip (`(R + 1) * V_lex` too small before aromaticity!).
  3. Inverted-Direction Shared-Bitset & Multi-Shard / Chunked Library Exactness:
     - `shared_excluded_skip_exact` & `packed_shared_excluded_exact`:
       O(1) skipping of already-excluded library molecules across query set `E` computes the exact
       global exclusion bitset `excluded[i] ↔ ∃ r ∈ E, tanimotoMatches(L_i, r, p, q, strict)`.
     - `sharded_library_filter_exact` & `contiguous_shards_order_exact`:
       arbitrary sharding / chunked streaming preserves exact global exclusion bitset and exact
       ordered list of surviving library molecules!
-/

import ApproxMces.MorganFingerprint
import ApproxMces.TanimotoExclude

namespace ApproxMces

/-! ## 1. Bitset Inclusion, Set-Difference Cardinality & Packed `BitVec 64` Diff -/

/-- Exact set-difference cardinality `|A \ B| = ∑_i 1[A i = true ∧ B i = false]`. -/
def diffCount {M : Nat} (A B : BitSet M) : Nat :=
  sumFin M (fun i => boolNat (A i && !B i))

/-- Bitset inclusion `A ⊆ B`. -/
def bitsetSub {M : Nat} (A B : BitSet M) : Prop :=
  ∀ i : Fin M, A i = true → B i = true

theorem bitsetSub_refl {M : Nat} (A : BitSet M) : bitsetSub A A :=
  fun _ h => h

theorem bitsetSub_trans {M : Nat} {A B C : BitSet M}
    (h1 : bitsetSub A B) (h2 : bitsetSub B C) : bitsetSub A C :=
  fun i hi => h2 i (h1 i hi)

/-- Exact partition of `|A|` into `|A ∩ B| + |A \ B|`. -/
theorem inter_add_diff_eq_popcount {M : Nat} (A B : BitSet M) :
    interCount A B + diffCount A B = popcount A := by
  unfold interCount diffCount popcount
  rw [← sumFin_add]
  apply sumFin_congr; intro i
  cases A i <;> cases B i <;> rfl

/-- Exact union identity `|A ∪ B| = |A \ B| + |B|`. -/
theorem union_eq_diff_add_right {M : Nat} (A B : BitSet M) :
    unionCount A B = diffCount A B + popcount B := by
  unfold unionCount diffCount popcount
  rw [← sumFin_add]
  apply sumFin_congr; intro i
  cases A i <;> cases B i <;> rfl

/-- Fundamental lower bound: `|A ∩ B| + |A \ B| = |A| ≤ |A ∪ B|`. -/
theorem inter_add_diff_le_union {M : Nat} (A B : BitSet M) :
    interCount A B + diffCount A B ≤ unionCount A B := by
  rw [inter_add_diff_eq_popcount]
  exact left_le_unionCount A B

/-- Packed `BitVec 64` bitwise `AND-NOT` popcount equivalence:
    `|A \ B| = ∑_w popcnt(A[w] & ~B[w])` (certifies Rust `miss_k = popcount(FP_k & !U_E)`!). -/
theorem packed_diff_exact {W : Nat} (A B : PackedFP W) :
    diffCount (unpackFP A) (unpackFP B) =
    sumFin W (fun w => bv64Popcount (A w &&& ~~~(B w))) := by
  unfold diffCount bv64Popcount
  rw [sumFin_mul_grid]
  apply sumFin_congr; intro w
  apply sumFin_congr; intro b
  have hlt : w.val * 64 + b.val < 64 * W := by
    have h1 : (w.val + 1) * 64 ≤ W * 64 := Nat.mul_le_mul_right 64 w.isLt
    have hb := b.isLt; omega
  have huA : unpackFP A ⟨w.val * 64 + b.val, hlt⟩ = (A w)[b.val] := by
    unfold unpackFP
    have hb := b.isLt
    have hdiv : (w.val * 64 + b.val) / 64 = w.val := by omega
    have hmod : (w.val * 64 + b.val) % 64 = b.val := by omega
    simp only [hdiv, hmod]
  have huB : unpackFP B ⟨w.val * 64 + b.val, hlt⟩ = (B w)[b.val] := by
    unfold unpackFP
    have hb := b.isLt
    have hdiv : (w.val * 64 + b.val) / 64 = w.val := by omega
    have hmod : (w.val * 64 + b.val) % 64 = b.val := by omega
    simp only [hdiv, hmod]
  rw [huA, huB]
  simp only [BitVec.getElem_and, BitVec.getElem_not]

theorem bitsetSub_popcount_le {M : Nat} {A B : BitSet M} (h : bitsetSub A B) :
    popcount A ≤ popcount B := by
  unfold popcount
  apply sumFin_le; intro i
  cases hA : A i
  · simp [boolNat]
  · simp [h i hA, boolNat]

theorem bitsetSub_popcount_add_diff {M : Nat} {A B : BitSet M} (h : bitsetSub A B) :
    popcount B = popcount A + diffCount B A := by
  have hinter : interCount B A = popcount A := by
    unfold interCount popcount
    apply sumFin_congr; intro i
    cases hA : A i
    · simp
    · simp [h i hA]
  have hpart := inter_add_diff_eq_popcount B A
  omega

theorem bitsetSub_inter_le_left {M : Nat} {A₁ A₂ B : BitSet M} (h : bitsetSub A₁ A₂) :
    interCount A₁ B ≤ interCount A₂ B := by
  unfold interCount
  apply sumFin_le; intro i
  cases h1 : A₁ i
  · simp [boolNat]
  · simp [h i h1, boolNat]

theorem bitsetSub_inter_le_right {M : Nat} {A B₁ B₂ : BitSet M} (h : bitsetSub B₁ B₂) :
    interCount A B₁ ≤ interCount A B₂ := by
  rw [interCount_comm A B₁, interCount_comm A B₂]
  exact bitsetSub_inter_le_left h

theorem bitsetSub_diff_mono_left {M : Nat} {A₁ A₂ B : BitSet M} (h : bitsetSub A₁ A₂) :
    diffCount A₁ B ≤ diffCount A₂ B := by
  unfold diffCount
  apply sumFin_le; intro i
  cases h1 : A₁ i
  · simp [boolNat]
  · simp [h i h1, boolNat]

theorem bitsetSub_diff_anti_right {M : Nat} {A B₁ B₂ : BitSet M} (h : bitsetSub B₁ B₂) :
    diffCount A B₂ ≤ diffCount A B₁ := by
  unfold diffCount
  apply sumFin_le; intro i
  cases h1 : B₁ i
  · cases A i <;> cases B₂ i <;> simp [boolNat]
  · simp [h i h1, boolNat]

/-- Exact growth bound on intersections: `|A₂ ∩ B| ≤ |A₁ ∩ B| + |A₂ \ A₁|`. -/
theorem interCount_le_add_diff {M : Nat} (A₁ A₂ B : BitSet M) :
    interCount A₂ B ≤ interCount A₁ B + diffCount A₂ A₁ := by
  unfold interCount diffCount
  rw [← sumFin_add]
  apply sumFin_le; intro i
  cases A₁ i <;> cases A₂ i <;> cases B i <;> simp [boolNat]

/-- Helper: Cardinality of the image of a subset `alive ⊆ Fin n` under any map `g : Fin n → Fin M`
    is bounded above by `|alive|`. -/
private theorem popcount_image_le {M n : Nat} (A : BitSet M)
    (alive : Fin n → Bool) (g : Fin n → Fin M)
    (hcov : ∀ i : Fin M, A i = true → ∃ w : Fin n, alive w = true ∧ g w = i) :
    popcount A ≤ sumFin n (fun w => boolNat (alive w)) := by
  have h1 : popcount A ≤
      sumFin M (fun i => sumFin n (fun w => if alive w && decide (g w = i) then 1 else 0)) := by
    unfold popcount
    apply sumFin_le; intro i
    cases hAi : A i
    · simp [boolNat]
    · obtain ⟨w₀, hal, hgw⟩ := hcov i hAi
      rw [sumFin_split_at w₀ (fun w => if alive w && decide (g w = i) then 1 else 0)]
      simp [hal, hgw, boolNat]
  rw [sumFin_swap] at h1
  have h2 : sumFin n (fun w => sumFin M (fun i => if alive w && decide (g w = i) then 1 else 0)) =
            sumFin n (fun w => boolNat (alive w)) := by
    apply sumFin_congr; intro w
    cases hal : alive w
    · simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte, sumFin_zero, boolNat_false]
    · simp only [Bool.true_and, boolNat_true]
      have hcong : sumFin M (fun i => if decide (g w = i) = true then 1 else 0) =
                   sumFin M (fun i => if i = g w then 1 else 0) := by
        apply sumFin_congr; intro i
        by_cases heq : i = g w
        · subst heq; simp
        · have hne : g w ≠ i := fun h => heq h.symm
          simp [heq, hne]
      rw [hcong, sumFin_single (g w) 1]
  omega

/-! ## 2. Progressive Morgan Monotonicity & Remaining-Growth Bounds -/

/-- Headline Theorem: Exact Monotonicity of Progressive Morgan Fingerprints.
    For `k ≤ R`, every bit set by radius `k` remains set in the final radius-`R` fingerprint:
    `FP_k(L) ⊆ FP_R(L)`. -/
theorem morgan_round_monotone {n m M : Nat} (hM : 0 < M)
    (G : MorganGraph n m) {k R : Nat} (hle : k ≤ R) :
    bitsetSub (morganBitSet hM G k) (morganBitSet hM G R) := by
  intro i hi
  unfold morganBitSet foldIdsBitSet morganEmitIds at hi ⊢
  rw [List.any_eq_true] at hi ⊢
  rcases hi with ⟨id, hid_mem, hmod⟩
  rw [List.mem_flatMap] at hid_mem
  rcases hid_mem with ⟨r, hr_range, hr_mem⟩
  refine ⟨id, ?_, hmod⟩
  rw [List.mem_flatMap]
  refine ⟨r, ?_, hr_mem⟩
  rw [List.mem_range] at hr_range ⊢
  omega

/-- Key Structural Theorem: Novelty Antitonicity for `1 ≤ k ≤ r`.
    Once an atom's bond-neighborhood ceases to be novel at round `k ≥ 1`, it can NEVER
    produce a novel bond-neighborhood at ANY higher radius `r ≥ k`! -/
theorem isNovelBall_antitone {n m : Nat} (G : SimpleGraph n m) {k r : Nat}
    (hk : 1 ≤ k) (hkr : k ≤ r) (v : Fin n)
    (hnov : isNovelBall G r v = true) :
    isNovelBall G k v = true := by
  unfold isNovelBall at hnov ⊢
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false] at hnov ⊢
  rcases hnov with ⟨hne_r, hnot_seen_r⟩
  -- Step 1: `hasNonEmptyBall G k v = true` (since if `B_k(v) = ∅`, then `v` is isolated so `B_r(v) = ∅`)
  have hne_k : hasNonEmptyBall G k v = true := by
    cases hk_empty : hasNonEmptyBall G k v
    · exfalso
      have hdeg0 : vertexDegree G v = 0 := by
        apply (sumFin_boolNat_eq_zero_iff (fun e => incident G v e)).mpr
        intro e
        cases hinc : incident G v e
        · rfl
        · have hb1 : bondBall G 1 v e = true :=
            (bondBall_iff_edgeDist G 1 v e).mpr ⟨0, Nat.zero_lt_one, v, ReachableIn.zero v, hinc⟩
          have hbk : bondBall G k v e = true := bondBall_monotone G hk v e hb1
          have hne' : hasNonEmptyBall G k v = true := by
            unfold hasNonEmptyBall
            rw [List.any_eq_true]
            exact ⟨e, List.mem_finRange e, hbk⟩
          rw [hk_empty] at hne'; cases hne'
      unfold hasNonEmptyBall at hne_r
      rw [List.any_eq_true] at hne_r
      rcases hne_r with ⟨e, _, hbr⟩
      have hmask0 := isolated_atom_exact G v hdeg0 r
      rw [← bondMask_union_exact G r v e, hmask0] at hbr
      simp at hbr
    · rfl
  refine ⟨hne_k, ?_⟩
  -- Step 2: If `bondMask G s w = bondMask G k v` for some `s < k`, propagate by `t = r - k`!
  intro s hs hseen_k
  rw [List.any_eq_true] at hseen_k
  rcases hseen_k with ⟨w, hw, heq_dec⟩
  rw [decide_eq_true_eq] at heq_dec
  have hs_lt_k : s < k := List.mem_range.mp hs
  -- `s` must be `≥ 1` since `bondMask G 0 w = 0#m` while `hasNonEmptyBall G k v = true`!
  have hs_pos : 1 ≤ s := by
    by_cases hs0 : s = 0
    · subst hs0
      unfold hasNonEmptyBall at hne_k
      rw [List.any_eq_true] at hne_k
      rcases hne_k with ⟨e, _, hbk⟩
      have h0 : bondMask G 0 w = 0#m := rfl
      rw [← bondMask_union_exact G k v e, ← heq_dec, h0] at hbk
      simp at hbk
    · omega
  have hprop := bondMask_collision_propagates G hk hs_pos v w heq_dec.symm (r - k)
  have hkr_add : k + (r - k) = r := by omega
  rw [hkr_add] at hprop
  have hs'_lt_r : s + (r - k) < r := by omega
  have hbad := hnot_seen_r (s + (r - k)) (List.mem_range.mpr hs'_lt_r)
  apply hbad
  rw [List.any_eq_true]
  exact ⟨w, hw, decide_eq_true hprop.symm⟩

/-- Uniqueness of minimum invariant on a shared bond-mask: any two atoms achieving
    `isMinInvOnBall` on the exact same bond-mask emit the IDENTICAL `BitVec 32` identifier. -/
private theorem minInvOnBall_unique {n m : Nat} (G : MorganGraph n m) (r : Nat)
    {v₁ v₂ : Fin n}
    (hmask : bondMask G.graph r v₁ = bondMask G.graph r v₂)
    (hmin₁ : isMinInvOnBall G r v₁ = true) (hmin₂ : isMinInvOnBall G r v₂ = true) :
    morganInv G r v₁ = morganInv G r v₂ := by
  unfold isMinInvOnBall at hmin₁ hmin₂
  rw [List.all_eq_true] at hmin₁ hmin₂
  have h12 := hmin₁ v₂ (List.mem_finRange v₂)
  have h21 := hmin₂ v₁ (List.mem_finRange v₁)
  simp only [hmask, ↓reduceIte, decide_eq_true_eq] at h12 h21
  exact BitVec.eq_of_toNat_eq (by omega)

/-- Exact per-round bit-emission cardinality bound under any `alive` bond-mask cover `S_k`
    (holds both for `k = 0` with `alive v := deg(v) > 0` AND for `k ≥ 1` with RDKit's
    deduplicated `deadAtoms` survivor set!). -/
private theorem single_round_bits_le_alive {n m M : Nat} (hM : 0 < M)
    (G : MorganGraph n m) (k r : Nat) (hkr : k < r)
    (alive : Fin n → Bool)
    (hcover :
      if k = 0 then
        ∀ v : Fin n, 0 < vertexDegree G.graph v → alive v = true
      else
        ∀ v : Fin n, isNovelBall G.graph k v = true →
          ∃ w : Fin n, alive w = true ∧ bondMask G.graph k w = bondMask G.graph k v) :
    popcount (foldIdsBitSet hM (morganRoundIds G r)) ≤
    sumFin n (fun w => boolNat (alive w)) := by
  obtain ⟨r', rfl⟩ : ∃ r', r = r' + 1 := ⟨r - 1, by omega⟩
  -- For each atom `w : Fin n`, pick the unique bit emitted on `bondMask G (r' + 1) w` (if any)
  let g : Fin n → Fin M := fun w =>
    match (List.finRange n).find? (fun v =>
      decide (bondMask G.graph (r' + 1) v = bondMask G.graph (r' + 1) w) &&
      isNovelBall G.graph (r' + 1) v &&
      isMinInvOnBall G (r' + 1) v) with
    | some v => ⟨(morganInv G (r' + 1) v).toNat % M, Nat.mod_lt _ hM⟩
    | none => ⟨0, hM⟩
  apply popcount_image_le (foldIdsBitSet hM (morganRoundIds G (r' + 1))) alive g
  intro i hi
  unfold foldIdsBitSet morganRoundIds at hi
  rw [List.any_eq_true] at hi
  rcases hi with ⟨id, hid_mem, hid_mod⟩
  rw [decide_eq_true_eq] at hid_mod
  rw [List.mem_filterMap] at hid_mem
  rcases hid_mem with ⟨v, _, hv_emit⟩
  cases hcond : (isNovelBall G.graph (r' + 1) v && isMinInvOnBall G (r' + 1) v)
  · simp [hcond] at hv_emit
  · simp only [hcond, ↓reduceIte, Option.some.injEq] at hv_emit
    subst hv_emit
    simp only [Bool.and_eq_true] at hcond
    rcases hcond with ⟨hnov_v, hmin_v⟩
    -- Obtain `w` with `alive w = true` and `bondMask G (r' + 1) w = bondMask G (r' + 1) v`
    have hw_ex : ∃ w : Fin n, alive w = true ∧
        bondMask G.graph (r' + 1) w = bondMask G.graph (r' + 1) v := by
      by_cases hk0 : k = 0
      · simp only [hk0, ↓reduceIte] at hcover
        have hdeg_pos : 0 < vertexDegree G.graph v := by
          by_cases h0 : vertexDegree G.graph v = 0
          · unfold isNovelBall hasNonEmptyBall at hnov_v
            simp only [Bool.and_eq_true, List.any_eq_true] at hnov_v
            rcases hnov_v.1 with ⟨e, _, hbr⟩
            have hmask0 := isolated_atom_exact G.graph v h0 (r' + 1)
            rw [← bondMask_union_exact G.graph (r' + 1) v e, hmask0] at hbr
            simp at hbr
          · omega
        exact ⟨v, hcover v hdeg_pos, rfl⟩
      · simp only [hk0, ↓reduceIte] at hcover
        have hk1 : 1 ≤ k := by omega
        have hnov_k : isNovelBall G.graph k v = true :=
          isNovelBall_antitone G.graph hk1 (by omega) v hnov_v
        obtain ⟨w, hal_w, hmask_k⟩ := hcover v hnov_k
        have hprop := bondMask_collision_propagates G.graph hk1 hk1 w v hmask_k (r' + 1 - k)
        have hidx : k + (r' + 1 - k) = r' + 1 := by omega
        rw [hidx] at hprop
        exact ⟨w, hal_w, hprop⟩
    obtain ⟨w, hal_w, hmask_wv⟩ := hw_ex
    refine ⟨w, hal_w, ?_⟩
    -- Since `v` satisfies the `find?` predicate for `w`, `find?` returns `some v₀` with same mask & `isMinInvOnBall`!
    dsimp only [g]
    cases hfind : (List.finRange n).find? (fun v' =>
      decide (bondMask G.graph (r' + 1) v' = bondMask G.graph (r' + 1) w) &&
      isNovelBall G.graph (r' + 1) v' &&
      isMinInvOnBall G (r' + 1) v') with
    | none =>
      exfalso
      have hnone := List.find?_eq_none.mp hfind v (List.mem_finRange v)
      simp [hmask_wv, hnov_v, hmin_v] at hnone
    | some v₀ =>
      have hsat := List.find?_some hfind
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hsat
      have hmask_eq : bondMask G.graph (r' + 1) v₀ = bondMask G.graph (r' + 1) v :=
        hsat.1.1.trans hmask_wv
      have hinv_eq : morganInv G (r' + 1) v₀ = morganInv G (r' + 1) v :=
        minInvOnBall_unique G (r' + 1) hmask_eq hsat.2 hmin_v
      apply Fin.ext
      simp only
      rw [hinv_eq]
      exact hid_mod

/-- Headline Theorem: Progressive Morgan Remaining-Growth Upper Bound.
    For ANY `k ≤ R` and ANY valid alive-atom set `alive` after round `k`
    (covering all degree-`> 0` atoms when `k = 0`, or covering all novel round-`k`
    bond-masks when `k ≥ 1` — including RDKit's deduplicated `deadAtoms` survivors!):
    `|FP_R(L) \ FP_k(L)| ≤ (R - k) * n_alive_k`. -/
theorem morgan_round_growth_bound {n m M : Nat} (hM : 0 < M)
    (G : MorganGraph n m) {k R : Nat} (hle : k ≤ R)
    (alive : Fin n → Bool)
    (hcover :
      if k = 0 then
        ∀ v : Fin n, 0 < vertexDegree G.graph v → alive v = true
      else
        ∀ v : Fin n, isNovelBall G.graph k v = true →
          ∃ w : Fin n, alive w = true ∧ bondMask G.graph k w = bondMask G.graph k v) :
    diffCount (morganBitSet hM G R) (morganBitSet hM G k) ≤
    (R - k) * sumFin n (fun w => boolNat (alive w)) := by
  let nAlive := sumFin n (fun w => boolNat (alive w))
  obtain ⟨d, rfl⟩ : ∃ d, R = k + d := ⟨R - k, by omega⟩
  have hsub_eq : k + d - k = d := by omega
  rw [hsub_eq]
  induction d with
  | zero =>
    have h0 : diffCount (morganBitSet hM G (k + 0)) (morganBitSet hM G k) = 0 := by
      simp only [Nat.add_zero]
      unfold diffCount
      rw [← sumFin_zero M]
      apply sumFin_congr; intro i
      cases morganBitSet hM G k i <;> rfl
    omega
  | succ d ih =>
    -- Step: `|FP_{k+d+1} \ FP_k| ≤ |FP_{k+d} \ FP_k| + |RoundBits(k+d+1)|`
    have hstep :
        diffCount (morganBitSet hM G (k + (d + 1))) (morganBitSet hM G k) ≤
        diffCount (morganBitSet hM G (k + d)) (morganBitSet hM G k) +
        popcount (foldIdsBitSet hM (morganRoundIds G (k + d + 1))) := by
      unfold diffCount popcount
      rw [← sumFin_add]
      apply sumFin_le; intro i
      cases hk_bit : morganBitSet hM G k i
      · simp only [Bool.not_false, Bool.and_true]
        cases hnew : morganBitSet hM G (k + (d + 1)) i
        · simp [boolNat]
        · unfold morganBitSet foldIdsBitSet morganEmitIds at hnew
          rw [List.any_eq_true] at hnew
          rcases hnew with ⟨id, hid_mem, hmod⟩
          rw [List.mem_flatMap] at hid_mem
          rcases hid_mem with ⟨r, hr_range, hr_mem⟩
          rw [List.mem_range] at hr_range
          by_cases hr_last : r = k + d + 1
          · subst hr_last
            have hround : foldIdsBitSet hM (morganRoundIds G (k + d + 1)) i = true := by
              unfold foldIdsBitSet; rw [List.any_eq_true]; exact ⟨id, hr_mem, hmod⟩
            simp [hround, boolNat]
          · have hprev : morganBitSet hM G (k + d) i = true := by
              unfold morganBitSet foldIdsBitSet morganEmitIds
              rw [List.any_eq_true]
              refine ⟨id, ?_, hmod⟩
              rw [List.mem_flatMap]
              exact ⟨r, List.mem_range.mpr (by omega), hr_mem⟩
            simp [hprev, boolNat]
      · simp [boolNat]
    have hround_le : popcount (foldIdsBitSet hM (morganRoundIds G (k + d + 1))) ≤ nAlive :=
      single_round_bits_le_alive hM G k (k + d + 1) (by omega) alive hcover
    have hmul_succ : (d + 1) * nAlive = d * nAlive + nAlive := by rw [Nat.add_mul, Nat.one_mul]
    dsimp only [nAlive] at hround_le hmul_succ
    omega

/-- Exact radius-0 popcount bound: `|FP_0(L)| ≤ V` (`n` atoms). -/
theorem morgan_r0_popcount_le_atoms {n m M : Nat} (hM : 0 < M) (G : MorganGraph n m) :
    popcount (morganBitSet hM G 0) ≤ n := by
  let g : Fin n → Fin M := fun w => ⟨(G.initInv w).toNat % M, Nat.mod_lt _ hM⟩
  have hle := popcount_image_le (morganBitSet hM G 0) (fun _ => true) g (by
    intro i hi
    unfold morganBitSet foldIdsBitSet morganEmitIds at hi
    rw [List.any_eq_true] at hi
    rcases hi with ⟨id, hid_mem, hmod⟩
    rw [decide_eq_true_eq] at hmod
    rw [List.mem_flatMap] at hid_mem
    rcases hid_mem with ⟨r, hr_range, hr_mem⟩
    have hr0 : r = 0 := by rw [List.mem_range] at hr_range; omega
    subst hr0
    unfold morganRoundIds at hr_mem
    rw [List.mem_map] at hr_mem
    rcases hr_mem with ⟨w, _, rfl⟩
    exact ⟨w, rfl, Fin.ext hmod⟩)
  have hsum1 : ∀ l : Nat, sumFin l (fun _ => boolNat true) = l := by
    intro l
    induction l with
    | zero => rfl
    | succ k ih =>
      simp only [sumFin]
      rw [ih, boolNat_true]
  rw [hsum1 n] at hle
  exact hle

/-- Headline Theorem: Global Morgan Popcount Bound by Atom Count and Radius.
    For EVERY molecular graph `G` with `n` atoms, radius `R`, and `M > 0`:
    1. `|FP_R(L)| ≤ n + R * |{v | deg(v) > 0}|` (tight with isolated-atom exclusion!), and
    2. `|FP_R(L)| ≤ (R + 1) * n` (certifying Stage-1 lexical atom-count pre-skip!). -/
theorem morgan_popcount_le_radius_atoms {n m M : Nat} (hM : 0 < M)
    (G : MorganGraph n m) (R : Nat) :
    popcount (morganBitSet hM G R) ≤
      n + R * sumFin n (fun v => boolNat (decide (0 < vertexDegree G.graph v))) ∧
    popcount (morganBitSet hM G R) ≤ (R + 1) * n := by
  have hsub := morgan_round_monotone hM G (Nat.zero_le R)
  have hsplit := bitsetSub_popcount_add_diff hsub
  have hr0 := morgan_r0_popcount_le_atoms hM G
  have hgrow := morgan_round_growth_bound hM G (Nat.zero_le R)
    (fun v => decide (0 < vertexDegree G.graph v))
    (by simp)
  simp only [Nat.sub_zero] at hgrow
  have halive_le : sumFin n (fun v => boolNat (decide (0 < vertexDegree G.graph v))) ≤ n := by
    have hle1 : sumFin n (fun v => boolNat (decide (0 < vertexDegree G.graph v))) ≤
                sumFin n (fun _ => 1) :=
      sumFin_le (fun v => boolNat_le_one _)
    have hsum1 : ∀ l : Nat, sumFin l (fun _ => 1) = l := by
      intro l
      induction l with
      | zero => rfl
      | succ k ih => simp [sumFin, ih]
    have hsn := hsum1 n
    omega
  have htight : popcount (morganBitSet hM G R) ≤
      n + R * sumFin n (fun v => boolNat (decide (0 < vertexDegree G.graph v))) := by omega
  have hmul : R * sumFin n (fun v => boolNat (decide (0 < vertexDegree G.graph v))) ≤ R * n :=
    Nat.mul_le_mul_left R halive_le
  have htot : (R + 1) * n = R * n + n := by rw [Nat.add_mul, Nat.one_mul]
  exact ⟨htight, by omega⟩

/-! ## 3. Union-Mask (`U_E`) Progressive Early-Abort Soundness -/

/-- Union mask `U_E = ⋃_{j : Fin K} E j` across all exclusion references `E`. -/
def unionMask {M K : Nat} (E : Fin K → BitSet M) : BitSet M :=
  fun i => (List.finRange K).any (fun j => E j i)

/-- Every individual reference `E j` is a subset of `unionMask E`. -/
theorem ref_sub_unionMask {M K : Nat} (E : Fin K → BitSet M) (j : Fin K) :
    bitsetSub (E j) (unionMask E) := by
  intro i hi
  unfold unionMask
  rw [List.any_eq_true]
  exact ⟨j, List.mem_finRange j, hi⟩

/-- `unionMask E` equals the union restricted strictly to active (non-empty) references `E_active`. -/
theorem unionMask_eq_active_union {M K : Nat} (E : Fin K → BitSet M) (i : Fin M) :
    unionMask E i =
    (List.finRange K).any (fun j => decide (0 < popcount (E j)) && E j i) := by
  apply Bool.eq_iff_iff.mpr
  unfold unionMask
  simp only [List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨j, hj, hji⟩
    refine ⟨j, hj, ?_, hji⟩
    by_cases h0 : popcount (E j) = 0
    · have := (popcount_eq_zero_iff (E j)).mp h0 i
      rw [hji] at this; cases this
    · omega
  · rintro ⟨j, hj, _, hji⟩
    exact ⟨j, hj, hji⟩

/-- Packed `BitVec 64` union mask `U_E[w] = E_0[w] | E_1[w] | ... | E_{K-1}[w]`. -/
def packedUnionMask {W K : Nat} (E : Fin K → PackedFP W) : PackedFP W :=
  fun w => (List.finRange K).foldl (fun acc j => acc ||| E j w) 0#64

theorem packedUnionMask_exact {W K : Nat} (E : Fin K → PackedFP W) :
    unpackFP (packedUnionMask E) = unionMask (fun j => unpackFP (E j)) := by
  have hfold : ∀ (xs : List (Fin K)) (w : Fin W) (init : BitVec 64) (b : Nat) (hb : b < 64),
      (xs.foldl (fun acc j => acc ||| E j w) init)[b] =
      (init[b] || xs.any (fun j => (E j w)[b])) := by
    intro xs w init b hb
    induction xs generalizing init with
    | nil => simp
    | cons x xs ih =>
      simp only [List.foldl_cons, List.any_cons]
      rw [ih (init ||| E x w), BitVec.getElem_or, Bool.or_assoc]
  funext i
  unfold unpackFP packedUnionMask unionMask
  have hw : i.val / 64 < W := Nat.div_lt_of_lt_mul i.isLt
  have hb : i.val % 64 < 64 := Nat.mod_lt i.val (by omega)
  rw [hfold (List.finRange K) ⟨i.val / 64, hw⟩ 0#64 (i.val % 64) hb]
  simp

/-- Headline Theorem: Empty references (`|r| = 0`) never match any active threshold
    (`strict = false` with `0 < p`, or `strict = true`). -/
theorem empty_ref_never_matches_active {M : Nat} {strict : Bool} {p q : Nat}
    (hactive : strict = true ∨ 0 < p) (A r : BitSet M) (hr : popcount r = 0) :
    ¬ tanimotoMatches strict A r p q := by
  intro hm
  cases strict
  · have hp : 0 < p := hactive.resolve_left (by decide)
    simp only [tanimotoMatches, Bool.false_eq_true, ↓reduceIte] at hm
    have ⟨_, hpos⟩ := tanimotoGe_pos_requires_both_nonempty hp hm
    omega
  · simp only [tanimotoMatches, ↓reduceIte] at hm
    have ⟨_, hpos⟩ := tanimotoGt_requires_both_nonempty hm
    omega

/-- Corollary: If `E_active = ∅` (all references in `E` are empty), no candidate matches. -/
theorem empty_active_set_never_matches {M K : Nat} {strict : Bool} {p q : Nat}
    (hactive : strict = true ∨ 0 < p) (A : BitSet M) (E : Fin K → BitSet M)
    (hnone : ∀ j : Fin K, popcount (E j) = 0) :
    ∀ j : Fin K, ¬ tanimotoMatches strict A (E j) p q :=
  fun j => empty_ref_never_matches_active hactive A (E j) (hnone j)

/-- Headline Theorem: Union-Mask Miss Lower Bound.
    For ANY `A_k ⊆ A_R` and EVERY reference `E j`, bits set in `A_k` outside `U_E` are
    permanently missing from `E j`: `|A_R \ E j| ≥ |A_k \ U_E|`. -/
theorem unionMask_miss_lower_bound {M K : Nat}
    (E : Fin K → BitSet M) (A_k A_R : BitSet M) (hsub : bitsetSub A_k A_R) (j : Fin K) :
    diffCount A_k (unionMask E) ≤ diffCount A_R (E j) :=
  Nat.le_trans
    (bitsetSub_diff_anti_right (ref_sub_unionMask E j))
    (bitsetSub_diff_mono_left hsub)

/-- Headline Theorem: Union-Mask Intersection Upper Bound.
    For ANY `A_k ⊆ A_R` with `|A_R \ A_k| ≤ Δ`, and ANY active reference `E j` with `|E j| ≤ b_max`:
    `|A_R ∩ E j| ≤ min(b_max, |A_k ∩ U_E| + Δ)`. -/
theorem unionMask_inter_upper_bound {M K : Nat}
    (E : Fin K → BitSet M) (b_max : Nat)
    (A_k A_R : BitSet M) {Δ : Nat} (hΔ : diffCount A_R A_k ≤ Δ)
    (j : Fin K) (hj_le : popcount (E j) ≤ b_max) :
    interCount A_R (E j) ≤ min b_max (interCount A_k (unionMask E) + Δ) := by
  apply Nat.le_min.mpr
  constructor
  · exact Nat.le_trans (interCount_le_right A_R (E j)) hj_le
  · have h1 := interCount_le_add_diff A_k A_R (E j)
    have h2 := bitsetSub_inter_le_right (A := A_k) (ref_sub_unionMask E j)
    omega

/-- Core Miss-Overlap Tanimoto Necessity Lemma (division-free integer form):
    - Non-strict (`0 < p ≤ q`): `T(A, B) ≥ p/q → 0 < |A ∩ B| ∧ p * |A \ B| ≤ (q - p) * |A ∩ B|`.
    - Strict (`0 ≤ p < q`): `T(A, B) > p/q → 0 < |A ∩ B| ∧ p * |A \ B| < (q - p) * |A ∩ B|`. -/
private theorem tanimotoMatches_miss_overlap_necessary {M : Nat}
    (strict : Bool) {p q : Nat} (_hq : 0 < q)
    (hpq : if strict then p < q else 0 < p ∧ p ≤ q)
    {A B : BitSet M} (hm : tanimotoMatches strict A B p q) :
    0 < interCount A B ∧
    (if strict then p * diffCount A B < (q - p) * interCount A B
     else p * diffCount A B ≤ (q - p) * interCount A B) := by
  cases strict
  · simp only [Bool.false_eq_true, ↓reduceIte] at hpq ⊢
    simp only [tanimotoMatches, Bool.false_eq_true, ↓reduceIte] at hm
    rcases hpq with ⟨hp, hle⟩
    have ⟨hA, _⟩ := tanimotoGe_pos_requires_both_nonempty hp hm
    have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
    have hne : unionCount A B ≠ 0 := by omega
    unfold tanimotoGe tanimotoNum tanimotoDen at hm
    simp only [hne, ↓reduceIte] at hm
    have hpos_c : 0 < interCount A B := by
      have hposL : 0 < p * unionCount A B := Nat.mul_pos hp hU
      by_cases hc0 : interCount A B = 0
      · rw [hc0, Nat.mul_zero] at hm; omega
      · omega
    have hsub := inter_add_diff_le_union A B
    have h1 : p * (interCount A B + diffCount A B) ≤ p * unionCount A B :=
      Nat.mul_le_mul_left p hsub
    have h2 : p * (interCount A B + diffCount A B) = p * interCount A B + p * diffCount A B :=
      Nat.mul_add p _ _
    have h3 : q * interCount A B = p * interCount A B + (q - p) * interCount A B := by
      rw [← Nat.add_mul, Nat.add_sub_of_le hle]
    exact ⟨hpos_c, by omega⟩
  · simp only [↓reduceIte] at hpq ⊢
    simp only [tanimotoMatches, ↓reduceIte] at hm
    have ⟨hA, _⟩ := tanimotoGt_requires_both_nonempty hm
    have hU : 0 < unionCount A B := (unionCount_pos_iff A B).mpr (Or.inl hA)
    have hne : unionCount A B ≠ 0 := by omega
    unfold tanimotoGt tanimotoNum tanimotoDen at hm
    simp only [hne, ↓reduceIte] at hm
    have hpos_c : 0 < interCount A B := by
      by_cases hc0 : interCount A B = 0
      · rw [hc0, Nat.mul_zero] at hm; omega
      · omega
    have hsub := inter_add_diff_le_union A B
    have h1 : p * (interCount A B + diffCount A B) ≤ p * unionCount A B :=
      Nat.mul_le_mul_left p hsub
    have h2 : p * (interCount A B + diffCount A B) = p * interCount A B + p * diffCount A B :=
      Nat.mul_add p _ _
    have h3 : q * interCount A B = p * interCount A B + (q - p) * interCount A B := by
      rw [← Nat.add_mul, Nat.add_sub_of_le (Nat.le_of_lt hpq)]
    exact ⟨hpos_c, by omega⟩

/-- Headline Theorem: Union-Mask Progressive Early-Abort Soundness (Zero False Negatives!).
    Let `c_max = min(b_max, |A_k ∩ U_E| + Δ)` and `miss_k = |A_k \ U_E|`.
    If `c_max = 0` OR `(q - p) * c_max < p * miss_k` (non-strict `≥`, `0 < p ≤ q`)
    OR `(q - p) * c_max ≤ p * miss_k` (strict `>`, `0 ≤ p < q`),
    then `A_R` is PROVABLY guaranteed to match NO molecule `E j` in the entire exclusion set `E`! -/
theorem unionMask_progressive_prune_sound {M K : Nat}
    (strict : Bool) {p q : Nat} (hq : 0 < q)
    (hpq : if strict then p < q else 0 < p ∧ p ≤ q)
    (E : Fin K → BitSet M) (b_max : Nat)
    (hbmax : ∀ j : Fin K, 0 < popcount (E j) → popcount (E j) ≤ b_max)
    (A_k A_R : BitSet M) (hsub : bitsetSub A_k A_R) {Δ : Nat} (hΔ : diffCount A_R A_k ≤ Δ)
    (hprune :
      let c_max := min b_max (interCount A_k (unionMask E) + Δ)
      let miss_k := diffCount A_k (unionMask E)
      c_max = 0 ∨
      (if strict then (q - p) * c_max ≤ p * miss_k
       else (q - p) * c_max < p * miss_k)) :
    ∀ j : Fin K, ¬ tanimotoMatches strict A_R (E j) p q := by
  intro j hm
  have hactive : strict = true ∨ 0 < p := by
    cases strict
    · exact Or.inr hpq.1
    · exact Or.inl rfl
  have hj_pos : 0 < popcount (E j) := by
    by_cases h0 : popcount (E j) = 0
    · exact False.elim (empty_ref_never_matches_active hactive A_R (E j) h0 hm)
    · omega
  have ⟨hc_pos, hnec⟩ := tanimotoMatches_miss_overlap_necessary strict hq hpq hm
  have hmiss := unionMask_miss_lower_bound E A_k A_R hsub j
  have hinter := unionMask_inter_upper_bound E b_max A_k A_R hΔ j (hbmax j hj_pos)
  dsimp only at hprune
  rcases hprune with hc0 | hineq
  · omega
  · have hm_p : p * diffCount A_k (unionMask E) ≤ p * diffCount A_R (E j) :=
      Nat.mul_le_mul_left p hmiss
    have hm_qp : (q - p) * interCount A_R (E j) ≤
                 (q - p) * min b_max (interCount A_k (unionMask E) + Δ) :=
      Nat.mul_le_mul_left (q - p) hinter
    cases strict <;> simp only [Bool.false_eq_true, ↓reduceIte] at hnec hineq <;> omega

/-- Direct Morgan Specialization of `unionMask_progressive_prune_sound`:
    plugs in `A_k = FP_k(G)`, `A_R = FP_R(G)`, and `Δ = (R - k) * n_alive_k` directly! -/
theorem morgan_unionMask_early_abort_sound {n m M K : Nat} (hM : 0 < M)
    (G : MorganGraph n m) {k R : Nat} (hle : k ≤ R)
    (alive : Fin n → Bool)
    (hcover :
      if k = 0 then
        ∀ v : Fin n, 0 < vertexDegree G.graph v → alive v = true
      else
        ∀ v : Fin n, isNovelBall G.graph k v = true →
          ∃ w : Fin n, alive w = true ∧ bondMask G.graph k w = bondMask G.graph k v)
    (strict : Bool) {p q : Nat} (hq : 0 < q)
    (hpq : if strict then p < q else 0 < p ∧ p ≤ q)
    (E : Fin K → BitSet M) (b_max : Nat)
    (hbmax : ∀ j : Fin K, 0 < popcount (E j) → popcount (E j) ≤ b_max)
    (hprune :
      let fp_k := morganBitSet hM G k
      let Δ := (R - k) * sumFin n (fun w => boolNat (alive w))
      let c_max := min b_max (interCount fp_k (unionMask E) + Δ)
      let miss_k := diffCount fp_k (unionMask E)
      c_max = 0 ∨
      (if strict then (q - p) * c_max ≤ p * miss_k
       else (q - p) * c_max < p * miss_k)) :
    ∀ j : Fin K, ¬ tanimotoMatches strict (morganBitSet hM G R) (E j) p q :=
  unionMask_progressive_prune_sound strict hq hpq E b_max hbmax
    (morganBitSet hM G k) (morganBitSet hM G R)
    (morgan_round_monotone hM G hle)
    (morgan_round_growth_bound hM G hle alive hcover)
    hprune

/-- Headline Theorem: Progressive Popcount-Window Early-Abort Soundness (Upper & Lower).
    Given `A_k ⊆ A_R`, `|A_R \ A_k| ≤ Δ`, and active reference popcount range `[b_min, b_max]`:
    1. Upper abort: `p_k` already exceeds `b_max` window (`q * b_max < p * p_k`, or `≤` strict).
    2. Lower abort: `p_k + Δ` cannot reach `b_min` window (`q * (p_k + Δ) < p * b_min`, or `≤` strict).
    Either condition provably guarantees `∀ j : Fin K, ¬ tanimotoMatches strict A_R (E j) p q`! -/
theorem popcount_progressive_prune_sound {M K : Nat}
    (strict : Bool) {p q : Nat} (_hq : 0 < q)
    (hpq : if strict then p < q else 0 < p ∧ p ≤ q)
    (E : Fin K → BitSet M) (b_min b_max : Nat)
    (hrange : ∀ j : Fin K, 0 < popcount (E j) → b_min ≤ popcount (E j) ∧ popcount (E j) ≤ b_max)
    (A_k A_R : BitSet M) (hsub : bitsetSub A_k A_R) {Δ : Nat} (hΔ : diffCount A_R A_k ≤ Δ)
    (hprune :
      let p_k := popcount A_k
      if strict then
        q * b_max ≤ p * p_k ∨ q * (p_k + Δ) ≤ p * b_min
      else
        q * b_max < p * p_k ∨ q * (p_k + Δ) < p * b_min) :
    ∀ j : Fin K, ¬ tanimotoMatches strict A_R (E j) p q := by
  intro j hm
  have hactive : strict = true ∨ 0 < p := by
    cases strict
    · exact Or.inr hpq.1
    · exact Or.inl rfl
  have hj_pos : 0 < popcount (E j) := by
    by_cases h0 : popcount (E j) = 0
    · exact False.elim (empty_ref_never_matches_active hactive A_R (E j) h0 hm)
    · omega
  have ⟨hlo, hhi⟩ := hrange j hj_pos
  have hpk_le : popcount A_k ≤ popcount A_R := bitsetSub_popcount_le hsub
  have hpR_le : popcount A_R ≤ popcount A_k + Δ := by
    have := bitsetSub_popcount_add_diff hsub; omega
  have hU : 0 < unionCount A_R (E j) := (unionCount_pos_iff A_R (E j)).mpr (Or.inr hj_pos)
  have hne : unionCount A_R (E j) ≠ 0 := by omega
  have hA_le_U := left_le_unionCount A_R (E j)
  have hB_le_U := right_le_unionCount A_R (E j)
  have hI_le_A := interCount_le_left A_R (E j)
  have hI_le_B := interCount_le_right A_R (E j)
  cases strict
  · simp only [Bool.false_eq_true, ↓reduceIte] at hpq hprune
    simp only [tanimotoMatches, Bool.false_eq_true, ↓reduceIte, tanimotoGe,
      tanimotoNum, tanimotoDen, hne] at hm
    rcases hprune with hup | hdn
    · have h1 : p * popcount A_k ≤ p * unionCount A_R (E j) :=
        Nat.mul_le_mul_left p (Nat.le_trans hpk_le hA_le_U)
      have h2 : q * interCount A_R (E j) ≤ q * b_max :=
        Nat.mul_le_mul_left q (Nat.le_trans hI_le_B hhi)
      omega
    · have h1 : p * b_min ≤ p * unionCount A_R (E j) :=
        Nat.mul_le_mul_left p (Nat.le_trans hlo hB_le_U)
      have h2 : q * interCount A_R (E j) ≤ q * (popcount A_k + Δ) :=
        Nat.mul_le_mul_left q (Nat.le_trans hI_le_A hpR_le)
      omega
  · simp only [↓reduceIte] at hpq hprune
    simp only [tanimotoMatches, ↓reduceIte, tanimotoGt,
      tanimotoNum, tanimotoDen, hne] at hm
    rcases hprune with hup | hdn
    · have h1 : p * popcount A_k ≤ p * unionCount A_R (E j) :=
        Nat.mul_le_mul_left p (Nat.le_trans hpk_le hA_le_U)
      have h2 : q * interCount A_R (E j) ≤ q * b_max :=
        Nat.mul_le_mul_left q (Nat.le_trans hI_le_B hhi)
      omega
    · have h1 : p * b_min ≤ p * unionCount A_R (E j) :=
        Nat.mul_le_mul_left p (Nat.le_trans hlo hB_le_U)
      have h2 : q * interCount A_R (E j) ≤ q * (popcount A_k + Δ) :=
        Nat.mul_le_mul_left q (Nat.le_trans hI_le_A hpR_le)
      omega

/-- Headline Theorem: Stage-1 Lexical Atom-Count Pre-Skip Soundness.
    For any molecular graph `G` with `n ≤ V_lex` atoms (where `V_lex` is the Stage-1 lexical
    SMILES atom count before `RemoveHs`/Kekulization/Aromaticity!), if `(R + 1) * V_lex` cannot
    reach the `b_min` popcount window (`q * ((R + 1) * V_lex) < p * b_min`, or `≤` strict),
    then `FP_R(G)` matches NO molecule in `E` — certifying skipping Stage 2–5 completely! -/
theorem atomCount_upper_bound_prune_sound {n m M K : Nat} (hM : 0 < M)
    (G : MorganGraph n m) (R : Nat) (V_lex : Nat) (hV : n ≤ V_lex)
    (strict : Bool) {p q : Nat} (hq : 0 < q)
    (hpq : if strict then p < q else 0 < p ∧ p ≤ q)
    (E : Fin K → BitSet M) (b_min : Nat)
    (hbmin : ∀ j : Fin K, 0 < popcount (E j) → b_min ≤ popcount (E j))
    (hprune :
      if strict then q * ((R + 1) * V_lex) ≤ p * b_min
      else q * ((R + 1) * V_lex) < p * b_min) :
    ∀ j : Fin K, ¬ tanimotoMatches strict (morganBitSet hM G R) (E j) p q := by
  have hpop_le : popcount (morganBitSet hM G R) ≤ (R + 1) * V_lex :=
    Nat.le_trans (morgan_popcount_le_radius_atoms hM G R).2 (Nat.mul_le_mul_left (R + 1) hV)
  -- Apply `popcount_progressive_prune_sound` with `A_k = emptyBitSet M` and `Δ = (R + 1) * V_lex`!
  have hsub_empty : bitsetSub (emptyBitSet M) (morganBitSet hM G R) := by
    intro i hi; simp [emptyBitSet] at hi
  have hdiff_empty : diffCount (morganBitSet hM G R) (emptyBitSet M) ≤ (R + 1) * V_lex := by
    have hsplit := bitsetSub_popcount_add_diff hsub_empty
    rw [popcount_empty, Nat.zero_add] at hsplit
    omega
  have hrange : ∀ j : Fin K, 0 < popcount (E j) → b_min ≤ popcount (E j) ∧ popcount (E j) ≤ M :=
    fun j hj => ⟨hbmin j hj, popcount_le_len (E j)⟩
  apply popcount_progressive_prune_sound strict hq hpq E b_min M hrange
    (emptyBitSet M) (morganBitSet hM G R) hsub_empty hdiff_empty
  dsimp only
  rw [popcount_empty, Nat.zero_add]
  cases strict <;> simp only [Bool.false_eq_true, ↓reduceIte] at hprune ⊢ <;> exact Or.inr hprune

/-! ## 4. Inverted-Direction Shared-Bitset & Multi-Shard Library Exclusion Exactness -/

/-- One inverted-direction query pass over a shared `excluded : BitSet N`,
    SKIPPING any molecule `i` already marked `excluded i = true` in O(1) without calling `pred i`! -/
def updateExcludedWithSkip {N : Nat} (excluded : BitSet N) (pred : Fin N → Bool) : BitSet N :=
  fun i => if excluded i then true else pred i

/-- Fold over an arbitrary query schedule `order : List (Fin K)` carrying a shared `excluded`
    bitset and skipping already-excluded library molecules before invoking `verify j i`. -/
def sharedExcludedFold {N K : Nat} (verify : Fin K → Fin N → Bool)
    (order : List (Fin K)) (init : BitSet N) : BitSet N :=
  order.foldl (fun excl j => updateExcludedWithSkip excl (verify j)) init

private theorem sharedExcludedFold_eq_true_iff {N K : Nat} (verify : Fin K → Fin N → Bool)
    (order : List (Fin K)) (init : BitSet N) (i : Fin N) :
    sharedExcludedFold verify order init i = true ↔
    init i = true ∨ ∃ j ∈ order, verify j i = true := by
  unfold sharedExcludedFold
  induction order generalizing init with
  | nil => simp
  | cons q qs ih =>
    simp only [List.foldl_cons]
    rw [ih (updateExcludedWithSkip init (verify q))]
    unfold updateExcludedWithSkip
    constructor
    · rintro (hstep | ⟨j, hj, hv⟩)
      · cases hinit : init i
        · simp only [hinit, Bool.false_eq_true, ↓reduceIte] at hstep
          exact Or.inr ⟨q, List.mem_cons_self, hstep⟩
        · exact Or.inl rfl
      · exact Or.inr ⟨j, List.mem_cons_of_mem q hj, hv⟩
    · rintro (hinit | ⟨j, hj, hv⟩)
      · left; simp [hinit]
      · rcases List.mem_cons.mp hj with rfl | hqs
        · left; cases hinit : init i <;> simp [hv]
        · exact Or.inr ⟨j, hqs, hv⟩

/-- Headline Theorem: Exact Inverted-Direction Shared-Bitset Skip Equivalence.
    Querying a library `L` against exclusion set `E` in ANY covering order `order`, skipping
    every molecule `i` already marked `excluded[i] = true` in O(1) before verifying against `E j`,
    computes the exact final bitset `excluded[i] = true ↔ ∃ j, tanimotoMatches(L_i, E_j, p, q, strict)`. -/
theorem shared_excluded_skip_exact {M N K : Nat}
    (strict : Bool) (L : Fin N → BitSet M) (E : Fin K → BitSet M) (p q : Nat)
    (order : List (Fin K)) (hcover : ∀ j : Fin K, j ∈ order)
    (verify : Fin K → Fin N → Bool)
    (hverify : ∀ j i, verify j i = true ↔ tanimotoMatches strict (L i) (E j) p q)
    (i : Fin N) :
    sharedExcludedFold verify order (emptyBitSet N) i = true ↔
    hasNeighborMatch strict (L i) E p q := by
  rw [sharedExcludedFold_eq_true_iff]
  unfold emptyBitSet hasNeighborMatch
  simp only [Bool.false_eq_true, false_or]
  constructor
  · rintro ⟨j, _, hv⟩; exact ⟨j, (hverify j i).mp hv⟩
  · rintro ⟨j, hm⟩; exact ⟨j, hcover j, (hverify j i).mpr hm⟩

/-- Packed 1-bit-per-molecule `BitVec 64` shared exclusion update
    (matches Rust `if (excluded[i >> 6] >> (i & 63)) & 1 != 0 { continue; } else if verify { excluded[i >> 6] |= 1 << (i & 63); }`). -/
def updatePackedExcludedWithSkip {W : Nat} (excl : PackedFP W)
    (pred : Fin (64 * W) → Bool) : PackedFP W :=
  (List.finRange (64 * W)).foldl
    (fun acc i =>
      if unpackFP acc i then acc
      else if pred i then setBitPacked acc i
      else acc)
    excl

private theorem unpackFP_foldl_skipSet {W : Nat} (pred : Fin (64 * W) → Bool)
    (xs : List (Fin (64 * W))) (init : PackedFP W) (i : Fin (64 * W)) :
    unpackFP (xs.foldl (fun acc x =>
      if unpackFP acc x then acc
      else if pred x then setBitPacked acc x
      else acc) init) i =
    (unpackFP init i || (decide (i ∈ xs) && pred i)) := by
  induction xs generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons]
    cases hax : unpackFP init x
    · simp only [Bool.false_eq_true, ↓reduceIte]
      cases hpx : pred x
      · simp only [Bool.false_eq_true, ↓reduceIte]
        rw [ih init]
        by_cases hix : i = x
        · subst hix; simp [hpx]
        · simp [hix]
      · simp only [↓reduceIte]
        rw [ih (setBitPacked init x), unpackFP_setBitPacked init x i]
        by_cases hix : i = x
        · subst hix; simp [hpx]
        · have hne : x ≠ i := fun h => hix h.symm
          simp [hix, hne]
    · simp only [↓reduceIte]
      rw [ih init]
      by_cases hix : i = x
      · subst hix; simp [hax]
      · simp [hix]

/-- Headline Theorem: Exactness of Packed `u64` 1-Bit-Per-Molecule Shared Exclusion Bitset. -/
theorem packed_shared_excluded_exact {M W K : Nat}
    (strict : Bool) (L : Fin (64 * W) → BitSet M) (E : Fin K → BitSet M) (p q : Nat)
    (order : List (Fin K)) (hcover : ∀ j : Fin K, j ∈ order)
    (verify : Fin K → Fin (64 * W) → Bool)
    (hverify : ∀ j i, verify j i = true ↔ tanimotoMatches strict (L i) (E j) p q)
    (i : Fin (64 * W)) :
    unpackFP (order.foldl (fun excl j => updatePackedExcludedWithSkip excl (verify j)) (fun _ => 0#64)) i = true ↔
    hasNeighborMatch strict (L i) E p q := by
  have hgen : ∀ (qs : List (Fin K)) (init : PackedFP W),
      unpackFP (qs.foldl (fun excl j => updatePackedExcludedWithSkip excl (verify j)) init) i =
      sharedExcludedFold verify qs (unpackFP init) i := by
    intro qs
    induction qs with
    | nil => intro init; rfl
    | cons q qs ih =>
      intro init
      simp only [List.foldl_cons, sharedExcludedFold]
      have hstep : unpackFP (updatePackedExcludedWithSkip init (verify q)) =
                   updateExcludedWithSkip (unpackFP init) (verify q) := by
        funext x
        unfold updatePackedExcludedWithSkip updateExcludedWithSkip
        rw [unpackFP_foldl_skipSet (verify q) (List.finRange (64 * W)) init x]
        simp only [List.mem_finRange, decide_true, Bool.true_and]
        cases unpackFP init x <;> simp
      change unpackFP (qs.foldl _ (updatePackedExcludedWithSkip init (verify q))) i =
             sharedExcludedFold verify qs (updateExcludedWithSkip (unpackFP init) (verify q)) i
      rw [ih (updatePackedExcludedWithSkip init (verify q)), hstep]
  have hzero : unpackFP (fun _ : Fin W => 0#64) = emptyBitSet (64 * W) := by
    funext x; unfold unpackFP emptyBitSet; simp
  rw [hgen order (fun _ => 0#64), hzero]
  exact shared_excluded_skip_exact strict L E p q order hcover verify hverify i

/-- Partition of a global library of `N` molecules across `S` shards of sizes `shardSize s`,
    covering both fixed-size and arbitrary variable-size contiguous shards. -/
structure ShardPartition (N S : Nat) where
  shardSize : Fin S → Nat
  shardOf : Fin N → Fin S
  localOf : (i : Fin N) → Fin (shardSize (shardOf i))
  globalOf : (s : Fin S) → Fin (shardSize s) → Fin N
  left_inv : ∀ i : Fin N, globalOf (shardOf i) (localOf i) = i

/-- Headline Theorem: Exact Multi-Shard Library Exclusion Equivalence.
    Partitioning a global library `L` across `S` shards `L_s`, running ANY exact per-shard
    exclusion engine independently on each shard `s` (`shardExcl s`), and reading back the global
    keep/exclude mask yields the EXACT SAME exclusion and keep predicates as unsharded filtering! -/
theorem sharded_library_filter_exact {M N S K : Nat}
    (P : ShardPartition N S)
    (strict : Bool) (L : Fin N → BitSet M) (E : Fin K → BitSet M) (p q : Nat)
    (shardExcl : (s : Fin S) → BitSet (P.shardSize s))
    (hshard : ∀ (s : Fin S) (l : Fin (P.shardSize s)),
      shardExcl s l = true ↔ hasNeighborMatch strict (L (P.globalOf s l)) E p q)
    (i : Fin N) :
    let globalExcl := shardExcl (P.shardOf i) (P.localOf i)
    (globalExcl = true ↔ hasNeighborMatch strict (L i) E p q) ∧
    (globalExcl = false ↔ isKeptCandidate strict (L i) E p q) := by
  intro globalExcl
  have hex : globalExcl = true ↔ hasNeighborMatch strict (L i) E p q := by
    dsimp only [globalExcl]
    rw [hshard (P.shardOf i) (P.localOf i), P.left_inv i]
  refine ⟨hex, ?_⟩
  rw [← Bool.not_eq_true]
  constructor
  · intro hfalse
    have hnot : ¬ hasNeighborMatch strict (L i) E p q := fun hm => hfalse (hex.mpr hm)
    apply Classical.byContradiction
    intro hnot_kept
    exact hnot ((exists_neighbor_above_iff strict (L i) E p q).mp hnot_kept)
  · intro hkept htrue
    exact (exists_neighbor_above_iff strict (L i) E p q).mpr (hex.mp htrue) hkept

/-- Exact ordered stream preservation for chunked / contiguous multi-shard filtering:
    splitting an arbitrary list of library entries into contiguous chunks `chunks : List (List α)`
    whose concatenation is `L_all` (`chunks.flatten = L_all`), filtering each chunk independently
    with exact keep predicate `keep`, and concatenating outputs preserves the EXACT global
    filtered stream and exact element order (certifying Mode 1 chunked streaming & Mode 2 shards!). -/
theorem contiguous_shards_order_exact {α : Type} (keep : α → Bool)
    (chunks : List (List α)) :
    (chunks.map (fun chunk => chunk.filter keep)).flatten =
    chunks.flatten.filter keep := by
  induction chunks with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.map_cons, List.flatten_cons, List.filter_append, ih]

end ApproxMces
