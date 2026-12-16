/-
  ApproxMces/MorganFingerprint.lean

  Formal verification of RDKit-exact Morgan / ECFP circular fingerprint generation
  and its algorithmic innovations for zero-allocation native Rust execution:

  1. Exact 32-bit `boost::hash_combine` (`BitVec 32` unsigned wrapping arithmetic),
     RDKit `GetConnectivityInvariants` initial atom hashing, canonical lexicographic
     neighbor-multiset sorting, and radius-`r` circular hash refinement.
  2. Exact `BitVec` bond-mask union (`bondMask_union_exact`, `bondMaskW_exact`),
     certifying zero-allocation `u64` (`E ≤ 64`) and `u128` (`E ≤ 128`) bitmask
     neighborhoods in place of RDKit's heap-allocated sorted `std::vector` merges.
  3. Exact monotonicity, dead-atom saturation, and collision propagation
     (`bondBall_monotone`, `deadAtom_stationary_exact`, `isolated_atom_exact`,
     `bondMask_collision_propagates`), certifying early `deadAtoms` pruning and
     O(1) isolated-atom skips as sound and complete.
  4. Complete graph-isomorphism and adjacency-order invariance
     (`sortedHash_perm_invariant`, `any_sort_hash_eq`, `rdkitInitInv_iso_invariant`,
     `morgan_iso_invariant`, `tanimoto_morgan_iso_invariant`), proving that ANY atom
     relabeling or adjacency reordering (e.g. non-canonical SMILES) yields identical
     radius-`r` invariants, folded `BitSet M`, and pairwise Tanimoto similarity.
  5. Direct-to-packed `BitVec 64` emission, power-of-2 mask folding, and fused
     frequency-permuted / `fold128` emission (`morgan_direct_pack_exact`,
     `morgan_perm_fusion_exact`, `morgan_fold_pow2_mask_exact`), certifying direct
     `packed[bit >> 6] |= 1 << (bit & 63)` emission and zero-copy `TanimotoIndex`
     query fusion.
-/

import ApproxMces.TanimotoBulk
import ApproxMces.MorganRing

namespace ApproxMces

/-! ## 1. Exact 32-Bit RDKit `boost::hash_combine` & Connectivity Invariants -/

/-- Exact RDKit 32-bit `boost::hash_combine(uint32_t& seed, uint32_t v)`:
    `seed ^ (v + 0x9e3779b9 + (seed << 6) + (seed >> 2))` in wrapping `BitVec 32` arithmetic. -/
@[inline] def hashCombine32 (seed v : BitVec 32) : BitVec 32 :=
  seed ^^^ (v + 0x9e3779b9#32 + (seed <<< 6) + (seed >>> 2))

/-- Exact RDKit 32-bit `boost::hash_value(std::pair<uint32_t, uint32_t>)`:
    `hashCombine32 (hashCombine32 0#32 a) b`. -/
@[inline] def hashPair32 (a b : BitVec 32) : BitVec 32 :=
  hashCombine32 (hashCombine32 0#32 a) b

/-- Exact RDKit `GetConnectivityInvariants(includeRingMembership := true)` 32-bit atom invariant:
    combines `(atomicNum, totalDegree, totalNumHs, formalCharge, deltaMass)` in exact order,
    and combines `1#32` if and only if `isInRing = true` (omitted when `isInRing = false`). -/
def rdkitInitInv (atomicNum totalDegree totalNumHs formalCharge deltaMass : BitVec 32)
    (isInRing : Bool) : BitVec 32 :=
  let s0 := hashCombine32 0#32 atomicNum
  let s1 := hashCombine32 s0 totalDegree
  let s2 := hashCombine32 s1 totalNumHs
  let s3 := hashCombine32 s2 formalCharge
  let s4 := hashCombine32 s3 deltaMass
  if isInRing then hashCombine32 s4 1#32 else s4

/-- Standard RDKit bond-type integer codes (`int(bond.GetBondType())`). -/
def rdkitBondSingle    : BitVec 32 := 1#32
def rdkitBondDouble    : BitVec 32 := 2#32
def rdkitBondTriple    : BitVec 32 := 3#32
def rdkitBondQuadruple : BitVec 32 := 4#32
def rdkitBondAromatic  : BitVec 32 := 12#32
def rdkitBondDativeOne : BitVec 32 := 16#32
def rdkitBondDative    : BitVec 32 := 17#32

/-! ## 2. Canonical Neighbor-Multiset Sorting & Permutation Invariance -/

/-- A neighbor entry `(bondType, neighborInvariant)` hashed during a Morgan circular update. -/
abbrev NbrEntry := BitVec 32 × BitVec 32

/-- Unsigned lexicographic total order on `NbrEntry` (matching RDKit's `std::pair<uint32_t, uint32_t>` sort). -/
def nbrLe (a b : NbrEntry) : Bool :=
  (a.1.toNat < b.1.toNat) || (a.1 == b.1 && a.2.toNat ≤ b.2.toNat)

theorem nbrLe_refl (a : NbrEntry) : nbrLe a a = true := by
  unfold nbrLe
  simp

theorem nbrLe_total (a b : NbrEntry) : nbrLe a b = true ∨ nbrLe b a = true := by
  unfold nbrLe
  by_cases h1 : a.1.toNat < b.1.toNat
  · exact Or.inl (by simp [h1])
  · by_cases h2 : b.1.toNat < a.1.toNat
    · exact Or.inr (by simp [h2])
    · have heq1 : a.1 = b.1 := BitVec.eq_of_toNat_eq (by omega)
      by_cases h3 : a.2.toNat ≤ b.2.toNat
      · exact Or.inl (by simp [heq1, h3])
      · have h4 : b.2.toNat ≤ a.2.toNat := by omega
        exact Or.inr (by simp [heq1, h4])

theorem nbrLe_antisymm {a b : NbrEntry}
    (hab : nbrLe a b = true) (hba : nbrLe b a = true) : a = b := by
  unfold nbrLe at hab hba
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hab hba
  rcases a with ⟨a1, a2⟩
  rcases b with ⟨b1, b2⟩
  simp only at hab hba
  rcases hab with hlt1 | ⟨heq1, hle2⟩
  · rcases hba with hlt2 | ⟨heq2, _⟩
    · omega
    · subst heq2; omega
  · subst heq1
    rcases hba with hlt2 | ⟨_, hle2'⟩
    · omega
    · have h2 : a2 = b2 := BitVec.eq_of_toNat_eq (by omega)
      subst h2; rfl

theorem nbrLe_trans {a b c : NbrEntry}
    (hab : nbrLe a b = true) (hbc : nbrLe b c = true) : nbrLe a c = true := by
  unfold nbrLe at *
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at *
  rcases hab with h1 | ⟨e1, h2⟩
  · rcases hbc with h3 | ⟨e3, _⟩
    · exact Or.inl (Nat.lt_trans h1 h3)
    · rw [← e3]; exact Or.inl h1
  · rw [e1]
    rcases hbc with h3 | ⟨e3, h4⟩
    · exact Or.inl h3
    · exact Or.inr ⟨e3, Nat.le_trans h2 h4⟩

/-- Predicate stating that a list of `NbrEntry` is sorted non-decreasingly under `nbrLe`. -/
inductive IsSortedNbrs : List NbrEntry → Prop where
  | nil : IsSortedNbrs []
  | cons {x : NbrEntry} {xs : List NbrEntry} :
      (∀ y ∈ xs, nbrLe x y = true) → IsSortedNbrs xs → IsSortedNbrs (x :: xs)

/-- Canonical insertion into a sorted `NbrEntry` list. -/
def insertNbr (x : NbrEntry) : List NbrEntry → List NbrEntry
  | [] => [x]
  | y :: ys => if nbrLe x y then x :: y :: ys else y :: insertNbr x ys

/-- Canonical sorting of an arbitrary neighbor-entry multiset. -/
def sortNbrs : List NbrEntry → List NbrEntry
  | [] => []
  | x :: xs => insertNbr x (sortNbrs xs)

theorem insertNbr_perm (x : NbrEntry) (xs : List NbrEntry) :
    List.Perm (insertNbr x xs) (x :: xs) := by
  induction xs with
  | nil => exact List.Perm.refl [x]
  | cons y ys ih =>
    unfold insertNbr
    split
    · exact List.Perm.refl _
    · exact (List.Perm.cons y ih).trans (List.Perm.swap x y ys)

theorem sortNbrs_perm (xs : List NbrEntry) : List.Perm (sortNbrs xs) xs := by
  induction xs with
  | nil => exact List.Perm.refl []
  | cons x xs ih =>
    unfold sortNbrs
    exact (insertNbr_perm x (sortNbrs xs)).trans (List.Perm.cons x ih)

private theorem insertNbr_sorted {x : NbrEntry} {xs : List NbrEntry}
    (hs : IsSortedNbrs xs) : IsSortedNbrs (insertNbr x xs) := by
  induction hs with
  | nil =>
    exact IsSortedNbrs.cons (by simp) IsSortedNbrs.nil
  | @cons y ys hy hys ih =>
    unfold insertNbr
    by_cases hxy : nbrLe x y = true
    · simp only [hxy, ↓reduceIte]
      refine IsSortedNbrs.cons ?_ (IsSortedNbrs.cons hy hys)
      intro z hz
      rcases List.mem_cons.mp hz with rfl | hz'
      · exact hxy
      · exact nbrLe_trans hxy (hy z hz')
    · simp only [hxy]
      have hyx : nbrLe y x = true := by
        rcases nbrLe_total x y with h | h
        · exact False.elim (hxy h)
        · exact h
      simp only [Bool.false_eq_true, ↓reduceIte]
      refine IsSortedNbrs.cons ?_ ih
      intro z hz
      have hmem : z ∈ x :: ys := (insertNbr_perm x ys).subset hz
      rcases List.mem_cons.mp hmem with rfl | hz'
      · exact hyx
      · exact hy z hz'

theorem sortNbrs_sorted (xs : List NbrEntry) : IsSortedNbrs (sortNbrs xs) := by
  induction xs with
  | nil => exact IsSortedNbrs.nil
  | cons x xs ih => exact insertNbr_sorted ih

/-- Any two sorted permutations of `NbrEntry` are strictly equal lists. -/
theorem sorted_perm_eq : ∀ {l₁ l₂ : List NbrEntry},
    IsSortedNbrs l₁ → IsSortedNbrs l₂ → List.Perm l₁ l₂ → l₁ = l₂ := by
  intro l₁
  induction l₁ with
  | nil =>
    intro l₂ _ _ hperm
    exact (List.perm_nil.mp hperm.symm).symm
  | cons a as ih =>
    intro l₂ hs₁ hs₂ hperm
    cases l₂ with
    | nil =>
      exact False.elim (List.cons_ne_nil a as (List.perm_nil.mp hperm))
    | cons b bs =>
      cases hs₁ with
      | cons ha has =>
        cases hs₂ with
        | cons hb hbs =>
          have hab : nbrLe a b = true := by
            have hmem : b ∈ a :: as := hperm.symm.subset List.mem_cons_self
            rcases List.mem_cons.mp hmem with hba_eq | hmem'
            · rw [hba_eq]; exact nbrLe_refl a
            · exact ha b hmem'
          have hba : nbrLe b a = true := by
            have hmem : a ∈ b :: bs := hperm.subset List.mem_cons_self
            rcases List.mem_cons.mp hmem with hab_eq | hmem'
            · rw [hab_eq]; exact nbrLe_refl b
            · exact hb a hmem'
          have heq : a = b := nbrLe_antisymm hab hba
          subst heq
          have htail : List.Perm as bs := (List.perm_cons a).mp hperm
          exact congrArg (a :: ·) (ih has hbs htail)

theorem sortNbrs_eq_of_perm {l₁ l₂ : List NbrEntry} (hperm : List.Perm l₁ l₂) :
    sortNbrs l₁ = sortNbrs l₂ :=
  sorted_perm_eq (sortNbrs_sorted l₁) (sortNbrs_sorted l₂)
    ((sortNbrs_perm l₁).trans (hperm.trans (sortNbrs_perm l₂).symm))

/-- Exact RDKit Morgan circular round-update hash:
    starts with `seed = hashCombine32 layer centerInv` (0-based `layer`),
    sorts all `(bondType, neighborInv)` pairs ascending, and folds
    `hashCombine32 acc (hashPair32 bt nbrInv)`. -/
def morganRoundHash (layer centerInv : BitVec 32) (nbrs : List NbrEntry) : BitVec 32 :=
  (sortNbrs nbrs).foldl (fun acc p => hashCombine32 acc (hashPair32 p.1 p.2))
    (hashCombine32 layer centerInv)

/-- Headline Theorem: Exact Adjacency-Order / Neighbor-Permutation Invariance of Morgan Hashing.
    Permuting a vertex's incident neighbor list in ANY order produces the exact same 32-bit hash. -/
theorem sortedHash_perm_invariant (layer centerInv : BitVec 32)
    {l₁ l₂ : List NbrEntry} (hperm : List.Perm l₁ l₂) :
    morganRoundHash layer centerInv l₁ = morganRoundHash layer centerInv l₂ := by
  unfold morganRoundHash
  rw [sortNbrs_eq_of_perm hperm]

/-- Certifies ANY sorting implementation (such as Rust's branchless 2/3/4-element sorting
    networks in `backend="opt"`): any sorted permutation `sorted` of `nbrs` produces the
    bit-exact same `morganRoundHash` as canonical sorting. -/
theorem any_sort_hash_eq (layer centerInv : BitVec 32)
    {nbrs sorted : List NbrEntry}
    (hsorted : IsSortedNbrs sorted) (hperm : List.Perm sorted nbrs) :
    sorted.foldl (fun acc p => hashCombine32 acc (hashPair32 p.1 p.2))
      (hashCombine32 layer centerInv) =
    morganRoundHash layer centerInv nbrs := by
  unfold morganRoundHash
  have heq : sorted = sortNbrs nbrs :=
    sorted_perm_eq hsorted (sortNbrs_sorted nbrs) (hperm.trans (sortNbrs_perm nbrs).symm)
  rw [heq]

/-! ## 3. Labeled Molecular Graph, Bond-Neighborhoods & Exact `BitVec` Bond-Mask Union -/

/-- A labeled finite undirected molecular graph with `n` atoms (`Fin n`) and `m` typed bonds (`Fin m`),
    built directly on top of `SimpleGraph n m` from `MorganRing.lean`. -/
structure MorganGraph (n m : Nat) where
  graph : SimpleGraph n m
  initInv : Fin n → BitVec 32
  bondType : Fin m → BitVec 32

/-- Full labeled molecular graph isomorphism preserving graph incidence, initial atom invariants,
    and bond types (models arbitrary atom numbering, bond ordering, and bond orientation). -/
structure MorganGraphIso {n m : Nat} (G₁ G₂ : MorganGraph n m) where
  base : SimpleGraphIso G₁.graph G₂.graph
  map_initInv : ∀ v : Fin n, G₂.initInv (base.πV.toFun v) = G₁.initInv v
  map_bondType : ∀ e : Fin m, G₂.bondType (base.πE.toFun e) = G₁.bondType e

/-- Return the opposite endpoint of edge `e` from vertex `v`, if `e` is incident to `v`. -/
def otherEnd {n m : Nat} (G : SimpleGraph n m) (e : Fin m) (v : Fin n) : Option (Fin n) :=
  if G.ep1 e = v then some (G.ep2 e)
  else if G.ep2 e = v then some (G.ep1 e)
  else none

theorem otherEnd_eq_some_iff {n m : Nat} (G : SimpleGraph n m) (e : Fin m) (v u : Fin n) :
    otherEnd G e v = some u ↔ connects G e v u := by
  unfold otherEnd connects
  by_cases h1 : G.ep1 e = v
  · simp only [h1, ↓reduceIte, Option.some.injEq]
    constructor
    · intro h2; exact Or.inl ⟨trivial, h2⟩
    · rintro (⟨_, h2⟩ | ⟨h2, h3⟩)
      · exact h2
      · exact False.elim (G.no_self_loop e (h1.trans h3.symm))
  · by_cases h2 : G.ep2 e = v
    · simp only [h1, h2, ↓reduceIte, Option.some.injEq]
      constructor
      · intro h3; exact Or.inr ⟨h3, trivial⟩
      · rintro (⟨h3, _⟩ | ⟨h3, _⟩)
        · exact False.elim h3
        · exact h3
    · simp only [h1, h2, ↓reduceIte, reduceCtorEq, false_iff]
      rintro (⟨h3, _⟩ | ⟨_, h3⟩)
      · exact h3
      · exact h3

theorem otherEnd_eq_none_iff {n m : Nat} (G : SimpleGraph n m) (e : Fin m) (v : Fin n) :
    otherEnd G e v = none ↔ incident G v e = false := by
  unfold otherEnd incident
  by_cases h1 : G.ep1 e = v
  · simp [h1]
  · by_cases h2 : G.ep2 e = v
    · simp [h1, h2]
    · simp [h1, h2]

/-- Exact radius-`r` bond-neighborhood membership predicate `bondBall G r v e : Bool`.
    - `r = 0`: empty set `∅`.
    - `r + 1`: `bondBall G r v ∪ ⋃_{e'=(v,u)} ({e'} ∪ bondBall G r u)`. -/
def bondBall {n m : Nat} (G : SimpleGraph n m) : Nat → Fin n → Fin m → Bool
  | 0, _, _ => false
  | r + 1, v, e =>
    bondBall G r v e ||
    (List.finRange m).any (fun e' =>
      match otherEnd G e' v with
      | some u => decide (e' = e) || bondBall G r u e
      | none => false)

/-- Packed `BitVec m` bond-mask computed purely via bitwise-OR (`|||`) over incident bonds. -/
def bondMask {n m : Nat} (G : SimpleGraph n m) : Nat → Fin n → BitVec m
  | 0, _ => 0#m
  | r + 1, v =>
    (List.finRange m).foldl
      (fun acc e' =>
        match otherEnd G e' v with
        | some u => acc ||| (1#m <<< e'.val) ||| bondMask G r u
        | none => acc)
      (bondMask G r v)

/-- Fixed-width `W`-bit hardware bond-mask (e.g., `W = 64` for `u64`, `W = 128` for `u128`),
    directly modeling Rust's `new_mask |= (1u64 << bi) | atom_bonds[u]`. -/
def bondMaskW (W : Nat) {n m : Nat} (G : SimpleGraph n m) : Nat → Fin n → BitVec W
  | 0, _ => 0#W
  | r + 1, v =>
    (List.finRange m).foldl
      (fun acc e' =>
        match otherEnd G e' v with
        | some u => acc ||| (1#W <<< e'.val) ||| bondMaskW W G r u
        | none => acc)
      (bondMaskW W G r v)

/-- Bit extraction of a shifted singleton mask `(1#W <<< k)[i] = decide (i = k)` for `k, i < W`. -/
theorem one_shl_getElem {W : Nat} (k i : Nat) (hk : k < W) (hi : i < W) :
    (1#W <<< k)[i] = decide (i = k) := by
  rw [BitVec.getElem_shiftLeft]
  by_cases hlt : i < k
  · have hne : i ≠ k := by omega
    simp [hlt, hne]
  · have hge : ¬ (i < k) := hlt
    simp only [hge, decide_false, Bool.not_false, Bool.true_and]
    rw [BitVec.getElem_eq_testBit_toNat, BitVec.toNat_ofNat]
    have hpow : 1 < 2 ^ W := by
      have hpos : 1 ≤ W := by omega
      have h2 : 2 ^ 1 ≤ 2 ^ W := Nat.pow_le_pow_right (by omega) hpos
      omega
    rw [Nat.mod_eq_of_lt hpow]
    by_cases heq : i = k
    · subst heq; simp
    · have hpos_sub : 0 < i - k := by omega
      obtain ⟨d, hd⟩ : ∃ d, i - k = d + 1 := ⟨i - k - 1, by omega⟩
      rw [hd]
      simp [heq, Nat.testBit_succ]

private theorem foldl_bondStep_getElem {W n m : Nat} (G : SimpleGraph n m) (v : Fin n)
    (prev : Fin n → BitVec W) (xs : List (Fin m)) (init : BitVec W) (i : Nat) (hi : i < W) :
    (xs.foldl (fun acc e' =>
      match otherEnd G e' v with
      | some u => acc ||| (1#W <<< e'.val) ||| prev u
      | none => acc) init)[i] =
    (init[i] || xs.any (fun e' =>
      match otherEnd G e' v with
      | some u => (1#W <<< e'.val)[i] || (prev u)[i]
      | none => false)) := by
  induction xs generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.any_cons]
    rw [ih]
    cases otherEnd G x v with
    | none =>
      simp only [Bool.false_or]
    | some u =>
      simp only [BitVec.getElem_or, Bool.or_assoc]

/-- Headline Theorem: Exact `BitVec` Bond-Mask Union.
    Bitwise-OR accumulation over packed `BitVec m` bond masks computes the exact
    radius-`r` bond-neighborhood indicator `bondBall G r v e` for every atom `v` and bond `e`. -/
theorem bondMask_union_exact {n m : Nat} (G : SimpleGraph n m) (r : Nat) (v : Fin n) (e : Fin m) :
    (bondMask G r v)[e.val] = bondBall G r v e := by
  induction r generalizing v with
  | zero =>
    simp [bondMask, bondBall]
  | succ r ih =>
    unfold bondMask bondBall
    rw [foldl_bondStep_getElem G v (bondMask G r) (List.finRange m) (bondMask G r v) e.val e.isLt]
    rw [ih v]
    congr 1
    apply List.any_congr rfl
    intro e'
    cases otherEnd G e' v with
    | none => rfl
    | some u =>
      simp only
      rw [one_shl_getElem e'.val e.val e'.isLt e.isLt, ih u]
      have hdec : decide (e.val = e'.val) = decide (e' = e) := by
        by_cases h : e' = e
        · subst h; simp
        · have hv : e.val ≠ e'.val := fun hv => h (Fin.ext hv.symm)
          simp [h, hv]
      rw [hdec]

/-- Headline Theorem: Exact Fixed-Width Hardware `BitVec W` Bond-Mask Union (`W = 64` for `u64`,
    `W = 128` for `u128`): whenever `m ≤ W`, every bond bit `e < m` equals `bondBall G r v e`
    and every padding bit `m ≤ i < W` remains `false`. -/
theorem bondMaskW_exact (W : Nat) {n m : Nat} (hmW : m ≤ W) (G : SimpleGraph n m) (r : Nat) (v : Fin n) :
    (∀ e : Fin m, (bondMaskW W G r v)[e.val]'(Nat.lt_of_lt_of_le e.isLt hmW) = bondBall G r v e) ∧
    (∀ i : Nat, (hi : i < W) → m ≤ i → (bondMaskW W G r v)[i] = false) := by
  induction r generalizing v with
  | zero =>
    constructor
    · intro e; simp [bondMaskW, bondBall]
    · intro i hi _; simp [bondMaskW]
  | succ r ih =>
    constructor
    · intro e
      have heW : e.val < W := Nat.lt_of_lt_of_le e.isLt hmW
      unfold bondMaskW bondBall
      rw [foldl_bondStep_getElem G v (bondMaskW W G r) (List.finRange m) (bondMaskW W G r v) e.val heW]
      rw [(ih v).1 e]
      congr 1
      apply List.any_congr rfl
      intro e'
      cases otherEnd G e' v with
      | none => rfl
      | some u =>
        simp only
        have he'W : e'.val < W := Nat.lt_of_lt_of_le e'.isLt hmW
        rw [one_shl_getElem e'.val e.val he'W heW, (ih u).1 e]
        have hdec : decide (e.val = e'.val) = decide (e' = e) := by
          by_cases h : e' = e
          · subst h; simp
          · have hv : e.val ≠ e'.val := fun hv => h (Fin.ext hv.symm)
            simp [h, hv]
        rw [hdec]
    · intro i hi hmi
      unfold bondMaskW
      rw [foldl_bondStep_getElem G v (bondMaskW W G r) (List.finRange m) (bondMaskW W G r v) i hi]
      rw [(ih v).2 i hi hmi, Bool.false_or]
      rw [List.any_eq_false]
      intro e' _
      cases otherEnd G e' v with
      | none => simp
      | some u =>
        simp only
        have he'W : e'.val < W := Nat.lt_of_lt_of_le e'.isLt hmW
        rw [one_shl_getElem e'.val i he'W hi, (ih u).2 i hi hmi]
        have hne : i ≠ e'.val := by have := e'.isLt; omega
        simp [hne]

/-- Equality of packed `BitVec W` bond-masks (e.g. `u64` / `u128` `==` in Rust `seen_envs`)
    is bit-for-bit equivalent to equality of the mathematical `bondBall` sets. -/
theorem bondMaskW_eq_iff_bondBall_eq (W : Nat) {n m : Nat} (hmW : m ≤ W) (G : SimpleGraph n m)
    (r₁ r₂ : Nat) (v₁ v₂ : Fin n) :
    bondMaskW W G r₁ v₁ = bondMaskW W G r₂ v₂ ↔
    (∀ e : Fin m, bondBall G r₁ v₁ e = bondBall G r₂ v₂ e) := by
  constructor
  · intro heq e
    have h1 := (bondMaskW_exact W hmW G r₁ v₁).1 e
    have h2 := (bondMaskW_exact W hmW G r₂ v₂).1 e
    rw [← h1, ← h2, heq]
  · intro hall
    apply BitVec.eq_of_getElem_eq
    intro i hi
    by_cases him : i < m
    · rw [(bondMaskW_exact W hmW G r₁ v₁).1 ⟨i, him⟩, (bondMaskW_exact W hmW G r₂ v₂).1 ⟨i, him⟩]
      exact hall ⟨i, him⟩
    · have hge : m ≤ i := by omega
      rw [(bondMaskW_exact W hmW G r₁ v₁).2 i hi hge, (bondMaskW_exact W hmW G r₂ v₂).2 i hi hge]

/-- Explicit `u64` (`m ≤ 64`) and `u128` (`m ≤ 128`) corollaries certifying Rust's fast paths. -/
theorem bondMask_u64_exact {n m : Nat} (hm : m ≤ 64) (G : SimpleGraph n m) (r : Nat) (v : Fin n)
    (e : Fin m) :
    (bondMaskW 64 G r v)[e.val]'(Nat.lt_of_lt_of_le e.isLt hm) = bondBall G r v e :=
  (bondMaskW_exact 64 hm G r v).1 e

theorem bondMask_u128_exact {n m : Nat} (hm : m ≤ 128) (G : SimpleGraph n m) (r : Nat) (v : Fin n)
    (e : Fin m) :
    (bondMaskW 128 G r v)[e.val]'(Nat.lt_of_lt_of_le e.isLt hm) = bondBall G r v e :=
  (bondMaskW_exact 128 hm G r v).1 e

theorem bondMask_eq_iff_bondBall_eq {n m : Nat} (G : SimpleGraph n m)
    (r₁ r₂ : Nat) (v₁ v₂ : Fin n) :
    bondMask G r₁ v₁ = bondMask G r₂ v₂ ↔
    (∀ e : Fin m, bondBall G r₁ v₁ e = bondBall G r₂ v₂ e) := by
  constructor
  · intro heq e
    rw [← bondMask_union_exact G r₁ v₁ e, ← bondMask_union_exact G r₂ v₂ e, heq]
  · intro hall
    apply BitVec.eq_of_getElem_eq
    intro i hi
    rw [bondMask_union_exact G r₁ v₁ ⟨i, hi⟩, bondMask_union_exact G r₂ v₂ ⟨i, hi⟩]
    exact hall ⟨i, hi⟩

/-! ## 4. Graph-Distance Characterization, Monotonicity & Dead-Atom Saturation -/

/-- Exact `k`-edge walk reachability in `G` from `v` to `u`. -/
inductive ReachableIn {n m : Nat} (G : SimpleGraph n m) : Nat → Fin n → Fin n → Prop where
  | zero (v : Fin n) : ReachableIn G 0 v v
  | step {k : Nat} {v w u : Fin n} (e : Fin m) :
      connects G e v w → ReachableIn G k w u → ReachableIn G (k + 1) v u

private theorem reachableIn_snoc {n m : Nat} {G : SimpleGraph n m}
    {k : Nat} {v w u : Fin n} {e : Fin m}
    (hr : ReachableIn G k v w) (hc : connects G e w u) :
    ReachableIn G (k + 1) v u := by
  induction hr with
  | zero _ => exact ReachableIn.step e hc (ReachableIn.zero u)
  | step e' hc' _ ih => exact ReachableIn.step e' hc' (ih hc)

private theorem reachableIn_split_last {n m : Nat} {G : SimpleGraph n m}
    {k : Nat} {v u : Fin n} (hr : ReachableIn G (k + 1) v u) :
    ∃ (w : Fin n) (e : Fin m), ReachableIn G k v w ∧ connects G e w u := by
  induction k generalizing v with
  | zero =>
    cases hr with
    | step e hc hr0 =>
      cases hr0 with
      | zero _ => exact ⟨v, e, ReachableIn.zero v, hc⟩
  | succ k ih =>
    cases hr with
    | step e₁ hc₁ hr' =>
      obtain ⟨w, e₂, hw, hc₂⟩ := ih hr'
      exact ⟨w, e₂, ReachableIn.step e₁ hc₁ hw, hc₂⟩

/-- Exact graph-distance characterization of the radius-`r` bond ball:
    `bondBall G r v e = true` iff bond `e` is incident to some vertex reachable in `< r` hops from `v`. -/
theorem bondBall_iff_edgeDist {n m : Nat} (G : SimpleGraph n m) (r : Nat) (v : Fin n) (e : Fin m) :
    bondBall G r v e = true ↔
    ∃ k : Nat, k < r ∧ ∃ u : Fin n, ReachableIn G k v u ∧ incident G u e = true := by
  induction r generalizing v with
  | zero =>
    simp [bondBall]
  | succ r ih =>
    unfold bondBall
    simp only [Bool.or_eq_true, List.any_eq_true]
    constructor
    · rintro (hprev | ⟨e', _, hmatch⟩)
      · obtain ⟨k, hkr, u, hru, hinc⟩ := (ih v).mp hprev
        exact ⟨k, Nat.lt_succ_of_lt hkr, u, hru, hinc⟩
      · cases hoe : otherEnd G e' v with
        | none => simp [hoe] at hmatch
        | some u =>
          simp only [hoe, Bool.or_eq_true, decide_eq_true_eq] at hmatch
          have hconn : connects G e' v u := (otherEnd_eq_some_iff G e' v u).mp hoe
          rcases hmatch with rfl | hball
          · exact ⟨0, Nat.zero_lt_succ r, v, ReachableIn.zero v, incident_of_connects_left hconn⟩
          · obtain ⟨k, hkr, w, hrw, hinc⟩ := (ih u).mp hball
            exact ⟨k + 1, Nat.succ_lt_succ hkr, w, ReachableIn.step e' hconn hrw, hinc⟩
    · rintro ⟨k, hkr, u, hru, hinc⟩
      cases k with
      | zero =>
        cases hru with
        | zero _ =>
          right
          refine ⟨e, List.mem_finRange e, ?_⟩
          rw [incident_eq_true_iff] at hinc
          rcases hinc with h1 | h2
          · have hconn : connects G e v (G.ep2 e) := Or.inl ⟨h1, rfl⟩
            have hoe := (otherEnd_eq_some_iff G e v (G.ep2 e)).mpr hconn
            simp [hoe]
          · have hconn : connects G e v (G.ep1 e) := Or.inr ⟨rfl, h2⟩
            have hoe := (otherEnd_eq_some_iff G e v (G.ep1 e)).mpr hconn
            simp [hoe]
      | succ k' =>
        cases hru with
        | step e' hconn hrw =>
          right
          refine ⟨e', List.mem_finRange e', ?_⟩
          have hoe := (otherEnd_eq_some_iff G e' v _).mpr hconn
          simp only [hoe, Bool.or_eq_true]
          exact Or.inr ((ih _).mpr ⟨k', Nat.lt_of_succ_lt_succ hkr, u, hrw, hinc⟩)

/-- Headline Theorem: Exact Monotonicity of Circular Bond Neighborhoods.
    For `r₁ ≤ r₂`, every bond in the radius-`r₁` ball remains in the radius-`r₂` ball,
    and bitwise `(bondMask G r₁ v &&& bondMask G r₂ v) = bondMask G r₁ v`. -/
theorem bondBall_monotone {n m : Nat} (G : SimpleGraph n m) {r₁ r₂ : Nat} (hle : r₁ ≤ r₂)
    (v : Fin n) (e : Fin m) (h : bondBall G r₁ v e = true) :
    bondBall G r₂ v e = true := by
  obtain ⟨k, hkr, u, hru, hinc⟩ := (bondBall_iff_edgeDist G r₁ v e).mp h
  exact (bondBall_iff_edgeDist G r₂ v e).mpr ⟨k, Nat.lt_of_lt_of_le hkr hle, u, hru, hinc⟩

theorem bondMask_monotone_and {n m : Nat} (G : SimpleGraph n m) {r₁ r₂ : Nat} (hle : r₁ ≤ r₂)
    (v : Fin n) :
    (bondMask G r₁ v &&& bondMask G r₂ v) = bondMask G r₁ v := by
  apply BitVec.eq_of_getElem_eq
  intro i hi
  simp only [BitVec.getElem_and, bondMask_union_exact G r₁ v ⟨i, hi⟩, bondMask_union_exact G r₂ v ⟨i, hi⟩]
  cases h1 : bondBall G r₁ v ⟨i, hi⟩
  · simp
  · simp [bondBall_monotone G hle v ⟨i, hi⟩ h1]

/-- Two bonds share at least one endpoint vertex. -/
def sharesEndpoint {n m : Nat} (G : SimpleGraph n m) (e₁ e₂ : Fin m) : Prop :=
  ∃ u : Fin n, incident G u e₁ = true ∧ incident G u e₂ = true

/-- Key Structural Theorem: For every `r ≥ 1`, the `(r + 1)`-bond ball is a PURE FUNCTION of
    the `r`-bond ball alone: `B_{r+1}(v) = B_r(v) ∪ {e | ∃ e' ∈ B_r(v), sharesEndpoint e e'}`. -/
theorem bondBall_succ_determined_by_prev {n m : Nat} (G : SimpleGraph n m) {r : Nat} (hr : 1 ≤ r)
    (v : Fin n) (e : Fin m) :
    bondBall G (r + 1) v e = true ↔
    bondBall G r v e = true ∨
    ∃ e' : Fin m, bondBall G r v e' = true ∧ sharesEndpoint G e e' := by
  constructor
  · intro h
    obtain ⟨k, hkr, u, hru, hinc⟩ := (bondBall_iff_edgeDist G (r + 1) v e).mp h
    by_cases hlt : k < r
    · exact Or.inl ((bondBall_iff_edgeDist G r v e).mpr ⟨k, hlt, u, hru, hinc⟩)
    · have hk_eq : k = r := by omega
      obtain ⟨r', hr'⟩ : ∃ r', r = r' + 1 := ⟨r - 1, by omega⟩
      subst hr'
      rw [hk_eq] at hru
      obtain ⟨w, e', hrw, hconn⟩ := reachableIn_split_last hru
      right
      refine ⟨e', ?_, ⟨u, hinc, incident_of_connects_right hconn⟩⟩
      exact (bondBall_iff_edgeDist G (r' + 1) v e').mpr
        ⟨r', Nat.lt_succ_self r', w, hrw, incident_of_connects_left hconn⟩
  · rintro (hprev | ⟨e', hball', ⟨u, hince, hince'⟩⟩)
    · exact bondBall_monotone G (Nat.le_succ r) v e hprev
    · obtain ⟨k, hkr, w, hrw, hincw⟩ := (bondBall_iff_edgeDist G r v e').mp hball'
      by_cases huw : u = w
      · subst huw
        exact (bondBall_iff_edgeDist G (r + 1) v e).mpr ⟨k, Nat.lt_succ_of_lt hkr, u, hrw, hince⟩
      · have hconn : connects G e' w u := by
          rw [incident_eq_true_iff] at hincw hince'
          rcases hincw with hw1 | hw2 <;> rcases hince' with hu1 | hu2
          · exact False.elim (huw (hu1.symm.trans hw1))
          · exact Or.inl ⟨hw1, hu2⟩
          · exact Or.inr ⟨hu1, hw2⟩
          · exact False.elim (huw (hu2.symm.trans hw2))
        exact (bondBall_iff_edgeDist G (r + 1) v e).mpr
          ⟨k + 1, Nat.succ_lt_succ hkr, u, reachableIn_snoc hrw hconn, hince⟩

/-- Headline Theorem: Exact Isolated-Atom Stationary Theorem.
    Any degree-0 atom (`∀ e, incident G v e = false`, equivalently `vertexDegree G v = 0`)
    has `bondMask G r v = 0#m` for EVERY radius `r : Nat`, certifying O(1) dead-atom skip. -/
theorem isolated_atom_exact {n m : Nat} (G : SimpleGraph n m) (v : Fin n)
    (hiso : vertexDegree G v = 0) :
    ∀ r : Nat, bondMask G r v = 0#m := by
  have hno_inc : ∀ e : Fin m, incident G v e = false :=
    (sumFin_boolNat_eq_zero_iff (fun e => incident G v e)).mp hiso
  intro r
  apply BitVec.eq_of_getElem_eq
  intro i hi
  rw [bondMask_union_exact G r v ⟨i, hi⟩, BitVec.getElem_zero]
  cases hb : bondBall G r v ⟨i, hi⟩
  · rfl
  · obtain ⟨k, _, u, hru, hinc⟩ := (bondBall_iff_edgeDist G r v ⟨i, hi⟩).mp hb
    cases hru with
    | zero _ =>
      have := hno_inc ⟨i, hi⟩
      rw [hinc] at this; cases this
    | step e' hconn _ =>
      have hinc' := incident_of_connects_left hconn
      have := hno_inc e'
      rw [hinc'] at this; cases this

/-- Headline Theorem: Exact Cross-Atom Bond-Mask Collision Propagation.
    If two atoms `v, w` have identical bond masks at radii `r ≥ 1` and `s ≥ 1`
    (`bondMask G r v = bondMask G s w`), then their bond masks remain IDENTICAL at ALL
    higher radii `r + t` and `s + t` (`∀ t, bondMask G (r + t) v = bondMask G (s + t) w`)!
    Certifies RDKit's cross-atom `deadAtoms` pruning as sound and complete for bond-set dedup. -/
theorem bondMask_collision_propagates {n m : Nat} (G : SimpleGraph n m)
    {r s : Nat} (hr : 1 ≤ r) (hs : 1 ≤ s) (v w : Fin n)
    (heq : bondMask G r v = bondMask G s w) :
    ∀ t : Nat, bondMask G (r + t) v = bondMask G (s + t) w := by
  intro t
  induction t with
  | zero => exact heq
  | succ t ih =>
    rw [bondMask_eq_iff_bondBall_eq] at ih ⊢
    intro e
    apply Bool.eq_iff_iff.mpr
    have hrt : 1 ≤ r + t := by omega
    have hst : 1 ≤ s + t := by omega
    rw [show r + (t + 1) = (r + t) + 1 by omega, show s + (t + 1) = (s + t) + 1 by omega]
    rw [bondBall_succ_determined_by_prev G hrt v e, bondBall_succ_determined_by_prev G hst w e]
    simp only [ih]

/-- Headline Theorem: Exact Dead-Atom Saturation Theorem.
    For ANY radius `r : Nat` (both `r = 0` isolated atoms AND `r ≥ 1` saturated components!),
    once an atom's bond-mask stops growing (`bondMask G (r + 1) v = bondMask G r v`),
    ALL higher radii `k ≥ r` produce the IDENTICAL bond-mask (`bondMask G k v = bondMask G r v`),
    certifying early `deadAtoms` termination as both sound and complete! -/
theorem deadAtom_stationary_exact {n m : Nat} (G : SimpleGraph n m) (v : Fin n) (r : Nat)
    (hsat : bondMask G (r + 1) v = bondMask G r v) :
    ∀ k : Nat, r ≤ k → bondMask G k v = bondMask G r v := by
  cases r with
  | zero =>
    have hdeg0 : vertexDegree G v = 0 := by
      apply (sumFin_boolNat_eq_zero_iff (fun e => incident G v e)).mpr
      intro e
      cases hinc : incident G v e
      · rfl
      · have hb1 : bondBall G 1 v e = true :=
          (bondBall_iff_edgeDist G 1 v e).mpr ⟨0, Nat.zero_lt_one, v, ReachableIn.zero v, hinc⟩
        have hb0 : bondBall G 0 v e = false := rfl
        have hEq := (bondMask_eq_iff_bondBall_eq G 1 0 v v).mp hsat e
        rw [hb1, hb0] at hEq; cases hEq
    intro k _
    rw [isolated_atom_exact G v hdeg0 k, isolated_atom_exact G v hdeg0 0]
  | succ r' =>
    intro k hle
    obtain ⟨t, rfl⟩ : ∃ t, k = (r' + 1) + t := ⟨k - (r' + 1), by omega⟩
    induction t with
    | zero => rfl
    | succ t ih =>
      have hprop := bondMask_collision_propagates G (r := r' + 2) (s := r' + 1)
        (by omega) (by omega) v v hsat t
      have hidx : (r' + 1) + (t + 1) = (r' + 2) + t := by omega
      rw [hidx, hprop, ih (by omega)]

/-! ## 5. Circular Morgan Refinement, Canonical Emission & Graph-Isomorphism Invariance -/

/-- Incident `(bondType, neighborInvariant)` multiset entries for atom `v` in graph `G`. -/
def incidentNbrEntries {n m : Nat} (G : MorganGraph n m) (inv : Fin n → BitVec 32) (v : Fin n) :
    List NbrEntry :=
  (List.finRange m).filterMap (fun e =>
    match otherEnd G.graph e v with
    | some u => some (G.bondType e, inv u)
    | none => none)

/-- Exact radius-`r` circular Morgan atom invariant (`morganInv G r v : BitVec 32`).
    - `r = 0`: `G.initInv v`
    - `r + 1`: `morganRoundHash (BitVec.ofNat 32 r) (morganInv G r v) (incidentNbrEntries G (morganInv G r) v)`
      (0-based `layer = r`, matching RDKit `2026.09.3` bit-for-bit). -/
def morganInv {n m : Nat} (G : MorganGraph n m) : Nat → Fin n → BitVec 32
  | 0, v => G.initInv v
  | r + 1, v =>
    morganRoundHash (BitVec.ofNat 32 r) (morganInv G r v)
      (incidentNbrEntries G (morganInv G r) v)

/-- Whether atom `v` has a non-empty bond-neighborhood at radius `r`. -/
def hasNonEmptyBall {n m : Nat} (G : SimpleGraph n m) (r : Nat) (v : Fin n) : Bool :=
  (List.finRange m).any (fun e => bondBall G r v e)

/-- Whether atom `v`'s radius-`r` bond-neighborhood is strictly novel:
    non-empty and distinct from every bond-neighborhood produced at any strictly smaller radius `s < r`. -/
def isNovelBall {n m : Nat} (G : SimpleGraph n m) (r : Nat) (v : Fin n) : Bool :=
  hasNonEmptyBall G r v &&
  !(List.range r).any (fun s =>
    (List.finRange n).any (fun w =>
      decide (bondMask G s w = bondMask G r v)))

/-- Whether atom `v` attains the minimum unsigned 32-bit radius-`r` Morgan invariant among all
    atoms sharing the exact same radius-`r` bond-neighborhood (RDKit's canonical tie-break). -/
def isMinInvOnBall {n m : Nat} (G : MorganGraph n m) (r : Nat) (v : Fin n) : Bool :=
  (List.finRange n).all (fun w =>
    if bondMask G.graph r w = bondMask G.graph r v then
      decide ((morganInv G r v).toNat ≤ (morganInv G r w).toNat)
    else true)

/-- 32-bit Morgan identifiers emitted at radius `r`:
    - `r = 0`: every atom emits `G.initInv v`.
    - `r ≥ 1`: every atom with a novel bond-neighborhood attaining the minimum invariant
      on that bond-neighborhood emits `morganInv G r v`. -/
def morganRoundIds {n m : Nat} (G : MorganGraph n m) : Nat → List (BitVec 32)
  | 0 => (List.finRange n).map G.initInv
  | r + 1 =>
    (List.finRange n).filterMap (fun v =>
      if isNovelBall G.graph (r + 1) v && isMinInvOnBall G (r + 1) v then
        some (morganInv G (r + 1) v)
      else none)

/-- All 32-bit Morgan identifiers emitted across radii `0, 1, ..., R`. -/
def morganEmitIds {n m : Nat} (G : MorganGraph n m) (R : Nat) : List (BitVec 32) :=
  (List.range (R + 1)).flatMap (fun r => morganRoundIds G r)

/-- Fold a list of 32-bit Morgan identifiers into an unpacked `BitSet M` via `id.toNat % M`. -/
def foldIdsBitSet {M : Nat} (_hM : 0 < M) (ids : List (BitVec 32)) : BitSet M :=
  fun i => ids.any (fun id => decide (id.toNat % M = i.val))

/-- Exact folded Morgan circular fingerprint `BitSet M` of radius `R` (`0 < M`). -/
def morganBitSet {n m M : Nat} (hM : 0 < M) (G : MorganGraph n m) (R : Nat) : BitSet M :=
  foldIdsBitSet hM (morganEmitIds G R)

/-- Empty molecule (`n = 0`) always produces the all-zero fingerprint `emptyBitSet M`. -/
theorem morgan_empty_mol_zero {m M : Nat} (hM : 0 < M) (G : MorganGraph 0 m) (R : Nat) :
    morganBitSet hM G R = emptyBitSet M := by
  funext i
  unfold morganBitSet foldIdsBitSet emptyBitSet morganEmitIds
  rw [List.any_eq_false]
  intro id hid
  rw [List.mem_flatMap] at hid
  rcases hid with ⟨r, _, hr⟩
  cases r with
  | zero => simp [morganRoundIds] at hr
  | succ r' => simp [morganRoundIds] at hr

/-- Headline Theorem: Exact Graph-Isomorphism Invariance of RDKit Initial Atom Invariants.
    Bridges `MorganRing.isInRing_iso_invariant` directly into `rdkitInitInv`: two isomorphic
    molecular graphs with matching per-atom chemical properties automatically agree on `isInRing`
    and therefore produce identical initial 32-bit invariants! -/
theorem rdkitInitInv_iso_invariant {n m : Nat} {G₁ G₂ : SimpleGraph n m}
    (φ : SimpleGraphIso G₁ G₂)
    (aN₁ tD₁ tH₁ fC₁ dM₁ aN₂ tD₂ tH₂ fC₂ dM₂ : Fin n → BitVec 32)
    (inRing₁ inRing₂ : Fin n → Bool)
    (hRing₁ : ∀ v, inRing₁ v = true ↔ atomInSimpleCycle G₁ v)
    (hRing₂ : ∀ v, inRing₂ v = true ↔ atomInSimpleCycle G₂ v)
    (haN : ∀ v, aN₂ (φ.πV.toFun v) = aN₁ v)
    (htD : ∀ v, tD₂ (φ.πV.toFun v) = tD₁ v)
    (htH : ∀ v, tH₂ (φ.πV.toFun v) = tH₁ v)
    (hfC : ∀ v, fC₂ (φ.πV.toFun v) = fC₁ v)
    (hdM : ∀ v, dM₂ (φ.πV.toFun v) = dM₁ v)
    (v : Fin n) :
    rdkitInitInv (aN₂ (φ.πV.toFun v)) (tD₂ (φ.πV.toFun v)) (tH₂ (φ.πV.toFun v))
      (fC₂ (φ.πV.toFun v)) (dM₂ (φ.πV.toFun v)) (inRing₂ (φ.πV.toFun v)) =
    rdkitInitInv (aN₁ v) (tD₁ v) (tH₁ v) (fC₁ v) (dM₁ v) (inRing₁ v) := by
  have hring_eq : inRing₂ (φ.πV.toFun v) = inRing₁ v := by
    apply Bool.eq_iff_iff.mpr
    rw [hRing₂, hRing₁]
    exact isInRing_iso_invariant φ v
  rw [haN v, htD v, htH v, hfC v, hdM v, hring_eq]

private theorem nodup_map_of_inj {α β : Type} {f : α → β}
    (hinj : ∀ a b, f a = f b → a = b) :
    ∀ {xs : List α}, xs.Nodup → (xs.map f).Nodup := by
  intro xs hnd
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih hnd.2⟩
    intro hmem
    rw [List.mem_map] at hmem
    rcases hmem with ⟨y, hy, hfy⟩
    exact hnd.1 (hinj y x hfy ▸ hy)

private theorem finRange_map_perm {k : Nat} (π : FinPerm k) :
    List.Perm ((List.finRange k).map π.toFun) (List.finRange k) := by
  refine (List.perm_ext_iff_of_nodup ?_ (List.nodup_finRange k)).mpr ?_
  · apply nodup_map_of_inj
    · intro a b hab
      have := congrArg π.invFun hab
      simpa [π.left_inv] using this
    · exact List.nodup_finRange k
  · intro x
    simp only [List.mem_map, List.mem_finRange, true_and, iff_true]
    exact ⟨π.invFun x, π.right_inv x⟩

private theorem otherEnd_iso {n m : Nat} {G₁ G₂ : SimpleGraph n m}
    (φ : SimpleGraphIso G₁ G₂) (e : Fin m) (v : Fin n) :
    otherEnd G₂ (φ.πE.toFun e) (φ.πV.toFun v) = (otherEnd G₁ e v).map φ.πV.toFun := by
  cases h1 : otherEnd G₁ e v with
  | some u =>
    simp only [Option.map_some]
    have hconn1 : connects G₁ e v u := (otherEnd_eq_some_iff G₁ e v u).mp h1
    have hconn2 : connects G₂ (φ.πE.toFun e) (φ.πV.toFun v) (φ.πV.toFun u) :=
      (φ.map_connects e v u).mp hconn1
    exact (otherEnd_eq_some_iff G₂ (φ.πE.toFun e) (φ.πV.toFun v) (φ.πV.toFun u)).mpr hconn2
  | none =>
    simp only [Option.map_none]
    cases h2 : otherEnd G₂ (φ.πE.toFun e) (φ.πV.toFun v) with
    | none => rfl
    | some u₂ =>
      have hconn2 : connects G₂ (φ.πE.toFun e) (φ.πV.toFun v) u₂ :=
        (otherEnd_eq_some_iff G₂ (φ.πE.toFun e) (φ.πV.toFun v) u₂).mp h2
      have hu2 : u₂ = φ.πV.toFun (φ.πV.invFun u₂) := (φ.πV.right_inv u₂).symm
      rw [hu2] at hconn2
      have hconn1 : connects G₁ e v (φ.πV.invFun u₂) := (φ.map_connects e v _).mpr hconn2
      have hsome := (otherEnd_eq_some_iff G₁ e v (φ.πV.invFun u₂)).mpr hconn1
      rw [h1] at hsome; cases hsome

/-- Exact isomorphism invariance of radius-`r` bond-neighborhood membership. -/
theorem bondBall_iso_invariant {n m : Nat} {G₁ G₂ : SimpleGraph n m}
    (φ : SimpleGraphIso G₁ G₂) (r : Nat) (v : Fin n) (e : Fin m) :
    bondBall G₂ r (φ.πV.toFun v) (φ.πE.toFun e) = bondBall G₁ r v e := by
  induction r generalizing v with
  | zero => rfl
  | succ r ih =>
    apply Bool.eq_iff_iff.mpr
    unfold bondBall
    simp only [Bool.or_eq_true, List.any_eq_true]
    rw [ih v]
    constructor
    · rintro (hprev | ⟨e₂, _, hmatch⟩)
      · exact Or.inl hprev
      · right
        let e₁ := φ.πE.invFun e₂
        have he2 : e₂ = φ.πE.toFun e₁ := (φ.πE.right_inv e₂).symm
        rw [he2, otherEnd_iso φ e₁ v] at hmatch
        refine ⟨e₁, List.mem_finRange e₁, ?_⟩
        cases hoe : otherEnd G₁ e₁ v with
        | none => simp [hoe] at hmatch
        | some u =>
          simp only [hoe, Option.map_some, Bool.or_eq_true, decide_eq_true_eq] at hmatch ⊢
          rcases hmatch with heq | hball
          · left
            have := congrArg φ.πE.invFun heq
            simpa [φ.πE.left_inv] using this
          · right
            rw [ih u] at hball
            exact hball
    · rintro (hprev | ⟨e₁, _, hmatch⟩)
      · exact Or.inl hprev
      · right
        refine ⟨φ.πE.toFun e₁, List.mem_finRange _, ?_⟩
        rw [otherEnd_iso φ e₁ v]
        cases hoe : otherEnd G₁ e₁ v with
        | none => simp [hoe] at hmatch
        | some u =>
          simp only [hoe, Option.map_some, Bool.or_eq_true, decide_eq_true_eq] at hmatch ⊢
          rcases hmatch with rfl | hball
          · exact Or.inl rfl
          · right; rw [ih u]; exact hball

theorem bondMask_eq_iso {n m : Nat} {G₁ G₂ : SimpleGraph n m}
    (φ : SimpleGraphIso G₁ G₂) (r₁ r₂ : Nat) (v₁ v₂ : Fin n) :
    bondMask G₂ r₁ (φ.πV.toFun v₁) = bondMask G₂ r₂ (φ.πV.toFun v₂) ↔
    bondMask G₁ r₁ v₁ = bondMask G₁ r₂ v₂ := by
  rw [bondMask_eq_iff_bondBall_eq, bondMask_eq_iff_bondBall_eq]
  constructor
  · intro hall e₁
    have h := hall (φ.πE.toFun e₁)
    rw [bondBall_iso_invariant φ r₁ v₁ e₁, bondBall_iso_invariant φ r₂ v₂ e₁] at h
    exact h
  · intro hall e₂
    let e₁ := φ.πE.invFun e₂
    have he2 : e₂ = φ.πE.toFun e₁ := (φ.πE.right_inv e₂).symm
    rw [he2, bondBall_iso_invariant φ r₁ v₁ e₁, bondBall_iso_invariant φ r₂ v₂ e₁]
    exact hall e₁

/-- Headline Theorem: Exact Graph-Isomorphism Invariance of Radius-`r` Morgan Atom Invariants.
    For ANY labeled graph isomorphism `φ : MorganGraphIso G₁ G₂` and ANY radius `r`,
    corresponding atoms receive the EXACT same 32-bit Morgan invariant! -/
theorem morganInv_iso_invariant {n m : Nat} {G₁ G₂ : MorganGraph n m}
    (φ : MorganGraphIso G₁ G₂) (r : Nat) (v : Fin n) :
    morganInv G₂ r (φ.base.πV.toFun v) = morganInv G₁ r v := by
  induction r generalizing v with
  | zero => exact φ.map_initInv v
  | succ r ih =>
    unfold morganInv
    rw [ih v]
    apply sortedHash_perm_invariant
    unfold incidentNbrEntries
    have hperm_edges : List.Perm (List.finRange m) ((List.finRange m).map φ.base.πE.toFun) :=
      (finRange_map_perm φ.base.πE).symm
    have hperm_fm := hperm_edges.filterMap (fun e =>
      match otherEnd G₂.graph e (φ.base.πV.toFun v) with
      | some u => some (G₂.bondType e, morganInv G₂ r u)
      | none => none)
    rw [List.filterMap_map] at hperm_fm
    have hfn_eq :
        ((fun e =>
          match otherEnd G₂.graph e (φ.base.πV.toFun v) with
          | some u => some (G₂.bondType e, morganInv G₂ r u)
          | none => none) ∘ φ.base.πE.toFun) =
        (fun e =>
          match otherEnd G₁.graph e v with
          | some u => some (G₁.bondType e, morganInv G₁ r u)
          | none => none) := by
      funext e
      simp only [Function.comp_apply, otherEnd_iso φ.base e v, φ.map_bondType e]
      cases otherEnd G₁.graph e v with
      | none => rfl
      | some u => simp only [Option.map_some, ih u]
    rw [hfn_eq] at hperm_fm
    exact hperm_fm

private theorem hasNonEmptyBall_iso {n m : Nat} {G₁ G₂ : SimpleGraph n m}
    (φ : SimpleGraphIso G₁ G₂) (r : Nat) (v : Fin n) :
    hasNonEmptyBall G₂ r (φ.πV.toFun v) = hasNonEmptyBall G₁ r v := by
  apply Bool.eq_iff_iff.mpr
  unfold hasNonEmptyBall
  simp only [List.any_eq_true]
  constructor
  · rintro ⟨e₂, _, hb⟩
    let e₁ := φ.πE.invFun e₂
    have he2 : e₂ = φ.πE.toFun e₁ := (φ.πE.right_inv e₂).symm
    rw [he2, bondBall_iso_invariant φ r v e₁] at hb
    exact ⟨e₁, List.mem_finRange e₁, hb⟩
  · rintro ⟨e₁, _, hb⟩
    refine ⟨φ.πE.toFun e₁, List.mem_finRange _, ?_⟩
    rw [bondBall_iso_invariant φ r v e₁]
    exact hb

private theorem isNovelBall_iso {n m : Nat} {G₁ G₂ : SimpleGraph n m}
    (φ : SimpleGraphIso G₁ G₂) (r : Nat) (v : Fin n) :
    isNovelBall G₂ r (φ.πV.toFun v) = isNovelBall G₁ r v := by
  unfold isNovelBall
  rw [hasNonEmptyBall_iso φ r v]
  congr 2
  apply Bool.eq_iff_iff.mpr
  simp only [List.any_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨s, hs, w₂, _, hmask⟩
    let w₁ := φ.πV.invFun w₂
    have hw2 : w₂ = φ.πV.toFun w₁ := (φ.πV.right_inv w₂).symm
    rw [hw2, bondMask_eq_iso φ s r w₁ v] at hmask
    exact ⟨s, hs, w₁, List.mem_finRange w₁, hmask⟩
  · rintro ⟨s, hs, w₁, _, hmask⟩
    refine ⟨s, hs, φ.πV.toFun w₁, List.mem_finRange _, ?_⟩
    exact (bondMask_eq_iso φ s r w₁ v).mpr hmask

private theorem isMinInvOnBall_iso {n m : Nat} {G₁ G₂ : MorganGraph n m}
    (φ : MorganGraphIso G₁ G₂) (r : Nat) (v : Fin n) :
    isMinInvOnBall G₂ r (φ.base.πV.toFun v) = isMinInvOnBall G₁ r v := by
  apply Bool.eq_iff_iff.mpr
  unfold isMinInvOnBall
  simp only [List.all_eq_true]
  constructor
  · intro hall w₁ _
    have h := hall (φ.base.πV.toFun w₁) (List.mem_finRange _)
    rw [morganInv_iso_invariant φ r v, morganInv_iso_invariant φ r w₁] at h
    by_cases hm : bondMask G₁.graph r w₁ = bondMask G₁.graph r v
    · have hm2 : bondMask G₂.graph r (φ.base.πV.toFun w₁) = bondMask G₂.graph r (φ.base.πV.toFun v) :=
        (bondMask_eq_iso φ.base r r w₁ v).mpr hm
      simp only [hm, hm2, ↓reduceIte] at h ⊢
      exact h
    · simp only [hm, ↓reduceIte]
  · intro hall w₂ _
    let w₁ := φ.base.πV.invFun w₂
    have hw2 : w₂ = φ.base.πV.toFun w₁ := (φ.base.πV.right_inv w₂).symm
    have h := hall w₁ (List.mem_finRange w₁)
    rw [hw2, morganInv_iso_invariant φ r v, morganInv_iso_invariant φ r w₁]
    by_cases hm : bondMask G₁.graph r w₁ = bondMask G₁.graph r v
    · have hm2 : bondMask G₂.graph r (φ.base.πV.toFun w₁) = bondMask G₂.graph r (φ.base.πV.toFun v) :=
        (bondMask_eq_iso φ.base r r w₁ v).mpr hm
      simp only [hm, hm2, ↓reduceIte] at h ⊢
      exact h
    · have hm2 : ¬ (bondMask G₂.graph r (φ.base.πV.toFun w₁) = bondMask G₂.graph r (φ.base.πV.toFun v)) :=
        fun h2 => hm ((bondMask_eq_iso φ.base r r w₁ v).mp h2)
      simp only [hm2, ↓reduceIte]

theorem morganRoundIds_perm_iso {n m : Nat} {G₁ G₂ : MorganGraph n m}
    (φ : MorganGraphIso G₁ G₂) (r : Nat) :
    List.Perm (morganRoundIds G₂ r) (morganRoundIds G₁ r) := by
  have hperm_v : List.Perm (List.finRange n) ((List.finRange n).map φ.base.πV.toFun) :=
    (finRange_map_perm φ.base.πV).symm
  cases r with
  | zero =>
    unfold morganRoundIds
    have hmap := hperm_v.map G₂.initInv
    rw [List.map_map] at hmap
    have hfn : (G₂.initInv ∘ φ.base.πV.toFun) = G₁.initInv := by
      funext v; exact φ.map_initInv v
    rw [hfn] at hmap
    exact hmap
  | succ r' =>
    unfold morganRoundIds
    have hfm := hperm_v.filterMap (fun v =>
      if isNovelBall G₂.graph (r' + 1) v && isMinInvOnBall G₂ (r' + 1) v then
        some (morganInv G₂ (r' + 1) v)
      else none)
    rw [List.filterMap_map] at hfm
    have hfn :
        ((fun v =>
          if isNovelBall G₂.graph (r' + 1) v && isMinInvOnBall G₂ (r' + 1) v then
            some (morganInv G₂ (r' + 1) v)
          else none) ∘ φ.base.πV.toFun) =
        (fun v =>
          if isNovelBall G₁.graph (r' + 1) v && isMinInvOnBall G₁ (r' + 1) v then
            some (morganInv G₁ (r' + 1) v)
          else none) := by
      funext v
      simp only [Function.comp_apply, isNovelBall_iso φ.base (r' + 1) v,
        isMinInvOnBall_iso φ (r' + 1) v, morganInv_iso_invariant φ (r' + 1) v]
    rw [hfn] at hfm
    exact hfm

theorem morganEmitIds_perm_iso {n m : Nat} {G₁ G₂ : MorganGraph n m}
    (φ : MorganGraphIso G₁ G₂) (R : Nat) :
    List.Perm (morganEmitIds G₂ R) (morganEmitIds G₁ R) := by
  unfold morganEmitIds
  have hgen : ∀ (rs : List Nat),
      List.Perm (rs.flatMap (fun r => morganRoundIds G₂ r))
                (rs.flatMap (fun r => morganRoundIds G₁ r)) := by
    intro rs
    induction rs with
    | nil => exact List.Perm.refl []
    | cons r rs ih =>
      simp only [List.flatMap_cons]
      exact (morganRoundIds_perm_iso φ r).append ih
  exact hgen (List.range (R + 1))

theorem foldIdsBitSet_perm_eq {M : Nat} (hM : 0 < M) {l₁ l₂ : List (BitVec 32)}
    (hperm : List.Perm l₁ l₂) :
    foldIdsBitSet hM l₁ = foldIdsBitSet hM l₂ := by
  funext i
  apply Bool.eq_iff_iff.mpr
  unfold foldIdsBitSet
  simp only [List.any_eq_true]
  constructor
  · rintro ⟨x, hx, hdec⟩; exact ⟨x, hperm.subset hx, hdec⟩
  · rintro ⟨x, hx, hdec⟩; exact ⟨x, hperm.symm.subset hx, hdec⟩

/-- Headline Theorem: Complete Graph-Isomorphism Invariance of Morgan Circular Fingerprints.
    ANY atom relabeling, bond reordering, and bond reversal (e.g., different non-canonical SMILES
    representing the same molecule) yields the EXACT SAME folded `BitSet M` for EVERY radius `R`
    and EVERY fingerprint width `M > 0`! -/
theorem morgan_iso_invariant {n m M : Nat} (hM : 0 < M)
    {G₁ G₂ : MorganGraph n m} (φ : MorganGraphIso G₁ G₂) (R : Nat) :
    morganBitSet hM G₂ R = morganBitSet hM G₁ R :=
  foldIdsBitSet_perm_eq hM (morganEmitIds_perm_iso φ R)

/-- Headline Theorem: Complete Graph-Isomorphism Invariance of Pairwise Tanimoto Similarity
    on Morgan Fingerprints.
    Isomorphic molecule pairs `(A₁ ≅ A₂, B₁ ≅ B₂)` yield identical popcounts, intersection,
    union, Hamming distance, and exact RDKit Tanimoto numerator/denominator! -/
theorem tanimoto_morgan_iso_invariant {n₁ m₁ n₂ m₂ M : Nat} (hM : 0 < M)
    {A₁ A₂ : MorganGraph n₁ m₁} (φA : MorganGraphIso A₁ A₂)
    {B₁ B₂ : MorganGraph n₂ m₂} (φB : MorganGraphIso B₁ B₂)
    (R : Nat) :
    let fpA₁ := morganBitSet hM A₁ R
    let fpA₂ := morganBitSet hM A₂ R
    let fpB₁ := morganBitSet hM B₁ R
    let fpB₂ := morganBitSet hM B₂ R
    popcount fpA₂ = popcount fpA₁ ∧
    popcount fpB₂ = popcount fpB₁ ∧
    interCount fpA₂ fpB₂ = interCount fpA₁ fpB₁ ∧
    unionCount fpA₂ fpB₂ = unionCount fpA₁ fpB₁ ∧
    symDiffCount fpA₂ fpB₂ = symDiffCount fpA₁ fpB₁ ∧
    tanimotoNum fpA₂ fpB₂ = tanimotoNum fpA₁ fpB₁ ∧
    tanimotoDen fpA₂ fpB₂ = tanimotoDen fpA₁ fpB₁ := by
  intro fpA₁ fpA₂ fpB₁ fpB₂
  have hA : fpA₂ = fpA₁ := morgan_iso_invariant hM φA R
  have hB : fpB₂ = fpB₁ := morgan_iso_invariant hM φB R
  rw [hA, hB]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ## 6. Exact Round-1 Tie Saturation (Certifying RDKit `deadAtoms` Zero-Drift through ECFP4/ECFP6) -/

/-- Structural Theorem: In any simple graph, if two distinct atoms `v ≠ w` share the exact same
    radius-1 bond-mask (`bondMask G 1 v = bondMask G 1 w`), then `v` is ALREADY saturated at
    radius 1 (`bondMask G 2 v = bondMask G 1 v`), hence can never emit a novel ball at any `r ≥ 2`! -/
theorem bondMask_r1_eq_implies_saturated {n m : Nat} (G : SimpleGraph n m)
    {v w : Fin n} (hne : v ≠ w) (heq : bondMask G 1 v = bondMask G 1 w) :
    bondMask G 2 v = bondMask G 1 v := by
  rw [bondMask_eq_iff_bondBall_eq] at heq ⊢
  intro e
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro hb2
    obtain ⟨k, hlt, u, hru, hinc_u⟩ := (bondBall_iff_edgeDist G 2 v e).mp hb2
    cases k with
    | zero =>
      cases hru with
      | zero _ =>
        exact (bondBall_iff_edgeDist G 1 v e).mpr ⟨0, Nat.zero_lt_one, v, ReachableIn.zero v, hinc_u⟩
    | succ k' =>
      have hk0 : k' = 0 := by omega
      subst hk0
      cases hru with
      | step e' hconn hr0 =>
        cases hr0 with
        | zero _ =>
          have hinc_ve' : incident G v e' = true := incident_of_connects_left hconn
          have hb1_ve' : bondBall G 1 v e' = true :=
            (bondBall_iff_edgeDist G 1 v e').mpr ⟨0, Nat.zero_lt_one, v, ReachableIn.zero v, hinc_ve'⟩
          have hb1_we' : bondBall G 1 w e' = true := (heq e').symm.trans hb1_ve'
          obtain ⟨j, hjlt, z, hrz, hinc_ze'⟩ := (bondBall_iff_edgeDist G 1 w e').mp hb1_we'
          have hj0 : j = 0 := by omega
          subst hj0
          cases hrz with
          | zero _ =>
            -- Both `v, u` are endpoints of `e'` (with `v ≠ u`), and `w` is an endpoint of `e'` (with `v ≠ w`), so `u = w`!
            have huw : u = w := by
              rw [incident_eq_true_iff] at hinc_ze'
              rcases hconn with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rcases hinc_ze' with hw1 | hw2
              · exact False.elim (hne (h1.symm.trans hw1))
              · exact h2.symm.trans hw2
              · exact h1.symm.trans hw1
              · exact False.elim (hne (h2.symm.trans hw2))
            subst huw
            have hb1_we : bondBall G 1 u e = true :=
              (bondBall_iff_edgeDist G 1 u e).mpr ⟨0, Nat.zero_lt_one, u, ReachableIn.zero u, hinc_u⟩
            exact (heq e).trans hb1_we
  · exact bondBall_monotone G (by omega) v e

/-- Corollary: Any atom marked dead at radius 1 in RDKit (either isolated `deg = 0`, or losing a
    same-mask tie `bondMask G 1 v = bondMask G 1 w` with `v ≠ w`) is ALREADY stationary for ALL
    `r ≥ 1` and NEVER produces a novel bond-neighborhood at any radius `r ≥ 2`! -/
theorem rdkit_dead_at_r1_never_novel {n m : Nat} (G : SimpleGraph n m) (v : Fin n)
    (hdead1 : vertexDegree G v = 0 ∨ ∃ w : Fin n, w ≠ v ∧ bondMask G 1 v = bondMask G 1 w) :
    (∀ r : Nat, 1 ≤ r → bondMask G r v = bondMask G 1 v) ∧
    (∀ r : Nat, 2 ≤ r → isNovelBall G r v = false) := by
  have hstat : ∀ r : Nat, 1 ≤ r → bondMask G r v = bondMask G 1 v := by
    rcases hdead1 with hiso | ⟨w, hne, heq⟩
    · intro r _
      rw [isolated_atom_exact G v hiso r, isolated_atom_exact G v hiso 1]
    · have hsat := bondMask_r1_eq_implies_saturated G (fun h => hne h.symm) heq
      exact deadAtom_stationary_exact G v 1 hsat
  refine ⟨hstat, ?_⟩
  intro r hr
  unfold isNovelBall
  have hseen : (List.range r).any (fun s =>
      (List.finRange n).any (fun w => decide (bondMask G s w = bondMask G r v))) = true := by
    rw [List.any_eq_true]
    refine ⟨1, List.mem_range.mpr (by omega), ?_⟩
    rw [List.any_eq_true]
    refine ⟨v, List.mem_finRange v, ?_⟩
    rw [hstat r (by omega)]
    simp
  simp [hseen]

/-! ## 7. Algorithmic Innovation: Direct-to-Packed `BitVec 64` & Bit-Permutation / `fold128` Fusion -/

/-- Exact bit-twiddling identities certifying Rust `bit >> 6`, `bit & 63`, and `id & (2^p - 1)`. -/
theorem div64_eq_shr6 (b : Nat) : b / 64 = b >>> 6 := by
  rw [Nat.shiftRight_eq_div_pow]

theorem mod64_eq_and63 (b : Nat) : b % 64 = b &&& 63 := by
  have h : (63 : Nat) = 2 ^ 6 - 1 := rfl
  rw [h, Nat.and_two_pow_sub_one_eq_mod]

/-- Headline Theorem: Power-of-Two Bitmask Folding Identity.
    Certifies `@morgan-core`'s branchless mask fast path `id & (fpSize - 1)` for
    all power-of-two fingerprint sizes (`fpSize = 2^p`, e.g., `512, 1024, 2048`). -/
theorem morgan_fold_pow2_mask_exact (p : Nat) (id : BitVec 32) :
    id.toNat % (2 ^ p) = id.toNat &&& (2 ^ p - 1) :=
  (Nat.and_two_pow_sub_one_eq_mod id.toNat p).symm

/-- Set a single bit `pos : Fin (64 * W)` directly inside a packed `PackedFP W` via
    `packed[pos >> 6] |= 1#64 <<< (pos & 63)`. -/
def setBitPacked {W : Nat} (fp : PackedFP W) (pos : Fin (64 * W)) : PackedFP W :=
  fun w =>
    if w.val = pos.val / 64 then
      fp w ||| (1#64 <<< (pos.val % 64))
    else
      fp w

theorem unpackFP_setBitPacked {W : Nat} (fp : PackedFP W) (pos i : Fin (64 * W)) :
    unpackFP (setBitPacked fp pos) i = (unpackFP fp i || decide (pos = i)) := by
  unfold unpackFP setBitPacked
  have hdiv_lt_i : i.val / 64 < W := Nat.div_lt_of_lt_mul i.isLt
  have hmod_lt_i : i.val % 64 < 64 := Nat.mod_lt i.val (by omega)
  have hmod_lt_p : pos.val % 64 < 64 := Nat.mod_lt pos.val (by omega)
  by_cases hw : i.val / 64 = pos.val / 64
  · simp only [hw, ↓reduceIte, BitVec.getElem_or]
    rw [one_shl_getElem (pos.val % 64) (i.val % 64) hmod_lt_p hmod_lt_i]
    congr 1
    apply Bool.eq_iff_iff.mpr
    simp only [decide_eq_true_eq]
    constructor
    · intro hmod
      apply Fin.ext
      have h1 := Nat.div_add_mod pos.val 64
      have h2 := Nat.div_add_mod i.val 64
      omega
    · intro hpi; subst hpi; rfl
  · simp only [hw, ↓reduceIte]
    have hne : pos ≠ i := by
      intro hpi; subst hpi; exact hw rfl
    simp [hne]

/-- Direct-to-packed `BitVec 64` emission of 32-bit Morgan identifiers (zero intermediate BitVect!):
    corresponds directly to Rust `out[bit >> 6] |= 1u64 << (bit & 63)`. -/
def directPackIds {W : Nat} (hW : 0 < W) (ids : List (BitVec 32)) : PackedFP W :=
  ids.foldl
    (fun acc id =>
      setBitPacked acc ⟨id.toNat % (64 * W), Nat.mod_lt _ (by omega)⟩)
    (fun _ => 0#64)

/-- Direct-to-packed `BitVec 64` Morgan fingerprint generator for molecular graph `G`. -/
def directPackMorgan {n m W : Nat} (hW : 0 < W) (G : MorganGraph n m) (R : Nat) : PackedFP W :=
  directPackIds hW (morganEmitIds G R)

private theorem unpackFP_foldl_setBit {W : Nat} (f : BitVec 32 → Fin (64 * W))
    (ids : List (BitVec 32)) (init : PackedFP W) (i : Fin (64 * W)) :
    unpackFP (ids.foldl (fun acc id => setBitPacked acc (f id)) init) i =
    (unpackFP init i || ids.any (fun id => decide (f id = i))) := by
  induction ids generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.any_cons]
    rw [ih (setBitPacked init (f x)), unpackFP_setBitPacked init (f x) i, Bool.or_assoc]

private theorem unpackFP_zero {W : Nat} (i : Fin (64 * W)) :
    unpackFP (fun _ : Fin W => 0#64) i = false := by
  unfold unpackFP
  simp

/-- Headline Theorem: Exact Direct-to-Packed `BitVec 64` Morgan Emission.
    Writing `packed[bit >> 6] |= 1 << (bit & 63)` directly during Morgan generation is
    bit-for-bit identical to unpacked generation (`foldIdsBitSet`) followed by packing! -/
theorem morgan_direct_pack_exact {W : Nat} (hW : 0 < W) (ids : List (BitVec 32)) :
    unpackFP (directPackIds hW ids) = foldIdsBitSet (M := 64 * W) (by omega) ids := by
  funext i
  unfold directPackIds foldIdsBitSet
  rw [unpackFP_foldl_setBit (fun id => ⟨id.toNat % (64 * W), Nat.mod_lt _ (by omega)⟩) ids (fun _ => 0#64) i]
  rw [unpackFP_zero, Bool.false_or]
  apply List.any_congr rfl
  intro id
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq, Fin.ext_iff]

/-- Graph-level corollary: `unpackFP (directPackMorgan hW G R) = morganBitSet _ G R`. -/
theorem morgan_graph_direct_pack_exact {n m W : Nat} (hW : 0 < W)
    (G : MorganGraph n m) (R : Nat) :
    unpackFP (directPackMorgan hW G R) = morganBitSet (M := 64 * W) (by omega) G R :=
  morgan_direct_pack_exact hW (morganEmitIds G R)

/-- Direct-to-permuted-packed `BitVec 64` emission fusing `TanimotoIndex`'s frequency-reordered
    bit permutation `π : FinPerm (64 * W)` (`orig_to_perm = π.invFun`) directly into Morgan! -/
def directPackPermIds {W : Nat} (hW : 0 < W) (π : FinPerm (64 * W))
    (ids : List (BitVec 32)) : PackedFP W :=
  ids.foldl
    (fun acc id =>
      setBitPacked acc (π.invFun ⟨id.toNat % (64 * W), Nat.mod_lt _ (by omega)⟩))
    (fun _ => 0#64)

/-- Fused single-pass 128-bit parity OR-fold (`(foldEven, foldOdd)`) accumulated directly
    during permuted Morgan emission (zero extra pass over the `W` words!). -/
def directFold128PermIds {W : Nat} (hW : 0 < W) (π : FinPerm (64 * W))
    (ids : List (BitVec 32)) : BitVec 64 × BitVec 64 :=
  ids.foldl
    (fun acc id =>
      let pos := π.invFun ⟨id.toNat % (64 * W), Nat.mod_lt _ (by omega)⟩
      let bitMask := 1#64 <<< (pos.val % 64)
      if (pos.val / 64) % 2 = 0 then (acc.1 ||| bitMask, acc.2)
      else (acc.1, acc.2 ||| bitMask))
    (0#64, 0#64)

private theorem directFold128_step_getElem {W : Nat} (f : BitVec 32 → Fin (64 * W))
    (ids : List (BitVec 32)) (init : BitVec 64 × BitVec 64) (b : Fin 64) :
    ((ids.foldl (fun acc id =>
      let pos := f id
      let bitMask := 1#64 <<< (pos.val % 64)
      if (pos.val / 64) % 2 = 0 then (acc.1 ||| bitMask, acc.2)
      else (acc.1, acc.2 ||| bitMask)) init).1[b.val] =
      (init.1[b.val] || ids.any (fun id =>
        decide (((f id).val / 64) % 2 = 0 ∧ (f id).val % 64 = b.val)))) ∧
    ((ids.foldl (fun acc id =>
      let pos := f id
      let bitMask := 1#64 <<< (pos.val % 64)
      if (pos.val / 64) % 2 = 0 then (acc.1 ||| bitMask, acc.2)
      else (acc.1, acc.2 ||| bitMask)) init).2[b.val] =
      (init.2[b.val] || ids.any (fun id =>
        decide (((f id).val / 64) % 2 = 1 ∧ (f id).val % 64 = b.val)))) := by
  induction ids generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.any_cons]
    have hpar_lt : ((f x).val / 64) % 2 < 2 := Nat.mod_lt _ (by omega)
    have hmod_lt : (f x).val % 64 < 64 := Nat.mod_lt _ (by omega)
    by_cases hp : ((f x).val / 64) % 2 = 0
    · simp only [hp, ↓reduceIte]
      have ⟨ih1, ih2⟩ := ih (init.1 ||| (1#64 <<< ((f x).val % 64)), init.2)
      constructor
      · rw [ih1]
        simp only [BitVec.getElem_or, one_shl_getElem ((f x).val % 64) b.val hmod_lt b.isLt,
          Bool.or_assoc]
        congr 2
        apply Bool.eq_iff_iff.mpr
        simp [eq_comm]
      · rw [ih2]
        have hp1 : ¬ (((f x).val / 64) % 2 = 1) := by omega
        simp
    · simp only [hp, ↓reduceIte]
      have hp1 : ((f x).val / 64) % 2 = 1 := by omega
      have ⟨ih1, ih2⟩ := ih (init.1, init.2 ||| (1#64 <<< ((f x).val % 64)))
      constructor
      · rw [ih1]
        simp
      · rw [ih2]
        simp only [BitVec.getElem_or, one_shl_getElem ((f x).val % 64) b.val hmod_lt b.isLt,
          Bool.or_assoc]
        congr 2
        apply Bool.eq_iff_iff.mpr
        simp [hp1, eq_comm]

/-- Headline Theorem: Exact Bit-Permutation & 128-Bit Parity OR-Fold Fusion.
    Fusing `TanimotoIndex`'s frequency-ordered bit permutation `π` (via `orig_to_perm = π.invFun`)
    AND 128-bit parity OR-fold (`foldEven`, `foldOdd`) directly into Morgan bit emission is
    bit-for-bit identical to unpacked Morgan + packing + `permuteBitSet π` + `foldWordsParity`! -/
theorem morgan_perm_fusion_exact {W : Nat} (hW : 0 < W) (π : FinPerm (64 * W))
    (ids : List (BitVec 32)) :
    unpackFP (directPackPermIds hW π ids) =
      permuteBitSet π (foldIdsBitSet (M := 64 * W) (by omega) ids) ∧
    (directFold128PermIds hW π ids).1 = foldWordsParity 0 (directPackPermIds hW π ids) ∧
    (directFold128PermIds hW π ids).2 = foldWordsParity 1 (directPackPermIds hW π ids) := by
  let f : BitVec 32 → Fin (64 * W) :=
    fun id => π.invFun ⟨id.toNat % (64 * W), Nat.mod_lt _ (by omega)⟩
  have hpack :
      unpackFP (directPackPermIds hW π ids) =
      permuteBitSet π (foldIdsBitSet (M := 64 * W) (by omega) ids) := by
    funext j
    unfold directPackPermIds permuteBitSet foldIdsBitSet
    rw [unpackFP_foldl_setBit f ids (fun _ => 0#64) j, unpackFP_zero, Bool.false_or]
    apply List.any_congr rfl
    intro id
    apply Bool.eq_iff_iff.mpr
    simp only [decide_eq_true_eq, f]
    constructor
    · intro heq
      have h1 := congrArg π.toFun heq
      rw [π.right_inv] at h1
      exact congrArg Fin.val h1
    · intro hval
      have h1 : (⟨id.toNat % (64 * W), Nat.mod_lt _ (by omega)⟩ : Fin (64 * W)) = π.toFun j :=
        Fin.ext hval
      rw [h1, π.left_inv]
  have hfold_parity : ∀ (parity : Nat) (hpar : parity = 0 ∨ parity = 1),
      (if parity = 0 then (directFold128PermIds hW π ids).1 else (directFold128PermIds hW π ids).2) =
      foldWordsParity parity (directPackPermIds hW π ids) := by
    intro parity hpar
    apply BitVec.eq_of_getElem_eq
    intro bi hbi
    let b : Fin 64 := ⟨bi, hbi⟩
    apply Bool.eq_iff_iff.mpr
    rw [foldWordsParity_getElem parity (directPackPermIds hW π ids) b]
    have hstep := directFold128_step_getElem f ids (0#64, 0#64) b
    have hdirect :
        ((if parity = 0 then (directFold128PermIds hW π ids).1 else (directFold128PermIds hW π ids).2)[bi] = true) ↔
        ∃ id ∈ ids, ((f id).val / 64) % 2 = parity ∧ (f id).val % 64 = bi := by
      rcases hpar with rfl | rfl
      · simp only [↓reduceIte]
        have h1 := hstep.1
        change (directFold128PermIds hW π ids).1[bi] = _ at h1
        rw [h1]
        simp [List.any_eq_true, b]
      · simp only [Nat.one_ne_zero, ↓reduceIte]
        have h2 := hstep.2
        change (directFold128PermIds hW π ids).2[bi] = _ at h2
        rw [h2]
        simp [List.any_eq_true, b]
    rw [hdirect]
    constructor
    · rintro ⟨id, hid, hwp, hmod⟩
      have hwlt : (f id).val / 64 < W := Nat.div_lt_of_lt_mul (f id).isLt
      refine ⟨⟨(f id).val / 64, hwlt⟩, hwp, ?_⟩
      have hpos : (f id).val = ((f id).val / 64) * 64 + bi := by
        have := Nat.div_add_mod (f id).val 64; omega
      have hlt64 : ((f id).val / 64) * 64 + bi < 64 * W := by
        rw [← hpos]; exact (f id).isLt
      have hunpack : unpackFP (directPackPermIds hW π ids) (f id) = true := by
        unfold directPackPermIds
        rw [unpackFP_foldl_setBit f ids (fun _ => 0#64) (f id), unpackFP_zero, Bool.false_or,
          List.any_eq_true]
        exact ⟨id, hid, by simp⟩
      unfold unpackFP at hunpack
      simpa [hmod] using hunpack
    · rintro ⟨w, hwp, hbit⟩
      have hlt64 : w.val * 64 + bi < 64 * W := by
        have h1 : (w.val + 1) * 64 ≤ W * 64 := Nat.mul_le_mul_right 64 w.isLt
        omega
      let pos : Fin (64 * W) := ⟨w.val * 64 + bi, hlt64⟩
      have hunpack : unpackFP (directPackPermIds hW π ids) pos = true := by
        unfold unpackFP
        have hdiv : pos.val / 64 = w.val := by dsimp only [pos]; omega
        have hmod : pos.val % 64 = bi := by dsimp only [pos]; omega
        simpa [hdiv, hmod] using hbit
      unfold directPackPermIds at hunpack
      rw [unpackFP_foldl_setBit f ids (fun _ => 0#64) pos, unpackFP_zero, Bool.false_or,
        List.any_eq_true] at hunpack
      rcases hunpack with ⟨id, hid, hfeq⟩
      rw [decide_eq_true_eq] at hfeq
      refine ⟨id, hid, ?_, ?_⟩
      · rw [hfeq]; dsimp only [pos]
        have hdiv : (w.val * 64 + bi) / 64 = w.val := by omega
        rw [hdiv]; exact hwp
      · rw [hfeq]; dsimp only [pos]; omega
  refine ⟨hpack, ?_, ?_⟩
  · simpa using hfold_parity 0 (Or.inl rfl)
  · simpa using hfold_parity 1 (Or.inr rfl)

/-- End-to-End Corollary: Exact Tanimoto & 128-Bit OR-Fold Pruning on Fused Direct-Packed
    Permuted Morgan Fingerprints (directly certifies `TanimotoIndex.from_smiles`!). -/
theorem morgan_perm_fusion_tanimoto_exact {n₁ m₁ n₂ m₂ W : Nat} (hW : 0 < W)
    (π : FinPerm (64 * W)) (G₁ : MorganGraph n₁ m₁) (G₂ : MorganGraph n₂ m₂) (R : Nat) :
    let fp₁ := directPackPermIds hW π (morganEmitIds G₁ R)
    let fp₂ := directPackPermIds hW π (morganEmitIds G₂ R)
    let ref₁ := morganBitSet (M := 64 * W) (by omega) G₁ R
    let ref₂ := morganBitSet (M := 64 * W) (by omega) G₂ R
    let sk₁ := directFold128PermIds hW π (morganEmitIds G₁ R)
    let sk₂ := directFold128PermIds hW π (morganEmitIds G₂ R)
    popcount (unpackFP fp₁) = popcount ref₁ ∧
    interCount (unpackFP fp₁) (unpackFP fp₂) = interCount ref₁ ref₂ ∧
    tanimotoNum (unpackFP fp₁) (unpackFP fp₂) = tanimotoNum ref₁ ref₂ ∧
    tanimotoDen (unpackFP fp₁) (unpackFP fp₂) = tanimotoDen ref₁ ref₂ ∧
    interCount ref₁ ref₂ ≤
      bv64Popcount (sk₁.1 &&& sk₂.1) + bv64Popcount (sk₁.2 &&& sk₂.2) +
      min (popcount ref₁ - (bv64Popcount sk₁.1 + bv64Popcount sk₁.2))
          (popcount ref₂ - (bv64Popcount sk₂.1 + bv64Popcount sk₂.2)) := by
  intro fp₁ fp₂ ref₁ ref₂ sk₁ sk₂
  have ⟨hp1, he1, ho1⟩ := morgan_perm_fusion_exact hW π (morganEmitIds G₁ R)
  have ⟨hp2, he2, ho2⟩ := morgan_perm_fusion_exact hW π (morganEmitIds G₂ R)
  have hinv := bitPerm_tanimoto_invariant π ref₁ ref₂
  have hpop1 : popcount (unpackFP fp₁) = popcount ref₁ := by
    rw [hp1]; exact hinv.1
  have hpop2 : popcount (unpackFP fp₂) = popcount ref₂ := by
    rw [hp2]; exact (bitPerm_tanimoto_invariant π ref₂ ref₁).1
  have hinter : interCount (unpackFP fp₁) (unpackFP fp₂) = interCount ref₁ ref₂ := by
    rw [hp1, hp2]; exact hinv.2.1
  have hnum : tanimotoNum (unpackFP fp₁) (unpackFP fp₂) = tanimotoNum ref₁ ref₂ := by
    rw [hp1, hp2]; exact hinv.2.2.2.2.1
  have hden : tanimotoDen (unpackFP fp₁) (unpackFP fp₂) = tanimotoDen ref₁ ref₂ := by
    rw [hp1, hp2]; exact hinv.2.2.2.2.2
  have hbound := packed_orFold128_bound fp₁ fp₂
  dsimp only at hbound
  rw [hinter, hpop1, hpop2, ← he1, ← ho1, ← he2, ← ho2] at hbound
  exact ⟨hpop1, hinter, hnum, hden, hbound⟩

/-! ## 8. Kernel-Verified RDKit `2026.09.3` Reference Test Vectors (Zero Axioms) -/

/-- Exact kernel-checked RDKit `2026.09.3` Morgan reference values for methane (`C`),
    ethane (`CC`), ethanol (`CCO`), and benzene (`c1ccccc1`, radii 0, 1, 2),
    confirming bit-exact alignment between our Lean `BitVec 32` definitions and RDKit. -/
theorem rdkit_reference_vectors_exact :
    rdkitInitInv 6#32 4#32 4#32 0#32 0#32 false = 2246733040#32 ∧
    rdkitInitInv 6#32 4#32 3#32 0#32 0#32 false = 2246728737#32 ∧
    morganRoundHash 0#32 2246728737#32 [(rdkitBondSingle, 2246728737#32)] = 3545175291#32 ∧
    rdkitInitInv 6#32 3#32 1#32 0#32 0#32 true = 3218693969#32 ∧
    morganRoundHash 0#32 3218693969#32
      [(rdkitBondAromatic, 3218693969#32), (rdkitBondAromatic, 3218693969#32)] = 98513984#32 ∧
    morganRoundHash 1#32 98513984#32
      [(rdkitBondAromatic, 98513984#32), (rdkitBondAromatic, 98513984#32)] = 2763854213#32 ∧
    morganRoundHash 0#32 2245384272#32
      [(rdkitBondSingle, 2246728737#32), (rdkitBondSingle, 864662311#32)] = 4018048386#32 := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

end ApproxMces
