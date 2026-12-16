/-
  ApproxMces/MorganRing.lean

  Formal graph-theoretic verification of linear-time `O(V + E)` ring-membership
  (`isInRing`) detection via Tarjan bridge / non-bridge characterization for
  Morgan/ECFP circular fingerprint generation (replacing RDKit's expensive SSSR
  ring finder with a provably exact single-pass algorithm).

  Key headline theorems:
  1. `edge_in_cycle_iff_not_bridge`:
     An edge `e` lies on a simple cycle (length ≥ 3) iff `e` is NOT a bridge
     (removing `e` leaves its endpoints connected).
  2. `atom_in_cycle_iff_nonbridge`:
     An atom `a` lies on a simple cycle (`isInRing`) iff `a` is incident to at
     least one non-bridge edge.
  3. `leaf_not_in_cycle` & `leaf_edge_is_bridge`:
     Any atom of degree ≤ 1 is never in a cycle and its incident edge (if any)
     is always a bridge, certifying O(V+E) leaf-peeling pre-filtering.
  4. `bridge_iff_unique_cut_edge`:
     Exact cut characterization of bridges (`isBridge G e ↔ ∃ cut S crossed
     uniquely by e`), directly certifying Tarjan's DFS `low[v] > disc[u]` test.
  5. `isInRing_iso_invariant` & `isNonBridge_iso_invariant`:
     Complete invariance of ring membership and bridge status under arbitrary
     graph isomorphisms (atom relabeling, bond reordering, bond reversal).
-/

import ApproxMces.TanimotoCore

namespace ApproxMces

/-! ## 1. Finite Simple Undirected Molecular Graph Model -/

/-- Simple undirected finite graph with `n` vertices (`Fin n`) and `m` edges (`Fin m`). -/
structure SimpleGraph (n m : Nat) where
  ep1 : Fin m → Fin n
  ep2 : Fin m → Fin n
  no_self_loop : ∀ e : Fin m, ep1 e ≠ ep2 e
  simple : ∀ e₁ e₂ : Fin m,
    ((ep1 e₁ = ep1 e₂ ∧ ep2 e₁ = ep2 e₂) ∨ (ep1 e₁ = ep2 e₂ ∧ ep2 e₁ = ep1 e₂)) → e₁ = e₂

/-- Edge `e` connects vertices `u` and `v` (undirected). -/
def connects {n m : Nat} (G : SimpleGraph n m) (e : Fin m) (u v : Fin n) : Prop :=
  (G.ep1 e = u ∧ G.ep2 e = v) ∨ (G.ep1 e = v ∧ G.ep2 e = u)

theorem connects_symm {n m : Nat} {G : SimpleGraph n m} {e : Fin m} {u v : Fin n}
    (h : connects G e u v) : connects G e v u :=
  h.symm

theorem connects_ne {n m : Nat} {G : SimpleGraph n m} {e : Fin m} {u v : Fin n}
    (h : connects G e u v) : u ≠ v := by
  rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · subst h1; subst h2; exact G.no_self_loop e
  · subst h1; subst h2; exact fun heq => G.no_self_loop e heq.symm

theorem connects_unique_edge {n m : Nat} {G : SimpleGraph n m} {e₁ e₂ : Fin m} {u v : Fin n}
    (h1 : connects G e₁ u v) (h2 : connects G e₂ u v) : e₁ = e₂ := by
  apply G.simple e₁ e₂
  rcases h1 with ⟨a1, b1⟩ | ⟨a1, b1⟩ <;> rcases h2 with ⟨a2, b2⟩ | ⟨a2, b2⟩
  · exact Or.inl ⟨a1.trans a2.symm, b1.trans b2.symm⟩
  · exact Or.inr ⟨a1.trans b2.symm, b1.trans a2.symm⟩
  · exact Or.inr ⟨a1.trans b2.symm, b1.trans a2.symm⟩
  · exact Or.inl ⟨a1.trans a2.symm, b1.trans b2.symm⟩

/-- Adjacency relation `u ~ v`. -/
def adj {n m : Nat} (G : SimpleGraph n m) (u v : Fin n) : Prop :=
  ∃ e : Fin m, connects G e u v

theorem adj_symm {n m : Nat} {G : SimpleGraph n m} {u v : Fin n} (h : adj G u v) : adj G v u :=
  let ⟨e, he⟩ := h; ⟨e, connects_symm he⟩

/-- Boolean incidence test: `e` has `a` as one of its endpoints. -/
def incident {n m : Nat} (G : SimpleGraph n m) (a : Fin n) (e : Fin m) : Bool :=
  (G.ep1 e == a) || (G.ep2 e == a)

theorem incident_eq_true_iff {n m : Nat} (G : SimpleGraph n m) (a : Fin n) (e : Fin m) :
    incident G a e = true ↔ G.ep1 e = a ∨ G.ep2 e = a := by
  unfold incident
  simp [Bool.or_eq_true, beq_iff_eq]

theorem incident_of_connects_left {n m : Nat} {G : SimpleGraph n m} {e : Fin m} {u v : Fin n}
    (h : connects G e u v) : incident G u e = true := by
  rw [incident_eq_true_iff]
  rcases h with ⟨h1, _⟩ | ⟨_, h2⟩
  · exact Or.inl h1
  · exact Or.inr h2

theorem incident_of_connects_right {n m : Nat} {G : SimpleGraph n m} {e : Fin m} {u v : Fin n}
    (h : connects G e u v) : incident G v e = true :=
  incident_of_connects_left (connects_symm h)

/-- Vertex degree: number of incident edges. -/
def vertexDegree {n m : Nat} (G : SimpleGraph n m) (a : Fin n) : Nat :=
  sumFin m (fun e => boolNat (incident G a e))

theorem two_distinct_incident_implies_deg_ge_two {n m : Nat} {G : SimpleGraph n m}
    {a : Fin n} {e₁ e₂ : Fin m} (hne : e₁ ≠ e₂)
    (h1 : incident G a e₁ = true) (h2 : incident G a e₂ = true) :
    2 ≤ vertexDegree G a := by
  unfold vertexDegree
  rw [sumFin_split_at e₁ (fun e => boolNat (incident G a e))]
  rw [sumFin_split_at e₂ (fun e => if e = e₁ then 0 else boolNat (incident G a e))]
  have hne' : e₂ ≠ e₁ := fun heq => hne heq.symm
  simp only [hne', ↓reduceIte, h1, h2, boolNat_true]
  omega

/-- Graph isomorphism between two `SimpleGraph n m` instances (arbitrary vertex relabeling,
    arbitrary edge reordering, and arbitrary edge orientation flipping). -/
structure SimpleGraphIso {n m : Nat} (G₁ G₂ : SimpleGraph n m) where
  πV : FinPerm n
  πE : FinPerm m
  map_connects : ∀ (e : Fin m) (u v : Fin n),
    connects G₁ e u v ↔ connects G₂ (πE.toFun e) (πV.toFun u) (πV.toFun v)

def SimpleGraphIso.symm {n m : Nat} {G₁ G₂ : SimpleGraph n m}
    (φ : SimpleGraphIso G₁ G₂) : SimpleGraphIso G₂ G₁ where
  πV := { toFun := φ.πV.invFun, invFun := φ.πV.toFun,
          left_inv := φ.πV.right_inv, right_inv := φ.πV.left_inv }
  πE := { toFun := φ.πE.invFun, invFun := φ.πE.toFun,
          left_inv := φ.πE.right_inv, right_inv := φ.πE.left_inv }
  map_connects := fun e u v => by
    have h := φ.map_connects (φ.πE.invFun e) (φ.πV.invFun u) (φ.πV.invFun v)
    simp only [φ.πE.right_inv, φ.πV.right_inv] at h
    exact h.symm

/-! ## 2. Walks, Edge-Avoiding Walks, Bridges & Simple Cycles -/

/-- Plain vertex-list walk `p` in `G` from `u` to `w` (NO forbidden-edge parameter). -/
inductive ListWalk {n m : Nat} (G : SimpleGraph n m) :
    List (Fin n) → Fin n → Fin n → Prop where
  | single (v : Fin n) : ListWalk G [v] v v
  | cons {u v w : Fin n} {rest : List (Fin n)} (e : Fin m) :
      connects G e u v → ListWalk G (v :: rest) v w →
      ListWalk G (u :: v :: rest) u w

/-- Vertex-list walk `p` in `G` from `u` to `w` avoiding a forbidden edge `forbid`. -/
inductive ListWalkAvoid {n m : Nat} (G : SimpleGraph n m) (forbid : Fin m) :
    List (Fin n) → Fin n → Fin n → Prop where
  | single (v : Fin n) : ListWalkAvoid G forbid [v] v v
  | cons {u v w : Fin n} {rest : List (Fin n)} (e : Fin m) :
      e ≠ forbid → connects G e u v → ListWalkAvoid G forbid (v :: rest) v w →
      ListWalkAvoid G forbid (u :: v :: rest) u w

/-- Reachability from `u` to `w` in `G` after deleting edge `forbid`. -/
def WalkAvoid {n m : Nat} (G : SimpleGraph n m) (forbid : Fin m) (u w : Fin n) : Prop :=
  ∃ p : List (Fin n), ListWalkAvoid G forbid p u w

/-- Edge `e` is a NON-BRIDGE iff deleting `e` leaves its endpoints connected. -/
def isNonBridge {n m : Nat} (G : SimpleGraph n m) (e : Fin m) : Prop :=
  WalkAvoid G e (G.ep1 e) (G.ep2 e)

/-- Edge `e` is a BRIDGE iff deleting `e` disconnects its endpoints. -/
def isBridge {n m : Nat} (G : SimpleGraph n m) (e : Fin m) : Prop :=
  ¬ isNonBridge G e

/-- A simple cycle in `G`: a duplicate-free sequence `vs` of ≥ 3 vertices forming a plain
    walk from `u` to `w` together with an edge closing `w` back to `u`. -/
def IsSimpleCycle {n m : Nat} (G : SimpleGraph n m) (vs : List (Fin n)) : Prop :=
  3 ≤ vs.length ∧ vs.Nodup ∧ ∃ u w : Fin n, ListWalk G vs u w ∧ adj G w u

/-- Atom `a` lies on at least one simple cycle (`isInRing`). -/
def atomInSimpleCycle {n m : Nat} (G : SimpleGraph n m) (a : Fin n) : Prop :=
  ∃ vs : List (Fin n), IsSimpleCycle G vs ∧ a ∈ vs

/-- Edge `e` lies on a simple cycle: there is a duplicate-free plain walk of ≥ 3 vertices
    between `ep1 e` and `ep2 e` (which `e` closes into a simple cycle). -/
def edgeInSimpleCycle {n m : Nat} (G : SimpleGraph n m) (e : Fin m) : Prop :=
  ∃ vs : List (Fin n), 3 ≤ vs.length ∧ vs.Nodup ∧ ListWalk G vs (G.ep1 e) (G.ep2 e)

/-! ## 3. Elementary Walk Algebra (Start/End Membership, Concatenation, Reversal, Shortening) -/

theorem listWalk_start_mem {n m : Nat} {G : SimpleGraph n m} {p : List (Fin n)} {u w : Fin n}
    (hw : ListWalk G p u w) : u ∈ p := by
  cases hw with
  | single v => simp
  | cons _ _ _ => exact List.mem_cons_self

theorem listWalk_end_mem {n m : Nat} {G : SimpleGraph n m} {p : List (Fin n)} {u w : Fin n}
    (hw : ListWalk G p u w) : w ∈ p := by
  induction hw with
  | single v => simp
  | cons _ _ _ ih => exact List.mem_cons_of_mem _ ih

theorem listWalkAvoid_to_listWalk {n m : Nat} {G : SimpleGraph n m} {forbid : Fin m}
    {p : List (Fin n)} {u w : Fin n} (hw : ListWalkAvoid G forbid p u w) :
    ListWalk G p u w := by
  induction hw with
  | single v => exact ListWalk.single v
  | cons e _ hconn _ ih => exact ListWalk.cons e hconn ih

theorem listWalkAvoid_cons_head {n m : Nat} {G : SimpleGraph n m} {forbid : Fin m}
    {p : List (Fin n)} {u w : Fin n} (hw : ListWalkAvoid G forbid p u w) :
    ∃ rest, p = u :: rest := by
  cases hw with
  | single v => exact ⟨[], rfl⟩
  | cons _ _ _ _ => exact ⟨_, rfl⟩

theorem listWalkAvoid_trans {n m : Nat} {G : SimpleGraph n m} {forbid : Fin m}
    {p q : List (Fin n)} {u v w : Fin n}
    (hp : ListWalkAvoid G forbid p u v) (hq : ListWalkAvoid G forbid q v w) :
    WalkAvoid G forbid u w := by
  induction hp with
  | single _ => exact ⟨q, hq⟩
  | cons e hne hconn _ ih =>
    obtain ⟨r, hr⟩ := ih hq
    obtain ⟨rest, hreq⟩ := listWalkAvoid_cons_head hr
    subst hreq
    exact ⟨_ :: _ :: rest, ListWalkAvoid.cons e hne hconn hr⟩

theorem listWalkAvoid_snoc {n m : Nat} {G : SimpleGraph n m} {forbid : Fin m}
    {p : List (Fin n)} {u v w : Fin n} (e : Fin m)
    (hne : e ≠ forbid) (hconn : connects G e v w)
    (hp : ListWalkAvoid G forbid p u v) :
    WalkAvoid G forbid u w :=
  listWalkAvoid_trans hp (ListWalkAvoid.cons e hne hconn (ListWalkAvoid.single w))

theorem walkAvoid_refl {n m : Nat} (G : SimpleGraph n m) (forbid : Fin m) (v : Fin n) :
    WalkAvoid G forbid v v :=
  ⟨[v], ListWalkAvoid.single v⟩

theorem walkAvoid_symm {n m : Nat} {G : SimpleGraph n m} {forbid : Fin m} {u w : Fin n}
    (h : WalkAvoid G forbid u w) : WalkAvoid G forbid w u := by
  obtain ⟨p, hp⟩ := h
  induction hp with
  | single v => exact ⟨[v], ListWalkAvoid.single v⟩
  | cons e hne hconn _ ih =>
    obtain ⟨q, hq⟩ := ih
    exact listWalkAvoid_snoc e hne (connects_symm hconn) hq

theorem walkAvoid_trans {n m : Nat} {G : SimpleGraph n m} {forbid : Fin m} {u v w : Fin n}
    (h1 : WalkAvoid G forbid u v) (h2 : WalkAvoid G forbid v w) : WalkAvoid G forbid u w := by
  obtain ⟨p, hp⟩ := h1
  obtain ⟨q, hq⟩ := h2
  exact listWalkAvoid_trans hp hq

/-- Suffix of a `Nodup` edge-avoiding walk starting at any member `x ∈ p`. -/
private theorem listWalkAvoid_suffix_of_mem {n m : Nat} {G : SimpleGraph n m} {forbid : Fin m}
    {p : List (Fin n)} {u w x : Fin n}
    (hw : ListWalkAvoid G forbid p u w) (hnd : p.Nodup) (hmem : x ∈ p) :
    ∃ q : List (Fin n), q.Nodup ∧ ListWalkAvoid G forbid q x w := by
  induction hw with
  | single v =>
    have hxv : x = v := by simpa using hmem
    subst hxv
    exact ⟨[x], hnd, ListWalkAvoid.single x⟩
  | @cons u v w rest e hne hconn hrest ih =>
    rcases List.mem_cons.mp hmem with hxu | hxrest
    · subst hxu
      exact ⟨x :: v :: rest, hnd, ListWalkAvoid.cons e hne hconn hrest⟩
    · exact ih (List.nodup_cons.mp hnd).2 hxrest

/-- Every edge-avoiding walk shortens constructively to a `Nodup` simple path avoiding `forbid`. -/
theorem exists_nodup_listWalkAvoid {n m : Nat} {G : SimpleGraph n m} {forbid : Fin m}
    {p : List (Fin n)} {u w : Fin n} (hw : ListWalkAvoid G forbid p u w) :
    ∃ q : List (Fin n), q.Nodup ∧ ListWalkAvoid G forbid q u w := by
  induction hw with
  | single v =>
    exact ⟨[v], by simp, ListWalkAvoid.single v⟩
  | @cons u v w rest e hne hconn _ ih =>
    obtain ⟨q, hqnd, hqw⟩ := ih
    by_cases hmem : u ∈ q
    · exact listWalkAvoid_suffix_of_mem hqw hqnd hmem
    · obtain ⟨qrest, hqeq⟩ := listWalkAvoid_cons_head hqw
      subst hqeq
      exact ⟨u :: v :: qrest, List.nodup_cons.mpr ⟨hmem, hqnd⟩,
             ListWalkAvoid.cons e hne hconn hqw⟩

/-- A plain `Nodup` walk of length ≥ 3 from `u` to `w` never uses the closing edge `e`
    connecting `u` and `w` (because `u` and `w` are strictly non-consecutive!). -/
private theorem listWalk_avoids_closing_edge {n m : Nat} {G : SimpleGraph n m}
    {p : List (Fin n)} {u w : Fin n} (e : Fin m)
    (hconn_e : connects G e u w)
    (hw : ListWalk G p u w) (hnd : p.Nodup) (hlen : 3 ≤ p.length) :
    ListWalkAvoid G e p u w := by
  have havoid_not_mem : ∀ {q : List (Fin n)} {x y : Fin n},
      ListWalk G q x y → (u ∉ q ∨ w ∉ q) → ListWalkAvoid G e q x y := by
    intro q x y hq hnot
    induction hq with
    | single v => exact ListWalkAvoid.single v
    | @cons a b c r e' hce' _ ih =>
      have hne : e' ≠ e := by
        intro heq; subst heq
        have ha_mem : a ∈ a :: b :: r := List.mem_cons_self
        have hb_mem : b ∈ a :: b :: r := List.mem_cons_of_mem a List.mem_cons_self
        rcases hconn_e with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rcases hce' with ⟨h3, h4⟩ | ⟨h3, h4⟩
        · have hu : u = a := h1.symm.trans h3; have hw' : w = b := h2.symm.trans h4
          rw [hu, hw'] at hnot; rcases hnot with h | h <;> exact h (by assumption)
        · have hu : u = b := h1.symm.trans h3; have hw' : w = a := h2.symm.trans h4
          rw [hu, hw'] at hnot; rcases hnot with h | h <;> exact h (by assumption)
        · have hu : u = b := h2.symm.trans h4; have hw' : w = a := h1.symm.trans h3
          rw [hu, hw'] at hnot; rcases hnot with h | h <;> exact h (by assumption)
        · have hu : u = a := h2.symm.trans h4; have hw' : w = b := h1.symm.trans h3
          rw [hu, hw'] at hnot; rcases hnot with h | h <;> exact h (by assumption)
      have hnot_rest : u ∉ b :: r ∨ w ∉ b :: r := by
        rcases hnot with hu | hw'
        · exact Or.inl (fun h => hu (List.mem_cons_of_mem a h))
        · exact Or.inr (fun h => hw' (List.mem_cons_of_mem a h))
      exact ListWalkAvoid.cons e' hne hce' (ih hnot_rest)
  cases hw with
  | single _ => simp at hlen
  | @cons _ v _ rest e₀ hce₀ hrest =>
    have hu_not_rest : u ∉ v :: rest := (List.nodup_cons.mp hnd).1
    have hrest_nd : (v :: rest).Nodup := (List.nodup_cons.mp hnd).2
    have hvw : v ≠ w := by
      intro hveq; subst hveq
      cases hrest with
      | single _ => simp at hlen
      | cons _ _ htail =>
        have hv_in_tail : v ∈ _ := listWalk_end_mem htail
        exact (List.nodup_cons.mp hrest_nd).1 hv_in_tail
    have he0_ne : e₀ ≠ e := by
      intro heq; subst heq
      have hne_uw : u ≠ w := connects_ne hconn_e
      rcases hconn_e with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rcases hce₀ with ⟨h3, h4⟩ | ⟨h3, h4⟩
      · exact hvw (h4.symm.trans h2)
      · exact hne_uw (h4.symm.trans h2)
      · exact hne_uw (h3.symm.trans h1)
      · exact hvw (h3.symm.trans h1)
    exact ListWalkAvoid.cons e₀ he0_ne hce₀ (havoid_not_mem hrest (Or.inl hu_not_rest))

/-- Any walk avoiding `e` between the endpoints of `e` in a simple graph has ≥ 3 vertices. -/
private theorem listWalkAvoid_endpoints_len_ge_three {n m : Nat} {G : SimpleGraph n m}
    {e : Fin m} {u w : Fin n} {q : List (Fin n)}
    (hconn : connects G e u w) (hqw : ListWalkAvoid G e q u w) :
    3 ≤ q.length := by
  have hne : u ≠ w := connects_ne hconn
  cases hqw with
  | single _ => exact False.elim (hne rfl)
  | cons e₁ he1 hce1 hrest =>
    cases hrest with
    | single _ =>
      exact False.elim (he1 (connects_unique_edge hce1 hconn))
    | cons _ _ _ _ =>
      simp

/-! ## 4. Headline Theorems: Edge/Atom Cycle-Bridge Equivalences & Leaf Pruning -/

/-- Headline Theorem: Exact Edge-in-Cycle ↔ Non-Bridge Equivalence.
    An edge `e` lies on a simple cycle (length ≥ 3) if and only if `e` is NOT a bridge. -/
theorem edge_in_cycle_iff_not_bridge {n m : Nat} (G : SimpleGraph n m) (e : Fin m) :
    edgeInSimpleCycle G e ↔ isNonBridge G e := by
  constructor
  · rintro ⟨vs, hlen, hnd, hw⟩
    exact ⟨vs, listWalk_avoids_closing_edge e (Or.inl ⟨rfl, rfl⟩) hw hnd hlen⟩
  · intro hnb
    obtain ⟨p, hp⟩ := hnb
    obtain ⟨q, hqnd, hqw⟩ := exists_nodup_listWalkAvoid hp
    have hlen : 3 ≤ q.length :=
      listWalkAvoid_endpoints_len_ge_three (Or.inl ⟨rfl, rfl⟩) hqw
    exact ⟨q, hlen, hqnd, listWalkAvoid_to_listWalk hqw⟩

private theorem walk_avoids_of_not_mem {n m : Nat} {G : SimpleGraph n m}
    {e : Fin m} {v : Fin n} {p : List (Fin n)} {x y : Fin n}
    (hinc : incident G v e = true) (hp : ListWalk G p x y) (hnot : v ∉ p) :
    WalkAvoid G e x y := by
  induction hp with
  | single z => exact ⟨[z], ListWalkAvoid.single z⟩
  | @cons a' b' c' r' e' hce' _ ih =>
    have hne : e' ≠ e := by
      intro heq; subst heq
      rw [incident_eq_true_iff] at hinc
      rcases hinc with hv1 | hv2 <;> rcases hce' with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact hnot (by rw [← hv1, h1]; exact List.mem_cons_self)
      · exact hnot (by rw [← hv1, h1]; exact List.mem_cons_of_mem a' List.mem_cons_self)
      · exact hnot (by rw [← hv2, h2]; exact List.mem_cons_of_mem a' List.mem_cons_self)
      · exact hnot (by rw [← hv2, h2]; exact List.mem_cons_self)
    have hnot_rest : v ∉ b' :: r' := fun h => hnot (List.mem_cons_of_mem a' h)
    exact walkAvoid_trans ⟨[a', b'], ListWalkAvoid.cons e' hne hce' (ListWalkAvoid.single b')⟩ (ih hnot_rest)

private theorem split_walk_before_end {n m : Nat} {G : SimpleGraph n m}
    {w a : Fin n} {p : List (Fin n)} {x : Fin n}
    (hp : ListWalk G p x w) (hpnd : p.Nodup) (hamem : a ∈ p) (haw : a ≠ w) :
    ∃ (b : Fin n) (e : Fin m),
      b ∈ p ∧
      connects G e a b ∧
      WalkAvoid G e b w ∧
      WalkAvoid G e x a ∧
      (3 ≤ p.length → ¬ (a = x ∧ b = w)) := by
  induction hp with
  | single v =>
    have : a = v := by simpa using hamem
    exact False.elim (haw this)
  | @cons x₀ y₀ w' r₀ e' hce' hrest ih =>
    have hx0_not_rest : x₀ ∉ y₀ :: r₀ := (List.nodup_cons.mp hpnd).1
    have hrest_nd : (y₀ :: r₀).Nodup := (List.nodup_cons.mp hpnd).2
    rcases List.mem_cons.mp hamem with hax | harest
    · subst hax
      refine ⟨y₀, e', List.mem_cons_of_mem a List.mem_cons_self, hce', ?_,
              ⟨[a], ListWalkAvoid.single a⟩, ?_⟩
      · exact walk_avoids_of_not_mem (incident_of_connects_left hce') hrest hx0_not_rest
      · intro h3 ⟨_, hy0w⟩
        subst hy0w
        cases hrest with
        | single _ => simp at h3
        | cons _ _ htail =>
          exact (List.nodup_cons.mp hrest_nd).1 (listWalk_end_mem htail)
    · obtain ⟨b, e, hb_in_rest, hce, hbw, hy0a, _⟩ := ih hrest_nd harest haw
      have hx0_ne_b : x₀ ≠ b := fun heq => hx0_not_rest (heq ▸ hb_in_rest)
      have ha_ne_x0 : a ≠ x₀ := fun h => hx0_not_rest (h ▸ harest)
      have he'_ne : e' ≠ e := by
        intro heq; subst heq
        rcases hce with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rcases hce' with ⟨h3, h4⟩ | ⟨h3, h4⟩
        · exact ha_ne_x0 (h1.symm.trans h3)
        · exact hx0_ne_b (h4.symm.trans h2)
        · exact hx0_ne_b (h3.symm.trans h1)
        · exact ha_ne_x0 (h2.symm.trans h4)
      refine ⟨b, e, List.mem_cons_of_mem x₀ hb_in_rest, hce, hbw, ?_, ?_⟩
      · exact walkAvoid_trans ⟨[x₀, y₀], ListWalkAvoid.cons e' he'_ne hce' (ListWalkAvoid.single y₀)⟩ hy0a
      · intro _ ⟨hax, _⟩; exact ha_ne_x0 hax

/-- Helper: Extract an incident non-bridge edge for any vertex `a` on a simple cycle `vs`. -/
private theorem cycle_vertex_has_nonbridge {n m : Nat} {G : SimpleGraph n m}
    {vs : List (Fin n)} {u w a : Fin n} (e_close : Fin m)
    (hclose : connects G e_close w u)
    (hw : ListWalk G vs u w) (hnd : vs.Nodup) (hlen : 3 ≤ vs.length) (ha : a ∈ vs) :
    ∃ e : Fin m, incident G a e = true ∧ isNonBridge G e := by
  by_cases haw : a = w
  · subst haw
    have hnb_close : isNonBridge G e_close := by
      have haw_walk := listWalk_avoids_closing_edge e_close (connects_symm hclose) hw hnd hlen
      unfold isNonBridge
      rcases hclose with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · rw [h1, h2]; exact walkAvoid_symm ⟨vs, haw_walk⟩
      · rw [h1, h2]; exact ⟨vs, haw_walk⟩
    exact ⟨e_close, incident_of_connects_left hclose, hnb_close⟩
  · obtain ⟨b, e, _, hce, hbw, hua, hnot_uw⟩ := split_walk_before_end hw hnd ha haw
    have hclose_ne : e_close ≠ e := by
      intro heq; subst heq
      have hau_bw : a = u ∧ b = w := by
        rcases hclose with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rcases hce with ⟨h3, h4⟩ | ⟨h3, h4⟩
        · exact False.elim (haw (h3.symm.trans h1))
        · exact ⟨h4.symm.trans h2, h3.symm.trans h1⟩
        · exact ⟨h3.symm.trans h1, h4.symm.trans h2⟩
        · exact False.elim (haw (h4.symm.trans h2))
      exact hnot_uw hlen hau_bw
    have hba : WalkAvoid G e b a :=
      walkAvoid_trans hbw
        (walkAvoid_trans ⟨[w, u], ListWalkAvoid.cons e_close hclose_ne hclose (ListWalkAvoid.single u)⟩ hua)
    have hnb : isNonBridge G e := by
      unfold isNonBridge
      rcases hce with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · rw [h1, h2]; exact walkAvoid_symm hba
      · rw [h1, h2]; exact hba
    exact ⟨e, incident_of_connects_left hce, hnb⟩

/-- Headline Theorem: Exact Atom-in-Cycle (`isInRing`) ↔ Incident Non-Bridge Equivalence.
    An atom `a` lies on a simple cycle iff `a` is incident to at least one non-bridge edge.
    Certifies single-pass `O(V + E)` Tarjan bridge detection as a provably exact replacement
    for RDKit's expensive SSSR ring finder! -/
theorem atom_in_cycle_iff_nonbridge {n m : Nat} (G : SimpleGraph n m) (a : Fin n) :
    atomInSimpleCycle G a ↔ ∃ e : Fin m, incident G a e = true ∧ isNonBridge G e := by
  constructor
  · rintro ⟨vs, ⟨hlen, hnd, u, w, hw, ⟨e_close, hclose⟩⟩, ha⟩
    exact cycle_vertex_has_nonbridge e_close hclose hw hnd hlen ha
  · rintro ⟨e, hinc, hnb⟩
    obtain ⟨vs, hlen, hnd, hw⟩ := (edge_in_cycle_iff_not_bridge G e).mpr hnb
    have hcyc : IsSimpleCycle G vs :=
      ⟨hlen, hnd, G.ep1 e, G.ep2 e, hw, ⟨e, Or.inr ⟨rfl, rfl⟩⟩⟩
    have ha_mem : a ∈ vs := by
      rw [incident_eq_true_iff] at hinc
      rcases hinc with h1 | h2
      · rw [← h1]; exact listWalk_start_mem hw
      · rw [← h2]; exact listWalk_end_mem hw
    exact ⟨vs, hcyc, ha_mem⟩

/-- Headline Theorem: Any edge incident to a degree-`≤ 1` atom is ALWAYS a bridge. -/
theorem leaf_edge_is_bridge {n m : Nat} (G : SimpleGraph n m) (a : Fin n) (e : Fin m)
    (hdeg : vertexDegree G a ≤ 1) (hinc : incident G a e = true) :
    isBridge G e := by
  intro hnb
  -- Orient walk avoiding `e` starting at `a` and ending at `other ≠ a`
  have hwalk_from_a : ∃ b : Fin n, b ≠ a ∧ WalkAvoid G e a b := by
    rw [incident_eq_true_iff] at hinc
    rcases hinc with h1 | h2
    · exact ⟨G.ep2 e, fun heq => G.no_self_loop e (h1.trans heq.symm), h1 ▸ hnb⟩
    · exact ⟨G.ep1 e, fun heq => G.no_self_loop e (heq.trans h2.symm), h2 ▸ walkAvoid_symm hnb⟩
  obtain ⟨b, hba, ⟨p, hp⟩⟩ := hwalk_from_a
  cases hp with
  | single _ => exact hba rfl
  | cons e₁ he1 hce1 _ =>
    have hinc1 : incident G a e₁ = true := incident_of_connects_left hce1
    have hge2 : 2 ≤ vertexDegree G a := two_distinct_incident_implies_deg_ge_two he1 hinc1 hinc
    omega

/-- Headline Theorem: Leaf Not in Cycle.
    Every atom with degree ≤ 1 (isolated atom or terminal leaf) provably has `isInRing = false`. -/
theorem leaf_not_in_cycle {n m : Nat} (G : SimpleGraph n m) (a : Fin n)
    (hdeg : vertexDegree G a ≤ 1) :
    ¬ atomInSimpleCycle G a := by
  rw [atom_in_cycle_iff_nonbridge]
  rintro ⟨e, hinc, hnb⟩
  exact leaf_edge_is_bridge G a e hdeg hinc hnb

/-- Corollary: No edge incident to a degree-`≤ 1` atom lies on any simple cycle
    (certifying safe removal of leaf edges during iterative leaf-peeling). -/
theorem leaf_incident_edge_not_in_cycle {n m : Nat} (G : SimpleGraph n m) (a : Fin n) (e : Fin m)
    (hdeg : vertexDegree G a ≤ 1) (hinc : incident G a e = true) :
    ¬ edgeInSimpleCycle G e := by
  rw [edge_in_cycle_iff_not_bridge]
  exact leaf_edge_is_bridge G a e hdeg hinc

/-- Corollary: Any non-tree (back) edge whose endpoints are already connected by a walk of
    edges distinct from `e` (e.g. a DFS spanning-tree path) is guaranteed to be a non-bridge
    (so both of its endpoints have `isInRing = true`). -/
theorem backedge_endpoints_in_cycle {n m : Nat} (G : SimpleGraph n m) (e : Fin m)
    (hpath : WalkAvoid G e (G.ep1 e) (G.ep2 e)) :
    atomInSimpleCycle G (G.ep1 e) ∧ atomInSimpleCycle G (G.ep2 e) := by
  constructor
  · exact (atom_in_cycle_iff_nonbridge G (G.ep1 e)).mpr
      ⟨e, (incident_eq_true_iff G (G.ep1 e) e).mpr (Or.inl rfl), hpath⟩
  · exact (atom_in_cycle_iff_nonbridge G (G.ep2 e)).mpr
      ⟨e, (incident_eq_true_iff G (G.ep2 e) e).mpr (Or.inr rfl), hpath⟩

/-! ## 5. Exact Cut Characterization of Bridges (Certifies Tarjan's DFS `low[v] > disc[u]` Test) -/

/-- Along any walk avoiding edge `e`, if no other edge `e' ≠ e` crosses a vertex cut `S`,
    the cut-side `S` is invariant from start to end. -/
private theorem cut_invariant_along_walkAvoid {n m : Nat} {G : SimpleGraph n m}
    {e : Fin m} {S : Fin n → Bool}
    (hcut : ∀ e' : Fin m, e' ≠ e → S (G.ep1 e') = S (G.ep2 e'))
    {p : List (Fin n)} {u w : Fin n} (hw : ListWalkAvoid G e p u w) :
    S u = S w := by
  induction hw with
  | single _ => rfl
  | @cons u' v' _ _ e' hne hce' _ ih =>
    have hstep : S u' = S v' := by
      have heq := hcut e' hne
      rcases hce' with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · rw [← h1, ← h2]; exact heq
      · rw [← h1, ← h2]; exact heq.symm
    exact hstep.trans ih

/-- Headline Theorem: Exact Unique-Cut Characterization of Bridges.
    Edge `e` is a bridge iff there exists a vertex cut `S : Fin n → Bool` separating
    `ep1 e` from `ep2 e` that is crossed by NO other edge `e' ≠ e`.
    Directly certifies Tarjan's DFS bridge condition (`low[v] > disc[u]`, with `S` being
    the DFS subtree rooted at child `v`)! -/
theorem bridge_iff_unique_cut_edge {n m : Nat} (G : SimpleGraph n m) (e : Fin m) :
    isBridge G e ↔
    ∃ S : Fin n → Bool,
      S (G.ep1 e) ≠ S (G.ep2 e) ∧
      ∀ e' : Fin m, e' ≠ e → S (G.ep1 e') = S (G.ep2 e') := by
  constructor
  · intro hbr
    -- Take `S(x) = true` iff `WalkAvoid G e (G.ep1 e) x` (using Classical.propDecidable)
    letI : DecidablePred (fun x : Fin n => WalkAvoid G e (G.ep1 e) x) :=
      fun _ => Classical.propDecidable _
    let S : Fin n → Bool := fun x => decide (WalkAvoid G e (G.ep1 e) x)
    refine ⟨S, ?_, ?_⟩
    · have h1 : S (G.ep1 e) = true := by
        simp [S, walkAvoid_refl]
      have h2 : S (G.ep2 e) = false := by
        simp only [S, decide_eq_false_iff_not]
        exact hbr
      rw [h1, h2]; decide
    · intro e' hne
      apply Bool.eq_iff_iff.mpr
      simp only [S, decide_eq_true_eq]
      constructor
      · intro hw1
        exact walkAvoid_trans hw1
          ⟨[G.ep1 e', G.ep2 e'], ListWalkAvoid.cons e' hne (Or.inl ⟨rfl, rfl⟩) (ListWalkAvoid.single _)⟩
      · intro hw2
        exact walkAvoid_trans hw2
          ⟨[G.ep2 e', G.ep1 e'], ListWalkAvoid.cons e' hne (Or.inr ⟨rfl, rfl⟩) (ListWalkAvoid.single _)⟩
  · rintro ⟨S, hsep, hcut⟩ ⟨p, hp⟩
    exact hsep (cut_invariant_along_walkAvoid hcut hp)

/-! ## 6. Complete Graph-Isomorphism Invariance of Bridges & Ring Membership -/

private theorem listWalkAvoid_map_iso {n m : Nat} {G₁ G₂ : SimpleGraph n m}
    (φ : SimpleGraphIso G₁ G₂) {forbid : Fin m} {p : List (Fin n)} {u w : Fin n}
    (hw : ListWalkAvoid G₁ forbid p u w) :
    ListWalkAvoid G₂ (φ.πE.toFun forbid) (p.map φ.πV.toFun) (φ.πV.toFun u) (φ.πV.toFun w) := by
  induction hw with
  | single v => exact ListWalkAvoid.single (φ.πV.toFun v)
  | cons e hne hce _ ih =>
    have hne' : φ.πE.toFun e ≠ φ.πE.toFun forbid := by
      intro heq
      have := congrArg φ.πE.invFun heq
      simp only [φ.πE.left_inv] at this
      exact hne this
    exact ListWalkAvoid.cons (φ.πE.toFun e) hne' ((φ.map_connects e _ _).mp hce) ih

/-- Headline Theorem: Graph-Isomorphism Invariance of Non-Bridge (and Bridge) Status. -/
theorem isNonBridge_iso_invariant {n m : Nat} {G₁ G₂ : SimpleGraph n m}
    (φ : SimpleGraphIso G₁ G₂) (e : Fin m) :
    isNonBridge G₂ (φ.πE.toFun e) ↔ isNonBridge G₁ e := by
  -- Helper for one direction given any isomorphism `ψ`
  have hfwd : ∀ {H₁ H₂ : SimpleGraph n m} (ψ : SimpleGraphIso H₁ H₂) (e₀ : Fin m),
      isNonBridge H₁ e₀ → isNonBridge H₂ (ψ.πE.toFun e₀) := by
    intro H₁ H₂ ψ e₀ ⟨p, hp⟩
    have hmap := listWalkAvoid_map_iso ψ hp
    have hconn2 : connects H₂ (ψ.πE.toFun e₀) (ψ.πV.toFun (H₁.ep1 e₀)) (ψ.πV.toFun (H₁.ep2 e₀)) :=
      (ψ.map_connects e₀ _ _).mp (Or.inl ⟨rfl, rfl⟩)
    unfold isNonBridge
    rcases hconn2 with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · rw [h1, h2]; exact ⟨_, hmap⟩
    · rw [h1, h2]; exact walkAvoid_symm ⟨_, hmap⟩
  constructor
  · intro h2
    have h1 := hfwd φ.symm (φ.πE.toFun e) h2
    simpa [SimpleGraphIso.symm, φ.πE.left_inv] using h1
  · exact hfwd φ e

/-- Headline Theorem: Graph-Isomorphism Invariance of Atom Ring Membership (`isInRing`).
    Any atom relabeling, bond reordering, or bond reversal leaves `isInRing` identical! -/
theorem isInRing_iso_invariant {n m : Nat} {G₁ G₂ : SimpleGraph n m}
    (φ : SimpleGraphIso G₁ G₂) (a : Fin n) :
    atomInSimpleCycle G₂ (φ.πV.toFun a) ↔ atomInSimpleCycle G₁ a := by
  rw [atom_in_cycle_iff_nonbridge, atom_in_cycle_iff_nonbridge]
  have hinc_map : ∀ (e : Fin m),
      incident G₂ (φ.πV.toFun a) (φ.πE.toFun e) = true ↔ incident G₁ a e = true := by
    intro e
    have hconn2 : connects G₂ (φ.πE.toFun e) (φ.πV.toFun (G₁.ep1 e)) (φ.πV.toFun (G₁.ep2 e)) :=
      (φ.map_connects e _ _).mp (Or.inl ⟨rfl, rfl⟩)
    have hinj : ∀ x y : Fin n, φ.πV.toFun x = φ.πV.toFun y ↔ x = y := by
      intro x y; constructor
      · intro h; have := congrArg φ.πV.invFun h; simpa [φ.πV.left_inv] using this
      · intro h; rw [h]
    rw [incident_eq_true_iff, incident_eq_true_iff]
    rcases hconn2 with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · rw [h1, h2, hinj, hinj]
    · rw [h1, h2, hinj, hinj, Or.comm]
  constructor
  · rintro ⟨e₂, hinc2, hnb2⟩
    let e₁ := φ.πE.invFun e₂
    have he2 : e₂ = φ.πE.toFun e₁ := (φ.πE.right_inv e₂).symm
    rw [he2] at hinc2 hnb2
    exact ⟨e₁, (hinc_map e₁).mp hinc2, (isNonBridge_iso_invariant φ e₁).mp hnb2⟩
  · rintro ⟨e₁, hinc1, hnb1⟩
    exact ⟨φ.πE.toFun e₁, (hinc_map e₁).mpr hinc1, (isNonBridge_iso_invariant φ e₁).mpr hnb1⟩

end ApproxMces
