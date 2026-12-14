import RegularImprove.ExecuteLocal

/-! # Invariants for an incremental, indexed priority marcher

The spatial plan supplies a constant-time interior test and a reverse
incidence list (possibly with redundancies). The stated assumptions
specify only input geometry, not the values or order of the solution.
-/
namespace Finsler.Execute.Fast
open Finset Finsler.Regular
variable {I : Type*} {N : ℕ} {O : Octants I}

structure Plan (O : Octants I) (N : ℕ) where
  addr : Address I N
  seed : List I
  complete : ∀ i, i ∈ seed ↔ i ∈ O.interior
  active : I → Bool
  inside : ∀ i, active i = true ↔ i ∈ O.interior
  back : I → List I
  reverse : ∀ i ∈ O.interior, ∀ k ∈ O.interior, ∀ j b,
    O.neighbor k j b = i → k ∈ back i

namespace Plan
variable (P : Plan O N)

def live (v : Prices N) (i : I) := P.active i && (P.addr.read v i).isNone

def label (g : I → ℚ) (v : Prices N) (i : I) := (P.addr.read v i).getD (g i)

def propose (g : I → ℚ) (v : Prices N) : I → Option ℚ :=
  candidate O (P.live v) (P.label g v)

def dirty (i : I) := i :: P.back i

def load (g : I → ℚ) : Frontier P.addr :=
  (Frontier.init P.addr).refresh (P.propose g (Vector.replicate N none)) P.seed

def update (g : I → ℚ) (v : Prices N) (q : Frontier P.addr) (i : I) :=
  q.refresh (P.propose g v) (P.dirty i)

variable [DecidableEq I]

structure Current (g : I → ℚ) (W : Finset I) (v : Prices N) (q : Frontier P.addr) : Prop where
  live_ok : ∀ i, P.live v i = true ↔ i ∈ W
  cache : q.Valid
  exact_key : ∀ i, P.addr.read q.keys i = P.propose g v i

omit [DecidableEq I] in
theorem label_nil (g : I → ℚ) : P.label g (Vector.replicate N none) = g := by
  funext k
  simp [label,Address.read_nil]

theorem load_ok (g : I → ℚ) :
    P.Current g O.table.problem.interior (Vector.replicate N none) (P.load g) := by
  have hl (i : I) : P.live (Vector.replicate N none) i = true ↔ i ∈ O.interior := by
    simp [live,Address.read_nil,P.inside]
  refine ⟨fun i => (hl i).trans List.mem_toFinset.symm,
    Frontier.refresh_valid Frontier.init_valid _ _,?_⟩
  intro k
  rw [load, Frontier.refresh_read]
  split
  · rfl
  · rename_i hn
    have h : P.live (Vector.replicate N none) k ≠ true :=
      fun h => hn ((P.complete k).mpr ((hl k).mp h))
    simp [Frontier.init,Address.read_nil,propose,candidate,h]

theorem label_step (g : I → ℚ) (v : Prices N) (i : I) (t : ℚ) :
    P.label g (P.addr.store v i (some t)) = Function.update (P.label g v) i t := by
  funext k
  by_cases e : i = k
  · subst k; simp [label,Address.read_store]
  · simp [label,Address.read_store,e,Function.update_of_ne (Ne.symm e)]

variable {P} {g : I → ℚ} {W : Finset I} {v : Prices N} {q : Frontier P.addr}

theorem Current.inside (h : P.Current g W v q) : W ⊆ O.table.problem.interior := by
  intro i hi
  have h' := (h.live_ok i).mpr hi
  exact List.mem_toFinset.mpr ((P.inside i).mp (Bool.and_eq_true_iff.mp h').1)

theorem Current.persist (h : P.Current g W v q) {i k : I} (hi : i ∈ W) (t : ℚ)
    (hk : k ∉ P.dirty i) :
    P.propose g v k = P.propose g (P.addr.store v i (some t)) k := by
  obtain ⟨hne,hout⟩ := not_or.mp (mt List.mem_cons.mpr hk)
  have he : P.live v k = P.live (P.addr.store v i (some t)) k := by
    rw [live,live,Address.read_store,if_neg (Ne.symm hne)]
  by_cases hl : P.live v k = true
  · have hy : ∀ j b, i ≠ O.neighbor k j b := by
      intro j b e
      exact hout (P.reverse i (List.mem_toFinset.mp (h.inside hi)) k
        (List.mem_toFinset.mp (h.inside ((h.live_ok k).mp hl))) _ _ e.symm)
    exact unchanged O _ _ k he
      (fun j b => by rw [live,live,Address.read_store,if_neg (hy j b)])
      (fun j b => by rw [label,label,Address.read_store,if_neg (hy j b)])
  · simp [propose,candidate, ← he,hl]

theorem Current.step (h : P.Current g W v q) {i : I} (hi : i ∈ W) (t : ℚ) :
    let u := P.addr.store v i (some t)
    P.Current g (W.erase i) u (P.update g u q i) := by
  refine ⟨?_, Frontier.refresh_valid h.cache _ _,?_⟩
  · intro k
    by_cases e : i = k
    · subst k
      simp [live,Address.read_store]
    · rw [mem_erase,and_iff_right (Ne.symm e),← h.live_ok k]
      rw [live,live,Address.read_store,if_neg e]
  · intro k
    rw [update,Frontier.refresh_read]
    split
    · rfl
    · rename_i hk
      exact (h.exact_key k).trans (h.persist hi t hk)

theorem Current.exists (h : P.Current g W v q) {i : I} (hi : i ∈ W) {a : Signs × Mask}
    (ha : O.table.problem.Enabled W i a) : ∃ t, (t,i) ∈ q.tree := by
  obtain ⟨t,ht⟩ := candidate_exists h.live_ok hi ha (P.label g v)
  exact ⟨t,(h.cache i t).mpr ((h.exact_key i).trans ht)⟩

theorem Current.empty (h : P.Current g W v q) (H : O.table.Proper)
    (hn : q.tree.min? = none) : W = ∅ := by
  by_contra hne
  obtain ⟨i,hi,a,ha⟩ :=
    (O.table.valid H).accessible W h.inside (nonempty_iff_ne_empty.mpr hne)
  obtain ⟨t,ht⟩ := h.exists hi ha
  have he := Std.TreeSet.isSome_min?_of_mem ht
  simp [hn] at he

theorem Current.pick (h : P.Current g W v q) {i : I} {t : ℚ}
    (hp : q.tree.min? = some (t,i)) :
    O.table.problem.Pick W (Table.lift (P.label g v)) i (t:ℝ) := by
  obtain ⟨ha,hb⟩ := Frontier.min_bound h.cache hp
  obtain ⟨hi,ht⟩ := candidate_trial (O := O) (g := P.label g v) h.live_ok
    ((h.exact_key i).symm.trans ha)
  refine ⟨hi,ht,?_⟩
  intro k hk s hs
  obtain ⟨a,he,_⟩ := hs
  obtain ⟨u,hu⟩ := h.exists hk he.1
  have hu' := (h.cache k u).mp hu
  have hx := (candidate_trial (O := O) (g := P.label g v) h.live_ok
    ((h.exact_key k).symm.trans hu')).2
  have eq : (u:ℝ) = s := Problem.trial_unique hx ⟨a,he,by assumption⟩
  rw [← eq]
  exact Rat.cast_le.mpr (hb k u hu')

end Plan
end Finsler.Execute.Fast
