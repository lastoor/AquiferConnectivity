import RegularImprove.ExecuteFace

/-!
# Exact executable scheduler for multiple triangular faces

Every step enumerates accepted subfaces at all unsettled sites. The program
uses rational arithmetic only. `run_correct` realizes the same
`Regular.Problem.Run` relation used by the bucket proof with identity rank.
This deliberately simple reference implementation does not claim the
linear event bound of a separate reverse-incidence data structure.
-/
namespace Finsler.Execute
open Finsler.Regular Finset

variable {I J : Type*}

/-- `c` already includes the spacing. Under the octant specialization,
its sign-dependent entries are the axis costs on each face, and `b`
is the coefficient of the max norm. -/
structure Table (I J : Type*) where
  interior : List I
  faces : I → List J
  next : I → J → Axis → I
  b : I → J → ℚ
  c : I → J → Axis → ℚ

namespace Table

variable (T : Table I J) [DecidableEq I]

def ready (w : List I) (i : I) (f : J) (s : Mask) : Bool :=
  decide (∀ j ∈ s, T.next i f j ∉ w)

def amount (g : I → ℚ) (i : I) (f : J) (s : Mask) : ℚ :=
  (T.b i f + ∑ j ∈ s, (T.c i f j + g (T.next i f j))) / (s.card : ℚ)

def offers (w : List I) (g : I → ℚ) : List (I × ℚ) :=
  w.flatMap fun i => (T.faces i).flatMap fun f =>
    (masks.filter (T.ready w i f)).map fun s => (i, T.amount g i f s)

def pick (w : List I) (g : I → ℚ) := (T.offers w g).argmin Prod.snd

def tail (w : List I) (i : I) := w.filter (fun j => decide (j ≠ i))

def run : ℕ → List I → (I → ℚ) → List I × (I → ℚ)
  | 0, _, g => ([],g)
  | n+1, w, g =>
    match T.pick w g with
    | none => ([],g)
    | some (i,t) =>
      let res := run n (tail w i) (Function.update g i t)
      (i :: res.1,res.2)

def solve (g : I → ℚ) := T.run T.interior.length T.interior g

/-- A structural condition: one available singleton points forward
from every interior site. Only the proofs use this coordinate. -/
structure Proper : Prop where
  bnn : ∀ i ∈ T.interior, ∀ f ∈ T.faces i, 0 ≤ T.b i f
  cpos : ∀ i ∈ T.interior, ∀ f ∈ T.faces i, ∀ j, 0 < T.c i f j
  escape : ∃ u : I → ℝ, ∀ i ∈ T.interior,
      ∃ f ∈ T.faces i, ∃ j, u i < u (T.next i f j)

noncomputable section
def lift (g : I → ℚ) : I → ℝ := fun i => (g i : ℝ)

def augmented (g : I → ℝ) (i : I) (f : J) (j : Axis) :=
  (T.c i f j : ℝ) + g (T.next i f j)

def problem : Problem I (J × Mask) ℝ ℝ :=
  { interior := T.interior.toFinset
    allowed := fun i z => z.1 ∈ T.faces i ∧ z.2.Nonempty
    uses := fun i z k => ∃ j ∈ z.2, T.next i z.1 j = k
    eval := fun i z g => cost (T.b i z.1) (T.augmented g i z.1) z.2
    rank := id }

theorem offer_eq (g : I → ℚ) (i : I) (f : J) (s : Mask) :
    (T.amount g i f s : ℝ) = T.problem.eval i (f,s) (lift g) := by
  simp [problem, amount, cost, augmented, lift]

theorem enabled_iff {w : Finset I} {i : I} {f : J} {s : Mask} :
    T.problem.Enabled w i (f,s) ↔
      f ∈ T.faces i ∧ s.Nonempty ∧ ∀ j ∈ s, T.next i f j ∉ w := by
  change ((f ∈ T.faces i ∧ s.Nonempty) ∧
    ∀ k, (∃ j ∈ s, T.next i f j = k) → k ∉ w) ↔ _
  constructor
  · rintro ⟨⟨hf,hs⟩,h⟩
    exact ⟨hf,hs,fun j hj => h _ ⟨j,hj,rfl⟩⟩
  · rintro ⟨hf,hs,h⟩
    refine ⟨⟨hf,hs⟩,?_⟩
    rintro _ ⟨j,hj,rfl⟩
    exact h j hj

theorem valid (H : T.Proper) : T.problem.Valid := by
  classical
  constructor
  · rintro i ⟨f,s⟩ _ u v h
    change cost (↑(T.b i f)) (T.augmented u i f) s = cost _ (T.augmented v i f) s
    unfold cost
    congr 2
    apply sum_congr rfl
    intro j hj
    simp only [augmented, h _ ⟨j,hj,rfl⟩]
  · obtain ⟨u,hu⟩ := H.escape
    apply T.problem.accessible_of_progress u
    intro i hi
    obtain ⟨f,hf,j,hj⟩ := hu i (List.mem_toFinset.mp hi)
    refine ⟨(f,{j}),⟨hf,singleton_nonempty _⟩,?_⟩
    rintro _ ⟨k,hk,rfl⟩
    change k ∈ ({j} : Mask) at hk
    rw [mem_singleton.mp hk]
    exact hj
  · rintro i _ W g ⟨⟨f,s⟩,h⟩
    let A := ((T.faces i).toFinset ×ˢ masks.toFinset).filter (T.problem.Enabled W i)
    have all : ∀ a : J × Mask, a ∈ A ↔ T.problem.Enabled W i a := by
      rintro ⟨k,r⟩
      simp [A, T.enabled_iff, masks_complete, and_assoc]
      aesop
    obtain ⟨a,ha,hm⟩ := A.exists_min_image (fun z => T.problem.eval i z g)
      ⟨(f,s),(all _).mpr h⟩
    exact ⟨_,a,⟨(all _).mp ha,fun z hz => hm z ((all _).mpr hz)⟩,rfl⟩
  · exact monotone_id
  · rintro i hi g ⟨f,s⟩ h _ ⟨j,hj,rfl⟩
    have hi' := List.mem_toFinset.mp hi
    obtain ⟨hf,hs,_⟩ := (T.enabled_iff).mp h.1
    have bnn : (0:ℝ) ≤ T.b i f := by exact_mod_cast H.bnn i hi' f hf
    have cpos : (0:ℝ) < T.c i f j := by exact_mod_cast H.cpos i hi' f hf j
    have low := support_bound bnn (T.augmented g i f) hs
      (fun r hr _ => h.2 (f,r) ((T.enabled_iff).mpr
        ⟨hf,hr,fun _ _ => Finset.not_mem_empty _⟩)) hj
    exact lt_of_lt_of_le (lt_add_of_pos_left _ cpos) low

theorem mem_offers {w : List I} {g : I → ℚ} {i : I} {t : ℚ} :
    (i,t) ∈ T.offers w g ↔ i ∈ w.toFinset ∧
      ∃ a, T.problem.Enabled w.toFinset i a ∧ (t:ℝ) = T.problem.eval i a (lift g) := by
  rw [offers, List.mem_flatMap]
  constructor
  · rintro ⟨k,hk,h⟩
    obtain ⟨f,hf,h⟩ := List.mem_flatMap.mp h
    obtain ⟨s,hs,hst⟩ := List.mem_map.mp h
    obtain ⟨hm,hr⟩ := List.mem_filter.mp hs
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj hst
    have ehr : ∀ j ∈ s, T.next k f j ∉ w := of_decide_eq_true hr
    exact ⟨List.mem_toFinset.mpr hk,(f,s),
      T.enabled_iff.mpr ⟨hf,(masks_complete _).mp hm,by simpa using ehr⟩,
      T.offer_eq _ _ _ _⟩
  · rintro ⟨hi,⟨f,s⟩,he,eq⟩
    obtain ⟨hf,hs,hr⟩ := T.enabled_iff.mp he
    refine ⟨i,List.mem_toFinset.mp hi,List.mem_flatMap.mpr ⟨f,hf,
      List.mem_map.mpr ⟨s,List.mem_filter.mpr ⟨(masks_complete _).mpr hs,?_⟩,?_⟩⟩⟩
    · simp [ready] at *
      exact hr
    · rw [← T.offer_eq] at eq
      exact Prod.ext rfl (Rat.cast_injective eq.symm)

theorem pick_real {w : List I} {g : I → ℚ} {i : I} {t : ℚ}
    (hp : T.pick w g = some (i,t)) : T.problem.Pick w.toFinset (lift g) i (t:ℝ) := by
  have hmem : (i,t) ∈ List.argmin Prod.snd (T.offers w g) := hp
  obtain ⟨hi,a,ha,ht⟩ := T.mem_offers.mp (List.argmin_mem hmem)
  have better (k : I) (hk : k ∈ w.toFinset) (z : J × Mask)
      (hz : T.problem.Enabled w.toFinset k z) : (t:ℝ) ≤ T.problem.eval k z (lift g) := by
    have hq := (T.mem_offers (i := k) (t := T.amount g k z.1 z.2) (w := w) (g := g)).mpr
      ⟨hk,z,hz,T.offer_eq g _ _ _⟩
    rw [← T.offer_eq g k z.1 z.2]
    exact_mod_cast (show t ≤ T.amount g k z.1 z.2 from List.le_of_mem_argmin hq hmem)
  refine ⟨hi,⟨a,⟨ha,fun z hz => ht ▸ better i hi z hz⟩,ht.symm⟩,?_⟩
  rintro k hk _ ⟨z,hz,rfl⟩
  exact better k hk z hz.1

theorem pick_none {w : List I} {g : I → ℚ}
    (H : T.Proper) (hw : w.toFinset ⊆ T.problem.interior)
    (hp : T.pick w g = none) : w.toFinset = ∅ := by
  by_contra hne
  obtain ⟨i,hi,⟨f,s⟩,he⟩ :=
    (T.valid H).accessible _ hw (nonempty_iff_ne_empty.mpr hne)
  have hm := (T.mem_offers (w := w) (g := g) (i := i) (t := T.amount g i f s)).mpr
    ⟨hi,(f,s),he,T.offer_eq g _ _ _⟩
  rw [List.argmin_eq_none.mp hp] at hm
  exact List.not_mem_nil hm

theorem tail_eq (w : List I) (i : I) : (tail w i).toFinset = w.toFinset.erase i := by
  ext j
  simp [tail, and_comm]

theorem lift_set (g : I → ℚ) (i : I) (t : ℚ) :
    lift (Function.update g i t) = Function.update (lift g) i (t:ℝ) := by
  funext j
  by_cases e : j = i
  · subst j; simp [lift]
  · simp [Function.update_of_ne e,lift]

theorem run_correct (H : T.Proper) (n : ℕ) (w : List I) (g : I → ℚ)
    (hw : w.toFinset ⊆ T.problem.interior) (hn : w.toFinset.card ≤ n) :
    T.problem.Run w.toFinset (lift g) (T.run n w g).1 (lift (T.run n w g).2) := by
  induction n generalizing w g with
  | zero =>
    have h : w.toFinset = ∅ := card_eq_zero.mp (Nat.eq_zero_of_le_zero hn)
    rw [run, h]
    exact .done _
  | succ n ih =>
    rw [run]
    cases hp : T.pick w g with
    | none =>
      rw [T.pick_none H hw hp]
      exact .done _
    | some q =>
      obtain ⟨i,t⟩ := q
      have h := T.pick_real hp
      refine Problem.Run.step h ?_
      have hw' : (tail w i).toFinset ⊆ T.problem.interior := by
        rw [tail_eq]
        exact Subset.trans (erase_subset _ _) hw
      have hn' : (tail w i).toFinset.card ≤ n := by
        rw [tail_eq]
        have e := card_erase_add_one h.1
        omega
      have ih' := ih _ (Function.update g i t) hw' hn'
      rw [tail_eq, lift_set] at ih'
      exact ih'

theorem solve_correct (H : T.Proper) (g : I → ℚ) :
    T.problem.Run T.problem.interior (lift g) (T.solve g).1 (lift (T.solve g).2) :=
  T.run_correct H _ _ _ (Subset.refl _) (List.toFinset_card_le _)

theorem solution (H : T.Proper) (g : I → ℚ) (u : I → ℝ) :
    T.problem.Solves T.problem.interior (lift g) u ↔ u = lift (T.solve g).2 :=
  (T.solve_correct H g).solution_iff (T.valid H) (Subset.refl _) u

end
end Table
end Finsler.Execute
