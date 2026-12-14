import RegularImprove.ExecuteQueue

/-!
# Reduce eight signed faces to one exact seven-support batch

The max coefficient is sign independent. For each axis, first choose
the cheaper available sign (including the finalized neighbor label).
This single signed face dominates *every* enabled signed support at
the same site, even with arbitrary asymmetric rational coefficients.
-/
namespace Finsler.Execute.Fast
open Finsler.Regular Finset
variable {I : Type*} (O : Octants I) (live : I → Bool) (g : I → ℚ)

def value (i : I) (j : Axis) (b : Bool) := O.c i j b + g (O.neighbor i j b)

def cheaper (i : I) (j : Axis) : Bool :=
  if live (O.neighbor i j false) then true
  else if live (O.neighbor i j true) then false
  else decide (value O g i j true ≤ value O g i j false)

/-- Materialize three comparisons once, rather than inside each mask test. -/
@[noinline] def choices (i : I) : Bool × Bool × Bool :=
  (cheaper O live g i 0,cheaper O live g i 1,cheaper O live g i 2)

@[noinline] def faceOf (r : Bool × Bool × Bool) : Signs := ![r.1,r.2.1,r.2.2]

def preferred (i : I) : Signs := faceOf (choices O live g i)

theorem preferred_eq (i : I) (j : Axis) :
    preferred O live g i j = cheaper O live g i j := by fin_cases j <;> rfl

theorem cheaper_le (i : I) (j : Axis) (b : Bool) (h : live (O.neighbor i j b) = false) :
    live (O.neighbor i j (preferred O live g i j)) = false ∧
    value O g i j (preferred O live g i j) ≤ value O g i j b := by
  rw [preferred_eq,cheaper]
  cases b <;> simp only [h,Bool.false_eq_true,if_false] <;>
    split <;> try exact ⟨h,le_rfl⟩
  all_goals
    rename_i hh
    by_cases e : value O g i j true ≤ value O g i j false
    · simp [e,h,hh,Bool.eq_false_iff.mpr hh]
    · simp [e,h,hh,Bool.eq_false_iff.mpr hh,(lt_of_not_ge e).le]

def available (i : I) (f : Signs) (s : Mask) : Bool :=
  decide (∀ j ∈ s, live (O.neighbor i j (f j)) = false)

def alternatives (i : I) : List ℚ :=
  let f := faceOf (choices O live g i)
  (masks.filter (available O live i f)).map (O.table.amount g i f)

def candidate (i : I) : Option ℚ :=
  if live i then (alternatives O live g i).argmin id else none

/-- The local procedure never inspects other sites. -/
theorem unchanged {d : I → Bool} {v : I → ℚ} (i : I) (he : live i = d i)
    (hn : ∀ j b, live (O.neighbor i j b) = d (O.neighbor i j b))
    (hg : ∀ j b, g (O.neighbor i j b) = v (O.neighbor i j b)) :
    candidate O live g i = candidate O d v i := by
  have eq : preferred O live g i = preferred O d v i := by
    funext j
    simp only [preferred_eq,cheaper,hn,value,hg]
  have ea (f : Signs) : available O live i f = available O d i f := by
    funext s
    simp only [available,hn]
  have ec (f : Signs) : O.table.amount g i f = O.table.amount v i f := by
    funext s
    simp only [Table.amount,Octants.table,hg]
  unfold preferred at eq
  simp only [candidate,he,alternatives,eq,ea,ec]

variable [DecidableEq I] {W : Finset I}
variable {O live g}

theorem mem_alt {i : I} {t : ℚ} (hW : ∀ k, live k = true ↔ k ∈ W)
    (ht : t ∈ alternatives O live g i) :
    ∃ a, O.table.problem.Enabled W i a ∧ O.table.problem.eval i a (Table.lift g) = (t:ℝ) := by
  obtain ⟨s,h,rfl⟩ := List.mem_map.mp ht
  obtain ⟨hs,hr⟩ := List.mem_filter.mp h
  let f := preferred O live g i
  have hr' : ∀ j ∈ s, live (O.neighbor i j (f j)) = false := of_decide_eq_true hr
  refine ⟨(f,s), O.table.enabled_iff.mpr
    ⟨signs_complete f,(masks_complete _).mp hs,?_⟩,(O.table.offer_eq _ _ _ _).symm⟩
  intro j hj hm
  exact Bool.false_ne_true ((hr' j hj).symm.trans ((hW _).mpr hm))

theorem dominates (hW : ∀ k, live k = true ↔ k ∈ W)
    {i : I} {a : Signs × Mask} (ha : O.table.problem.Enabled W i a) (g : I → ℚ) :
    ∃ t ∈ alternatives O live g i, (t:ℝ) ≤ O.table.problem.eval i a (Table.lift g) := by
  obtain ⟨f,s⟩ := a
  obtain ⟨_,hs,hr⟩ := O.table.enabled_iff.mp ha
  let d := preferred O live g i
  have h (j) (hj : j ∈ s) := cheaper_le O live g i j (f j)
    (Bool.eq_false_iff.mpr (fun hy => hr _ hj ((hW _).mp hy)))
  refine ⟨O.table.amount g i d s,List.mem_map.mpr ⟨s, List.mem_filter.mpr
    ⟨(masks_complete _).mpr hs,decide_eq_true (fun j hj => (h j hj).1)⟩,rfl⟩,?_⟩
  rw [← O.table.offer_eq]
  apply Rat.cast_le.mpr
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  exact add_le_add le_rfl (sum_le_sum (fun j hj => (h j hj).2))

theorem candidate_trial (hW : ∀ k, live k = true ↔ k ∈ W) {i : I} {t : ℚ}
    (ht : candidate O live g i = some t) :
    i ∈ W ∧ O.table.problem.Trial W (Table.lift g) i (t:ℝ) := by
  unfold candidate at ht
  split at ht
  · rename_i hv
    have hm : t ∈ (alternatives O live g i).argmin id := ht
    obtain ⟨a,ha,he⟩ := mem_alt hW (List.argmin_mem hm)
    refine ⟨(hW i).mp hv,a,⟨ha,?_⟩,he⟩
    intro b hb
    obtain ⟨s,hs,low⟩ := dominates hW hb g
    rw [he]
    exact (Rat.cast_le.mpr (show t ≤ s from List.le_of_mem_argmin hs hm)).trans low
  · contradiction

theorem candidate_exists (hW : ∀ k, live k = true ↔ k ∈ W) {i : I} (hi : i ∈ W)
    {a : Signs × Mask} (ha : O.table.problem.Enabled W i a) (g : I → ℚ) :
    ∃ t, candidate O live g i = some t := by
  rw [candidate,if_pos ((hW i).mpr hi)]
  cases e : (alternatives O live g i).argmin id with
  | some t => exact ⟨t,rfl⟩
  | none =>
    obtain ⟨t,h,_⟩ := dominates hW ha g
    rw [List.argmin_eq_none.mp e] at h
    exact (List.not_mem_nil h).elim

end Finsler.Execute.Fast
