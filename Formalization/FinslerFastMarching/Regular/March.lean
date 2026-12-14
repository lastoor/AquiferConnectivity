import Mathlib.Data.Finset.Max
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Insert
import Mathlib.Data.Finset.Attach
import Mathlib.Data.List.Nodup

/-!
# An exact, single-pass Bellman solver

The algorithm is specified by its possible executions, not by a particular
array or heap implementation. An execution can break ties arbitrarily.
An action can involve several nodes and the action space need *not* be
finite. In the application an action is a face and three real weights.

The existence proof below is constructive in its **mathematical order**:
it does not posit a solution to guide the march. At each step we use only
already-settled data. We prove that the step preserves the entire solution
set, even if the candidate solution did not previously exist. Induction
therefore gives existence as well as uniqueness.

The extra order R permits accepting a whole bucket out of numerical order
without rounding any label. Take the identity for ordinary greedy marching.
-/
namespace Finsler.Regular

variable {I A C R : Type*} [LinearOrder C] [LinearOrder R]

/-- All sites outside the finite set of interior sites are terminals. -/
structure Problem (I A C R : Type*) where
  interior : Finset I
  allowed : I → A → Prop
  uses : I → A → I → Prop
  eval : I → A → (I → C) → C
  rank : C → R

namespace Problem

variable (P : Problem I A C R)

/-- W is the *unsettled* set. Zero-weight neighbors must not be included
in uses. In particular W = ∅ permits the full, unrestricted update. -/
def Enabled (W : Finset I) (i : I) (a : A) : Prop :=
  P.allowed i a ∧ ∀ j, P.uses i a j → j ∉ W

def Best (W : Finset I) (g : I → C) (i : I) (a : A) : Prop :=
  P.Enabled W i a ∧ ∀ b, P.Enabled W i b → P.eval i a g ≤ P.eval i b g

def Trial (W : Finset I) (g : I → C) (i : I) (t : C) : Prop :=
  ∃ a, P.Best W g i a ∧ P.eval i a g = t

def Solves (W : Finset I) (g u : I → C) : Prop :=
  (∀ i, i ∉ W → u i = g i) ∧ ∀ i ∈ W, P.Trial ∅ u i (u i)

/-- A valid step selects a *minimum exact value for that site*, but across
sites only its bucket has to be minimal. -/
def Pick (W : Finset I) (g : I → C) (i : I) (t : C) : Prop :=
  i ∈ W ∧ P.Trial W g i t ∧
  ∀ j ∈ W, ∀ s, P.Trial W g j s → P.rank t ≤ P.rank s

/-- One-step facts about the optimization problems. Nothing here asserts
a global Bellman solution, uniqueness, a valid run, or a label invariant. -/
structure Valid : Prop where
  local_only : ∀ i a, P.allowed i a → ∀ u v,
    (∀ j, P.uses i a j → u j = v j) → P.eval i a u = P.eval i a v
  accessible : ∀ W ⊆ P.interior, W.Nonempty → ∃ i ∈ W, ∃ a, P.Enabled W i a
  attain : ∀ i ∈ P.interior, ∀ W g, (∃ a, P.Enabled W i a) → ∃ t, P.Trial W g i t
  mono : Monotone P.rank
  causal : ∀ i ∈ P.interior, ∀ u a, P.Best ∅ u i a →
    ∀ j, P.uses i a j → P.rank (u j) < P.rank (P.eval i a u)

omit [LinearOrder C] [LinearOrder R] in
/-- It suffices to be able to make a move increasing one coordinate;
on a bounded domain this proves existence of a frontier. -/
theorem accessible_of_progress {B : Type*} [LinearOrder B] (x : I → B)
    (h : ∀ i ∈ P.interior, ∃ a, P.allowed i a ∧ ∀ j, P.uses i a j → x i < x j)
    (W : Finset I) (hW : W ⊆ P.interior) (hne : W.Nonempty) :
    ∃ i ∈ W, ∃ a, P.Enabled W i a := by
  obtain ⟨i, hi, hmax⟩ := W.exists_max_image x hne
  obtain ⟨a, ha, hx⟩ := h i (hW hi)
  exact ⟨i, hi, a, ha, fun j hj hjW => not_le_of_gt (hx j hj) (hmax j hjW)⟩

variable {P} {W : Finset I} {g u : I → C} {i : I} {t : C} {a : A}

omit [LinearOrder R] in
theorem trial_unique {s : C} (ht : P.Trial W g i t) (hs : P.Trial W g i s) : t = s := by
  obtain ⟨a, ha, rfl⟩ := ht
  obtain ⟨b, hb, rfl⟩ := hs
  exact le_antisymm (ha.2 _ hb.1) (hb.2 _ ha.1)

theorem pick_exists (hv : P.Valid) (hW : W ⊆ P.interior) (hn : W.Nonempty) (g : I → C) :
    ∃ i t, P.Pick W g i t := by
  classical
  let E := W.filter fun j => ∃ t, P.Trial W g j t
  obtain ⟨k, hk, hak⟩ := hv.accessible W hW hn
  have hkE : k ∈ E := Finset.mem_filter.mpr ⟨hk, hv.attain k (hW hk) W g hak⟩
  let f : (j : I) → j ∈ E → C := fun j hj =>
    Classical.choose (Finset.mem_filter.mp hj).2
  have hf : ∀ j (hj : j ∈ E), P.Trial W g j (f j hj) :=
    fun _ hj => Classical.choose_spec (Finset.mem_filter.mp hj).2
  let val : I → C := fun j => if hj : j ∈ E then f j hj else g j
  have hval : ∀ j ∈ E, P.Trial W g j (val j) := by
    intro j hj
    simpa only [val, dif_pos hj] using hf j hj
  obtain ⟨j, hj, hmin⟩ := E.exists_min_image (fun j => P.rank (val j)) ⟨k, hkE⟩
  refine ⟨j, val j, (Finset.mem_filter.mp hj).1, hval j hj, ?_⟩
  intro b hb s hs
  have hbE : b ∈ E := Finset.mem_filter.mpr ⟨hb, s, hs⟩
  rw [← trial_unique (hval b hbE) hs]
  exact hmin b hbE

theorem Enabled.agree (ha : P.Enabled W i a) (hv : P.Valid)
    (hu : ∀ j, j ∉ W → u j = g j) : P.eval i a u = P.eval i a g :=
  hv.local_only i a ha.1 u g (fun j hj => hu j (ha.2 j hj))

omit [LinearOrder C] [LinearOrder R] in
theorem Enabled.full (he : P.Enabled W i a) : P.Enabled ∅ i a :=
  ⟨he.1, fun _ _ => Finset.not_mem_empty _⟩

/-- If every predecessor of a full minimizer is settled, it is also an
exact trial using the settled vector. -/
theorem Best.restrict (ha : P.Best ∅ u i a) (hv : P.Valid)
    (hu : ∀ j, j ∉ W → u j = g j) (h : ∀ j, P.uses i a j → j ∉ W) :
    P.Trial W g i (P.eval i a u) := by
  have he : P.Enabled W i a := ⟨ha.1.1, h⟩
  refine ⟨a, ⟨he, ?_⟩, (he.agree hv hu).symm⟩
  intro b hb
  rw [← he.agree hv hu, ← hb.agree hv hu]
  exact ha.2 b hb.full

theorem Best.le_trial (ha : P.Best ∅ u i a) (hv : P.Valid)
    (hu : ∀ j, j ∉ W → u j = g j) (ht : P.Trial W g i t) :
    P.eval i a u ≤ t := by
  obtain ⟨b, hb, rfl⟩ := ht
  rw [← hb.1.agree hv hu]
  exact ha.2 b hb.1.full

/-- Only labels in *lower* buckets need satisfy their equations to exclude
such labels. This avoids a circular existence argument in the reverse
direction of step_iff. -/
theorem Pick.barrier (pick : P.Pick W g i t) (hv : P.Valid)
    (hW : W ⊆ P.interior) (hu : ∀ j, j ∉ W → u j = g j)
    (below : ∀ j ∈ W, P.rank (u j) < P.rank t → P.Trial ∅ u j (u j)) :
    ∀ j ∈ W, P.rank t ≤ P.rank (u j) := by
  intro j hj
  by_contra! hlt
  obtain ⟨k, hk, hmin⟩ := W.exists_min_image (fun z => P.rank (u z)) ⟨j, hj⟩
  have hklt := lt_of_le_of_lt (hmin j hj) hlt
  obtain ⟨b, hb, he⟩ := below k hk hklt
  have hav : ∀ z, P.uses k b z → z ∉ W := by
    intro z hz hzW
    have hca := hv.causal k (hW hk) u b hb z hz
    rw [he] at hca
    exact not_le_of_gt hca (hmin z hzW)
  have trial := hb.restrict hv hu hav
  rw [he] at trial
  exact not_le_of_gt hklt (pick.2.2 k hk _ trial)

/-- Every greedy or minimum-bucket step is exact, *if* a solution exists. -/
theorem Pick.exact_value (pick : P.Pick W g i t) (hv : P.Valid)
    (hW : W ⊆ P.interior) (sol : P.Solves W g u) : u i = t := by
  obtain ⟨b, hb, he⟩ := sol.2 i pick.1
  have lb := pick.barrier hv hW sol.1 (fun j hj _ => sol.2 j hj)
  have ub := hv.mono (hb.le_trial hv sol.1 pick.2.1)
  have hav : ∀ z, P.uses i b z → z ∉ W :=
    fun z hz hzW =>
      not_le_of_gt (lt_of_lt_of_le (hv.causal i (hW pick.1) u b hb z hz) ub) (lb z hzW)
  exact he.symm.trans (trial_unique (hb.restrict hv sol.1 hav) pick.2.1)

/-- All unsettled nodes in the current exact bucket have their true value
available at its *opening*, not just upon acceptance. -/
theorem Pick.bucket_ready (pick : P.Pick W g i t) (hv : P.Valid)
    (hW : W ⊆ P.interior) (sol : P.Solves W g u) (j : I) (hj : j ∈ W)
    (heq : P.rank (u j) = P.rank t) : P.Trial W g j (u j) := by
  obtain ⟨b, hb, he⟩ := sol.2 j hj
  have lb := pick.barrier hv hW sol.1 (fun k hk _ => sol.2 k hk)
  have hav : ∀ z, P.uses j b z → z ∉ W := by
    intro z hz hzW
    have hca := hv.causal j (hW hj) u b hb z hz
    rw [he, heq] at hca
    exact not_le_of_gt hca (lb z hzW)
  exact he ▸ hb.restrict hv sol.1 hav

variable [DecidableEq I]

/-- The accepted labels of any solution are preserved; conversely a solution
after the step cannot lower the accepted label using later vertices. -/
theorem Pick.step_iff (pick : P.Pick W g i t) (hv : P.Valid)
    (hW : W ⊆ P.interior) :
    P.Solves W g u ↔ P.Solves (W.erase i) (Function.update g i t) u := by
  constructor
  · intro sol
    refine ⟨?_, fun j hj => sol.2 j (Finset.mem_of_mem_erase hj)⟩
    intro j hj
    by_cases e : j = i
    · subst j
      simpa using pick.exact_value hv hW sol
    · rw [Function.update_of_ne e]
      exact sol.1 j (fun h => hj (Finset.mem_erase.mpr ⟨e, h⟩))
  · intro sol
    have hi : u i = t := by simpa using sol.1 i (Finset.not_mem_erase i W)
    have hu : ∀ j, j ∉ W → u j = g j := by
      intro j hj
      have e : j ≠ i := fun he => hj (he.symm ▸ pick.1)
      simpa only [Function.update_of_ne e] using
        sol.1 j (fun h => hj (Finset.mem_of_mem_erase h))
    have lb := pick.barrier hv hW hu (by
      intro j hj hlt
      have e : j ≠ i := by
        rintro rfl
        rw [hi] at hlt
        exact lt_irrefl _ hlt
      exact sol.2 j (Finset.mem_erase.mpr ⟨e, hj⟩))
    refine ⟨hu, ?_⟩
    intro j hj
    by_cases e : j = i
    · subst j
      obtain ⟨a, ha, _⟩ := pick.2.1
      obtain ⟨s, b, hb, _⟩ := hv.attain i (hW pick.1) ∅ u ⟨a, ha.1.full⟩
      have ub := hv.mono (hb.le_trial hv hu pick.2.1)
      have hav : ∀ z, P.uses i b z → z ∉ W :=
        fun z hz hzW =>
          not_le_of_gt (lt_of_lt_of_le (hv.causal i (hW pick.1) u b hb z hz) ub) (lb z hzW)
      exact ⟨b, hb, (trial_unique (hb.restrict hv hu hav) pick.2.1).trans hi.symm⟩
    · exact sol.2 j (Finset.mem_erase.mpr ⟨e, hj⟩)

/-- A relational single-pass algorithm: all choices use the available
labels g, never the eventual output u. -/
inductive Run (P : Problem I A C R) : Finset I → (I → C) → List I → (I → C) → Prop where
  | done (g : I → C) : P.Run ∅ g [] g
  | step {W : Finset I} {g : I → C} {i : I} {t : C} {L : List I} {u : I → C}
      (pick : P.Pick W g i t)
      (tail : P.Run (W.erase i) (Function.update g i t) L u) :
      P.Run W g (i :: L) u

theorem run_exists (hv : P.Valid) (hW : W ⊆ P.interior) (g : I → C) :
    ∃ L u, P.Run W g L u := by
  induction W using Finset.strongInductionOn generalizing g with
  | _ W ih =>
    by_cases h : W.Nonempty
    · obtain ⟨i, t, hp⟩ := pick_exists hv hW h g
      obtain ⟨L, v, hv'⟩ := ih (W.erase i) (Finset.erase_ssubset hp.1)
        (Finset.Subset.trans (Finset.erase_subset i W) hW) (Function.update g i t)
      exact ⟨i :: L, v, .step hp hv'⟩
    · rw [Finset.not_nonempty_iff_eq_empty.mp h]
      exact ⟨[], g, .done g⟩

variable {L : List I}

theorem Run.solution_iff (run : P.Run W g L u) (hv : P.Valid)
    (hW : W ⊆ P.interior) (v : I → C) : P.Solves W g v ↔ v = u := by
  induction run with
  | done g =>
    constructor
    · intro sol
      exact funext (fun j => sol.1 j (Finset.not_mem_empty j))
    · rintro rfl
      exact ⟨fun _ _ => rfl, fun j hj => False.elim (Finset.not_mem_empty j hj)⟩
  | @step W g i t L u pick tail ih =>
    rw [pick.step_iff hv hW]
    exact ih (Finset.Subset.trans (Finset.erase_subset i W) hW)

/-- Each interior point is written once; terminal points are never written. -/
theorem Run.once (run : P.Run W g L u) :
    L.Nodup ∧ L.toFinset = W ∧ L.length = W.card := by
  induction run with
  | done => simp
  | @step W g i t L u pick tail ih =>
    obtain ⟨nd, eq, len⟩ := ih
    have hnot : i ∉ L := by
      intro h
      have : i ∈ W.erase i := eq ▸ List.mem_toFinset.mpr h
      exact Finset.not_mem_erase i W this
    refine ⟨List.nodup_cons.mpr ⟨hnot, nd⟩, ?_, ?_⟩
    · rw [List.toFinset_cons, eq, Finset.insert_erase pick.1]
    · rw [List.length_cons, len, Finset.card_erase_add_one pick.1]

theorem Run.ordered (run : P.Run W g L u) (hv : P.Valid) (hW : W ⊆ P.interior) :
    L.Pairwise (fun i j => P.rank (u i) ≤ P.rank (u j)) := by
  induction run with
  | done => exact .nil
  | @step W g i t L u pick tail ih =>
    have sol := ((Run.step pick tail).solution_iff hv hW u).mpr rfl
    have lb := pick.barrier hv hW sol.1 (fun j hj _ => sol.2 j hj)
    apply List.pairwise_cons.mpr
    refine ⟨?_, ih (Finset.Subset.trans (Finset.erase_subset i W) hW)⟩
    intro j hj
    have hj' : j ∈ W.erase i := tail.once.2.1 ▸ List.mem_toFinset.mpr hj
    rw [pick.exact_value hv hW sol]
    exact lb j (Finset.mem_of_mem_erase hj')

/-- Exact one-pass existence, uniqueness, and priority order. All legal
tie-breaking policies produce the same function on all sites. -/
theorem single_pass (hv : P.Valid) (g : I → C) :
    ∃ L u, P.Run P.interior g L u ∧
      L.Nodup ∧ L.toFinset = P.interior ∧ L.length = P.interior.card ∧
      L.Pairwise (fun i j => P.rank (u i) ≤ P.rank (u j)) ∧
      (∀ v, P.Solves P.interior g v ↔ v = u) ∧
      (∀ L' v, P.Run P.interior g L' v → v = u) := by
  obtain ⟨L, u, run⟩ := run_exists hv (Finset.Subset.refl _) g
  obtain ⟨nd, eq, len⟩ := run.once
  have main := run.solution_iff hv (Finset.Subset.refl _)
  refine ⟨L, u, run, nd, eq, len, run.ordered hv (Finset.Subset.refl _), main, ?_⟩
  intro L' v run'
  exact (main v).mp ((run'.solution_iff hv (Finset.Subset.refl _) v).mpr rfl)

end Problem
end Finsler.Regular
