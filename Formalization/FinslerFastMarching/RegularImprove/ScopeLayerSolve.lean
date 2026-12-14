import RegularImprove.ScopeLayer

/-!
# Exact solution of the discontinuous signed-octant problem

Only the +x singleton is needed to reach the optimum. The lower bound
is proved against all real weights on all eight triangular faces. Ties
and oblique candidates are not bypassed by the program.
-/
noncomputable section
namespace Finsler.Regular.Layer.Medium
open Finsler.Execute Finsler.Execute.Octants Finsler.Execute.Cube Finsler.RegularError
open Finsler.Geometry Finset

variable (S : Medium) {n : ℕ}

def gap (i : Site n) := (S.slow i:ℝ) * (step n:ℝ)

theorem gap_pos (i : Site n) : 0 < S.gap i :=
  mul_pos (by exact_mod_cast S.slow_pos i) (step_real n)

theorem step_component {i : Site n} (hi : i ∈ active n) (j : Axis) (d : Bool) :
    point (Cube.neighbor i j d) 0 - point i 0 =
      if (0 : Axis) = j then (step n : ℝ) * sign d else 0 := by
  have h := congrArg (fun v : E => v 0) (position i hi j d)
  simpa [edge] using h

theorem forward_eq {i : Site n} (hi : i ∈ active n) :
    S.predicted n i = 4 * S.gap i + S.predicted n (Cube.neighbor i 0 true) := by
  let t := Cube.neighbor i 0 true
  have e : point t 0 = point i 0 + (step n:ℝ) := by
    have h := step_component hi 0 true
    simp [sign] at h
    unfold t
    linarith only [h]
  have u : S.predicted n t = S.profile (plane n) (point t 0) := by
    by_cases ht : t ∈ active n
    · exact S.predicted_inside ht
    · have he : (t 0).val = n+1 := by
        have h0 := (active_iff i).mp hi 0
        have ht0 : (t 0).val = (i 0).val+1 := by
          simp [t,Cube.neighbor,bump,min_eq_left (show (i 0).val+1 ≤ n+1 from h0.2)]
        apply Classical.byContradiction
        intro hne
        apply ht
        apply (active_iff t).mpr
        intro j
        by_cases hj : j = 0
        · subst j
          omega
        · simpa [t,Cube.neighbor, hj] using (active_iff i).mp hi j
      have he' : point t 0 = 1 := by
        change (↑(t 0).val:ℝ) * (step n:ℝ) = _
        rw [he, Nat.cast_add, Nat.cast_one,span]
      rw [predicted,if_neg ht,boundary,he,profile,he',
        max_eq_right (sub_nonpos.mpr (plane_bounds _).2.2)]
      push_cast
      rw [span]
      ring
  rw [S.predicted_inside hi,S.profile_step i]
  change _ = 4 * S.gap i + S.predicted n t
  rw [u,e,gap]
  ring

theorem augmented_lower {i : Site n} (hi : i ∈ active n) (f : Signs) (j : Axis) :
    S.predicted n i ≤
      (if j = 0 then 3 * S.gap i else 0) +
      (S.data n).table.augmented (S.predicted n) i f j := by
  let t := Cube.neighbor i j (f j)
  have h := S.profile_lower i (point t 0)
  rw [← S.predicted_inside hi] at h
  have hh := h.trans (add_le_add le_rfl (S.predicted_ge t))
  have hstep : point t 0 - point i 0 =
      if (0 : Axis) = j then (step n : ℝ) * sign (f j) else 0 := step_component hi _ _
  rw [hstep] at hh
  change _ ≤ _ + ((↑((if f j then (1:ℚ) else 2) * (S.slow i * step n)) : ℝ) +
    S.predicted n t)
  have hg := S.gap_pos i
  unfold gap at hg ⊢
  by_cases hj : j = 0
  · subst j
    cases hf : f 0 <;> simp only [sign,hf,if_true,if_false, Bool.false_eq_true,
      Rat.cast_mul,Rat.cast_ofNat,Rat.cast_one] at hh ⊢ <;> linarith only [hh,hg]
  · simp only [if_neg hj,if_neg (Ne.symm hj)] at hh ⊢
    cases hf : f j <;> simp only [hf,if_true,if_false,Bool.false_eq_true,
      Rat.cast_mul,Rat.cast_ofNat,Rat.cast_one] <;> linarith only [hh,hg]

theorem solves (n : ℕ) :
    (S.data n).table.SolvesReal (Table.lift (S.boundary n)) (S.predicted n) := by
  constructor
  · intro i hi
    exact if_neg hi
  · intro i hi f _ p hp
    let x := (S.data n).table.augmented (S.predicted n) i f
    have lhs :
        ∑ j, p j * S.predicted n i ≤ ∑ j, p j * ((if j = 0 then 3 * S.gap i else 0) + x j) :=
      sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (S.augmented_lower hi f j) (hp.1 j)
    simp only [← sum_mul,hp.2,one_mul, mul_add,sum_add_distrib,mul_ite,mul_zero,
      sum_ite_eq', mem_univ, if_true] at lhs
    have hh := mul_le_mul_of_nonneg_left (le_sup' p (mem_univ 0))
      (mul_nonneg (by norm_num : (0:ℝ) ≤ 3) (S.gap_pos i).le)
    have b : ((S.data n).table.b i f : ℝ) = 3 * S.gap i := by
      simp [table,data,gap]
    rw [objective,b]
    change _ ≤ 3 * S.gap i * top p + ∑ j, p j * x j
    rw [top]
    linarith only [lhs,hh]
  · intro i hi
    let f : Signs := fun _ => true
    have h : ({0} : Mask).Nonempty := singleton_nonempty _
    refine ⟨f,signs_complete _,spread {0},spread_simplex h,?_⟩
    rw [spread_exact h, cost]
    simp only [sum_singleton,card_singleton,Nat.cast_one,div_one,Table.augmented,
      table, data, f, if_true, Rat.cast_mul, Rat.cast_ofNat, Rat.cast_one]
    rw [S.forward_eq hi,gap]
    ring

/-- This is an equality about the program's output, not an existence
statement about some other solution of a discrete equation. -/
theorem solve_exact (n : ℕ) :
    Table.lift (S.solve n).2 = S.predicted n :=
  (((S.data n).table.solve_real (S.layout n).proper (S.boundary n) _).mp (S.solves n)).symm

theorem solve_formula {i : Site n} (hi : i ∈ active n) :
    ((S.solve n).2 i : ℝ) = S.profile (plane n) (point i 0) :=
  (congrFun (S.solve_exact n) i).trans (S.predicted_inside hi)

end Finsler.Regular.Layer.Medium
end
