import RegularImprove.ExecuteCube
import RegularError.Tie

/-!
# A fixed three-dimensional example forcing square-root error

Use the asymmetric fare of ExecuteCube, but make the domain the open
unit ball of that same fare. In particular 0 has several equally cheap
escape directions. The fixed fan will be the eight signed axis triangles;
its exact rational program is causal by the positive signed costs.

This file proves the continuum value at the origin, and the two supporting
linear forms used in the variance certificate. No sharpness premise is
assumed. This witness concerns a polyhedral (non-smooth) gauge.
-/
noncomputable section
namespace Finsler.Regular.OctantTie
open Finsler.Execute Finsler.Execute.Cube Finsler.RegularError Set

def region := {x : E | fare x < 1}

theorem fare_zero : fare 0 = 0 := by
  apply le_antisymm
  · simpa using fare_upper 0
  · simpa using fare_lower 0

theorem origin_inside : (0 : E) ∈ region := by
  change fare 0 < 1
  rw [fare_zero]
  norm_num

theorem fare_cont : Continuous fare := by
  obtain ⟨x,hx⟩ := body_nonempty
  exact Gauge.velocity_cont Cube.subadd (Cube.domain.incl hx)

theorem region_open : IsOpen region := isOpen_lt fare_cont continuous_const

theorem region_bounded : Bornology.IsBounded region := by
  apply (Metric.isBounded_closedBall (x := (0:E)) (r := 1)).subset
  intro x hx
  rw [Metric.mem_closedBall,dist_zero_right]
  exact (fare_lower x).trans (le_of_lt hx)

theorem region_convex : Convex ℝ region := by
  intro x hx y hy a b ha hb hsum
  change fare x < 1 at hx
  change fare y < 1 at hy
  apply lt_of_le_of_lt (fare_subadd _ _)
  rw [fare_hom _ ha,fare_hom _ hb]
  rcases eq_or_lt_of_le ha with e|h
  · subst a
    rw [zero_add] at hsum
    simpa [hsum]
  · linarith only [mul_lt_mul_of_pos_left hx h,mul_le_mul_of_nonneg_left hy.le hb,hsum]

def D : Domain := domain ⟨0,origin_inside⟩ region_open region_convex region_bounded

def Q : Gauge D where
  F _ := fare
  m := 1
  M := 9
  L := 0
  mpos := by norm_num
  Mpos := by norm_num
  Lnn := le_rfl
  lower _ _ v := by simpa using fare_lower v
  upper _ _ := fare_upper
  hom _ _ := fare_hom
  spatial _ _ _ _ _ := by simp

theorem subadd : Q.Subadditive := fun _ _ => fare_subadd

theorem fare_chord (x y : E) : Q.fare x y = fare (y-x) := by
  change min (9 * ‖y-x‖) (fare (y-x) + 0 * ‖y-x‖^2) = _
  rw [zero_mul,add_zero,min_eq_right (fare_upper _)]

theorem route_lower {x : E} {c : ℝ} (h : Q.Route x c) : 1 ≤ fare x + c := by
  induction h with
  | stop x he =>
    rw [add_zero]
    exact le_of_not_gt he
  | step x y _ _ _ ih =>
    rw [fare_chord]
    have h := fare_subadd (y-x) x
    rw [sub_add_cancel] at h
    linarith only [h,ih]

theorem exact_origin : Q.pathValue 0 = 1 := by
  rw [Q.pathValue_eq_polyValue subadd]
  obtain ⟨y,hy,he,_⟩ := D.near 0 origin_inside
  have hu : fare y ≤ 1 := closure_minimal (s := region) (t := {z | fare z ≤ 1})
    (fun z h => (show fare z < 1 from h).le) (isClosed_le fare_cont continuous_const) hy
  apply le_antisymm
  · apply (Q.poly_le (Gauge.Route.step _ _ origin_inside hy (.stop _ he))).trans
    rwa [add_zero,fare_chord,sub_zero]
  · refine le_csInf (Q.tickets_ne _) ?_
    intro c hc
    simpa only [fare_zero,zero_add] using route_lower hc

/-- Two distinct supporting covectors, tied on the positive diagonal. -/
def axisForm (x : E) (j : Axis) := 3 * x j + ∑ k, x k

theorem form_bound (x : E) (j : Axis) : |axisForm x j| ≤ fare x := by
  have h : |x j| ≤ height x := Finset.le_sup' (fun k => |x k|) (Finset.mem_univ _)
  have hcost (k : Axis) : |x k| ≤ axisCost (x k) := by
    rw [axis_cost]
    by_cases e : 0 ≤ x k
    · rw [abs_of_nonneg e]
      exact le_max_left _ _
    · rw [abs_of_neg (lt_of_not_ge e)]
      exact le_max_of_le_right (by linarith)
  have hs : |∑ k, x k| ≤ ∑ k, axisCost (x k) :=
    (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum (fun k _ => hcost k))
  apply (abs_add_le _ _).trans
  rw [abs_mul,abs_of_nonneg (by norm_num : (0:ℝ) ≤ 3)]
  exact add_le_add (mul_le_mul_of_nonneg_left h (by norm_num)) hs

theorem sum_diag (t : ℝ) (ht : 0 ≤ t) (v : E) (he : ∀ j, v j = t) :
    fare v = 6*t := by
  have h : height v = t := by
    apply le_antisymm
    · unfold height top; apply Finset.sup'_le
      intro j _
      rw [he,abs_of_nonneg ht]
    · have h1 := Finset.le_sup' (fun j => |v j|) (Finset.mem_univ (0:Axis))
      exact le_trans (by rw [he,abs_of_nonneg ht]) h1
  rw [fare,h,Fin.sum_univ_three]
  simp only [he,axisCost,max_eq_left ht,max_eq_right (neg_nonpos.mpr ht)]
  ring

end Finsler.Regular.OctantTie
end
