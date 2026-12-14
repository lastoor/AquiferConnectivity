import RegularImprove.AccuracyCore

/-!
# Contracting a near-optimal prefix about its first sphere hit

Let z be the first hit of the radius R sphere about y along an almost
minimizing route. To get a competitor from y + t(z-y), contract *the whole
prefix* about z by (1-t). The relative price of this deformation is at
most 2 t L R/m, since each original point moves at most 2 t R. A separate
frozen-cost argument contributes L R/m. Crucially, both losses are
proportional to the length actually traveled on the chord; a bare O(R²)
remainder would have had to be divided by the shortest step in the grid.
-/

namespace Finsler.Accuracy
open Finsler.RegularError
noncomputable section
variable {D : Domain} {Q : Gauge D} {x y z w : E} {R t : ℝ}

def shrink (t : ℝ) (z x : E) := (1-t) • x + t • z

theorem shrink_mem (hx : x ∈ D.body) (hz : z ∈ D.body) (ht : 0 ≤ t) (ht' : t ≤ 1) :
    shrink t z x ∈ D.body := D.convex hx hz (sub_nonneg.mpr ht') ht (sub_add_cancel _ _)

theorem shrink_dist (hx : ‖x-y‖ ≤ R) (hz : ‖z-y‖ ≤ R) (ht : 0 ≤ t) :
    ‖shrink t z x - x‖ ≤ t*(2*R) := by
  rw [show shrink t z x - x = t • (z-x) by unfold shrink; module,
    norm_smul, Real.norm_of_nonneg ht]
  have h := norm_sub_le (z-y) (x-y)
  rw [sub_sub_sub_cancel_right] at h
  exact mul_le_mul_of_nonneg_left (by linarith only [hx,hz,h]) ht

def shift (Q : Gauge D) (R : ℝ) := Q.L / Q.m * R
def pay (Q : Gauge D) (R t : ℝ) := (1-t)*(1+2*t*shift Q R)

theorem shift_nn (Q : Gauge D) (hR : 0 ≤ R) : 0 ≤ shift Q R :=
  mul_nonneg (div_nonneg Q.Lnn Q.mpos.le) hR

theorem pay_nn (Q : Gauge D) (hR : 0 ≤ R) (ht : 0 ≤ t) (ht' : t ≤ 1) :
    0 ≤ pay Q R t := by
  have := shift_nn Q hR
  exact mul_nonneg (sub_nonneg.mpr ht') (by positivity)

theorem shrink_fare (Q : Gauge D) (hx : x ∈ D.body) (hz : z ∈ D.body)
    (hx' : ‖x-y‖ ≤ R) (hz' : ‖z-y‖ ≤ R) (ht : 0 ≤ t) (ht' : t ≤ 1) (w : E) :
    Q.fare (shrink t z x) (shrink t z w) ≤ pay Q R t * Q.fare x w := by
  have hM := Q.Mpos
  have hm := Q.mpos
  have hL := Q.Lnn
  have hR := (norm_nonneg _).trans hx'
  have hs := shrink_mem hx hz ht ht'
  have hd := shrink_dist hx' hz' ht
  have hr := sub_nonneg.mpr ht'
  have eq : shrink t z w - shrink t z x = (1-t) • (w-x) := by unfold shrink; module
  unfold pay
  rw [mul_assoc]
  rcases le_total (Q.M * ‖w-x‖) (Q.F x (w-x) + Q.L * ‖w-x‖^2) with h | h
  · apply (Q.fare_M _ _).trans
    rw [eq, norm_smul, Real.norm_of_nonneg hr, mul_left_comm Q.M,
      Gauge.fare, min_eq_left h]
    apply mul_le_mul_of_nonneg_left _ hr
    have := shift_nn Q hR
    exact le_mul_of_one_le_left (by positivity) (le_add_of_nonneg_right (by positivity))
  · have hsp := (abs_le.mp (Q.spatial _ hs x hx (w-x))).2
    have hd' := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hd hL) (norm_nonneg (w-x))
    have heq : Q.L * (t*(2*R)) * ‖w-x‖ = 2*t*shift Q R * (Q.m * ‖w-x‖) := by
      unfold shift
      field_simp
      ring
    rw [heq] at hd'
    have hue := shift_nn Q hR
    have hmul := mul_le_mul_of_nonneg_left (Q.fare_lower hx w)
      (by positivity : 0 ≤ 2*t*shift Q R)
    have hf : Q.fare x w = Q.F x (w-x) + Q.L * ‖w-x‖^2 := min_eq_right h
    have hsplit : Q.F (shrink t z x) (w-x) + Q.L * ‖w-x‖^2 ≤
        (1+2*t*shift Q R)*Q.fare x w := by
      linarith only [hsp,hd',hmul,hf]
    apply (Q.fare_F _ _).trans
    rw [eq, Q.hom _ hs _ hr, norm_smul, Real.norm_of_nonneg hr]
    have hp := mul_nonneg (mul_nonneg ht hr) (mul_nonneg Q.Lnn (sq_nonneg ‖w-x‖))
    linarith only [hp,mul_le_mul_of_nonneg_left hsplit hr]

theorem shrink_step (Q : Gauge D) (hx : x ∈ D.body) (hz : z ∈ D.body)
    (hx' : ‖x-y‖ ≤ R) (hz' : ‖z-y‖ ≤ R) (ht : 0 ≤ t) (ht' : t ≤ 1) (hw : w ∈ D.body) :
    Q.polyValue (shrink t z x) ≤ pay Q R t * Q.fare x w + Q.polyValue (shrink t z w) := by
  by_cases h : shrink t z x ∈ D.inside
  · exact (Q.poly_prepend h (shrink_mem hw hz ht ht')).trans
      (add_le_add_right (shrink_fare Q hx hz hx' hz' ht ht' w) _)
  rw [Q.poly_zero h]
  exact add_nonneg (mul_nonneg (pay_nn Q ((norm_nonneg _).trans hx') ht ht') (Q.fare_nn hx _))
    (Q.poly_nn _)

/-- Frozen lower and contracted upper comparisons at the *same* sphere hit. -/
theorem sphere_prefix (hs : Q.Subadditive) (hy : y ∈ D.inside)
    (ball : ∀ z : E, ‖z-y‖ ≤ R → z ∈ D.inside)
    {c : ℝ} (route : Q.Route x c) (hx : ‖x-y‖ < R) :
    ∃ z ∈ D.body, ‖z-y‖ = R ∧
      Q.F y (z-x) ≤ (1 + shift Q R) * (c - Q.polyValue z) ∧
      ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
        Q.polyValue (shrink t z x) ≤ pay Q R t * (c - Q.polyValue z) + Q.polyValue z := by
  have hr := (norm_nonneg _).trans hx.le
  have hp := add_nonneg zero_le_one (shift_nn Q hr)
  induction route with
  | stop x he => exact (he (ball _ hx.le)).elim
  | @step x w hix hw c tail ih =>
    have hx' := D.incl hix
    by_cases hwr : ‖w-y‖ < R
    · obtain ⟨z,hz,hzy,hcost,hshrink⟩ := ih hwr
      refine ⟨z,hz,hzy,?_,?_⟩
      · have hfa := hs y (D.incl hy) (z-w) (w-x)
        rw [sub_add_sub_cancel] at hfa
        have hd := Q.frozen_chord (D.incl hy) hx' hx.le w
        unfold shift at *
        linarith only [hfa,hcost,hd]
      · intro t ht ht'
        linarith only [shrink_step Q hx' hz hx.le hzy.le ht ht' hw, hshrink t ht ht']
    · obtain ⟨a,⟨ha,ha'⟩,he⟩ := Gauge.cuts_sphere hx (le_of_not_gt hwr)
      let z := x + a • (w-x)
      have hz := D.incl (ball z he.le)
      have hslice : Q.fare x z ≤ Q.fare x w + c - Q.polyValue z := by
        linarith only [Q.fare_split (y := w) hx' hz ha ha' rfl,
          Q.poly_prepend (ball z he.le) hw, Q.poly_le tail]
      refine ⟨z,hz,he,(Q.frozen_chord (D.incl hy) hx' hx.le z).trans
        (mul_le_mul_of_nonneg_left hslice hp),?_⟩
      intro t ht ht'
      have h := shrink_step Q hx' hz hx.le he.le ht ht' hz
      rw [show shrink t z z = z by unfold shrink; module] at h
      exact h.trans (add_le_add_right (mul_le_mul_of_nonneg_left hslice
        (pay_nn Q hr ht ht')) _)

end
end Finsler.Accuracy
