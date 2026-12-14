import Completion.Support
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-!
# The logarithmic radial comparison function

The function s ↦ s − b log(s+b) is increasing for s ≥ 0 and concave
*as a function of s²*. These two facts give the precise unit coefficient
in the logarithmic underestimate from a second moment bound.
-/

namespace Finsler.Completion.Ellipsoid
open scoped InnerProductSpace
noncomputable section

def damp (b s : ℝ) := s - b * Real.log (s+b)

variable {b r s : ℝ}

theorem damp_mono (hb : 0 < b) (hr : 0 ≤ r) (hrs : r ≤ s) :
    damp b r ≤ damp b s := by
  have hs := hr.trans hrs
  have hl := Real.log_le_sub_one_of_pos (div_pos (show 0 < s+b by positivity)
    (show 0 < r+b by positivity))
  rw [Real.log_div (by positivity) (by positivity)] at hl
  have h : b*((s+b)/(r+b)-1) ≤ s-r := by
    rw [mul_sub,mul_one,← mul_div_assoc,sub_le_iff_le_add,div_le_iff₀ (by positivity)]
    linarith only [mul_nonneg hr (sub_nonneg.mpr hrs)]
  unfold damp
  linarith only [h,mul_le_mul_of_nonneg_left hl hb.le]

theorem damp_tangent (hb : 0 < b) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    (r+b)*(damp b s-damp b r) ≤ (s^2-r^2)/2 := by
  let f := fun t => (r+b)*damp b t - (1/2:ℝ)*t^2
  have df (t : ℝ) (ht : 0 ≤ t) : HasDerivAt f (t*(r-t)/(t+b)) t := by
    have hp := add_pos_of_nonneg_of_pos ht hb
    have hd := ((hasDerivAt_id' t).sub ((((hasDerivAt_id' t).add_const b).log hp.ne').const_mul b))
    have h := (hd.const_mul (r+b)).sub (((hasDerivAt_id' t).pow 2).const_mul (1/2:ℝ))
    convert h using 1
    norm_num
    field_simp
    ring
  have h : f s ≤ f r := by
    rcases le_total s r with h | h
    · have hm : MonotoneOn f (Set.Icc 0 r) := by
        refine monotoneOn_of_deriv_nonneg (convex_Icc _ _)
          (fun x hx => (df x hx.1).continuousAt.continuousWithinAt)
          (fun x hx => (df x (interior_subset hx).1).differentiableAt.differentiableWithinAt) ?_
        intro x hx
        obtain ⟨h₀,h₁⟩ := (show x ∈ Set.Icc 0 r from interior_subset hx)
        rw [(df x h₀).deriv]
        exact div_nonneg (mul_nonneg h₀ (sub_nonneg.mpr h₁)) (by positivity)
      exact hm ⟨hs,h⟩ ⟨hr,le_rfl⟩ h
    · have hm : AntitoneOn f (Set.Ici r) := by
        refine antitoneOn_of_deriv_nonpos (convex_Ici _)
          (fun x hx => (df x (hr.trans hx)).continuousAt.continuousWithinAt)
          (fun x hx => (df x (hr.trans (interior_subset hx))).differentiableAt.differentiableWithinAt) ?_
        intro x hx
        have h₁ : r ≤ x := interior_subset hx
        have h₀ := hr.trans h₁
        rw [(df x h₀).deriv]
        exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos h₀
          (sub_nonpos.mpr h₁)) (by positivity)
      exact hm (show r ≤ r from le_rfl) h h
  unfold f at h
  linarith only [h]

theorem damp_loss (hb : 0 < b) (hr : 0 ≤ r) :
    1 - r - (damp b 1 - damp b r) ≤ b * Real.log ((1+b)/b) := by
  rw [Real.log_div (by positivity) hb.ne']
  unfold damp
  linarith only [mul_le_mul_of_nonneg_left
    (Real.log_le_log hb (le_add_of_nonneg_left hr)) hb.le]

/-- The physical chart need not have constant radial step. -/
theorem damp_step (hb : 0 < b) {p : Fin 3 → ℝ} (hp : ∀ j, 0 ≤ p j) (hs : ∑ j, p j = 1)
    {z : Fin 3 → E} {w : E} (hz : ∑ j, p j • z j = w)
    {c : ℝ} (hl : ‖w‖ ≤ c) (hm : (∑ j, p j * ‖z j‖^2) ≤ 2*b*c) (x : E) :
    (∑ j, p j * damp b ‖x+z j‖) - damp b ‖x‖ ≤ c := by
  have hi : (∑ j, p j * ⟪x,z j⟫_ℝ) ≤ ‖x‖*c := by
    simp only [← real_inner_smul_right,← inner_sum,hz]
    exact (real_inner_le_norm x w).trans (mul_le_mul_of_nonneg_left hl (norm_nonneg _))
  have step (j : Fin 3) :
      (‖x‖+b)*(p j*damp b ‖x+z j‖ - p j*damp b ‖x‖) ≤
      p j * ⟪x,z j⟫_ℝ + (1/2:ℝ) * (p j*‖z j‖^2) := by
    have h := damp_tangent hb (norm_nonneg x) (norm_nonneg (x+z j))
    rw [norm_add_sq_real] at h
    linarith only [mul_le_mul_of_nonneg_left h (hp j)]
  have h := Finset.sum_le_sum (s:=Finset.univ) (fun j _ => step j)
  rw [← Finset.mul_sum,Finset.sum_sub_distrib,← Finset.sum_mul,hs,one_mul,
    Finset.sum_add_distrib,← Finset.mul_sum] at h
  apply (mul_le_mul_iff_of_pos_left (add_pos_of_nonneg_of_pos (norm_nonneg x) hb)).mp
  linarith only [h,hi,hm]

end
end Finsler.Completion.Ellipsoid
