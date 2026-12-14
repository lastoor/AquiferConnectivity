import Completion.Support
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# A two-scale radial barrier for the stretched exit problem

The parameter R controls the possibly long primitive rays; t controls
their transverse spreading after the coordinate change. A reciprocal
correction handles the core of radius O(R+t). Only t multiplies the
logarithmic loss. The arguments are scalar and need no differentiability
at the center of the ball.
-/

namespace Finsler.Completion.Ellipsoid.Barrier
noncomputable section

def width (R t : ℝ) := 5*(R+t)
def coeff (R t r : ℝ) := r + 2*width R t - 2*t
def weight (R t r : ℝ) := (width R t)^2 + 2*t*r
def allowance (R t r : ℝ) := if r ≤ 2*R then R+t else t

def profile (R t r : ℝ) :=
  let b := width R t
  r - 2*t*Real.log (r+b) + b*(b-2*t)/(r+b)

def loss (R t : ℝ) := 1 - profile R t 1 + profile R t 0

variable {R t r s m : ℝ}

theorem width_pos (hR : 0 < R) (ht : 0 ≤ t) : 0 < width R t := by
  unfold width; positivity

theorem width_ge (hR : 0 < R) (ht : 0 ≤ t) : 2*t ≤ width R t := by
  unfold width; linarith only [hR,ht]

theorem coeff_nn (hR : 0 < R) (ht : 0 ≤ t) (hr : 0 ≤ r) : 0 ≤ coeff R t r := by
  unfold coeff width; linarith only [hR,ht,hr]

theorem weight_nn (ht : 0 ≤ t) (hr : 0 ≤ r) : 0 ≤ weight R t r := by
  unfold weight; positivity

private theorem log_step {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    Real.log a - Real.log b ≤ (a-b)/b := by
  rw [← Real.log_div ha.ne' hb.ne',sub_div,div_self hb.ne']
  exact Real.log_le_sub_one_of_pos (div_pos ha hb)

theorem mono (hR : 0 < R) (ht : 0 ≤ t) (hr : 0 ≤ r) (hrs : r ≤ s) :
    profile R t r ≤ profile R t s := by
  let b := width R t
  have hb : 0 < b := width_pos hR ht
  have hb' : 0 ≤ b - 2*t := sub_nonneg.mpr (width_ge hR ht)
  have hs := hr.trans hrs
  have hu : 0 < r+b := by positivity
  have hv : 0 < s+b := by positivity
  have hl := mul_le_mul_of_nonneg_left (log_step hv hu) (show 0 ≤ 2*t by positivity)
  rw [add_sub_add_right_eq_sub] at hl
  have hh : b*(b-2*t)/(r+b) - b*(b-2*t)/(s+b) ≤ (b-2*t)*((s-r)/(r+b)) := by
    calc
      _ = (b/(s+b)) * ((b-2*t)*((s-r)/(r+b))) := by field_simp; ring
      _ ≤ _ := mul_le_of_le_one_left
        (mul_nonneg hb' (div_nonneg (sub_nonneg.mpr hrs) hu.le))
        ((div_le_one hv).mpr (le_add_of_nonneg_left hs))
  have hx : b*((s-r)/(r+b)) ≤ s-r := by
    rw [← mul_div_assoc,div_le_iff₀ hu]
    nlinarith only [mul_nonneg hr (sub_nonneg.mpr hrs)]
  change r - 2*t*Real.log (r+b) + b*(b-2*t)/(r+b) ≤
    s - 2*t*Real.log (s+b) + b*(b-2*t)/(s+b)
  linarith only [hl,hh,hx]

/-- The reciprocal term prevents ray lengths from appearing in the
coefficient of the logarithm. -/
theorem increment (hR : 0 < R) (ht : 0 ≤ t) (hr : 0 ≤ r) (hs : 0 ≤ s)
    (hm : (s-r)^2 ≤ m) :
    (r+width R t)^2 * (profile R t s - profile R t r) ≤
      coeff R t r * (r*(s-r)) + (weight R t r / width R t) * m := by
  let b := width R t
  have hb : 0 < b := width_pos hR ht
  have hu : 0 < r+b := by positivity
  have hv : 0 < s+b := by positivity
  have hl := mul_le_mul_of_nonneg_left (log_step hu hv) (show 0 ≤ 2*t by positivity)
  rw [add_sub_add_right_eq_sub] at hl
  have lead : profile R t s - profile R t r ≤
      (s-r) + 2*t*((r-s)/(s+b)) + b*(b-2*t)/(s+b) - b*(b-2*t)/(r+b) := by
    change (s - 2*t*Real.log (s+b) + b*(b-2*t)/(s+b)) -
      (r - 2*t*Real.log (r+b) + b*(b-2*t)/(r+b)) ≤ _
    linarith only [hl]
  refine (mul_le_mul_of_nonneg_left lead (sq_nonneg (r+b))).trans ?_
  calc
    _ = coeff R t r * (r*(s-r)) + (weight R t r / (s+b)) * (s-r)^2 := by
      change _ = (r+2*b-2*t)*(r*(s-r)) + ((b^2+2*t*r)/(s+b))*(s-r)^2
      field_simp
      ring
    _ ≤ _ := add_le_add le_rfl
      (mul_le_mul (div_le_div_of_nonneg_left (weight_nn ht hr) hb (le_add_of_nonneg_left hs))
        hm (sq_nonneg _) (div_nonneg (weight_nn ht hr) hb.le))

/-- The radius allowance is only charged near the center. -/
theorem budget (hR : 0 < R) (ht : 0 ≤ t) (hr : 0 ≤ r) :
    coeff R t r * (r + allowance R t r) + (weight R t r / width R t) * (2*(R+t))
      ≤ (r+width R t)^2 := by
  have he : weight R t r / width R t * (2*(R+t)) = (2/5)*weight R t r := by
    rw [div_mul_eq_mul_div,div_eq_iff (width_pos hR ht).ne']
    unfold width; ring
  rw [he]
  unfold allowance coeff weight width
  split
  next hs =>
    nlinarith only [sq_nonneg R,sq_nonneg t,mul_nonneg hR.le ht,mul_nonneg ht hr,
      mul_le_mul_of_nonneg_right hs (add_nonneg hR.le ht)]
  next =>
    nlinarith only [sq_nonneg R,sq_nonneg t,mul_nonneg hR.le ht,mul_nonneg ht hr]

theorem below_identity (hR : 0 < R) (ht : 0 ≤ t) (hr : 0 ≤ r) :
    profile R t r - profile R t 0 ≤ r := by
  let b := width R t
  have hb : 0 < b := width_pos hR ht
  have h : b ≤ r+b := le_add_of_nonneg_left hr
  have hl := mul_le_mul_of_nonneg_left (Real.log_le_log hb h) (show 0 ≤ 2*t by positivity)
  have hd := div_le_div_of_nonneg_left (mul_nonneg hb.le
    (show 0 ≤ b-2*t from sub_nonneg.mpr (width_ge hR ht))) hb h
  change (r - 2*t*Real.log (r+b) + b*(b-2*t)/(r+b)) -
    (0 - 2*t*Real.log (0+b) + b*(b-2*t)/(0+b)) ≤ r
  rw [zero_add]; linarith only [hl,hd]

theorem loss_formula (hR : 0 < R) (ht : 0 ≤ t) :
    loss R t = (width R t - 2*t)/(1 + width R t) +
      2*t * Real.log ((1 + width R t)/width R t) := by
  have hb := width_pos hR ht
  rw [Real.log_div (by positivity) hb.ne']
  simp only [loss,profile,zero_add]
  field_simp
  ring

theorem loss_nonneg (hR : 0 < R) (ht : 0 ≤ t) : 0 ≤ loss R t := by
  unfold loss; linarith only [below_identity hR ht zero_le_one]

end
end Finsler.Completion.Ellipsoid.Barrier
