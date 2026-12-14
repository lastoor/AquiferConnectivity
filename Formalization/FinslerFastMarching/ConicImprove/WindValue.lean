import ConicImprove.WindNet
import Mathlib.MeasureTheory.Integral.DominatedConvergence
import Mathlib.Tactic.LinearCombination

/-!
# An analytic value and an explicit strict steering law

The terminal data `g(x) = max(0, k + ⟪p,x⟫)` have a corner. No smooth
value, PDE solution, optimal trajectory, or control approximation is
assumed. The exact support calculation gives a strictly interior
minimizer and a quadratic defect. Integrating this identity yields an
attained lower bound whenever the terminal slope is supported at the
steered arrival. A scalar intermediate-value argument handles even
the corner, for **every** initial location.
-/

noncomputable section
namespace Conic.Wind
open MeasureTheory Set Clock
open scoped InnerProductSpace

variable {s T : ℝ} {p x : E} {k : ℝ}
attribute [local instance] diskBorel

/-- A continuous extension to negative progress is used only to meet
the real-line measurability convention for controls. -/
def weight (s : ℝ) := 1 + max 0 s
def scale (s : ℝ) (p : E) := Real.sqrt (weight s ^ 2 + ‖p‖^2)
def H (s : ℝ) (p : E) := (1+s)*Real.sqrt 2 - scale s p

theorem weight_pos (s : ℝ) : 0 < weight s :=
  add_pos_of_pos_of_nonneg zero_lt_one (le_max_left _ _)

theorem scale_gt (s : ℝ) (p : E) : ‖p‖ < scale s p :=
  (Real.lt_sqrt (norm_nonneg _)).mpr (lt_add_of_pos_left _ (sq_pos_of_pos (weight_pos s)))

theorem scale_pos (s : ℝ) (p : E) : 0 < scale s p :=
  (norm_nonneg _).trans_lt (scale_gt s p)

theorem scale_sq (s : ℝ) (p : E) : scale s p ^ 2 = weight s ^ 2 + ‖p‖^2 :=
  Real.sq_sqrt (by positivity)

theorem scale_formula (hs : 0 ≤ s) (p : E) :
    scale s p = Real.sqrt ((1+s)^2 + ‖p‖^2) := by simp [scale, weight, hs]

theorem steer_norm (s : ℝ) (p : E) :
    ‖(-(scale s p)⁻¹) • p‖ = ‖p‖ / scale s p := by
  rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_of_pos (inv_pos.mpr (scale_pos s p)),
    div_eq_inv_mul]

def steer (s : ℝ) (p : E) : A :=
  ⟨(-(scale s p)⁻¹) • p, by
    rw [steer_norm]
    exact ((div_lt_one (scale_pos s p)).mpr (scale_gt s p)).le⟩

theorem steer_allowed (s : ℝ) (p : E) : allow (steer s p) := by
  unfold allow steer
  dsimp
  rw [steer_norm]
  exact (div_lt_one (scale_pos s p)).mpr (scale_gt s p)

theorem steer_cap (s : ℝ) (p : E) : cap (steer s p) = weight s / scale s p := by
  have hp := scale_pos s p
  apply (sq_eq_sq₀ (cap_bounds _).1 (div_nonneg (weight_pos s).le hp.le)).mp
  rw [cap_sq]
  change 1 - ‖(-(scale s p)⁻¹) • p‖ ^ 2 = _
  rw [steer_norm]
  field_simp
  linarith only [scale_sq s p]

theorem steer_continuous : Continuous (fun z : E × ℝ => steer z.2 z.1) := by
  have hw : Continuous (fun z : E × ℝ => weight z.2) :=
    continuous_const.add (continuous_const.max continuous_snd)
  have hd : Continuous (fun z : E × ℝ => scale z.2 z.1) :=
    ((hw.pow 2).add (continuous_fst.norm.pow 2)).sqrt
  exact ((hd.inv₀ (fun z => (scale_pos _ _).ne')).neg.smul continuous_fst).subtype_mk _

theorem steer_time (p : E) : Continuous (fun t => steer t p) :=
  by
    have hw : Continuous weight := continuous_const.add (continuous_const.max continuous_id)
    have hd : Continuous (fun t => scale t p) := ((hw.pow 2).add continuous_const).sqrt
    exact ((hd.inv₀ (fun t => (scale_pos t p).ne')).neg.smul continuous_const).subtype_mk _

theorem H_continuous (p : E) : Continuous (fun t => H t p) := by
  have hw : Continuous weight := continuous_const.add (continuous_const.max continuous_id)
  exact ((continuous_const.add continuous_id).mul continuous_const).sub
    (((hw.pow 2).add continuous_const).sqrt)

/-- Exact loss identity on the lifted hemisphere. In particular the
stationary fee plus a transverse tilt has a *unique* control minimizer. -/
theorem tilt_gap (hs : 0 ≤ s) (p : E) (a : A) :
    2 * (fee s a + ⟪p,a.val⟫_ℝ - H s p) =
      scale s p * (‖a.val - (steer s p).val‖^2 + (cap a - cap (steer s p))^2) := by
  have hinner : scale s p * ⟪a.val, (steer s p).val⟫_ℝ = -⟪p,a.val⟫_ℝ := by
    change scale s p * ⟪a.val, (-(scale s p)⁻¹) • p⟫_ℝ = _
    rw [real_inner_smul_right, real_inner_comm p a.val]
    have hd := scale_pos s p
    field_simp
  have hcap : scale s p * cap (steer s p) = 1 + s := by
    rw [steer_cap, mul_div_cancel₀ _ (scale_pos s p).ne', weight, max_eq_right hs]
  rw [norm_sub_sq_real]
  unfold fee H
  linear_combination -scale s p * cap_sq a - scale s p * cap_sq (steer s p)
    + 2 * hinner + 2 * cap a * hcap

theorem tilt_bound (hs : 0 ≤ s) (p : E) (a : A) :
    H s p ≤ fee s a + ⟪p,a.val⟫_ℝ := by
  have h := tilt_gap hs p a
  have h' := mul_nonneg (scale_pos s p).le (add_nonneg
    (sq_nonneg ‖a.val - (steer s p).val‖) (sq_nonneg (cap a - cap (steer s p))))
  linarith only [h, h']

theorem tilt_equality (hs : 0 ≤ s) (p : E) (a : A) :
    fee s a + ⟪p,a.val⟫_ℝ = H s p ↔ a = steer s p := by
  have h := tilt_gap hs p a
  constructor
  · intro he
    rw [he, sub_self, mul_zero] at h
    have hz := (mul_eq_zero.mp h.symm).resolve_left (scale_pos s p).ne'
    have he' : ‖a.val - (steer s p).val‖ ^ 2 = 0 := by
      linarith only [hz, sq_nonneg ‖a.val - (steer s p).val‖, sq_nonneg (cap a - cap (steer s p))]
    exact Subtype.ext (sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp he')))
  · rintro rfl
    simp only [sub_self, norm_zero, zero_pow (by decide : 2 ≠ 0), add_zero, mul_zero] at h
    linarith only [h]

/-- A strict control and its entire path, including its terminal point. -/
def policy (p : E) : Input allow :=
  ⟨fun t => steer t p, (steer_time p).measurable, fun _ => steer_allowed _ _⟩

def curve (s : ℝ) (x p : E) (r : ℝ) := x + ∫ t in s..r, (steer t p).val

theorem curve_solves (s T : ℝ) (x p : E) :
    law.Solves id s T x (policy p) (curve s x p) (curve s x p T) := by
  constructor
  · exact (continuous_subtype_val.comp (steer_time p)).intervalIntegrable s T
  · change IntervalIntegrable (fun t => fast t 1 (steer t p).val) volume s T
    simp_rw [fast_one]
    have hc := cap_continuous.comp (steer_time p)
    exact ((continuous_const.add continuous_id).mul
      (continuous_const.sub hc)).intervalIntegrable s T
  · intro r _
    exact add_sub_cancel_left x _
  · exact add_sub_cancel_left x _

theorem curve_continuous (s T : ℝ) (x : E) :
    Continuous (fun p => curve s x p T) := by
  have hc : Continuous (Function.uncurry (fun p t => (steer t p).val)) :=
    continuous_subtype_val.comp steer_continuous
  exact continuous_const.add
    (intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hc s T)

theorem curve_bound (hst : s ≤ T) (x p : E) :
    ‖curve s x p T - x‖ ≤ T - s := by
  rw [curve, add_sub_cancel_left]
  have h := intervalIntegral.norm_integral_le_of_norm_le_const
    (a := s) (b := T) (f := fun t => (steer t p).val) (fun t _ => (steer t p).2)
  simpa [abs_of_nonneg (sub_nonneg.mpr hst)] using h

end Conic.Wind
