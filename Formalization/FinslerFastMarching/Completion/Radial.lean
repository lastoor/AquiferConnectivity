import Completion.Theorem
import Completion.Obstruction

/-!
# A genuine 3D static conic example

On the unit ball take W(x) = x / max(1, 2‖x‖) and allowed velocities
W(x) + (1-‖W(x)‖) B. In the entire outer half-shell the ball is tangent
to the origin, so upstream motion is impossible. Its fastest radial speed
is exactly one. We verify the original support tests for u=(1-‖x‖)₊.
-/

namespace Finsler.Completion.Radial
open scoped InnerProductSpace
open Finsler.RegularError (Domain Grid Viscosity contact_slope short_step)
open Finsler.Regular (Triangles FaceAction RegularResult)
noncomputable section

theorem radial (x : E) : ∃ q : E, ‖q‖ = 1 ∧ x = ‖x‖ • q := by
  by_cases h : x = 0
  · subst x
    exact ⟨Kropina.e, Kropina.norm_e, by simp⟩
  have hp := norm_pos_iff.mpr h
  refine ⟨(‖x‖⁻¹ : ℝ) • x, ?_, ?_⟩
  · rw [norm_smul, Real.norm_of_nonneg (inv_pos.mpr hp).le, inv_mul_cancel₀ hp.ne']
  · rw [smul_smul, mul_inv_cancel₀ hp.ne', one_smul]

theorem open_iff (x : E) : x ∈ Metric.ball (0:E) 1 ↔ ‖x‖ < 1 := by
  rw [Metric.mem_ball, dist_eq_norm, sub_zero]

theorem closed_iff (x : E) : x ∈ Metric.closedBall (0:E) 1 ↔ ‖x‖ ≤ 1 := by
  rw [Metric.mem_closedBall, dist_eq_norm, sub_zero]

def domain : Domain where
  inside := Metric.ball 0 1
  body := Metric.closedBall 0 1
  r := 1
  radius_nonneg := zero_le_one
  incl := Metric.ball_subset_closedBall
  isOpen := Metric.isOpen_ball
  compact := isCompact_closedBall _ _
  convex := convex_closedBall _ _
  near x hx := by
    obtain ⟨q, hq, he⟩ := radial x
    have hlt := (open_iff x).mp hx
    refine ⟨q, (closed_iff q).mpr hq.le, fun h => (open_iff q).mp h |>.ne hq, ?_⟩
    rw [show x - q = (‖x‖ - 1) • q by rw [sub_smul, one_smul, ← he], norm_smul,
      Real.norm_eq_abs, abs_of_nonpos (sub_nonpos.mpr hlt.le), hq, mul_one]
    linarith only [norm_nonneg x]
  support y hy hny := by
    have hyn := le_antisymm ((closed_iff y).mp hy)
      (le_of_not_gt (fun h => hny ((open_iff y).mpr h)))
    refine ⟨y,hyn,fun x hx => ?_⟩
    have h := real_inner_le_norm y x
    rw [hyn, one_mul] at h
    rw [inner_sub_right,real_inner_self_eq_norm_sq,hyn]
    linarith only [h,(open_iff x).mp hx]

def scale (x : E) : ℝ := max (2 * ‖x‖) 1
def wind (x : E) : E := (scale x)⁻¹ • x

theorem scale_ge (x : E) : 1 ≤ scale x := le_max_right _ _
theorem scale_pos (x : E) : 0 < scale x := zero_lt_one.trans_le (scale_ge x)

theorem unwind (x : E) : scale x • wind x = x := by
  rw [wind, smul_smul, mul_inv_cancel₀ (scale_pos x).ne', one_smul]

theorem wind_norm (x : E) : ‖wind x‖ = ‖x‖ / scale x := by
  rw [wind, norm_smul, Real.norm_of_nonneg (inv_pos.mpr (scale_pos x)).le, inv_mul_eq_div]

theorem wind_bound (x : E) : ‖wind x‖ ≤ 1/2 := by
  rw [wind_norm, div_le_iff₀ (scale_pos x)]
  linarith only [show 2 * ‖x‖ ≤ scale x from le_max_left _ _]

theorem wind_lip (x y : E) : ‖wind x - wind y‖ ≤ 2 * ‖x-y‖ := by
  have h : |scale y - scale x| ≤ 2 * ‖x-y‖ := by
    apply (abs_max_sub_max_le_abs _ _ _).trans
    rw [← mul_sub, abs_mul, abs_of_nonneg (show (0:ℝ) ≤ 2 by norm_num), norm_sub_rev x y]
    exact mul_le_mul_of_nonneg_left (abs_norm_sub_norm_le _ _) (by norm_num)
  have he : scale x • (wind x - wind y) = x-y + (scale y - scale x) • wind y := by
    rw [smul_sub, sub_smul, unwind x, unwind y]
    abel
  have hn := norm_add_le (x-y) ((scale y - scale x) • wind y)
  rw [← he, norm_smul, norm_smul, Real.norm_of_nonneg (scale_pos x).le, Real.norm_eq_abs] at hn
  have ht := mul_le_mul h (wind_bound y) (norm_nonneg _) (by positivity)
  have hs := mul_le_mul_of_nonneg_right (scale_ge x) (norm_nonneg (wind x - wind y))
  linarith only [hs,ht,hn]

def vel (x z : E) : E := wind x + (1 - ‖wind x‖) • z
def body (x : E) : Set E := vel x '' Metric.closedBall 0 1

theorem slack (x : E) : 0 < 1 - ‖wind x‖ := by linarith only [wind_bound x]

theorem speed (x z : E) (hz : ‖z‖ ≤ 1) : ‖vel x z‖ ≤ 1 := by
  have h := norm_add_le (wind x) ((1 - ‖wind x‖) • z)
  rw [norm_smul, Real.norm_of_nonneg (slack x).le] at h
  unfold vel
  linarith only [h, mul_le_mul_of_nonneg_left hz (slack x).le]

def field : Field domain where
  K := body
  V := 1
  L := 4
  Lnn := by norm_num
  compact x _ := (isCompact_closedBall _ _).image
    (continuous_const.add (continuous_const.smul continuous_id))
  zero x _ := by
    refine ⟨(1-‖wind x‖)⁻¹ • (-wind x), (closed_iff _).mpr ?_, ?_⟩
    · rw [norm_smul, Real.norm_of_nonneg (inv_pos.mpr (slack x)).le, norm_neg,
        inv_mul_eq_div, div_le_iff₀ (slack x)]
      linarith only [wind_bound x]
    · rw [vel, smul_smul, mul_inv_cancel₀ (slack x).ne', one_smul, add_neg_cancel]
  bound x _ v hv := by
    obtain ⟨z,hz,rfl⟩ := hv
    exact speed x z ((closed_iff _).mp hz)
  near x _ y _ v hv := by
    obtain ⟨z,hz,rfl⟩ := hv
    refine ⟨vel y z, ⟨z,hz,rfl⟩,?_⟩
    have he : vel x z - vel y z = wind x - wind y + (‖wind y‖-‖wind x‖) • z := by
      unfold vel
      rw [sub_smul, sub_smul, sub_smul, one_smul]
      abel
    rw [he]
    apply (norm_add_le _ _).trans
    rw [norm_smul, Real.norm_eq_abs, abs_sub_comm]
    have h := mul_le_mul (abs_norm_sub_norm_le (wind x) (wind y)) ((closed_iff _).mp hz)
      (norm_nonneg _) (norm_nonneg _)
    linarith only [wind_lip x y, h]

theorem aligned {x q : E} (hx : x = ‖x‖ • q) : wind x = ‖wind x‖ • q := by
  rw [wind_norm, div_eq_inv_mul, mul_smul, ← hx]
  rfl

theorem emits {x q : E} (hq : ‖q‖ = 1) (hx : x = ‖x‖ • q) : q ∈ field.K x := by
  refine ⟨q, (closed_iff q).mpr hq.le, ?_⟩
  rw [vel, sub_smul, one_smul, ← aligned hx]
  abel

/-- The original body is tangent to the origin throughout a nonempty
shell, not merely at the absorbing boundary. -/
theorem no_upstream {x q : E} (ho : 1/2 ≤ ‖x‖)
    (hq : ‖q‖ = 1) (hx : x = ‖x‖ • q) (v : E) (hv : v ∈ field.K x) :
    0 ≤ ⟪q,v⟫_ℝ := by
  have hw : ‖wind x‖ = 1/2 := by
    rw [wind_norm, scale, max_eq_left (by linarith only [ho] : 1 ≤ 2*‖x‖),
      div_eq_iff (by linarith only [ho] : 2*‖x‖ ≠ 0)]
    ring
  obtain ⟨z,hz,rfl⟩ := hv
  have h := (abs_le.mp (abs_real_inner_le_norm q z)).1
  rw [hq, one_mul] at h
  rw [vel, inner_add_right, real_inner_smul_right, hw, aligned hx, real_inner_smul_right,
      hw, real_inner_self_eq_norm_sq, hq]
  linarith only [h,(closed_iff _).mp hz]

def value (x : E) : ℝ := max (1-‖x‖) 0

theorem value_on {x : E} (hx : x ∈ domain.body) : value x = 1-‖x‖ :=
  max_eq_left (sub_nonneg.mpr ((closed_iff x).mp hx))

theorem value_lip (x y : E) : |value x - value y| ≤ 1 * ‖x-y‖ := by
  apply (abs_max_sub_max_le_abs _ _ _).trans
  rw [sub_sub_sub_cancel_left, abs_sub_comm, one_mul]
  exact abs_norm_sub_norm_le x y

theorem value_zero (x : E) (hx : x ∉ domain.inside) : value x = 0 :=
  max_eq_right (sub_nonpos.mpr (le_of_not_gt (fun h => hx ((open_iff x).mpr h))))

theorem radial_norm {x q : E} (hq : ‖q‖ = 1) (hx : x = ‖x‖ • q)
    {t : ℝ} (ht : 0 ≤ t) : ‖x+t • q‖ = ‖x‖ + t := by
  rw [show x+t • q = (‖x‖ + t) • q by rw [add_smul, ← hx],
    norm_smul, Real.norm_of_nonneg (add_nonneg (norm_nonneg _) ht), hq, mul_one]

theorem intrinsic : Intrinsic field value 1 where
  nonneg _ := le_max_right _ _
  zero := value_zero
  lip := value_lip
  upper y hy p C hc test := by
    have hs : ‖-p‖ ≤ 1 := by
      apply contact_slope hy hc zero_lt_one
      intro z hz
      rw [inner_neg_left]
      linarith only [test z hz, (abs_le.mp (value_lip z y)).1]
    have hy' := domain.incl hy
    obtain ⟨w,hw,he⟩ := (maximizes_support (field.compact y hy')
      ⟨0,field.zero y hy'⟩ (-p)).1
    rw [← he]
    have hw' : ‖w‖ ≤ 1 := field.bound y hy' w hw
    simpa only [one_mul] using
      (real_inner_le_norm (-p) w).trans (mul_le_mul hs hw' (norm_nonneg _) zero_le_one)
  lower y hy p C hc test := by
    obtain ⟨q,hq,he⟩ := radial y
    have hy' := domain.incl hy
    refine le_trans ?_ ((maximizes_support (field.compact y hy')
      ⟨0,field.zero y hy'⟩ (-p)).2 q (emits hq he))
    by_contra! hlt
    rw [inner_neg_left] at hlt
    have hp : 0 < 1 + ⟪p,q⟫_ℝ := by linarith only [hlt]
    obtain ⟨t,ht,hmem,hsm⟩ := short_step hy (show 0 < ‖q‖ by rw [hq]; exact zero_lt_one) hc hp
    have h := test _ hmem
    rw [add_sub_cancel_left, real_inner_smul_right, norm_smul, Real.norm_of_nonneg ht.le,
      hq, mul_one, value_on hmem, value_on hy', radial_norm hq he ht.le] at h
    rw [hq, mul_one] at hsm
    linarith only [h,mul_lt_mul_of_pos_left hsm ht]

/-- A polygonal path uses a fixed admissible velocity on each segment
at every point of that segment. -/
inductive Path : E → E → ℝ → Prop
| leg (x v : E) (t : ℝ) (ht : 0 ≤ t)
    (hv : ∀ s : ℝ, 0 ≤ s → s ≤ t → v ∈ field.K (x+s • v)) : Path x (x+t • v) t
| join {x y z : E} {r s : ℝ} : Path x y r → Path y z s → Path x z (r+s)

theorem Path.lower {x y : E} {t : ℝ} (h : Path x y t) : ‖y‖ ≤ ‖x‖ + t := by
  induction h with
  | leg x v t ht hv =>
    have hh := hv 0 le_rfl ht
    obtain ⟨z,hz,he⟩ := hh
    have hn : ‖v‖ ≤ 1 := he ▸ speed _ z ((closed_iff _).mp hz)
    apply (norm_add_le _ _).trans
    rw [norm_smul, Real.norm_of_nonneg ht]
    linarith only [mul_le_mul_of_nonneg_left hn ht]
  | join _ _ ih jh => linarith only [ih,jh]

/-- An actual attained exit value for the variable, partly conic field
over admissible polygonal paths; no eikonal property is used here. -/
theorem polygonal_value {x : E} (hx : x ∈ domain.body) :
    IsLeast {t | ∃ y, y ∉ domain.inside ∧ Path x y t} (value x) := by
  refine ⟨?_,?_⟩
  · obtain ⟨q,hq,he⟩ := radial x
    have h0 := intrinsic.nonneg x
    refine ⟨x+(value x) • q,?_,Path.leg x q _ h0 ?_⟩
    · intro hy
      have h := (open_iff _).mp hy
      rw [radial_norm hq he h0, value_on hx] at h
      linarith only [h]
    · intro s hs _
      apply emits hq
      rw [radial_norm hq he hs, add_smul, ← he]
  · rintro t ⟨y,hy,p⟩
    have h : 1 ≤ ‖y‖ := le_of_not_gt (fun h => hy ((open_iff _).mpr h))
    rw [value_on hx]
    linarith only [h,p.lower]

/-- At the maximal certified completion radius the regularized body is
the full unit ball. The exact values agree, despite different directions. -/
theorem completed_body (x : E) : fill (field.K x) 1 = Metric.closedBall 0 1 := by
  apply Set.Subset.antisymm
  · refine fill_in_ball ?_ le_rfl
    rintro v ⟨z,hz,rfl⟩
    exact speed _ z ((closed_iff _).mp hz)
  · intro v hv
    exact subset_convexHull ℝ _ (Or.inr ((closed_iff _).mp hv))

/-- A non-vacuous specialization of the static reduction. -/
theorem completed_value :
    ∀ v, Viscosity (field.completed zero_lt_one (show 1 ≤ field.V from le_rfl)) v → value = v :=
  (intrinsic.exact_completion zero_lt_one (show 1 ≤ field.V from le_rfl) (by norm_num)).2

end
end Finsler.Completion.Radial
