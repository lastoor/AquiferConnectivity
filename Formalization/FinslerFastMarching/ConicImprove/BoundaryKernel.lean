import ConicImprove.Boundary

/-!
# A heterogeneous three-dimensional conic point-target kernel

At longitudinal position `s`, the relative speed is `a(s)>0` and the
wind is `W(s) = √(a(s)^2+c)` along the longitudinal axis. Only the
*difference of squares* `c ≥ 0` is constant. Zero gives the critical
(Kropina) case, and a positive value gives strong wind. The transverse
velocity `v` is per unit longitudinal progress. The local cost is physical
time per unit progress, the smaller root of the navigation equation.

The rationalized formula avoids dividing by c, so the same argument
covers both cases. No differentiability at grazing is used.
-/

noncomputable section
namespace ConicImprove.Boundary.Aligned
open scoped InnerProductSpace
open MeasureTheory

abbrev Y := EuclideanSpace ℝ (Fin 2)
def wind (c a : ℝ) := Real.sqrt (a^2+c)
def base (c a : ℝ) := 1 / (wind c a + a)
def rad (c a : ℝ) (v : Y) := a^2 - c * ‖v‖^2
def extra (c a : ℝ) (v : Y) := ‖v‖^2 / (a + Real.sqrt (rad c a v))
def cost (c a : ℝ) (v : Y) := base c a + extra c a v

/-- Squared speed relative to the wind is a² after dividing the
displacement (1,v) by the positive elapsed time t. -/
def Navigation (c a : ℝ) (v : Y) (t : ℝ) :=
  0 < t ∧ (1 - wind c a * t)^2 + ‖v‖^2 = a^2 * t^2

variable {c a t : ℝ} {v : Y}

theorem wind_sq (hc : 0 ≤ c) : wind c a ^ 2 = a^2 + c :=
  Real.sq_sqrt (by positivity)

theorem base_pos (c : ℝ) (ha : 0 < a) : 0 < base c a :=
  one_div_pos.mpr (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) ha)

theorem extra_nonneg (c : ℝ) (ha : 0 < a) (v : Y) : 0 ≤ extra c a v :=
  div_nonneg (sq_nonneg _) (add_nonneg ha.le (Real.sqrt_nonneg _))

theorem base_slack (hc : 0 ≤ c) (ha : 0 < a) : wind c a - c * base c a = a := by
  have hp : 0 < wind c a + a := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) ha
  rw [base,← mul_div_assoc,mul_one]
  rw [sub_eq_iff_eq_add', ← sub_eq_iff_eq_add, eq_div_iff hp.ne']
  linarith only [wind_sq (a:=a) hc]

theorem extra_slack (ha : 0 < a) (hr : 0 ≤ rad c a v) :
    a - c * extra c a v = Real.sqrt (rad c a v) := by
  have hp := add_pos_of_pos_of_nonneg ha (Real.sqrt_nonneg (rad c a v))
  rw [extra,← mul_div_assoc,sub_eq_iff_eq_add']
  rw [← sub_eq_iff_eq_add,eq_div_iff hp.ne']
  have he := Real.sq_sqrt hr
  unfold rad at *
  linarith only [he]

theorem extra_identity (ha : 0 < a) (hr : 0 ≤ rad c a v) :
    extra c a v * (2*a - c * extra c a v) = ‖v‖^2 := by
  rw [show 2*a - c * extra c a v = a + Real.sqrt (rad c a v)
      by linarith only [extra_slack ha hr]]
  exact div_mul_cancel₀ _ (add_pos_of_pos_of_nonneg ha (Real.sqrt_nonneg _)).ne'

theorem cost_slack (hc : 0 ≤ c) (ha : 0 < a) (hr : 0 ≤ rad c a v) :
    wind c a - c * cost c a v = Real.sqrt (rad c a v) := by
  rw [cost, mul_add, ← sub_sub, base_slack hc ha, extra_slack ha hr]

theorem cost_navigation (hc : 0 ≤ c) (ha : 0 < a) (hr : 0 ≤ rad c a v) :
    Navigation c a v (cost c a v) := by
  have hb : base c a * (wind c a + a) = 1 := by
    exact div_mul_cancel₀ _ (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) ha).ne'
  have hi : cost c a v * (2*wind c a - c*cost c a v) = 1 + ‖v‖^2 := by
    rw [cost]
    have hs := base_slack hc ha
    linarith only [hb, extra_identity ha hr, congrArg (fun z => base c a*z) hs,
      congrArg (fun z => extra c a v*z) hs]
  refine ⟨add_pos_of_pos_of_nonneg (base_pos c ha) (extra_nonneg c ha v),?_⟩
  linarith only [hi, congrArg (fun z => z * cost c a v ^ 2) (wind_sq (a:=a) hc)]

theorem navigation_quadratic (hc : 0 ≤ c) (h : Navigation c a v t) :
    c*t^2 - 2*wind c a*t + 1 + ‖v‖^2 = 0 := by
  linarith only [h.2,congrArg (fun z => z * t^2) (wind_sq (a:=a) hc)]

theorem navigation_disc (hc : 0 ≤ c) (h : Navigation c a v t) :
    (wind c a - c*t)^2 = rad c a v := by
  unfold rad
  linarith only [wind_sq (a:=a) hc,congrArg (fun z => c * z) (navigation_quadratic hc h)]

/-- The local conic cost is the fast physical root, not an arbitrary
convex running cost. Negative discriminants are impossible. -/
theorem fast_root (hc : 0 ≤ c) (ha : 0 < a) :
    (0 ≤ rad c a v ↔ ∃ t, Navigation c a v t) ∧
    (0 ≤ rad c a v → IsLeast {t | Navigation c a v t} (cost c a v)) := by
  refine ⟨⟨fun h => ⟨_,cost_navigation hc ha h⟩,
    fun ⟨_,h⟩ => (navigation_disc hc h) ▸ sq_nonneg _⟩,?_⟩
  intro hr
  refine ⟨cost_navigation hc ha hr,?_⟩
  intro t ht
  change Navigation c a v t at ht
  rcases hc.eq_or_lt with h0|hp
  · have hw : 0 < wind c a := Real.sqrt_pos.mpr (by positivity)
    have hu := navigation_quadratic hc (cost_navigation hc ha hr)
    have hv := navigation_quadratic hc ht
    rw [← h0] at hu hv hw ⊢
    apply le_of_mul_le_mul_left _ hw
    linarith only [hu,hv]
  · have hh := congrArg Real.sqrt (navigation_disc hc ht)
    rw [Real.sqrt_sq_eq_abs, ← cost_slack hc ha hr] at hh
    apply le_of_mul_le_mul_left _ hp
    linarith only [(le_abs_self _).trans_eq hh]

/-- Perspective scaling is exact, including a grazing control. -/
theorem scale {b : ℝ} (hb : 0 < b) (ha : 0 < a) (c : ℝ) (v : Y) :
    rad c (b*a) (b • v) = b^2 * rad c a v ∧
    extra c (b*a) (b • v) = b * extra c a v := by
  have hd : rad c (b*a) (b • v) = b^2 * rad c a v := by
    rw [rad,rad,norm_smul,Real.norm_of_nonneg hb.le]
    ring
  refine ⟨hd,?_⟩
  rw [extra,extra,hd,Real.sqrt_mul (sq_nonneg _),Real.sqrt_sq hb.le,
    norm_smul,Real.norm_of_nonneg hb.le,← mul_add]
  have hp := add_pos_of_pos_of_nonneg ha (Real.sqrt_nonneg (rad c a v))
  field_simp
  ring

/-- Every nonnegative scalar p supplies a supporting inequality.
It is valid right up to grazing. -/
theorem support (ha : 0 < a) (hr : 0 ≤ rad c a v) (p : ℝ) :
    2 * p * ‖v‖ ≤ extra c a v + p^2 * (2*a - c*extra c a v) := by
  have hp : 0 < 2*a - c*extra c a v := by
    linarith only [extra_slack ha hr,ha,Real.sqrt_nonneg (rad c a v)]
  apply le_of_mul_le_mul_right _ hp
  linarith only [sq_nonneg (p * (2*a - c*extra c a v) - ‖v‖), extra_identity ha hr]

end ConicImprove.Boundary.Aligned
