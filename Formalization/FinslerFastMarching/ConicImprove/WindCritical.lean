import ConicImprove.WindCone
import ConicImprove.WindValue
import Mathlib.Analysis.SpecialFunctions.Integrals

/-!
# Critical wind: the exact action between any two slices

Set the axial wind speed **equal** to the available self-speed
`1/(1+s)`. The normalized cone is now the *whole* transverse plane,
not the compact unit disk. The critical fast root is quadratic. We
integrate its square completion for all measurable inputs having finite
action, and exhibit an attaining curve for every prescribed endpoint.

The fixed-endpoint statements below are point-to-point *cost* results.
They do not assert continuity at a point target on the terminal slice,
nor do they use the subsequent Lipschitz-terminal truncation there.
-/

noncomputable section
namespace Conic.Wind.Critical
open MeasureTheory Set Clock
open scoped InnerProductSpace

variable {s T G : ℝ} {p x z : E} {g : E → ℝ}
    {R : E → Prop} {u : Input R} {y : ℝ → E}

def admissible (v : E) := Strict 1 1 v
def bounded (G : ℝ) (v : E) := admissible v ∧ ‖v‖ ≤ G

theorem normalized (v : E) : admissible v := critical_strict.mpr zero_lt_one

def law : Law E E E where
  b _ _ v := v
  F t _ q v := weight t * (q^2 + ‖v‖^2) / (2*q)

def cost (t : ℝ) (v : E) := weight t * (1 + ‖v‖^2) / 2

@[simp] theorem law_cost (t : ℝ) (y v : E) :
    law.F t y 1 v = cost t v := by simp [law, cost]

theorem physical (hs : 0 ≤ s) (x : E) {q : ℝ} (hq : 0 < q) (v : E) :
    IsLeast {d | Feasible s 1 q v d} (law.F s x q v) := by
  simpa only [law, weight, max_eq_right hs] using critical_least hs hq v

/-- Effective duration and the unavoidable longitudinal base cost. -/
def duration (s T : ℝ) := Real.log ((1+T)/(1+s))
def base (s T : ℝ) := ((1+T)^2 - (1+s)^2) / 4

theorem duration_pos (hs : 0 ≤ s) (hst : s < T) : 0 < duration s T :=
  Real.log_pos ((one_lt_div (by positivity)).mpr (add_lt_add_left hst 1))

theorem duration_nonneg (hs : 0 ≤ s) (hst : s ≤ T) : 0 ≤ duration s T :=
  Real.log_nonneg ((one_le_div (by positivity)).mpr (add_le_add_left hst 1))

theorem duration_le (hs : 0 ≤ s) (hst : s ≤ T) : duration s T ≤ T-s := by
  have hT := hs.trans hst
  apply (Real.log_le_sub_one_of_pos (by positivity : 0 < (1+T)/(1+s))).trans
  rw [sub_le_iff_le_add, div_le_iff₀ (by positivity)]
  linarith only [mul_nonneg hs (sub_nonneg.mpr hst)]

theorem integral_duration (hs : 0 ≤ s) (hst : s ≤ T) :
    (∫ t in s..T, (weight t)⁻¹) = duration s T := by
  have hT := hs.trans hst
  calc
    _ = ∫ t in s..T, (1+t)⁻¹ := by
      apply intervalIntegral.integral_congr
      rw [uIcc_of_le hst]
      intro t ht
      simp only [weight,max_eq_right (hs.trans ht.1)]
    _ = _ := by
      rw [intervalIntegral.integral_comp_add_left (fun t : ℝ => t⁻¹) 1,
        integral_inv_of_pos (by positivity) (by positivity)]
      rfl

theorem integral_base (hs : 0 ≤ s) (hst : s ≤ T) :
    (∫ t in s..T, weight t / 2) = base s T := by
  calc
    _ = ∫ t in s..T, (1+t)/2 := by
      apply intervalIntegral.integral_congr
      rw [uIcc_of_le hst]
      intro t ht
      simp only [weight,max_eq_right (hs.trans ht.1)]
    _ = _ := by
      rw [intervalIntegral.integral_div, intervalIntegral.integral_comp_add_left
        (fun t : ℝ => t) 1, integral_id, base]
      ring

theorem cont_weight : Continuous weight :=
  continuous_const.add (continuous_const.max continuous_id)
theorem cont_inv : Continuous (fun t => (weight t)⁻¹) :=
  cont_weight.inv₀ (fun t => (weight_pos t).ne')

/-- A single momentum parameter determines a time-varying steering law. -/
def speed (p : E) (t : ℝ) := (weight t)⁻¹ • p
def endpoint (s T : ℝ) (x p : E) := x + duration s T • p
def action (s T : ℝ) (p : E) := base s T + duration s T * ‖p‖^2 / 2
def objective (s T : ℝ) (x : E) (g : E → ℝ) (p : E) :=
  action s T p + g (endpoint s T x p)

theorem speed_continuous (p : E) : Continuous (speed p) := cont_inv.smul continuous_const

theorem speed_bound (p : E) (s : ℝ) : ‖speed p s‖ ≤ ‖p‖ := by
  rw [speed, norm_smul_of_nonneg (inv_pos.mpr (weight_pos s)).le]
  apply mul_le_of_le_one_left (norm_nonneg _)
  exact inv_le_one_of_one_le₀ (le_add_of_nonneg_right (le_max_left _ _))

theorem cost_identity (t : ℝ) (v p : E) :
    cost t v - (weight t/2 - (weight t)⁻¹ * ‖p‖^2 / 2 + ⟪p,v⟫_ℝ) =
      weight t/2 * ‖v - speed p t‖^2 := by
  have hw := weight_pos t
  rw [speed, norm_sub_sq_real, real_inner_smul_right, real_inner_comm p v,
    norm_smul_of_nonneg (inv_pos.mpr hw).le, cost]
  field_simp
  ring

theorem integrated_lower (hs : 0 ≤ s) (hst : s ≤ T)
    (traj : law.Solves id s T x u y z) (p : E) :
    base s T - duration s T * ‖p‖^2 / 2 + ⟪p,z-x⟫_ℝ ≤
      ∫ t in s..T, law.F t (y t) 1 (law.b t (y t) (u.val t)) := by
  have hv : IntervalIntegrable u.val volume s T := traj.vel
  have he : z-x = ∫ t in s..T, u.val t := traj.terminal
  have hi : IntervalIntegrable (fun t => ⟪p,u.val t⟫_ℝ) volume s T := by
    rw [intervalIntegrable_iff] at hv ⊢
    exact (innerSL ℝ p).integrable_comp hv
  have hb := (cont_weight.intervalIntegrable (μ := volume) s T).div_const 2
  have hd := ((cont_inv.intervalIntegrable (μ := volume) s T).mul_const (‖p‖^2)).div_const 2
  have hl := intervalIntegral.integral_mono_on hst ((hb.sub hd).add hi) traj.cost
    (fun t _ => show weight t/2 - (weight t)⁻¹ * ‖p‖^2/2 + ⟪p,u.val t⟫_ℝ ≤
      law.F t (y t) 1 (law.b t (y t) (u.val t)) from by
        rw [law_cost]
        apply sub_nonneg.mp
        exact (cost_identity t (u.val t) p).symm ▸
          mul_nonneg (by have := weight_pos t; positivity) (sq_nonneg _))
  have hinner : (∫ t in s..T, ⟪p,u.val t⟫_ℝ) = ⟪p,z-x⟫_ℝ := by
    rw [he]
    exact (innerSL ℝ p).intervalIntegral_comp_comm hv
  rw [intervalIntegral.integral_add (hb.sub hd) hi, intervalIntegral.integral_sub hb hd,
    integral_base hs hst, intervalIntegral.integral_div, intervalIntegral.integral_mul_const,
    integral_duration hs hst, hinner] at hl
  exact hl

def policy (p : E) (hr : ∀ t, R (speed p t)) : Input R :=
  ⟨speed p, (speed_continuous p).measurable, hr⟩

def path (s : ℝ) (x p : E) (r : ℝ) := x + ∫ t in s..r, speed p t

theorem reaches (hs : 0 ≤ s) (hst : s ≤ T) (x p : E) :
    path s x p T = endpoint s T x p := by
  rw [path, endpoint]
  simp only [speed, intervalIntegral.integral_smul_const, integral_duration hs hst]

theorem solves (hs : 0 ≤ s) (hst : s ≤ T) (x p : E) (hr : ∀ t, R (speed p t)) :
    law.Solves id s T x (policy p hr) (path s x p) (endpoint s T x p) := by
  constructor
  · exact (speed_continuous p).intervalIntegrable s T
  · change IntervalIntegrable (fun t => law.F t (path s x p t) 1 (speed p t)) volume s T
    simp_rw [law_cost]
    exact ((cont_weight.mul (continuous_const.add ((speed_continuous p).norm.pow 2))).div_const
      2).intervalIntegrable s T
  · intro r _
    exact add_sub_cancel_left x _
  · rw [← reaches hs hst]
    exact add_sub_cancel_left x _

theorem integrated_action (hs : 0 ≤ s) (hst : s ≤ T) (p : E) :
    (∫ t in s..T, cost t (speed p t)) = action s T p := by
  have he (t : ℝ) : cost t (speed p t) =
      weight t/2 + (weight t)⁻¹ * ‖p‖^2 / 2 := by
    have hw := weight_pos t
    rw [speed, cost, norm_smul_of_nonneg (inv_pos.mpr hw).le]
    field_simp
    ring
  have hb := (cont_weight.intervalIntegrable (μ := volume) s T).div_const 2
  have hd := ((cont_inv.intervalIntegrable (μ := volume) s T).mul_const (‖p‖^2)).div_const 2
  simp_rw [he]
  rw [intervalIntegral.integral_add hb hd, integral_base hs hst, intervalIntegral.integral_div,
    intervalIntegral.integral_mul_const, integral_duration hs hst, action]

theorem optimal_to_endpoint (hs : 0 ≤ s) (hst : s ≤ T)
    (traj : law.Solves id s T x u y (endpoint s T x p)) :
    action s T p ≤ ∫ t in s..T, law.F t (y t) 1 (law.b t (y t) (u.val t)) := by
  have h := integrated_lower hs hst traj p
  rw [endpoint, add_sub_cancel_left, real_inner_smul_right, real_inner_self_eq_norm_sq] at h
  unfold action
  linarith only [h]

theorem objective_attained (hs : 0 ≤ s) (hst : s ≤ T)
    (x : E) (g : E → ℝ) (p : E) (hr : ∀ t, R (speed p t)) :
    objective s T x g p ∈ law.attainable id g R s T x := by
  refine ⟨policy p hr, path s x p, endpoint s T x p, solves hs hst x p hr, ?_⟩
  change (∫ t in s..T, law.F t (path s x p t) 1 (speed p t)) + _ = _
  simp_rw [law_cost]
  rw [integrated_action hs hst]
  rfl

/-- All actions are compared to this quadratic endpoint kernel, without
a compactness hypothesis or any regularity on the terminal payoff. -/
def kernel (s T : ℝ) (x z : E) := base s T + ‖z-x‖^2 / (2*duration s T)

def momentum (s T : ℝ) (x z : E) := (duration s T)⁻¹ • (z - x)

theorem momentum_reaches (hs : 0 ≤ s) (hst : s < T) (x z : E) :
    endpoint s T x (momentum s T x z) = z := by
  rw [endpoint, momentum, smul_smul, mul_inv_cancel₀ (duration_pos hs hst).ne',
    one_smul, add_sub_cancel]

theorem momentum_action (hs : 0 ≤ s) (hst : s < T) (x z : E) :
    action s T (momentum s T x z) = kernel s T x z := by
  have hd := duration_pos hs hst
  rw [action, kernel, momentum, norm_smul_of_nonneg (inv_pos.mpr hd).le]
  field_simp
  ring

def endpointCosts (s T : ℝ) (x z : E) : Set ℝ :=
  {w | ∃ (u : Input admissible) (y : ℝ → E), law.Solves id s T x u y z ∧
    (∫ t in s..T, law.F t (y t) 1 (law.b t (y t) (u.val t))) = w}

/-- Exact Kropina travel cost even to a prescribed point, for a
strictly positive amount of available progress. -/
theorem endpoint_least (hs : 0 ≤ s) (hst : s < T) (x z : E) :
    IsLeast (endpointCosts s T x z) (kernel s T x z) := by
  let p := momentum s T x z
  have he : endpoint s T x p = z := momentum_reaches hs hst x z
  constructor
  · refine ⟨policy p (fun _ => normalized _), path s x p, ?_, ?_⟩
    · exact he ▸ solves hs hst.le x p (fun _ => normalized _)
    · change (∫ t in s..T, law.F t (path s x p t) 1 (speed p t)) = _
      simp_rw [law_cost]
      rw [integrated_action hs hst.le]
      exact momentum_action hs hst x z
  · rintro _ ⟨u,y,traj,rfl⟩
    have h : law.Solves id s T x u y (endpoint s T x p) := by rw [he]; exact traj
    exact (momentum_action hs hst x z).symm.le.trans (optimal_to_endpoint hs hst.le h)

end Conic.Wind.Critical
