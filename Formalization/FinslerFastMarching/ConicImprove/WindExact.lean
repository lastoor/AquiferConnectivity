import ConicImprove.WindValue

/-!
# The full positive-part affine terminal problem

An exact formula for the strict measurable-control infimum at every
initial location: a maximum over one scalar of a deterministic integral.
The maximizer prescribes an explicit time-dependent physical steering
control. On the positive affine branch even the scalar maximization
disappears. The final theorem applies to the finite lifted or net schemes
via the scalar setup proved here.
-/

noncomputable section
namespace Conic.Wind
open MeasureTheory Set Clock
open scoped InnerProductSpace
variable {s T k : ℝ} {p x z : E} {g : E → ℝ} {u : Input allow} {y : ℝ → E}

/-- The cost of integrating a supporting affine function at the endpoint. -/
def plane (s T : ℝ) (x : E) (k : ℝ) (p : E) :=
  k + ⟪p,x⟫_ℝ + ∫ t in s..T, H t p

theorem tilt_integrable (traj : law.Solves id s T x u y z) (p : E) :
    IntervalIntegrable (fun t => fee t (u.val t)) volume s T ∧
    IntervalIntegrable (fun t => ⟪p,(u.val t).val⟫_ℝ) volume s T := by
  constructor
  · have h : IntervalIntegrable (fun t => fast t 1 (u.val t).val) volume s T := traj.cost
    simpa only [fast_one] using h
  · have h : IntervalIntegrable (fun t => (u.val t).val) volume s T := traj.vel
    rw [intervalIntegrable_iff] at h ⊢
    exact (innerSL ℝ p).integrable_comp h

theorem tilt_integral (traj : law.Solves id s T x u y z) (p : E) :
    (∫ t in s..T, fee t (u.val t) + ⟪p,(u.val t).val⟫_ℝ) =
      (∫ t in s..T, fee t (u.val t)) + (⟪p,z⟫_ℝ - ⟪p,x⟫_ℝ) := by
  obtain ⟨hf, hi⟩ := tilt_integrable traj p
  rw [intervalIntegral.integral_add hf hi]
  have h : IntervalIntegrable (fun t => (u.val t).val) volume s T := traj.vel
  have he : z - x = ∫ t in s..T, (u.val t).val := traj.terminal
  apply congrArg ((∫ t in s..T, fee t (u.val t)) + ·)
  exact ((innerSL ℝ p).intervalIntegral_comp_comm h).trans
    (by rw [← he]; exact inner_sub_right p z x)

theorem plane_lower (hs : 0 ≤ s) (hst : s ≤ T)
    (supp : ∀ y, k + ⟪p,y⟫_ℝ ≤ g y) {w : ℝ} (hw : w ∈ law.attainable id g allow s T x) :
    plane s T x k p ≤ w := by
  obtain ⟨u,y,z,traj,rfl⟩ := hw
  obtain ⟨hf,hi⟩ := tilt_integrable traj p
  have hi' := intervalIntegral.integral_mono_on hst ((H_continuous p).intervalIntegrable s T)
    (hf.add hi) (fun t ht => tilt_bound (hs.trans ht.1) p (u.val t))
  rw [tilt_integral traj p] at hi'
  change plane s T x k p ≤ (∫ t in s..T, fast t 1 (u.val t).val) + g z
  simp_rw [fast_one]
  unfold plane
  linarith only [hi',supp z]

/-- A supporting slope at the arriving point gives an actual optimizer
among all strict measurable controls and all integral trajectories. -/
theorem plane_least (hs : 0 ≤ s) (hst : s ≤ T)
    (supp : ∀ y, k + ⟪p,y⟫_ℝ ≤ g y)
    (touch : g (curve s x p T) = k + ⟪p,curve s x p T⟫_ℝ) :
    IsLeast (law.attainable id g allow s T x) (plane s T x k p) := by
  refine ⟨⟨policy p,curve s x p,curve s x p T,curve_solves s T x p,?_⟩,
    fun _ hw => plane_lower hs hst supp hw⟩
  have h : (∫ t in s..T, fee t ((policy p).val t) + ⟪p,((policy p).val t).val⟫_ℝ) =
      ∫ t in s..T, H t p := by
    apply intervalIntegral.integral_congr
    rw [uIcc_of_le hst]
    intro t ht
    exact (tilt_equality (hs.trans ht.1) p (steer t p)).mpr rfl
  rw [tilt_integral (curve_solves s T x p) p] at h
  change (∫ t in s..T, fast t 1 ((policy p).val t).val) + g (curve s x p T) = _
  simp_rw [fast_one]
  unfold plane
  linarith only [h,touch]

def payoff (k : ℝ) (p : E) (y : E) := max 0 (k + ⟪p,y⟫_ℝ)

theorem payoff_lip (k : ℝ) (p x y : E) :
    |payoff k p x - payoff k p y| ≤ ‖p‖ * ‖x-y‖ := by
  unfold payoff
  rw [max_comm 0, max_comm 0]
  apply (abs_max_sub_max_le_abs _ _ _).trans
  rw [add_sub_add_left_eq_sub, ← inner_sub_right]
  exact abs_real_inner_le_norm _ _

theorem payoff_setup {m : Mesh} {J : ℕ} (k : ℝ) (p : E) (hJ : (J:ℝ)*m.τ=1)
    (hL : 2 ≤ m.L) (hC : m.L*(1+3) ≤ m.C) (hG : ‖p‖ ≤ m.G) :
    Setup m (payoff k p) J := by
  refine ⟨hJ,hL,hC,fun x y => (payoff_lip k p x y).trans
    (mul_le_mul_of_nonneg_right hG (norm_nonneg _)), 0, ?_⟩
  intro x
  rw [neg_zero]
  exact le_max_left _ _

theorem payoff_support {r : ℝ} (hr : r ∈ Icc (0:ℝ) 1) (k : ℝ) (p y : E) :
    r*k + ⟪r • p,y⟫_ℝ ≤ payoff k p y := by
  rw [real_inner_smul_left, ← mul_add]
  by_cases h : 0 ≤ k + ⟪p,y⟫_ℝ
  · exact (mul_le_of_le_one_left h hr.2).trans (le_max_right _ _)
  · exact (mul_nonpos_of_nonneg_of_nonpos hr.1 (le_of_not_ge h)).trans (le_max_left _ _)

/-- The steering family has an endpoint where an appropriate supporting
plane is active. This includes the kink, where the slope is fractional. -/
theorem payoff_touch (s T k : ℝ) (x p : E) :
    ∃ r ∈ Icc (0:ℝ) 1, payoff k p (curve s x (r • p) T) =
      r*k + ⟪r • p,curve s x (r • p) T⟫_ℝ := by
  let f : ℝ → ℝ := fun r => k + ⟪p,curve s x (r • p) T⟫_ℝ
  have hc : Continuous f := continuous_const.add (continuous_const.inner
    ((curve_continuous s T x).comp (continuous_id.smul continuous_const)))
  have h (r : ℝ) : r*k + ⟪r • p,curve s x (r • p) T⟫_ℝ = r*f r := by
    rw [real_inner_smul_left]
    exact (mul_add r k _).symm
  by_cases h₀ : f 0 ≤ 0
  · refine ⟨0, ⟨le_rfl, zero_le_one⟩, ?_⟩
    rw [h, zero_mul]
    exact max_eq_left h₀
  by_cases h₁ : 0 ≤ f 1
  · refine ⟨1, ⟨zero_le_one, le_rfl⟩, ?_⟩
    rw [h, one_mul]
    exact max_eq_right h₁
  obtain ⟨r,hr,he⟩ := intermediate_value_Icc' zero_le_one hc.continuousOn
    (show 0 ∈ Icc (f 1) (f 0) from ⟨(lt_of_not_ge h₁).le, (lt_of_not_ge h₀).le⟩)
  refine ⟨r,hr,?_⟩
  rw [h]
  change max 0 (f r) = r * f r
  rw [he, max_self, mul_zero]

theorem payoff_least (hs : 0 ≤ s) (hst : s ≤ T) (k : ℝ) (x p : E) :
    ∃ r ∈ Icc (0:ℝ) 1, IsLeast (law.attainable id (payoff k p) allow s T x)
      (plane s T x (r*k) (r • p)) := by
  obtain ⟨r,hr,h⟩ := payoff_touch s T k x p
  exact ⟨r,hr,plane_least hs hst (payoff_support hr k p) h⟩

/-- Exact grid-independent dual formula on the entire transverse plane. -/
theorem payoff_value (hs : 0 ≤ s) (hst : s ≤ T) (k : ℝ) (x p : E) :
    IsGreatest ((fun r : ℝ => plane s T x (r*k) (r • p)) '' Icc (0:ℝ) 1)
      (law.value id (payoff k p) allow s T x) := by
  obtain ⟨r,hr,h⟩ := payoff_least hs hst k x p
  unfold Law.value
  rw [h.csInf_eq]
  refine ⟨⟨r,hr,rfl⟩, ?_⟩
  rintro _ ⟨t,ht,rfl⟩
  exact plane_lower hs hst (payoff_support ht k p) h.1

/-- In the positive affine region the exact formula needs no maximization. -/
theorem payoff_affine (hs : 0 ≤ s) (hst : s ≤ T) (hx : ‖p‖ * (T-s) ≤ k + ⟪p,x⟫_ℝ) :
    law.value id (payoff k p) allow s T x = plane s T x k p := by
  have h := (abs_real_inner_le_norm p (curve s x p T - x)).trans
    (mul_le_mul_of_nonneg_left (curve_bound hst x p) (norm_nonneg p))
  rw [inner_sub_right] at h
  have hp : 0 ≤ k + ⟪p,curve s x p T⟫_ℝ := by linarith only [hx,(abs_le.mp h).1]
  exact (plane_least hs hst (fun y => le_max_right (0:ℝ) (k + ⟪p,y⟫_ℝ))
    (show payoff k p (curve s x p T) = _ from max_eq_right hp)).csInf_eq

/-- The concrete nonconstant benchmark used in the numerical comparison. -/
def benchmark (x : E) := max 0 (2 + x 0)

theorem benchmark_eq : benchmark = payoff 2 (EuclideanSpace.single 0 1) := by
  funext x
  simp [benchmark, payoff, EuclideanSpace.inner_single_left]

theorem benchmark_value (hs : 0 ≤ s) (hst : s ≤ 1) (hx : -1 ≤ x 0) :
    law.value id benchmark allow s 1 x = 2 + x 0 +
      ∫ t in s..(1:ℝ), (1+t)*Real.sqrt 2 - Real.sqrt ((1+t)^2 + 1) := by
  let p : E := EuclideanSpace.single 0 1
  have hp : ‖p‖ = 1 := by simp [p,EuclideanSpace.norm_single]
  have hi : ⟪p,x⟫_ℝ = x 0 := by simp [p,EuclideanSpace.inner_single_left]
  have hx' : ‖p‖ * (1-s) ≤ 2 + ⟪p,x⟫_ℝ := by rw [hp,hi]; linarith
  rw [benchmark_eq, payoff_affine hs hst hx', plane, hi]
  apply congrArg ((2 + x 0) + ·)
  apply intervalIntegral.integral_congr
  rw [uIcc_of_le hst]
  intro t ht
  simp only [H, scale_formula (hs.trans ht.1) p, hp, one_pow]

end Conic.Wind
