import ConicImprove.LiftBenchmark

/-!
# Exact radial terminal penalties in a progress-varying strong wind

This check is genuinely two-coordinate and allows the optimizer to
arrive exactly at the kink. It is NOT a hard point constraint. An
arbitrary Lipschitz terminal cost is then the lower envelope of these
penalties. No torus, spatial heterogeneity or obstacle is assumed here.
-/

noncomputable section
namespace Conic.Lift.Radial
open Conic.Wind MeasureTheory Set Clock
open scoped InnerProductSpace
variable {s T G r : ℝ} {x z e : E}

/-- Pick the direction pointing from the terminal center to the start.
At the center any unit direction works. -/
theorem axis (x z : E) : ∃ e : E, ‖e‖ = 1 ∧ x-z = ‖x-z‖ • e := by
  by_cases h : x-z = 0
  · exact ⟨EuclideanSpace.single 0 1, by simp [EuclideanSpace.norm_single], by simp [h]⟩
  refine ⟨‖x-z‖⁻¹ • (x-z), ?_, (smul_inv_smul₀ (norm_ne_zero_iff.mpr h) _).symm⟩
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity), inv_mul_cancel₀
    (norm_ne_zero_iff.mpr h)]

def penalty (G : ℝ) (z x : E) := G * ‖x-z‖

def dual (s T d r : ℝ) :=
  r*d + ∫ t in s..T, (1+t)*Real.sqrt 2 - Real.sqrt ((1+t)^2 + r^2)

theorem supporting (he : ‖e‖ = 1) (hr : r ∈ Icc (0:ℝ) G) (z y : E) :
    -⟪r • e,z⟫_ℝ + ⟪r • e,y⟫_ℝ ≤ penalty G z y := by
  rw [neg_add_eq_sub, ← inner_sub_right]
  apply (abs_le.mp (abs_real_inner_le_norm (r • e) (y-z))).2.trans
  rw [norm_smul_of_nonneg hr.1,he,mul_one]
  exact mul_le_mul_of_nonneg_right hr.2 (norm_nonneg _)

theorem axis_inner (he : ‖e‖ = 1) (hx : x-z = ‖x-z‖ • e) :
    ⟪e,x-z⟫_ℝ = ‖x-z‖ := by
  conv_lhs => rw [hx]
  rw [real_inner_smul_right,real_inner_self_eq_norm_sq,he,one_pow,mul_one]

theorem plane_eq (hs : 0 ≤ s) (hst : s ≤ T) (he : ‖e‖ = 1) (hx : x-z = ‖x-z‖ • e)
    (r : ℝ) :
    plane s T x (-⟪r • e,z⟫_ℝ) (r • e) = dual s T ‖x-z‖ r := by
  rw [plane,neg_add_eq_sub,← inner_sub_right,real_inner_smul_left,axis_inner he hx]
  apply congrArg ((r*‖x-z‖) + ·)
  apply intervalIntegral.integral_congr
  rw [uIcc_of_le hst]
  intro t ht
  simp only [H,scale_formula (hs.trans ht.1),norm_smul,he,mul_one,Real.norm_eq_abs,sq_abs]

/-- The controlled endpoint stays on one line. Its signed location
is the component of the displacement from z in direction e. -/
theorem collinear (s T : ℝ) (he : ‖e‖ = 1) (hx : x-z = ‖x-z‖ • e) (r : ℝ) :
    curve s x (r • e) T - z = ⟪e,curve s x (r • e) T - z⟫_ℝ • e := by
  have h : curve s x (r • e) T - z =
      (‖x-z‖ + ∫ t in s..T, -(scale t (r • e))⁻¹ * r) • e := by
    rw [curve, add_sub_right_comm, hx, norm_smul_of_nonneg (norm_nonneg _), he, mul_one, add_smul, ← intervalIntegral.integral_smul_const]
    apply congrArg ((‖x-z‖ • e) + ·)
    apply intervalIntegral.integral_congr
    intro t _
    exact smul_smul _ _ _
  rw [h,real_inner_smul_right,real_inner_self_eq_norm_sq,he,one_pow,mul_one]

/-- If the maximal slope would cross the terminal center, reduce its
magnitude until the endpoint coincides with z. Otherwise the trajectory
with slope G is already optimal. -/
theorem touch (s T : ℝ) (hG : 0 ≤ G) (he : ‖e‖ = 1) (hx : x-z = ‖x-z‖ • e) :
    ∃ r ∈ Icc (0:ℝ) G, penalty G z (curve s x (r • e) T) =
      -⟪r • e,z⟫_ℝ + ⟪r • e,curve s x (r • e) T⟫_ℝ := by
  let f := fun r : ℝ => ⟪e,curve s x (r • e) T - z⟫_ℝ
  have hc : Continuous f := continuous_const.inner
    (((curve_continuous s T x).comp (continuous_id.smul continuous_const)).sub continuous_const)
  have h₀ : 0 ≤ f 0 := by
    have h : curve s x ((0:ℝ) • e) T = x := by simp [curve,steer]
    unfold f
    rw [h,axis_inner he hx]
    exact norm_nonneg _
  have h (r : ℝ) : penalty G z (curve s x (r • e) T) = G * |f r| := by
    rw [penalty,collinear s T he hx r,norm_smul,he,mul_one,Real.norm_eq_abs]
  by_cases hu : 0 ≤ f G
  · refine ⟨G,⟨hG,le_rfl⟩,?_⟩
    rw [h,abs_of_nonneg hu,neg_add_eq_sub,← inner_sub_right,real_inner_smul_left]
  obtain ⟨r,hr,hz⟩ := intermediate_value_Icc' hG hc.continuousOn
    (show (0:ℝ) ∈ Icc (f G) (f 0) from ⟨(lt_of_not_ge hu).le,h₀⟩)
  refine ⟨r,hr,?_⟩
  rw [h,neg_add_eq_sub,← inner_sub_right,real_inner_smul_left]
  change G*|f r| = r * f r
  rw [hz,abs_zero,mul_zero,mul_zero]

/-- The exact continuum distance-penalty value is the maximum of a
one-dimensional dual integral, including points where the penalty is
not differentiable. A strict measurable control attains it. -/
theorem maximum (hs : 0 ≤ s) (hst : s ≤ T) (hG : 0 ≤ G) (x z : E) :
    IsGreatest (dual s T ‖x-z‖ '' Icc (0:ℝ) G)
      (law.value id (penalty G z) allow s T x) ∧
    IsLeast (law.attainable id (penalty G z) allow s T x)
      (law.value id (penalty G z) allow s T x) := by
  obtain ⟨e,he,hx⟩ := axis x z
  obtain ⟨r,hr,ht⟩ := touch s T hG he hx
  have h := plane_least hs hst (supporting he hr z) ht
  have eq : law.value id (penalty G z) allow s T x =
      plane s T x (-⟪r • e,z⟫_ℝ) (r • e) := h.csInf_eq
  rw [eq]
  refine ⟨⟨⟨r,hr,(plane_eq hs hst he hx r).symm⟩,?_⟩,h⟩
  rintro _ ⟨a,ha,rfl⟩
  rw [← plane_eq hs hst he hx a]
  exact plane_lower hs hst (supporting he ha z) h.1

/-- Global endpoint kernel for a G-Lipschitz terminal fee. Outside
the steerable range its linear extension is not a point-to-point cost. -/
def kernel (s T G d : ℝ) := sSup (dual s T d '' Icc (0:ℝ) G)

theorem kernel_eq (hs : 0 ≤ s) (hst : s ≤ T) (hG : 0 ≤ G) (x z : E) :
    kernel s T G ‖x-z‖ = law.value id (penalty G z) allow s T x :=
  (maximum hs hst hG x z).1.csSup_eq

/-- Exact global reduction for any Lipschitz terminal cost bounded
below. Every endpoint can be used in the infimum because its kernel
charges the untraveled distance at rate G. No assumption of attaining
the original infimum, or of a feasible path to every z, is made. -/
theorem envelope (hs : 0 ≤ s) (hst : s ≤ T) (hG : 0 ≤ G) (x : E) {g : E → ℝ}
    (lip : ∀ y z, |g y - g z| ≤ G * ‖y-z‖) (low : ∃ M, ∀ y, -M ≤ g y) :
    IsGLB (range fun z : E => g z + kernel s T G ‖x-z‖)
      (law.value id g allow s T x) := by
  have hb : BddBelow (law.attainable id g allow s T x) := by
    obtain ⟨M,hM⟩ := low
    refine ⟨-M,?_⟩
    rintro _ ⟨u,y,z,traj,rfl⟩
    apply (hM z).trans
    apply le_add_of_nonneg_left
    apply intervalIntegral.integral_nonneg hst
    intro t ht
    change 0 ≤ fast t 1 (u.val t).val
    rw [fast_one,fee]
    exact mul_nonneg (add_nonneg zero_le_one (hs.trans ht.1))
      (sub_nonneg.mpr ((cap_bounds _).2.trans root_bounds.1.le))
  constructor
  · rintro _ ⟨z,rfl⟩
    dsimp only
    rw [kernel_eq hs hst hG]
    obtain ⟨u,y,w,traj,eq⟩ := (maximum hs hst hG x z).2.1
    rw [← eq]
    have hg : g w - g z ≤ penalty G z w := (abs_le.mp (lip w z)).2
    refine (csInf_le hb ⟨u,y,w,traj,rfl⟩).trans ?_
    linarith only [hg]
  · intro a ha
    have hne : (law.attainable id g allow s T x).Nonempty :=
      ⟨_,_,_,_,curve_solves s T x 0,rfl⟩
    apply le_csInf hne
    rintro _ ⟨u,y,z,traj,rfl⟩
    have hw : a ≤ g z + kernel s T G ‖x-z‖ := ha (mem_range_self z)
    rw [kernel_eq hs hst hG] at hw
    have hk := (maximum hs hst hG x z).2.2 ⟨u,y,z,traj,rfl⟩
    rw [penalty,sub_self,norm_zero,mul_zero,add_zero] at hk
    exact hw.trans ((add_le_add le_rfl hk).trans_eq (add_comm _ _))

/-- Nonlinear benchmark error against a scalar maximization, not
against another numerical scheme. -/
theorem distance_check {k n : ℕ} {i : I} (hk : 2 ≤ k) (z : E)
    (hn : n ≤ k^2) (hi : Wind.requested (Wind.unitMesh hk) i) :
    |Wind.solve hk (fun x : E => ‖x-z‖) n i -
      kernel (1 - n*(1/(k:ℝ)^2)) 1 1 ‖site (Wind.unitMesh hk) i - z‖| ≤
      (33/16)*(1/(k:ℝ)^2) := by
  have hs : 0 ≤ 1 - n*(1/(k:ℝ)^2) :=
    sub_nonneg.mpr ((mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hn) (Wind.unitMesh hk).time_pos.le).trans_eq
      (Wind.horizon hk zero_le_one))
  rw [kernel_eq hs (sub_le_self _ (by positivity)) zero_le_one,
    show penalty 1 z = fun x : E => ‖x-z‖ by funext x; simp [penalty]]
  exact Wind.distance_error hk z hn hi

end Conic.Lift.Radial
