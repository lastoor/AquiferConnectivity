import Completion.Main
import Regular.Data

/-!
# Ellipsoidal static conic geometry in Euclidean three-space

Stretch the first coordinate by `k ≥ 1`. The physical domain and control
bodies are images of the radial example, but **the completing ball stays
Euclidean in physical coordinates**. Thus this is not a change of
coordinates of the old *completed* problem.
-/

namespace Finsler.Completion.Ellipsoid
open scoped InnerProductSpace
open Kropina (e f norm_e norm_f orthogonal)
noncomputable section

/-- A self-adjoint axial scaling. -/
def axis (a : ℝ) : E →L[ℝ] E :=
  ContinuousLinearMap.id ℝ E + (a-1) • (innerSL ℝ e).smulRight e

theorem axis_apply (a : ℝ) (x : E) : axis a x = x + ((a-1)*⟪e,x⟫_ℝ) • e := by
  rw [axis, ContinuousLinearMap.add_apply, ContinuousLinearMap.id_apply,
    ContinuousLinearMap.smul_apply, ContinuousLinearMap.smulRight_apply, smul_smul]
  rfl

theorem axis_self (a : ℝ) (x y : E) : ⟪x,axis a y⟫_ℝ = ⟪axis a x,y⟫_ℝ := by
  rw [axis_apply, axis_apply, inner_add_right, inner_add_left,
    real_inner_smul_left, real_inner_smul_right, real_inner_comm e x]
  ring

theorem axis_e (a : ℝ) : axis a e = a • e := by
  rw [axis_apply, real_inner_self_eq_norm_sq, norm_e]
  module

theorem axis_f (a : ℝ) : axis a f = f := by
  rw [axis_apply,orthogonal,mul_zero,zero_smul,add_zero]

theorem axis_mul (a b : ℝ) (x : E) : axis a (axis b x) = axis (a*b) x := by
  rw [axis_apply b, map_add, map_smul, axis_e, axis_apply, axis_apply]
  module

theorem axis_one (x : E) : axis 1 x = x := by simp [axis_apply]

theorem axis_sq (a : ℝ) (x : E) :
    ‖axis a x‖^2 = ‖x‖^2 + (a^2-1) * ⟪e,x⟫_ℝ^2 := by
  rw [← real_inner_self_eq_norm_sq, ← axis_self, axis_mul, axis_apply,
    inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, real_inner_comm e x]
  ring

structure Shape where
  k : ℝ
  ge : 1 ≤ k

namespace Shape
variable (D : Shape)

theorem pos : 0 < D.k := zero_lt_one.trans_le D.ge

/-- Map reference vectors to physical space. -/
def S := axis D.k

/-- Map physical vectors to reference coordinates. -/
def A := axis D.k⁻¹

@[simp] theorem AS (x : E) : D.A (D.S x) = x := by
  rw [S, A, axis_mul, inv_mul_cancel₀ D.pos.ne', axis_one]

@[simp] theorem SA (x : E) : D.S (D.A x) = x := by
  rw [S, A, axis_mul, mul_inv_cancel₀ D.pos.ne', axis_one]

theorem stretch (x : E) : ‖D.S x‖ ≤ D.k * ‖x‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg D.pos.le (norm_nonneg _))).mp
  rw [S,axis_sq]
  have hc := abs_real_inner_le_norm e x
  rw [norm_e, one_mul] at hc
  have hsq := sq_le_sq' (abs_le.mp hc).1 (abs_le.mp hc).2
  have h : 0 ≤ D.k^2-1 := by nlinarith only [D.ge]
  linarith only [mul_le_mul_of_nonneg_left hsq h]

theorem shrink (x : E) : ‖D.A x‖ ≤ ‖x‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [A,axis_sq]
  have h : D.k⁻¹^2-1 ≤ 0 := by
    nlinarith only [inv_le_one_of_one_le₀ D.ge, (inv_pos.mpr D.pos)]
  exact add_le_of_nonpos_right (mul_nonpos_of_nonpos_of_nonneg h (sq_nonneg _))

theorem reverse_bound (x : E) : ‖x‖ ≤ D.k * ‖D.A x‖ := by
  simpa only [SA] using D.stretch (D.A x)

def Ω : Set E := D.A ⁻¹' Metric.ball (0:E) 1

theorem inside (x : E) : x ∈ D.Ω ↔ ‖D.A x‖ < 1 := Radial.open_iff _

theorem contained : Metric.ball (0:E) 1 ⊆ D.Ω :=
  fun x hx => (D.inside x).mpr ((D.shrink x).trans_lt ((Radial.open_iff x).mp hx))

theorem nonempty : D.Ω.Nonempty := ⟨0, D.contained (Metric.mem_ball_self zero_lt_one)⟩

theorem bounded : Bornology.IsBounded D.Ω := by
  apply (isCompact_closedBall (0:E) D.k).isBounded.subset
  intro x hx
  rw [Metric.mem_closedBall, dist_eq_norm, sub_zero]
  exact (D.reverse_bound x).trans (mul_le_of_le_one_right D.pos.le ((D.inside _).mp hx).le)

theorem isOpen : IsOpen D.Ω := Metric.isOpen_ball.preimage D.A.continuous

theorem convex : Convex ℝ D.Ω := (convex_ball (0:E) 1).linear_preimage D.A.toLinearMap

def domain := Regular.domain D.nonempty D.isOpen D.convex D.bounded

theorem to_reference {x : E} (hx : x ∈ D.domain.body) : D.A x ∈ Radial.domain.body := by
  have h := D.A.continuous.closure_preimage_subset (Metric.ball (0:E) 1)
  rw [closure_ball _ one_ne_zero] at h
  exact h hx

theorem from_reference {x : E} (hx : x ∈ Radial.domain.body) : D.S x ∈ D.domain.body := by
  have h : x ∈ closure (Metric.ball (0:E) 1) := by rw [closure_ball _ one_ne_zero]; exact hx
  have hsub : D.S '' Metric.ball (0:E) 1 ⊆ D.Ω := by
    rintro _ ⟨z,hz,rfl⟩
    rw [inside,AS]; exact (Radial.open_iff _).mp hz
  exact closure_mono hsub (image_closure_subset_closure_image D.S.continuous ⟨x,h,rfl⟩)

def field : Field D.domain where
  K x := D.S '' Radial.field.K (D.A x)
  V := D.k
  L := 4*D.k
  Lnn := mul_nonneg (by norm_num) D.pos.le
  compact x hx := (Radial.field.compact _ (D.to_reference hx)).image D.S.continuous
  zero x hx := ⟨0,Radial.field.zero _ (D.to_reference hx),map_zero _⟩
  bound x hx v hv := by
    obtain ⟨z,hz,rfl⟩ := hv
    exact (D.stretch z).trans (mul_le_of_le_one_right D.pos.le
      (Radial.field.bound _ (D.to_reference hx) z hz))
  near x hx y hy v hv := by
    obtain ⟨z,hz,rfl⟩ := hv
    obtain ⟨w,hw,hd⟩ := Radial.field.near _ (D.to_reference hx) _ (D.to_reference hy) z hz
    refine ⟨D.S w,⟨w,hw,rfl⟩,?_⟩
    have ht : ‖z-w‖ ≤ 4 * ‖D.A x-D.A y‖ := hd
    rw [← map_sub] at ht
    rw [← map_sub]
    have h := ht.trans (mul_le_mul_of_nonneg_left (D.shrink (x-y)) (by norm_num))
    exact (D.stretch _).trans ((mul_le_mul_of_nonneg_left h D.pos.le).trans_eq (by ring))

theorem mem_iff (x v : E) :
    v ∈ D.field.K x ↔ D.A v ∈ Radial.field.K (D.A x) := by
  constructor
  · rintro ⟨z,hz,rfl⟩
    rw [AS]; exact hz
  · intro h; exact ⟨_,h,D.SA _⟩

theorem speed (x v : E) (hv : v ∈ D.field.K x) : ‖D.A v‖ ≤ 1 := by
  obtain ⟨z,hz,h⟩ := (D.mem_iff x v).mp hv
  rw [← h]; exact Radial.speed _ _ ((Radial.closed_iff _).mp hz)

/-- Radius-one isotropic filling cannot increase speed in reference coordinates. -/
theorem filled_speed (x v : E) (hv : v ∈ fill (D.field.K x) 1) : ‖D.A v‖ ≤ 1 := by
  apply (Radial.closed_iff _).mp
  apply convexHull_min _ ((convex_closedBall (0:E) 1).linear_preimage D.A.toLinearMap) hv
  rintro z (hz|hz)
  · exact (Radial.closed_iff _).mpr (D.speed x z hz)
  · exact (Radial.closed_iff _).mpr ((D.shrink z).trans hz)

/-- Physical support at p equals reference support at S p. -/
theorem support_eq (x p : E) :
    support (D.field.K x) p = support (Radial.field.K (D.A x)) (D.S p) := by
  unfold support
  change sSup ((fun v => ⟪p,v⟫_ℝ) '' (D.S '' Radial.field.K (D.A x))) = _
  rw [Set.image_image]
  simp only [S,axis_self]

end Shape
end
end Finsler.Completion.Ellipsoid
