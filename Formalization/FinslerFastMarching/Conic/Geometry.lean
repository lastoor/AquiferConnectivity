import Conic.Layer
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-!
# Curved triangle bias and a direct replacement for the martingale argument

The smooth distance `rad ρ z = √(ρ² + ‖z‖²)` has a one-step *averaged*
bias of at most `h²/ρ` when a triangle of radius `h` is sampled with its
barycentric weights. This proves the needed square-root accumulation rate
directly in a Bellman induction, without discretizing an arbitrary
time-dependent policy or invoking a maximal inequality.
-/

noncomputable section
namespace Conic
open Finset
open scoped InnerProductSpace

variable {E V I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup V] [NormedSpace ℝ V]

namespace Triangle
variable (p : Triangle I)

/-- Ambient barycenter, which need not be on the manifold. -/
def mean (f : I → V) : V := ∑ k, p.weight k • f (p.vertex k)

theorem mean_sub (f g : I → V) :
    p.mean (fun i => f i - g i) = p.mean f - p.mean g := by
  simp only [mean, smul_sub, sum_sub_distrib]

@[simp] theorem mean_const (a : V) : p.mean (fun _ => a) = a := by
  rw [mean, ← sum_smul, p.total, one_smul]

theorem mean_map (f : I → V) (L : V →ₗ[ℝ] E) :
    p.mean (fun i => L (f i)) = L (p.mean f) := by
  simp only [mean, map_sum, map_smul]

theorem norm_mean_le {r : ℝ} {f : I → V} (hf : ∀ k, ‖f (p.vertex k)‖ ≤ r) :
    ‖p.mean f‖ ≤ r := by
  calc
    _ ≤ ∑ k, ‖p.weight k • f (p.vertex k)‖ := norm_sum_le _ _
    _ ≤ ∑ k, p.weight k * r := by
      apply sum_le_sum
      intro k _
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (p.nonneg k)]
      exact mul_le_mul_of_nonneg_left (hf k) (p.nonneg k)
    _ = r := by rw [← sum_mul, p.total, one_mul]

/-- Chart Taylor remainders suffice for the embedded mean-bias bound.
The derivative term cancels in the affine reference coordinates. -/
theorem chart_bias (f : I → E) (z : I → V) (L : V →ₗ[ℝ] E)
    (point : E) {r : ℝ}
    (remainder : ∀ k,
      ‖f (p.vertex k) - point - L (z (p.vertex k) - p.mean z)‖ ≤ r) :
    ‖p.mean f - point‖ ≤ r := by
  have h := p.norm_mean_le
    (f := fun i => f i - point - L (z i - p.mean z)) remainder
  rw [p.mean_sub, p.mean_sub, p.mean_const, p.mean_map, p.mean_sub,
    p.mean_const, sub_self, map_zero, sub_zero] at h
  exact h

theorem avg_inner (f : I → E) (a : E) :
    p.avg (fun i => ⟪f i, a⟫_ℝ) = ⟪p.mean f, a⟫_ℝ := by
  simp only [mean, avg, sum_inner, real_inner_smul_left]

/-- Exact parallel-axis identity for a triangle. -/
theorem parallel_axis (f : I → E) (x : E) :
    p.avg (fun i => ‖f i - x‖ ^ 2) =
      p.avg (fun i => ‖f i‖ ^ 2) + ‖p.mean f - x‖ ^ 2 - ‖p.mean f‖ ^ 2 := by
  simp only [norm_sub_sq_real]
  rw [p.avg_add, p.avg_sub, p.avg_scale, p.avg_inner, p.avg_const]
  ring

theorem centered_sq_le (f : I → E) (point x : E) {h : ℝ}
    (small : ∀ k, ‖f (p.vertex k) - point‖ ≤ h) :
    p.avg (fun i => ‖f i - x‖ ^ 2) ≤ ‖p.mean f - x‖ ^ 2 + h ^ 2 := by
  have hsq : p.avg (fun i => ‖f i - point‖ ^ 2) ≤ h^2 := by
    calc
      _ ≤ ∑ k, p.weight k * h ^ 2 := by
        apply sum_le_sum
        intro k _
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) (small k) 2)
          (p.nonneg k)
      _ = _ := by rw [← sum_mul, p.total, one_mul]
  rw [p.parallel_axis] at hsq ⊢
  linarith only [hsq, sq_nonneg ‖p.mean f - point‖]

end Triangle

section Radius
omit [InnerProductSpace ℝ E]
def rad (ρ : ℝ) (z : E) := Real.sqrt (ρ ^ 2 + ‖z‖ ^ 2)

theorem rad_sq (ρ : ℝ) (z : E) : rad ρ z ^ 2 = ρ ^ 2 + ‖z‖ ^ 2 :=
  Real.sq_sqrt (by positivity)

theorem norm_le_rad (ρ : ℝ) (z : E) : ‖z‖ ≤ rad ρ z :=
  Real.le_sqrt_of_sq_le (le_add_of_nonneg_left (sq_nonneg _))

theorem rho_le_rad (ρ : ℝ) (z : E) : ρ ≤ rad ρ z :=
  Real.le_sqrt_of_sq_le (le_add_of_nonneg_right (sq_nonneg _))

theorem rad_nonneg (ρ : ℝ) (z : E) : 0 ≤ rad ρ z := Real.sqrt_nonneg _

theorem rad_zero {ρ : ℝ} (hρ : 0 < ρ) : rad ρ (0 : E) = ρ := by
  simp [rad, Real.sqrt_sq hρ.le]

theorem rad_shift (ρ : ℝ) {u v : E} {d : ℝ} (hd : 0 ≤ d)
    (h : ‖u‖ ≤ ‖v‖ + d) : rad ρ u ≤ rad ρ v + d := by
  apply Real.sqrt_le_iff.mpr
  refine ⟨add_nonneg (rad_nonneg _ _) hd, ?_⟩
  have h2 := pow_le_pow_left₀ (norm_nonneg _) h 2
  have h3 := mul_le_mul_of_nonneg_right (norm_le_rad ρ v) hd
  linarith only [h2, h3, rad_sq ρ v]

theorem rad_drift (ρ : ℝ) {u v : E} {κ d : ℝ} (hk : 0 ≤ κ) (hd : 0 ≤ d)
    (h : ‖u‖ ≤ (1 + κ) * ‖v‖ + d) :
    rad ρ u ≤ (1 + κ) * rad ρ v + d := by
  have h' : ‖u‖ ≤ ‖v‖ + (κ * rad ρ v + d) := by
    linarith only [h, mul_le_mul_of_nonneg_left (norm_le_rad ρ v) hk]
  have h'' := rad_shift ρ (add_nonneg (mul_nonneg hk (rad_nonneg ρ v)) hd) h'
  linarith only [h'']

end Radius

/-- The linearized square-root estimate uses a second moment, not
a triangle inequality at each vertex. Summing the latter would lose a
factor of `√J` in the global error. -/
theorem Triangle.avg_rad (p : Triangle I) (f : I → E) (point x : E)
    {h ρ : ℝ} (hρ : 0 < ρ) (small : ∀ k, ‖f (p.vertex k) - point‖ ≤ h) :
    p.avg (fun i => rad ρ (f i - x)) ≤ rad ρ (p.mean f - x) + h ^ 2 / ρ := by
  let a := rad ρ (p.mean f - x)
  have ha : ρ ≤ a := rho_le_rad _ _
  have hp : 0 < a := hρ.trans_le ha
  have e : p.avg (fun i => (2 * a) * rad ρ (f i - x)) ≤
      p.avg (fun i => (a ^ 2 + ρ ^ 2) + ‖f i - x‖ ^ 2) := by
    apply p.avg_mono
    intro i
    linarith only [sq_nonneg (a - rad ρ (f i - x)), rad_sq ρ (f i - x)]
  rw [p.avg_scale, p.avg_add, p.avg_const] at e
  have e2 : a ^ 2 = ρ ^ 2 + ‖p.mean f - x‖ ^ 2 := rad_sq _ _
  have e3 : h ^ 2 ≤ (2 * a) * (h ^ 2 / ρ) := by
    calc
      h ^ 2 = ρ * (h ^ 2 / ρ) := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith only [ha, hp]) (by positivity)
  apply (mul_le_mul_left (by linarith only [hp] : 0 < 2 * a)).mp
  change _ ≤ 2 * a * (a + h ^ 2 / ρ)
  linarith only [e, e2, e3, p.centered_sq_le f point x small]

end Conic
