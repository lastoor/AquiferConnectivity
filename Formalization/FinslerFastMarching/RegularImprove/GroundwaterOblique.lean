import RegularImprove.Groundwater

/-!
# Why 10× does not imply angular contrast 10

The dimensionless upper factor is attained in an oblique direction.
This is a local angular statement; the supplied global speed bounds
need not be tight for a given velocity field.
-/
namespace Finsler.Groundwater
open Finsler.RegularError
open scoped InnerProductSpace

theorem ten_oblique {e q : E} (he : ‖e‖ = 1) (hq : ‖q‖ = 1) (ho : ⟪e,q⟫_ℝ = 0) :
    ∃ v : E, ‖v‖ = 1 ∧ ⟪e,v⟫_ℝ = -Real.sqrt (10/31) ∧
      ten.cost e v = ten.peak ∧ 10 < ten.cost e v := by
  let t := Real.sqrt (10/31)
  let u := Real.sqrt (21/31)
  let v := (-t) • e + u • q
  have ht : t^2 = 10/31 := Real.sq_sqrt (by norm_num)
  have hu : u^2 = 21/31 := Real.sq_sqrt (by norm_num)
  have hn : ‖v‖ = 1 := by
    apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
    unfold v
    rw [norm_add_sq_real, norm_smul, norm_smul, real_inner_smul_left, real_inner_smul_right,
      ho, he, hq, Real.norm_eq_abs, Real.norm_eq_abs, mul_one, mul_one, sq_abs, sq_abs]
    linarith only [ht,hu]
  have hv : ⟪e,v⟫_ℝ = -t := by
    unfold v
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right,
      ho, real_inner_self_eq_norm_sq, he]
    ring
  have ha : ‖ten.A e v‖ = 31/2 * t := by
    have ht0 : 0 ≤ t := Real.sqrt_nonneg _
    apply (sq_eq_sq₀ (norm_nonneg _) (by positivity)).mp
    rw [ten.A_sq he, hn, hv]
    change (10:ℝ)^2 * 1^2 - (10^2-((10+1)/2)^2)*(-t)^2 = (31/2*t)^2
    linarith only [ht]
  have hp : ten.cost e v = ten.peak := by
    rw [Shape.cost, ha, hv, ten_peak]
    have ht0 : 0 ≤ t := Real.sqrt_nonneg _
    change 31/2*t - ((10-1)/2)*(-t) = Real.sqrt (4000/31)
    apply (sq_eq_sq₀ (by linarith only [ht0]) (Real.sqrt_nonneg _)).mp
    rw [Real.sq_sqrt (by norm_num)]
    linarith only [ht]
  refine ⟨v,hn,hv,hp,?_⟩
  rw [hp, ten_peak]
  apply Real.lt_sqrt_of_sq_lt
  norm_num

end Finsler.Groundwater
