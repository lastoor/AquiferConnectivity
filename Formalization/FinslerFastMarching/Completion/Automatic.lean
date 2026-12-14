import Completion.Integral
import Regular.Cartesian

/-!
# Automatic static conic theorem and integral-control instance
-/

namespace Finsler.Completion
open Finsler.RegularError (Domain Viscosity)
open Finsler.Regular (Cartesian)
noncomputable section

variable {D : Domain} {B : Field D} {P a : ℝ} {u : E → ℝ}

/-- Full intrinsic-to-discrete theorem for a uniform cube fan. No
discrete data or externally supplied stencils are assumed. The same
execution gives the optimized estimate, square-root rate, and a bound
linear in the node count for a fixed field and domain under refinement. -/
theorem automatic_conic_fast_marching (s : Intrinsic B u P)
    (ha : 0 < a) (hav : a ≤ B.V) (hP : a*P ≤ 1)
    {h : ℝ} (hh : 0 < h) (c : ℕ) :
    (u = (B.completed ha hav).polyValue) ∧
    (∀ v, Viscosity (B.completed ha hav) v → u = v) ∧
    ∃ L U, Cartesian.ConstructedResult (B.completed ha hav)
      (fun x _ => gauge_fill_subadd (B.K x) ha) hh c u L U :=
  ⟨s.completed_polygonal ha hav hP, (s.exact_completion ha hav hP).2,
    Cartesian.constructed _ _ hh c (s.transfer ha hav hP)⟩

namespace Radial

/-- The intrinsic value here is a true continuous-time infimum over
integrable controls in a position-dependent body tangent to zero over a
half-shell. No eikonal, path or contact hypotheses remain. -/
theorem automatic_integral_fast_marching {h : ℝ} (hh : 0 < h) (c : ℕ) :
    ∃ L U, Cartesian.ConstructedResult
      (field.completed zero_lt_one (show 1 ≤ field.V from le_rfl))
      (fun x _ => gauge_fill_subadd (field.K x) zero_lt_one) hh c exitTime L U := by
  rw [exitTime_eq]
  exact (automatic_conic_fast_marching intrinsic zero_lt_one
    (show 1 ≤ field.V from le_rfl) (by norm_num) hh c).2.2

end Radial
end
end Finsler.Completion
