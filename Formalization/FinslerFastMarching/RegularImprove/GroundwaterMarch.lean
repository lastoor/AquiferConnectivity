import RegularImprove.Groundwater
import RegularImprove.SharpSwitch
import RegularImprove.AccuracySharp
import RegularImprove.AccuracyVariable

/-!
# Marching and error for spatially heterogeneous groundwater Randers costs

No homogeneous-medium argument is used. All statements are for forward
exit from the node to the entire absorbing boundary, not an outlet-only
problem. Counts refer to the exact-face oracle model of SharpSwitch.
-/
noncomputable section
namespace Finsler.Groundwater.Flow
open Finsler.RegularError Finsler.Regular Finsler.Accuracy

variable (W : Flow) (S : Shape)

/-- Dimensionless global contrast, including both directional and speed contrast. -/
def κ := S.peak * W.hi / W.lo

/-- Spatial variation relative to coercivity; units are inverse length. -/
def gradientRatio := S.rate * W.D * W.hi / W.lo^2

theorem ratio : (W.data S).L / (W.data S).m = W.gradientRatio S := by
  change (S.rate * W.D / W.lo^2) / (1 / W.hi) = _
  rw [one_div, div_inv_eq_mul, div_mul_eq_mul_div]
  rfl

/-- A shell estimate, an improved moderate-regime estimate, and the joint
marching bound all refer to the same execution, with the true exit value
of the spatially varying metric. -/
theorem switched_3d {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := hybridMesh (W.data S) hh
    ∃ L U, B.Switched c L U ∧ B.κ = W.κ S ∧ ShellEstimate B U ∧
      (W.κ S ≤ 2000000000 → ∀ i, B.active i →
        |U i - (W.data S).gauge.pathValue (B.pos i)| ≤
          (S.peak/W.lo) * (h * (3 * Real.sqrt 3 * W.κ S)) + (S.peak/W.lo) *
          ((1+3*W.gradientRatio S*(W.data S).body.r) * (9*h*W.κ S) +
            Real.sqrt ((1+2*W.gradientRatio S*(W.data S).body.r) *
              (h/2*W.κ S*(W.data S).body.r)))) := by
  let B := hybridMesh (W.data S) hh
  obtain ⟨L,U,r⟩ := Finsler.Regular.switched_3d (W.data S) hh c
  have hk : B.κ = W.κ S := W.contrast S
  refine ⟨L,U,r,hk,shell_estimate B r.result.result.solves,?_⟩
  intro hm i hi
  have ok := Hybrid.moderate_two_billion (zero_le_one.trans B.κ_ge) (hk.trans_le hm)
  have hbound := (r.accuracy ok).variable_field i hi
  have hg : B.input.L / B.input.m = W.gradientRatio S := W.ratio S
  have hk' : B.input.M / B.input.m = W.κ S := hk
  change |U i - B.input.gauge.pathValue (B.pos i)| ≤ B.input.M * Hybrid.reach B +
    Hybrid.varying B at hbound
  rw [Hybrid.reach, Hybrid.varying, hg, hk', transverse] at hbound
  exact hbound

/-- Alternative with more faces but no explicit κ in the transverse term,
for the same velocity field and all positive spacings. -/
theorem cartesian_3d {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let H := W.data S
    let B := Cartesian.automatic H.gauge hh
    ∃ L U, Cartesian.ConstructedResult H.gauge H.interior_subadditive hh c
      H.gauge.pathValue L U ∧ ∀ i, B.active i →
      |U i - H.gauge.pathValue (B.pos i)| ≤ (S.peak/W.lo) * B.radius + (S.peak/W.lo) *
        ((1+3*W.gradientRatio S*H.body.r)*(3*B.K*h) +
          Real.sqrt ((1+2*W.gradientRatio S*H.body.r)*(h*H.body.r/8))) := by
  obtain ⟨L,U,r,err⟩ := cartesian_general (W.data S) hh c
  refine ⟨L,U,r,?_⟩
  intro i hi
  have hbound := err i hi
  rw [W.ratio S] at hbound
  exact hbound

end Finsler.Groundwater.Flow
end
