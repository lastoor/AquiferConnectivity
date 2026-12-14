import RegularImprove.AccuracyRadial
import RegularImprove.AccuracyMain
import RegularImprove.SharpMain

/-!
# Accuracy on a certified integer shell grid

Shell triangles need not fit in one chart cell. No h/2 bound on q is
asserted here. Instead we give an unconditional two-sided bound and a
sharpening based on *finitely many* per-face cone and length checks.
An additional, stronger cubic estimate for the moderate branch is in
RegularImprove.SharpAccuracy.
-/
namespace Finsler.Accuracy
open Finsler.RegularError Finsler.Regular Finsler.StencilCount
noncomputable section

/-- A simultaneous radius for actual and idealized jumps from the
gauge cost certificate, shorter than the raw 17√3 κh radius. -/
def shellRadius (B : SharpGrid) := 23 * (B.input.M/B.input.m) * B.h

theorem shell_positive (B : SharpGrid) : 0 < shellRadius B := by
  have hm := B.input.mpos
  have hM := hm.trans_le B.input.order
  have hh := B.positive
  unfold shellRadius
  positivity

theorem shell_offset (B : SharpGrid) :
    ∀ i, B.grid.active i → ∀ a, B.grid.admissible i a → ∀ j,
      ‖B.grid.z i a j‖ ≤ shellRadius B := by
  intro i hi a ha j
  have h := (B.input.gauge.lower _ (B.grid.mem hi) (B.grid.z i a j)).trans
    (B.cost_step i hi a ha j)
  apply le_of_mul_le_mul_left _ B.input.mpos
  apply h.trans_eq
  change 23 * B.input.M * B.h = B.input.m * (23 * (B.input.M/B.input.m) * B.h)
  have hm := B.input.mpos
  field_simp

/-- A smaller certified offset does not change any action. -/
def shortShell (B : SharpGrid) :=
  { B.grid with
    δ := shellRadius B
    radius_pos := shell_positive B
    offset_le := shell_offset B }

theorem shell_quality (B : SharpGrid) :
    Quality B.grid (2*shellRadius B/Real.sqrt 3) (shellRadius B) :=
  default_quality B.grid (shell_offset B)

def ShellShapes (B : SharpGrid) (q R : ℝ) : Prop :=
  ∀ i, B.active i → ∀ f ∈ B.faces i.index,
    FaceQuality (fun j => B.h • Snap.vertex f j) q R

theorem ShellShapes.quality {B : SharpGrid} {q R : ℝ} (shape : ShellShapes B q R) :
    Quality B.grid q R := by
  apply radial_quality
  intro i hi a ha
  have eq : B.grid.z i a = fun j => B.h • Snap.vertex a.1 j :=
    funext (B.displacement hi ha.1)
  rw [eq]
  exact shape i hi a.1 ha.1

structure ShellEstimate (B : SharpGrid) (U : B.Site → ℝ) : Prop where
  variable_field : ∀ i, B.active i →
    |U i - B.input.gauge.pathValue (B.pos i)| ≤
      B.input.M * shellRadius B + B.input.M *
      ((1+3*(B.input.L/B.input.m)*B.input.body.r)*shellRadius B +
        transverse (B.input.M/B.input.m) (B.input.L/B.input.m)
          (2*shellRadius B/Real.sqrt 3) B.input.body.r)
  homogeneous : B.input.L = 0 → ∀ i, B.active i →
    |U i - B.input.gauge.pathValue (B.pos i)| ≤ max (23*B.input.M*B.h)
      (B.input.M * Real.sqrt ((2*shellRadius B/Real.sqrt 3)*(B.input.M/B.input.m)*B.input.body.r))
  measured : ∀ q R b, 0 < q → 0 < R → 0 ≤ b → ShellShapes B q R →
    B.grid.Shield B.input.gauge b → ∀ i, B.active i →
    |U i - B.input.gauge.pathValue (B.pos i)| ≤ b + B.input.M *
      ((1+3*(B.input.L/B.input.m)*B.input.body.r)*R +
        transverse (B.input.M/B.input.m) (B.input.L/B.input.m) q B.input.body.r)

theorem shell_estimate (B : SharpGrid) {U : B.Site → ℝ}
    (s : B.grid.Solves B.input.gauge U) : ShellEstimate B U := by
  have hR := shell_positive B
  have hq : 0 < 2*shellRadius B/Real.sqrt 3 := by positivity
  have cost : StepCap B.grid B.input.gauge (23*B.input.M*B.h) := B.cost_step
  have hM := B.input.mpos.trans_le B.input.order
  have hh := B.positive
  have sh : B.grid.Shield B.input.gauge (B.input.M * shellRadius B) :=
    (shortShell B).general_shield _
  refine ⟨variable_error s B.input.subadditive (shell_quality B) hR hq
    (mul_nonneg hM.le hR.le) sh,?_,?_⟩
  · intro hL
    exact homogeneous_error s B.input.subadditive hL (shell_quality B)
      hR.le hq cost (by positivity)
  · intro q R b hq hR hb shape shield
    exact variable_error s B.input.subadditive shape.quality hR hq hb shield

/-- The actual full-direction sharp grid, requiring only analytic input. -/
theorem sharp_general (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := sharpMesh H hh
    ∃ L U, B.Result c L U ∧ ShellEstimate B U := by
  let B := sharpMesh H hh
  obtain ⟨L,U,res⟩ := sharp_3d H hh c
  exact ⟨L,U,res,shell_estimate B res.result.solves⟩

end
end Finsler.Accuracy
