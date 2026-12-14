import Geometry.AdaptiveAxes
import RegularError.Path

/-! # Adaptive 3D regular Finsler theorem with real path costs

The same legal execution satisfies the linear-in-anisotropy supplied-face
bound, exact bucket property, and global error against the infimum of path
integrals. The operation count is *marching only*, not the cost of
constructing the dyadic cover. No viscosity or discrete solution is supplied.
-/
noncomputable section
namespace Finsler.Regular
open Finsler.Geometry Finsler.RegularError Triangles
open Finsler.Geometry.Cube.Adaptive
open scoped Classical InnerProductSpace
namespace AdaptiveGrid
variable (B : AdaptiveGrid)

def interior := (march B.grid B.input.gauge (bucket (B.h*(B.input.m/4)))).interior

def rateConstant (H : Data) : ℝ :=
  H.M * (48 * Real.sqrt 3) + 2 * Real.sqrt
    ((H.M^2 / 2 + H.L * H.M^2 * inradius H.Ω / H.m) *
      (Real.sqrt 3 * H.M * inradius H.Ω / (2 * H.m) * (48 * Real.sqrt 3)))

theorem rate {U : B.Site → ℝ} (s : B.grid.Solves B.input.gauge U)
    (hsmall : B.h * (B.input.M/B.input.m) ≤ 1) (i : B.Site)
    (hi : B.active i) :
    |U i - B.input.gauge.pathValue (B.pos i)| ≤
      rateConstant B.input * Real.sqrt (B.h * (B.input.M/B.input.m)) := by
  let A := B.input.M^2 / 2 + B.input.L * B.input.M^2 * inradius B.input.Ω / B.input.m
  let C := Real.sqrt 3 * B.input.M * inradius B.input.Ω / (2 * B.input.m)
  let R := 48 * Real.sqrt 3
  let t := B.h * (B.input.M/B.input.m)
  have hm := B.input.mpos
  have hM : 0 < B.input.M := lt_of_lt_of_le hm B.input.order
  have ht : 0 ≤ t := mul_nonneg B.positive.le (div_nonneg hM.le hm.le)
  have hs : t ≤ Real.sqrt t := Real.le_sqrt_of_sq_le (by
    rw [sq]; exact mul_le_of_le_one_right ht hsmall)
  have he : B.radius = R * t := by unfold radius R t; ring
  have h1 : B.input.M * B.radius ≤ B.input.M * R * Real.sqrt t := by
    rw [he,mul_assoc B.input.M R (Real.sqrt t)]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hs (by unfold R; positivity : 0 ≤ R)) hM.le
  have h2 : Real.sqrt (A * (C * B.radius)) ≤ Real.sqrt (A * (C*R)) * Real.sqrt t := by
    rw [he,← Real.sqrt_mul' _ ht,mul_assoc A (C*R),mul_assoc C R]
  refine le_trans (RegularError.path_optimized s B.input.subadditive i hi) ?_
  change B.input.M * B.radius + 2 * Real.sqrt (A * (C * B.radius)) ≤
    (B.input.M * R + 2 * Real.sqrt (A * (C*R))) * Real.sqrt t
  rw [add_mul (B.input.M*R) _ (Real.sqrt t), mul_assoc (2:ℝ)]
  exact add_le_add h1 (mul_le_mul_of_nonneg_left h2 (by norm_num))

def events (L : List B.Site) (c : ℕ) (w : ℝ) : ℕ :=
  B.fan.work B.interior L c (B.costBins w)

theorem work_bounds {L : List B.Site} {U : B.Site → ℝ} {c : ℕ}
    (r : RegularResult B.fan c B.input.gauge.pathValue L U) (w : ℝ) :
    B.interior.card ≤ B.events L c w ∧
    (B.events L c w : ℝ) ≤ B.interior.card *
      (1 + 4*(665856*(B.input.M/B.input.m))*(1+c)) + B.costBins w := by
  obtain ⟨hl,hu⟩ := B.fan.work_bounds r.execution c (B.costBins w)
  refine ⟨hl,le_trans (Nat.cast_le.mpr hu) ?_⟩
  change ((B.interior.card + 4*B.fan.faceCount B.interior * (1+c) + B.costBins w : ℕ) : ℝ) ≤ _
  push_cast
  have hs := mul_le_mul_of_nonneg_right (B.count B.interior)
    (by positivity : (0:ℝ) ≤ 1 + c)
  linarith only [hs]

/-- All consequences refer to the same execution, not independent
optimizations of the computational and accuracy guarantees. -/
structure Result (c : ℕ) (L : List B.Site) (U : B.Site → ℝ) : Prop where
  result : RegularResult B.fan c B.input.gauge.pathValue L U
  count : (B.fan.faceCount B.interior : ℝ) ≤
    B.interior.card * (665856 * (B.input.M/B.input.m))
  every_node : ∀ x : Index3, B.baseGrid.point x ∈ B.input.Ω → ∃ i : B.Site,
    i.index = x ∧ ∀ ε : ℝ, 0 < ε →
      |U i - B.input.gauge.pathValue (B.baseGrid.point x)| ≤ B.input.M * B.radius +
      (B.input.M^2/2 + B.input.L * B.input.M^2 * inradius B.input.Ω / B.input.m) * ε +
      (Real.sqrt 3 * B.input.M * inradius B.input.Ω / (2*B.input.m)) * B.radius / ε
  sqrt_rate : B.h * (B.input.M/B.input.m) ≤ 1 → ∀ i, B.active i →
    |U i - B.input.gauge.pathValue (B.pos i)| ≤
      rateConstant B.input * Real.sqrt (B.h * (B.input.M/B.input.m))
  box_error : Cartesian.IsBox B.input.body → ∀ i, B.active i →
    |U i - B.input.gauge.pathValue (B.pos i)| ≤ B.input.M * B.h + 2 * Real.sqrt
      ((B.input.M^2/2 + B.input.L * B.input.M^2 * inradius B.input.Ω / B.input.m) *
        (Real.sqrt 3 * B.input.M * inradius B.input.Ω / (2*B.input.m) * B.radius))
  scan : ∀ α w : ℝ, 0 ≤ w → (∀ x ∈ B.input.Ω, α ≤ x 0 ∧ x 0 ≤ α + w) →
    (∀ i, 0 ≤ bucket (B.h*(B.input.m/4)) (U i) ∧
      bucket (B.h*(B.input.m/4)) (U i) < (B.costBins w : ℤ)) ∧
    B.interior.card ≤ B.events L c w ∧
    (B.events L c w : ℝ) ≤ B.interior.card *
      (1 + 4*(665856*(B.input.M/B.input.m))*(1+c)) + B.costBins w
  linear : ∀ (x : E) (ρ w : ℝ), 0 < ρ → 0 ≤ w → Metric.ball x (2*ρ) ⊆ B.input.Ω → B.h ≤ ρ →
    (B.events L c w : ℝ) ≤ B.factor ρ w c * B.interior.card

theorem solve (c : ℕ) : ∃ L U, B.Result c L U := by
  have v := B.input.gauge.path_viscosity B.input.subadditive
  obtain ⟨L,U,r⟩ := regular_fast_marching B.fan c v
  refine ⟨L,U,r,B.count _,?_,B.rate r.solves,?_,?_,?_⟩
  · intro x hx
    obtain ⟨i,hi,he⟩ := B.all_interior x hx
    refine ⟨i,he,?_⟩
    intro ε hε
    rw [← he]
    exact r.accuracy ε hε i hi
  · intro hb i hi
    exact r.with_shield v (mul_nonneg B.input.gauge.Mpos.le B.positive.le) (B.box_shield hb) i hi
  · exact fun _ w hw hr => ⟨B.scan_bound r.solves hw hr, B.work_bounds r w⟩
  · intro x ρ w hr hw hb hh
    have hs := B.scan_linear hr hw hb hh B.interior (fun _ hi => mem_interior.mpr hi)
    have hh' := (B.work_bounds r w).2
    unfold factor
    linarith only [hs,hh']

end AdaptiveGrid

/-- End-to-end regular theorem for dyadic adaptive stencils.
The only supplied inputs are the analytic data, spacing and cost per exact
local minimization. AdaptiveGrid.has_range and Data.has_spacing_threshold
supply the domain-dependent constants in the linear-work specialization. -/
theorem adaptive_3d (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B : AdaptiveGrid := ⟨H,h,hh⟩
    ∃ L U, B.Result c L U := AdaptiveGrid.solve _ c

end Finsler.Regular
end
