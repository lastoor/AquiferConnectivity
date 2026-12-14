import RegularImprove.AccuracyGeneral
import RegularImprove.AccuracyMain

/-!
# End-to-end variable-coefficient regular theorem

The estimates are expressed in the same units as the continuum exit
time. Their square-root coefficient improves on the radius-only theorem.
The older estimate is retained by the result records: take the smaller
of the two on a coarse grid, particularly close to the boundary.
-/

namespace Finsler.Accuracy
open Finsler.RegularError Finsler.Regular
noncomputable section

/-- The improved two-sided estimate for the original dyadic stencil,
with a possible reduction in b on a grid-aligned box. -/
theorem adaptive_variable_3d (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B : AdaptiveGrid := ⟨H,h,hh⟩
    ∃ L U, B.Result c L U ∧ ∀ b, 0 ≤ b → B.grid.Shield H.gauge b →
      ∀ i, B.active i →
      |U i - H.gauge.pathValue (B.pos i)| ≤ b + H.M *
        ((1+3*(H.L/H.m)*H.body.r)*(144*(H.M/H.m)*h) +
          Real.sqrt ((1+2*(H.L/H.m)*H.body.r)*(h/2*(H.M/H.m)*H.body.r))) := by
  let B : AdaptiveGrid := ⟨H,h,hh⟩
  obtain ⟨L,U,res⟩ := B.solve c
  refine ⟨L,U,res,?_⟩
  intro b hb sh i hi
  have he : Real.sqrt 3 * B.grid.δ = 144*(H.M/H.m)*h := by
    change Real.sqrt 3 * (h * (48 * Real.sqrt 3 * (H.M/H.m))) = _
    have hh' := Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 3)
    linarith only [congrArg (fun z => z*(H.M/H.m)*h) hh']
  have bound := variable_error res.result.solves H.subadditive (adaptive_quality B)
    (mul_pos (Real.sqrt_pos_of_pos (by norm_num)) B.grid.radius_pos) (half_pos hh)
    hb sh i hi
  rw [he] at bound
  exact bound

/-- The uniform construction removes κ from the leading term after dividing
by M, even for a spatially variable, possibly nonsmooth asymmetric gauge. -/
theorem cartesian_variable_3d (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := Cartesian.automatic H.gauge hh
    ∃ L U, Cartesian.ConstructedResult H.gauge H.interior_subadditive hh c
      H.gauge.pathValue L U ∧ ∀ b, 0 ≤ b → B.grid.Shield H.gauge b →
      ∀ i, B.active i →
      |U i - H.gauge.pathValue (B.pos i)| ≤ b + H.M *
        ((1+3*(H.L/H.m)*H.body.r)*(3*B.K*h) +
          Real.sqrt ((1+2*(H.L/H.m)*H.body.r)*(h*H.body.r/8))) := by
  let B := Cartesian.automatic H.gauge hh
  obtain ⟨L,U,res⟩ := regular_3d H hh c
  refine ⟨L,U,res,?_⟩
  intro b hb sh i hi
  have hm : 0 ≤ H.M := H.gauge.Mpos.le
  have km : 0 < (B.K:ℝ) := by exact_mod_cast B.Kpos
  have hu : 4 * H.M ≤ H.m * B.K := Cartesian.resolved H.gauge hh
  have small : h/(2*B.K)*(H.M/H.m) ≤ h/8 := by
    have hp := H.mpos
    rw [div_mul_div_comm, div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith only [mul_le_mul_of_nonneg_left hu hh.le]
  have he : Real.sqrt 3 * B.grid.δ = 3*B.K*h := by
    change Real.sqrt 3 * (h * (Real.sqrt 3 * B.K)) = _
    have hh' := Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 3)
    linarith only [congrArg (fun z => z*B.K*h) hh']
  have bound := variable_error res.result.solves H.subadditive (cartesian_quality B)
    (mul_pos (Real.sqrt_pos_of_pos (by norm_num)) B.grid.radius_pos)
    (div_pos B.hpos (mul_pos (by norm_num) km)) hb sh i hi
  rw [he] at bound
  apply bound.trans
  refine add_le_add le_rfl (mul_le_mul_of_nonneg_left (add_le_add le_rfl
    (Real.sqrt_le_sqrt ?_)) hm)
  have hp := H.mpos
  have hL := H.Lnn
  have hr := H.body.radius_nonneg
  exact mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_right small hr).trans_eq
    (show h/8*H.body.r = h*H.body.r/8 by ring)) (by positivity : 0 ≤ 1+2*(H.L/H.m)*H.body.r)

/-- No domain-specific boundary certificate is needed for this corollary. -/
theorem adaptive_general (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B : AdaptiveGrid := ⟨H,h,hh⟩
    ∃ L U, B.Result c L U ∧ ∀ i, B.active i →
      |U i - H.gauge.pathValue (B.pos i)| ≤ H.M * B.radius + H.M *
        ((1+3*(H.L/H.m)*H.body.r)*(144*(H.M/H.m)*h) +
          Real.sqrt ((1+2*(H.L/H.m)*H.body.r)*(h/2*(H.M/H.m)*H.body.r))) := by
  let B : AdaptiveGrid := ⟨H,h,hh⟩
  obtain ⟨L,U,res,e⟩ := adaptive_variable_3d H hh c
  exact ⟨L,U,res,e _ (mul_nonneg H.gauge.Mpos.le B.grid.radius_pos.le)
    (B.grid.general_shield H.gauge)⟩

theorem cartesian_general (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := Cartesian.automatic H.gauge hh
    ∃ L U, Cartesian.ConstructedResult H.gauge H.interior_subadditive hh c
      H.gauge.pathValue L U ∧ ∀ i, B.active i →
      |U i - H.gauge.pathValue (B.pos i)| ≤ H.M * B.radius + H.M *
        ((1+3*(H.L/H.m)*H.body.r)*(3*B.K*h) +
          Real.sqrt ((1+2*(H.L/H.m)*H.body.r)*(h*H.body.r/8))) := by
  let B := Cartesian.automatic H.gauge hh
  obtain ⟨L,U,res,e⟩ := cartesian_variable_3d H hh c
  exact ⟨L,U,res,e _ (mul_nonneg H.gauge.Mpos.le B.grid.radius_pos.le)
    (B.grid.general_shield H.gauge)⟩

end
end Finsler.Accuracy
