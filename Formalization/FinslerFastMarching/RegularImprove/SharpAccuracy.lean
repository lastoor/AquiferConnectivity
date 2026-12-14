import RegularImprove.SharpHybrid
import RegularImprove.AccuracyMain
import RegularImprove.AccuracyGeneral

/-!
# Transverse error and short jumps for the moderate-κ solver

The record family in the dyadic branch still consists of whole cube triangles.
This allows a transverse second-moment bound independent of the physical ray
radius. The exact same labels therefore enjoy both the ordinary optimized
bound at the reduced radius and the new transverse estimates. No such
transverse cell-size argument is asserted for the shell-only branch.
-/
noncomputable section
namespace Finsler.Regular.Hybrid
open Finsler.Geometry Finsler.RegularError Finsler.StencilCount Finsler.Accuracy
open scoped Classical InnerProductSpace
variable {B : SharpGrid} (sel : Selected B) (ok : moderate (B.input.M/B.input.m))

def reach (B : SharpGrid) := B.h * (3 * Real.sqrt 3 * (B.input.M/B.input.m))

theorem reach_pos (B : SharpGrid) : 0 < reach B := by
  have hh := B.positive
  have hm := B.input.mpos
  have hM := hm.trans_le B.input.order
  unfold reach; positivity

/-- Only the certified δ field changes. Positions, actions, costs and
therefore the entire discrete equation are definitionally unchanged. -/
def Selected.short (sel : Selected B) (ok : moderate (B.input.M/B.input.m)) :
    Grid B.input.body B.Site (FaceAction Snap.Record) :=
  { B.grid with
    δ := reach B
    radius_pos := reach_pos B
    offset_le := sel.offset ok }

theorem Selected.quality (sel : Selected B) (ok : moderate (B.input.M/B.input.m)) :
    Quality (sel.short ok) (B.h/2) (9 * B.h * (B.input.M/B.input.m)) := by
  have hscale : 9 * B.h * (B.input.M/B.input.m) = Real.sqrt 3 * (sel.short ok).δ := by
    change _ = Real.sqrt 3 * (B.h * (3 * Real.sqrt 3 * (B.input.M/B.input.m)))
    have hs := Real.mul_self_sqrt (by norm_num : (0:ℝ) ≤ 3)
    linear_combination -3*B.h*(B.input.M/B.input.m)*hs
  rw [hscale]
  intro i hi a ha
  obtain ⟨f,he⟩ := (sel i.index hi).cubic ok a.1 ha.1
  have hz (j : Fin 3) :
      (sel.short ok).z i a j = B.h • Cube.Adaptive.repScale f j • Cube.point f.2 j := by
    change B.pos (B.neighbor i a.1 j) - B.pos i = _
    rw [B.displacement hi ha.1,← he]
    rfl
  obtain ⟨S⟩ := split_face (G := sel.short ok) hi ha (N := 2^f.1)
    (by positivity) B.positive f.2 (Cube.Adaptive.repScale f)
    (Cube.scale_bounds (by positivity) f.2) hz
  refine ⟨{ S with spread := S.spread.trans ?_ }⟩
  apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
  apply div_le_div_of_nonneg_left B.positive.le (by norm_num)
  exact le_mul_of_one_le_right (by norm_num)
    (by exact_mod_cast (show 1 ≤ 2^f.1 from Nat.one_le_two_pow))

def varying (B : SharpGrid) : ℝ :=
  B.input.M * ((1+3*(B.input.L/B.input.m)*B.input.body.r) *
    (9 * B.h * (B.input.M/B.input.m)) +
    transverse (B.input.M/B.input.m) (B.input.L/B.input.m) (B.h/2) B.input.body.r)

structure Estimate (B : SharpGrid) (U : B.Site → ℝ) : Prop where
  diameter : ∀ i, B.active i →
    |U i - B.input.gauge.pathValue (B.pos i)| ≤ B.input.M * reach B + 2 * Real.sqrt
      ((B.input.M^2/2 + B.input.L * B.input.M^2 * B.input.body.r / B.input.m) *
        (Real.sqrt 3 * B.input.M * B.input.body.r / (2*B.input.m) * reach B))
  variable_field : ∀ i, B.active i →
    |U i - B.input.gauge.pathValue (B.pos i)| ≤ B.input.M * reach B + varying B
  box : Cartesian.IsBox B.input.body → ∀ i, B.active i →
    |U i - B.input.gauge.pathValue (B.pos i)| ≤ B.input.M * B.h + varying B
  homogeneous : B.input.L = 0 → ∀ i, B.active i →
    |U i - B.input.gauge.pathValue (B.pos i)| ≤
      B.input.M * max (6*B.h) (Real.sqrt (B.h/2*(B.input.M/B.input.m)*B.input.body.r))

theorem Selected.estimate (sel : Selected B) (ok : moderate (B.input.M/B.input.m))
    {U : B.Site → ℝ} (s : B.grid.Solves B.input.gauge U) : Estimate B U := by
  have s' : (sel.short ok).Solves B.input.gauge U := ⟨s.terminal,s.sub,s.attains⟩
  have hm := B.input.mpos
  have hM := hm.trans_le B.input.order
  have hh := B.positive
  have hr := reach_pos B
  have hq : 0 < B.h/2 := by positivity
  have hR : 0 < 9 * B.h * (B.input.M/B.input.m) := by positivity
  have hcap : StepCap (sel.short ok) B.input.gauge (B.input.M * (6*B.h)) := sel.step_cost ok
  have var {b : ℝ} := variable_error (b := b) s' B.input.subadditive (sel.quality ok) hR hq
  refine ⟨path_optimized s' B.input.subadditive,?_,?_,?_⟩
  · exact var (mul_nonneg hM.le hr.le) ((sel.short ok).general_shield _)
  · exact fun box => var (mul_nonneg hM.le hh.le) (B.box_shield box)
  · intro hL i hi
    rw [mul_max_of_nonneg _ _ hM.le]
    exact homogeneous_error s' B.input.subadditive hL (sel.quality ok)
      hR.le hq hcap (by positivity) i hi

end Finsler.Regular.Hybrid

namespace Finsler.Regular
/-- The moderate-regime solver with the two separate accuracy improvements
on top of the reduced count, with no assumptions about a solution, a fan,
or a viscosity estimate. -/
theorem moderate_3d (H : Data) (ok : Hybrid.moderate (H.M/H.m))
    {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := hybridMesh H hh
    ∃ L U, B.Result c L U ∧ Hybrid.Selected B ∧
      (B.fan.faceCount B.interior : ℝ) ≤ (B.interior.card : ℝ) * Hybrid.dyadic (H.M/H.m) ∧
      Hybrid.Estimate B U := by
  let B := hybridMesh H hh
  obtain ⟨L,U,r,sel,hcount,_⟩ := hybrid_3d H hh c
  rw [Hybrid.budget,min_eq_left ok] at hcount
  exact ⟨L,U,r,sel,hcount,sel.estimate ok r.result.solves⟩

end Finsler.Regular
end
