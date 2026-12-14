import RegularImprove.SharpFallback

/-!
# Solver using the smaller certified record budget

Here and below N counts interior sites, not the absorbing halo. A retained
face is charged at each owner, even if several owners happen to have identical
local gauges. This is still an exact real face-oracle model.
-/
noncomputable section
namespace Finsler.Regular
open Finsler.Geometry Finsler.RegularError Finsler.StencilCount Triangles
open scoped Classical InnerProductSpace

namespace Hybrid

theorem moderate_of_small {κ : ℝ} (hk : 0 ≤ κ)
    (hk' : Real.sqrt κ ≤ Snap.shellFactor / 41616) : moderate κ := by
  apply le_trans (min_le_left _ _)
  unfold shell
  have h := mul_le_mul_of_nonneg_right hk' (Real.sqrt_nonneg κ)
  rw [Real.mul_self_sqrt hk] at h
  linarith only [h]

/-- A selection property carried by a single grid at every interior site. -/
def Selected (B : SharpGrid) : Prop :=
  ∀ x ∈ B.baseGrid.interior,
    Improved (B.input.F (B.baseGrid.point x)) B.input.m B.input.M (B.faces x)

variable {B : SharpGrid}

theorem Selected.count (sel : Selected B) :
    (B.fan.faceCount B.interior : ℝ) ≤
      (B.interior.card : ℝ) * budget (B.input.M/B.input.m) := by
  unfold Triangles.faceCount
  rw [Nat.cast_sum]
  have h (i : B.Site) (hi : i ∈ B.interior) :
      ((B.fan.faces i).card : ℝ) ≤ budget (B.input.M/B.input.m) :=
    (sel i.index (mem_interior.mp hi)).count
  simpa only [Finset.sum_const,nsmul_eq_mul] using Finset.sum_le_sum h

theorem Selected.offset (sel : Selected B) (ok : moderate (B.input.M/B.input.m)) :
    ∀ i, B.grid.active i → ∀ a, B.grid.admissible i a → ∀ j,
      ‖B.grid.z i a j‖ ≤ B.h * (3 * Real.sqrt 3 * (B.input.M/B.input.m)) := by
  intro i hi a ha j
  change ‖B.pos (B.neighbor i a.1 j) - B.pos i‖ ≤ _
  rw [B.displacement hi ha.1,norm_smul,Real.norm_of_nonneg B.positive.le]
  exact mul_le_mul_of_nonneg_left ((sel _ hi).radius ok _ ha.1 j) B.positive.le

theorem Selected.step_cost (sel : Selected B) (ok : moderate (B.input.M/B.input.m)) :
    ∀ i, B.grid.active i → ∀ a, B.grid.admissible i a → ∀ j,
      B.input.gauge.F (B.grid.pos i) (B.grid.z i a j) ≤ B.input.M * (6*B.h) := by
  intro i hi a ha j
  change B.input.F (B.pos i) (B.pos (B.neighbor i a.1 j) - B.pos i) ≤ _
  rw [B.displacement hi ha.1, B.input.hom (B.pos i) (B.grid.mem hi) B.h B.positive.le]
  rw [show B.input.M * (6*B.h) = B.h * (6 * B.input.M) by ring]
  exact mul_le_mul_of_nonneg_left ((sel _ hi).cost ok _ ha.1 j) B.positive.le

theorem Selected.work (sel : Selected B) {c : ℕ} {L : List B.Site} {U : B.Site → ℝ}
    (r : B.Result c L U) (w : ℝ) :
    (B.events L c w : ℝ) ≤
      B.interior.card * (1 + 4 * budget (B.input.M/B.input.m) * (1+c)) + B.costBins w := by
  have h := (B.fan.work_bounds r.result.execution c (B.costBins w)).2
  apply le_trans (Nat.cast_le.mpr h)
  change ((B.interior.card + 4*B.fan.faceCount B.interior * (1+c) + B.costBins w : ℕ) : ℝ) ≤ _
  push_cast
  have h' := mul_le_mul_of_nonneg_right sel.count (by positivity : (0:ℝ) ≤ 1 + c)
  linarith only [h']

end Hybrid

def hybridMesh (H : Data) {h : ℝ} (hh : 0 < h) : SharpGrid where
  input := H
  h := h
  positive := hh
  make := fun hg => ⟨_,(Classical.choose_spec (Hybrid.improved_stencil hg)).cert⟩

theorem selected_hybrid (H : Data) {h : ℝ} (hh : 0 < h) :
    Hybrid.Selected (hybridMesh H hh) := by
  let B := hybridMesh H hh
  intro x hx
  rw [SharpGrid.faces,dif_pos hx]
  exact Classical.choose_spec (Hybrid.improved_stencil (B.local_gauge hx))

/-- The same output has all sharp-solver guarantees and the tighter record
budget. For an actual bucket schedule supply a legitimate width as in the
last conjunct. See Selected.offset and Selected.step_cost for the shorter
rays and cheaper jumps when the dyadic bound wins. -/
theorem hybrid_3d (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := hybridMesh H hh
    ∃ L U, B.Result c L U ∧ Hybrid.Selected B ∧
      (B.fan.faceCount B.interior : ℝ) ≤ (B.interior.card : ℝ) * Hybrid.budget (H.M/H.m) ∧
      ∀ α w : ℝ, 0 ≤ w → (∀ x ∈ H.Ω, α ≤ x 0 ∧ x 0 ≤ α + w) →
        (∀ i, 0 ≤ bucket (h*(H.m/32)) (U i) ∧
          bucket (h*(H.m/32)) (U i) < (B.costBins w : ℤ)) ∧
        B.interior.card ≤ B.events L c w ∧
        (B.events L c w : ℝ) ≤
          B.interior.card * (1 + 4 * Hybrid.budget (H.M/H.m) * (1+c)) + B.costBins w := by
  let B := hybridMesh H hh
  obtain ⟨L,U,r⟩ := B.solve c
  have hs := selected_hybrid H hh
  refine ⟨L,U,r,hs,hs.count,?_⟩
  intro α w hw hr
  obtain ⟨hscan,hl,_⟩ := r.scan α w hw hr
  exact ⟨hscan,hl,hs.work r w⟩

end Finsler.Regular
end
