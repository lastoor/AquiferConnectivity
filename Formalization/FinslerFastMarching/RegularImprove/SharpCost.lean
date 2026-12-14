import RegularImprove.SharpGrid

/-! The cost of each admissible primitive jump grows with M rather than Mκ. -/
namespace Finsler.Regular.SharpGrid
open Finsler.Geometry Finsler.RegularError Finsler.StencilCount.Snap
noncomputable section

theorem cost_step (B : SharpGrid) : ∀ i, B.grid.active i → ∀ a, B.grid.admissible i a →
    ∀ j, B.input.gauge.F (B.grid.pos i) (B.grid.z i a j) ≤ 23 * B.input.gauge.M * B.h := by
  intro i hi a ha j
  change B.input.F (B.pos i) (B.pos (B.neighbor i a.1 j) - B.pos i) ≤ 23 * B.input.M * B.h
  rw [B.displacement hi ha.1, B.input.hom (B.pos i) (B.grid.mem hi) B.h B.positive.le, mul_comm _ B.h]
  exact mul_le_mul_of_nonneg_left ((B.cert hi).cost _ ha.1 j) B.positive.le

end
end Finsler.Regular.SharpGrid
