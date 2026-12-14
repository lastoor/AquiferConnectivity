import StencilCount.Chart
import Geometry.Integer

/-! # Coordinates on a signed cube chart

The sublevel construction can extend past the boundary of the chart.  We
later cut each real triangle back to the chart before lifting it to integer
rays.  This file fixes the target square for normalization and clipping. -/

namespace Finsler.StencilCount
open Finsler.Geometry Finsler.Geometry.Cube

def ChartSet (i : Fin 3) (b : Bool) (x : E) : Prop :=
  ∃ u v : ℝ, |u| ≤ 1 ∧ |v| ≤ 1 ∧ chart i b u v = x

end Finsler.StencilCount
