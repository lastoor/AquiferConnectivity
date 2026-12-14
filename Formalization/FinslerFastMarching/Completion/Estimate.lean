import Completion.Comparison
import RegularError.Estimate

/-!
# Numerical corollary for the static completion

The discrete equation uses the gauge of the convex-hull completion.
The value on the other side of the error estimate is the *intrinsic
conic value*. There is no regularization bias term.
-/

namespace Finsler.Completion
open Finsler.RegularError (Domain Grid)
noncomputable section
variable {D : Domain} {B : Field D} {P a : ℝ} {u : E → ℝ}
    {I A : Type*} [Fintype I] {G : Grid D I A} {U : I → ℝ}

theorem Intrinsic.error (s : Intrinsic B u P)
    (ha : 0 < a) (hav : a ≤ B.V) (hP : a*P ≤ 1)
    (sol : G.Solves (B.completed ha hav) U) {ε : ℝ} (he : 0 < ε)
    (i : I) (hi : G.active i) :
    |U i - u (G.pos i)| ≤ (1/a) * G.δ +
      ((1/a)^2 / 2 + (B.L/a^2) * (1/a)^2 * D.r / (1/B.V)) * ε +
      (Real.sqrt 3 * (1/a) * D.r / (2 * (1/B.V))) * G.δ / ε :=
  Finsler.RegularError.error sol (s.transfer ha hav hP) he i hi

theorem Intrinsic.optimized (s : Intrinsic B u P)
    (ha : 0 < a) (hav : a ≤ B.V) (hP : a*P ≤ 1)
    (sol : G.Solves (B.completed ha hav) U) (i : I) (hi : G.active i) :
    |U i - u (G.pos i)| ≤ (1/a) * G.δ + 2 * Real.sqrt
      (((1/a)^2 / 2 + (B.L/a^2) * (1/a)^2 * D.r / (1/B.V)) *
      (Real.sqrt 3 * (1/a) * D.r / (2 * (1/B.V)) * G.δ)) :=
  Finsler.RegularError.optimized sol (s.transfer ha hav hP) i hi

end
end Finsler.Completion
