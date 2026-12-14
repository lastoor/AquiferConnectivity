import Completion.Estimate
import Regular.Theorem

/-!
# Static conic fast marching by certified completion

This theorem links the intrinsic tests, the concrete completed gauge,
the continuum comparison proof, and the *same* regular execution as the
marching theorem. The alternative time-slab theorem has different inputs.
-/

namespace Finsler.Completion
open Finsler.RegularError (Domain Grid Viscosity)
open Finsler.Regular (Triangles FaceAction RegularResult regular_fast_marching)
noncomputable section
variable {D : Domain} {B : Field D} {P a : ℝ} {u : E → ℝ}
    {I J : Type*} [Fintype I] [DecidableEq I] {G : Grid D I (FaceAction J)}

/-- §5, combined theorem. Supply an admissible triangular fan for the
explicit completed gauge. The conclusion includes a unique continuum
value and a one-pass execution, discrete uniqueness, event-count bounds,
and the original intrinsic value estimate, not just a consistency test. -/
theorem static_conic_fast_marching (s : Intrinsic B u P)
    (ha : 0 < a) (hav : a ≤ B.V) (hP : a*P ≤ 1)
    (T : Triangles G (B.completed ha hav)) (c : ℕ) :
    (∀ v, Viscosity (B.completed ha hav) v → u = v) ∧
    ∃ L U, RegularResult T c u L U := by
  obtain ⟨sol,uniq⟩ := s.exact_completion ha hav hP
  exact ⟨uniq, regular_fast_marching T c sol⟩

end
end Finsler.Completion
