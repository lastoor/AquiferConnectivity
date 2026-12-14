import RegularError.Core

/-!
# Continuum hypotheses and the quadratic-test form of the eikonal equation

Only *global* quadratic contacts on the closed body are needed, so no
viscosity condition is imposed on the absorbing boundary. The lower test
allows arbitrarily good directions rather than requiring an attained dual
maximum. See `RegularError.Dynamic` for the dynamic programming route.
-/

namespace Finsler.RegularError
open scoped InnerProductSpace
noncomputable section
variable {D : Domain}

/-- The sign in both tests corresponds to escape *from* y:
`F_y^*(-∇u) = 1`. Extend the value to zero on the entire exterior. -/
structure Viscosity (Q : Gauge D) (u : E → ℝ) : Prop where
  nonneg : ∀ x, 0 ≤ u x
  zero : ∀ x, x ∉ D.inside → u x = 0
  lip : ∀ x y, |u x - u y| ≤ Q.M * ‖x - y‖
  upper : ∀ y ∈ D.inside, ∀ (p : E) (K : ℝ), 0 ≤ K →
    (∀ z ∈ D.body, u z - u y ≤ ⟪p, z - y⟫_ℝ + K * ‖z - y‖ ^ 2) →
    ∀ v, 0 ≤ Q.F y v + ⟪p, v⟫_ℝ
  lower : ∀ y ∈ D.inside, ∀ (p : E) (K : ℝ), 0 ≤ K →
    (∀ z ∈ D.body, ⟪p, z - y⟫_ℝ - K * ‖z-y‖ ^ 2 ≤ u z - u y) →
    ∀ η : ℝ, 0 < η → ∃ v, 0 < ‖v‖ ∧ Q.F y v + ⟪p, v⟫_ℝ < η * ‖v‖

end
end Finsler.RegularError
