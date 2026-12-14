import Regular.Data
import RegularError.Path

/-!
# Three-dimensional regular fast marching, from metric to error

Main entry point: `Finsler.Regular.regular_3d`. The inputs are the analytic
domain and gauge data, a positive spacing, and the face-oracle cost parameter.
The continuum comparison is with the infimum of the *integrals* over finite
piecewise-C¹ exit paths in the closed body. No viscosity or Bellman solution
is assumed. The explicitly constructed uniform fan is conservative; consult
the adaptive construction separately for a sharper dependence on anisotropy.
-/
noncomputable section
namespace Finsler.Regular
open Finsler.RegularError

/-- Inspect `Cartesian.ConstructedResult` and its `RegularResult` field
for the precise order, complexity and error formulas. -/
theorem regular_3d (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    ∃ L U, Cartesian.ConstructedResult H.gauge H.interior_subadditive hh c
      H.gauge.pathValue L U :=
  Cartesian.constructed H.gauge H.interior_subadditive hh c
    (H.gauge.path_viscosity H.subadditive)

/-- For clarity this version spells out the estimate for every integer
triple in Ω, rather than asking the reader to supply a finite site index.
All estimates refer to the same output U, for every positive ε. -/
theorem every_interior_node (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := Cartesian.automatic H.gauge hh
    ∃ L U, Cartesian.ConstructedResult H.gauge H.interior_subadditive hh c
      H.gauge.pathValue L U ∧
      ∀ x : Index3, B.point x ∈ H.Ω → ∃ i : B.Site, i.index = x ∧
        ∀ ε : ℝ, 0 < ε →
          |U i - H.gauge.pathValue (B.point x)| ≤ H.M * B.radius +
          (H.M^2/2 + H.L * H.M^2 * inradius H.Ω / H.m) * ε +
          (Real.sqrt 3 * H.M * inradius H.Ω / (2*H.m)) * B.radius / ε := by
  let B := Cartesian.automatic H.gauge hh
  obtain ⟨L,U,r⟩ := regular_3d H hh c
  refine ⟨L,U,r,?_⟩
  intro x hx
  obtain ⟨i,hi,hx'⟩ := B.all_interior x hx
  refine ⟨i,hx',?_⟩
  intro ε he
  rw [← hx']
  exact r.result.accuracy ε he i hi

end Finsler.Regular
end
