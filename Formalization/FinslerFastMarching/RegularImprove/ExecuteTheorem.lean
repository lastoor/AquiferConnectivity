import RegularImprove.ExecuteGrid

/-!
# An actual program with a 3D continuum error estimate

At each active site the physical input gauge agrees, at this particular
spacing, with the rational table's signed polyhedral gauge. No iteration,
root approximation or real-number optimization call is used by `O.solve`.
-/
namespace Finsler.Execute.Octants.Layout
open Finsler.RegularError Finsler.Geometry Finset
noncomputable section
variable {D : Domain} {I : Type*} {O : Octants I}
variable (A : Layout D O) (Q : Gauge D)

/-- An equality of input costs; `O.b` and `O.c` include the mesh spacing. -/
def Matches : Prop :=
  ∀ i ∈ O.interior, ∀ v : E, Q.F (A.pos i) (A.h • v) = O.gaugeCost i v

theorem trial_eq (H : A.Matches Q) {i : I} (hi : i ∈ O.interior)
    (f : Signs) (p : Axis → ℝ) (hp : Simplex p) (u : I → ℝ) :
    A.grid.trial Q i (f,p) u = objective (O.b i) (O.table.augmented u i f) p := by
  have hw : A.grid.w i (f,p) = A.h • signed f p := by
    change (∑ j, p j • (A.pos (O.neighbor i j (f j)) - A.pos i)) = _
    simp only [A.step i hi, bary_edge]
  rw [Grid.trial,hw]
  change Q.F (A.pos i) (A.h • signed f p) + (∑ j, p j * u (O.neighbor i j (f j))) = _
  rw [H i hi, O.gauge_face i f p hp, objective]
  simp only [Table.augmented, table, mul_add, sum_add_distrib,add_assoc]

theorem solves_iff (H : A.Matches Q) (u : I → ℝ) :
    A.grid.Solves Q u ↔ O.table.SolvesReal 0 u := by
  constructor
  · intro s
    refine ⟨s.terminal,?_,?_⟩
    · intro i hi f _ p hp
      exact (s.sub i hi (f,p) hp).trans_eq (A.trial_eq Q H hi f p hp _)
    · intro i hi
      obtain ⟨⟨f,p⟩,hp,eq⟩ := s.attains i hi
      exact ⟨f,signs_complete f,p,hp,eq.trans (A.trial_eq Q H hi f p hp _)⟩
  · intro s
    refine ⟨s.boundary,?_,?_⟩
    · rintro i hi ⟨f,p⟩ hp
      rw [A.trial_eq Q H hi f p hp]
      exact s.below i hi f (signs_complete f) p hp
    · intro i hi
      obtain ⟨f,_,p,hp,eq⟩ := s.attains i hi
      exact ⟨(f,p),hp,eq.trans (A.trial_eq Q H hi f p hp _).symm⟩

variable [DecidableEq I]

/-- The returned rational labels solve the physical 3D triangular
minimization problem over *all* real simplex weights, uniquely. -/
theorem solve_grid (H : A.Matches Q) (u : I → ℝ) :
    A.grid.Solves Q u ↔ u = Table.lift (O.solve 0).2 := by
  rw [A.solves_iff Q H]
  have he : Table.lift (0 : I → ℚ) = 0 := by ext; simp [Table.lift]
  rw [← he]
  exact O.table.solve_real A.proper _ u

/-- The spacing h itself is the radius bound, independent of anisotropy,
because every ray used by this solver is an axial unit step. -/
theorem executable_3d [Fintype I] (H : A.Matches Q) (hs : Q.Subadditive) :
    let result := O.solve 0
    result.1.Nodup ∧ result.1.toFinset = O.interior.toFinset ∧
    result.1.length = O.interior.toFinset.card ∧
    (∀ u, A.grid.Solves Q u ↔ u = Table.lift result.2) ∧
    ∀ i ∈ O.interior, |(result.2 i : ℝ) - Q.pathValue (A.pos i)| ≤
      Q.M * A.h + 2 * Real.sqrt
        ((Q.M ^ 2 / 2 + Q.L * Q.M ^ 2 * D.r / Q.m) *
          (Real.sqrt 3 * Q.M * D.r / (2 * Q.m) * A.h)) := by
  obtain ⟨hn,he,hl⟩ := O.table.write_once A.proper 0
  refine ⟨hn,he,hl,A.solve_grid Q H,?_⟩
  intro i hi
  exact path_optimized ((A.solve_grid Q H _).mpr rfl) hs i hi

end
end Finsler.Execute.Octants.Layout
