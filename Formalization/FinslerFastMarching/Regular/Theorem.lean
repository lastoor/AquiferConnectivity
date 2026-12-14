import Regular.Work
import RegularError.Estimate

/-!
# Main regular 3D theorem for any supplied admissible fan

`regular_fast_marching` uses one common data structure to prove a legal
single-pass order exists, yields a unique Bellman value, fits in the
stated bucket array, has the stated event count and satisfies (3).
No unknown discrete solution occurs among its premises.
-/

noncomputable section
namespace Finsler.Regular
open Finsler.RegularError Triangles
variable {D : Domain} {I J : Type*} [Fintype I] [DecidableEq I]
variable {G : Grid D I (FaceAction J)} {Q : Gauge D}

/-- Every conclusion refers to *the same* execution and output vector.
Here c is the cost of one exact face solve. The bucket width is the proven
minimum physical predecessor gap, not a quantization of the computed values. -/
structure RegularResult (T : Triangles G Q) (c : ℕ) (u : E → ℝ)
    (L : List I) (U : I → ℝ) : Prop where
  execution : let P := march G Q (bucket (T.step*T.margin))
              P.Run P.interior 0 L U
  unique_run_value : let P := march G Q (bucket (T.step*T.margin))
                     ∀ L' V, P.Run P.interior 0 L' V → V = U
  write_once : let P := march G Q (bucket (T.step*T.margin))
               L.Nodup ∧ L.toFinset = P.interior ∧ L.length = P.interior.card
  ordered : L.Pairwise (fun i j =>
    bucket (T.step*T.margin) (U i) ≤ bucket (T.step*T.margin) (U j))
  solves : G.Solves Q U
  unique : ∀ V, G.Solves Q V ↔ V = U
  bucket_range : let gap := T.step*T.margin
                 let B := bins gap (Q.M * D.r + Q.M * G.δ)
                 ∀ i, 0 ≤ bucket gap (U i) ∧ bucket gap (U i) < (B : ℤ)
  oracle_work : let gap := T.step*T.margin
                let W := (march G Q (bucket gap)).interior
                let B := bins gap (Q.M * D.r + Q.M * G.δ)
                W.card ≤ T.work W L c B ∧
                T.work W L c B ≤ W.card + 4 * T.faceCount W * (1+c) + B
  accuracy : ∀ ε : ℝ, 0 < ε → ∀ i, G.active i →
    |U i - u (G.pos i)| ≤ Q.M * G.δ +
      (Q.M^2 / 2 + Q.L * Q.M^2 * D.r / Q.m) * ε +
      (Real.sqrt 3 * Q.M * D.r / (2 * Q.m)) * G.δ / ε
  optimized : ∀ i, G.active i →
    |U i - u (G.pos i)| ≤ Q.M * G.δ + 2 * Real.sqrt
      ((Q.M^2 / 2 + Q.L * Q.M^2 * D.r / Q.m) *
        (Real.sqrt 3 * Q.M * D.r / (2 * Q.m) * G.δ))

theorem regular_fast_marching (T : Triangles G Q) (c : ℕ) {u : E → ℝ} (v : Viscosity Q u) :
    ∃ L U, RegularResult T c u L U := by
  obtain ⟨L,U,run,s,uniq,bound,work⟩ := T.solve_with_work c
  have valid := T.valid (bucket_priority T.gap_pos)
  refine ⟨L,U,run,?_,run.once,run.ordered valid (Finset.Subset.refl _),
    s,uniq,bound,work,fun _ he => RegularError.error s v he,
    RegularError.optimized s v⟩
  intro _ L' V run'
  exact (run.solution_iff valid (Finset.Subset.refl _) V).mp
    ((run'.solution_iff valid (Finset.Subset.refl _) V).mpr rfl)

/-- On data for which a tighter boundary allowance b has been certified
(for example with an axial exit from a box), the same output improves. -/
theorem RegularResult.with_shield {T : Triangles G Q} {c : ℕ} {u : E → ℝ} {L U}
    (r : RegularResult T c u L U) (v : Viscosity Q u)
    {b : ℝ} (hb : 0 ≤ b) (sh : G.Shield Q b) (i : I) (hi : G.active i) :
    |U i - u (G.pos i)| ≤ b + 2 * Real.sqrt
      ((Q.M^2 / 2 + Q.L * Q.M^2 * D.r / Q.m) *
        (Real.sqrt 3 * Q.M * D.r / (2 * Q.m) * G.δ)) :=
  RegularError.optimized_of_shield r.solves v hb sh i hi

end Finsler.Regular
end
