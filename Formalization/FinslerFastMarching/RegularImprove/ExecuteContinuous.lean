import RegularImprove.ExecuteMarch

/-!
# The executable result solves the *real, continuous* face problem
The output of the rational program, after casting to ℝ, solves every
subsolution inequality for real barycentric weights and attains equality
at an admissible weight. Conversely every real solution is this vector.
Terminal labels are arbitrary rationals for this discrete result.
-/
namespace Finsler.Execute.Table
open Finsler.Geometry Finset
variable {I J : Type*} [DecidableEq I] (T : Table I J)
noncomputable section

structure SolvesReal (g u : I → ℝ) : Prop where
  boundary : ∀ i, i ∉ T.interior → u i = g i
  below : ∀ i ∈ T.interior, ∀ f ∈ T.faces i, ∀ p : Axis → ℝ, Simplex p →
    u i ≤ objective (T.b i f) (T.augmented u i f) p
  attains : ∀ i ∈ T.interior, ∃ f ∈ T.faces i, ∃ p : Axis → ℝ, Simplex p ∧
    u i = objective (T.b i f) (T.augmented u i f) p

theorem real_iff (H : T.Proper) (g u : I → ℝ) :
    T.SolvesReal g u ↔ T.problem.Solves T.problem.interior g u := by
  constructor
  · intro S
    refine ⟨fun i hi => S.boundary i (by simpa [problem] using hi),?_⟩
    intro i hi
    have hi' := List.mem_toFinset.mp hi
    obtain ⟨w,z,hz,he⟩ := (T.valid H).attain i hi ∅ u (by
      obtain ⟨f,hf,-⟩ := S.attains i hi'
      exact ⟨(f,{0}), T.enabled_iff.mpr
        ⟨hf,singleton_nonempty 0, fun _ _ => not_mem_empty _⟩⟩)
    refine ⟨z,hz,le_antisymm ?_ ?_⟩
    · obtain ⟨f,hf,p,hp,eq⟩ := S.attains i hi'
      rw [eq]
      apply face_bound (by exact_mod_cast H.bnn i hi' f hf) _ _ hp
      intro r hr _
      exact hz.2 (f,r) (T.enabled_iff.mpr
        ⟨hf,hr,fun _ _ => not_mem_empty _⟩)
    · obtain ⟨f,s⟩ := z
      obtain ⟨hf,hs,_⟩ := T.enabled_iff.mp hz.1
      simpa only [spread_exact hs] using S.below i hi' f hf _ (spread_simplex hs)
  · intro S
    constructor
    · exact fun i hi => S.1 i (by simpa [problem] using hi)
    · intro i hi f hf p hp
      obtain ⟨z,hz,he⟩ := S.2 i (List.mem_toFinset.mpr hi)
      rw [← he]
      apply face_bound (by exact_mod_cast H.bnn i hi f hf) _ _ hp
      intro r hr _
      exact hz.2 (f,r) (T.enabled_iff.mpr
        ⟨hf,hr,fun _ _ => not_mem_empty _⟩)
    · intro i hi
      obtain ⟨⟨f,s⟩,hz,he⟩ := S.2 i (List.mem_toFinset.mpr hi)
      obtain ⟨hf,hs,_⟩ := T.enabled_iff.mp hz.1
      exact ⟨f,hf,spread s,spread_simplex hs,he.symm.trans (spread_exact hs _ _).symm⟩

/-- Unique solution of a real continuum-of-weights Bellman equation,
computed without a real-valued oracle. -/
theorem solve_real (H : T.Proper) (g : I → ℚ) (u : I → ℝ) :
    T.SolvesReal (lift g) u ↔ u = lift (T.solve g).2 :=
  (T.real_iff H _ _).trans (T.solution H g u)

theorem write_once (H : T.Proper) (g : I → ℚ) :
    (T.solve g).1.Nodup ∧ (T.solve g).1.toFinset = T.interior.toFinset ∧
      (T.solve g).1.length = T.interior.toFinset.card :=
  (T.solve_correct H g).once

end
end Finsler.Execute.Table
