import Conic.Continuum

/-!
# Accuracy versus candidate count

The work statements use explicit size bounds on the level, vertex and
candidate index sets. They do not charge point location or net generation
as unit cost unless a separate oracle model warrants it.
-/

noncomputable section
namespace Conic

theorem Mesh.balanced (m : Mesh) (small : m.τ ≤ 1) (spacing : m.h ≤ m.τ * Real.sqrt m.τ)
    (net : m.η ≤ m.τ) : m.rate ≤ 4 * m.τ := by
  have h₁ : m.h / Real.sqrt m.τ ≤ m.τ :=
    (div_le_iff₀ (Real.sqrt_pos.mpr m.time_pos)).mpr spacing
  have h₂ : m.h ^ 2 / m.τ ≤ m.τ := by
    apply (div_le_iff₀ m.time_pos).mpr
    have e := pow_le_pow_left₀ m.mesh_pos.le spacing 2
    rw [mul_pow, Real.sq_sqrt m.time_pos.le] at e
    exact e.trans ((mul_le_of_le_one_right (sq_nonneg _) small).trans_eq (sq _))
  unfold rate
  linarith only [h₁, h₂, net]

/-- With inverse target accuracy N, cardinality bounds give N⁶ or N⁵
candidate schedules, according to the size of the supplied action list. -/
theorem schedule_scaling (J N cJ cP cQ : ℕ) (I Q : Type*) [Fintype I] [Fintype Q]
    (levels : J ≤ cJ * N) (spatial : Fintype.card I ≤ cP * N^3) :
    (Fintype.card Q ≤ cQ * N^2 →
      Fintype.card (Fin J × I × Q) ≤ cJ * cP * cQ * N^6) ∧
    (Fintype.card Q ≤ cQ * N →
      Fintype.card (Fin J × I × Q) ≤ cJ * cP * cQ * N^5) ∧
    Fintype.card (Fin 2 × I) ≤ 2 * cP * N^3 := by
  rw [(candidate_count J I Q).1, (candidate_count J I Q).2.2]
  have h := Nat.mul_le_mul levels spatial
  refine ⟨fun hq => (Nat.mul_le_mul h hq).trans_eq (by ring),
    fun hq => (Nat.mul_le_mul h hq).trans_eq (by ring), ?_⟩
  exact (Nat.mul_le_mul_left 2 spatial).trans_eq (by ring)

end Conic
