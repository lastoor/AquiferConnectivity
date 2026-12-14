import RegularImprove.SoftMinMesh

/-!
# First-order regular fast marching for homogeneous Randers polytopes

This module supplies two versions of the result. A given stencil may use
per-face cosine checks and the actual exterior overshoot. The automatic
Cartesian theorem needs no mesh or solution input and includes the original
existence, uniqueness, marching and work conclusions.
-/

namespace Finsler.SoftMin
open Finsler.RegularError Finsler.Regular
noncomputable section

variable {D : Domain} {I A B : Type*} {Q : Gauge D} {G : Grid D I A}
variable [Fintype B] [Nonempty B]

namespace Polytope
variable (P : Polytope Q B)

/-- Use the finite corner tests for a supplied complete grid, with a
sharp overshoot bound b if available. It is the physical displacement
(including h), not the unscaled lattice offset, that enters FaceTest. -/
theorem tested_error [Fintype I] {U : I → ℝ} (s : G.Solves Q U)
    {σ b : ℝ} (hσ : 0 < σ)
    (test : ∀ i, G.active i → ∀ a, G.admissible i a → FaceTest P.T σ (G.z i a))
    (collar : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j d,
      -b ≤ P.branch (G.pos (G.next i a j)) d)
    (k : I) (hk : G.active k) :
    |U k - Q.pathValue (G.pos k)| ≤ max b (σ * Real.log (Fintype.card B)) :=
  P.error s hσ (fun i hi a ha j => (test i hi a ha).aperture hi ha j) collar k hk

omit [Fintype B] [Nonempty B] in
/-- Always-available overshoot bound. -/
theorem collar (G : Grid D I A) (i : I) (hi : G.active i)
    (a : A) (ha : G.admissible i a) (j : Fin 3) (d : B) :
    -(Q.M*G.δ) ≤ P.branch (G.pos (G.next i a j)) d := by
  have h : 0 < P.branch (G.pos i) d := (P.interior _).mp ((G.inside_iff i).mp hi) d
  have hc := (P.drop (G.mem hi) (G.pos (G.next i a j)) d).trans
    ((Q.upper _ (G.mem hi) _).trans (mul_le_mul_of_nonneg_left
      (G.offset_le i hi a ha j) Q.Mpos.le))
  linarith only [h,hc]

include P in
theorem uniform (C : Cartesian D) (hK : 4*Q.M ≤ Q.m*C.K)
    {U : C.Site → ℝ} (s : C.grid.Solves Q U)
    (i : C.Site) (hi : C.active i) :
    |U i - Q.pathValue (C.pos i)| ≤
      Q.M*C.h * max (Real.sqrt 3 * C.K) (4 * Real.log (Fintype.card B)) := by
  have hσ := mul_pos (mul_pos (by norm_num : (0:ℝ) < 4) Q.Mpos) C.hpos
  have h := P.error s hσ (cartesian_angle P.T P.b P.metric C hK) (P.collar C.grid) i hi
  rw [mul_max_of_nonneg _ _ (mul_pos Q.Mpos C.hpos).le]
  apply h.trans_eq
  congr 1
  · change Q.M * (C.h * (Real.sqrt 3 * C.K)) = _
    ring
  · ring

end Polytope

/-- **End-to-end first-order rate** for the uniform construction,
pointwise at every interior grid node, including shocks. The anisotropy
dependence in the maximum is a collar term. No continuum value formula,
smoothness of the solution, choice of optimal control, angle estimate,
or discrete solution is assumed. -/
theorem cartesian_polytope_3d (H : Data) (P : Polytope H.gauge B)
    {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let C := Cartesian.automatic H.gauge hh
    ∃ L U, Cartesian.ConstructedResult H.gauge H.interior_subadditive hh c
      H.gauge.pathValue L U ∧ ∀ i, C.active i →
      |U i - H.gauge.pathValue (C.pos i)| ≤
        H.M*h * max (Real.sqrt 3 * C.K) (4 * Real.log (Fintype.card B)) := by
  obtain ⟨L,U,result⟩ := regular_3d H hh c
  exact ⟨L,U,result,P.uniform (Cartesian.automatic H.gauge hh)
    (Cartesian.resolved H.gauge hh) result.result.solves⟩

end
end Finsler.SoftMin
