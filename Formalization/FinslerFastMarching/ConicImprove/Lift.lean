import Conic.Slab

/-!
# Lifted actions without random mixtures

The control list in this development is NOT a velocity--cost point net.
For each desired frozen pair (v,c) and bounded slope p we instead
find an action (w,d) satisfying

    d - c + ⟪p,w-v⟫ + B/2 ‖w-v‖² ≤ η.

Sampling support directions of a quadratically lifted graph gives
this by a single completion of squares. It does not require computing
a convex decomposition, taking derivatives of the exact value, or
differentiating the conic cost near a grazing ray.
-/

noncomputable section
namespace Conic.Lift
open scoped InnerProductSpace
variable {E I Q Y A C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Exactly the non-control hypotheses of `Slab.Discretization`. -/
structure Geometry (D : Slab E Y I A C Q) (J : ℕ) (m : Mesh) : Prop where
  triangle : ∀ n < J, ∀ i q k,
    ‖D.site ((D.kernel n i q).vertex k) - D.point n i q‖ ≤ m.h
  bias : ∀ n < J, ∀ i q,
    ‖(D.kernel n i q).mean D.site - D.point n i q‖ ≤ m.C * m.h ^ 2
  retract : ∀ n < J, ∀ i q,
    ‖D.point n i q - D.euler m n (D.node i) (D.represented n i q)‖ ≤ m.C * m.τ ^ 2

/-- Objective whose near-minimizers label the new finite action list. -/
def score (B : ℝ) (p v : E) (c : ℝ) := c + B*‖v‖^2 + ⟪p,v⟫_ℝ

/-- Quadratic support approximation for every bounded linear tilt;
no assumption of pointwise proximity of individual velocity-cost pairs. -/
def Covers (D : Slab E Y I A C Q) (J : ℕ) (m : Mesh) (B : ℝ) : Prop :=
  ∀ n < J, ∀ i a p, ‖p‖ ≤ B → ∃ q,
    let v := D.b n (D.node i) a
    let w := D.b n (D.node i) (D.represented n i q)
    D.ell n (D.node i) (D.represented n i q) - D.ell n (D.node i) a +
      ⟪p,w-v⟫_ℝ + B/2 * ‖w-v‖^2 ≤ m.η

/-- At each node we ask for one feasible δ-suboptimal control per
sampled support direction. Its construction cost is not a unit operation. -/
def Oracle (D : Slab E Y I A C Q) (J : ℕ) (B δ : ℝ) (grid : Q → E) : Prop :=
  ∀ n < J, ∀ i q a,
    score B (grid q) (D.b n (D.node i) (D.represented n i q))
      (D.ell n (D.node i) (D.represented n i q)) ≤
    score B (grid q) (D.b n (D.node i) a) (D.ell n (D.node i) a) + δ

end Conic.Lift
