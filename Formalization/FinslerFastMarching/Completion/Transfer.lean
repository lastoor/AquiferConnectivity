import Completion.Gauge
import RegularError.Contacts

/-!
# From the intrinsic conic eikonal equation to the regular completed one

The input is the **intrinsic** solution, tested against global quadratic
polynomials at interior contacts. As in the regular error proof the
function uses its zero extension. Neither its Lipschitz bound nor its
eikonal equation is taken from the completed problem.
-/

namespace Finsler.Completion
open scoped InnerProductSpace
open Finsler.RegularError (Domain Viscosity contact_slope)
noncomputable section
variable {D : Domain} {B : Field D} {u : E → ℝ} {a P : ℝ}

/-- The two support inequalities are the quadratic-test form of
`H_x(-Du) = 1`, with a zero absorbing boundary. -/
structure Intrinsic (B : Field D) (u : E → ℝ) (P : ℝ) : Prop where
  nonneg : ∀ x, 0 ≤ u x
  zero : ∀ x, x ∉ D.inside → u x = 0
  lip : ∀ x y, |u x - u y| ≤ P * ‖x-y‖
  upper : ∀ y ∈ D.inside, ∀ (p : E) (C : ℝ), 0 ≤ C →
    (∀ z ∈ D.body, u z - u y ≤ ⟪p,z-y⟫_ℝ + C * ‖z-y‖^2) →
    support (B.K y) (-p) ≤ 1
  lower : ∀ y ∈ D.inside, ∀ (p : E) (C : ℝ), 0 ≤ C →
    (∀ z ∈ D.body, ⟪p,z-y⟫_ℝ - C * ‖z-y‖^2 ≤ u z - u y) →
    1 ≤ support (B.K y) (-p)

namespace Intrinsic

theorem lip_le (s : Intrinsic B u P) (ha : 0 < a) (hP : a*P ≤ 1) (x y : E) :
    |u x-u y| ≤ (1/a) * ‖x-y‖ := by
  apply (s.lip x y).trans
  apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
  rw [le_div_iff₀ ha, mul_comm]
  exact hP

/-- The gradient bound at the upper test is derived from the Lipschitz
estimate, so the borderline choice aP = 1 is allowed. -/
theorem upper_fill (s : Intrinsic B u P) (ha : 0 < a) (hP : a*P ≤ 1)
    {y : E} (hy : y ∈ D.inside) {p : E} {C : ℝ} (hc : 0 ≤ C)
    (test : ∀ z ∈ D.body, u z - u y ≤ ⟪p,z-y⟫_ℝ + C * ‖z-y‖^2) :
    support (fill (B.K y) a) (-p) ≤ 1 := by
  have hs : ‖-p‖ ≤ 1/a := by
    apply contact_slope hy hc (one_div_pos.mpr ha)
    intro z hz
    rw [inner_neg_left]
    linarith only [test z hz, (abs_le.mp (s.lip_le ha hP z y)).1]
  have hy' := D.incl hy
  rw [support_fill (B.compact y hy') ⟨0, B.zero y hy'⟩ ha.le]
  exact max_le (s.upper y hy p C hc test) (by
    rw [mul_comm]
    exact (le_div_iff₀ ha).mp hs)

theorem lower_fill (s : Intrinsic B u P) (ha : 0 < a)
    {y : E} (hy : y ∈ D.inside) {p : E} {C : ℝ} (hc : 0 ≤ C)
    (test : ∀ z ∈ D.body, ⟪p,z-y⟫_ℝ - C * ‖z-y‖^2 ≤ u z - u y) :
    1 ≤ support (fill (B.K y) a) (-p) := by
  have hy' := D.incl hy
  rw [support_fill (B.compact y hy') ⟨0, B.zero y hy'⟩ ha.le]
  exact (s.lower y hy p C hc test).trans (le_max_left _ _)

/-- The completed Minkowski functional satisfies *both* directional
tests of the regular error theorem for the original solution. -/
theorem transfer (s : Intrinsic B u P) (ha : 0 < a) (hav : a ≤ B.V) (hP : a*P ≤ 1) :
    Viscosity (B.completed ha hav) u where
  nonneg := s.nonneg
  zero := s.zero
  lip := s.lip_le ha hP
  upper y hy p C hc test := by
    have hy' := D.incl hy
    have hm := (maximizes_support (B.compact y hy') ⟨0, B.zero y hy'⟩ (-p)).hull_union
      (maximizes_ball ha.le (-p))
    have h := s.upper_fill ha hP hy hc test
    rw [fill, hm.eq_support] at h
    exact dual_upper ha (fun v hv => (hm.2 v hv).trans h)
  lower y hy p C hc test η hη := by
    have hy' := D.incl hy
    have hm := (maximizes_support (B.compact y hy') ⟨0, B.zero y hy'⟩ (-p)).hull_union
      (maximizes_ball ha.le (-p))
    obtain ⟨w,hw,he⟩ := hm.1
    have h := s.lower_fill ha hy hc test
    rw [fill, hm.eq_support, ← he, inner_neg_left] at h
    have hn : 0 < ‖w‖ := by
      apply norm_pos_iff.mpr
      intro h0
      subst w
      simp at h
      exact not_le_of_gt zero_lt_one h
    refine ⟨w,hn,?_⟩
    change gauge (fill (B.K y) a) w + ⟪p, w⟫_ℝ < η * ‖w‖
    have hg : gauge (fill (B.K y) a) w ≤ 1 := gauge_le_one_of_mem hw
    linarith only [hg, h, mul_pos hη hn]

end Intrinsic
end
end Finsler.Completion
