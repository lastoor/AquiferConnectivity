import Completion.Automatic
import RegularError.Path

/-!
# Static conic exit: intrinsic integral controls to explicit 3D solve

For this branch, the assumptions of §5 must be checked for the
*uncompleted* field. We require reachability, the intrinsic Lipschitz
bound on the closed domain, and the two intrinsic Hamiltonian contact
tests. Nonnegativity, zero exterior, and the global extension bound are
derived. No contact property of the completed problem is assumed.
-/
namespace Finsler.Completion
open scoped InnerProductSpace
open Finsler.RegularError (Domain Viscosity)
open Finsler.Regular (Cartesian)
noncomputable section

variable {D : Domain} {B : Field D} {P a : ℝ}

namespace Field
variable (B : Field D)

/-- Times of admissible integral trajectories reaching the exterior.
For the static branch the absorbing set is the entire boundary. -/
def times (x : E) : Set ℝ := {T | ∃ y, y ∉ D.inside ∧ Reaches B.K x y T}

def exit (x : E) : ℝ := sInf (B.times x)

theorem time_nonneg (x : E) {T : ℝ} (ht : T ∈ B.times x) : 0 ≤ T := by
  obtain ⟨_,_,p⟩ := ht
  exact p.1

theorem immediate (x : E) (hx : x ∉ D.inside) : 0 ∈ B.times x := by
  refine ⟨x,hx,le_rfl,fun _ => 0,intervalIntegrable_const,?_,?_⟩
  · apply Filter.Eventually.of_forall
    intro s hs
    simp at hs
  · simp

theorem exit_zero (x : E) (hx : x ∉ D.inside) : B.exit x = 0 :=
  (show IsLeast (B.times x) 0 from
    ⟨B.immediate x hx, fun _ ht => B.time_nonneg x ht⟩).csInf_eq

end Field

/-- These are intrinsic conditions, not assumptions about the output
of a regular solver. In particular, defining an infimum as a real
number is not by itself a certificate that the target is reachable. -/
structure StaticData (B : Field D) (P : ℝ) : Prop where
  Vpos : 0 < B.V
  Pnn : 0 ≤ P
  reachable : ∀ x ∈ D.inside, (B.times x).Nonempty
  lip : ∀ x ∈ D.body, ∀ y ∈ D.body, |B.exit x - B.exit y| ≤ P * ‖x-y‖
  upper : ∀ y ∈ D.inside, ∀ (p : E) (C : ℝ), 0 ≤ C →
    (∀ z ∈ D.body, B.exit z - B.exit y ≤ ⟪p,z-y⟫_ℝ + C * ‖z-y‖^2) →
    support (B.K y) (-p) ≤ 1
  lower : ∀ y ∈ D.inside, ∀ (p : E) (C : ℝ), 0 ≤ C →
    (∀ z ∈ D.body, ⟪p,z-y⟫_ℝ - C * ‖z-y‖^2 ≤ B.exit z - B.exit y) →
    1 ≤ support (B.K y) (-p)

namespace StaticData
variable (s : StaticData B P)
include s

theorem nonneg (x : E) : 0 ≤ B.exit x := by
  by_cases hx : x ∈ D.inside
  · exact le_csInf (s.reachable x hx) (fun _ ht => B.time_nonneg x ht)
  · exact (B.exit_zero x hx).ge

theorem diff (x y : E) : B.exit x - B.exit y ≤ P * ‖x-y‖ := by
  by_cases hx : x ∈ D.inside
  · by_cases hy : y ∈ D.inside
    · exact (abs_le.mp (s.lip _ (D.incl hx) _ (D.incl hy))).2
    · obtain ⟨z,hz,hz',hn⟩ := D.cross hx hy
      have h := (abs_le.mp (s.lip x (D.incl hx) z hz)).2
      rw [B.exit_zero z hz', norm_sub_rev x z] at h
      rw [B.exit_zero y hy, norm_sub_rev x y]
      exact h.trans (mul_le_mul_of_nonneg_left hn s.Pnn)
  · rw [B.exit_zero x hx]
    exact (sub_nonpos.mpr (s.nonneg y)).trans (mul_nonneg s.Pnn (norm_nonneg _))

theorem intrinsic : Intrinsic B B.exit P where
  nonneg := s.nonneg
  zero := B.exit_zero
  lip x y := abs_sub_le_iff.mpr ⟨s.diff x y, by rw [norm_sub_rev]; exact s.diff y x⟩
  upper := s.upper
  lower := s.lower

omit s in
/-- Interpret 1/0 as infinity in the *choice* of the radius. -/
def radius (V P : ℝ) : ℝ := if P = 0 then V else min V (1/P)

theorem certified : 0 < radius B.V P ∧ radius B.V P ≤ B.V ∧ radius B.V P * P ≤ 1 := by
  rw [radius]
  split
  next he => exact ⟨s.Vpos,le_rfl,by rw [he,mul_zero]; exact zero_le_one⟩
  next he =>
    have hp := lt_of_le_of_ne s.Pnn (Ne.symm he)
    exact ⟨lt_min s.Vpos (one_div_pos.mpr hp),min_le_left _ _,
      (le_div_iff₀ hp).mp (min_le_right _ _)⟩

theorem maximal (ha : a ≤ B.V) (hp : a*P ≤ 1) : a ≤ radius B.V P := by
  rw [radius]
  split
  next => exact ha
  next he =>
    exact le_min ha ((le_div_iff₀ (lt_of_le_of_ne s.Pnn (Ne.symm he))).mpr hp)

end StaticData

/-- Equality of the conic control value and the ordinary Finsler path
integral, with an actual fast-marching execution and its cost and error
bounds. The velocity sets themselves need not coincide. -/
theorem conic_3d (s : StaticData B P) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let Q := B.completed s.certified.1 s.certified.2.1
    (B.exit = Q.pathValue) ∧
    (∀ v, Viscosity Q v → B.exit = v) ∧
    ∃ L U, Cartesian.ConstructedResult Q
      (fun x _ => gauge_fill_subadd (B.K x) s.certified.1) hh c B.exit L U := by
  obtain ⟨_,hu,hsol⟩ := automatic_conic_fast_marching s.intrinsic s.certified.1
    s.certified.2.1 s.certified.2.2 hh c
  exact ⟨hu _ ((B.completed _ _).path_viscosity (completed_subadditive _ _)), hu, hsol⟩

namespace Radial

/-- This time even reachability and the intrinsic tests follow from
the example, not from any assumptions on a generic field. -/
theorem static_data : StaticData field 1 where
  Vpos := zero_lt_one
  Pnn := zero_le_one
  reachable x hx := ⟨_,(continuous_value (domain.incl hx)).1⟩
  lip := by
    intro x _ y _
    change |exitTime x - exitTime y| ≤ _
    rw [exitTime_eq]
    exact value_lip x y
  upper := by
    have h : Intrinsic field field.exit 1 := by
      change Intrinsic field exitTime 1
      rw [exitTime_eq]
      exact intrinsic
    exact h.upper
  lower := by
    have h : Intrinsic field field.exit 1 := by
      change Intrinsic field exitTime 1
      rw [exitTime_eq]
      exact intrinsic
    exact h.lower

end Radial
end
end Finsler.Completion
