import Completion.Radial
import Regular.Lattice
import RegularError.Dynamic

/-!
# From a body field and mesh spacing to an actual static conic march

Unlike the supplied-fan application, this version constructs the grid,
halo, primitive rays and triangle list. Its deliberately conservative
uniform fan has 48 K² faces; it is not the sharp adaptive stencil.
-/

namespace Finsler.Completion
open Finsler.RegularError (Domain Gauge Grid Viscosity)
open Finsler.Regular (Cartesian RegularResult Triangles regular_fast_marching)
noncomputable section

variable {D : Domain} {B : Field D} {P a : ℝ} {u : E → ℝ}

theorem completed_subadditive (ha : 0 < a) (hav : a ≤ B.V) :
    (B.completed ha hav).Subadditive :=
  fun x _ => gauge_fill_subadd (B.K x) ha

/-- Equality with a genuine infimum of regular polygonal upper sums,
rather than just conditional uniqueness of a second PDE solution. -/
theorem Intrinsic.completed_polygonal (s : Intrinsic B u P)
    (ha : 0 < a) (hav : a ≤ B.V) (hP : a*P ≤ 1) :
    u = (B.completed ha hav).polyValue :=
  (s.exact_completion ha hav hP).2 _
    ((B.completed ha hav).poly_viscosity (completed_subadditive ha hav))

def completionFan (ha : 0 < a) (hav : a ≤ B.V)
    (R : Cartesian D) (hk : 4 * (1/a) ≤ (1/B.V) * R.K) :
    Triangles R.grid (B.completed ha hav) :=
  R.triangles _ (fun x _ => gauge_fill_subadd (B.K x) ha) hk

/-- The completed problem needs no user-supplied minimizer, discrete
solution, triangulation, or ray coverage hypothesis. -/
theorem cartesian_conic_fast_marching (s : Intrinsic B u P)
    (ha : 0 < a) (hav : a ≤ B.V) (hP : a*P ≤ 1)
    (R : Cartesian D) (hk : 4 * (1/a) ≤ (1/B.V) * R.K) (c : ℕ) :
    (u = (B.completed ha hav).polyValue) ∧
    (∀ W, (completionFan ha hav R hk).faceCount W = W.card * (48 * R.K ^ 2)) ∧
    ∃ L U, RegularResult (completionFan ha hav R hk) c u L U := by
  refine ⟨s.completed_polygonal ha hav hP,?_,?_⟩
  · exact R.count _ (fun x _ => gauge_fill_subadd (B.K x) ha) hk
  · exact regular_fast_marching _ c (s.transfer ha hav hP)

namespace Radial

def mesh (h : ℝ) (hh : 0 < h) : Cartesian domain := ⟨4,by decide,h,hh⟩

def fan (h : ℝ) (hh : 0 < h) :=
  completionFan (B := field) zero_lt_one (show 1 ≤ field.V from le_rfl)
    (mesh h hh) (by change 4 * (1/(1:ℝ)) ≤ (1/(1:ℝ)) * ((4:ℕ) : ℝ); norm_num)

/-- Concrete end-to-end 3D conic instance: h and the local oracle cost
are the only free inputs. Accuracy refers to the original value 1−‖x‖.
The estimated event count uses the deliberately conservative uniform fan. -/
theorem end_to_end (h : ℝ) (hh : 0 < h) (c : ℕ) :
    (∃ i, (mesh h hh).active i) ∧
    (∀ W, (fan h hh).faceCount W = W.card * 768) ∧
    ∃ L U, RegularResult (fan h hh) c value L U := by
  have res := cartesian_conic_fast_marching intrinsic zero_lt_one (show 1 ≤ field.V from le_rfl)
    (by norm_num) (mesh h hh) (by change 4 * (1/(1:ℝ)) ≤ (1/(1:ℝ)) * ((4:ℕ) : ℝ); norm_num) c
  refine ⟨?_,res.2.1,res.2.2⟩
  have hp : (mesh h hh).point 0 = 0 := by
    apply PiLp.ext
    intro j
    simp
  obtain ⟨i,hi,_⟩ := (mesh h hh).all_interior 0 (by
    rw [hp]; exact Metric.mem_ball_self zero_lt_one)
  exact ⟨i,hi⟩

end Radial
end
end Finsler.Completion
