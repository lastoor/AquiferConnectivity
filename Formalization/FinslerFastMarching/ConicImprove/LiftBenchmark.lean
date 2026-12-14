import ConicImprove.LiftSchedule
import ConicImprove.WindExact

/-!
# One end-to-end mathematical benchmark

This is the exact-real vector algorithm, not a claim about floating-point
roundoff. The terminal cost is max(0,2+x₀). It is nonconstant but depends
on just one transverse coordinate and is affine on the reachable part
of the chosen window. For a genuinely nonlinear two-coordinate example
with the same error guarantee, see `distance_error` below.
-/

noncomputable section
namespace Conic.Lift.Wind
open Conic.Wind

variable {k n : ℕ} {i : I}

theorem density_one : density 1 = 3 := by
  apply (Nat.ceil_eq_iff (by decide : (3:ℕ) ≠ 0)).mpr
  constructor
  · apply (Real.lt_sqrt (by positivity)).mpr
    norm_num
  · apply Real.sqrt_le_iff.mpr
    norm_num

theorem cuts_one (k : ℕ) : cuts 1 k = Nat.clog 2 (12*k^2) := by
  simp [cuts]

def unitMesh (hk : 2 ≤ k) := mesh hk (zero_le_one : (0:ℝ) ≤ 1)

def solve (hk : 2 ≤ k) (g : E → ℝ) (n : ℕ) :=
  output k (unitMesh hk) g 1 (3*k) (Nat.clog 2 (12*k^2)) n

/-- For any one-Lipschitz, bounded-below terminal function. -/
theorem unit_error (hk : 2 ≤ k) {g : E → ℝ}
    (lip : ∀ x y, |g x - g y| ≤ ‖x-y‖) (low : ∃ M, ∀ x, -M ≤ g x)
    (hn : n ≤ k^2) (hi : requested (unitMesh hk) i) :
    |solve hk g n i -
      law.value id g allow (1 - n*(1/(k:ℝ)^2)) 1 (site (unitMesh hk) i)| ≤
      (33/16) * (1/(k:ℝ)^2) := by
  have h := finite_wind hk zero_le_one zero_lt_one le_rfl
    (fun x y => (lip x y).trans_eq (one_mul _).symm) low hn hi
  rw [density_one,cuts_one,show (1:ℝ)+17/16*1=33/16 by norm_num] at h
  exact h

/-- Analytic check against the continuum integral, all requested nodes.
No assumption about the exact solution or the numerical output. -/
theorem benchmark_error (hk : 2 ≤ k)
    (hn : n ≤ k^2) (hi : requested (unitMesh hk) i) :
    let x := site (unitMesh hk) i
    let s := 1 - n*(1/(k:ℝ)^2)
    |solve hk benchmark n i -
      (2 + x 0 + ∫ t in s..(1:ℝ), (1+t)*Real.sqrt 2 - Real.sqrt ((1+t)^2 + 1))| ≤
      (33/16) * (1/(k:ℝ)^2) := by
  have lip : ∀ x y, |benchmark x - benchmark y| ≤ ‖x-y‖ := by
    rw [benchmark_eq]
    intro x y
    simpa [EuclideanSpace.norm_single] using payoff_lip 2 (EuclideanSpace.single 0 1) x y
  have h := unit_error hk lip ⟨0, fun x => (neg_zero.le.trans (le_max_left _ _))⟩ hn hi
  have hs : 0 ≤ 1 - n*(1/(k:ℝ)^2) :=
    sub_nonneg.mpr ((mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hn) (unitMesh hk).time_pos.le).trans_eq
      (horizon hk zero_le_one))
  rw [benchmark_value hs (sub_le_self _ (by positivity)) (abs_le.mp (hi 0)).1] at h
  exact h

/-- Distance to a chosen point as a terminal *penalty*, not prescribed
arrival at that point. This cost is nonlinear in both coordinates and has
a genuine corner at the chosen point. -/
theorem distance_error (hk : 2 ≤ k) (z : E)
    (hn : n ≤ k^2) (hi : requested (unitMesh hk) i) :
    let g := fun x : E => ‖x-z‖
    |solve hk g n i -
      law.value id g allow (1 - n*(1/(k:ℝ)^2)) 1 (site (unitMesh hk) i)| ≤
      (33/16) * (1/(k:ℝ)^2) := by
  refine unit_error hk ?_ ⟨0, fun x => neg_zero.le.trans (norm_nonneg _)⟩ hn hi
  intro x y
  simpa only [sub_sub_sub_cancel_right] using abs_norm_sub_norm_le (x-z) (y-z)

/-- Counts for the same solver as the analytic and distance checks. -/
theorem benchmark_schedule (k : ℕ) :
    Fintype.card (Visits k 3) = k^2 * (10*k^3+1)^2 * (6*k+1)^2 ∧
    Fintype.card (Tests k 3 (Nat.clog 2 (12*k^2))) =
      k^2 * (6*k+1)^2 * Nat.clog 2 (12*k^2) ∧
    Fintype.card (Fin 2 × ↥(box k)) + Fintype.card (Index (3*k)) =
      2*(10*k^3+1)^2 + (6*k+1)^2 :=
  exact_schedule k 3 (Nat.clog 2 (12*k^2))

end Conic.Lift.Wind
