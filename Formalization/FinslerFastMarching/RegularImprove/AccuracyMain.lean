import RegularImprove.AccuracyMesh
import RegularImprove.AccuracySupport
import Regular.Main

/-!
# End-to-end accuracy for constant-in-space gauges

No symmetry or smoothness is assumed. Keep the two directions of error
separate. A grid velocity may overshoot a supporting plane at most once
in the comparison; the transverse interpolation error is paid only on
the other side. The old checks of uniqueness, queue and work are retained.
-/

namespace Finsler.Accuracy
open Finsler.RegularError Finsler.Regular
noncomputable section
variable {D : Domain} {I A : Type*} [Fintype I] {G : Grid D I A} {Q : Gauge D} {U : I → ℝ}

theorem homogeneous_lower (s : G.Solves Q U) (hs : Q.Subadditive) (hL : Q.L = 0)
    {q R : ℝ} (quality : Quality G q R) (hR : 0 ≤ R) (hq : 0 < q)
    (k : I) (hk : G.active k) :
    Q.pathValue (G.pos k) - U k ≤ Q.M * Real.sqrt (q*(Q.M/Q.m)*D.r) := by
  have h := lower_global s hs quality hR hq k hk
  rw [hL] at h
  simp only [zero_mul, zero_div, add_zero, zero_add] at h
  apply h.trans_eq
  calc
    _ = Real.sqrt (2^2 * (Q.M^2/2 * (q*(Q.M*D.r)/(2*Q.m)))) := by
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by norm_num)]
    _ = Real.sqrt (Q.M^2 * (q*(Q.M/Q.m)*D.r)) := by congr 1; ring
    _ = _ := by rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq Q.Mpos.le]

/-- Useful independently of any particular algorithm for selecting a stencil. -/
theorem homogeneous_error (s : G.Solves Q U) (hs : Q.Subadditive) (hL : Q.L = 0)
    {q R b : ℝ} (quality : Quality G q R) (hR : 0 ≤ R) (hq : 0 < q)
    (cap : StepCap G Q b) (hb : 0 ≤ b) (k : I) (hk : G.active k) :
    |U k - Q.pathValue (G.pos k)| ≤ max b (Q.M * Real.sqrt (q*(Q.M/Q.m)*D.r)) := by
  rw [abs_le,neg_le_sub_iff_le_add,← sub_le_iff_le_add']
  exact ⟨(homogeneous_lower s hs hL quality hR hq k hk).trans (le_max_right _ _),
    (homogeneous_upper s hs hL cap hb k hk).trans (le_max_left _ _)⟩

/-- **Adaptive**: the leading normalized square-root term depends on
√κ rather than κ. There is also a separate first-order radial term.
The stronger `homogeneous_error` allows a smaller certified cap. -/
theorem adaptive_homogeneous_3d (H : Data) (hL : H.L = 0) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B : AdaptiveGrid := ⟨H,h,hh⟩
    ∃ L U, B.Result c L U ∧ ∀ i, B.active i →
      |U i - H.gauge.pathValue (B.pos i)| ≤
        H.M * max (h*(48 * Real.sqrt 3 * (H.M/H.m)))
          (Real.sqrt (h/2*(H.M/H.m)*H.body.r)) := by
  let B : AdaptiveGrid := ⟨H,h,hh⟩
  obtain ⟨L,U,res⟩ := B.solve c
  refine ⟨L,U,res,?_⟩
  intro i hi
  have hm : 0 ≤ H.M := H.gauge.Mpos.le
  rw [mul_max_of_nonneg _ _ hm]
  exact homogeneous_error res.result.solves H.subadditive hL (adaptive_quality B)
    (mul_nonneg (Real.sqrt_nonneg _) B.grid.radius_pos.le) (half_pos hh)
    (radius_cap B.grid H.gauge) (mul_nonneg hm B.grid.radius_pos.le) i hi

/-- **Uniform**: even the estimated constant of the leading term, normalized
by M, is independent of anisotropy. The radius still costs O(κh). -/
theorem cartesian_homogeneous_3d (H : Data) (hL : H.L = 0) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := Cartesian.automatic H.gauge hh
    ∃ L U, Cartesian.ConstructedResult H.gauge H.interior_subadditive hh c
      H.gauge.pathValue L U ∧ ∀ i, B.active i →
      |U i - H.gauge.pathValue (B.pos i)| ≤
        H.M * max (h*(Real.sqrt 3 * B.K)) (Real.sqrt (h*H.body.r/8)) := by
  let B := Cartesian.automatic H.gauge hh
  obtain ⟨L,U,res⟩ := regular_3d H hh c
  refine ⟨L,U,res,?_⟩
  intro i hi
  have hm : 0 ≤ H.M := H.gauge.Mpos.le
  have km : 0 < (B.K:ℝ) := by exact_mod_cast B.Kpos
  rw [mul_max_of_nonneg _ _ hm]
  have hu : 4 * H.M ≤ H.m * B.K := Cartesian.resolved H.gauge hh
  have small : h/(2*B.K)*(H.M/H.m) ≤ h/8 := by
    have hp := H.mpos
    rw [div_mul_div_comm, div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith only [mul_le_mul_of_nonneg_left hu hh.le]
  apply (homogeneous_error res.result.solves H.subadditive hL (cartesian_quality B)
    (mul_nonneg (Real.sqrt_nonneg _) B.grid.radius_pos.le)
    (div_pos B.hpos (mul_pos (by norm_num) km))
    (radius_cap B.grid H.gauge) (mul_nonneg hm B.grid.radius_pos.le) i hi).trans
  refine max_le_max le_rfl (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt ?_) hm)
  exact (mul_le_mul_of_nonneg_right small H.body.radius_nonneg).trans_eq (by ring)

end
end Finsler.Accuracy
