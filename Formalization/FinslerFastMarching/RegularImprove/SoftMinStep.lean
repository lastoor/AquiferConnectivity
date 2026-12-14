import RegularError.Discrete
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-!
# Exponential cancellation for a transformed simplex

This is the local ingredient for a first-order estimate at shocks formed by
a finite minimum of supporting planes (and smooth branches). No smoothness
of the minimum itself is needed. The parameter σ has units of travel time.
-/

namespace Finsler.SoftMin
open Finsler.RegularError
open scoped InnerProductSpace
noncomputable section

/-- A scalar exponential majorant with a free bound r on the transverse projection. -/
theorem exp_tangent {σ r x d : ℝ} (hσ : 0 < σ) (hr : 0 ≤ r) (hlt : r < σ)
    (hx : |x| ≤ r) (hd : x^2 ≤ 2 * (σ-r) * d) :
    Real.exp ((x-d)/σ) ≤ 1 + x/σ := by
  let f := fun t : ℝ => 2*σ*(σ-r) * Real.log (1+t/σ) - 2*(σ-r)*t + t^2
  have positive (t : ℝ) (ht : -r ≤ t) : 0 < 1+t/σ := by
    apply (mul_pos_iff_of_pos_left hσ).mp
    field_simp
    linarith
  have der (t : ℝ) (ht : -r ≤ t) : HasDerivAt f (2*t*(t+r)/(σ+t)) t := by
    have hpos : 0 < σ + t := by linarith
    have hd₁ := (((hasDerivAt_id' t).div_const σ).const_add 1).log (positive _ ht).ne'
    have hd₂ := ((hd₁.const_mul (2*σ*(σ-r))).sub
      ((hasDerivAt_id' t).const_mul (2*(σ-r)))).add ((hasDerivAt_id' t).pow 2)
    convert hd₂ using 1
    field_simp
    ring
  have nonneg : f 0 ≤ f x := by
    rcases le_total 0 x with h | h
    · have hz : -r ≤ 0 := by linarith
      have m : MonotoneOn f (Set.Icc 0 x) := by
        apply monotoneOn_of_deriv_nonneg (convex_Icc _ _)
        · intro t ht
          exact (der t (hz.trans ht.1)).continuousAt.continuousWithinAt
        · intro t ht
          exact (der t (hz.trans (interior_subset ht).1)).differentiableAt.differentiableWithinAt
        · intro t ht
          have ht0 : 0 ≤ t := (interior_subset ht).1
          rw [(der t (hz.trans ht0)).deriv]
          positivity
      exact m (Set.left_mem_Icc.mpr h) (Set.right_mem_Icc.mpr h) h
    · have hz := (abs_le.mp hx).1
      have m : AntitoneOn f (Set.Icc x 0) := by
        apply antitoneOn_of_deriv_nonpos (convex_Icc _ _)
        · intro t ht
          exact (der t (hz.trans ht.1)).continuousAt.continuousWithinAt
        · intro t ht
          exact (der t (hz.trans (interior_subset ht).1)).differentiableAt.differentiableWithinAt
        · intro t ht
          have ht0 : t ≤ 0 := (interior_subset ht).2
          have htr := hz.trans (interior_subset ht).1
          rw [(der t htr).deriv]
          exact div_nonpos_of_nonpos_of_nonneg
            (mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)) (by linarith)
      exact m (Set.left_mem_Icc.mpr h) (Set.right_mem_Icc.mpr h) h
  simp only [f, zero_div, add_zero, Real.log_one, mul_zero, sub_zero,
    zero_pow (by decide : (2:ℕ) ≠ 0)] at nonneg
  have h : (x-d)/σ ≤ Real.log (1+x/σ) := by
    apply (div_le_iff₀ hσ).mpr
    apply (mul_le_mul_iff_of_pos_left (show 0 < 2*(σ-r) by linarith)).mp
    linarith only [nonneg,hd]
  exact (Real.exp_le_exp.mpr h).trans_eq (Real.exp_log (positive x (abs_le.mp hx).1))

/-- A geometric condition on a single ray relative to a transformed barycenter.
For σ>0 this is equivalent to σ ≥ ‖W‖ + ‖W‖²/l together with l>0. -/
structure Aperture (σ : ℝ) (v y : E) : Prop where
  forward : 0 < ⟪v,y⟫_ℝ
  budget : ‖y - ⟪v,y⟫_ℝ • v‖ ^ 2 ≤ (σ - ‖y - ⟪v,y⟫_ℝ • v‖) * ⟪v,y⟫_ℝ

theorem exp_ray {σ : ℝ} {u v y : E} (hσ : 0 < σ)
    (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) (h : Aperture σ v y) :
    Real.exp ((⟪u,y⟫_ℝ - ⟪v,y⟫_ℝ)/σ) ≤
      1 + ⟪u, y - ⟪v,y⟫_ℝ • v⟫_ℝ / σ := by
  let l := ⟪v,y⟫_ℝ
  let W := y - l • v
  have hl : 0 < l := h.forward
  have hb : ‖W‖^2 ≤ (σ-‖W‖)*l := h.budget
  have hlt : ‖W‖ < σ := by
    by_contra! hn
    have hz := mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hn) hl.le
    exact (not_lt_of_ge (hb.trans hz)) (sq_pos_of_pos (hσ.trans_le hn))
  have hproj : |⟪u,W⟫_ℝ| ≤ ‖W‖ := by
    simpa only [hu, one_mul] using abs_real_inner_le_norm u W
  have hort : ⟪v,W⟫_ℝ = 0 := by
    rw [show W = y-l • v by rfl, inner_sub_right, real_inner_smul_right,
        real_inner_self_eq_norm_sq, hv]
    dsimp [l]
    ring
  have hd : ⟪u,W⟫_ℝ^2 ≤ 2 * (σ-‖W‖) * ((1 - ⟪u,v⟫_ℝ)*l) := by
    have hx := abs_real_inner_le_norm (u-v) W
    rw [inner_sub_left,hort,sub_zero] at hx
    have hsq := sq_le_sq₀ (abs_nonneg _) (mul_nonneg (norm_nonneg _) (norm_nonneg _)) |>.mpr hx
    rw [sq_abs, mul_pow] at hsq
    have hn : ‖u-v‖^2 = 2 * (1-⟪u,v⟫_ℝ) := by
      rw [norm_sub_sq_real,hu,hv]
      ring
    apply hsq.trans
    apply (mul_le_mul_of_nonneg_left hb (sq_nonneg ‖u-v‖)).trans
    rw [hn]
    exact le_of_eq (by ring)
  have eq : ⟪u,y⟫_ℝ - ⟪v,y⟫_ℝ = ⟪u,W⟫_ℝ - (1-⟪u,v⟫_ℝ)*l := by
    simp only [W,l,inner_sub_right,real_inner_smul_right]
    ring
  rw [eq]
  exact exp_tangent hσ (norm_nonneg _) hlt hproj hd

end
end Finsler.SoftMin
