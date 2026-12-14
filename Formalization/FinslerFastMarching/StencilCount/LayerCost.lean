import StencilCount.Scales
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Geometric summation of the sharp stencil work

Indices start at the note's layer −1. Radius = Δ t/M with κ=M/m.
Both values of Δ in the finite polygon construction (1/16 and 15/128)
are covered, and the value can vary by layer. The final theorem deliberately
exposes the per-layer work hypothesis: it does not verify an implementation
of the polygon oracle or the planar overlay procedure.
-/
namespace Finsler.StencilCount
noncomputable section

/-- A bound uniform in the number of layers. -/
theorem geometric_sqrt_sum {U r : ℝ} (hU : 0 ≤ U) (hr : 0 ≤ r) (hr1 : r < 1)
    (n : ℕ) (v : ℕ → ℝ) (h : ∀ j, j < n → v j ≤ U * (r^2)^j) :
    (∑ j ∈ Finset.range n, Real.sqrt (v j)) ≤ Real.sqrt U / (1-r) := by
  calc
    _ ≤ ∑ j ∈ Finset.range n, Real.sqrt U * r^j := by
      apply Finset.sum_le_sum
      intro j hj
      apply Real.sqrt_le_iff.mpr
      refine ⟨by positivity, ?_⟩
      rw [mul_pow, Real.sq_sqrt hU, ← pow_mul, Nat.mul_comm j 2, pow_mul]
      exact h j (Finset.mem_range.mp hj)
    _ = Real.sqrt U * ∑ j ∈ Finset.range n, r^j := (Finset.mul_sum _ _ _).symm
    _ ≤ _ := by
      apply (le_div_iff₀ (by linarith : 0 < 1-r)).mpr
      rw [mul_assoc, geom_sum_mul_neg]
      exact mul_le_of_le_one_right (Real.sqrt_nonneg _) (sub_le_self _ (pow_nonneg hr _))

def radius (κ Δ : ℝ) (j : ℕ) : ℝ :=
  Δ * ((8/9) * (9/8)^j) / κ

lemma radius_pos {κ Δ : ℝ} (hk : 1 ≤ κ) (hd : 1/16 ≤ Δ) (j : ℕ) :
    0 < radius κ Δ j := by
  have hp : 0 < κ := by linarith
  have hdp : 0 < Δ := by linarith
  unfold radius
  positivity

lemma inv_radius {κ Δ : ℝ} (hk : 1 ≤ κ) (hd : 1/16 ≤ Δ) (j : ℕ) :
    1 / radius κ Δ j ≤ 18 * κ * (8/9)^j := by
  have hp : 0 < κ := by linarith
  rw [div_le_iff₀ (radius_pos hk hd j)]
  have he : (8/9:ℝ)^j * (9/8:ℝ)^j = 1 := by
    rw [← mul_pow, show (8/9:ℝ) * (9/8:ℝ) = 1 by norm_num, one_pow]
  calc
    (1 : ℝ) ≤ 16 * Δ := by linarith
    _ = 18 * κ * (8 / 9) ^ j * radius κ Δ j := by
      unfold radius
      field_simp
      linarith only [congrArg (fun x : ℝ => x * (16 * Δ)) he]

lemma sqrt_radius_sum {κ : ℝ} (hk : 1 ≤ κ) (Δ : ℕ → ℝ) (hd : ∀ j, 1/16 ≤ Δ j)
    (n : ℕ) : (∑ j ∈ Finset.range n, Real.sqrt (1 / radius κ (Δ j) j)) ≤
      90 * Real.sqrt κ := by
  have hp : 0 < κ := by linarith
  have h0 : (8/9:ℝ) ≤ (17/18)^2 := by norm_num
  have h := geometric_sqrt_sum (U := 18 * κ) (r := 17/18) (by positivity)
    (by norm_num) (by norm_num) n (fun j => 1 / radius κ (Δ j) j)
    (fun j _ => (inv_radius hk (hd j) j).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by norm_num) h0 j) (by positivity)))
  rw [Real.sqrt_mul (by norm_num : (0:ℝ) ≤ 18)] at h
  have hs : Real.sqrt 18 ≤ 5 := Real.sqrt_le_iff.mpr (by norm_num)
  have ht := mul_le_mul_of_nonneg_right hs (Real.sqrt_nonneg κ)
  apply h.trans
  rw [div_le_iff₀ (by norm_num : (0:ℝ) < 1 - 17/18)]
  linarith only [ht]

lemma log_radius {κ Δ : ℝ} (hk : 1 ≤ κ) (hd : 1/16 ≤ Δ) (j : ℕ) :
    Real.log (2 + 1 / radius κ Δ j) ≤ 4 * Real.log (2 + κ) := by
  have hp : 0 < κ := by linarith
  have h1 : (8/9:ℝ)^j ≤ 1 :=
    pow_le_one₀ (by norm_num) (by norm_num)
  have hb : 1 / radius κ Δ j ≤ 18 * κ :=
    (inv_radius hk hd j).trans (mul_le_of_le_one_right (by positivity) h1)
  have hu : 2 + 1 / radius κ Δ j ≤ (2+κ)^4 := by
    have h3 : (3 : ℝ)^3 ≤ (2+κ)^3 :=
      pow_le_pow_left₀ (by norm_num) (by linarith) _
    rw [pow_succ]
    linarith only [mul_le_mul_of_nonneg_right h3 (by linarith : 0 ≤ 2+κ), hb, hp]
  have hpos := radius_pos hk hd j
  have h := Real.log_le_log (by positivity) hu
  rw [Real.log_pow] at h
  norm_num at h
  simpa only [one_div] using h

/-- Counts from any one chart over any finite number of layers. C includes
the fixed oracle factors; it need not depend on κ or the number of layers. -/
theorem layer_totals {κ C : ℝ} (hk : 1 ≤ κ) (hC : 0 ≤ C) (Δ : ℕ → ℝ)
    (hd : ∀ j, 1/16 ≤ Δ j) (n : ℕ) (pieces ops : ℕ → ℕ)
    (hp : ∀ j, j < n → (pieces j : ℝ) ≤ C * Real.sqrt (1 / radius κ (Δ j) j))
    (hw : ∀ j, j < n → (ops j : ℝ) ≤ C * Real.sqrt (1 / radius κ (Δ j) j) *
      Real.log (2 + 1 / radius κ (Δ j) j) ^ 2) :
    ((∑ j ∈ Finset.range n, pieces j : ℕ) : ℝ) ≤ 90 * C * Real.sqrt κ ∧
    ((∑ j ∈ Finset.range n, ops j : ℕ) : ℝ) ≤
      1440 * C * Real.sqrt κ * Real.log (2 + κ) ^ 2 := by
  let s := fun j => Real.sqrt (1 / radius κ (Δ j) j)
  have hsum : (∑ j ∈ Finset.range n, C * s j) ≤ 90 * C * Real.sqrt κ := by
    rw [← Finset.mul_sum]
    linarith only [mul_le_mul_of_nonneg_left (sqrt_radius_sum hk Δ hd n) hC]
  simp only [Nat.cast_sum]
  constructor
  · exact (Finset.sum_le_sum (fun j hj => hp _ (Finset.mem_range.mp hj))).trans hsum
  calc
    _ ≤ ∑ j ∈ Finset.range n, C * s j * (4 * Real.log (2 + κ))^2 := by
      apply Finset.sum_le_sum
      intro j hj
      apply (hw _ (Finset.mem_range.mp hj)).trans
      have hpos := radius_pos hk (hd j) j
      have hlog : 0 ≤ Real.log (2 + 1 / radius κ (Δ j) j) :=
        Real.log_nonneg (by linarith [one_div_pos.mpr hpos])
      exact mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ hlog (log_radius hk (hd j) j) 2) (by positivity)
    _ ≤ _ := by
      rw [← Finset.sum_mul]
      linarith only [mul_le_mul_of_nonneg_right hsum (sq_nonneg (4 * Real.log (2 + κ)))]

end
end Finsler.StencilCount
