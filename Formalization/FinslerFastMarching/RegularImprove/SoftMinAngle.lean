import RegularImprove.SoftMinFace

/-!
# Checking the aperture by finitely many dot products

The inner minimization ranges over all barycentric probabilities. Per-vertex
positive lower bounds on transformed pairwise cosines suffice, independent
of which weights attain an update. Different primitive lengths are allowed.
-/

namespace Finsler.SoftMin
open Finsler.RegularError
open scoped InnerProductSpace
noncomputable section

theorem projected_sq {v y : E} (hv : ‖v‖ = 1) :
    ‖y - ⟪v,y⟫_ℝ • v‖^2 = ‖y‖^2 - ⟪v,y⟫_ℝ^2 := by
  rw [norm_sub_sq_real,norm_smul,mul_pow,Real.norm_eq_abs,sq_abs,
      real_inner_smul_right,real_inner_comm y v,hv]
  ring

/-- A lower bound c on cosine and an upper bound s on sine yield
a certificate with no denominator other than the positive cosine. -/
theorem aperture_of_cos {v y : E} {c s σ : ℝ} (hv : ‖v‖ = 1) (hy : 0 < ‖y‖)
    (hc : 0 < c) (hs : 0 ≤ s) (hcs : 1 ≤ c^2 + s^2)
    (h : c * ‖y‖ ≤ ⟪v,y⟫_ℝ) (hσ : ‖y‖ * (s + s^2/c) ≤ σ) :
    Aperture σ v y := by
  let r := ‖y - ⟪v,y⟫_ℝ • v‖
  have he : r^2 = ‖y‖^2 - ⟪v,y⟫_ℝ^2 := projected_sq hv
  have hp := (mul_pos hc hy).trans_le h
  have hr : r ≤ s*‖y‖ := by
    apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hs hy.le)).mp
    rw [mul_pow]
    have hq := (sq_le_sq₀ (mul_pos hc hy).le hp.le).mpr h
    rw [mul_pow] at hq
    linarith only [hq,he,mul_le_mul_of_nonneg_right hcs (sq_nonneg ‖y‖)]
  have ho : ‖y‖*(s^2/c) ≤ σ-r := by linarith only [hr,hσ]
  refine ⟨hp,?_⟩
  change r^2 ≤ (σ-r) * ⟪v,y⟫_ℝ
  calc
    _ ≤ (s * ‖y‖)^2 := (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hs hy.le)).mpr hr
    _ = (‖y‖*(s^2/c)) * (c * ‖y‖) := by field_simp; ring
    _ ≤ _ := mul_le_mul ho h (mul_pos hc hy).le ((by positivity : 0 ≤ ‖y‖*(s^2/c)).trans ho)

/-- The bound on the cosine to one vertex persists under positive mixing
of the remaining rays, even if the corresponding probability is zero. -/
theorem aperture_of_pairs {p : Fin 3 → ℝ} {z : Fin 3 → E} {w : E}
    (hp : ∀ j, 0 ≤ p j) (hw : w = ∑ j, p j • z j) (hne : w ≠ 0)
    {c s σ : ℝ} (hc : 0 < c) (hs : 0 ≤ s) (hcs : 1 ≤ c^2 + s^2)
    (j : Fin 3) (hj : 0 < ‖z j‖)
    (pairs : ∀ k, c * ‖z j‖ * ‖z k‖ ≤ ⟪z k,z j⟫_ℝ)
    (hσ : ‖z j‖ * (s + s^2/c) ≤ σ) :
    Aperture σ (axis w) (z j) := by
  apply aperture_of_cos (norm_axis hne) hj hc hs hcs _ hσ
  rw [axis,real_inner_smul_left,le_inv_mul_iff₀ (norm_pos_iff.mpr hne),mul_comm]
  rw [hw,sum_inner]
  apply le_trans (mul_le_mul_of_nonneg_left (norm_sum_le _ _) (mul_pos hc hj).le)
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro k _
  rw [norm_smul,Real.norm_of_nonneg (hp k), real_inner_smul_left,
    mul_left_comm _ (p k)]
  exact mul_le_mul_of_nonneg_left (pairs k) (hp k)

/-- Sufficient condition in grid coordinates, using only face vertices. -/
def FaceTest (T : E ≃ₗ[ℝ] E) (σ : ℝ) (z : Fin 3 → E) : Prop :=
  ∀ j, 0 < ‖T (z j)‖ ∧ ∃ c s : ℝ, 0 < c ∧ 0 ≤ s ∧ 1 ≤ c^2 + s^2 ∧
    (∀ k, c * ‖T (z j)‖ * ‖T (z k)‖ ≤ ⟪T (z k),T (z j)⟫_ℝ) ∧
    ‖T (z j)‖ * (s + s^2/c) ≤ σ

theorem FaceTest.aperture {D : Domain} {I A : Type*} {G : Grid D I A}
    {i : I} {a : A} {T : E ≃ₗ[ℝ] E} {σ : ℝ}
    (test : FaceTest T σ (G.z i a)) (hi : G.active i) (ha : G.admissible i a) (j : Fin 3) :
    Aperture σ (axis (T (G.w i a))) (T (G.z i a j)) := by
  obtain ⟨hj,c,s,hc,hs,hcs,pairs,hσ⟩ := test j
  exact aperture_of_pairs (z := fun k => T (G.z i a k)) (G.pnn i hi a ha)
    (by simp only [Grid.w,Grid.z,map_sum,map_smul])
    ((map_ne_zero_iff T T.injective).mpr (G.nonzero i hi a ha)) hc hs hcs j hj pairs hσ

end
end Finsler.SoftMin
