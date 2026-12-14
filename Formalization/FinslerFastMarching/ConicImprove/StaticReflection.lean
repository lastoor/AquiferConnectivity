import ConicImprove.StaticValue
import RegularImprove.AccuracySupport

/-!
# A cost-weighted second moment from acuteness

For a regular gauge dominating ‖A·‖, the reflection test on a face implies
that the root-mean-square transformed chart radius is at most twice the
gauge of the mean. Renormalizing lengths transfers a *first* moment bound
to arbitrarily scaled lattice rays. An upper bound on the individual
corner costs then gives a transformed second moment estimate. Neither the
anisotropy ratio nor the Euclidean radius appears explicitly.
-/

namespace Finsler.Completion.Ellipsoid
open scoped InnerProductSpace
open Finsler.Geometry Finsler.Regular Finsler.RegularError
noncomputable section

section General
variable {F : E → ℝ} {A : E →L[ℝ] E} {γ : ℝ} {z : Fin 3 → E}

private theorem mean_norm_le {p : Fin 3 → ℝ} (hp : Simplex p) (v : Fin 3 → E) :
    (∑ j, p j * ‖v j‖)^2 ≤ ∑ j, p j * ‖v j‖^2 := by
  let b := ∑ j, p j * ‖v j‖
  have h (j : Fin 3) : p j * (2*b*‖v j‖ - b^2) ≤ p j * ‖v j‖^2 := by
    exact mul_le_mul_of_nonneg_left (by linarith only [sq_nonneg (‖v j‖ - b)]) (hp.1 j)
  have ht := Finset.sum_le_sum (s := Finset.univ) (fun j _ => h j)
  simp only [mul_sub,Finset.sum_sub_distrib,← Finset.sum_mul,hp.2,one_mul,
    mul_left_comm (p _) (2*b),← Finset.mul_sum] at ht
  change 2*b*b - b^2 ≤ _ at ht
  exact le_trans (by change b^2 ≤ 2*b*b - b^2; linarith only) ht

/-- Reflection in the barycenter preserves the weighted sum of squares. -/
private theorem reflect_mean {p : Fin 3 → ℝ} (hp : Simplex p) (v : Fin 3 → E) (a : E)
    (ha : bary v p = a) :
    (∑ j, p j * ‖(2:ℝ) • a - v j‖^2) = ∑ j, p j * ‖v j‖^2 := by
  have h : ∑ j, p j * ⟪a,v j⟫_ℝ = ‖a‖^2 := by
    change (∑ j, p j • v j) = a at ha
    simp only [← real_inner_smul_right,← inner_sum,ha,real_inner_self_eq_norm_sq]
  have step (j : Fin 3) :
      p j * ‖(2:ℝ) • a - v j‖^2 =
        p j * (4*‖a‖^2) - 4*(p j*⟪a,v j⟫_ℝ) + p j*‖v j‖^2 := by
    rw [norm_sub_sq_real,norm_smul,Real.norm_of_nonneg (by norm_num : (0:ℝ) ≤ 2),
      real_inner_smul_left]; ring
  simp only [step,Finset.sum_add_distrib,Finset.sum_sub_distrib,← Finset.sum_mul,
    ← Finset.mul_sum,h,hp.2,one_mul,sub_self,zero_add]

theorem chart_moment (lo : ∀ v, ‖A v‖ ≤ F v)
    (hg : 0 ≤ γ) (hcert : ChartMargin F z γ) {p : Fin 3 → ℝ} (hp : Simplex p) :
    ∑ j, p j * ‖A (z j)‖ ≤ 2 * F (bary z p) := by
  have hf := (norm_nonneg _).trans (lo (bary z p))
  have hx : bary (fun j => A (z j)) p = A (bary z p) := by
    simp only [bary,map_sum,map_smul]
  have h (j : Fin 3) : ‖(2:ℝ) • A (bary z p) - A (z j)‖ ≤ 2 * F (bary z p) := by
    rw [← map_smul,← map_sub]
    apply (lo _).trans; linarith only [hcert p hp j,hg]
  apply (sq_le_sq₀ (Finset.sum_nonneg (fun j _ => mul_nonneg (hp.1 j) (norm_nonneg _)))
    (mul_nonneg (by norm_num) hf)).mp
  apply (mean_norm_le hp (fun j => A (z j))).trans
  rw [← reflect_mean hp _ _ hx]
  calc
    _ ≤ ∑ j, p j * (2*F (bary z p))^2 := Finset.sum_le_sum fun j _ =>
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) (h j) _) (hp.1 j)
    _ = _ := by rw [← Finset.sum_mul,hp.2,one_mul]

theorem scaled_chart_moment (lo : ∀ v, ‖A v‖ ≤ F v)
    (hom : ∀ a : ℝ, 0 ≤ a → ∀ v, F (a • v) = a * F v)
    (hg : 0 ≤ γ) (hcert : ChartMargin F z γ) {p s : Fin 3 → ℝ}
    (hp : Simplex p) (hs : ∀ j, 0 < s j) :
    ∑ j, p j * ‖A (s j • z j)‖ ≤ 2 * F (bary (fun j => s j • z j) p) := by
  let w := fun j => p j * s j
  let m := ∑ j, w j
  have hw : ∀ j, 0 ≤ w j := fun j => mul_nonneg (hp.1 j) (hs j).le
  have hm : 0 < m := by
    have he : ∃ i, 0 < p i := by
      by_contra! he
      have h0 : ∑ j, p j ≤ 0 := Finset.sum_nonpos fun j _ => he j
      rw [hp.2] at h0; exact not_le_of_gt zero_lt_one h0
    obtain ⟨i,hi⟩ := he
    exact (mul_pos hi (hs i)).trans_le
      (Finset.single_le_sum (f:=w) (fun j _ => hw j) (Finset.mem_univ i))
  have hn := simplex_normalize hm hw rfl
  have h := chart_moment lo hg hcert hn
  rw [bary_scale z w,hom _ (inv_pos.mpr hm).le] at h
  simp only [mul_assoc,← Finset.mul_sum] at h
  rw [mul_left_comm (2:ℝ),mul_le_mul_iff_of_pos_left (inv_pos.mpr hm)] at h
  rw [bary_reweight]
  simp only [map_smul,norm_smul,Real.norm_of_nonneg (hs _).le,← mul_assoc]
  exact h

end General

theorem face_moment {D : Domain} {I J : Type*} {G : Grid D I (FaceAction J)}
    {Q : Gauge D} (T : Triangles G Q) {A : E →L[ℝ] E}
    (lo : ∀ x ∈ D.body, ∀ v, ‖A v‖ ≤ Q.F x v)
    {b : ℝ} (hb : 0 ≤ b) (cap : Accuracy.StepCap G Q b)
    {i : I} (hi : G.active i) {a : FaceAction J} (ha : G.admissible i a) :
    ∑ j, G.p i a j * ‖A (G.z i a j)‖^2 ≤ 2*b*Q.F (G.pos i) (G.w i a) := by
  obtain ⟨f,p⟩ := a
  obtain ⟨hf,hp⟩ := (T.all_weights i hi f p).mp ha
  let s := fun j => T.step * T.scale i f j
  have hs : ∀ j, 0 < s j := fun j => mul_pos T.step_pos
    (zero_lt_one.trans_le (T.scale_ge _ hi _ hf j))
  have hz (j : Fin 3) : G.z i (f,p) j = s j • T.chartPoint i f j := by
    rw [Grid.z,T.vertices i hi f hf p,T.offsets _ hi _ hf,← mul_smul]
  have h : ∑ j, G.p i (f,p) j * ‖A (G.z i (f,p) j)‖ ≤
      2 * Q.F (G.pos i) (G.w i (f,p)) := by
    simp only [Grid.w,hz,T.weights i hi f hf p]
    exact scaled_chart_moment (lo _ (G.mem hi)) (Q.hom _ (G.mem hi))
      T.margin_pos.le (T.certificate i hi f hf) hp hs
  calc
    _ ≤ ∑ j, G.p i (f,p) j * (b * ‖A (G.z i (f,p) j)‖) := by
      apply G.weighted_le hi ha
      intro j
      rw [sq]
      exact mul_le_mul_of_nonneg_right ((lo _ (G.mem hi) _).trans (cap i hi _ ha j))
        (norm_nonneg _)
    _ = b * ∑ j, G.p i (f,p) j * ‖A (G.z i (f,p) j)‖ := by
      simp only [Finset.mul_sum,mul_left_comm b]
    _ ≤ _ := (mul_le_mul_of_nonneg_left h hb).trans_eq (by ring)

end
end Finsler.Completion.Ellipsoid
