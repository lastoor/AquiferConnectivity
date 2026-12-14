import RegularImprove.AccuracyGeneral

/-!
# Radial split for an arbitrary, possibly elongated face

A face fits a directional cap of cosine 1/C if all nonzero vertices make
that angle or less with a common unit vector. For a maximum offset r its
contribution to q is at most r(C-1/C), not C r. The cap and r can be
checked once per face. Unlike the cube-cell estimate this result allows
unrelated snapped corners and repeated vertices.
-/
namespace Finsler.Accuracy
open Finsler.RegularError
open scoped InnerProductSpace
noncomputable section

variable {D : Domain} {I A : Type*} {G : Grid D I A} {i : I} {a : A}
variable {C r q R : ℝ}

def Cap (z : Fin 3 → E) (C r : ℝ) : Prop :=
  0 < C ∧ (∀ j, ‖z j‖ ≤ r) ∧
    ∃ n : E, ‖n‖ = 1 ∧ ∀ j, ‖z j‖ ≤ C * ⟪n, z j⟫_ℝ

def FaceQuality (z : Fin 3 → E) (q R : ℝ) : Prop :=
  ∃ C r : ℝ, Cap z C r ∧ r ≤ R ∧ r*(C-C⁻¹) ≤ q

theorem mean_length (hi : G.active i) (ha : G.admissible i a) (cap : Cap (G.z i a) C r) :
    ‖G.w i a‖ ≤ ∑ j, G.p i a j * ‖G.z i a j‖ ∧
    (∑ j, G.p i a j * ‖G.z i a j‖) ≤ C * ‖G.w i a‖ := by
  constructor
  · apply (norm_sum_le _ _).trans
    apply Finset.sum_le_sum
    intro j _
    rw [norm_smul,Real.norm_of_nonneg (G.pnn _ hi _ ha j)]
  · obtain ⟨n,hn,h⟩ := cap.2.2
    have h₁ := real_inner_le_norm n (G.w i a)
    rw [hn,one_mul,G.dot_w] at h₁
    apply le_trans _ (mul_le_mul_of_nonneg_left h₁ cap.1.le)
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro j _
    rw [mul_left_comm C]
    exact mul_le_mul_of_nonneg_left (h j) (G.pnn _ hi _ ha j)

private theorem norm_cost {z d : E} (hz : ‖z‖ ≤ r) :
    ‖z - ‖z‖ • d‖^2 ≤ r * (‖z‖*(1+‖d‖^2) - 2*⟪d,z⟫_ℝ) := by
  have hnn : 0 ≤ ‖z‖*(1+‖d‖^2) - 2*⟪d,z⟫_ℝ := by
    linarith only [real_inner_le_norm d z,mul_nonneg (norm_nonneg z) (sq_nonneg (‖d‖-1))]
  rw [norm_sub_sq_real, norm_smul, Real.norm_of_nonneg (norm_nonneg z),
    real_inner_smul_right, real_inner_comm d z]
  exact le_trans (le_of_eq (by ring)) (mul_le_mul_of_nonneg_right hz hnn)

private theorem adjust {T w d C : ℝ} (hT : 0 < T) (hC : 0 < C)
    (hw : 0 < w) (ht : T ≤ C * w) (eq : w = T*d) :
    T*(1+d^2)-2*(T*d^2) ≤ (C-C⁻¹)*w := by
  have hinv : C⁻¹ ≤ d := by
    apply (mul_le_mul_iff_of_pos_left hT).mp
    rw [← eq,mul_comm T, inv_mul_le_iff₀ hC]
    exact ht
  linarith only [ht, mul_le_mul_of_nonneg_right hinv hw.le,
    congrArg (fun x => x*d) eq]

theorem radial_split (hi : G.active i) (ha : G.admissible i a)
    (shape : FaceQuality (G.z i a) q R) : Nonempty (Split G i a q R) := by
  obtain ⟨C,r,cap,hR,hq⟩ := shape
  let z := G.z i a
  let p := G.p i a
  let T := ∑ j, p j * ‖z j‖
  let d := T⁻¹ • G.w i a
  obtain ⟨hl,hu⟩ := mean_length hi ha cap
  have hw := G.wpos hi ha
  have hT : 0 < T := hw.trans_le hl
  have hr : 0 ≤ r := (norm_nonneg _).trans (cap.2.1 0)
  have he : G.w i a = T • d := by
    unfold d
    rw [smul_smul,mul_inv_cancel₀ hT.ne',one_smul]
  have hd : ‖G.w i a‖ = T*‖d‖ := by rw [he,norm_smul,Real.norm_of_nonneg hT.le]
  have hd' : ‖d‖ ≤ 1 := le_of_mul_le_mul_left
    (by rw [← hd,mul_one]; exact hl) hT
  have inner : (∑ j, p j * ⟪d,z j⟫_ℝ) = T*‖d‖^2 := by
    rw [show (∑ j, p j * ⟪d,z j⟫_ℝ) = ⟪d,G.w i a⟫_ℝ from (G.dot_w i a d).symm, he,
      real_inner_smul_right, real_inner_self_eq_norm_sq]
  let v := fun j => ‖z j‖ • d
  refine ⟨⟨v,?_,?_,?_,?_⟩⟩
  · intro j
    exact ⟨‖z j‖*T⁻¹,by positivity,by rw [mul_smul]⟩
  · rw [he]
    simp only [v,smul_smul,← Finset.sum_smul]
    rfl
  · intro j
    rw [show v j = ‖z j‖ • d from rfl,norm_smul,Real.norm_of_nonneg (norm_nonneg _)]
    exact (mul_le_of_le_one_right (norm_nonneg _) hd').trans ((cap.2.1 j).trans hR)
  · calc
      _ ≤ ∑ j, p j * (r*(‖z j‖*(1+‖d‖^2)-2*⟪d,z j⟫_ℝ)) :=
        Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (norm_cost (cap.2.1 j))
          (G.pnn i hi a ha j)
      _ = r * (T*(1+‖d‖^2)-2*(T*‖d‖^2)) := by
        rw [← inner,show T = ∑ j, p j * ‖z j‖ from rfl,Finset.sum_mul, Finset.mul_sum,
          ← Finset.sum_sub_distrib,Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j _
        ring
      _ ≤ r * ((C-C⁻¹)*‖G.w i a‖) :=
        mul_le_mul_of_nonneg_left (adjust hT cap.1 hw hu hd) hr
      _ ≤ _ := by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right hq hw.le

theorem radial_quality (G : Grid D I A)
    (shape : ∀ i, G.active i → ∀ a, G.admissible i a → FaceQuality (G.z i a) q R) :
    Quality G q R :=
  fun i hi a ha => radial_split hi ha (shape i hi a ha)

theorem default_quality (G : Grid D I A)
    (offset : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j, ‖G.z i a j‖ ≤ R) :
    Quality G (2*R/Real.sqrt 3) R := by
  apply radial_quality
  intro i hi a ha
  have hs : 0 < Real.sqrt 3 := Real.sqrt_pos_of_pos (by norm_num)
  refine ⟨Real.sqrt 3,R,⟨hs,offset i hi a ha,G.chart i hi a ha⟩,le_rfl,?_⟩
  rw [le_div_iff₀ hs,mul_assoc,sub_mul,Real.mul_self_sqrt (by norm_num),inv_mul_cancel₀ hs.ne']
  linarith only

end
end Finsler.Accuracy
