import RegularImprove.SoftMinStep

/-!
# Soft minimum of a finite family of branches

The logarithmic transform is used only in the proof, not by the algorithm.
Its correction is linear in the transverse jump; it cancels on averaging.
-/
namespace Finsler.SoftMin
open Finsler.RegularError
open scoped InnerProductSpace
noncomputable section

variable {B : Type*} [Fintype B] [Nonempty B]

def partition (σ : ℝ) (ℓ : B → ℝ) : ℝ := ∑ d, Real.exp (-ℓ d / σ)
def soft (σ : ℝ) (ℓ : B → ℝ) : ℝ := -σ * Real.log (partition σ ℓ)
def blend (σ : ℝ) (ℓ : B → ℝ) (u : B → E) : E :=
  (partition σ ℓ)⁻¹ • ∑ d, Real.exp (-ℓ d / σ) • u d

theorem part_pos (σ : ℝ) (ℓ : B → ℝ) : 0 < partition σ ℓ :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

omit [Nonempty B] in
theorem soft_upper {σ : ℝ} (hσ : 0 < σ) (ℓ : B → ℝ) (d : B) : soft σ ℓ ≤ ℓ d := by
  have h : Real.exp (-ℓ d / σ) ≤ partition σ ℓ :=
    Finset.single_le_sum (f := fun i => Real.exp (-ℓ i / σ))
      (fun _ _ => (Real.exp_pos _).le) (Finset.mem_univ d)
  have hp := Real.log_le_log (Real.exp_pos _) h
  rw [Real.log_exp] at hp
  unfold soft
  linarith only [(div_le_iff₀ hσ).mp hp]

theorem soft_lower {σ x : ℝ} (hσ : 0 < σ) (ℓ : B → ℝ) (hx : ∀ d, x ≤ ℓ d) :
    x - σ * Real.log (Fintype.card B) ≤ soft σ ℓ := by
  have h : partition σ ℓ ≤ Fintype.card B * Real.exp (-x/σ) := by
    calc
      _ ≤ ∑ _ : B, Real.exp (-x/σ) := Finset.sum_le_sum fun d _ =>
        Real.exp_le_exp.mpr (div_le_div_of_nonneg_right (neg_le_neg (hx d)) hσ.le)
      _ = _ := by rw [Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
  have hc : 0 < (Fintype.card B : ℝ) := by exact_mod_cast Fintype.card_pos
  have hp := Real.log_le_log (part_pos σ ℓ) h
  rw [Real.log_mul hc.ne' (Real.exp_pos _).ne', Real.log_exp] at hp
  unfold soft
  have hdiv : Real.log (partition σ ℓ) - Real.log (Fintype.card B) ≤ -x/σ := by
    linarith only [hp]
  linarith only [(le_div_iff₀ hσ).mp hdiv]

private theorem log_bound {σ M N b w : ℝ} (hσ : 0 < σ) (hM : 0 < M) (hN : 0 < N)
    (h : N ≤ Real.exp (b/σ) * M * (1 + w/σ)) :
    -σ * Real.log M - -σ * Real.log N ≤ b + w := by
  have hP := mul_pos (Real.exp_pos (b/σ)) hM
  have hi := Real.log_le_sub_one_of_pos (div_pos hN hP)
  have hc : Real.log (N / (Real.exp (b/σ) * M)) ≤ w/σ := by
    linarith only [hi, (div_le_iff₀ hP).mpr (show N ≤ (1 + w/σ) * (Real.exp (b/σ) * M) by
      rw [mul_comm]; exact h)]
  rw [Real.log_div hN.ne' hP.ne',Real.log_mul (Real.exp_pos _).ne' hM.ne',Real.log_exp] at hc
  have hh := (le_div_iff₀ hσ).mp hc
  field_simp at hh
  linarith only [hh]

/-- Deterministic one-vertex inequality for the decrease in the soft minimum.
The affine term of each branch has a common drift and a unit normal u d. -/
theorem soft_step {σ drift t : ℝ} (hσ : 0 < σ) {ℓ ℓ' : B → ℝ} {u : B → E} {v y : E}
    (hu : ∀ d, ‖u d‖ = 1) (hv : ‖v‖ = 1) (ap : Aperture σ v y)
    (h : ∀ d, ℓ d - ℓ' d ≤ ⟪u d,y⟫_ℝ - drift + t) :
    soft σ ℓ - soft σ ℓ' ≤ ⟪v,y⟫_ℝ - drift + t + ⟪blend σ ℓ u, y - ⟪v,y⟫_ℝ • v⟫_ℝ := by
  let b := ⟪v,y⟫_ℝ - drift + t
  let W := y - ⟪v,y⟫_ℝ • v
  have step (d : B) :
      Real.exp (-ℓ' d / σ) ≤ Real.exp (b/σ) *
        (Real.exp (-ℓ d / σ) * (1 + ⟪u d,W⟫_ℝ/σ)) := by
    apply le_trans _ (mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (exp_ray hσ (hu d) hv ap) (Real.exp_pos _).le)
      (Real.exp_pos _).le)
    rw [← Real.exp_add, ← Real.exp_add]
    apply Real.exp_le_exp.mpr
    rw [← add_div, ← add_div]
    apply div_le_div_of_nonneg_right _ hσ.le
    dsimp only [b]
    linarith only [h d]
  apply log_bound hσ (part_pos σ ℓ) (part_pos σ ℓ')
  apply (Finset.sum_le_sum (s := Finset.univ) (fun d _ => step d)).trans
  rw [← Finset.mul_sum, mul_assoc]
  apply le_of_eq
  congr 1
  have hp := (part_pos σ ℓ).ne'
  simp only [blend,real_inner_smul_left,sum_inner,mul_add,mul_one,Finset.sum_add_distrib,
    ← mul_div_assoc, ← Finset.sum_div, ← mul_assoc, mul_inv_cancel₀ hp, one_mul]
  rfl

end
end Finsler.SoftMin
