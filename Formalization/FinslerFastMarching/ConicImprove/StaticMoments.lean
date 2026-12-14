import ConicImprove.StaticBarrier
import Completion.Radial

/-!
# Radial increments with unequal primitive ray lengths

Let zⱼ be three jumps with mean w. Each comparison jump uⱼ is along
w, has length ≤ R and their weighted mean length is ‖w‖. The errors
zⱼ−uⱼ are centered and have variance at most t ‖w‖. The interior of
the proof keeps the sign of the angular deficit; this is needed to
remove R from the leading logarithm for uniform, reduced lattice fans.
-/

namespace Finsler.Completion.Ellipsoid.Barrier
open scoped InnerProductSpace
noncomputable section

private theorem double_square (v w : E) : ‖v+w‖^2 ≤ 2*(‖v‖^2 + ‖w‖^2) := by
  have h := sq_nonneg ‖v-w‖
  rw [norm_sub_sq_real] at h
  rw [norm_add_sq_real]
  linarith only [h]

private theorem second (z u : E) {R : ℝ} (hu : ‖u‖ ≤ R) :
    ‖z‖^2 ≤ 2 * (‖z-u‖^2 + R*‖u‖) := by
  have h := double_square (z-u) u
  rw [sub_add_cancel] at h
  linarith only [h,mul_le_mul_of_nonneg_right hu (norm_nonneg u)]

private theorem rough {x n : E} (hx : x = ‖x‖ • n) (z : E) :
    ‖x‖ * (‖x+z‖-‖x‖) ≤ ‖x‖ * ⟪n,z⟫_ℝ + (1/2:ℝ)*‖z‖^2 := by
  have h := sq_nonneg (‖x+z‖-‖x‖)
  have he : ⟪x,z⟫_ℝ = ‖x‖ * ⟪n,z⟫_ℝ := by
    rw [← real_inner_smul_left,← hx]
  have he' := norm_add_sq_real x z
  rw [he] at he'
  linarith only [h,he']

private theorem refined {x n : E} (hn : ‖n‖ = 1) (hx : x = ‖x‖ • n)
    (z u : E) {R : ℝ} (hu : ‖u‖ ≤ R) :
    ‖x‖ * (‖x+z‖-‖x‖) ≤ ‖x‖ * ⟪n,z⟫_ℝ + ‖z-u‖^2 + 2*R*(‖u‖-⟪n,u⟫_ℝ) := by
  have hn' : ⟪n,x⟫_ℝ = ‖x‖ := by
    conv_lhs => rw [hx,real_inner_smul_right,real_inner_self_eq_norm_sq,hn,one_pow,mul_one]
  have hpos := real_inner_le_norm n (x+z)
  rw [inner_add_right,hn',hn,one_mul] at hpos
  have hstep : 2*‖x‖*(‖x+z‖-‖x‖-⟪n,z⟫_ℝ) ≤ ‖z-‖u‖ • n‖^2 := by
    have he : ⟪x,z⟫_ℝ = ‖x‖ * ⟪n,z⟫_ℝ := by rw [← real_inner_smul_left,← hx]
    have he' := norm_add_sq_real x z
    rw [he] at he'
    rw [norm_sub_sq_real,norm_smul,Real.norm_of_nonneg (norm_nonneg _),hn,
      real_inner_smul_right,real_inner_comm n z]
    linarith only [he',sq_nonneg (‖x+z‖ - (‖x‖+‖u‖)),
      mul_le_mul_of_nonneg_left hpos (norm_nonneg u)]
  have hb := double_square (z-u) (u-‖u‖ • n)
  rw [sub_add_sub_cancel] at hb
  have hd : ‖u-‖u‖ • n‖^2 ≤ 2*R*(‖u‖-⟪n,u⟫_ℝ) := by
    have h := real_inner_le_norm n u
    rw [hn,one_mul] at h
    rw [norm_sub_sq_real,norm_smul,Real.norm_of_nonneg (norm_nonneg _),hn,
      real_inner_smul_right,real_inner_comm n u]
    linarith only [mul_le_mul_of_nonneg_right hu (sub_nonneg.mpr h)]
  linarith only [hstep,hb,hd]

private def mean (p a : Fin 3 → ℝ) := ∑ j, p j * a j

private theorem mean_le {p f g : Fin 3 → ℝ} (hp : ∀ j, 0 ≤ p j) (h : ∀ j, f j ≤ g j) :
    mean p f ≤ mean p g :=
  Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (h j) (hp j))

private theorem mean_add (p f g : Fin 3 → ℝ) :
    mean p (fun j => f j + g j) = mean p f + mean p g := by
  simp only [mean,mul_add,Finset.sum_add_distrib]

private theorem mean_sub (p f g : Fin 3 → ℝ) :
    mean p (fun j => f j - g j) = mean p f - mean p g := by
  simp only [mean,mul_sub,Finset.sum_sub_distrib]

private theorem mean_mul (p f : Fin 3 → ℝ) (c : ℝ) :
    mean p (fun j => c * f j) = c * mean p f := by
  simp only [mean,Finset.mul_sum,mul_left_comm c]

private theorem mean_const {p : Fin 3 → ℝ} (hp : ∑ j, p j = 1) (c : ℝ) :
    mean p (fun _ => c) = c := by
  rw [mean,← Finset.sum_mul,hp,one_mul]

private theorem mean_dot {p : Fin 3 → ℝ} {z : Fin 3 → E} {w : E}
    (h : ∑ j, p j • z j = w) (n : E) : mean p (fun j => ⟪n,z j⟫_ℝ) = ⟪n,w⟫_ℝ := by
  simp only [mean,← real_inner_smul_right,← inner_sum,h]

/-- The radial comparison inequality in reference coordinates. No uniform
primitive denominator or independence assumption on the weights is used. -/
theorem radial_step {R t : ℝ} (hR : 0 < R) (ht : 0 ≤ t)
    {p : Fin 3 → ℝ} (hp : ∀ j, 0 ≤ p j) (hsum : ∑ j, p j = 1)
    {z u : Fin 3 → E} {w : E} (hz : ∑ j, p j • z j = w)
    (hu : ∑ j, p j • u j = w) (hlen : ∑ j, p j * ‖u j‖ = ‖w‖)
    (hcap : ∀ j, ‖u j‖ ≤ R) (he : (∑ j, p j * ‖z j-u j‖^2) ≤ t * ‖w‖) (x : E) :
    (∑ j, p j * profile R t ‖x+z j‖) - profile R t ‖x‖ ≤ ‖w‖ := by
  obtain ⟨n,hn,hx⟩ := Radial.radial x
  change mean p (fun j => ‖u j‖) = ‖w‖ at hlen
  change mean p (fun j => ‖z j-u j‖^2) ≤ _ at he
  have hd := real_inner_le_norm n w
  rw [hn,one_mul] at hd
  have hm : mean p (fun j => ‖z j‖^2) ≤ 2*(R+t)*‖w‖ := by
    have h := mean_le hp (fun j => second (z j) (u j) (hcap j))
    rw [mean_mul,mean_add,mean_mul,hlen] at h
    linarith only [h,he]
  have hrad : ‖x‖*(mean p (fun j => ‖x+z j‖) - ‖x‖) ≤
      (‖x‖ + allowance R t ‖x‖)*‖w‖ := by
    unfold allowance
    split
    next =>
      have h := mean_le hp (fun j => rough hx (z j))
      rw [mean_mul,mean_sub,mean_const hsum,mean_add,mean_mul,mean_dot hz,mean_mul] at h
      linarith only [h,hm,mul_le_mul_of_nonneg_left hd (norm_nonneg x)]
    next hr =>
      have h := mean_le hp (fun j => refined hn hx (z j) (u j) (hcap j))
      rw [mean_mul,mean_sub,mean_const hsum,mean_add,mean_add,mean_mul,mean_dot hz,mean_mul,
        mean_sub,hlen,mean_dot hu] at h
      linarith only [h,he,mul_nonneg (sub_nonneg.mpr (le_of_not_ge hr)) (sub_nonneg.mpr hd)]
  have hstep := mean_le hp (fun j => increment hR ht (norm_nonneg x)
    (norm_nonneg (x+z j)) (m:=‖z j‖^2) (by
      have h := abs_norm_sub_norm_le (x+z j) x
      rw [add_sub_cancel_left] at h
      exact sq_le_sq.mpr (h.trans (le_abs_self _))))
  rw [mean_mul,mean_sub,mean_const hsum,mean_add,mean_mul,mean_mul,mean_sub,
    mean_const hsum,mean_mul] at hstep
  have hb := width_pos hR ht
  apply (mul_le_mul_iff_of_pos_left (pow_pos (add_pos_of_nonneg_of_pos (norm_nonneg x) hb) 2)).mp
  apply hstep.trans
  refine (add_le_add (mul_le_mul_of_nonneg_left hrad (coeff_nn hR ht (norm_nonneg x)))
    (mul_le_mul_of_nonneg_left hm (div_nonneg (weight_nn ht (norm_nonneg _)) hb.le))).trans ?_
  rw [← mul_assoc,← mul_assoc,← add_mul]
  exact mul_le_mul_of_nonneg_right (budget hR ht (norm_nonneg x)) (norm_nonneg w)

end
end Finsler.Completion.Ellipsoid.Barrier
