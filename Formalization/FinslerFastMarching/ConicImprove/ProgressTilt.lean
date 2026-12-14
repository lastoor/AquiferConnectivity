import ConicImprove.ProgressNet

/-!
# Squared tilt accuracy from a node-independent hemisphere list

For unit hemisphere points U,V, ‖V−U‖²/2 = −⟨U,V−U⟩. Therefore the
quadratic comparison term can be absorbed into the *linear* tilt.
The tilted minimum on the whole sphere is in the upper hemisphere.
An O(1/k)-net there costs O(1/k²) in the tilted objective. No support
minimization or bisection is run at a grid node.
-/
noncomputable section
namespace Conic.Progress.CapList
open Finsler.RegularError Saddle
open scoped InnerProductSpace

theorem norm_dot (u v : E) (hu : ‖u‖=1) (hv : ‖v‖=1) :
    ‖v-u‖^2 = -2*⟪u,v-u⟫_ℝ := by
  rw [norm_sub_sq_real,inner_sub_right,real_inner_self_eq_norm_sq,hu,hv,real_inner_comm u v]
  ring

theorem upper {k : ℕ} (hk : 0 < k) (p : E) (hp : p 2 < 0) (u : E) (hu : ‖u‖=1) :
    ∃ q : Lift.Index k, ⟪p,hemi (action k q)-u⟫_ℝ ≤ ‖p‖/2 * (16*(1/(k:ℝ))^2) := by
  have hn : 0 < ‖p‖ := norm_pos_iff.mpr (by intro h; simp [h] at hp)
  let v := - (‖p‖⁻¹ • p)
  have hv : ‖v‖=1 := by
    unfold v
    rw [norm_neg,norm_smul_of_nonneg (inv_pos.mpr hn).le,inv_mul_cancel₀ hn.ne']
  have hz : 0 ≤ v 2 := neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos
    (inv_pos.mpr hn).le hp.le)
  obtain ⟨q,hq⟩ := cover hk v hv hz
  let z := hemi (action k q)
  have he : p = (-‖p‖) • v := by
    unfold v
    rw [neg_smul,smul_neg,neg_neg,smul_inv_smul₀ hn.ne']
  have h₁ : ⟪p,z-v⟫_ℝ = ‖p‖/2 * ‖z-v‖^2 := by
    conv_lhs => lhs; rw [he]
    rw [real_inner_smul_left,norm_dot _ _ hv (hemi_norm _)]
    ring
  have h₂ : ⟪p,v-u⟫_ℝ ≤ 0 := by
    have hr := norm_dot v u hv hu
    rw [he,real_inner_smul_left,← neg_sub u v,inner_neg_right]
    have h : ⟪v,u-v⟫_ℝ ≤ 0 := by linarith only [hr,sq_nonneg ‖u-v‖]
    exact mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hn.le) (neg_nonneg.mpr h)
  refine ⟨q,?_⟩
  change ⟪p,z-u⟫_ℝ ≤ _
  rw [show z-u = z-v+(v-u) by abel,inner_add_right,h₁]
  exact (add_le_of_nonpos_right h₂).trans (mul_le_mul_of_nonneg_left hq (by positivity))

theorem dot2 (u v : Y) : ⟪u,v⟫_ℝ = u 0*v 0 + u 1*v 1 := by
  simp only [PiLp.inner_apply,Fin.sum_univ_two,RCLike.inner_apply',conj_trivial]

def weight (p : Y) (c : ℝ) : E := !₂[p 0,p 1,-c]

theorem weight_norm (p : Y) {c : ℝ} (hc : 0 ≤ c) : ‖weight p c‖ ≤ ‖p‖+c := by
  apply (sq_le_sq₀ (norm_nonneg _) (add_nonneg (norm_nonneg _) hc)).mp
  rw [norm3]
  change (p 0)^2 + (p 1)^2 + (-c)^2 ≤ _
  linarith only [norm2 p,mul_nonneg (norm_nonneg p) hc]

theorem dot_weight (p : Y) (c : ℝ) (a b : A) :
    ⟪weight p c,hemi b-hemi a⟫_ℝ = -c*(cap b.val-cap a.val)+⟪p,b.val-a.val⟫_ℝ := by
  rw [dot3,dot2]
  change p 0*(b.val 0-a.val 0)+p 1*(b.val 1-a.val 1)+ -c*(cap b.val-cap a.val)=
    -c*(cap b.val-cap a.val)+(p 0*(b.val 0-a.val 0)+p 1*(b.val 1-a.val 1))
  ring

theorem hemi_gap (a b : A) : ‖b.val-a.val‖ ≤ ‖hemi b-hemi a‖ := by
  have h := flat_le (hemi b-hemi a)
  rw [flat_sub] at h
  have he (v : A) : flat (hemi v) = v.val := by ext i; fin_cases i <;> rfl
  rw [he,he] at h
  exact h

/-- For any fixed slope budget B choose k ≥ 4√((B+1)/η). -/
theorem tilt {k : ℕ} (hk : 0 < k) (a : A) {B c η : ℝ} (hc : 0 < c) (hc' : c ≤ 2)
    (p : Y) (hp : ‖p‖ ≤ B) (acc : 16*(B+1)*(1/(k:ℝ))^2 ≤ η) :
    ∃ q : Lift.Index k, let b := action k q;
      -c*(cap b.val-cap a.val) + ⟪p,b.val-a.val⟫_ℝ + B/2*‖b.val-a.val‖^2 ≤ η := by
  have hB := (norm_nonneg _).trans hp
  let P := weight p c - B • hemi a
  have hP : P 2 < 0 := by
    change -c-B*cap a.val < 0
    linarith only [hc,mul_nonneg hB (show 0 ≤ cap a.val from Real.sqrt_nonneg _)]
  have hb : ‖P‖ ≤ 2*(B+1) := by
    apply (norm_sub_le _ _).trans
    rw [norm_smul_of_nonneg hB,hemi_norm]
    linarith only [hp,hc',weight_norm p hc.le]
  obtain ⟨q,hq⟩ := upper hk P hP (hemi a) (hemi_norm a)
  let b := action k q
  have h₁ : ⟪P,hemi b-hemi a⟫_ℝ ≤ η := by
    apply hq.trans
    linarith only [acc,mul_le_mul_of_nonneg_right hb (sq_nonneg (1/(k:ℝ)))]
  unfold P at h₁
  rw [inner_sub_left,real_inner_smul_left,dot_weight] at h₁
  have h₂ := (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mpr (hemi_gap a b)
  rw [norm_dot _ _ (hemi_norm a) (hemi_norm b)] at h₂
  refine ⟨q,?_⟩
  change -c*(cap b.val-cap a.val)+⟪p,b.val-a.val⟫_ℝ + B/2*‖b.val-a.val‖^2 ≤ η
  linarith only [h₁,mul_le_mul_of_nonneg_left h₂ hB]

end Conic.Progress.CapList
