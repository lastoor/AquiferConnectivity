import ConicImprove.BoundaryKernel

/-!
# Global inequality for every integrable conic control

The transverse displacement and total excess time satisfy the same
quadratic inequality as at a single longitudinal position. Integrating
scalar support inequalities avoids taking derivatives at grazing and
covers the critical limit without dividing by the wind gap.
-/

noncomputable section
namespace ConicImprove.Boundary.Aligned
open MeasureTheory

variable {strict : Bool} {c s g m : ℝ} {d : Y}

private theorem quadratic (hm : 0 ≤ m) (hs : 0 < s) (hsl : 0 ≤ s-c*g)
    (h : ∀ p : ℝ, 0 ≤ p → 2*p*m ≤ g + p^2*(2*s - c*g)) :
    m^2 ≤ g * (2*s - c*g) := by
  have hp : 0 < 2*s - c*g := by linarith only [hs,hsl]
  let p := m / (2*s - c*g)
  have hq : p*(2*s-c*g) = m := div_mul_cancel₀ _ hp.ne'
  have hl : p*m ≤ g := by
    linarith only [h p (div_nonneg hm hp.le),congrArg (fun z => p*z) hq]
  calc
    m^2 = p*m*(2*s-c*g) := by
      rw [mul_right_comm p m, hq, sq]
    _ ≤ _ := mul_le_mul_of_nonneg_right hl hp.le

private theorem from_support (hc : 0 ≤ c) (hs : 0 < s) (hg : 0 ≤ g)
    (hsla : Test strict (s-c*g))
    (h : ∀ p : ℝ, 0 ≤ p → 2*p*‖d‖ ≤ g + p^2*(2*s - c*g)) :
    Test strict (rad c s d) ∧ extra c s d ≤ g := by
  have hq := quadratic (norm_nonneg _) hs hsla.1 h
  have hd : (s - c*g)^2 ≤ rad c s d := by
    unfold rad
    linarith only [mul_le_mul_of_nonneg_left hq hc]
  have hr : 0 ≤ rad c s d := (sq_nonneg _).trans hd
  have ht := (Real.le_sqrt hsla.1 hr).mpr hd
  refine ⟨⟨hr,fun he => (sq_pos_of_pos (hsla.2 he)).trans_le hd⟩,?_⟩
  rw [extra,div_le_iff₀ (add_pos_of_pos_of_nonneg hs (Real.sqrt_nonneg _))]
  exact hq.trans (mul_le_mul_of_nonneg_left (by linarith only [ht]) hg)

variable {μ : Measure ℝ} {a : ℝ → ℝ} {v : ℝ → Y}

theorem integral_pos {f : ℝ → ℝ} (hm : 0 < μ Set.univ)
    (hi : Integrable f μ) (hp : ∀ᵐ t ∂μ, 0 < f t) : 0 < ∫ t, f t ∂μ := by
  have hn : 0 ≤ᵐ[μ] f := hp.mono (fun _ h => h.le)
  rw [integral_pos_iff_support_of_nonneg_ae hn hi]
  have he : μ (Function.support f) = μ Set.univ := by
    apply measure_eq_measure_of_null_diff (Set.subset_univ _)
    apply measure_mono_null _ (ae_iff.mp hp)
    intro t ht h
    exact ht.2 h.ne'
  exact he.symm ▸ hm

/-- An exact bound, not a regularization or a grid estimate. The
discriminant is strictly positive when the controls are strict a.e. -/
theorem average (hc : 0 ≤ c) (hm : 0 < μ Set.univ)
    (hi : Integrable a μ) (ha : ∀ᵐ t ∂μ, 0 < a t)
    (hv : Integrable v μ)
    (he : Integrable (fun t => extra c (a t) (v t)) μ)
    (hr : ∀ᵐ t ∂μ, Test strict (rad c (a t) (v t))) :
    Test strict (rad c (∫ t, a t ∂μ) (∫ t, v t ∂μ)) ∧
      extra c (∫ t, a t ∂μ) (∫ t, v t ∂μ) ≤ ∫ t, extra c (a t) (v t) ∂μ := by
  have hs := integral_pos hm hi ha
  let f := fun t => extra c (a t) (v t)
  have hf : Integrable f μ := he
  have hgp : 0 ≤ ∫ t, f t ∂μ :=
    integral_nonneg_of_ae (ha.mono (fun t h => extra_nonneg c h (v t)))
  have hsl : Test strict ((∫ t, a t ∂μ) - c * (∫ t, f t ∂μ)) := by
    rw [← integral_const_mul,← integral_sub hi (hf.const_mul c)]
    constructor
    · apply integral_nonneg_of_ae
      filter_upwards [ha,hr] with t ha' hr'
      exact (extra_slack ha' hr'.1).symm ▸ Real.sqrt_nonneg _
    · intro ht
      apply integral_pos hm (hi.sub (hf.const_mul c))
      filter_upwards [ha,hr] with t ha' hr'
      change 0 < a t - c * extra c (a t) (v t)
      exact (extra_slack ha' hr'.1).symm ▸ Real.sqrt_pos.mpr (hr'.2 ht)
  apply from_support hc hs hgp hsl
  intro p hp
  have hu : Integrable (fun t => 2*a t - c*f t) μ := (hi.const_mul 2).sub (hf.const_mul c)
  have hi' := integral_mono_ae (hv.norm.const_mul (2*p)) (hf.add (hu.const_mul (p^2)))
      (show (fun t => 2*p*‖v t‖) ≤ᵐ[μ] fun t => f t + p^2*(2*a t - c*f t) from by
        filter_upwards [ha,hr] with t ha' hr'
        exact support ha' hr'.1 p)
  simp only [Pi.add_apply] at hi'
  rw [integral_add hf (hu.const_mul (p^2)),integral_const_mul,integral_const_mul,
    integral_sub (hi.const_mul 2) (hf.const_mul c),integral_const_mul, integral_const_mul] at hi'
  exact (mul_le_mul_of_nonneg_left (norm_integral_le_integral_norm v)
    (by positivity : 0 ≤ 2 * p)).trans hi'

end ConicImprove.Boundary.Aligned
