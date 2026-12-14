import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Module.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel
import Mathlib.Tactic.NormNum

/-! # Strict causality of a barycentric Finsler update

No differentiability or choice of subgradient is needed.  Instead of a supporting
functional at the renormalized action, add the reflected vector, apply the
triangle inequality, and use positive homogeneity on its ray.
-/
namespace Finsler.Geometry
noncomputable section

variable {I V : Type*} [Fintype I] [AddCommGroup V] [Module ℝ V]

def Simplex (p : I → ℝ) : Prop := (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1

def bary (z : I → V) (p : I → ℝ) : V := ∑ i, p i • z i

def action (F : V → ℝ) (h : ℝ) (z : I → V) (s d p : I → ℝ) : ℝ :=
  h * F (bary (fun j => s j • z j) p) + ∑ j, p j * d j

def ChartMargin (F : V → ℝ) (z : I → V) (γ : ℝ) : Prop :=
  ∀ q, Simplex q → ∀ i, γ ≤ 2 * F (bary z q) - F ((2 : ℝ) • bary z q - z i)

lemma Simplex.le_one {p : I → ℝ} (hp : Simplex p) (i : I) : p i ≤ 1 := by
  rw [← hp.2]
  exact Finset.single_le_sum (f := p) (fun j _ => hp.1 j) (Finset.mem_univ i)

lemma simplex_normalize {r : I → ℝ} {R : ℝ} (hR : 0 < R)
    (hr : ∀ j, 0 ≤ r j) (ht : ∑ j, r j = R) :
    Simplex (fun j => R⁻¹ * r j) := by
  exact ⟨fun j => mul_nonneg (inv_pos.mpr hR).le (hr j), by
    rw [← Finset.mul_sum, ht, inv_mul_cancel₀ hR.ne']⟩

lemma bary_scale (z : I → V) (p : I → ℝ) (t : ℝ) :
    bary z (fun j => t * p j) = t • bary z p := by
  unfold bary
  simp only [Finset.smul_sum, mul_smul]

lemma bary_reweight (z : I → V) (s p : I → ℝ) :
    bary (fun j => s j • z j) p = bary z (fun j => p j * s j) := by
  simp only [bary, mul_smul]

lemma action_scale {F : V → ℝ} (hhom : ∀ (t : ℝ), 0 ≤ t → ∀ x, F (t • x) = t * F x)
    (h : ℝ) (z : I → V) (s d p : I → ℝ) (t : ℝ) (ht : 0 ≤ t) :
    action F h z s d (fun j => t * p j) = t * action F h z s d p := by
  unfold action
  rw [bary_scale, hhom t ht, mul_add, Finset.mul_sum]
  simp only [mul_assoc]
  ring

/-- Normalize the *weighted* ray combination, not the original barycentric
weights. This is the point needed for primitive integer representatives. -/
lemma ray_chart {s p : I → ℝ} (z : I → V) (hs : ∀ j, 1 ≤ s j)
    (hp : ∀ j, 0 ≤ p j) (hpsum : 0 < ∑ j, p j) :
    ∃ (q : I → ℝ) (R : ℝ), Simplex q ∧ ∑ j, p j ≤ R ∧
      bary (fun j => s j • z j) p = R • bary z q := by
  let R := ∑ j, p j * s j
  have hle : ∑ j, p j ≤ R := Finset.sum_le_sum fun j _ => le_mul_of_one_le_right (hp j) (hs j)
  have hR := lt_of_lt_of_le hpsum hle
  refine ⟨fun j => R⁻¹ * (p j * s j), R, ?_, hle, ?_⟩
  · exact simplex_normalize (r := fun j => p j * s j) hR
      (fun j => mul_nonneg (hp j) (le_trans zero_le_one (hs j))) rfl
  · rw [bary_reweight, bary_scale z (fun j => p j * s j), smul_smul,
        mul_inv_cancel₀ hR.ne', one_smul]

/-- Subgradient-free reflection argument: add t(2a-y) to Ra+ty. -/
lemma reflected_step {F : V → ℝ}
    (hsub : ∀ x y, F (x + y) ≤ F x + F y)
    (hhom : ∀ (t : ℝ), 0 ≤ t → ∀ x, F (t • x) = t * F x)
    {a y : V} {γ R t : ℝ}
    (hR : 0 ≤ R) (ht : 0 ≤ t) (hγ : γ ≤ 2 * F a - F ((2 : ℝ) • a - y)) :
    F (R • a) + t * γ ≤ F (R • a + t • y) := by
  have e : R • a + t • y + t • ((2 : ℝ) • a - y) = (R + t * 2) • a := by
    rw [smul_sub, smul_smul, add_smul]
    abel
  have b := hsub (R • a + t • y) (t • ((2 : ℝ) • a - y))
  rw [e, hhom _ (add_nonneg hR (mul_nonneg ht (by norm_num))), hhom t ht] at b
  rw [hhom R hR]
  linarith only [b, mul_le_mul_of_nonneg_left hγ ht]

/-- A minimizer over *any accepted subface* is strictly causal whenever
the chart certificate is positive.  The inequality includes the actual
integer representative's scale. This covers zero weights, edges and
singletons, and is independent of smoothness. -/
theorem activeGap {F : V → ℝ} {h : ℝ} {z : I → V} {s d p : I → ℝ} {γ : ℝ}
    (hsub : ∀ x y, F (x + y) ≤ F x + F y)
    (hhom : ∀ (t : ℝ), 0 ≤ t → ∀ x, F (t • x) = t * F x)
    (hh : 0 < h) (hs : ∀ j, 1 ≤ s j) (hγ : ChartMargin F z γ)
    (hp : Simplex p)
    (hmin : ∀ q, Simplex q → (∀ j, p j = 0 → q j = 0) →
      action F h z s d p ≤ action F h z s d q)
    (i : I) (hi : 0 < p i) :
    d i + h * s i * γ ≤ action F h z s d p := by
  classical
  let t := p i / 2
  have ht : 0 < t := half_pos hi
  have ht' : 0 < 1 - t := by
    dsimp [t]
    linarith only [hp.le_one i]
  let r : I → ℝ := fun j => p j - if j = i then t else 0
  have hr : ∀ j, 0 ≤ r j := by
    intro j
    by_cases e : j = i
    · subst j
      simp only [r, if_true, t]
      linarith only [hi]
    · simpa [r, e] using hp.1 j
  have hr_sum : ∑ j, r j = 1 - t := by
    simp [r, Finset.sum_sub_distrib, hp.2]
  have hnorm := simplex_normalize ht' hr hr_sum
  have hmin' := hmin _ hnorm (by
    intro j hj
    have e : j ≠ i := by
      rintro rfl
      exact hi.ne' hj
    simp [r, e, hj])
  rw [action_scale hhom _ _ _ _ r _ (inv_pos.mpr ht').le] at hmin'
  have hminr := mul_le_mul_of_nonneg_left hmin' ht'.le
  rw [← mul_assoc, mul_inv_cancel₀ ht'.ne', one_mul] at hminr
  obtain ⟨q, R, hq, hR, hscale⟩ :=
    ray_chart z hs hr (by rw [hr_sum]; exact ht')
  have hR' : 0 ≤ R := le_trans (by rw [hr_sum]; exact ht'.le) hR
  have hstep := reflected_step hsub hhom hR'
    (mul_nonneg ht.le (le_trans zero_le_one (hs i))) (hγ q hq i)
  rw [← hscale] at hstep
  have hvec : bary (fun j => s j • z j) r + (t * s i) • z i =
      bary (fun j => s j • z j) p := by
    simp only [bary, r, sub_smul, Finset.sum_sub_distrib, ite_smul, zero_smul,
      Finset.sum_ite_eq', Finset.mem_univ, if_true, mul_smul]
    exact sub_add_cancel _ _
  rw [hvec] at hstep
  have hdist : ∑ j, r j * d j = ∑ j, p j * d j - t * d i := by
    simp [r, sub_mul, Finset.sum_sub_distrib, ite_mul]
  have hsplit : action F h z s d r + t * (d i + h * s i * γ) ≤ action F h z s d p := by
    unfold action
    rw [hdist]
    linarith only [mul_le_mul_of_nonneg_left hstep hh.le]
  apply le_of_mul_le_mul_left _ ht
  linarith only [hminr, hsplit]

/-- Uniform form used to place tentative labels into exact buckets. -/
theorem bucketGap {F : V → ℝ} {h : ℝ} {z : I → V} {s d p : I → ℝ} {γ : ℝ}
    (hsub : ∀ x y, F (x + y) ≤ F x + F y)
    (hhom : ∀ (t : ℝ), 0 ≤ t → ∀ x, F (t • x) = t * F x)
    (hh : 0 < h) (hs : ∀ j, 1 ≤ s j) (hg : 0 ≤ γ) (hγ : ChartMargin F z γ)
    (hp : Simplex p)
    (hmin : ∀ q, Simplex q → (∀ j, p j = 0 → q j = 0) →
      action F h z s d p ≤ action F h z s d q)
    (i : I) (hi : 0 < p i) :
    d i + h * γ ≤ action F h z s d p := by
  apply le_trans _ (activeGap hsub hhom hh hs hγ hp hmin i hi)
  exact add_le_add_left (mul_le_mul_of_nonneg_right
    (le_mul_of_one_le_right hh.le (hs i)) hg) _

end
end Finsler.Geometry
