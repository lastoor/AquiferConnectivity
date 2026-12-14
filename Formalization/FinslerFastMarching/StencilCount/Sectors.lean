import StencilCount.Angular
import Mathlib.Tactic.Module

/-!
# Inset sectors and a clipping-free layer certificate

Only a covering, not an embedded conforming fan, is needed for the value
scheme. A sublevel triangle meeting the narrower layer [t,9t/8] has a
uniform margin on the **whole** triangle if its reflected set is in the
7t/6 sublevel. This avoids assuming any preservation of margins on
uncontrolled portions of an overlapping triangle.
-/
namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section
variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Support-line error is bounded on all of 7I, not just at the two ends. -/
lemma defect_controls {g p : ℝ → ℝ} (hp : Slopes g p) {c h t : ℝ}
    (hl : c - 7*h ≤ t) (hr : t ≤ c + 7*h) :
    g t - (g c + p c * (t-c)) ≤ defect g c h := by
  unfold defect
  rcases le_total (p c) (p t) with hs | hs
  · linarith only [hp.lower t (c+7*h), hp.lower c (c-7*h),
      mul_nonneg (sub_nonneg.mpr hs) (sub_nonneg.mpr hr)]
  · linarith only [hp.lower t (c-7*h), hp.lower c (c+7*h),
      mul_nonneg (sub_nonneg.mpr hs) (sub_nonneg.mpr hl)]

lemma defect_combo {g p : ℝ → ℝ} (hp : Slopes g p) {s t c h : ℝ}
    (hs : |s-c| ≤ h) (ht : |t-c| ≤ h) :
    g (4*s-3*t) - 4*g s + 3*g t ≤ 4 * defect g c h := by
  obtain ⟨hl,hr⟩ := abs_le.mp hs
  obtain ⟨hl',hr'⟩ := abs_le.mp ht
  have h1 := defect_controls hp (c:=c) (h:=h) (t:=4*s-3*t) (by linarith) (by linarith)
  have h2 := defect_controls hp (c:=c) (h:=h) (t:=t) (by linarith) (by linarith)
  linarith only [h1, h2, hp.lower c s]

lemma ratio {g p : ℝ → ℝ} (hp : Slopes g p) {s t c h : ℝ}
    (hs : |s-c| ≤ h) (ht : |t-c| ≤ h) (hw : 2*h ≤ 1/32)
    (hgt : 1/16 ≤ g t) : 2 * g s ≤ 3 * g t := by
  have h1 := abs_le.mp hs
  have h2 := abs_le.mp ht
  have h3 := abs_le.mp (hp.bounded s)
  rcases le_total s t with h | h
  · linarith [hp.lower s t, mul_nonneg (sub_nonneg.mpr h)
        (show 0 ≤ p s + 1 by linarith)]
  · linarith [hp.lower s t, mul_nonneg (sub_nonneg.mpr h)
        (show 0 ≤ 1 - p s by linarith)]

def boundary (u e : V) (g : ℝ → ℝ) (t : ℝ) := (g t)⁻¹ • (u + t • e)

/-- Single-interval reflection estimate, with the constants of the
constructive R=16 normalization. -/
theorem angular_reflection {G : V → ℝ} (hg : GaugeBounds G (1/16) 1)
    (u e : V) (he : ‖e‖ ≤ 1) (hf : ∀ t : ℝ, 1 ≤ ‖u + t • e‖)
    {s t c h d : ℝ} (hd : 0 < d)
    (hs : |s-c| ≤ h) (ht : |t-c| ≤ h) (hw : 2*h ≤ 1/32)
    (hok : defect (fun a => G (u + a • e)) c h ≤ d/128) :
    G ((2:ℝ) • boundary u e (fun a => G (u + a • e)) s -
        boundary u e (fun a => G (u + a • e)) t) ≤ 1 + d/6 := by
  let g := fun a : ℝ => G (u + a • e)
  have hlo (a : ℝ) : 1/16 ≤ g a := by
    exact le_trans (le_mul_of_one_le_right (by norm_num : (0:ℝ) ≤ 1/16) (hf a)) (hg.lo _)
  obtain ⟨p,hp⟩ := gauge_slopes hg u e he
  have hrat : 2 * g s ≤ 3 * g t := ratio hp hs ht hw (hlo t)
  have hcomb : g (4*s-3*t) - 4*g s + 3*g t ≤ 4 * defect g c h := defect_combo hp hs ht
  have hgs : 0 < g s := by linarith only [hlo s]
  have hgt : 0 < g t := by linarith only [hlo t]
  let A := 2/g s - 4/(3*g t)
  let B := 1/(3*g t)
  have hA : 0 ≤ A := by
    unfold A
    rw [sub_nonneg, div_le_div_iff₀ (by positivity) hgs]
    linarith
  have hB : 0 ≤ B := by unfold B; positivity
  have hident :
      (2:ℝ) • boundary u e g s - boundary u e g t =
      A • (u + s • e) + B • (u + (4*s - 3*t) • e) := by
    unfold A B boundary
    simp only [div_eq_mul_inv, mul_inv_rev]
    module
  change G ((2:ℝ) • boundary u e g s - boundary u e g t) ≤ _
  rw [hident]
  apply (hg.sub _ _).trans
  rw [hg.hom _ hA, hg.hom _ hB]
  change A * g s + B * g (4 * s - 3 * t) ≤ _
  have e1 : A * g s + B * g (4 * s - 3 * t) =
      1 + (g (4*s-3*t) - 4*g s + 3*g t) / (3*g t) := by
    unfold A B
    field_simp
    ring
  rw [e1, add_le_add_iff_left, div_le_iff₀ (by positivity)]
  change defect g c h ≤ d/128 at hok
  linarith only [hcomb,hok,mul_le_mul_of_nonneg_left (hlo t) hd.le]

/-- Moving endpoints through the narrow radial band preserves 2T−T inside
the normalized body. This is a vertex-pair estimate; the lemma below
extends it to all points by sublinearity. -/
theorem sector_reflection {G : V → ℝ} (hg : GaugeBounds G (1/16) 1)
    {x y : V} {A B d : ℝ} (hd : 0 < d)
    (ha : 0 ≤ A) (ha1 : A ≤ 1 - d) (hab : |A-B| ≤ d/64)
    (hy : G y = 1) (href : G ((2:ℝ) • x - y) ≤ 1 + d/6) :
    G ((2:ℝ) • A • x - B • y) ≤ 1 := by
  have hv : ‖y‖ ≤ 16 := by linarith only [hy, hg.lo y]
  have hi : (2:ℝ) • A • x - B • y = A • ((2:ℝ) • x - y) + (A-B) • y := by
    module
  rw [hi]
  apply (hg.sub _ _).trans
  rw [hg.hom A ha]
  have hdiff := hg.hi ((A-B) • y)
  rw [norm_smul, Real.norm_eq_abs, one_mul] at hdiff
  have hsmall := mul_le_mul hab hv (norm_nonneg _) (by positivity)
  linarith only [hd, sq_nonneg d, hdiff, hsmall,
    mul_le_mul_of_nonneg_left href ha, mul_le_mul_of_nonneg_right ha1
      (show 0 ≤ 1 + d/6 by linarith)]

variable {I : Type*} [Fintype I]

/-- It suffices to test the ordered vertex pairs, for any finite simplex. -/
theorem vertex_to_patch {G : V → ℝ} {m M t : ℝ} (hg : GaugeBounds G m M)
    {z : I → V} (h : ∀ i j, G ((2:ℝ) • z i - z j) ≤ t)
    {p q : I → ℝ} (hp : Simplex p) (hq : Simplex q) :
    G ((2:ℝ) • bary z p - bary z q) ≤ t := by
  have v (i : I) : G ((2:ℝ) • z i - bary z q) ≤ t := by
    rw [← bary_const (x := (2:ℝ) • z i) hq, bary_sub]
    apply (hg.weighted _ _ hq.1).trans
    calc
      _ ≤ ∑ j, q j * t := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left
        (h i j) (hq.1 j)
      _ = t := by rw [← Finset.sum_mul, hq.2, one_mul]
  have hs : (2:ℝ) • bary z p = bary (fun i => (2:ℝ) • z i) p := by
    unfold bary
    rw [Finset.smul_sum]
    exact Finset.sum_congr rfl (fun i _ => smul_comm _ _ _)
  rw [hs, ← bary_const hp (bary z q), bary_sub]
  apply (hg.weighted _ _ hp.1).trans
  calc
    _ ≤ ∑ i, p i * t := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
      (v i) (hp.1 i)
    _ = t := by rw [← Finset.sum_mul, hp.2, one_mul]

/-- A clipping-free alternative for overlapping angular faces. If the
reflected patch stays in {F ≤ 7t/6} and even one point has F ≥ t,
the entire triangle has a quantitative chart margin. -/
theorem retained_margin {F : V → ℝ} {m M t : ℝ} (hg : GaugeBounds F m M)
    {z : I → V} (href : ∀ i j, F ((2:ℝ) • z i - z j) ≤ 7*t/6)
    {p : I → ℝ} (hp : Simplex p) (hh : t ≤ F (bary z p)) :
    ChartMargin F z (t/2) := by
  classical
  intro q hq i
  have h1 := vertex_to_patch hg href hp hq
  have h2 := hg.sub ((2:ℝ) • bary z p - bary z q) (bary z q)
  rw [sub_add_cancel, hg.hom _ (by norm_num : (0:ℝ) ≤ 2)] at h2
  let r := fun j : I => if j = i then (1:ℝ) else 0
  have hr : Simplex r := by
    constructor
    · intro j; unfold r; split <;> norm_num
    · simp [r]
  have h3 := vertex_to_patch hg href hq hr
  have hri : bary z r = z i := by simp [bary, r, ite_smul]
  rw [hri] at h3
  linarith only [h1,h2,h3,hh]

end
end Finsler.StencilCount
