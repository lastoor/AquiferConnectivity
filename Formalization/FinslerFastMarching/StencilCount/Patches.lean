import StencilCount.Intervals

/-! # Explicit two-triangle cover of a radial trapezoid -/
namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

def patch (x y : V) (B A : ℝ) (b : Bool) : Fin 3 → V :=
  if b then ![B • x, A • x, A • y] else ![B • x, B • y, A • y]

def Hit (z : Fin 3 → V) (v : V) : Prop := ∃ p, Simplex p ∧ bary z p = v

lemma hit_three {a b c : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hs : a+b+c = 1)
    (x y z : V) : Hit ![x,y,z] (a • x + b • y + c • z) := by
  refine ⟨![a,b,c], ⟨?_,?_⟩,?_⟩
  · intro i; fin_cases i <;> simp [ha,hb,hc]
  · simpa [Fin.sum_univ_succ, add_assoc] using hs
  · simp [bary, Fin.sum_univ_succ, add_assoc]

theorem patch_hit (x y : V) {B A u v : ℝ} (hb : 0 ≤ B) (hab : B < A)
    (hu : 0 ≤ u) (hv : 0 ≤ v) (hlo : B ≤ u+v) (hhi : u+v ≤ A) :
    ∃ b, Hit (patch x y B A b) (u • x + v • y) := by
  let r := (u+v-B)/(A-B)
  have hd : 0 < A-B := sub_pos.mpr hab
  have hr : 0 ≤ r := div_nonneg (sub_nonneg.mpr hlo) hd.le
  have hr' : r ≤ 1 := by unfold r; rw [div_le_iff₀ hd]; linarith
  have he : r * (A-B) = u+v-B := div_mul_cancel₀ _ hd.ne'
  rcases le_or_gt v (r*A) with hh | hh
  · let s := v/A
    have ha := hb.trans_lt hab
    have hs : 0 ≤ s := div_nonneg hv ha.le
    have hsr : s ≤ r := (div_le_iff₀ ha).mpr hh
    have he' : s * A = v := div_mul_cancel₀ _ ha.ne'
    have hh' := hit_three (sub_nonneg.mpr hr') (sub_nonneg.mpr hsr) hs
      (by ring) (B • x) (A • x) (A • y)
    rw [smul_smul, smul_smul, smul_smul, ← add_smul,
        show (1-r)*B + (r-s)*A = u by linarith only [he,he'], he'] at hh'
    exact ⟨true, hh'⟩
  · have hb' : 0 < B := by
      by_contra! h
      have e : B = 0 := by linarith
      rw [e] at he
      linarith
    let s := u/B
    have hs : 0 ≤ s := div_nonneg hu hb'.le
    have hsr : s ≤ 1-r := (div_le_iff₀ hb').mpr (by linarith only [he,hh])
    have he' : s * B = u := div_mul_cancel₀ _ hb'.ne'
    have hh' := hit_three hs (sub_nonneg.mpr hsr) hr (by ring)
      (B • x) (B • y) (A • y)
    rw [smul_smul, smul_smul, smul_smul, add_assoc, ← add_smul,
        show (1-r-s)*B + r*A = v by linarith only [he,he'], he'] at hh'
    exact ⟨false, hh'⟩

/-- A point on the radial interval above a side parameter can be transferred
to its chord with a multiplicative loss of at most d/256. -/
lemma chord_coeff {g p : ℝ → ℝ} (hp : Slopes g p) (hg : ∀ t, 1/16 ≤ g t)
    {c h d t ρ : ℝ} (hh : 0 < h) (ht : |t-c| ≤ h)
    (hf : defect g c h ≤ d / 4096)
    (hr : 0 ≤ ρ) (hlo : 1 - 65*d/64 ≤ ρ) (hhi : ρ ≤ 1 - 257*d/256) :
    ∃ a b : ℝ, 0 ≤ a ∧ 0 ≤ b ∧
      max 0 (1 - 65*d/64) ≤ a * g (c-h) + b * g (c+h) ∧
      a * g (c-h) + b * g (c+h) ≤ 1 - d ∧
      a+b = ρ/g t ∧ a * (c-h) + b * (c+h) = ρ/g t * t := by
  let l := (c+h-t)/(2*h)
  let r := (t-c+h)/(2*h)
  obtain ⟨hl,hr'⟩ := abs_le.mp ht
  have hn : 0 ≤ l := div_nonneg (by linarith) (by positivity)
  have hn' : 0 ≤ r := div_nonneg (by linarith) (by positivity)
  have he : l+r=1 := by unfold l r; field_simp; ring
  have hm : l*(c-h) + r*(c+h) = t := by unfold l r; field_simp; ring
  have h1 : g t ≤ l * g (c-h) + r * g (c+h) := by
    linarith only [mul_le_mul_of_nonneg_left (hp.lower t (c-h)) hn,
      mul_le_mul_of_nonneg_left (hp.lower t (c+h)) hn',
      congrArg (fun a : ℝ => a * p t) hm,
      congrArg (fun a : ℝ => a * (g t - t*p t)) he]
  have ev (s : ℝ) (hs : |s-c| ≤ h) :
      g s ≤ (g c + p c * (s-c)) + d/4096 := by
    have hv := abs_le.mp hs
    linarith [defect_controls hp (c:=c) (h:=h) (t:=s) (by linarith) (by linarith)]
  have h2 : l * g (c-h) + r * g (c+h) ≤ g t + d/4096 := by
    have hv := ev (c-h) (abs_le.mpr ⟨by linarith,by linarith⟩)
    have hv' := ev (c+h) (abs_le.mpr ⟨by linarith,by linarith⟩)
    linarith only [mul_le_mul_of_nonneg_left hv hn, mul_le_mul_of_nonneg_left hv' hn',
      congrArg (fun a : ℝ => a * p c) hm, hp.lower c t,
      congrArg (fun a : ℝ => a * (g c - c*p c + d/4096)) he]
  have hgt : 0 < g t := by linarith [hg t]
  have hs : 0 ≤ ρ/g t := div_nonneg hr hgt.le
  have he' : ρ/g t * g t = ρ := div_mul_cancel₀ _ hgt.ne'
  have hd := (defect_bounds hp c h).1.trans hf
  have hs1 : ρ/g t ≤ 16 := (div_le_iff₀ hgt).mpr (by linarith [hg t])
  refine ⟨ρ/g t * l, ρ/g t * r, mul_nonneg hs hn, mul_nonneg hs hn', ?_,?_,?_,?_⟩
  · apply le_trans (max_le hr hlo)
    linarith only [mul_le_mul_of_nonneg_left h1 hs, he']
  · linarith only [mul_le_mul_of_nonneg_left h2 hs, he',
      mul_le_mul_of_nonneg_right hs1 hd, hhi]
  · rw [← mul_add, he, mul_one]
  · rw [mul_assoc, mul_assoc (ρ/g t) r, ← mul_add, hm]

end
end Finsler.StencilCount
