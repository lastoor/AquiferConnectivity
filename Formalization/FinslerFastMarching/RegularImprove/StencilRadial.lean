import RegularImprove.StencilTree

/-! # Direct reflection and chord transfer on broad radial bands

Write 2Ar(s)−Br(t) as a positive combination of unnormalized directions
at s and 4s−3t. The same midpoint-defect test controls the reflection
and guarantees coverage under transfer to the chord. Keeping the radii
in the identity avoids charging 16|A−B| at each band. -/

namespace Finsler.StencilCount.Snap
open Finsler.Geometry
open scoped Classical
noncomputable section

structure Radial (d l u : ℝ) : Prop where
  pos : 0 < d
  small : d ≤ 1/3
  low : 0 ≤ l
  step : l < u
  safe : 18*u ≤ 1 ∨ (3*u ≤ 4*l ∧ 2*u-l+u*d/6 ≤ 1)

variable {G : Plane → ℝ} {g p : ℝ → ℝ} {s t c h d l u A B : ℝ}

lemma ratio_narrow (hp : Slopes g p) (hs : |s-c| ≤ h) (ht : |t-c| ≤ h)
    (hw : 2*h ≤ 1/128) (hgt : 1/16 ≤ g t) : 8 * g s ≤ 9 * g t := by
  have h1 := abs_le.mp hs
  have h2 := abs_le.mp ht
  have h3 := abs_le.mp (hp.bounded s)
  rcases le_total s t with he | he
  · linarith [hp.lower s t, mul_nonneg (sub_nonneg.mpr he)
        (show 0 ≤ p s + 1 by linarith)]
  · linarith [hp.lower s t, mul_nonneg (sub_nonneg.mpr he)
        (show 0 ≤ 1 - p s by linarith)]

theorem radial_reflection (hg : GaugeBounds G (1/16) 1) (v e : Plane)
    (hp : Slopes (fun x => G (v+x • e)) p)
    (hlo : ∀ x : ℝ, 1/16 ≤ G (v+x • e))
    (r : Radial d l u) (hs : |s-c| ≤ h) (ht : |t-c| ≤ h) (hw : 2*h ≤ 1/128)
    (hok : defect (fun x => G (v+x • e)) c h ≤ d/128)
    (ha : l ≤ A ∧ A ≤ u) (hb : l ≤ B ∧ B ≤ u) :
    G ((2:ℝ) • A • boundary v e (fun x => G (v+x • e)) s -
        B • boundary v e (fun x => G (v+x • e)) t) ≤ 1 := by
  let g := fun x : ℝ => G (v+x • e)
  have hgs : 0 < g s := by linarith only [hlo s]
  have hgt : 0 < g t := by linarith only [hlo t]
  have ha' := r.low.trans ha.1
  have hb' := r.low.trans hb.1
  change G ((2:ℝ) • A • boundary v e g s - B • boundary v e g t) ≤ _
  rcases r.safe with hsmall|⟨hrel,hsafe⟩
  · have hunit (x : ℝ) (h : 0 < g x) : G (boundary v e g x) = 1 := by
      rw [boundary,hg.hom _ (inv_pos.mpr h).le]; exact inv_mul_cancel₀ h.ne'
    have hnorm : ‖boundary v e g t‖ ≤ 16 := by linarith only [hunit t hgt,hg.lo (boundary v e g t)]
    rw [sub_eq_add_neg]
    apply (hg.sub _ _).trans
    rw [hg.hom 2 (by norm_num),hg.hom A ha',hunit s hgs]
    have hneg := hg.hi (-(B • boundary v e g t))
    rw [norm_neg,norm_smul,Real.norm_of_nonneg hb'] at hneg
    linarith only [hneg,mul_le_mul_of_nonneg_left hnorm hb',hsmall,ha.2,hb.2]
  · have hrat : 8*g s ≤ 9*g t := ratio_narrow hp hs ht hw (hlo t)
    have hcomb : g (4*s-3*t) - 4*g s + 3*g t ≤ 4 * defect g c h := defect_combo hp hs ht
    let P := 2*A/g s - 4*B/(3*g t)
    let Q := B/(3*g t)
    have hP : 0 ≤ P := by
      unfold P
      rw [sub_nonneg,div_le_div_iff₀ (by positivity) hgs]
      have hr : 3*B ≤ 4*A := by linarith only [hrel,hb.2,ha.1]
      linarith only [mul_le_mul_of_nonneg_left hrat hb',mul_le_mul_of_nonneg_right hr hgt.le]
    have hQ : 0 ≤ Q := div_nonneg hb' (by positivity)
    have hid : (2:ℝ) • A • boundary v e g s - B • boundary v e g t =
        P • (v + s • e) + Q • (v + (4*s-3*t) • e) := by
      unfold P Q boundary
      simp only [div_eq_mul_inv,mul_inv_rev]
      module
    rw [hid]
    apply (hg.sub _ _).trans
    rw [hg.hom _ hP,hg.hom _ hQ]
    change P * g s + Q * g (4*s-3*t) ≤ _
    have hid' : P * g s + Q * g (4*s-3*t) =
        2*A - B + B * ((g (4*s-3*t)-4*g s+3*g t)/(3*g t)) := by
      unfold P Q; field_simp; ring
    have he : (g (4*s-3*t)-4*g s+3*g t)/(3*g t) ≤ d/6 := by
      rw [div_le_iff₀ (by positivity)]
      linarith only [hcomb,hok,mul_le_mul_of_nonneg_left (hlo t) r.pos.le]
    rw [hid']
    linarith only [mul_le_mul_of_nonneg_left he hb',hsafe,ha.2,hb.1,
      mul_le_mul_of_nonneg_right hb.2 r.pos.le]

theorem radial_hit (v e : Plane) (hp : Slopes g p) (hg : ∀ x, 1/16 ≤ g x)
    (r : Radial d l u) (hh : 0 < h) (ht : |t-c| ≤ h)
    (hf : defect g c h ≤ d/128) {ρ : ℝ} (hr : l ≤ ρ) (hu : ρ*(1+d/8) ≤ u) :
    ∃ b, Hit (patch (boundary v e g (c-h)) (boundary v e g (c+h)) l u b)
      (ρ • boundary v e g t) := by
  let a := (c+h-t)/(2*h)
  let b := (t-c+h)/(2*h)
  obtain ⟨hl,hr'⟩ := abs_le.mp ht
  have hn : 0 ≤ a := div_nonneg (by linarith) (by positivity)
  have hn' : 0 ≤ b := div_nonneg (by linarith) (by positivity)
  have he : a+b=1 := by unfold a b; field_simp; ring
  have hm : a*(c-h) + b*(c+h) = t := by unfold a b; field_simp; ring
  have h1 : g t ≤ a * g (c-h) + b * g (c+h) := by
    linarith only [mul_le_mul_of_nonneg_left (hp.lower t (c-h)) hn,
      mul_le_mul_of_nonneg_left (hp.lower t (c+h)) hn',
      congrArg (fun x : ℝ => x * p t) hm,
      congrArg (fun x : ℝ => x * (g t - t*p t)) he]
  have ev (s : ℝ) (hs : |s-c| ≤ h) :
      g s ≤ (g c + p c * (s-c)) + d/128 := by
    have hv := abs_le.mp hs
    linarith [defect_controls hp (c:=c) (h:=h) (t:=s) (by linarith) (by linarith)]
  have h2 : a * g (c-h) + b * g (c+h) ≤ g t * (1+d/8) := by
    have hv := ev (c-h) (abs_le.mpr ⟨by linarith,by linarith⟩)
    have hv' := ev (c+h) (abs_le.mpr ⟨by linarith,by linarith⟩)
    linarith only [mul_le_mul_of_nonneg_left hv hn, mul_le_mul_of_nonneg_left hv' hn',
      congrArg (fun x : ℝ => x * p c) hm, hp.lower c t,
      congrArg (fun x : ℝ => x * (g c - c*p c + d/128)) he,
      mul_le_mul_of_nonneg_right (hg t) r.pos.le]
  have hg0 (x : ℝ) : 0 < g x := by linarith [hg x]
  have hs : 0 ≤ ρ/g t := div_nonneg (r.low.trans hr) (hg0 t).le
  have he' : ρ/g t * g t = ρ := div_mul_cancel₀ _ (hg0 t).ne'
  have hlo : l ≤ (ρ/g t * a)*g (c-h) + (ρ/g t * b)*g (c+h) := by
    linarith only [mul_le_mul_of_nonneg_left h1 hs,he',hr]
  have hhi : (ρ/g t * a)*g (c-h) + (ρ/g t * b)*g (c+h) ≤ u := by
    linarith only [mul_le_mul_of_nonneg_left h2 hs,congrArg (fun x => x*(1+d/8)) he',hu]
  obtain ⟨w,hw⟩ := patch_hit (boundary v e g (c-h)) (boundary v e g (c+h)) r.low r.step
    (mul_nonneg (mul_nonneg hs hn) (hg0 _).le) (mul_nonneg (mul_nonneg hs hn') (hg0 _).le)
    hlo hhi
  have aux (x y : ℝ) : (y * g x) • boundary v e g x = y • v + (y*x) • e := by
    rw [boundary,smul_smul,mul_assoc,mul_inv_cancel₀ (hg0 _).ne',mul_one,smul_add,smul_smul]
  rw [aux,aux,add_add_add_comm,← add_smul,← add_smul,← mul_add,he,mul_one,
    mul_assoc (ρ/g t) a,mul_assoc (ρ/g t) b,← mul_add,hm] at hw
  rw [show ρ • boundary v e g t = (ρ/g t) • v + (ρ/g t * t) • e by
    rw [boundary,smul_smul,← div_eq_mul_inv,smul_add,smul_smul]]
  exact ⟨w,hw⟩

end
end Finsler.StencilCount.Snap
