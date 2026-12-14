import StencilCount.Patches

/-! # Complete coverage of one radial band by small admissible triangles -/
namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section
open scoped Classical
variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

def sideTriangle (u e : V) (g : ℝ → ℝ) (d c h : ℝ) (b : Bool) : Fin 3 → V :=
  patch (boundary u e g (c-h)) (boundary u e g (c+h))
    (max 0 (1 - 65*d/64)) (1-d) b

lemma side_vertex (u e : V) (g : ℝ → ℝ) {d c h : ℝ}
    (hd : 0 < d) (hd1 : d < 1) (hh : 0 < h) (b : Bool) (i : Fin 3) :
    ∃ s A, |s-c| ≤ h ∧ 0 ≤ A ∧ 1-65*d/64 ≤ A ∧ A ≤ 1-d ∧
      sideTriangle u e g d c h b i = A • boundary u e g s := by
  let B := max 0 (1-65*d/64)
  have lb : 0 ≤ B := le_max_left _ _
  have lb' : 1-65*d/64 ≤ B := le_max_right _ _
  have ub : B ≤ 1-d := max_le (by linarith) (by linarith)
  have lc : 0 ≤ 1-d := by linarith
  have lc' : 1-65*d/64 ≤ 1-d := by linarith
  have hl : |(c-h)-c| ≤ h := abs_le.mpr ⟨by linarith, by linarith⟩
  have hr : |(c+h)-c| ≤ h := abs_le.mpr ⟨by linarith, by linarith⟩
  cases b <;> fin_cases i
  · exact ⟨c-h,B,hl,lb,lb',ub,rfl⟩
  · exact ⟨c+h,B,hr,lb,lb',ub,rfl⟩
  · exact ⟨c+h,1-d,hr,lc,lc',le_rfl,rfl⟩
  · exact ⟨c-h,B,hl,lb,lb',ub,rfl⟩
  · exact ⟨c-h,1-d,hl,lc,lc',le_rfl,rfl⟩
  · exact ⟨c+h,1-d,hr,lc,lc',le_rfl,rfl⟩

lemma side_hit (u e : V) {g p : ℝ → ℝ} (hp : Slopes g p) (hg : ∀ t, 1/16 ≤ g t)
    {c h d t ρ : ℝ} (hd : 0 < d) (hd1 : d < 1)
    (hh : 0 < h) (ht : |t-c| ≤ h)
    (hf : defect g c h ≤ d / 4096)
    (hr : 0 ≤ ρ) (hlo : 1 - 65*d/64 ≤ ρ) (hhi : ρ ≤ 1 - 257*d/256) :
    ∃ b, Hit (sideTriangle u e g d c h b) (ρ • boundary u e g t) := by
  obtain ⟨a,b,ha,hb,h1,h2,h3,h4⟩ := chord_coeff hp hg hh ht hf hr hlo hhi
  have hg0 (s : ℝ) : 0 < g s := by linarith [hg s]
  obtain ⟨w,hw⟩ := patch_hit (boundary u e g (c-h)) (boundary u e g (c+h))
    (le_max_left _ _) (max_lt (by linarith) (by linarith))
    (mul_nonneg ha (hg0 _).le) (mul_nonneg hb (hg0 _).le) h1 h2
  have aux (s a : ℝ) : (a * g s) • boundary u e g s =
      a • u + (a*s) • e := by
    rw [boundary, smul_smul, mul_assoc, mul_inv_cancel₀ (hg0 _).ne',
      mul_one, smul_add, smul_smul]
  rw [aux,aux,add_add_add_comm,← add_smul,← add_smul,h3,h4] at hw
  rw [show ρ • boundary u e g t = (ρ/g t) • u + (ρ/g t * t) • e by
    rw [boundary, smul_smul, ← div_eq_mul_inv, smul_add, smul_smul]]
  exact ⟨w,hw⟩

def GoodTriangle (G : V → ℝ) (z : Fin 3 → V) : Prop :=
  ∀ i j, G ((2:ℝ) • z i - z j) ≤ 1

theorem band_cover {G : V → ℝ} (hg : GaugeBounds G (1/16) 1)
    (u e : V) (he : ‖e‖ ≤ 1) (hf : ∀ t : ℝ, 1 ≤ ‖u + t • e‖)
    {d : ℝ} (hd : 0 < d) (hd1 : d < 1) :
    ∃ S : Finset (Fin 3 → V), (S.card : ℝ) ≤ 602172 * Real.sqrt (1/d) ∧
      (∀ z ∈ S, GoodTriangle G z) ∧
      ∀ t ρ : ℝ, |t| ≤ 1 → 0 ≤ ρ → 1-65*d/64 ≤ ρ → ρ ≤ 1-257*d/256 →
        ∃ z ∈ S, Hit z (ρ • boundary u e (fun a => G (u+a • e)) t) := by
  let g := fun t : ℝ => G (u + t • e)
  have hlo (t : ℝ) : 1/16 ≤ g t :=
    le_trans (le_mul_of_one_le_right (by norm_num : (0:ℝ) ≤ 1/16) (hf t)) (hg.lo _)
  have hg0 (t : ℝ) : 0 < g t := by linarith [hlo t]
  have hunit (t : ℝ) : G (boundary u e g t) = 1 := by
    rw [boundary, hg.hom _ (inv_pos.mpr (hg0 t)).le]
    exact inv_mul_cancel₀ (hg0 t).ne'
  obtain ⟨p,hp⟩ := gauge_slopes hg u e he
  obtain ⟨J,hJ⟩ := pow_unbounded_of_one_lt (12544/(d/32)) (by norm_num : 1 < (2:ℝ))
  let S := intervals g (d/32) J
  let tri := fun (a : (ℕ × ℕ) × Bool) =>
    sideTriangle u e g d (center (width a.1.1) a.1.2) (width a.1.1) a.2
  have hw (j : ℕ) : 0 < width j := by unfold width; positivity
  have hds : 0 < d/32 := by positivity
  have hdl : d/32 ≤ 1 := by linarith
  refine ⟨(S ×ˢ Finset.univ).image tri, ?_, ?_, ?_⟩
  · have hsize : (((S ×ˢ Finset.univ).image tri).card:ℝ) ≤ (S.card:ℝ) * 2 := by
      exact_mod_cast (show ((S ×ˢ Finset.univ).image tri).card ≤ S.card * 2 by
        apply Finset.card_image_le.trans
        simp [Finset.card_product])
    have hs : (S.card:ℝ) ≤ 50181 * Real.sqrt (1/(d/32)) := interval_size hp hds hdl J
    have hu : Real.sqrt (1/(d/32)) ≤ 6 * Real.sqrt (1/d) := by
      apply Real.sqrt_le_iff.mpr
      refine ⟨by positivity,?_⟩
      rw [mul_pow,Real.sq_sqrt (by positivity : (0:ℝ) ≤ 1/d)]
      field_simp
      norm_num
      exact div_le_div_of_nonneg_right (by norm_num) hd.le
    linarith only [hsize,hs,hu]
  · intro z hz i j
    obtain ⟨⟨a,b⟩,hm,rfl⟩ := Finset.mem_image.mp hz
    have ha : a ∈ S := (Finset.mem_product.mp hm).1
    obtain ⟨ht,hf'⟩ := (Finset.mem_filter.mp ha).2
    obtain ⟨s,A,hs,ha0,ha1,ha2,eq1⟩ :=
      side_vertex u e g (c:=center (width a.1) a.2) hd hd1 (hw a.1) b i
    obtain ⟨t,B,ht',hb0,hb1,hb2,eq2⟩ :=
      side_vertex u e g (c:=center (width a.1) a.2) hd hd1 (hw a.1) b j
    change G ((2:ℝ) • sideTriangle u e g d _ _ b i - sideTriangle u e g d _ _ b j) ≤ _
    rw [eq1,eq2]
    exact sector_reflection hg hd ha0 ha2 (abs_le.mpr ⟨by linarith, by linarith⟩)
      (hunit t) (angular_reflection hg u e he hf hd hs ht' ht
        (hf'.trans (by linarith : d/32/128 ≤ d/128)))
  · intro t ρ ht hr hlo' hhi
    obtain ⟨a,ha,hit⟩ := interval_coverage hp hds hdl hJ ht
    have htest := (Finset.mem_filter.mp ha).2.2
    obtain ⟨b,hb⟩ := side_hit u e hp hlo hd hd1 (hw a.1) hit
      (htest.trans (by linarith : d/32/128 ≤ d/4096)) hr hlo' hhi
    exact ⟨tri (a,b), Finset.mem_image.mpr ⟨(a,b),
      Finset.mem_product.mpr ⟨ha,Finset.mem_univ _⟩,rfl⟩, hb⟩

end
end Finsler.StencilCount
