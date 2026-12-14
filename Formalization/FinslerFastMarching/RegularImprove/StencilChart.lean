import RegularImprove.StencilLayer
import RegularImprove.Normalize
import RegularImprove.StencilInset

/-! # Integer cover on a signed chart by geometric layers

The real reflection certificate is preserved as far as the snapping
step. The stretched layer normalization and rounded hull construction
are proved here without assumptions about a triangulation algorithm. -/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical InnerProductSpace
noncomputable section

variable {F : E → ℝ} {m M t : ℝ}

structure Patch (F : E → ℝ) (i : Fin 3) (b : Bool) (t : ℝ) (z : Fin 3 → E) : Prop where
  plane : ∀ j, Same i b (z j)
  reflect : ∀ j k, F ((2:ℝ) • z j - z k) ≤ 7*t/6
  high : ∃ x, Layer F (ChartSet i b) t x ∧ Hit z x

theorem patches (hg : GaugeBounds F m M) (i : Fin 3) (b : Bool) (ht : m ≤ t) :
    ∃ S : Finset (Fin 3 → E), (S.card : ℝ) ≤ 24192 * Real.sqrt (1156 * M / t) ∧
      (∀ z ∈ S, Patch F i b t z) ∧
      ∀ x, Layer F (ChartSet i b) t x → ∃ z ∈ S, Hit z x := by
  by_cases empty : ∃ x, Layer F (ChartSet i b) t x
  · obtain ⟨N,hplane⟩ := normalize_chart hg i b t ht empty
    have ht' := hg.positive.trans_le ht
    have hM := hg.upper_pos
    let d := t/(1156*M)
    have hd : 0 < d := by unfold d; positivity
    have hd' : d ≤ 1/576 := by
      unfold d
      rw [div_le_iff₀ (by positivity : 0 < 1156*M)]
      linarith only [Normalization.layer_cap hg empty.choose_spec,hM]
    have he : 1-257*N.d/256 ≤ 1-9*d/8 := by
      have h : 9*d/8 ≤ t/(1024*M) := by
        unfold d
        field_simp
        rw [div_le_div_iff₀ (by positivity) (by positivity)]
        linarith only [mul_pos ht' hM]
      linarith only [h,N.scale,hd]
    obtain ⟨S,hcard,href,hcover⟩ := compact_inset N.bounds hd hd'
    let f := fun (z : Fin 3 → Plane) (j : Fin 3) => N.c + N.L (z j)
    let keep := (S.image f).filter (fun z => ∃ x, Layer F (ChartSet i b) t x ∧ Hit z x)
    refine ⟨keep,?_,?_,?_⟩
    · have hc : (keep.card:ℝ) ≤ (S.card:ℝ) := by
        exact_mod_cast (Finset.card_filter_le _ _).trans (Finset.card_image_le (f := f) (s := S))
      apply (hc.trans hcard).trans
      apply mul_le_mul_of_nonneg_left _ (by norm_num)
      apply Real.sqrt_le_sqrt
      unfold d
      rw [one_div,inv_div]
    · intro z hz
      obtain ⟨hmem,hhigh⟩ := Finset.mem_filter.mp hz
      obtain ⟨a,ha,rfl⟩ := Finset.mem_image.mp hmem
      refine ⟨fun j => hplane (a j),?_,hhigh⟩
      intro j k
      have h' := N.outer _ (href a ha _ _ (triangle_vertex a j) (triangle_vertex a k))
      rw [map_sub,map_smul] at h'
      unfold f
      rw [show (2:ℝ) • (N.c + N.L (a j)) - (N.c + N.L (a k)) =
          N.c + ((2:ℝ) • N.L (a j) - N.L (a k)) by module]
      exact h'
    · intro x hx
      obtain ⟨y,hy,e⟩ := N.inner x hx
      obtain ⟨a,ha,hit⟩ := hcover y (hy.trans he)
      have h := map_triangle a N.c N.L hit
      rw [e] at h
      exact ⟨f a,Finset.mem_filter.mpr ⟨Finset.mem_image.mpr ⟨a,ha,rfl⟩, x,hx,h⟩,h⟩
  · exact ⟨∅, by simp, fun z h => by simp at h,
      fun x hx => (empty ⟨x,hx⟩).elim⟩

theorem bound_union {I : Type*} [Fintype I] (U : I → Finset Record) {r : ℝ}
    (hc : ∀ a, ((U a).card:ℝ) ≤ r) :
    ((Finset.univ.biUnion U).card:ℝ) ≤ Fintype.card I * r := by
  have h : ((Finset.univ.biUnion U).card:ℝ) ≤ ∑ a, ((U a).card:ℝ) := by
    rw [← Nat.cast_sum]
    exact_mod_cast Finset.card_biUnion_le
  apply h.trans
  exact (Finset.sum_le_sum (fun a _ => hc a)).trans (by
    rw [Finset.sum_const,Finset.card_univ,nsmul_eq_mul])

theorem snapped_section (hg : GaugeBounds F m M) (i : Fin 3) (b : Bool) (ht : m ≤ t) :
    ∃ T : Finset Record, (T.card : ℝ) ≤ (21 * 24192) * Real.sqrt (1156 * M / t) ∧
      (∀ f ∈ T, Good F m M f) ∧
      ∀ x, Layer F (ChartSet i b) t x → ∃ f ∈ T, Hit (proj f) x := by
  obtain ⟨S,hcard,hpatch,hcover⟩ := patches hg i b ht
  have h (a : S) :
      ∃ U : Finset Record, U.card ≤ 21 ∧ (∀ f ∈ U, Good F m M f) ∧
        ∀ x, Hit a.val x → ChartSet i b x → ∃ f ∈ U, Hit (proj f) x := by
    obtain ⟨hz,href,w,hw,hit⟩ := hpatch a.val a.property
    exact round_triangle hg ht (Normalization.layer_cap hg hw) hz href w hit hw.2.1
  choose U hc hs hx using h
  refine ⟨Finset.univ.biUnion U,?_,?_,?_⟩
  · have hc' : ∀ a, ((U a).card:ℝ) ≤ (21:ℝ) := by
      intro a
      exact_mod_cast hc a
    apply (bound_union U hc').trans
    rw [Fintype.card_coe]
    linarith only [hcard]
  · intro f hf
    obtain ⟨a,_,ha⟩ := Finset.mem_biUnion.mp hf
    exact hs a f ha
  · intro x hxl
    obtain ⟨z,hz,hit⟩ := hcover x hxl
    let a : S := ⟨z,hz⟩
    obtain ⟨f,hf,he⟩ := hx a x hit hxl.1
    exact ⟨f,Finset.mem_biUnion.mpr ⟨a,Finset.mem_univ _,hf⟩,he⟩

theorem extent (hg : GaugeBounds F m M) {i : Fin 3} {b : Bool} (x : E)
    (h : ChartSet i b x) : m ≤ F x ∧ F x ≤ 2*M := by
  obtain ⟨s,t,hs,ht,rfl⟩ := h
  have h1 : 1 ≤ ‖chart i b s t‖ := by
    have hu := real_inner_le_norm (normal i b) (chart i b s t)
    rwa [normal_chart,normal_unit,one_mul] at hu
  have h2 : ‖chart i b s t‖ ≤ 2 :=
    (chart_norm hs ht).trans (by apply Real.sqrt_le_iff.mpr; norm_num)
  exact ⟨(le_mul_of_one_le_right hg.positive.le h1).trans (hg.lo _),
    (hg.hi _).trans (by rw [mul_comm (2:ℝ)]; exact mul_le_mul_of_nonneg_left h2 hg.upper_pos.le)⟩

theorem snapped_chart (hg : GaugeBounds F m M) (i : Fin 3) (b : Bool) :
    ∃ S : Finset Record,
      (S.card : ℝ) ≤ (21 * 24192 * 34 * 18) * Real.sqrt (M/m) ∧
      (∀ f ∈ S, Good F m M f) ∧
      ∀ x, ChartSet i b x → ∃ f ∈ S, Hit (proj f) x := by
  have hm := hg.positive
  have hM := hg.upper_pos
  let t := fun j : ℕ => m * (9/8:ℝ)^j
  have hq : (1:ℝ) < 9/8 := by norm_num
  have ht (j : ℕ) : m ≤ t j := le_mul_of_one_le_right hm.le (one_le_pow₀ hq.le)
  choose S hc hs hx using fun j => snapped_section hg i b (ht j)
  obtain ⟨J,hJ⟩ := pow_unbounded_of_one_lt (2*M/m) hq
  refine ⟨(Finset.range J).biUnion S,?_,?_,?_⟩
  · have hcard : (((Finset.range J).biUnion S).card:ℝ) ≤
        ∑ j ∈ Finset.range J, ((S j).card:ℝ) := by
      rw [← Nat.cast_sum]
      exact_mod_cast Finset.card_biUnion_le
    apply hcard.trans
    apply (Finset.sum_le_sum (s:=Finset.range J) (fun j _ => hc j)).trans
    rw [← Finset.mul_sum]
    have hratio (j : ℕ) (_ : j < J) :
        1156 * M / t j ≤ 1156 * (M/m) * ((17/18)^2)^j := by
      rw [show 1156 * M / t j = 1156 * (M/m) * (8/9)^j by
        unfold t; rw [← div_div,mul_div_assoc,div_eq_mul_inv _ ((9/8:ℝ)^j), ← inv_pow, inv_div]]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num)
        (by norm_num : (8/9:ℝ) ≤ (17/18)^2) j) (by positivity)
    have hb := geometric_sqrt_sum (by positivity : 0 ≤ 1156 * (M/m))
      (by norm_num : (0:ℝ) ≤ 17/18) (by norm_num) J _ hratio
    rw [Real.sqrt_mul (by norm_num : (0:ℝ) ≤ 1156),
      show Real.sqrt 1156 = 34 by
        rw [show (1156:ℝ) = 34^2 by norm_num, Real.sqrt_sq (by norm_num)],
      le_div_iff₀ (by norm_num : (0:ℝ) < 1-17/18)] at hb
    linarith only [hb]
  · intro z hz
    obtain ⟨j,_,h⟩ := Finset.mem_biUnion.mp hz
    exact hs j z h
  · intro x h
    obtain ⟨hl,hu⟩ := extent hg x h
    obtain ⟨j,h₁,h₂⟩ := exists_nat_pow_near ((one_le_div hm).mpr hl) hq
    have hj : j < J := by
      by_contra! hb
      have hz := pow_le_pow_right₀ hq.le hb
      linarith only [hJ,hz,h₁,div_le_div_of_nonneg_right hu hm.le]
    rw [le_div_iff₀ hm] at h₁
    rw [div_lt_iff₀ hm,pow_succ] at h₂
    have mem : Layer F (ChartSet i b) (t j) x := by
      unfold Layer t
      exact ⟨h, by linarith, by linarith⟩
    obtain ⟨z,hz,hit⟩ := hx j x mem
    exact ⟨z,Finset.mem_biUnion.mpr ⟨j,Finset.mem_range.mpr hj,hz⟩,hit⟩

end
end Finsler.StencilCount.Snap
