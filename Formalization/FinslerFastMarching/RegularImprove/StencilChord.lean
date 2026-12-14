import RegularImprove.StencilPlanar
import Mathlib.Order.CountableDenseLinearOrder

/-! # A finite supporting chord for a line slice

For a point x in a finite convex hull, either one of the vertices on
the level L = L x is at least as high as x, or a chord crossing the
level is. In the latter case a highest crossing chord is supporting.
The proof uses strict separation of two finite sets of scalar slopes.
Neither generic coordinates nor a boundary-regularity lemma is needed. -/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical
noncomputable section

variable (L G : E →ₗ[ℝ] ℝ) {S : Finset E} {x : E}

def height (x b c : E) : ℝ :=
  ((L c - L x) * G b + (L x - L b) * G c) / (L c - L b)

theorem crossing (hx : x ∈ convexHull ℝ (S:Set E))
    (ha : ∀ z ∈ S, L z = L x → G z < G x) :
    ∃ b ∈ S, ∃ c ∈ S, L b < L x ∧ L x < L c ∧ G x ≤ height L G x b c := by
  by_contra! bad
  let lo := (S.filter (fun c => L x < L c)).image (fun c => (G c-G x)/(L c-L x))
  let hi := (S.filter (fun b => L b < L x)).image (fun b => (G x-G b)/(L x-L b))
  have sep : ∀ u ∈ lo, ∀ v ∈ hi, u < v := by
    intro u hu v hv
    obtain ⟨c,hc,rfl⟩ := Finset.mem_image.mp hu
    obtain ⟨b,hb,rfl⟩ := Finset.mem_image.mp hv
    obtain ⟨hc,hc'⟩ := Finset.mem_filter.mp hc
    obtain ⟨hb,hb'⟩ := Finset.mem_filter.mp hb
    rw [div_lt_div_iff₀ (sub_pos.mpr hc') (sub_pos.mpr hb')]
    have h := (div_lt_iff₀ (sub_pos.mpr (hb'.trans hc'))).mp (bad b hb c hc hb' hc')
    linarith only [h]
  obtain ⟨m,hlo,hhi⟩ := Order.exists_between_finsets lo hi sep
  let f := G - m • L
  have ht : ∀ z ∈ S, f z < f x := by
    intro z hz
    change G z - m * L z < G x - m * L x
    rcases lt_trichotomy (L z) (L x) with hl|he|hr
    · have h := (lt_div_iff₀ (sub_pos.mpr hl)).mp
        (hhi _ (Finset.mem_image.mpr ⟨z,Finset.mem_filter.mpr ⟨hz,hl⟩,rfl⟩))
      linarith only [h]
    · rw [he]
      exact sub_lt_sub_right (ha z hz he) _
    · have h := (div_lt_iff₀ (sub_pos.mpr hr)).mp
        (hlo _ (Finset.mem_image.mpr ⟨z,Finset.mem_filter.mpr ⟨hz,hr⟩,rfl⟩))
      linarith only [h]
  exact lt_irrefl (f x) (convexHull_min (fun z hz => ht z hz) (convex_halfSpace_lt f.isLinear _) hx)

theorem highest (hx : x ∈ convexHull ℝ (S:Set E))
    (ha : ∀ z ∈ S, L z = L x → G z < G x) :
    ∃ b ∈ S, ∃ c ∈ S, L b < L x ∧ L x < L c ∧ G x ≤ height L G x b c ∧
      ∀ z ∈ S, 0 ≤ (G c - G b)*(L z - L b) - (L c - L b)*(G z - G b) := by
  obtain ⟨u,hu,v,hv,h₁,h₂,he⟩ := crossing L G hx ha
  let K := (S ×ˢ S).filter (fun a => L a.1 < L x ∧ L x < L a.2)
  have hem : (u,v) ∈ K :=
    Finset.mem_filter.mpr ⟨Finset.mem_product.mpr ⟨hu,hv⟩,h₁,h₂⟩
  obtain ⟨⟨b,c⟩,hmem,hmax⟩ := K.exists_max_image
    (fun p => height L G x p.1 p.2) ⟨_,hem⟩
  obtain ⟨hmem,hb',hc'⟩ := Finset.mem_filter.mp hmem
  obtain ⟨hb,hc⟩ := Finset.mem_product.mp hmem
  change L b < L x at hb'
  change L x < L c at hc'
  have hgt : G x ≤ height L G x b c := he.trans (hmax _ hem)
  have htop (s t : E) (hs : s ∈ S) (ht : t ∈ S) (hs' : L s < L x) (ht' : L x < L t) :
      ((L t - L x) * G s + (L x - L s) * G t) * (L c - L b) ≤
      ((L c - L x) * G b + (L x - L b) * G c) * (L t - L s) :=
    (div_le_div_iff₀ (sub_pos.mpr (hs'.trans ht')) (sub_pos.mpr (hb'.trans hc'))).mp
      (hmax (s,t) (Finset.mem_filter.mpr ⟨Finset.mem_product.mpr ⟨hs,ht⟩,hs',ht'⟩))
  refine ⟨b,hb,c,hc,hb',hc',hgt,?_⟩
  intro z hz
  rcases lt_trichotomy (L z) (L x) with hl|e|hr
  · apply nonneg_of_mul_nonneg_left _ (sub_pos.mpr hc')
    linarith only [htop _ _ hz hc hl hc']
  · have h := (le_div_iff₀ (sub_pos.mpr (hb'.trans hc'))).mp ((ha z hz e).le.trans hgt)
    rw [e]
    linarith only [h]
  · apply nonneg_of_mul_nonneg_left _ (sub_pos.mpr hb')
    linarith only [htop _ _ hb hz hb' hr]

theorem support_chord (hx : x ∈ convexHull ℝ (S:Set E)) :
    ∃ b ∈ S, ∃ c ∈ S, (∀ z ∈ S,
      0 ≤ (G c - G b)*(L z - L b) - (L c - L b)*(G z - G b)) ∧
      ∃ y ∈ convexHull ℝ ({b,c}:Set E), L y = L x ∧ G x ≤ G y := by
  by_cases ha : ∀ z ∈ S, L z = L x → G z < G x
  · obtain ⟨b,hb,c,hc,hb',hc',hge,hs⟩ := highest L G hx ha
    let r := (L c-L x)/(L c-L b)
    let s := (L x-L b)/(L c-L b)
    have hd := sub_pos.mpr (hb'.trans hc')
    refine ⟨b,hb,c,hc,hs,r • b + s • c,?_,?_,?_⟩
    · exact (convex_convexHull ℝ _) (subset_convexHull ℝ _ (by simp))
        (subset_convexHull ℝ _ (by simp)) (div_nonneg (sub_pos.mpr hc').le hd.le)
        (div_nonneg (sub_pos.mpr hb').le hd.le)
        (by unfold r s; rw [← add_div,div_eq_iff hd.ne']; ring)
    · rw [map_add,map_smul,map_smul,smul_eq_mul,smul_eq_mul]
      unfold r s
      rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff hd.ne']
      ring
    · rw [map_add,map_smul,map_smul,smul_eq_mul,smul_eq_mul]
      unfold r s
      rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div]
      exact hge
  · push_neg at ha
    obtain ⟨z,hz,hl,hg⟩ := ha
    exact ⟨z,hz,z,hz,fun _ _ => by simp,z,subset_convexHull ℝ _ (by simp),hl,hg⟩

end
end Finsler.StencilCount.Snap
