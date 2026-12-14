import RegularImprove.StencilHull
import Mathlib.Analysis.NormedSpace.HahnBanach.Separation

/-! # Exact finite clipping by a half-space

The intersection of a finite hull with a half-space is the hull of the old
vertices retained on its good side and crossing points on all good/bad
pairs. Duplicates and non-extreme points do not matter. The reverse
inclusion uses a one-dimensional multiplier and strict separation, avoiding
any assumption that a face is nondegenerate or that a cut is transverse.
-/

namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical
noncomputable section

def cross (l : E →ₗ[ℝ] ℝ) (x y : E) : E :=
  ((l y-1)/(l y-l x)) • x + ((1-l x)/(l y-l x)) • y

def cut (l : E →ₗ[ℝ] ℝ) (S : Finset E) : Finset E :=
  let A := S.filter (fun x => l x ≤ 1)
  let B := S.filter (fun x => ¬ l x ≤ 1)
  A ∪ (A ×ˢ B).image (fun a => cross l a.1 a.2)

theorem cut_subset {l : E →ₗ[ℝ] ℝ} {S : Finset E} {z : E} (hz : z ∈ cut l S) :
    z ∈ convexHull ℝ (S : Set E) ∧ l z ≤ 1 := by
  rcases Finset.mem_union.mp hz with hg | hr
  · obtain ⟨h,h'⟩ := Finset.mem_filter.mp hg
    exact ⟨subset_convexHull ℝ _ h, h'⟩
  · obtain ⟨⟨x,y⟩,hxy,rfl⟩ := Finset.mem_image.mp hr
    obtain ⟨hx,hy⟩ := Finset.mem_product.mp hxy
    obtain ⟨h1,h2⟩ := Finset.mem_filter.mp hx
    obtain ⟨h3,h4⟩ := Finset.mem_filter.mp hy
    replace h4 := lt_of_not_ge h4
    have hd : 0 < l y-l x := sub_pos.mpr (h2.trans_lt h4)
    refine ⟨(convex_convexHull ℝ (S:Set E)) (subset_convexHull ℝ _ h1)
      (subset_convexHull ℝ _ h3) (div_nonneg (sub_nonneg.mpr h4.le) hd.le)
      (div_nonneg (sub_nonneg.mpr h2) hd.le)
      (by rw [← add_div, div_eq_iff hd.ne']; ring), ?_⟩
    change l (cross l x y) ≤ 1
    rw [cross,map_add,map_smul,map_smul,smul_eq_mul,smul_eq_mul,
      div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_le_iff₀ hd]
    exact le_of_eq (by ring)

theorem multiplier {l f : E →ₗ[ℝ] ℝ} {S : Finset E} {u : ℝ}
    (hf : ∀ a ∈ cut l S, f a ≤ u) :
    ∃ r : ℝ, 0 ≤ r ∧ ∀ a ∈ S, f a ≤ u + r * (l a - 1) := by
  let B := S.filter (fun x => ¬ l x ≤ 1)
  by_cases hb : B.Nonempty
  · obtain ⟨y,hy,hymax⟩ := B.exists_max_image (fun p => (f p-u)/(l p-1)) hb
    have hy' : 1 < l y := lt_of_not_ge (Finset.mem_filter.mp hy).2
    have hd : 0 < l y-1 := sub_pos.mpr hy'
    let r := max 0 ((f y-u)/(l y-1))
    refine ⟨r, le_max_left _ _, ?_⟩
    intro a ha
    by_cases hs : l a ≤ 1
    · rcases le_total ((f y-u)/(l y-1)) 0 with hn | hp
      · rw [show r = 0 from max_eq_left hn,zero_mul,add_zero]
        exact hf a (Finset.mem_union.mpr (Or.inl (Finset.mem_filter.mpr ⟨ha,hs⟩)))
      · have hn := hf (cross l a y) (Finset.mem_union.mpr (Or.inr
          (Finset.mem_image.mpr ⟨(a,y),Finset.mem_product.mpr
            ⟨Finset.mem_filter.mpr ⟨ha,hs⟩,hy⟩,rfl⟩)))
        have hg : 0 < l y-l a := sub_pos.mpr (hs.trans_lt hy')
        rw [cross,map_add,map_smul,map_smul,smul_eq_mul,smul_eq_mul,div_mul_eq_mul_div,
          div_mul_eq_mul_div,← add_div, div_le_iff₀ hg] at hn
        rw [show r = (f y-u)/(l y-1) from max_eq_right hp,div_mul_eq_mul_div,
          ← sub_le_iff_le_add',le_div_iff₀ hd]
        linarith only [hn]
    · have hi : (f a-u)/(l a-1) ≤ r :=
        (hymax a (Finset.mem_filter.mpr ⟨ha,hs⟩)).trans (le_max_right _ _)
      rw [div_le_iff₀ (sub_pos.mpr (lt_of_not_ge hs))] at hi
      linarith
  · refine ⟨0, le_rfl, ?_⟩
    intro a ha
    have hs : l a ≤ 1 := by_contra fun hn => hb ⟨a,Finset.mem_filter.mpr ⟨ha,hn⟩⟩
    rw [zero_mul,add_zero]
    exact hf a (Finset.mem_union.mpr (Or.inl (Finset.mem_filter.mpr ⟨ha,hs⟩)))

theorem cut_cover {l : E →ₗ[ℝ] ℝ} {S : Finset E} {x : E}
    (hx : x ∈ convexHull ℝ (S : Set E)) (hk : l x ≤ 1) :
    x ∈ convexHull ℝ (cut l S : Set E) := by
  by_contra hn
  obtain ⟨f,u,hf,hx'⟩ := geometric_hahn_banach_closed_point
    (convex_convexHull ℝ _) ((cut l S).finite_toSet.isCompact_convexHull.isClosed) hn
  obtain ⟨r,hr,hm⟩ := multiplier (f:=f.toLinearMap) (l:=l) (S:=S) (u:=u)
    (fun a ha => (hf _ (subset_convexHull ℝ _ ha)).le)
  let g : E →ₗ[ℝ] ℝ := f.toLinearMap - r • l
  have hh : (S:Set E) ⊆ {a | g a ≤ u-r} := by
    intro a ha
    have hi := hm a ha
    change f.toLinearMap a - r * l a ≤ u-r
    linarith only [hi]
  have k := convexHull_min hh (convex_halfSpace_le g.isLinear (u-r)) hx
  change f x - r * l x ≤ u-r at k
  linarith only [k,hx',mul_le_of_le_one_right hr hk]

end
end Finsler.StencilCount.Snap
