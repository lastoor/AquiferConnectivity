import RegularImprove.StencilCut

/-! # Four cuts on a signed cube face

A real chart triangle may have vertices beyond the unit square.  We
clip it **before** rounding. StencilSparse reduces the exact intersection
to seven points, requiring at most 21 nearby lattice corners. -/

namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical
noncomputable section

theorem hull_hit {z : Fin 3 → E} {x : E} (hx : x ∈ convexHull ℝ (Set.range z)) :
    Hit z x := by
  obtain ⟨I,fi,y,w,hs,_,hn,ht,he⟩ := eq_pos_convex_span_of_mem_convexHull hx
  have h (i : I) := hs (Set.mem_range_self (f:=y) i)
  choose f hf using h
  obtain ⟨p,hp,hb⟩ := redistribute f z (p:=w) ⟨fun j => (hn j).le,ht⟩
  rw [show z ∘ f = y from funext hf] at hb
  exact ⟨p,hp,hb.trans he⟩

theorem cut_hull (l : E →ₗ[ℝ] ℝ) (S : Finset E) (x : E) :
    x ∈ convexHull ℝ (cut l S : Set E) ↔ x ∈ convexHull ℝ (S : Set E) ∧ l x ≤ 1 := by
  refine ⟨fun h => ⟨?_,?_⟩,fun h => cut_cover h.1 h.2⟩
  · exact convexHull_min (fun a ha => (cut_subset ha).1) (convex_convexHull ℝ (S:Set E)) h
  · exact convexHull_min (fun a ha => (cut_subset ha).2) (convex_halfSpace_le l.isLinear 1) h

def component (i j : Fin 3) : E →ₗ[ℝ] ℝ where
  toFun x := x (Equiv.swap 0 i j)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def slab (l : E →ₗ[ℝ] ℝ) (S : Finset E) := cut (-l) (cut l S)

theorem slab_hull (l : E →ₗ[ℝ] ℝ) (S : Finset E) (x : E) :
    x ∈ convexHull ℝ (slab l S : Set E) ↔ x ∈ convexHull ℝ (S : Set E) ∧ |l x| ≤ 1 := by
  rw [slab,cut_hull,cut_hull,LinearMap.neg_apply,abs_le]
  constructor
  · rintro ⟨⟨h,k⟩,e⟩
    exact ⟨h,by linarith,k⟩
  · rintro ⟨h,g,k⟩
    exact ⟨⟨h,k⟩,by linarith⟩

def clipped (i : Fin 3) (z : Fin 3 → E) : Finset E :=
  slab (component i 2) (slab (component i 1) (Finset.univ.image z))

theorem clipped_hull {i : Fin 3} {b : Bool} {z : Fin 3 → E}
    (hz : ∀ j, Same i b (z j)) (x : E) :
    x ∈ convexHull ℝ (clipped i z : Set E) ↔ Hit z x ∧ ChartSet i b x := by
  rw [clipped,slab_hull,slab_hull,Finset.coe_image,Finset.coe_univ,Set.image_univ]
  constructor
  · rintro ⟨⟨h,hx⟩,hy⟩
    have hs : Same i b x := by
      obtain ⟨p,hp,rfl⟩ := hull_hit h
      exact same_bary hp hz
    refine ⟨hull_hit h,component i 1 x,component i 2 x,hx,hy,?_⟩
    exact chart_project hs
  · rintro ⟨h,u,v,hu,hv,rfl⟩
    refine ⟨⟨hit_mem h,?_⟩,?_⟩
    · change |chart i b u v (Equiv.swap 0 i 1)| ≤ 1
      rw [chart_apply]; exact hu
    · change |chart i b u v (Equiv.swap 0 i 2)| ≤ 1
      rw [chart_apply]; exact hv

end
end Finsler.StencilCount.Snap
