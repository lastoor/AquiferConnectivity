import RegularImprove.StencilRecord
import RegularImprove.StencilSparse
import RegularImprove.StencilFan

/-! # Coverage after simultaneous lattice rounding

For each clipped vertex we keep all three corners of a containing
lattice triangle, not merely the nearest lattice point.  Thus no
triangle-inradius or minimum-angle bound is required to preserve
coverage. Overlap is permitted. -/

namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical
noncomputable section

variable {i : Fin 3} {b : Bool} {N : ℕ}

/-- Bound the 2D (not 3D) diagonal of the unit lattice cell. -/
theorem chart_distance {x y x' y' r : ℝ} (hr : 0 ≤ r)
    (hx : |x-x'| ≤ r) (hy : |y-y'| ≤ r) :
    ‖chart i b x y - chart i b x' y'‖ ≤ 3 * r / 2 := by
  let v := chart i b x y - chart i b x' y'
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity : 0 ≤ 3*r/2)).mp
  change ‖v‖ ^ 2 ≤ _
  rw [PiLp.norm_sq_eq_of_L2]
  have e : (∑ k, ‖v k‖ ^ 2) = (∑ k, ‖v (Equiv.swap 0 i k)‖^2) :=
    (Equiv.sum_comp (Equiv.swap 0 i) (fun k => ‖v k‖ ^ 2)).symm
  rw [e,Fin.sum_univ_three]
  simp only [v,PiLp.sub_apply,chart_apply,Matrix.cons_val_zero,Matrix.cons_val_one,
    Matrix.cons_val_fin_one,Matrix.cons_val_succ, Real.norm_eq_abs,sq_abs]
  have h₁ := (sq_le_sq₀ (abs_nonneg _) hr).mpr hx
  have h₂ := (sq_le_sq₀ (abs_nonneg _) hr).mpr hy
  rw [sq_abs] at h₁ h₂
  norm_num
  change (x-x')^2 + (y-y')^2 ≤ (3*r/2)^2
  nlinarith only [h₁,h₂,sq_nonneg r]

def shadow (a : Corner) (i : Fin 3) (b : Bool) (N : ℕ) (x : E) : Prop :=
  Same i b (coordOf a) ∧ a.N = N ∧ ‖x-coordOf a‖ ≤ 3 * (N:ℝ)⁻¹ / 2

theorem round_vertex (hN : 0 < N) {x : E} (hx : ChartSet i b x) :
    ∃ f : Record, (∀ j, shadow (f j) i b N x) ∧ Hit (proj f) x := by
  obtain ⟨s,t,hs,ht,rfl⟩ := hx
  obtain ⟨l,u,hu,rfl⟩ := coord_covers hN hs
  obtain ⟨k,v,hv,rfl⟩ := coord_covers hN ht
  obtain ⟨up,p,hp,he⟩ := two_triangles i b l k hu hv
  let f : Record := fun j => ⟨N,hN,(i,b,l,k,up),j⟩
  refine ⟨f,?_,p,hp,he⟩
  intro j
  obtain ⟨hu',hv'⟩ := corner_unit up j
  exact ⟨⟨_,_,rfl⟩,rfl,chart_distance (by positivity) (coord_dist hN _ hu hu')
    (coord_dist hN _ hv hv')⟩

theorem all_corners {A : Finset E} (f : A → Record) :
    ((Finset.univ : Finset (A × Fin 3)).image (fun p => f p.1 p.2)).card ≤
      A.card * 3 := by
  apply Finset.card_image_le.trans
  rw [Finset.card_univ,Fintype.card_prod,Fintype.card_coe,Fintype.card_fin]

/-- Project to the signed plane, keep at most one triangle per projected
point, then lift each vertex back to an actual lattice corner in B. -/
theorem shadow_cover {B : Finset Corner} (hs : ∀ y ∈ B, Same i b (coordOf y)) :
    ∃ T : Finset Record, T.card ≤ B.card ∧ (∀ f ∈ T, ∀ j, f j ∈ B) ∧
      ∀ x ∈ convexHull ℝ (coordOf '' (B:Set Corner)), ∃ f ∈ T, Hit (proj f) x := by
  let S := B.image coordOf
  have hn : ∀ z ∈ S, (Axes.standard i).n z = sign b := by
    intro z hz
    obtain ⟨c,hc,rfl⟩ := Finset.mem_image.mp hz
    exact Axes.standard_normal (hs c hc)
  rw [← Finset.coe_image]
  by_cases h : S.Nonempty
  · obtain ⟨a,ha⟩ := h
    obtain ⟨f,hf,hcov⟩ := (Axes.standard i).fan hn ha
    choose g hg he using fun s j => Finset.mem_image.mp (hf s j)
    refine ⟨Finset.univ.image g,?_,?_,?_⟩
    · apply Finset.card_image_le.trans
      rw [Finset.card_univ,Fintype.card_coe]
      exact Finset.card_image_le
    · intro q hq
      obtain ⟨z,_,rfl⟩ := Finset.mem_image.mp hq
      exact hg z
    · intro x hx
      obtain ⟨s,hit⟩ := hcov x hx
      exact ⟨g s,Finset.mem_image.mpr ⟨s,Finset.mem_univ _,rfl⟩,
        by rw [show proj (g s) = f s from funext (he s)]; exact hit⟩
  · have he : B.image coordOf = ∅ := Finset.not_nonempty_iff_eq_empty.mp h
    exact ⟨∅,by simp [he]⟩

theorem round_hull (hN : 0 < N) {z : Fin 3 → E}
    (A : Finset E) (smallA : A.card ≤ 7)
    (heq : ∀ x, x ∈ convexHull ℝ (A:Set E) ↔ Hit z x ∧ ChartSet i b x) :
    ∃ T : Finset Record, T.card ≤ 21 ∧
      (∀ f ∈ T, ∀ j, ∃ x, Hit z x ∧ shadow (f j) i b N x) ∧
      (∀ x, Hit z x → ChartSet i b x → ∃ f ∈ T, Hit (proj f) x) := by
  have ha (x : A) : Hit z x.val ∧ ChartSet i b x.val :=
    (heq x.val).mp (subset_convexHull ℝ _ x.property)
  choose f hf hh using fun x : A => round_vertex hN (ha x).2
  let B := (Finset.univ : Finset (A × Fin 3)).image (fun p => f p.1 p.2)
  have small : B.card ≤ 21 := (all_corners f).trans
    (Nat.mul_le_mul_right 3 smallA)
  have hb : ∀ y ∈ B, ∃ x, Hit z x ∧ shadow y i b N x := by
    intro y hy
    obtain ⟨⟨a,j⟩,_,rfl⟩ := Finset.mem_image.mp hy
    exact ⟨a.val,(ha a).1,hf a j⟩
  have stay : ∀ y ∈ B, Same i b (coordOf y) := by
    intro a ha'
    obtain ⟨y,_,hy⟩ := hb a ha'
    exact hy.1
  obtain ⟨T,ht,ht',hcover⟩ := shadow_cover stay
  refine ⟨T,ht.trans small,fun g hg j => hb _ (ht' g hg j),?_⟩
  intro x hx hx'
  have hs : (A:Set E) ⊆ convexHull ℝ (coordOf '' (B : Set Corner)) := by
    intro y hy
    let a : A := ⟨y,hy⟩
    have hmap : Set.range (proj (f a)) ⊆ coordOf '' (B:Set Corner) := by
      rintro _ ⟨j,rfl⟩
      exact ⟨f a j,Finset.mem_image.mpr ⟨(a,j),Finset.mem_univ _,rfl⟩,rfl⟩
    exact convexHull_mono hmap (hit_mem (hh a))
  have hxc := convexHull_min hs (convex_convexHull ℝ _)
    ((heq x).mpr ⟨hx,hx'⟩)
  exact hcover x hxc

theorem round_cut (hN : 0 < N) {z : Fin 3 → E} (hz : ∀ j, Same i b (z j)) :
    ∃ T : Finset Record, T.card ≤ 21 ∧
      (∀ f ∈ T, ∀ j, ∃ x, Hit z x ∧ shadow (f j) i b N x) ∧
      (∀ x, Hit z x → ChartSet i b x → ∃ f ∈ T, Hit (proj f) x) := by
  obtain ⟨A,hc,he⟩ := sparse_clip hz
  exact round_hull hN A hc he

end
end Finsler.StencilCount.Snap
