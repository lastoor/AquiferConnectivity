import RegularImprove.StencilPlanar

/-! # Sparse clipping, including degenerate triangles

Each effective half-space cut loses at least one old vertex. All new
vertices on the cutting line can be replaced by just their two extremes.
The intersection of a triangle and a square therefore needs at most
seven vertices, regardless of the order of cuts. -/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical
noncomputable section

namespace Axes
variable (A : Axes) {S : Finset E} {d : ℝ}

theorem line_compress (hn : ∀ x ∈ S, A.n x = d) (hu : ∀ x ∈ S, A.u x = 1) :
    ∃ R : Finset E, R ⊆ S ∧ R.card ≤ 2 ∧ (S : Set E) ⊆ convexHull ℝ (R : Set E) := by
  by_cases h : S.Nonempty
  · obtain ⟨p,hp,q,hq,h⟩ := A.vertical_endpoints hn hu h
    refine ⟨{p,q},by intro z hz; simp at hz; rcases hz with rfl|rfl <;> assumption,(Finset.card_insert_le _ _).trans (by simp),?_⟩
    intro x hx
    obtain ⟨t,ht,h1,he⟩ := h x hx
    rw [← he]
    apply convex_convexHull ℝ _
    · exact subset_convexHull ℝ _ (by simp)
    · exact subset_convexHull ℝ _ (by simp)
    · exact sub_nonneg.mpr h1
    · exact ht
    · ring
  · rw [Finset.not_nonempty_iff_eq_empty.mp h]
    exact ⟨∅,by simp⟩

lemma at_line {z : E} (hz : z ∈ cut A.u S)
    (h : z ∉ S.filter (fun x => A.u x ≤ 1)) : A.u z = 1 := by
  obtain ⟨⟨x,y⟩,hxy,rfl⟩ := Finset.mem_image.mp ((Finset.mem_union.mp hz).resolve_left h)
  obtain ⟨hx,hy⟩ := Finset.mem_product.mp hxy
  have h1 := (Finset.mem_filter.mp hx).2
  have h2 : 1 < A.u y := lt_of_not_ge (Finset.mem_filter.mp hy).2
  have hd : 0 < A.u y - A.u x := sub_pos.mpr (h1.trans_lt h2)
  change A.u (cross A.u x y) = 1
  rw [cross,map_add,map_smul,map_smul,smul_eq_mul,smul_eq_mul,
    div_mul_eq_mul_div,div_mul_eq_mul_div,← add_div,div_eq_iff hd.ne']
  ring

theorem sparse_cut (hn : ∀ x ∈ S, A.n x = d) :
    ∃ R : Finset E, R.card ≤ S.card + 1 ∧ (∀ x ∈ R, A.n x = d) ∧
      ∀ x, x ∈ convexHull ℝ (R:Set E) ↔ x ∈ convexHull ℝ (S:Set E) ∧ A.u x ≤ 1 := by
  by_cases h : ∀ x ∈ S, A.u x ≤ 1
  · exact ⟨S,Nat.le_succ _,hn,fun x => ⟨fun hx => ⟨hx,convexHull_min
      (fun z hz => h z hz) (convex_halfSpace_le A.u.isLinear 1) hx⟩,And.left⟩⟩
  let P := S.filter (fun x => A.u x ≤ 1)
  let B := (cut A.u S).filter (fun x => A.u x = 1)
  have hP : P.card < S.card := by
    apply Finset.card_lt_card
    refine ⟨Finset.filter_subset _ _,?_⟩
    exact fun hp => h (fun x hx => (Finset.mem_filter.mp (hp hx)).2)
  have hB : ∀ x ∈ B, A.n x = d := fun x hx =>
    A.normal_hull hn (cut_subset (Finset.mem_filter.mp hx).1).1
  obtain ⟨R,hr,hc,hspan⟩ := A.line_compress hB (fun _ hx => (Finset.mem_filter.mp hx).2)
  have hin : P ∪ R ⊆ cut A.u S := by
    intro x hx
    rcases Finset.mem_union.mp hx with h|h
    · exact Finset.mem_union_left _ h
    · exact (Finset.mem_filter.mp (hr h)).1
  refine ⟨P ∪ R,(Finset.card_union_le _ _).trans (by omega),
    fun _ hx => A.normal_hull hn (cut_subset (hin hx)).1,?_⟩
  have hout : (cut A.u S : Set E) ⊆ convexHull ℝ (↑(P ∪ R) : Set E) := by
    intro x hx
    by_cases h : x ∈ P
    · exact subset_convexHull ℝ _ (Finset.mem_union_left _ h)
    · exact convexHull_mono (show (R:Set E) ⊆ (↑(P ∪ R) : Set E)
        from fun _ h => Finset.mem_union_right _ h)
        (hspan (Finset.mem_filter.mpr ⟨hx,A.at_line hx h⟩))
  intro x
  rw [← cut_hull]
  exact ⟨fun hx => convexHull_mono (show (↑(P ∪ R) : Set E) ⊆ (cut A.u S : Set E) from hin) hx,
    fun hx => convexHull_min hout (convex_convexHull ℝ _) hx⟩

theorem sparse_slab (hn : ∀ x ∈ S, A.n x = d) :
    ∃ R : Finset E, R.card ≤ S.card + 2 ∧ (∀ x ∈ R, A.n x = d) ∧
      ∀ x, x ∈ convexHull ℝ (R:Set E) ↔ x ∈ convexHull ℝ (S:Set E) ∧ |A.u x| ≤ 1 := by
  obtain ⟨P,hp,hp',he⟩ := A.sparse_cut hn
  obtain ⟨R,hr,hr',hr''⟩ := A.flip.sparse_cut hp'
  refine ⟨R,by omega,hr',?_⟩
  intro x
  rw [hr'',he,abs_le]
  change ((_ ∧ _) ∧ -A.u x ≤ 1) ↔ _
  constructor
  · rintro ⟨⟨h,k⟩,e⟩
    exact ⟨h,by linarith,k⟩
  · rintro ⟨h,g,k⟩
    exact ⟨⟨h,k⟩,by linarith⟩

end Axes

theorem sparse_clip {i : Fin 3} {b : Bool} {z : Fin 3 → E} (hz : ∀ j, Same i b (z j)) :
    ∃ R : Finset E, R.card ≤ 7 ∧
      ∀ x, x ∈ convexHull ℝ (R:Set E) ↔ Hit z x ∧ ChartSet i b x := by
  let A := Axes.standard i
  let S := Finset.univ.image z
  have hn : ∀ x ∈ S, A.n x = sign b := by
    intro x hx
    obtain ⟨j,_,rfl⟩ := Finset.mem_image.mp hx
    exact Axes.standard_normal (hz j)
  have hc : S.card ≤ 3 := Finset.card_image_le.trans (by simp)
  obtain ⟨P,hp,hp',he⟩ := A.sparse_slab hn
  obtain ⟨R,hr,_,hr'⟩ := A.swap.sparse_slab hp'
  refine ⟨R,by omega,?_⟩
  intro x
  rw [hr',he,← clipped_hull hz,clipped,slab_hull,slab_hull]
  rfl

end
end Finsler.StencilCount.Snap
