import RegularImprove.StencilChord

/-! # A linear-size anchored cover of a finite planar hull

Fix an arbitrary anchor a of the hull. For each b, collect all c for
which the directed line b→c leaves every point to the left (including
the zero edge, c=b). These c are collinear. Keep just the triangle
joining their two extremes to a. The resulting list has at most as many
triangles as input points, even with duplicate or collinear inputs.
This is a cover, and not a claim about a conforming triangulation. -/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical
noncomputable section

namespace Axes
variable (A : Axes) {S : Finset E} {a b x : E} {d : ℝ}

/-- Rotate the two coordinate functionals, without normalizing them. -/
def rotate (r s : ℝ) (h : 0 < r^2+s^2) : Axes where
  n := A.n
  u := r • A.u + s • A.v
  v := (-s) • A.u + r • A.v
  inj := by
    intro x y hn hu hv
    change r*A.u x + s*A.v x = r*A.u y + s*A.v y at hu
    change -s*A.u x + r*A.v x = -s*A.u y + r*A.v y at hv
    apply A.inj hn
    · apply mul_left_cancel₀ h.ne'
      linear_combination r*hu - s*hv
    · apply mul_left_cancel₀ h.ne'
      linear_combination s*hu + r*hv

theorem rotate_det {r s : ℝ} (h : 0 < r^2+s^2) (b c z : E) :
    (A.rotate r s h).det b c z = (r^2+s^2)*A.det b c z := by
  simp only [det,rotate,LinearMap.add_apply,LinearMap.smul_apply,smul_eq_mul]
  ring

theorem turn (hn : A.n a = A.n x) (hne : a ≠ x) :
    ∃ B : Axes, B.n = A.n ∧ B.u a < B.u x ∧ B.v a = B.v x ∧
      ∀ b c z, 0 ≤ B.det b c z → 0 ≤ A.det b c z := by
  let r := A.u x - A.u a
  let s := A.v x - A.v a
  have h : 0 < r^2+s^2 := by
    by_contra! h
    have hr : r = 0 := by nlinarith [sq_nonneg s]
    have hs : s = 0 := by nlinarith [sq_nonneg r]
    exact hne (A.inj hn (sub_eq_zero.mp hr).symm (sub_eq_zero.mp hs).symm)
  refine ⟨A.rotate r s h,rfl,?_,?_,?_⟩
  · simp only [rotate,LinearMap.add_apply,LinearMap.smul_apply,smul_eq_mul]
    unfold r s at *
    linarith only [h]
  · simp only [rotate,LinearMap.add_apply,LinearMap.smul_apply,smul_eq_mul]
    unfold r s
    ring
  · intro b c z hz
    rw [rotate_det] at hz
    exact nonneg_of_mul_nonneg_right hz h

def side (S : Finset E) (b : E) : Finset E := S.filter (fun c => ∀ z ∈ S, 0 ≤ A.det b c z)

theorem self_side (hb : b ∈ S) : b ∈ A.side S b :=
  Finset.mem_filter.mpr ⟨hb,fun _ _ => by simp [det]⟩

theorem side_ends (hn : ∀ z ∈ S, A.n z = d) (hb : b ∈ S) :
    ∃ p ∈ S, ∃ q ∈ S, ∀ z ∈ A.side S b, z ∈ convexHull ℝ ({p,q}:Set E) := by
  have hsub : A.side S b ⊆ S := Finset.filter_subset _ _
  have he : ∀ p ∈ A.side S b, ∀ q ∈ A.side S b, A.det b p q = 0 := by
    intro p hp q hq
    have h₁ := (Finset.mem_filter.mp hp).2 q (hsub hq)
    have h₂ := (Finset.mem_filter.mp hq).2 p (hsub hp)
    linarith only [h₁,h₂,A.det_flip b p q]
  obtain ⟨p,hp,q,hq,cover⟩ := A.endpoints (S:=A.side S b)
    (fun z hz => hn z (hsub hz)) ⟨b,A.self_side hb⟩
    (fun p hp q hq z hz => A.det_translate _ _ _ _ (he p hp q hq) (he p hp z hz) (he q hq z hz))
  refine ⟨p,hsub hp,q,hsub hq,?_⟩
  intro z hz
  obtain ⟨t,ht,hu,e⟩ := cover z hz
  rw [← e]
  exact (convex_convexHull ℝ _) (subset_convexHull ℝ _ (by simp))
    (subset_convexHull ℝ _ (by simp)) (sub_nonneg.mpr hu) ht (by ring)

theorem anchored (hn : ∀ z ∈ S, A.n z = d) (ha : a ∈ S)
    (hx : x ∈ convexHull ℝ (S:Set E)) :
    ∃ b ∈ S, ∃ c ∈ A.side S b, x ∈ convexHull ℝ ({a,b,c}:Set E) := by
  by_cases h : a = x
  · exact ⟨a,ha,a,A.self_side ha,subset_convexHull ℝ _ (by simp [h])⟩
  have hnx := A.normal_hull hn hx
  obtain ⟨B,hB,hu,hv,hdet⟩ := A.turn ((hn a ha).trans hnx.symm) h
  obtain ⟨b,hb,c,hc,hor,y,hy,hyv,hyu⟩ := support_chord B.v B.u hx
  have hny : A.n y = d := by
    apply A.normal_hull hn
    exact convexHull_mono (show ({b,c}:Set E) ⊆ (S:Set E) from Set.insert_subset hb (Set.singleton_subset_iff.mpr hc)) hy
  have he : B.det a y x = 0 := by simp [det,hyv,hv]
  have hn' : ∀ z, A.n z = d → B.n z = d := by intro z hz; rwa [hB]
  obtain ⟨t,ht,ht',e⟩ := B.blend (hn' a (hn _ ha)) (hn' y hny) (hn' x hnx)
    (hu.trans_le hyu) hu.le hyu he
  refine ⟨b,hb,c,Finset.mem_filter.mpr ⟨hc,fun z hz => hdet b c z (hor z hz)⟩,?_⟩
  rw [← e]
  exact (convex_convexHull ℝ _) (subset_convexHull ℝ _ (by simp))
    (convexHull_mono (by simp : ({b,c}:Set E) ⊆ {a,b,c}) hy)
    (sub_nonneg.mpr ht') ht (by ring)

theorem fan (hn : ∀ z ∈ S, A.n z = d) (ha : a ∈ S) :
    ∃ f : S → Fin 3 → E, (∀ b j, f b j ∈ S) ∧
      ∀ x ∈ convexHull ℝ (S:Set E), ∃ b, Hit (f b) x := by
  choose p hp q hq hcover using fun b : S => A.side_ends hn b.property
  let f := fun b : S => ![a,p b,q b]
  refine ⟨f,?_,?_⟩
  · intro b j
    fin_cases j <;> simp [f,ha,hp,hq]
  intro x hx
  obtain ⟨b,hb,c,hc,hh⟩ := A.anchored hn ha hx
  let B : S := ⟨b,hb⟩
  have he : ({p B,q B}:Set E) ⊆ Set.range (f B) := by
    intro z hz
    rcases hz with hz|hz
    · exact ⟨1,hz.symm⟩
    · exact ⟨2,(show z = q B from hz).symm⟩
  refine ⟨B,hull_hit (convexHull_min ?_ (convex_convexHull ℝ _) hh)⟩
  intro z hz
  rcases hz with h|h|h
  · exact subset_convexHull ℝ _ ⟨0,h.symm⟩
  · rw [h]; exact convexHull_mono he (hcover B b (A.self_side hb))
  · rw [show z = c from h]; exact convexHull_mono he (hcover B c hc)

end Axes
end
end Finsler.StencilCount.Snap
