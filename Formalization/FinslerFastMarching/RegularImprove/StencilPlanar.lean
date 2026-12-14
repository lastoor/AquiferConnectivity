import RegularImprove.StencilClip

/-! # Two-point descriptions of collinear sets on a signed face

A choice of independent Cartesian coordinates keeps the clipping and
anchored-cover arguments valid on thin, vertical, and degenerate polygons. -/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical
noncomputable section

structure Axes where
  n : E →ₗ[ℝ] ℝ
  u : E →ₗ[ℝ] ℝ
  v : E →ₗ[ℝ] ℝ
  inj : ∀ {x y}, n x = n y → u x = u y → v x = v y → x = y

namespace Axes

def standard (i : Fin 3) : Axes where
  n := component i 0
  u := component i 1
  v := component i 2
  inj := by
    intro x y hn hu hv
    apply swap_ext i
    intro j
    fin_cases j
    · exact hn
    · exact hu
    · exact hv

theorem standard_normal {i : Fin 3} {b : Bool} {x : E} (h : Same i b x) :
    (standard i).n x = sign b := by
  obtain ⟨u,v,rfl⟩ := h
  change chart i b u v (Equiv.swap 0 i 0) = _
  rw [chart_apply]; rfl

variable (A : Axes)

def swap : Axes where
  n := A.n
  u := A.v
  v := A.u
  inj := fun hn hu hv => A.inj hn hv hu

def flip : Axes where
  n := A.n
  u := -A.u
  v := A.v
  inj := fun hn hu hv => A.inj hn (neg_injective hu) hv

def det (a b c : E) : ℝ :=
  (A.u b - A.u a)*(A.v c - A.v a) - (A.v b - A.v a)*(A.u c - A.u a)

theorem det_flip (a b c : E) : A.det a b c = - A.det a c b := by
  unfold det; ring

theorem det_translate (a p q z : E) (h : A.det a p q = 0) (h' : A.det a p z = 0)
    (h'' : A.det a q z = 0) : A.det p q z = 0 := by
  unfold det at *
  linear_combination h - h' + h''

theorem normal_hull {S : Finset E} {d : ℝ} (hs : ∀ z ∈ S, A.n z = d)
    {x : E} (hx : x ∈ convexHull ℝ (S:Set E)) : A.n x = d :=
  convexHull_min (fun a ha => hs a ha) (convex_hyperplane A.n.isLinear d) hx

theorem blend {p q x : E} {d : ℝ} (hp : A.n p = d) (hq : A.n q = d)
    (hx : A.n x = d) (h : A.u p < A.u q)
    (h₁ : A.u p ≤ A.u x) (h₂ : A.u x ≤ A.u q) (he : A.det p q x = 0) :
    ∃ t : ℝ, 0 ≤ t ∧ t ≤ 1 ∧ (1-t) • p + t • q = x := by
  have hd := sub_pos.mpr h
  let t := (A.u x - A.u p)/(A.u q - A.u p)
  have hv : t * (A.v q - A.v p) = A.v x - A.v p := by
    unfold t
    rw [div_mul_eq_mul_div,div_eq_iff hd.ne']
    unfold det at he
    linarith only [he]
  have hu : t * (A.u q - A.u p) = A.u x - A.u p := div_mul_cancel₀ _ hd.ne'
  refine ⟨t,div_nonneg (sub_nonneg.mpr h₁) hd.le,(div_le_iff₀ hd).mpr (by linarith),?_⟩
  apply A.inj
  · rw [map_add,map_smul,map_smul,smul_eq_mul,smul_eq_mul,hp,hq,hx]
    ring
  · rw [map_add,map_smul,map_smul,smul_eq_mul,smul_eq_mul]
    linarith only [hu]
  · rw [map_add,map_smul,map_smul,smul_eq_mul,smul_eq_mul]
    linarith only [hv]

theorem vertical_endpoints {S : Finset E} {d l : ℝ}
    (hn : ∀ x ∈ S, A.n x = d) (hu : ∀ x ∈ S, A.u x = l) (hs : S.Nonempty) :
    ∃ p ∈ S, ∃ q ∈ S, ∀ x ∈ S,
      ∃ t : ℝ, 0 ≤ t ∧ t ≤ 1 ∧ (1-t) • p + t • q = x := by
  obtain ⟨p,hp,hmin⟩ := S.exists_min_image A.v hs
  obtain ⟨q,hq,hmax⟩ := S.exists_max_image A.v hs
  refine ⟨p,hp,q,hq,?_⟩
  intro x hx
  rcases (hmin q hq).eq_or_lt with he|he
  · have h : p = x := A.inj ((hn _ hp).trans (hn _ hx).symm)
      ((hu _ hp).trans (hu _ hx).symm) (by linarith only [hmin x hx,hmax x hx,he])
    exact ⟨0,le_rfl,zero_le_one,by simp [h]⟩
  exact A.swap.blend (hn _ hp) (hn _ hq) (hn _ hx) he (hmin x hx) (hmax x hx)
    (by simp [swap,det,hu _ hp,hu _ hq,hu _ hx])

theorem endpoints {S : Finset E} {d : ℝ} (hn : ∀ x ∈ S, A.n x = d)
    (hs : S.Nonempty) (hcol : ∀ p ∈ S, ∀ q ∈ S, ∀ x ∈ S, A.det p q x = 0) :
    ∃ p ∈ S, ∃ q ∈ S, ∀ x ∈ S,
      ∃ t : ℝ, 0 ≤ t ∧ t ≤ 1 ∧ (1-t) • p + t • q = x := by
  obtain ⟨p,hp,hmin⟩ := S.exists_min_image A.u hs
  obtain ⟨q,hq,hmax⟩ := S.exists_max_image A.u hs
  rcases (hmin q hq).eq_or_lt with he|he
  · exact A.vertical_endpoints (l:=A.u p) hn
      (fun x hx => by linarith only [hmin x hx,hmax x hx,he]) hs
  exact ⟨p,hp,q,hq,fun x hx => A.blend (hn _ hp) (hn _ hq) (hn _ hx)
    he (hmin x hx) (hmax x hx) (hcol p hp q hq x hx)⟩

end Axes
end
end Finsler.StencilCount.Snap
