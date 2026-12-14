import RegularImprove.StencilBase
import Mathlib.Analysis.Convex.Caratheodory

/-! # Three-node actions from planar finite convex hulls

A mesh triangle need not be shape-regular, so rounding its three corners
individually can destroy coverage.  Instead we pad each old vertex by the
vertices of a containing lattice triangle. StencilFan turns the resulting
hull into an anchored cover by three-node actions. The elementary
lemmas here include degenerate one- and two-point supports. -/

namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical InnerProductSpace
noncomputable section

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

theorem bary_mem {I : Type*} [Fintype I] {z : I → V} {p : I → ℝ} {K : Set V}
    (hp : Simplex p) (hz : ∀ j, z j ∈ convexHull ℝ K) :
    bary z p ∈ convexHull ℝ K :=
  (convex_convexHull ℝ K).sum_mem (fun j _ => hp.1 j) hp.2 (fun j _ => hz j)

theorem hit_mem {z : Fin 3 → V} {x : V} (h : Hit z x) :
    x ∈ convexHull ℝ (Set.range z) := by
  obtain ⟨p,hp,rfl⟩ := h
  exact bary_mem hp fun j => subset_convexHull ℝ _ ⟨j,rfl⟩

/-- Push simplex weights through an arbitrary finite map. -/
theorem redistribute {I J : Type*} [Fintype I] [Fintype J] (f : I → J)
    (z : J → V) {p : I → ℝ} (hp : Simplex p) :
    ∃ q, Simplex q ∧ bary z q = bary (z ∘ f) p := by
  let q : J → ℝ := fun j => ∑ i ∈ Finset.univ.filter (fun i => f i = j), p i
  refine ⟨q, ⟨fun j => Finset.sum_nonneg (fun i _ => hp.1 i),
    (Finset.sum_fiberwise Finset.univ f p).trans hp.2⟩, ?_⟩
  rw [bary,bary]
  calc
    _ = ∑ j, ∑ i ∈ Finset.univ.filter (fun i => f i = j), p i • z (f i) := by
      apply Finset.sum_congr rfl
      intro j _
      rw [show q j = _ from rfl, Finset.sum_smul]
      exact Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.mp hi).2]
    _ = _ := Finset.sum_fiberwise Finset.univ f (fun i => p i • z (f i))

def project (i : Fin 3) : E →ₗ[ℝ] Plane where
  toFun := fun x => !₂[x (Equiv.swap 0 i 1), x (Equiv.swap 0 i 2)]
  map_add' := by intro x y; ext j; fin_cases j <;> simp
  map_smul' := by intro a x; ext j; fin_cases j <;> simp

def Same (i : Fin 3) (b : Bool) (x : E) : Prop := ∃ u v : ℝ, chart i b u v = x

theorem chart_project {i : Fin 3} {b : Bool} {x : E} (hx : Same i b x) :
    chart i b (project i x 0) (project i x 1) = x := by
  obtain ⟨u,v,rfl⟩ := hx
  change chart i b (chart i b u v (Equiv.swap 0 i 1)) (chart i b u v (Equiv.swap 0 i 2)) = _
  rw [chart_apply,chart_apply]
  rfl

theorem same_bary {i : Fin 3} {b : Bool} {z : Fin 3 → E} {p : Fin 3 → ℝ}
    (hp : Simplex p) (hz : ∀ j, Same i b (z j)) : Same i b (bary z p) := by
  choose u v h using hz
  refine ⟨∑ j, p j * u j, ∑ j, p j * v j, swap_ext i ?_⟩
  intro j
  simp only [chart_apply,bary,Fin.sum_univ_three,← h]
  have hsum := hp.2
  rw [Fin.sum_univ_three] at hsum
  fin_cases j <;> simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, chart_apply,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one, Matrix.cons_val_succ,
    Fin.sum_univ_three]
  all_goals first | rfl | (change sign b = p 0 * sign b + p 1 * sign b + p 2 * sign b; linear_combination -(sign b) * hsum)

end
end Finsler.StencilCount.Snap
