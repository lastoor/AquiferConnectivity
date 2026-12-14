import RegularImprove.StencilBase

/-! # Integer actions in a common chart

Each corner remembers a local cubical cell, so the primitive integer
representative, denominator, and radius lemmas from the uniform
construction are reused. The three corners need not come from the
same cell; this is essential to avoid a shape-regularity requirement.
-/
namespace Finsler.StencilCount.Snap
open Finsler.Geometry Finsler.Geometry.Cube
open scoped Classical InnerProductSpace
noncomputable section

structure Corner where
  N : ℕ
  pos : 0 < N
  face : Face N
  j : Fin 3

abbrev Record := Fin 3 → Corner

def coordOf (a : Corner) : E := point a.face a.j
def proj (f : Record) : Fin 3 → E := coordOf ∘ f
def repScale (f : Record) (j : Fin 3) : ℝ := scale (f j).pos (f j).face (f j).j
def repRay (f : Record) (j : Fin 3) : Fin 3 → ℤ := ray (f j).pos (f j).face (f j).j
def vertex (f : Record) (j : Fin 3) : E := repScale f j • proj f j

theorem repScale_ge (f : Record) (j : Fin 3) : 1 ≤ repScale f j :=
  (scale_bounds (f j).pos (f j).face (f j).j).1

theorem repRay_spec (f : Record) (j k : Fin 3) : (repRay f j k : ℝ) = vertex f j k :=
  ray_eq (f j).pos (f j).face (f j).j k

theorem repRay_primitive (f : Record) (j : Fin 3) (d : ℕ)
    (hd : ∀ k, (d : ℤ) ∣ repRay f j k) : d = 1 :=
  primitive (f j).pos (f j).face (f j).j d hd

structure Certified (F : E → ℝ) (m M : ℝ) (T : Finset Record) : Prop where
  count : (T.card : ℝ) ≤ 1865493510 * Real.sqrt (M/m)
  lattice : ∀ f ∈ T, ∀ j k, (repRay f j k : ℝ) = vertex f j k
  primitive : ∀ f ∈ T, ∀ j (d : ℕ), (∀ k, (d : ℤ) ∣ repRay f j k) → d = 1
  radius : ∀ f ∈ T, ∀ j, ‖vertex f j‖ ≤ 17 * Real.sqrt 3 * (M / m)
  cost : ∀ f ∈ T, ∀ j, F (vertex f j) ≤ 23 * M
  axes : ∀ i b, ∃ f ∈ T, ∃ j, vertex f j = normal i b
  normal : ∀ f ∈ T, ∀ h : ℝ, 0 < h →
    ∃ n : E, ‖n‖ = 1 ∧
      (∀ j, ‖h • vertex f j‖ ≤ Real.sqrt 3 * ⟪n,h • vertex f j⟫_ℝ) ∧
      (∀ j, h ≤ ⟪n,h • vertex f j⟫_ℝ) ∧
      (∀ p, Simplex p → h ≤ ‖bary (fun j => h • vertex f j) p‖)
  cover : ∀ h : ℝ, 0 < h → ∀ d : E, d ≠ 0 →
    ∃ f ∈ T, ∃ (p : Fin 3 → ℝ) (t : ℝ), Simplex p ∧ 0 < t ∧
      bary (fun j => h • vertex f j) p = t • d
  margin : ∀ f ∈ T, ChartMargin F (proj f) (m/32)
  gap : ∀ f ∈ T, ∀ h : ℝ, 0 < h → ∀ (d p : Fin 3 → ℝ), Simplex p →
    (∀ q, Simplex q → (∀ j, p j = 0 → q j = 0) →
      action F h (proj f) (repScale f) d p ≤ action F h (proj f) (repScale f) d q) →
    ∀ j, 0 < p j → d j + h * (m/32) ≤ action F h (proj f) (repScale f) d p

end
end Finsler.StencilCount.Snap
