import Regular.Domain
import Regular.Cartesian
import RegularError.Dynamic

/-! # From the stated analytic data to the Cartesian theorem

No finite discretization, normal vectors, interpolant estimates,
viscosity tests, or rank assumptions occur in this input record.
-/
noncomputable section
namespace Finsler.Regular
open Finsler.RegularError

/-- Euclidean 3D domain and gauge hypotheses. Neither symmetry nor strict
convexity is required. Values of F outside the closure are irrelevant. -/
structure Data where
  Ω : Set E
  nonempty : Ω.Nonempty
  bounded : Bornology.IsBounded Ω
  isOpen : IsOpen Ω
  convex : Convex ℝ Ω
  F : E → E → ℝ
  m : ℝ
  M : ℝ
  L : ℝ
  mpos : 0 < m
  order : m ≤ M
  Lnn : 0 ≤ L
  convex_cost : ∀ x ∈ closure Ω, ConvexOn ℝ Set.univ (F x)
  hom : ∀ x ∈ closure Ω, ∀ t : ℝ, 0 ≤ t → ∀ v, F x (t • v) = t * F x v
  lower : ∀ x ∈ closure Ω, ∀ v, m * ‖v‖ ≤ F x v
  upper : ∀ x ∈ closure Ω, ∀ v, F x v ≤ M * ‖v‖
  spatial : ∀ x ∈ closure Ω, ∀ y ∈ closure Ω, ∀ v, |F x v - F y v| ≤ L * ‖x-y‖ * ‖v‖

namespace Data
variable (H : Data)

def body := domain H.nonempty H.isOpen H.convex H.bounded

def gauge : Gauge H.body where
  F := H.F
  m := H.m
  M := H.M
  L := H.L
  mpos := H.mpos
  Mpos := lt_of_lt_of_le H.mpos H.order
  Lnn := H.Lnn
  lower := H.lower
  upper := H.upper
  hom := H.hom
  spatial := H.spatial

theorem subadditive : H.gauge.Subadditive := by
  intro x hx v w
  have hhalf : (0 : ℝ) ≤ 1/2 := by norm_num
  have hv := (H.convex_cost x hx).2 (Set.mem_univ v) (Set.mem_univ w)
    hhalf hhalf (by norm_num)
  rw [← smul_add, H.hom _ hx _ hhalf,smul_eq_mul,smul_eq_mul] at hv
  change H.F x (v+w) ≤ H.F x v + H.F x w
  linarith only [hv]

theorem interior_subadditive : Cartesian.Subadditive H.gauge :=
  fun x hx => H.subadditive x (H.body.incl hx)

theorem has_spacing_threshold : ∃ x : E, ∃ ρ : ℝ, 0 < ρ ∧ Metric.ball x (2*ρ) ⊆ H.Ω :=
  Cartesian.inner_ball (D := H.body) H.nonempty

end Data

theorem regular_polygonal (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    ∃ L U, Cartesian.ConstructedResult H.gauge H.interior_subadditive hh c H.gauge.polyValue L U :=
  Cartesian.constructed H.gauge H.interior_subadditive hh c (H.gauge.poly_viscosity H.subadditive)

end Finsler.Regular
end
