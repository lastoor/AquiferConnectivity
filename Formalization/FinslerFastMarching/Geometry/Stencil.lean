import Geometry.Adaptive

/-! # Standalone geometric part of the regular three-dimensional theorem -/
namespace Finsler.Geometry.Cube.Adaptive
noncomputable section
open scoped InnerProductSpace
variable {F : E → ℝ} {m M : ℝ}

/-- All output guarantees refer to *one and the same finite family*.
The constants are deliberately loose. The result is a complete cover by
integer triangular actions, not a claim of conformity of a planar mesh,
nor of an optimal √κ cardinality or a running-time bound. -/
structure Certified (F : E → ℝ) (m M : ℝ) (T : Finset Record) : Prop where
  count : (T.card : ℝ) ≤ 665856 * (M / m)
  lattice : ∀ f ∈ T, ∀ j k, (repRay f j k : ℝ) = vertex f j k
  primitive : ∀ f ∈ T, ∀ j (d : ℕ), (∀ k, (d : ℤ) ∣ repRay f j k) → d = 1
  radius : ∀ f ∈ T, ∀ j, ‖vertex f j‖ ≤ 48 * Real.sqrt 3 * (M / m)
  axes : ∀ i b, ∃ f ∈ T, ∃ j, vertex f j = normal i b
  normal : ∀ f ∈ T, ∀ h : ℝ, 0 < h →
    ∃ n : E, ‖n‖ = 1 ∧
      (∀ j, ‖h • vertex f j‖ ≤ Real.sqrt 3 * ⟪n,h • vertex f j⟫_ℝ) ∧
      (∀ j, h ≤ ⟪n,h • vertex f j⟫_ℝ) ∧
      (∀ p, Simplex p → h ≤ ‖bary (fun j => h • vertex f j) p‖)
  cover : ∀ h : ℝ, 0 < h → ∀ d : E, d ≠ 0 →
    ∃ f ∈ T, ∃ (p : Fin 3 → ℝ) (t : ℝ), Simplex p ∧ 0 < t ∧
      bary (fun j => h • vertex f j) p = t • d
  margin : ∀ f ∈ T, ChartMargin F (point f.2) (m/4)
  gap : ∀ f ∈ T, ∀ h : ℝ, 0 < h → ∀ (d p : Fin 3 → ℝ), Simplex p →
    (∀ q, Simplex q → (∀ j, p j = 0 → q j = 0) →
      action F h (point f.2) (repScale f) d p ≤ action F h (point f.2) (repScale f) d q) →
    ∀ j, 0 < p j → d j + h * (m/4) ≤ action F h (point f.2) (repScale f) d p

/-- For every possibly asymmetric norm-comparable gauge on ℝ³ there
exists a complete O(M/m) family of primitive integer triangle updates with
radius O(M/m), sign-independent normal control and gap hm/4. -/
theorem exists_certified_stencil (G : GaugeBounds F m M) :
    ∃ T, Certified F m M T := by
  obtain ⟨J,hJ,hupper⟩ := choose_depth G
  refine ⟨triangles F J, ?_⟩
  exact {
    count := by
      have hc : ((triangles F J).card : ℝ) ≤ 13872 * (2:ℝ)^J := by
        exact_mod_cast triangle_count G hJ
      linarith only [hc,hupper]
    lattice := fun f _ => repRay_spec f
    primitive := fun f _ => repRay_primitive f
    radius := by
      intro f hf j
      have h := mul_le_mul_of_nonneg_left hupper (Real.sqrt_nonneg 3)
      linarith only [radius_bound hf j, h]
    axes := axes G hJ
    normal := fun f _ _ hh => chart_bound f hh
    cover := fun _ hh => cover G hJ hh
    margin := fun _ hf => margin G hf
    gap := fun _ hf _ hh _ _ hp hmin => active_gap G hf hh hp hmin
  }

end
end Finsler.Geometry.Cube.Adaptive
