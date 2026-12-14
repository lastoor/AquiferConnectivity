import RegularImprove.AccuracyColumns
import RegularImprove.AccuracyMain

/-!
# Near-first-order convergence on arbitrary bounded convex domains

For any fixed homogeneous Randers metric, the standard Cartesian solve
has O(h log(1/h)) absolute error. This includes ellipsoidal gauges and
does not presume a polytope, smooth boundary, a finite number of active
branches, or away-from-shock evaluation. The proof uses only an analysis
device (two separating planes on each parallel lattice line). No list
of supporting planes or boundary minimizers is provided to the solver.
-/

namespace Finsler.Accuracy
open Finsler.RegularError Finsler.Regular Finsler.SoftMin
open scoped InnerProductSpace Classical
noncomputable section

variable {D : Domain} {T : E ≃ₗ[ℝ] E} {b : E}

def width (B : Cartesian D) (R : ℝ) : ℕ := ⌈(R+B.radius)/B.h⌉₊

theorem site_norm (B : Cartesian D) {R : ℝ} (hR : ∀ x ∈ D.inside, ‖x‖ ≤ R)
    (i : B.Site) : ‖B.pos i‖ ≤ R+B.radius := by
  rcases i.mem with hi | ⟨⟨x,f,j⟩,hx,he⟩
  · exact (hR _ hi).trans (le_add_of_nonneg_right B.radius_pos.le)
  · change x + Geometry.Cube.ray B.Kpos f j = i.index at he
    rw [Cartesian.pos, ← he, B.point_add, B.point_ray]
    exact (norm_add_le _ _).trans (add_le_add (hR _ hx.1) (B.norm_offset f j))

def band (n : ℕ) := Finset.Icc (-(n:ℤ)) (n:ℤ)

theorem band_card (n : ℕ) : Fintype.card (↥(band n)) = 2*n+1 := by
  rw [Fintype.card_coe,band,Int.card_Icc]
  omega

instance band_inhabited (n : ℕ) : Nonempty (↥(band n)) :=
  Fintype.card_pos_iff.mp (by rw [band_card]; omega)

def coord (B : Cartesian D) {R : ℝ} (hR : ∀ x ∈ D.inside, ‖x‖ ≤ R)
    (i : B.Site) (j : Fin 3) : ↥(band (width B R)) := by
  refine ⟨i.index j,Finset.mem_Icc.mpr ?_⟩
  have h : B.h * |(i.index j : ℝ)| ≤ R+B.radius := by
    have h' := (PiLp.norm_apply_le (B.pos i) j).trans (site_norm B hR i)
    simpa only [Cartesian.pos,Cartesian.point_apply,Real.norm_eq_abs,abs_mul,
      abs_of_pos B.hpos] using h'
  have ha : |(i.index j : ℝ)| ≤ (width B R : ℝ) :=
    ((le_div_iff₀ B.hpos).mpr (by rwa [mul_comm])).trans (Nat.le_ceil _)
  have hi : |i.index j| ≤ (width B R : ℤ) := by exact_mod_cast ha
  exact abs_le.mp hi

def column (B : Cartesian D) {R : ℝ} (hR : ∀ x ∈ D.inside, ‖x‖ ≤ R)
    (i : Halo B.grid) := (coord B hR i.val 1, coord B hR i.val 2)

theorem column_parallel (B : Cartesian D) {R : ℝ} (hR : ∀ x ∈ D.inside, ‖x‖ ≤ R)
    (i j : Halo B.grid) (e : column B hR i = column B hR j) :
    B.grid.pos i.val - B.grid.pos j.val =
      (B.grid.pos i.val 0 - B.grid.pos j.val 0) • lineAxis := by
  have h₁ : i.val.index 1 = j.val.index 1 := congrArg Subtype.val (congrArg Prod.fst e)
  have h₂ : i.val.index 2 = j.val.index 2 := congrArg Subtype.val (congrArg Prod.snd e)
  change B.pos i.val - B.pos j.val = (B.pos i.val 0 - B.pos j.val 0) • lineAxis
  apply PiLp.ext
  intro k
  fin_cases k <;> simp [lineAxis,EuclideanSpace.single_apply,Cartesian.pos,h₁,h₂]

/-- Explicit, non-asymptotic estimate at every interior site. The same
execution continues to satisfy the usual count and work bounds. -/
theorem randers_3d (H : Data) (hL : H.L = 0)
    (metric : ∀ x ∈ H.body.body, ∀ w, H.F x w = ‖T w‖ - ⟪b,w⟫_ℝ)
    {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := Cartesian.automatic H.gauge hh
    ∃ L U, Cartesian.ConstructedResult H.gauge H.interior_subadditive hh c
      H.gauge.pathValue L U ∧ ∀ i, B.active i →
      U i - H.gauge.pathValue (B.pos i) ≤ H.M * B.radius ∧
      H.gauge.pathValue (B.pos i) - U i ≤ 4*H.M*h * Real.log (Fintype.card (Halo B.grid)) ∧
      ∀ R : ℝ, (∀ x ∈ H.Ω, ‖x‖ ≤ R) →
      H.gauge.pathValue (B.pos i) - U i ≤ 4*H.M*h *
        Real.log (2*(2*(width B R : ℝ)+1)^2) := by
  let B := Cartesian.automatic H.gauge hh
  obtain ⟨L,U,res⟩ := regular_3d H hh c
  refine ⟨L,U,res,?_⟩
  intro i hi
  have hM : 0 < H.M := H.gauge.Mpos
  have hσ : 0 < 4*H.M*h := by positivity
  have angle := cartesian_angle (Q := H.gauge) T b metric B (Cartesian.resolved _ hh)
  have s : B.grid.Solves H.gauge U := res.result.solves
  refine ⟨homogeneous_upper s H.subadditive hL (radius_cap B.grid H.gauge)
    (mul_nonneg hM.le B.radius_pos.le) i hi, halo_underestimate H hL metric s hσ angle i hi,?_⟩
  intro R hR
  have hcol := columns_underestimate H hL metric s hσ angle
    (column B hR) (column_parallel B hR) i hi
  rw [Fintype.card_prod,band_card]
    at hcol
  push_cast at hcol
  rw [sq]
  exact hcol

end
end Finsler.Accuracy
