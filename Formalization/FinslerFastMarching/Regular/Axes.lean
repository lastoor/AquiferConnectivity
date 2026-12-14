import Regular.Lattice
import Regular.Theorem

/-! # Axial branches of the constructed Cartesian grid

Includes a scan bound using just one axial direction, and an improved boundary
error for axis-aligned boxes. The two unused vertices on a singleton face
can be much farther away; restricting the overshoot to active weights matters.
-/
noncomputable section
namespace Finsler.Regular.Cartesian
open Finsler.Geometry Finsler.RegularError Triangles
open scoped InnerProductSpace
variable {D : Domain} (B : Cartesian D)

theorem axial_action {i : B.Site} (hi : B.active i) (k : Fin 3) (b : Bool) :
    ∃ (a : FaceAction B.Face) (r : Fin 3), B.grid.admissible i a ∧
      B.grid.w i a = B.h • Cube.normal k b ∧
      B.grid.z i a r = B.h • Cube.normal k b ∧
      (∀ j, 0 < B.grid.p i a j → j = r) ∧
      (∀ v, B.grid.avg i a v = v (B.grid.next i a r)) := by
  obtain ⟨f,r,hr⟩ := Cube.axis B.Kpos k b
  have he : Cube.scale B.Kpos f r • Cube.point f r = Cube.normal k b := by
    apply PiLp.ext
    intro j
    rw [← Cube.ray_eq, hr]
    simp [Cube.normal, Cube.sign]
  let p : Weights := fun j => if j = r then 1 else 0
  have hp : Simplex p := ⟨fun j => by simp [p]; split <;> norm_num, by simp [p]⟩
  have hz : B.grid.z i (f,p) r = B.h • Cube.normal k b := by
    change B.pos (B.neighbor i f r) - B.pos i = _
    rw [B.displacement hi, Cube.offset, he]
  refine ⟨(f,p), r, hp, ?_, hz, ?_, ?_⟩
  · change (∑ j, p j • B.grid.z i (f,p) j) = _
    simp [p, ite_smul, show B.grid.z i (f,fun j => if j = r then 1 else 0) r =
      B.h • Cube.normal k b from hz]
  · intro j hj
    change 0 < p j at hj
    by_contra h
    simp [p,h] at hj
  · intro v
    change (∑ j, p j * v (B.neighbor i f j)) = v (B.neighbor i f r)
    simp [p,ite_mul]

theorem axis_given_range {α width : ℝ}
    (range : ∀ x ∈ D.inside, α ≤ x 0 ∧ x 0 ≤ α + width) :
    Axis B.grid B.h width := by
  refine ⟨fun i => B.pos i 0, α, ?_⟩
  intro i hi
  obtain ⟨a,r,ha,hw,hz,_,hav⟩ := B.axial_action hi 0 true
  obtain ⟨hl,hu⟩ := range _ hi
  refine ⟨hl, hu, B.grid.next i a r, ?_, a, ha, ?_, hav⟩
  · have hx := congrArg (fun z : E => z 0) hz
    change (B.pos (B.grid.next i a r) - B.pos i) 0 = (B.h • Cube.normal 0 true) 0 at hx
    simp [Cube.normal, Cube.sign] at hx
    linarith only [hx]
  · rw [hw, norm_smul, Real.norm_of_nonneg B.hpos.le, Cube.normal_unit, mul_one]

/-- The data always admit a finite common x-coordinate range. -/
theorem exists_axis : ∃ width : ℝ, 0 ≤ width ∧ Axis B.grid B.h width := by
  obtain ⟨R,hR⟩ := D.compact.isBounded.subset_closedBall (0 : E)
  refine ⟨2*|R|,by positivity,B.axis_given_range (α := -|R|) ?_⟩
  intro x hx
  have hn : ‖x‖ ≤ R := by simpa only [Metric.mem_closedBall,dist_zero_right] using hR (D.incl hx)
  have hc := (PiLp.norm_apply_le x (0 : Fin 3)).trans (hn.trans (le_abs_self R))
  rw [Real.norm_eq_abs,abs_le] at hc
  exact ⟨hc.1, by linarith only [hc.2]⟩

/-- The array can be dimensioned using the physical width plus a *single*
grid cell, independent of the maximum stencil radius. -/
theorem scan_bound (Q : Gauge D) {u : B.Site → ℝ} (s : B.grid.Solves Q u)
    {width : ℝ} (hw : 0 ≤ width) (axis : Axis B.grid B.h width) (i : B.Site) :
    0 ≤ bucket (B.h*(Q.m/2)) (u i) ∧
    bucket (B.h*(Q.m/2)) (u i) < ((⌊2*(Q.M/Q.m)*(1+width/B.h)⌋₊ + 1 : ℕ) : ℤ) := by
  have hx := bins_exact (mul_pos B.hpos (half_pos Q.mpos)) (s.nonneg i)
    (axial_cap s axis B.hpos hw i)
  have he : Q.M * (width + B.h) / (B.h * (Q.m/2)) = 2*(Q.M/Q.m)*(1+width/B.h) := by
    have hm := Q.mpos
    have hh := B.hpos
    field_simp
    ring
  rwa [bins,he] at hx

/-- Geometric description of the box, independent of the mesh. -/
def IsBox (D : Domain) : Prop :=
  ∃ lo hi : Fin 3 → ℝ, ∀ x : E, x ∈ D.inside ↔ ∀ j, lo j < x j ∧ x j < hi j

theorem box_normal (box : IsBox D) (y : E) (hy : y ∉ D.inside) :
    ∃ k b, ∀ x ∈ D.inside, 0 ≤ ⟪Cube.normal k b,y-x⟫_ℝ := by
  obtain ⟨lo,hi,h⟩ := box
  have hbad : ¬∀ k, lo k < y k ∧ y k < hi k := fun ha => hy ((h y).mpr ha)
  obtain ⟨k,hk⟩ := not_forall.mp hbad
  by_cases yl : lo k < y k
  · have hu : hi k ≤ y k := le_of_not_gt (fun a => hk ⟨yl,a⟩)
    refine ⟨k,true,fun x hx => ?_⟩
    have hux := ((h x).mp hx k).2
    simpa [Cube.normal, Cube.sign, EuclideanSpace.inner_single_left] using
      sub_nonneg.mpr (le_trans hux.le hu)
  · refine ⟨k,false,fun x hx => ?_⟩
    have hlx := ((h x).mp hx k).1
    have hu := le_trans (le_of_not_gt yl) hlx.le
    simp [Cube.normal,Cube.sign,EuclideanSpace.inner_single_left,hu]

theorem box_shield (Q : Gauge D) (box : IsBox D) : B.grid.Shield Q (Q.M*B.h) := by
  intro y _ hy
  obtain ⟨k,b,h⟩ := box_normal box y hy
  refine ⟨Cube.normal k b, Cube.normal_unit _ _, fun _ hi => h _ hi, ?_⟩
  intro i hi
  obtain ⟨a,r,ha,hw,hz,hj,_⟩ := B.axial_action hi k b
  refine ⟨a,ha,⟨B.h,B.hpos,hw⟩, ?_⟩
  intro j hp
  rw [hj j hp,hz,real_inner_smul_right,real_inner_self_eq_norm_sq,Cube.normal_unit]
  simp

theorem box_accuracy (Q : Gauge D) (box : IsBox D)
    {u : E → ℝ} (v : Viscosity Q u) {U : B.Site → ℝ} (s : B.grid.Solves Q U)
    (i : B.Site) (hi : B.active i) :
    |U i - u (B.pos i)| ≤ Q.M * B.h + 2 * Real.sqrt
      ((Q.M^2 / 2 + Q.L * Q.M^2 * D.r / Q.m) *
        (Real.sqrt 3 * Q.M * D.r / (2 * Q.m) * B.radius)) :=
  optimized_of_shield s v (mul_nonneg Q.Mpos.le B.hpos.le) (B.box_shield Q box) i hi

end Finsler.Regular.Cartesian
end
