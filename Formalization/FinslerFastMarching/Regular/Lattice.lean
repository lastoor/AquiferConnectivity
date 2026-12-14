import Regular.Work
import Geometry.Integer
import Mathlib.Data.Int.Interval

/-!
# A finite Cartesian grid, with an automatically constructed exterior halo

All integer triples whose scaled coordinates are interior points are
included. We prove this is a finite set from boundedness of the body.
The stencil is then closed under one-step moves *from those sites only*.
The resulting nodes provide a finite type, with no array-padding assumptions.
-/
noncomputable section
namespace Finsler.Regular
open Finsler.RegularError Finsler.Geometry
open scoped InnerProductSpace

abbrev Index3 := Fin 3 → ℤ

/-- Resolution K of the cube charts and physical mesh spacing h. -/
structure Cartesian (D : Domain) where
  K : ℕ
  Kpos : 0 < K
  h : ℝ
  hpos : 0 < h

namespace Cartesian
variable {D : Domain} (B : Cartesian D)

abbrev Face := Cube.Face B.K

def point (x : Index3) : E :=
  (WithLp.equiv 2 (Fin 3 → ℝ)).symm (fun k => B.h * (x k : ℝ))

@[simp] theorem point_apply (x : Index3) (k : Fin 3) :
    B.point x k = B.h * (x k : ℝ) := rfl

theorem point_add (x y : Index3) : B.point (x+y) = B.point x + B.point y := by
  apply PiLp.ext
  intro k
  simp [mul_add]

theorem point_ray (f : B.Face) (j : Fin 3) :
    B.point (Cube.ray B.Kpos f j) = Cube.offset B.h (Cube.scale B.Kpos) f j := by
  apply PiLp.ext
  intro k
  simp only [point_apply, Cube.ray_eq, Cube.offset, PiLp.smul_apply, smul_eq_mul]

def interior : Set Index3 := {x | B.point x ∈ D.inside}

theorem finite_interior : B.interior.Finite := by
  obtain ⟨R,hR⟩ := D.compact.isBounded.subset_closedBall (0 : E)
  let n : ℤ := ⌈R / B.h⌉
  have fin : {x : Index3 | ∀ j, x j ∈ Set.Icc (-n) n}.Finite :=
    Set.Finite.pi' (fun _ => Set.finite_Icc (-n) n)
  apply fin.subset
  intro x hx j
  have hn : ‖B.point x‖ ≤ R := by
    simpa only [Metric.mem_closedBall, dist_zero_right] using hR (D.incl hx)
  have hj : B.h * |(x j : ℝ)| ≤ R := by
    have h := le_trans (PiLp.norm_apply_le (B.point x) j) hn
    simpa only [point_apply, Real.norm_eq_abs, abs_mul, abs_of_pos B.hpos] using h
  have ha : |(x j : ℝ)| ≤ (n : ℝ) :=
    le_trans ((le_div_iff₀ B.hpos).mpr (by rwa [mul_comm])) (Int.le_ceil _)
  have hi : |x j| ≤ n := by exact_mod_cast ha
  exact abs_le.mp hi

/-- The only noninterior nodes are the absorbing neighbors actually needed
by the stencil. A position address and not a path is the key. -/
def nodes : Set Index3 :=
  B.interior ∪ (fun v : Index3 × (B.Face × Fin 3) =>
    v.1 + Cube.ray B.Kpos v.2.1 v.2.2) '' (B.interior ×ˢ Set.univ)

theorem finite_nodes : B.nodes.Finite :=
  B.finite_interior.union ((B.finite_interior.prod Set.finite_univ).image _)

structure Site where
  index : Index3
  mem : index ∈ B.nodes
deriving DecidableEq

instance : Fintype B.Site := by
  letI : Fintype B.nodes := B.finite_nodes.fintype
  exact Fintype.ofEquiv (↥B.nodes)
    { toFun := fun x => ⟨x.1,x.2⟩
      invFun := fun i => ⟨i.index,i.mem⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }

def pos (i : B.Site) := B.point i.index

def active (i : B.Site) := B.pos i ∈ D.inside

/-- No interior lattice site is lost in taking the finite subtype. -/
theorem all_interior (x : Index3) (hx : B.point x ∈ D.inside) :
    ∃ i : B.Site, B.active i ∧ i.index = x :=
  ⟨⟨x,Or.inl hx⟩,hx,rfl⟩

def neighbor (i : B.Site) (f : B.Face) (j : Fin 3) : B.Site := by
  classical
  exact if hi : B.active i then
    ⟨i.index + Cube.ray B.Kpos f j, Or.inr ⟨(i.index,f,j),
      ⟨hi,Set.mem_univ _⟩,rfl⟩⟩ else i

theorem neighbor_index {i : B.Site} (hi : B.active i) (f : B.Face) (j : Fin 3) :
    (B.neighbor i f j).index = i.index + Cube.ray B.Kpos f j := by
  classical
  simp [neighbor,hi]

theorem displacement {i : B.Site} (hi : B.active i) (f : B.Face) (j : Fin 3) :
    B.pos (B.neighbor i f j) - B.pos i = Cube.offset B.h (Cube.scale B.Kpos) f j := by
  unfold pos
  rw [B.neighbor_index hi, B.point_add, B.point_ray, add_sub_cancel_left]

theorem scale_lower (f : B.Face) (j : Fin 3) : 1 ≤ Cube.scale B.Kpos f j :=
  (Cube.scale_bounds _ _ _).1

def radius : ℝ := B.h * (Real.sqrt 3 * B.K)

theorem radius_pos : 0 < B.radius := by
  unfold radius
  have hk := B.Kpos
  have hh := B.hpos
  positivity

theorem norm_offset (f : B.Face) (j : Fin 3) :
    ‖Cube.offset B.h (Cube.scale B.Kpos) f j‖ ≤ B.radius := by
  rw [Cube.offset, norm_smul, Real.norm_of_nonneg B.hpos.le]
  exact mul_le_mul_of_nonneg_left (Cube.radius _ _ _) B.hpos.le

/-- Instantiate the geometric and Bellman data of the error theorem.
The last four proofs produce radius, common normal, noncancellation, and
directional coverage from the explicit cube, not from abstract inputs. -/
def grid : Grid D B.Site (FaceAction B.Face) where
  pos := B.pos
  active := B.active
  inside_iff := fun _ => Iff.rfl
  admissible := fun _ a => Simplex a.2
  next := fun i a => B.neighbor i a.1
  p := fun _ a => a.2
  δ := B.radius
  radius_pos := B.radius_pos
  pnn := fun _ _ _ ha => ha.1
  normalized := fun _ _ _ ha => ha.2
  offset_le := by
    intro i hi a _ j
    rw [B.displacement hi]
    exact B.norm_offset _ _
  chart := by
    intro i hi a _
    obtain ⟨n,hn,hc,_⟩ := Cube.face_chart B.Kpos B.hpos B.scale_lower a.1
    refine ⟨n,hn,fun j => ?_⟩
    rw [B.displacement hi]
    exact hc j
  nonzero := by
    intro i hi a ha
    obtain ⟨_,_,_,_,hm⟩ := Cube.face_chart B.Kpos B.hpos B.scale_lower a.1
    simp only [B.displacement hi]
    exact norm_pos_iff.mp (lt_of_lt_of_le B.hpos (hm a.2 ha))
  cover := by
    intro i hi d hd
    have hne : d ≠ 0 := norm_pos_iff.mp (by rw [hd]; exact zero_lt_one)
    obtain ⟨f,p,t,hp,ht,he⟩ := Cube.cover B.Kpos B.hpos B.scale_lower d hne
    refine ⟨(f,p),hp,t,ht,?_⟩
    simp only [B.displacement hi]
    exact he

variable (Q : Gauge D)

/-- The only gauge property beyond the error theorem's hypotheses is
subadditivity. It is needed for the all-data causality certificate. -/
def Subadditive (Q : Gauge D) : Prop :=
  ∀ x ∈ D.inside, ∀ v w, Q.F x (v+w) ≤ Q.F x v + Q.F x w

theorem bounds (hs : Subadditive Q) {i : B.Site} (hi : B.active i) :
    GaugeBounds (Q.F (B.pos i)) Q.m Q.M := by
  have h := D.incl hi
  have hunit : ‖Cube.normal 0 true‖ = 1 := Cube.normal_unit _ _
  have hle := le_trans (Q.lower _ h (Cube.normal 0 true)) (Q.upper _ h _)
  rw [hunit, mul_one, mul_one] at hle
  exact ⟨Q.mpos, hle, hs _ hi, Q.hom _ h, Q.lower _ h, Q.upper _ h⟩

/-- This complete primitive fan costs 48 K² faces per site. We take
K ≥ 4 M/m to get the physical gap h m/2 everywhere. -/
def triangles (hs : Subadditive Q) (hk : 4 * Q.M ≤ Q.m * B.K) : Triangles B.grid Q where
  faces := fun _ => Finset.univ
  step := B.h
  margin := Q.m / 2
  step_pos := B.hpos
  margin_pos := half_pos Q.mpos
  chartPoint := fun _ => Cube.point
  scale := fun _ => Cube.scale B.Kpos
  subadd := fun i hi => hs (B.pos i) hi
  all_weights := fun _ _ _ _ => ⟨fun hp => ⟨Finset.mem_univ _,hp⟩, And.right⟩
  weights := fun _ _ _ _ _ => rfl
  vertices := fun _ _ _ _ _ => rfl
  offsets := fun _ hi f _ j => B.displacement hi f j
  scale_ge := fun _ _ f _ => B.scale_lower f
  certificate := fun _ hi f _ => Cube.face_margin (B.bounds Q hs hi) B.Kpos hk f

theorem count (hs : Subadditive Q) (hk : 4 * Q.M ≤ Q.m * B.K) (W : Finset B.Site) :
    (B.triangles Q hs hk).faceCount W = W.card * (48 * B.K ^ 2) := by
  unfold Triangles.faceCount
  apply Finset.sum_const_nat
  intro i _
  exact (Finset.card_univ.trans (Cube.face_count B.K))

end Cartesian
end Finsler.Regular
end
