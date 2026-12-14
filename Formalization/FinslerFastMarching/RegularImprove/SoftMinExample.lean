import RegularImprove.SoftMinMain

/-!
# An actual asymmetric instance

On the open unit cube centered at the origin take the space-independent
cost F(v) = ‖v‖ − (3/5) v₀. The forward and backward unit costs are
2/5 and 8/5, so κ = 4. The path value has six affine branches. In
particular the regular polytope estimate is not an empty interface.
-/
namespace Finsler.SoftMin.DriftCube
open Finsler.RegularError Finsler.Regular
open scoped InnerProductSpace
noncomputable section

def box : Set E := {x | ∀ j, x j ∈ Set.Ioo (-(1/2)) (1/2)}

theorem zero_in : (0:E) ∈ box := by intro j; norm_num

theorem bounded : Bornology.IsBounded box := by
  apply (Metric.isBounded_closedBall (x := (0:E)) (r := Real.sqrt 3 * (1/2))).subset
  intro x hx
  rw [Metric.mem_closedBall,dist_zero_right]
  exact Geometry.Cube.norm_bound (by norm_num) (fun j => (abs_lt.mpr (hx j)).le)

theorem opened : IsOpen box := by
  have h : box = ⋂ j, (EuclideanSpace.proj j : E →L[ℝ] ℝ) ⁻¹'
      Set.Ioo (-(1/2)) (1/2) := by ext x; simp [box]
  rw [h]
  exact isOpen_iInter_of_finite fun j => isOpen_Ioo.preimage (EuclideanSpace.proj j).continuous

theorem convex : Convex ℝ box := by
  intro x hx y hy a b ha hb hab j
  exact (convex_Ioo (-(1/2):ℝ) (1/2)) (hx j) (hy j) ha hb hab

def b : E := EuclideanSpace.single 0 (3/5)

def F (z : E) := ‖z‖ - ⟪b,z⟫_ℝ

theorem costs : F (EuclideanSpace.single 0 1) = 2/5 ∧
    F (EuclideanSpace.single 0 (-1)) = 8/5 := by
  norm_num [F,b,EuclideanSpace.norm_single,EuclideanSpace.inner_single_left,
    EuclideanSpace.single_apply,Real.norm_eq_abs]

theorem bounds (z : E) : (2/5)*‖z‖ ≤ F z ∧ F z ≤ (8/5)*‖z‖ := by
  have h := abs_real_inner_le_norm b z
  have hn : ‖b‖ = 3/5 := by norm_num [b,EuclideanSpace.norm_single,Real.norm_eq_abs]
  rw [hn] at h
  unfold F
  constructor <;> linarith only [(abs_le.mp h).1,(abs_le.mp h).2]

def data : Data where
  Ω := box
  nonempty := ⟨0,zero_in⟩
  bounded := bounded
  isOpen := opened
  convex := convex
  F := fun _ => F
  m := 2/5
  M := 8/5
  L := 0
  mpos := by norm_num
  order := by norm_num
  Lnn := le_rfl
  convex_cost := by
    intro _ _
    refine ⟨convex_univ,?_⟩
    intro x _ y _ a c ha hc _
    have h := norm_add_le (a • x) (c • y)
    rw [norm_smul,norm_smul,Real.norm_of_nonneg ha,Real.norm_of_nonneg hc] at h
    simp only [F,inner_add_right,real_inner_smul_right,smul_eq_mul]
    linarith only [h]
  hom := by
    intro _ _ t ht z
    rw [F,F,norm_smul,Real.norm_of_nonneg ht,real_inner_smul_right,mul_sub]
  lower := fun _ _ z => (bounds z).1
  upper := fun _ _ z => (bounds z).2
  spatial := by intros; simp

abbrev Wall := Fin 3 × Bool

/-- Outward signed normal and cost per unit coordinate distance. -/
def price (d : Wall) : ℝ := if d.1 = 0 then (if d.2 then 2/5 else 8/5) else 4/5

def normal (d : Wall) : E := b + EuclideanSpace.single d.1
    (if d.2 then price d else -price d)

theorem positive (d : Wall) : 0 < price d := by
  unfold price
  split_ifs <;> norm_num

theorem unit_normal (d : Wall) : ‖normal d‖ = 1 := by
  rcases d with ⟨i,s⟩
  fin_cases i <;> cases s <;>
    norm_num [normal,b,price,EuclideanSpace.norm_eq,Fin.sum_univ_three,
      EuclideanSpace.single_apply,Real.norm_eq_abs,show (2:Fin 3) ≠ 0 by decide,
      show (2:Fin 3) ≠ 1 by decide]
  all_goals (split <;> norm_num); contradiction

theorem plane_formula (x : E) (d : Wall) :
    plane (LinearEquiv.refl ℝ E) b (normal d) (price d/2) x =
      price d * (1/2 - (if d.2 then x d.1 else -x d.1)) := by
  simp only [plane,normal,LinearEquiv.refl_apply,inner_add_left,
    EuclideanSpace.inner_single_left, RCLike.conj_to_real]
  split <;> ring

def poly : Polytope data.gauge Wall where
  T := LinearEquiv.refl ℝ E
  b := b
  u := normal
  c := fun d => price d / 2
  constant := rfl
  metric := fun _ _ _ => rfl
  unit := unit_normal
  interior := by
    intro x
    change x ∈ box ↔ _
    simp only [plane_formula, mul_pos_iff_of_pos_left (positive _), sub_pos]
    constructor
    · intro hx d
      split
      · exact (hx d.1).2
      · linarith only [(hx d.1).1]
    · intro h j
      constructor
      · have hl : -x j < 1/2 := h (j,false)
        linarith
      · exact h (j,true)

theorem center_value : data.gauge.pathValue 0 = 1/5 := by
  have hx : (0:E) ∈ data.body.inside := zero_in
  have eq (d : Wall) : poly.branch 0 d = price d/2 := by
    change plane (LinearEquiv.refl ℝ E) b (normal d) (price d/2) 0 = _
    simp [plane]
  apply le_antisymm
  · have h := poly.below_branch hx (0,true)
    rw [eq] at h
    norm_num [price] at h
    exact h
  · obtain ⟨d,hd⟩ := poly.minimum hx
    rw [hd,eq]
    unfold price
    split_ifs <;> norm_num

theorem resolution {h : ℝ} (hh : 0 < h) : (Cartesian.automatic data.gauge hh).K = 16 := by
  change ⌈(4*(8/5)/(2/5):ℝ)⌉₊ = 16
  norm_num

/-- Uniform absolute error ≤ (224/5)h, without floating point. -/
theorem first_order {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let C := Cartesian.automatic data.gauge hh
    ∃ L U, Cartesian.ConstructedResult data.gauge data.interior_subadditive hh c
      data.gauge.pathValue L U ∧ ∀ i, C.active i →
      |U i - data.gauge.pathValue (C.pos i)| ≤ (224/5)*h := by
  obtain ⟨L,U,res,herr⟩ := cartesian_polytope_3d data poly hh c
  refine ⟨L,U,res,?_⟩
  intro i hi
  apply (herr i hi).trans
  rw [resolution hh]
  have hk : Fintype.card Wall = 6 := by simp [Wall]
  rw [hk]
  norm_num only [Nat.cast_ofNat]
  have hs : Real.sqrt 3 ≤ 7/4 := Real.sqrt_le_iff.mpr (by norm_num)
  have hl := Real.log_le_sub_one_of_pos (by norm_num : (0:ℝ) < 6)
  have hm : max (Real.sqrt 3*16) (4*Real.log 6) ≤ 28 :=
    max_le (by linarith only [hs]) (by linarith only [hl])
  change (8/5) * h * max _ _ ≤ _
  exact (mul_le_mul_of_nonneg_left hm (by positivity : (0:ℝ) ≤ 8/5*h)).trans_eq (by ring)

end
end Finsler.SoftMin.DriftCube
