import RegularImprove.SoftMinExample
import Mathlib.Data.Complex.ExponentialBounds

/-!
# A nonvacuous finite-mesh bound for the drift cube

A cheap axial control gives an additional upper bound, useful on moderate
meshes even though it is not the bound used in the asymptotic theorem.
At 128 intervals per side, the uniform error is at most one third of
the true value at a specified interior grid point. No numerical values
from a run are used.
-/
namespace Finsler.SoftMin.DriftCube
open Finsler.RegularError Finsler.Regular Finsler.Geometry
open scoped InnerProductSpace
noncomputable section

theorem affine (x : E) (d : Wall) : poly.branch x d =
    price d * (1/2 - ⟪Cube.normal d.1 d.2,x⟫_ℝ) := by
  change plane (LinearEquiv.refl ℝ E) b (normal d) (price d/2) x = _
  rw [plane_formula]
  simp only [Cube.normal,EuclideanSpace.inner_single_left,RCLike.conj_to_real,Cube.sign]
  split <;> ring

theorem axis_price (d : Wall) :
    F (Cube.normal d.1 d.2) ≤ 5/4*price d ∧ 5/4*price d ≤ 2 := by
  rw [F,Cube.normal_unit]
  simp only [b, EuclideanSpace.inner_single_left,RCLike.conj_to_real,
    Cube.normal,Cube.sign,EuclideanSpace.single_apply,price]
  by_cases h : d.1 = 0
  · rw [h]; cases he : d.2 <;> norm_num
  · simp only [if_neg h,if_neg (Ne.symm h)]
    norm_num

theorem ceiling {x : E} (hx : x ∈ data.body.inside) : data.gauge.pathValue x ≤ 8/25 := by
  have h₁ := poly.below_branch hx (0,true)
  have h₂ := poly.below_branch hx (0,false)
  rw [affine] at h₁ h₂
  norm_num [price,Cube.normal,Cube.sign,EuclideanSpace.inner_single_left] at h₁ h₂
  linarith only [h₁,h₂]

/-- The axis action, although generally not optimal, never costs more than
5/4 of the affine decrease. The additive 2h pays for the final step. -/
theorem axial_upper (C : Cartesian data.body) {U : C.Site → ℝ}
    (s : C.grid.Solves data.gauge U) (k : C.Site) (hk : C.active k) :
    U k - data.gauge.pathValue (C.pos k) ≤ 2/25 + 2*C.h := by
  have hinside := (C.grid.inside_iff k).mp hk
  obtain ⟨d,hd⟩ := poly.minimum hinside
  let P := fun j => 5/4 * poly.branch (C.pos j) d + 2*C.h
  let V := fun j => max 0 (P j)
  have valid (i : C.Site) (hi : C.grid.active i) : 0 < 5/4 * poly.branch (C.pos i) d := by
    have h₀ : 0 < poly.branch (C.pos i) d :=
      (poly.interior _).mp ((C.grid.inside_iff i).mp hi) d
    exact mul_pos (by norm_num) h₀
  have agree (i : C.Site) (hi : C.grid.active i) : V i = P i :=
    max_eq_right (add_nonneg (valid i hi).le (mul_pos (by norm_num) C.hpos).le)
  have bound : U k ≤ V k := by
    apply C.grid.discrete_compare U V (fun i a => data.gauge.F (C.pos i) (C.grid.w i a))
      (fun _ hi _ ha => C.grid.cost_pos data.gauge hi ha)
      (fun i hi => ⟨(s.terminal i hi).le,le_max_left _ _⟩) s.sub _ k
    intro i hi
    obtain ⟨a,r,ha,hw,hz,_,hav⟩ := C.axial_action hi d.1 d.2
    refine ⟨a,ha,?_⟩
    let j := C.grid.next i a r
    let n := Cube.normal d.1 d.2
    have proj : ⟪n,C.pos j⟫_ℝ - ⟪n,C.pos i⟫_ℝ = C.h := by
      rw [← inner_sub_right, show C.pos j - C.pos i = C.h • n from hz,
        real_inner_smul_right,real_inner_self_eq_norm_sq,
        show ‖n‖ = 1 from Cube.normal_unit _ _]
      ring
    have drop : P j = P i - C.h*(5/4*price d) := by
      unfold P
      rw [affine,affine]
      unfold n at proj
      linarith only [congrArg (fun z => price d * z) proj]
    have safe : 0 ≤ P j := by
      rw [drop]
      unfold P
      linarith only [valid i hi,mul_le_mul_of_nonneg_left (axis_price d).2 C.hpos.le]
    rw [hav,agree i hi]
    change data.gauge.F (C.pos i) (C.grid.w i a) + max 0 (P j) ≤ P i
    rw [hw,data.gauge.hom (C.pos i) (C.grid.mem hi) _ C.hpos.le,max_eq_right safe,drop]
    change C.h * F n + _ ≤ _
    linarith only [mul_le_mul_of_nonneg_left (show F n ≤ 5/4 * price d from
      (axis_price d).1) C.hpos.le]
  rw [agree k hk] at bound
  unfold P at bound
  change data.gauge.pathValue (C.pos k) = poly.branch (C.pos k) d at hd
  rw [← hd] at bound
  have cap := ceiling hinside
  change data.gauge.pathValue (C.pos k) ≤ 8/25 at cap
  linarith only [bound,cap]

theorem log_six : Real.log 6 ≤ 2 := by
  rw [Real.log_le_iff_le_exp (by norm_num : (0:ℝ) < 6),
    show (2:ℝ) = 1 + 1 by norm_num, Real.exp_add]
  have h : (5/2:ℝ) ≤ Real.exp 1 := by linarith only [Real.exp_one_gt_d9]
  exact (by norm_num : (6:ℝ) ≤ (5/2)*(5/2)).trans
    (mul_le_mul h h (by norm_num) (Real.exp_pos _).le)

/-- A one-sided bound with no exterior radius factor. -/
theorem lower {h : ℝ} (hh : 0 < h) :
    let C := Cartesian.automatic data.gauge hh
    ∀ {U : C.Site → ℝ}, C.grid.Solves data.gauge U → ∀ k, C.active k →
    data.gauge.pathValue (C.pos k) - U k ≤ (64/5)*h := by
  intro C U s k hk
  let σ := 4*data.gauge.M*C.h
  let ℓ := fun j => poly.branch (C.pos j)
  have hσ : 0 < σ := mul_pos (mul_pos (by norm_num) data.gauge.Mpos) C.hpos
  have charts (i) (hi : C.grid.active i) :
      Nonempty (Chart C.grid data.gauge ℓ σ 0 i) :=
    ⟨poly.chart hi (cartesian_angle poly.T poly.b poly.metric C
      (Cartesian.resolved data.gauge hh) i hi)⟩
  have bound := underestimate s hσ le_rfl charts
    (fun i hn => poly.outer (fun hx => hn ((C.grid.inside_iff i).mpr hx)))
    k (poly.below_branch ((C.grid.inside_iff k).mp hk))
  have hw : Fintype.card Wall = 6 := by simp [Wall]
  rw [hw] at bound
  norm_num only [zero_mul,add_zero,div_one,Nat.cast_ofNat] at bound
  apply bound.trans
  exact (mul_le_mul_of_nonneg_left log_six hσ.le).trans_eq (by
    change (4*(8/5)*h)*2 = _; ring)

/-- The point (−1/4,0,0) belongs to the 128-interval mesh and has time 3/10. -/
def sample : E := EuclideanSpace.single 0 (-1/4)

theorem sample_in : sample ∈ data.body.inside := by
  change sample ∈ box
  intro j
  simp only [sample,EuclideanSpace.single_apply,Set.mem_Ioo]
  split <;> norm_num

theorem sample_value : data.gauge.pathValue sample = 3/10 := by
  apply le_antisymm
  · have h := poly.below_branch sample_in (0,true)
    rw [affine] at h
    norm_num [price,Cube.normal,Cube.sign,EuclideanSpace.inner_single_left,
      sample, EuclideanSpace.single_apply] at h
    simpa [sample,neg_div] using h
  · obtain ⟨d,hd⟩ := poly.minimum sample_in
    rw [hd,affine]
    simp only [price,Cube.normal,Cube.sign,EuclideanSpace.inner_single_left,
      RCLike.conj_to_real,sample,EuclideanSpace.single_apply]
    split_ifs <;> norm_num

theorem mesh_pos : (0:ℝ) < 1/128 := by norm_num

/-- A fully analytic bound for a concrete resolution. Normalizing by the
sampled maximum can only decrease this 1/3 ratio. The comparison is of
the sup error to one *common reference value*, not pointwise division. -/
theorem grid_128 (c : ℕ) :
    let C := Cartesian.automatic data.gauge mesh_pos
    ∃ L U, Cartesian.ConstructedResult data.gauge data.interior_subadditive mesh_pos c
      data.gauge.pathValue L U ∧ ∃ j, C.active j ∧ C.pos j = sample ∧
      data.gauge.pathValue (C.pos j) = 3/10 ∧ ∀ i, C.active i →
      |U i - data.gauge.pathValue (C.pos i)| ≤ data.gauge.pathValue (C.pos j) / 3 := by
  intro C
  let z : Index3 := fun i => if i = 0 then -32 else 0
  have hz : C.point z = sample := by
    apply PiLp.ext
    intro j
    rw [Cartesian.point_apply,sample,EuclideanSpace.single_apply]
    change 1/128 * ((if j = 0 then -32 else 0 : ℤ):ℝ) = _
    split <;> norm_num
  obtain ⟨j,hj,he⟩ := C.all_interior z (hz.symm ▸ sample_in)
  have hsample : C.pos j = sample := by change C.point j.index = _; rw [he,hz]
  have val : data.gauge.pathValue (C.pos j) = 3/10 := by rw [hsample,sample_value]
  obtain ⟨L,U,res⟩ := regular_3d data mesh_pos c
  refine ⟨L,U,res,j,hj,hsample,val,?_⟩
  intro i hi
  rw [val,abs_le]
  have lo := lower mesh_pos res.result.solves i hi
  have up := axial_upper C res.result.solves i hi
  change data.gauge.pathValue (C.pos i) - U i ≤ (64/5)*(1/128) at lo
  change U i - data.gauge.pathValue (C.pos i) ≤ 2/25+2*(1/128) at up
  constructor <;> linarith only [lo,up]

end
end Finsler.SoftMin.DriftCube
