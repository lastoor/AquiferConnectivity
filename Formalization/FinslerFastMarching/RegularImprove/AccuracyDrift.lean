import RegularImprove.AccuracyDriftRays

/-!
# At 128 intervals, a certified 1/12 maximum error for the asymmetric cube

Use a calibrated primitive vertex for each plane on the upper side,
and the transverse chart estimate with the sharp continuum ceiling on
the lower side. No measured error or floating-point calculation enters.
-/
namespace Finsler.Accuracy.Drift
open Finsler.RegularError Finsler.Regular Finsler.Geometry Finsler.SoftMin.DriftCube
open scoped InnerProductSpace
noncomputable section

theorem face_choice {N : ℕ} (hN : 0 < N) (he : N = 16) (d : Wall) :
    ∃ f : Cube.Face N, ∃ t : ℝ, 0 < t ∧
      Cube.scale hN f 0 • Cube.point f 0 = t • normal d ∧
      t * F (normal d) ≤ 16/5 := by
  subst N
  let f := rayFace d
  have hden : Cube.scale hN f 0 ≤ (den d : ℝ) := by
    unfold Cube.scale
    exact_mod_cast Cube.scaleNat_min hN f 0 _ (lattice d)
  have hs := zero_lt_one.trans_le (Cube.scale_bounds hN f 0).1
  have hn : 0 ≤ F (normal d) := (mul_nonneg (by norm_num) (norm_nonneg _)).trans (bounds _).1
  refine ⟨f,Cube.scale hN f 0 * scaleGoal d,mul_pos hs (goal_pos d),?_,?_⟩
  · rw [show Cube.point f 0 = _ from point d,mul_smul]
  · rw [mul_assoc]
    exact (mul_le_mul_of_nonneg_right hden (mul_nonneg (goal_pos d).le hn)).trans (bill d)

variable (C : Cartesian data.body) (hk : C.K = 16)
include hk

theorem calibrated {i : C.Site} (hi : C.active i) (d : Wall) :
    ∃ a, C.grid.admissible i a ∧ ∃ j,
      (∀ V, C.grid.avg i a V = V j) ∧
      data.gauge.F (C.pos i) (C.grid.w i a) =
        poly.branch (C.pos i) d - poly.branch (C.pos j) d ∧
      data.gauge.F (C.pos i) (C.grid.w i a) ≤ 16/5 * C.h := by
  obtain ⟨f,t,ht,he,ht'⟩ := face_choice C.Kpos hk d
  let p : Weights := fun j => if j = 0 then 1 else 0
  let j := C.neighbor i f 0
  have hp : Simplex p := ⟨fun j => by simp [p]; split <;> norm_num, by simp [p]⟩
  have hz : C.pos j - C.pos i = (C.h*t) • normal d := by
    unfold j
    rw [C.displacement hi, Cube.offset, he,mul_smul]
  have hw : C.grid.w i (f,p) = C.pos j - C.pos i := by
    change (∑ l, p l • (C.pos (C.neighbor i f l) - C.pos i)) = _
    simp [p,ite_smul,j]
  refine ⟨(f,p),hp,j,?_,?_,?_⟩
  · intro V
    change (∑ l, p l * V (C.neighbor i f l)) = V j
    simp [p,ite_mul,j]
  · rw [hw, poly.change_branch]
    change F (C.pos j - C.pos i) =
      ⟪normal d,C.pos j - C.pos i⟫_ℝ - ⟪b,C.pos j - C.pos i⟫_ℝ
    rw [F,hz,norm_smul,Real.norm_of_nonneg (mul_pos C.hpos ht).le,real_inner_smul_right,
      real_inner_smul_right,real_inner_self_eq_norm_sq,unit_normal]
    ring
  · rw [hw,hz,data.gauge.hom (C.pos i) (C.grid.mem hi) _ (mul_pos C.hpos ht).le]
    change C.h * t * F (normal d) ≤ _
    rw [mul_assoc,mul_comm (16/5:ℝ)]
    exact mul_le_mul_of_nonneg_left ht' C.hpos.le

theorem calibrated_upper {U : C.Site → ℝ} (s : C.grid.Solves data.gauge U)
    (k : C.Site) (hi : C.active k) :
    U k - data.gauge.pathValue (C.pos k) ≤ 16/5 * C.h := by
  obtain ⟨d,hd⟩ := poly.minimum (show C.pos k ∈ data.body.inside from hi)
  let P := fun i => poly.branch (C.pos i) d + 16/5 * C.h
  let V := fun i => max 0 (P i)
  have valid (i : C.Site) (hj : C.grid.active i) : 0 < poly.branch (C.pos i) d :=
    (poly.interior _).mp ((C.grid.inside_iff i).mp hj) d
  have agree (i : C.Site) (hj : C.grid.active i) : V i = P i :=
    max_eq_right (add_nonneg (valid i hj).le (mul_pos (by norm_num) C.hpos).le)
  have ub : U k ≤ V k := by
    apply C.grid.discrete_compare U V (fun i a => data.gauge.F (C.pos i) (C.grid.w i a))
      (fun _ hj _ ha => C.grid.cost_pos data.gauge hj ha)
      (fun i hj => ⟨(s.terminal i hj).le,le_max_left _ _⟩) s.sub _ k
    intro i hj
    obtain ⟨a,ha,j,havg,hcost,hb⟩ := calibrated C hk hj d
    have safe : 0 ≤ P j := by
      unfold P
      linarith only [valid i hj,hcost,hb]
    refine ⟨a,ha,?_⟩
    rw [havg,agree i hj,show V j = P j from max_eq_right safe]
    dsimp only
    rw [hcost]
    unfold P
    linarith only
  rw [agree k hi] at ub
  unfold P at ub
  linarith only [ub,hd]

theorem transverse_lower {U : C.Site → ℝ} (s : C.grid.Solves data.gauge U)
    (hh : C.h = 1/128) (k : C.Site) (hi : C.active k) :
    data.gauge.pathValue (C.pos k) - U k ≤ 1/40 := by
  by_cases h : U k ≤ data.gauge.pathValue (C.pos k)
  · have hlim := h.trans (ceiling hi)
    have hq : 0 < C.h/(2*C.K) := by rw [hh,hk]; norm_num
    have e := lower_nodal s data.subadditive (cartesian_quality C)
      (mul_nonneg (Real.sqrt_nonneg _) C.grid.radius_pos.le) hq k hi
    apply e.trans
    change (0:ℝ)*(Real.sqrt 3*C.grid.δ)/(2/5)*U k + 2*Real.sqrt
      (((8/5:ℝ)^2/2 + 0*(8/5)/(2/5)*U k) * ((C.h/(2*C.K))*U k/(2*(2/5)))) ≤ 1/40
    rw [hh,hk,zero_mul,zero_div,zero_mul,zero_add,zero_mul,zero_div,zero_mul,add_zero]
    rw [mul_comm, ← le_div_iff₀ (by norm_num : (0:ℝ) < 2)]
    apply Real.sqrt_le_iff.mpr
    constructor
    · norm_num
    · norm_num
      linarith only [hlim]
  · exact (sub_nonpos.mpr (le_of_not_ge h)).trans (by norm_num)

omit hk in
theorem grid_128 (c : ℕ) :
    let B := Cartesian.automatic data.gauge mesh_pos
    ∃ L U, Cartesian.ConstructedResult data.gauge data.interior_subadditive mesh_pos c
      data.gauge.pathValue L U ∧ ∃ j, B.active j ∧ B.pos j = sample ∧
      data.gauge.pathValue (B.pos j) = 3/10 ∧ ∀ i, B.active i →
      |U i - data.gauge.pathValue (B.pos i)| ≤ data.gauge.pathValue (B.pos j) / 12 := by
  let B := Cartesian.automatic data.gauge mesh_pos
  obtain ⟨L,U,res,j,hj,hs,hv,_⟩ := SoftMin.DriftCube.grid_128 c
  refine ⟨L,U,res,j,hj,hs,hv,?_⟩
  intro i hi
  rw [hv,abs_le]
  have hu := calibrated_upper B (resolution mesh_pos) res.result.solves i hi
  have hl := transverse_lower B (resolution mesh_pos) res.result.solves rfl i hi
  change U i - data.gauge.pathValue (B.pos i) ≤ 16/5 * (1/128) at hu
  constructor <;> linarith only [hu,hl]

end
end Finsler.Accuracy.Drift
