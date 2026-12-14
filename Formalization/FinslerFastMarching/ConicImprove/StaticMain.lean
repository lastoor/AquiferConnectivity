import ConicImprove.StaticCone
import ConicImprove.StaticGrid
import RegularImprove.SharpSwitch

/-!
# End-to-end anisotropic conic exit: adaptive and uniform grids

The adaptive result uses the original, non-reversible control problem as
the target. No exact solution, viscosity property, stencil, discretization
or bucket range is supplied by the caller. It instantiates the *same*
run and operation model as `Regular.switched_3d`. Counts are for marching
on supplied faces and incidences, with c charged for an exact real face
minimum. They do not include constructing the fan or a bit-cost model.

For hybrid fans the label overestimate is ≤ b, and the underestimate
≤ b log(1+1/b), b = 23h (6h in the moderate regime). In particular the
error constants are independent of the elongation k. This sharper
comparison uses the geometry of the example, not just Hausdorff
regularity of its velocity sets.
-/

namespace Finsler.Completion.Ellipsoid
open scoped InnerProductSpace
open Finsler.Regular Finsler.RegularError Finsler.Accuracy Finsler.Regular.Triangles
noncomputable section

/-- Every sharp certified fan has the corner-cost cap, including when
the dyadic fallback is not selected. -/
theorem sharp_cap (B : SharpGrid) :
    StepCap B.grid B.input.gauge (B.input.M * (23*B.h)) := by
  intro i hi a ha j
  change B.input.F (B.pos i) (B.pos (B.neighbor i a.1 j) - B.pos i) ≤ _
  rw [B.displacement hi ha.1,B.input.hom (B.pos i) (B.grid.mem hi) B.h B.positive.le]
  exact (mul_le_mul_of_nonneg_left ((B.cert hi).cost _ ha.1 j) B.positive.le).trans_eq
    (by ring)

namespace Shape
variable (D : Shape) {h : ℝ}

def mesh (hh : 0 < h) := hybridMesh D.data hh

theorem mesh_ratio (hh : 0 < h) : (D.mesh hh).κ = D.k := D.ratio

theorem mesh_M (hh : 0 < h) : (D.mesh hh).input.M = 1 := by
  change (1:ℝ)/1 = 1; norm_num

/-- Both signs, measured against the uncompleted integral-control infimum. -/
def Error (hh : 0 < h) (U : (D.mesh hh).Site → ℝ) (b : ℝ) : Prop :=
  ∀ i, (D.mesh hh).active i →
    U i - D.field.exit ((D.mesh hh).pos i) ≤ b ∧
    D.field.exit ((D.mesh hh).pos i) - U i ≤ b * Real.log ((1+b)/b)

theorem error (hh : 0 < h) {U : (D.mesh hh).Site → ℝ}
    (sol : (D.mesh hh).grid.Solves (D.mesh hh).input.gauge U) :
    D.Error hh U (23*h) := by
  have hcap := sharp_cap (D.mesh hh)
  rw [D.mesh_M hh,one_mul] at hcap
  exact cost_error (D:=D) (D.mesh hh).fan sol (by positivity : 0 < 23*h) hcap

theorem moderate_error (hh : 0 < h) {U : (D.mesh hh).Site → ℝ}
    (sol : (D.mesh hh).grid.Solves (D.mesh hh).input.gauge U)
    (sel : Hybrid.Selected (D.mesh hh)) (ok : Hybrid.moderate D.k) :
    D.Error hh U (6*h) := by
  rw [← D.mesh_ratio hh] at ok
  have hcap := sel.step_cost ok
  rw [D.mesh_M hh,one_mul] at hcap
  exact cost_error (D:=D) (D.mesh hh).fan sol (by positivity : 0 < 6*h) hcap

/-- The queue needs a cap on the labels, not the length of the long axis.
Use 1 + 23h, since the exact exit value is ≤ 1 everywhere. -/
theorem cap (hh : 0 < h) {U : (D.mesh hh).Site → ℝ}
    (sol : (D.mesh hh).grid.Solves (D.mesh hh).input.gauge U) (i : (D.mesh hh).Site) :
    U i ≤ (D.mesh hh).cap (1+22*h) := by
  rw [SharpGrid.cap,D.mesh_M hh,one_mul]
  by_cases hi : (D.mesh hh).active i
  · have hv := (D.error hh sol i hi).1
    rw [D.exit_eq,D.value_on (show (D.mesh hh).pos i ∈ D.domain.inside from hi)] at hv
    change U i ≤ 1+22*h+h
    linarith only [hv,norm_nonneg (D.A ((D.mesh hh).pos i))]
  · rw [sol.terminal i hi]
    change (0:ℝ) ≤ 1+22*h+h; positivity

theorem replay (hh : 0 < h) {c : ℕ} {L : List (D.mesh hh).Site} {U : (D.mesh hh).Site → ℝ}
    (r : (D.mesh hh).Result c L U) (l : List (D.mesh hh).Site) (v : (D.mesh hh).Site → ℝ) :
    (D.mesh hh).sampled (1+22*h) l v ↔
      (D.mesh hh).P.Run (D.mesh hh).interior 0 l v :=
  Blocks.replay (D.mesh hh).fan (D.mesh hh).layout (D.mesh hh).valid r.result.execution
    (D.cap hh r.result.solves) l v

theorem bucket_range (hh : 0 < h) {U : (D.mesh hh).Site → ℝ}
    (sol : (D.mesh hh).grid.Solves (D.mesh hh).input.gauge U) (i : (D.mesh hh).Site) :
    let B := D.mesh hh
    0 ≤ bucket (B.h*(B.input.m/32)) (U i) ∧
      bucket (B.h*(B.input.m/32)) (U i) < (B.costBins (1+22*h) : ℤ) := by
  let B := D.mesh hh
  have hgap : 0 < B.h*(B.input.m/32) := B.fan.gap_pos
  have hr := bins_exact hgap (sol.nonneg i) (D.cap hh sol i)
  have heq : B.cap (1+22*h) / (B.h*(B.input.m/32)) =
      32*(B.input.M/B.input.m)*(1+(1+22*h)/B.h) := by
    have hm := B.input.mpos
    have hb := B.positive
    unfold SharpGrid.cap
    field_simp
    ring
  change 0 ≤ bucket (B.h*(B.input.m/32)) (U i) ∧
    bucket (B.h*(B.input.m/32)) (U i) < (B.costBins (1+22*h) : ℤ)
  rwa [bins,heq] at hr

theorem cost (hh : 0 < h) {c : ℕ} {L : List (D.mesh hh).Site} {U : (D.mesh hh).Site → ℝ}
    (r : (D.mesh hh).Result c L U) :
    let B := D.mesh hh
    (B.switched L c (1+22*h) : ℝ) ≤ B.interior.card * Real.sqrt D.k * (106+1408*h) +
      4 * (B.fan.faceCount B.interior : ℝ) * (3+c) := by
  have hb : Metric.ball (0:E) (2*(1/2)) ⊆ (D.mesh hh).input.Ω := by
    rw [show (2:ℝ)*(1/2) = 1 by norm_num]
    exact D.contained
  have he := r.switch_upper (by norm_num : (0:ℝ) < 1/2)
    (by positivity : (0:ℝ) ≤ 1+22*h) hb
  rw [D.mesh_ratio hh,show (10:ℝ) + 32*(1+(1+22*h)/(1/2)) = 106+1408*h by ring] at he
  exact he

/-- **Static conic end-to-end theorem.** The same run uses a legal bounded
queue, has a linear-in-sites price for fixed k and c under refinement,
and satisfies a logarithmic error bound uniform in k. The count is for
the selected hybrid faces, not an asymptotic prescription to use the
shell construction at moderate anisotropy. -/
theorem hybrid_3d (hh : 0 < h) (c : ℕ) :
    let B := D.mesh hh
    D.field.exit = B.input.gauge.pathValue ∧
    ∃ L U, B.Switched c L U ∧ D.Error hh U (23*h) ∧
      (D.k ≤ 2000000000 → D.Error hh U (6*h)) ∧
      (∀ i, 0 ≤ bucket (B.h*(B.input.m/32)) (U i) ∧
        bucket (B.h*(B.input.m/32)) (U i) < (B.costBins (1+22*h) : ℤ)) ∧
      B.sampled (1+22*h) L U ∧
      (B.fan.faceCount B.interior : ℝ) ≤ B.interior.card * Hybrid.budget D.k ∧
      (B.switched L c (1+22*h) : ℝ) ≤ B.interior.card * Real.sqrt D.k * (106+1408*h) +
        4 * (B.fan.faceCount B.interior : ℝ) * (3+c) := by
  obtain ⟨L,U,r⟩ := switched_3d D.data hh c
  have hr : (D.mesh hh).Switched c L U := r
  have hc := hr.count
  rw [D.mesh_ratio hh] at hc
  exact ⟨D.path_eq,L,U,hr,D.error hh hr.result.result.solves,
    fun hk => D.moderate_error hh hr.result.result.solves hr.selected
      (Hybrid.moderate_two_billion D.pos.le hk),
    D.bucket_range hh hr.result.result.solves,
    (D.replay hh hr.result L U).mpr hr.result.result.execution,hc,D.cost hh hr.result⟩

/-- The independent uniform-grid estimate. For n = ceil(4k) the reference
radius term is 3 n h but the transverse parameter t is at most h/8.
See `Barrier.loss_formula`: only 2t multiplies the logarithm. -/
theorem uniform_3d (hh : 0 < h) (c : ℕ) :
    let B := Cartesian.automatic D.Q hh
    ∃ L U, Cartesian.ConstructedResult D.Q
      (fun x _ => gauge_fill_subadd (D.field.K x) zero_lt_one) hh c D.field.exit L U ∧
    ∀ i, B.active i →
      U i - D.field.exit (B.pos i) ≤ B.radius ∧
      D.field.exit (B.pos i) - U i ≤ Barrier.loss (3*B.K*h) (h/8) := by
  let B := Cartesian.automatic D.Q hh
  obtain ⟨L,U,r⟩ := (D.static_3d hh c).2.2
  refine ⟨L,U,r,?_⟩
  have hq : 0 < h/(8*D.k) := div_pos hh (mul_pos (by norm_num) D.pos)
  have hK : 0 < (B.K:ℝ) := by exact_mod_cast B.Kpos
  have hs : 4*D.k ≤ B.K := by
    have he := Cartesian.resolved D.Q hh
    change 4*((1:ℝ)/1) ≤ (1/D.k)*B.K at he
    rw [div_one,mul_one,one_div,inv_mul_eq_div,le_div_iff₀ D.pos] at he
    exact he
  have hq' : B.h/(2*B.K) ≤ h/(8*D.k) := by
    apply div_le_div_of_nonneg_left hh.le (mul_pos (by norm_num) D.pos)
    linarith only [hs]
  have he : Real.sqrt 3 * B.grid.δ = 3*B.K*h := by
    change Real.sqrt 3 * (h*(Real.sqrt 3 * B.K)) = _
    have h3 := Real.mul_self_sqrt (by norm_num : (0:ℝ) ≤ 3)
    linarith only [congrArg (fun z => z*(B.K:ℝ)*h) h3]
  have quality : Quality B.grid (h/(8*D.k)) (3*B.K*h) := by
    rw [← he]
    intro i hi a ha
    obtain ⟨S⟩ := cartesian_quality B i hi a ha
    exact ⟨{ S with spread := S.spread.trans (mul_le_mul_of_nonneg_right hq' (norm_nonneg _)) }⟩
  intro i hi
  have ht := transverse_lower r.result.solves (by positivity) hq.le quality i hi
  rw [show D.k*(h/(8*D.k)) = h/8 by have hk := D.pos; field_simp; ring] at ht
  exact ⟨upper_compare r.result.solves B.radius_pos.le
    (fun i hi a ha j => (D.shrink _).trans (B.grid.offset_le i hi a ha j)) i hi,ht⟩

end Shape
end
end Finsler.Completion.Ellipsoid
