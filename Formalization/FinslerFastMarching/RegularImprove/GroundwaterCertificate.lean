import RegularImprove.GroundwaterMarch
import RegularImprove.ExecuteRandersGrid

/-!
# Rational label checks for the velocity-defined groundwater gauge

The only per-face fidelity obligation compares submitted rational vectors
and signed labels with explicit expressions in the supplied velocity.
No free choice of metric, Bellman residual, or optimizer is assumed.
Site/face completeness, boundary values and rounding allowances still
require independent validation for any external implementation.
-/
noncomputable section
namespace Finsler.Groundwater.Flow
open Finsler.RegularError Finsler.Regular Finsler.Accuracy Finsler.StencilCount
open Finsler.Execute.Randers
open scoped InnerProductSpace
variable (W : Flow) (S : Shape)

def transform (x : E) : E →ₗ[ℝ] E where
  toFun v := ‖W.V x‖⁻¹ • S.A (W.e x) v
  map_add' v w := by rw [S.A_add, smul_add]
  map_smul' t v := by rw [S.A_smul, smul_comm]; rfl

def drift (x : E) := (S.c / ‖W.V x‖) • W.e x

theorem randers (x v : E) :
    W.F S x v = ‖W.transform S x v‖ - ⟪W.drift S x,v⟫_ℝ := by
  change (‖S.A (W.e x) v‖ - S.c * ⟪W.e x,v⟫_ℝ) / ‖W.V x‖ =
    ‖‖W.V x‖⁻¹ • S.A (W.e x) v‖ - ⟪W.drift S x,v⟫_ℝ
  rw [drift, real_inner_smul_left, norm_smul, Real.norm_of_nonneg (by positivity)]
  ring

/-- The geometric minimum displacement holds for every real barycentric weight. -/
theorem min_step (B : SharpGrid) :
    ∀ i, B.grid.active i → ∀ a, B.grid.admissible i a → B.h ≤ ‖B.grid.w i a‖ := by
  intro i hi a ha
  obtain ⟨n,hn,_,proj,_⟩ := (B.cert hi).normal _ ha.1 _ B.positive
  apply B.grid.step_bound hi ha hn
  intro j
  change B.h ≤ ⟪n,B.pos (B.neighbor i a.1 j) - B.pos i⟫_ℝ
  rw [B.displacement hi ha.1]
  exact proj j

variable {h : ℝ} (hh : 0 < h)
abbrev mesh := hybridMesh (W.data S) hh
abbrev table := Submission (W.mesh S hh).Site Snap.Record

structure Matches (A : W.table S hh) : Prop where
  sites : ∀ i, (W.mesh S hh).active i ↔ i ∈ A.interior
  faces : ∀ i, (W.mesh S hh).active i → ∀ f,
    f ∈ (W.mesh S hh).fan.faces i ↔ f ∈ A.faces i
  zero : ∀ i, ¬ (W.mesh S hh).active i → A.V i = 0
  vertices : ∀ i, (W.mesh S hh).active i → ∀ f ∈ (W.mesh S hh).fan.faces i, ∀ j,
    let B := W.mesh S hh
    let z := B.grid.z i (f,0) j
    let x := B.pos i
    ‖vec ((A.data i f).y j) - W.transform S x z‖ +
      |((A.data i f).d j : ℝ) - (A.V (B.grid.next i (f,0) j) - ⟪W.drift S x,z⟫_ℝ)| ≤
        (A.slack i f : ℝ)

theorem faithful {A : W.table S hh} (H : W.Matches S hh A) :
    A.Faithful (W.mesh S hh).fan := by
  refine ⟨H.sites,H.faces,H.zero,?_⟩
  intro i hi
  let x := (W.mesh S hh).pos i
  exact ⟨W.transform S x, W.drift S x, W.randers S x, H.vertices i hi⟩

/-- An independently checked numerical allowance added to the variable
two-sided bound. This verifies submitted values, not how they were produced. -/
theorem certified {A : W.table S hh} (H : W.Matches S hh A) (ha : A.audit = true)
    (small : (A.residual:ℝ) < (1/W.hi)*h) (moderate : W.κ S ≤ 2000000000) :
    let B := W.mesh S hh
    ∀ i, B.active i →
      |A.V i - B.input.gauge.pathValue (B.pos i)| ≤
        (A.residual:ℝ) / (B.input.m*h) * (B.input.M * B.input.body.r + B.input.M * B.grid.δ)
        + (B.input.M * Hybrid.reach B + Hybrid.varying B) := by
  let B := W.mesh S hh
  obtain ⟨L,U,r,hk,_⟩ := W.switched_3d S hh 0
  have ok := Hybrid.moderate_two_billion (zero_le_one.trans B.κ_ge) (hk.trans_le moderate)
  dsimp only
  intro i hi
  exact Submission.certified_path_error r.result.result.solves (W.faithful S hh H) ha hh
    (min_step B) small hi ((r.accuracy ok).variable_field i hi)

end Finsler.Groundwater.Flow
end
