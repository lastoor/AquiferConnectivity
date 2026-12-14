import RegularImprove.SharpPolicy
import RegularImprove.SharpAccuracy

/-!
# Uniform joint marching complexity in N and κ

The broad upper bound below holds for all positive spacings, with no
coupling condition between anisotropy and resolution. Its constant depends
on the domain via the ratio w/ρ, for an axial width w and a contained ball
of radius 2ρ. The tighter mixed budget is also exposed.

Work = direct-address oracle events on supplied faces and reverse incidence;
a face minimization costs c, the remaining charged events are constant-cost
operations. This is not a bound on setup, real arithmetic implementation,
or reducing Lean's declarative finite sets to normal form.
-/
noncomputable section
namespace Finsler.Regular
open Finsler.Geometry Finsler.RegularError Finsler.StencilCount Triangles
open scoped Classical ContDiff

theorem Hybrid.moderate_two_billion {κ : ℝ} (hk : 0 ≤ κ) (hs : κ ≤ 2000000000) :
    Hybrid.moderate κ := by
  apply Hybrid.moderate_of_small hk
  rw [Real.sqrt_le_iff]
  constructor
  · exact div_nonneg Snap.shellFactor_pos.le (by norm_num)
  · exact hs.trans (by norm_num [Snap.shellFactor])

namespace SharpGrid
variable {B : SharpGrid} {c : ℕ} {L : List B.Site} {U : B.Site → ℝ}

/-- Face-sensitive bound, so small actual stencils are not charged at
the worst-case bound. -/
theorem Result.switch_upper (r : B.Result c L U) {x : E} {ρ w : ℝ}
    (hr : 0 < ρ) (hw : 0 ≤ w) (hb : Metric.ball x (2*ρ) ⊆ B.input.Ω) :
    (B.switched L c w : ℝ) ≤ (B.interior.card : ℝ) * Real.sqrt B.κ *
      (10 + 32*(1+w/ρ)) + 4 * (B.fan.faceCount B.interior : ℝ) * (3+c) := by
  have hN : 0 ≤ (B.interior.card : ℝ) := by positivity
  have hF : 0 ≤ (B.fan.faceCount B.interior : ℝ) := by positivity
  have hs := le_mul_of_one_le_right hN B.sqrt_ge
  have hq := mul_nonneg (mul_nonneg hN (Real.sqrt_nonneg B.κ)) (div_nonneg hw hr.le)
  unfold switched
  split
  next hd =>
    have hscan := B.dense_scan hr hw hb hd
    have hu : (B.events L c w : ℝ) ≤ (B.interior.card : ℝ) +
        4 * (B.fan.faceCount B.interior : ℝ) * (1+c) + B.costBins w := by
      exact_mod_cast (B.fan.work_bounds r.result.execution c (B.costBins w)).2
    linarith only [hu,hscan,hs,hN,hF]
  next hd =>
    have hc : (Blocks.width B.interior.card : ℝ) ≤ 2 * Real.sqrt B.κ := by
      have hle := Real.sqrt_le_sqrt (le_of_not_ge hd)
      linarith only [hle,Blocks.width_small B.interior.card,B.sqrt_ge]
    have hu : (Blocks.work B.fan B.layout L c : ℝ) ≤ (B.interior.card : ℝ) *
        (2 + 4 * (Blocks.width B.interior.card : ℝ)) +
        4 * (B.fan.faceCount B.interior : ℝ) * (3+c) := by
      exact_mod_cast (Blocks.work_bounds B.fan B.layout r.result.execution c).2
    linarith only [hu,mul_le_mul_of_nonneg_left hc hN,hs,hN,hq]

/-- All statements concern one physical grid and one run. The dense array
is used only when κ ≤ N. The block queue is equivalent for any κ and N. -/
structure Switched (B : SharpGrid) (c : ℕ) (L : List B.Site) (U : B.Site → ℝ) : Prop where
  result : B.Result c L U
  selected : Hybrid.Selected B
  count : (B.fan.faceCount B.interior : ℝ) ≤
    (B.interior.card : ℝ) * Hybrid.budget B.κ
  accuracy : Hybrid.moderate B.κ → Hybrid.Estimate B U
  lower : ∀ w, B.interior.card + B.fan.faceCount B.interior * (1+c) ≤ B.switched L c w
  schedule : ∀ α w : ℝ, 0 ≤ w → (∀ z ∈ B.input.Ω, α ≤ z 0 ∧ z 0 ≤ α+w) →
    (∀ i, 0 ≤ bucket (B.h*(B.input.m/32)) (U i) ∧
      bucket (B.h*(B.input.m/32)) (U i) < (B.costBins w : ℤ)) ∧
    B.sampled w L U ∧
    (∀ l v, B.sampled w l v ↔ B.P.Run B.interior 0 l v)
  joint : ∀ (x : E) (ρ α w : ℝ), 0 < ρ → 0 ≤ w →
    Metric.ball x (2*ρ) ⊆ B.input.Ω → (∀ z ∈ B.input.Ω, α ≤ z 0 ∧ z 0 ≤ α+w) →
    (B.switched L c w : ℝ) ≤ (B.interior.card : ℝ) * Real.sqrt B.κ *
      (10 + 32*(1+w/ρ) + 4 * Snap.shellFactor * (3+c))

theorem Result.pack (r : B.Result c L U) (s : Hybrid.Selected B) : B.Switched c L U := by
  refine ⟨r,s,s.count,fun ok => s.estimate ok r.result.solves,r.switch_lower,?_,?_⟩
  · intro α w hw hr
    have h := r.block_replay hw hr
    exact ⟨(r.scan α w hw hr).1,(h L U).mpr r.result.execution,h⟩
  · intro x ρ α w hr hw hb _
    have hf : (B.fan.faceCount B.interior : ℝ) ≤
        (B.interior.card : ℝ) * (Snap.shellFactor * Real.sqrt B.κ) :=
      s.count.trans (mul_le_mul_of_nonneg_left (min_le_right _ _) (Nat.cast_nonneg _))
    have h := mul_le_mul_of_nonneg_right hf (by positivity : (0:ℝ) ≤ 3+c)
    linarith only [r.switch_upper hr hw hb,h]

theorem Switched.lower_on_packed (r : B.Switched c L U) {k : ℝ}
    (hard : ∀ x, Packed k (B.input.F x)) (w : ℝ) :
    (B.interior.card : ℝ) * (1 + Real.sqrt (k / 512) * (1 + c)) ≤ (B.switched L c w : ℝ) := by
  have h := mul_le_mul_of_nonneg_right (B.face_lower hard) (by positivity : (0:ℝ) ≤ 1+c)
  have hl := Nat.cast_le (α := ℝ) |>.mpr (r.lower w)
  push_cast at hl
  linarith only [hl,h]

end SharpGrid

/-- No discrete solution, stencil, normalization, priority layout, or
scale-separation hypothesis is supplied. The event count is marching only.
Admissible width and ball exist by SharpGrid.has_range and
Data.has_spacing_threshold. -/
theorem switched_3d (H : Data) {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := hybridMesh H hh
    ∃ L U, B.Switched c L U := by
  obtain ⟨L,U,r,s,_⟩ := hybrid_3d H hh c
  exact ⟨L,U,r.pack s⟩

/-- Matching N√κ lower bound for full-direction causal triangular record
initializations. This is neither a lower bound for arbitrary PDE solvers
nor a statement that constructing the stencils is free. -/
theorem switched_worst_case {Ω : Set E} (hne : Ω.Nonempty) (hb : Bornology.IsBounded Ω)
    (ho : IsOpen Ω) (hc : Convex ℝ Ω) (κ : ℝ) (hk : 512 ≤ κ) :
    ∃ H : Data, H.Ω = Ω ∧ H.M / H.m = κ ∧ H.L = 0 ∧
      (∀ x y, H.F x = H.F y) ∧
      (∀ x v, v ≠ 0 → ContDiffAt ℝ ∞ (H.F x) v) ∧
      (∀ x, Packed κ (H.F x)) ∧
      ∀ (h : ℝ) (hh : 0 < h) (c : ℕ),
        let B := hybridMesh H hh
        ∃ L U, B.Switched c L U ∧
          (B.interior.card : ℝ) * Real.sqrt (κ / 512) ≤ (B.fan.faceCount B.interior : ℝ) ∧
          ∀ w, (B.interior.card : ℝ) * (1 + Real.sqrt (κ / 512) * (1 + c)) ≤
            (B.switched L c w : ℝ) := by
  obtain ⟨H,hΩ,hκ,hL,hF,hs,hard⟩ := packed_data hne hb ho hc κ hk
  refine ⟨H,hΩ,hκ,hL,hF,hs,hard,?_⟩
  intro h hh c
  let B := hybridMesh H hh
  obtain ⟨L,U,r⟩ := switched_3d H hh c
  exact ⟨L,U,r,B.face_lower hard,r.lower_on_packed hard⟩

end Finsler.Regular
end
