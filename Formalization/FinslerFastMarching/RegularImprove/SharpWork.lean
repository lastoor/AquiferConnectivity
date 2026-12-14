import RegularImprove.SharpSolve

/-!
# Resolving the bucket-scan term jointly in N and κ

The number of interior nodes dominates the volume of an inscribed lattice
cube. Thus the scan term κ(1 + w/h) is absorbed by N√κ for meshes satisfying
√κ ≤ (ρ/h)², where an open ball of radius 2ρ lies inside the domain.
This is a *supplied-stencil*, exact subface-oracle event count; no cost of
constructing a stencil or implementing a real oracle is charged here.
-/

noncomputable section
namespace Finsler.Regular.SharpGrid
open Finsler.Geometry Finsler.RegularError Triangles
open scoped Classical InnerProductSpace
variable (B : SharpGrid)

theorem volume_lower {x : E} {ρ : ℝ} (hr : 0 < ρ)
    (hb : Metric.ball x (2*ρ) ⊆ B.input.Ω) (hh : B.h ≤ ρ) :
    (ρ / B.h)^3 ≤ (B.interior.card : ℝ) := by
  have hc := B.node_lower hr hb hh B.interior (fun _ hi => mem_interior.mpr hi)
  have hcast : ((⌊ρ / B.h⌋₊ : ℝ) + 1)^3 ≤ (B.interior.card : ℝ) := by
    exact_mod_cast hc
  exact le_trans (pow_le_pow_left₀ (div_nonneg hr.le B.positive.le)
    (Nat.lt_floor_add_one (ρ / B.h)).le 3) hcast

theorem scan_joint {x : E} {ρ w : ℝ} (hr : 0 < ρ) (hw : 0 ≤ w)
    (hb : Metric.ball x (2*ρ) ⊆ B.input.Ω) (hh : B.h ≤ ρ)
    (hm : Real.sqrt (B.input.M / B.input.m) ≤ (ρ / B.h)^2) :
    (B.costBins w : ℝ) ≤
      (1 + 32 * Real.sqrt (B.input.M / B.input.m) * (1 + w/ρ)) * B.interior.card := by
  have hstep := B.positive
  have hm' := B.input.mpos
  have hM := lt_of_lt_of_le hm' B.input.order
  let κ := B.input.M / B.input.m
  have hk : 0 ≤ κ := div_nonneg hM.le hm'.le
  have hv := B.volume_lower hr hb hh
  have ha : 1 ≤ ρ / B.h := (one_le_div hstep).mpr hh
  have hn : 1 ≤ (B.interior.card : ℝ) :=
    le_trans (one_le_pow₀ ha) hv
  have hq : Real.sqrt κ * (ρ / B.h) ≤ (B.interior.card : ℝ) := by
    rw [pow_succ] at hv
    exact le_trans (mul_le_mul_of_nonneg_right hm (div_nonneg hr.le hstep.le)) hv
  have he : w / B.h = w / ρ * (ρ / B.h) := by field_simp
  have hw' : 1 + w / B.h ≤ (ρ / B.h) * (1 + w / ρ) := by
    rw [he]; linarith only [ha]
  have ht : 32 * κ * (1 + w / B.h) ≤
      32 * Real.sqrt κ * (1 + w / ρ) * B.interior.card := by
    calc
      _ = 32 * Real.sqrt κ * (Real.sqrt κ * (1 + w / B.h)) := by
        rw [← mul_assoc, mul_assoc (32:ℝ) (Real.sqrt κ), Real.mul_self_sqrt hk]
      _ ≤ 32 * Real.sqrt κ * (Real.sqrt κ * ((ρ / B.h) * (1 + w / ρ))) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_left hw' (Real.sqrt_nonneg _)) (by positivity)
      _ = 32 * Real.sqrt κ * (1 + w / ρ) * (Real.sqrt κ * (ρ / B.h)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hq (by positivity)
  have hfloor := Nat.floor_le (by positivity : 0 ≤ 32 * κ * (1 + w / B.h))
  unfold costBins
  rw [Nat.cast_add,Nat.cast_one]
  change (⌊32 * κ * (1 + w / B.h)⌋₊ : ℝ) + 1 ≤
    (1 + 32 * Real.sqrt κ * (1 + w / ρ)) * B.interior.card
  linarith only [hn,ht,hfloor]

/-- The same schedule and bucket cap as in the general result, now with
all dependence on anisotropy explicit in a single square-root factor.
The geometric factor depends only on the domain's width-to-inradius ratio. -/
theorem Result.joint_work {B : SharpGrid} {c : ℕ} {L : List B.Site} {U : B.Site → ℝ}
    (r : B.Result c L U) {x : E} {ρ α w : ℝ} (hr : 0 < ρ) (hw : 0 ≤ w)
    (hb : Metric.ball x (2*ρ) ⊆ B.input.Ω) (hh : B.h ≤ ρ)
    (hm : Real.sqrt (B.input.M / B.input.m) ≤ (ρ / B.h)^2)
    (range : ∀ z ∈ B.input.Ω, α ≤ z 0 ∧ z 0 ≤ α + w) :
    (∀ i, 0 ≤ bucket (B.h*(B.input.m/32)) (U i) ∧
      bucket (B.h*(B.input.m/32)) (U i) < (B.costBins w : ℤ)) ∧
    B.interior.card ≤ B.events L c w ∧
    (B.events L c w : ℝ) ≤ (B.interior.card : ℝ) * Real.sqrt (B.input.M / B.input.m) *
      (2 + 4 * 1865493510 * (1 + c) + 32 * (1 + w/ρ)) := by
  obtain ⟨hscan,hl,hu⟩ := r.scan α w hw range
  refine ⟨hscan,hl,?_⟩
  have hs := B.scan_joint hr hw hb hh hm
  have hk : 1 ≤ Real.sqrt (B.input.M / B.input.m) :=
    Real.one_le_sqrt.mpr ((one_le_div B.input.mpos).mpr B.input.order)
  have hk' := mul_le_mul_of_nonneg_left hk (Nat.cast_nonneg (α := ℝ) B.interior.card)
  linarith only [hu,hs,hk']

end Finsler.Regular.SharpGrid
end
