import RegularImprove.SharpTrace
import RegularImprove.SharpHybrid

/-!
# The κ versus N switch

When N ≥ κ, density alone pays for the exact bucket scan. Otherwise each
blocked extraction costs O(√N) and hence O(√κ). Both modes reproduce the
same legal run and the same labels. The cost of constructing the supplied
faces, reverse lists, and their geometric data is not included.
-/
noncomputable section
namespace Finsler.Regular
open Finsler.Geometry Finsler.RegularError Finsler.StencilCount Triangles
open scoped Classical InnerProductSpace

namespace Blocks
variable {I J : Type*} [DecidableEq I]

theorem batch_exact (A : Finset I) (faces : I → Finset J) :
    (batch A faces).card = ∑ i ∈ A, (faces i).card := by
  unfold batch
  rw [Finset.card_biUnion]
  · apply Finset.sum_congr rfl
    intro i _
    exact Finset.card_image_of_injective _ (fun _ _ he => congrArg Prod.snd he)
  · intro i _ j _ hij
    apply Finset.disjoint_left.mpr
    intro e hi hj
    obtain ⟨a,_,rfl⟩ := Finset.mem_image.mp hi
    obtain ⟨b,_,he⟩ := Finset.mem_image.mp hj
    exact hij (congrArg Prod.fst he.symm)

end Blocks

namespace SharpGrid
variable (B : SharpGrid)

def κ := B.input.M / B.input.m
theorem κ_ge : 1 ≤ B.κ := (one_le_div B.input.mpos).mpr B.input.order
theorem sqrt_ge : 1 ≤ Real.sqrt B.κ := Real.one_le_sqrt.mpr B.κ_ge

def P := march B.grid B.input.gauge (bucket (B.h*(B.input.m/32)))
def cap (w : ℝ) := B.input.M * (w+B.h)
def layout : Blocks.Layout B.P.interior (Blocks.width B.interior.card) :=
  Classical.choice (Blocks.layout B.interior)

theorem valid : B.P.Valid := B.fan.valid (bucket_priority B.fan.gap_pos)

def sampled (w : ℝ) (L : List B.Site) (U : B.Site → ℝ) : Prop :=
  Blocks.Trace B.fan B.layout (B.cap w) B.interior 0
    (Blocks.start B.fan B.layout 0 (B.cap w)) L U

def switched (L : List B.Site) (c : ℕ) (w : ℝ) : ℕ :=
  if B.κ ≤ (B.interior.card : ℝ) then B.events L c w else Blocks.work B.fan B.layout L c

theorem dense_scan {x : E} {ρ w : ℝ} (hr : 0 < ρ) (hw : 0 ≤ w)
    (hb : Metric.ball x (2*ρ) ⊆ B.input.Ω) (hn : B.κ ≤ (B.interior.card : ℝ)) :
    (B.costBins w : ℝ) ≤ (1 + 32 * Real.sqrt B.κ * (1 + w/ρ)) * B.interior.card := by
  have hh := B.positive
  have hk := B.κ_ge
  have hp := zero_le_one.trans hk
  have hk' := B.sqrt_ge
  have hs := Real.sq_sqrt hp
  have hN := hk.trans hn
  have h1 : Real.sqrt B.κ ≤ (B.interior.card : ℝ) := by nlinarith only [hk',hs,hn]
  have h2 : (ρ/B.h)^2 ≤ (B.interior.card : ℝ) := by
    rcases le_total B.h ρ with h|h
    · apply le_trans _ (B.volume_lower hr hb h)
      exact pow_le_pow_right₀ ((one_le_div hh).mpr h) (by decide)
    · apply le_trans _ hN
      exact pow_le_one₀ (by positivity) ((div_le_one hh).mpr h)
  have h3 : Real.sqrt B.κ * (ρ/B.h) ≤ (B.interior.card : ℝ) := by
    nlinarith only [h2,hs,hn,sq_nonneg (Real.sqrt B.κ - ρ/B.h)]
  have ht : Real.sqrt B.κ * (1+w/B.h) ≤ (1+w/ρ) * B.interior.card := by
    rw [show w/B.h = w/ρ*(ρ/B.h) by field_simp]
    linarith only [h1,mul_le_mul_of_nonneg_left h3 (div_nonneg hw hr.le)]
  have ht' := mul_le_mul_of_nonneg_left ht (Real.sqrt_nonneg B.κ)
  rw [← mul_assoc,Real.mul_self_sqrt hp] at ht'
  have hf := Nat.floor_le (by positivity : 0 ≤ 32 * B.κ * (1+w/B.h))
  unfold costBins
  rw [Nat.cast_add,Nat.cast_one]
  change (⌊32 * B.κ * (1+w/B.h)⌋₊ : ℝ) + 1 ≤ _
  linarith only [ht',hf,hN]

variable {B : SharpGrid} {c : ℕ} {L : List B.Site} {U : B.Site → ℝ}

theorem Result.cap_bound (r : B.Result c L U) {α w : ℝ} (hw : 0 ≤ w)
    (range : ∀ z ∈ B.input.Ω, α ≤ z 0 ∧ z 0 ≤ α + w) (i : B.Site) : U i ≤ B.cap w :=
  axial_cap r.result.solves (B.axis_given_range range) B.positive hw i

theorem Result.block_replay (r : B.Result c L U) {α w : ℝ} (hw : 0 ≤ w)
    (range : ∀ z ∈ B.input.Ω, α ≤ z 0 ∧ z 0 ≤ α + w) (l : List B.Site) (v : B.Site → ℝ) :
    B.sampled w l v ↔ B.P.Run B.interior 0 l v :=
  Blocks.replay B.fan B.layout B.valid r.result.execution (r.cap_bound hw range) l v

/-- The dense-mode array fits every *retained tentative* key as well,
not just the final labels. Above-cap keys may be discarded by
Problem.Pick.capped_iff without losing a permitted pick. -/
theorem Result.live_bins (r : B.Result c L U) {w : ℝ} {W : Finset B.Site} {g : B.Site → ℝ}
    (sol : B.P.Solves W g U) {i : B.Site} (hi : i ∈ W) {t : ℝ}
    (ht : Key (Blocks.costs B.grid B.input.gauge W g (B.cap w) i) (some t)) :
    0 ≤ bucket (B.h*(B.input.m/32)) t ∧
      bucket (B.h*(B.input.m/32)) t < (B.costBins w : ℤ) := by
  have hgap : 0 < B.h*(B.input.m/32) := B.fan.gap_pos
  have he := Blocks.tentative_range B.valid sol hi ht
  have hb := bins_exact hgap ((r.result.solves.nonneg i).trans he.1) he.2
  have heq : B.cap w / (B.h*(B.input.m/32)) = 32*(B.input.M/B.input.m)*(1+w/B.h) := by
    have hm := B.input.mpos
    have hh := B.positive
    unfold cap
    field_simp
    ring
  rwa [bins,heq] at hb

theorem Result.switch_lower (r : B.Result c L U) (w : ℝ) :
    B.interior.card + B.fan.faceCount B.interior * (1+c) ≤ B.switched L c w := by
  unfold switched
  split
  · unfold events Triangles.work
    have h : L.length = B.interior.card := r.result.write_once.2.2
    rw [h]
    exact le_trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.le_add_right _ _)) _)
      (Nat.le_add_right _ _)
  · unfold Blocks.work
    rw [Finset.length_toList,Blocks.batch_exact]
    have hl : B.interior.card ≤ B.interior.card * (1 + Blocks.width B.interior.card) :=
      Nat.le_mul_of_pos_right _ (by omega)
    have hf := Nat.mul_le_mul_left (B.fan.faceCount B.interior) (by omega : 1+c ≤ 3+c)
    exact le_trans (Nat.add_le_add hl hf) (Nat.le_add_right _ _)

end SharpGrid
end Finsler.Regular
end
