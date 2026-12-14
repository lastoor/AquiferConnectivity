import Conic.Slab
import Mathlib.Analysis.Convex.Integral
import Mathlib.Topology.Algebra.Group.Pointwise

/-!
# Closed convex physical epigraphs and averaging of controls

At a fixed point, the map `F a = (b a, ell a)` has a compact range.
Affineness of the velocity and convexity of the running cost give the
weaker `Mixes` property used here. There is no need to integrate the
control parameter itself or choose a continuous inverse of `b`.
-/

noncomputable section
namespace Conic.Physical
open MeasureTheory Set
open scoped Pointwise
variable {E A Ω : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  {F : A → E × ℝ}

def epi (F : A → E × ℝ) : Set (E × ℝ) :=
  {z | ∃ a, (F a).1 = z.1 ∧ (F a).2 ≤ z.2}

def Mixes (F : A → E × ℝ) : Prop :=
  ∀ a b, ∀ p q : ℝ, 0 ≤ p → 0 ≤ q → p + q = 1 → ∃ c,
    (F c).1 = p • (F a).1 + q • (F b).1 ∧
    (F c).2 ≤ p * (F a).2 + q * (F b).2

omit [NormedSpace ℝ E] in
theorem closed (hc : IsCompact (range F)) : IsClosed (epi F) := by
  let V : Set (E × ℝ) := {z | z.1 = 0 ∧ 0 ≤ z.2}
  have hv : IsClosed V := (isClosed_eq continuous_fst continuous_const).inter
    (isClosed_le continuous_const continuous_snd)
  have heq : epi F = range F + V := by
    ext z
    constructor
    · rintro ⟨a, he, hle⟩
      refine ⟨F a, mem_range_self _, z - F a, ⟨?_, ?_⟩, add_sub_cancel _ _⟩
      · rw [Prod.fst_sub, he, sub_self]
      · exact sub_nonneg.mpr hle
    · rintro ⟨_, ⟨a, rfl⟩, w, ⟨hw₁, hw₂⟩, rfl⟩
      refine ⟨a, ?_, ?_⟩
      · change (F a).1 = (F a).1 + w.1
        rw [hw₁, add_zero]
      · exact le_add_of_nonneg_right hw₂
  rw [heq]
  exact hv.add_left_of_isCompact hc

theorem convex (hf : Mixes F) : Convex ℝ (epi F) := by
  rintro x ⟨a, ha, ha'⟩ y ⟨b, hb, hb'⟩ p q hp hq hpq
  obtain ⟨c, hc, hc'⟩ := hf a b p q hp hq hpq
  refine ⟨c, ?_, hc'.trans ?_⟩
  · rw [hc, ha, hb]
    rfl
  · exact add_le_add (mul_le_mul_of_nonneg_left ha' hp)
      (mul_le_mul_of_nonneg_left hb' hq)

variable [CompleteSpace E] [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Jensen in physical form: the mean velocity can be realized at a cost
no higher than the mean cost, even if the controls are not uniquely
determined by velocities. -/
theorem realize_average (hc : IsCompact (range F)) (hf : Mixes F)
    (a : Ω → A) (hi : Integrable (fun t => F (a t)) μ) : ∃ c,
    (F c).1 = (∫ t, F (a t) ∂μ).1 ∧ (F c).2 ≤ (∫ t, F (a t) ∂μ).2 := by
  exact (convex hf).integral_mem (closed hc)
    (Filter.Eventually.of_forall fun t => ⟨a t, rfl, le_rfl⟩) hi

end Conic.Physical
