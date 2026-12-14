import Conic.Strict
import Mathlib.MeasureTheory.Function.Floor
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# Real progress time and measurable concatenation

Normalize each half-open progress interval to [0,1). Using half-open
intervals makes splitting after gluing an exact identity, not merely
almost-everywhere equality. Integrals are unchanged by the endpoints.
-/

noncomputable section
namespace Conic.Clock
open MeasureTheory Set

abbrev UnitTime := ↥(Ico (0 : ℝ) 1)

instance unitVolume : MeasureSpace UnitTime := Measure.Subtype.measureSpace
instance unitNonempty : Nonempty UnitTime := ⟨⟨0, le_rfl, zero_lt_one⟩⟩

instance unitProb : IsProbabilityMeasure (volume : Measure UnitTime) := by
  constructor
  change (Measure.comap (Subtype.val : UnitTime → ℝ) volume) univ = 1
  rw [Measure.comap_apply _ Subtype.val_injective
    (MeasurableEmbedding.subtype_coe measurableSet_Ico).measurableSet_image'
    _ MeasurableSet.univ]
  simp [Subtype.range_val, Real.volume_Ico]
  change volume (Ico (0 : ℝ) 1) = 1
  simp [Real.volume_Ico]

/-- Start time of the kth interval when starting at `s`. -/
def start (s τ : ℝ) (k : ℕ) := s + k * τ
def time (s τ : ℝ) (k : ℕ) (t : UnitTime) : ℝ := τ * t.val + start s τ k
def layer (s τ r : ℝ) := ⌊(r - s) / τ⌋₊
def phase (s τ r : ℝ) : UnitTime :=
  ⟨Int.fract ((r-s)/τ), Int.fract_nonneg _, Int.fract_lt_one _⟩

variable {s τ : ℝ}

theorem quotient_time (ht : 0 < τ) (k : ℕ) (t : UnitTime) :
    (time s τ k t - s) / τ = t.val + k := by
  unfold time start
  field_simp
  ring

theorem layer_time (ht : 0 < τ) (k : ℕ) (t : UnitTime) :
    layer s τ (time s τ k t) = k := by
  rw [layer, quotient_time ht, Nat.floor_add_natCast t.2.1,
    Nat.floor_eq_zero.mpr t.2.2, zero_add]

theorem phase_time (ht : 0 < τ) (k : ℕ) (t : UnitTime) :
    phase s τ (time s τ k t) = t := by
  apply Subtype.ext
  simp only [phase, quotient_time ht, add_comm t.val, Int.fract_natCast_add,
    Int.fract_eq_self.mpr t.2]

theorem time_measurable (s τ : ℝ) (k : ℕ) : Measurable (time s τ k) :=
  (measurable_const.mul measurable_subtype_coe).add_const _

theorem layer_measurable (s τ : ℝ) : Measurable (layer s τ) :=
  ((measurable_id.sub_const s).div_const τ).nat_floor

theorem phase_measurable (s τ : ℝ) : Measurable (phase s τ) :=
  ((measurable_id.sub_const s).div_const τ).fract.subtype_mk

variable {A : Type*}

def paste (s τ : ℝ) (f : ℕ → UnitTime → A) (r : ℝ) :=
  f (layer s τ r) (phase s τ r)

theorem paste_time (ht : 0 < τ) (f : ℕ → UnitTime → A) (k : ℕ) (t : UnitTime) :
    paste s τ f (time s τ k t) = f k t := by
  rw [paste, layer_time ht, phase_time ht]

theorem paste_measurable [MeasurableSpace A] (s τ : ℝ) {f : ℕ → UnitTime → A}
    (hf : ∀ k, Measurable (f k)) : Measurable (paste s τ f) := by
  have h : Measurable (fun p : UnitTime × ℕ => f p.2 p.1) :=
    measurable_from_prod_countable hf
  exact h.comp ((phase_measurable s τ).prodMk (layer_measurable s τ))

/-- Arbitrary measurable local control; no finite-control approximation here. -/
abbrev Segment (A : Type*) [MeasurableSpace A] := {a : UnitTime → A // Measurable a}

/-- A measurable control, defined on all real times for convenience. The
objective only observes a bounded subinterval. -/
abbrev Input [MeasurableSpace A] (allow : A → Prop) :=
  {u : ℝ → A // Measurable u ∧ ∀ r, allow (u r)}

variable [MeasurableSpace A] {allow : A → Prop}
def valid (allow : A → Prop) (a : Segment A) := ∀ t, allow (a.val t)

def split (s τ : ℝ) (u : Input allow) (k : ℕ) : Subtype (valid allow) :=
  ⟨⟨u.val ∘ time s τ k, u.2.1.comp (time_measurable _ _ _)⟩, fun _ => u.2.2 _⟩

def glue (s τ : ℝ) (a : ℕ → Subtype (valid allow)) : Input allow :=
  ⟨paste s τ (fun k => (a k).val.val),
    paste_measurable _ _ (fun k => (a k).val.property), fun _ => (a _).property _⟩

theorem split_glue (ht : 0 < τ) (a : ℕ → Subtype (valid allow)) :
    split s τ (glue s τ a) = a := by
  funext k
  apply Subtype.ext
  apply Subtype.ext
  funext t
  exact paste_time ht (fun j => (a j).val.val) k t

theorem start_zero (s τ : ℝ) : start s τ 0 = s := by simp [start]
theorem start_succ (s τ : ℝ) (k : ℕ) : start s τ (k+1) = τ + start s τ k := by
  rw [start, start, Nat.cast_succ]
  ring

variable {B : Type*} [NormedAddCommGroup B] [NormedSpace ℝ B]

theorem integral_cell (s τ : ℝ) (k : ℕ) (f : ℝ → B) :
    (∫ r in start s τ k..start s τ (k+1), f r) =
      τ • ∫ t : UnitTime, f (time s τ k t) := by
  have h := intervalIntegral.smul_integral_comp_mul_add (a := 0) (b := 1) f τ
    (start s τ k)
  rw [mul_zero, zero_add, mul_one, intervalIntegral.integral_of_le zero_le_one,
    integral_Ioc_eq_integral_Ioo, ← integral_Ico_eq_integral_Ioo,
    ← integral_subtype measurableSet_Ico] at h
  rw [start_succ]
  exact h.symm

omit [NormedSpace ℝ B] in
theorem integrable_cell (ht : 0 < τ) (k : ℕ) (f : ℝ → B)
    (h : Integrable (fun t : UnitTime => f (time s τ k t))) :
    IntervalIntegrable f volume (start s τ k) (start s τ (k+1)) := by
  have h' : IntervalIntegrable (fun r => f (τ * r + start s τ k)) volume 0 1 := by
    rw [intervalIntegrable_iff_integrableOn_Ico_of_le zero_le_one,
      integrableOn_iff_comap_subtypeVal measurableSet_Ico]
    exact h
  have e := (h'.comp_mul_left τ⁻¹).comp_sub_right (start s τ k)
  rw [start_succ]
  simpa only [zero_div, zero_add, one_div, inv_inv, mul_inv_cancel_left₀ ht.ne',
    sub_add_cancel] using e

theorem integral_partition (ht : 0 < τ) (f : ℝ → B) (n : ℕ)
    (h : ∀ k < n, Integrable (fun t : UnitTime => f (time s τ k t))) :
    (∫ r in s..start s τ n, f r) =
      ∑ k ∈ Finset.range n, τ • ∫ t : UnitTime, f (time s τ k t) := by
  have e := intervalIntegral.sum_integral_adjacent_intervals (a := start s τ)
    (n := n) (fun k hk => integrable_cell ht k f (h k hk))
  rw [start_zero] at e
  rw [← e]
  exact Finset.sum_congr rfl fun k _ => integral_cell _ _ k _

end Conic.Clock
