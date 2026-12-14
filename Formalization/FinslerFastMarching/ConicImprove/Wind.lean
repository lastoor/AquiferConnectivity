import Conic.Continuum
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FinCases

/-!
# A time-varying three-dimensional strong wind

The longitudinal axis is progress `s ∈ [0,1]`. At `s`, admissible physical
velocities form the Euclidean ball with centre `√2/(1+s)` on this axis
and radius `1/(1+s)`. The normalized transverse velocity is a point in
the two-dimensional unit disk. The cost is the **fast** root of the
time equation. See `WindCone` for the equivalence with navigation and
`WindSlab` for the measurable dynamics; outside the cone we never use the
real-valued formula for the cost.
-/

noncomputable section
namespace Conic.Wind
open MeasureTheory Set Clock

abbrev E := EuclideanSpace ℝ (Fin 2)
abbrev A := {a : E // ‖a‖ ≤ 1}
abbrev I := ℤ × ℤ

def origin : A := ⟨0, by simp⟩
def allow (a : A) := ‖a.val‖ < 1
theorem origin_allowed : allow origin := by simp [allow, origin]

def rim (j : Fin 2) : A :=
  ⟨EuclideanSpace.single j 1, by simp [EuclideanSpace.norm_single]⟩

theorem rim_excluded (j : Fin 2) : ¬ allow (rim j) := by
  simp [allow, rim, EuclideanSpace.norm_single]

def cap (a : A) : ℝ := Real.sqrt (1 - ‖a.val‖ ^ 2)
def fee (s : ℝ) (a : A) : ℝ := (1+s) * (Real.sqrt 2 - cap a)
def fast (s q : ℝ) (v : E) : ℝ :=
  (1+s) * (Real.sqrt 2 * q - Real.sqrt (q^2 - ‖v‖^2))

def law : Law E E A where
  b _ _ a := a.val
  F s _ := fast s

@[simp] theorem fast_one (s : ℝ) (a : A) : fast s 1 a.val = fee s a := by
  simp [fast, fee, cap]

@[simp] theorem law_pair (s : ℝ) (x : E) (a : A) :
    law.pair s x a = (a.val, fee s a) := by
  change (a.val, fast s 1 a.val) = _
  rw [fast_one]

theorem root_bounds : 1 < Real.sqrt 2 ∧ Real.sqrt 2 ≤ 3/2 := by
  constructor
  · exact (Real.lt_sqrt (by norm_num)).mpr (by norm_num)
  · exact (Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩)

theorem cap_sq (a : A) : cap a ^ 2 = 1 - ‖a.val‖ ^ 2 := by
  apply Real.sq_sqrt
  exact sub_nonneg.mpr (by simpa using pow_le_pow_left₀ (norm_nonneg _) a.2 2)

theorem cap_bounds (a : A) : 0 ≤ cap a ∧ cap a ≤ 1 :=
  ⟨Real.sqrt_nonneg _, Real.sqrt_le_iff.mpr ⟨by norm_num, by nlinarith [sq_nonneg ‖a.val‖]⟩⟩

theorem fee_bounds {s : ℝ} (hs : s ∈ Icc (0:ℝ) 1) (a : A) :
    0 < fee s a ∧ fee s a ≤ 3 := by
  have h : 0 < 1 + s := by linarith [hs.1]
  have h₁ := root_bounds
  have h₂ := cap_bounds a
  unfold fee
  exact ⟨mul_pos h (by linarith), (mul_le_mul_of_nonneg_left
    (show Real.sqrt 2 - cap a ≤ 3/2 by linarith) h.le).trans (by linarith [hs.2])⟩

theorem pair_bound {s : ℝ} (hs : s ∈ Icc (0:ℝ) 1) (a : A) :
    ‖(a.val, fee s a)‖ ≤ 3 := by
  rw [Prod.norm_def, Real.norm_eq_abs, abs_of_pos (fee_bounds hs a).1]
  exact max_le (a.2.trans (by norm_num)) (fee_bounds hs a).2

theorem cap_continuous : Continuous cap :=
  (continuous_const.sub (continuous_subtype_val.norm.pow 2)).sqrt

theorem fee_continuous (s : ℝ) : Continuous (fee s) :=
  continuous_const.mul (continuous_const.sub cap_continuous)

theorem cap_graph_compact (s : ℝ) :
    IsCompact (range fun a : A => (a.val, fee s a)) := by
  have hh : IsCompact {v : E | ‖v‖ ≤ 1} := by
    simpa [Metric.closedBall] using isCompact_closedBall (0 : E) 1
  letI : CompactSpace A := isCompact_iff_compactSpace.mp hh
  exact isCompact_range (continuous_subtype_val.prodMk (fee_continuous s))

/-- Euclidean norm of a convex combination in the disk. -/
theorem mix_norm (a b : A) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) :
    ‖p • a.val + q • b.val‖ ≤ p * ‖a.val‖ + q * ‖b.val‖ := by
  apply (norm_add_le _ _).trans
  rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hp,
      abs_of_nonneg hq]

def mix (a b : A) (p q : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q) (ht : p + q = 1) : A :=
  ⟨p • a.val + q • b.val, (mix_norm a b hp hq).trans (by
    linarith only [ht, mul_le_mul_of_nonneg_left a.2 hp, mul_le_mul_of_nonneg_left b.2 hq])⟩

private theorem mix_sq (x y : ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q)
    (ht : p + q = 1) : (p*x + q*y)^2 ≤ p*x^2 + q*y^2 := by
  calc
    _ ≤ (p*x + q*y)^2 + p*q*(x-y)^2 := le_add_of_nonneg_right (by positivity)
    _ = (p+q) * (p*x^2 + q*y^2) := by ring
    _ = _ := by rw [ht, one_mul]

/-- The square-root singularity at the rim does not require a global
Lipschitz estimate in the control. Convexity follows from the upper cap. -/
theorem cap_mix (a b : A) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (ht : p + q = 1) :
    p * cap a + q * cap b ≤ cap (mix a b p q hp hq ht) := by
  apply Real.le_sqrt_of_sq_le
  have hc := mix_sq (cap a) (cap b) hp hq ht
  rw [cap_sq, cap_sq] at hc
  have hv := (pow_le_pow_left₀ (norm_nonneg _) (mix_norm a b hp hq) 2).trans
    (mix_sq ‖a.val‖ ‖b.val‖ hp hq ht)
  dsimp only [mix]
  linarith only [ht, hc, hv]

theorem fee_mix {s : ℝ} (hs : 0 ≤ s) (a b : A) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q)
    (ht : p + q = 1) :
    fee s (mix a b p q hp hq ht) ≤ p * fee s a + q * fee s b := by
  unfold fee
  have h := mul_le_mul_of_nonneg_left (cap_mix a b hp hq ht) (show 0 ≤ 1+s by linarith)
  linarith only [h, congrArg (fun z => (1+s) * Real.sqrt 2 * z) ht]

theorem mixes {s : ℝ} (hs : 0 ≤ s) :
    Physical.Mixes (fun a : A => (a.val, fee s a)) :=
  fun a b p q hp hq ht => ⟨mix a b p q hp hq ht, rfl, fee_mix hs a b hp hq ht⟩

def inwardMap (ε : ℝ) (he : 0 < ε) (he' : ε ≤ 1) (a : A) :=
  mix a origin (1-ε) ε (sub_nonneg.mpr he') he.le (sub_add_cancel 1 ε)

theorem inwardMap_allowed {ε : ℝ} (he : 0 < ε) (he' : ε ≤ 1) (a : A) :
    allow (inwardMap ε he he' a) := by
  unfold allow
  apply lt_of_le_of_lt (mix_norm a origin (sub_nonneg.mpr he') he.le)
  simp only [origin, norm_zero, mul_zero, add_zero]
  linarith only [he, mul_le_mul_of_nonneg_left a.2 (sub_nonneg.mpr he')]

theorem inwardMap_continuous {ε : ℝ} (he : 0 < ε) (he' : ε ≤ 1) :
    Continuous (inwardMap ε he he') :=
  ((continuous_const.smul continuous_subtype_val).add continuous_const).subtype_mk _

instance segment_nonempty : Nonempty (Segment A) := ⟨⟨fun _ => origin, measurable_const⟩⟩
instance valid_nonempty : Nonempty (Subtype (valid allow)) :=
  ⟨⟨⟨fun _ => origin, measurable_const⟩, fun _ => origin_allowed⟩⟩

end Conic.Wind
