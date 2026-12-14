import Conic.Physical

/-!
# A Bochner-integral bridge to the controlled flow

Use normalized elapsed progress on each interval: `Ω` is typically
`[0,1]` with uniform probability measure; `prior t` is its prefix up to
`t`. The formulas in `Integrated` are the integral equation for the
trajectory, and the definition of its travel cost. The initial velocity
and running cost are not assumed accurate at the end of the interval.
The two local consistency results are proved by freezing and averaging.

This result takes the solution map of the controlled ODE as input, not
an ODE existence theorem or a global atlas-building procedure.
-/

noncomputable section
namespace Conic
open MeasureTheory Set
variable {E I Q Y A C Ω : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

structure Arcs (E Y A C Ω : Type*) where
  field : ℕ → Ω → Y → A → E × ℝ
  state : ℕ → Y → C → Ω → Y
  control : C → Ω → A
  prior : Ω → Set Ω

namespace Arcs
variable (P : Arcs E Y A C Ω)
def running (n : ℕ) (x : Y) (c : C) (t : Ω) :=
  P.field n t (P.state n x c t) (P.control c t)
end Arcs

namespace Slab
variable (D : Slab E Y I A C Q)
def pair (n : ℕ) (x : Y) (a : A) := (D.b n x a, D.ell n x a)
def increment (n : ℕ) (x : Y) (c : C) :=
  (D.coord (D.exact.move n x c) - D.coord x, D.exact.cost n x c)

/-- Bounded dynamics along actual integral curves, including all constant
controls. `frozenLip` is a bound in the embedded transverse coordinate;
`timeLip` only compares an instantaneous field to the initial one over
an interval of length τ. No estimate of a value function appears here. -/
structure Integrated (P : Arcs E Y A C Ω) (μ : Measure Ω) (J : ℕ) (m : Mesh) (V : ℝ) : Prop where
  speed : 0 ≤ V
  enough : m.L * (1 + V) ≤ m.C
  terminal : ∀ x y, |D.exact.terminal x - D.exact.terminal y| ≤ m.G * ‖D.coord x - D.coord y‖
  lower : ∃ M, ∀ x, -M ≤ D.exact.terminal x
  frozenLip : ∀ n < J, ∀ x y a,
    ‖D.pair n x a - D.pair n y a‖ ≤ m.L * ‖D.coord x - D.coord y‖
  timeLip : ∀ n < J, ∀ t x a, ‖P.field n t x a - D.pair n x a‖ ≤ m.L * m.τ
  bound : ∀ n < J, ∀ t x a, ‖P.field n t x a‖ ≤ V
  compact : ∀ n < J, ∀ x, IsCompact (range (D.pair n x))
  mixes : ∀ n < J, ∀ x, Physical.Mixes (D.pair n x)
  constants : ∀ a, ∃ c, ∀ t, P.control c t = a
  integrable : ∀ n < J, ∀ x c, Integrable (P.running n x c) μ
  frozenInt : ∀ n < J, ∀ x c, Integrable (fun t => D.pair n x (P.control c t)) μ
  path : ∀ n < J, ∀ x c t, D.coord (P.state n x c t) - D.coord x =
    m.τ • ∫ v in P.prior t, (P.running n x c v).1 ∂μ
  endpoint : ∀ n < J, ∀ x c, D.increment n x c = m.τ • ∫ t, P.running n x c t ∂μ

namespace Integrated
variable {D} {P : Arcs E Y A C Ω} {J n : ℕ} {m : Mesh} {V : ℝ}

omit [InnerProductSpace ℝ E] in
theorem components {p : E × ℝ} {r : ℝ} (hp : ‖p‖ ≤ r) : ‖p.1‖ ≤ r ∧ |p.2| ≤ r := by
  rw [Prod.norm_def, Real.norm_eq_abs] at hp
  exact max_le_iff.mp hp

/-- A uniform pointwise bound also controls every integral prefix. -/
theorem prefix_bound {W : Type*} [NormedAddCommGroup W] [NormedSpace ℝ W]
    {f : Ω → W} {B : ℝ} (hB : 0 ≤ B) (h : ∀ t, ‖f t‖ ≤ B) (s : Set Ω) :
    ‖∫ v in s, f v ∂μ‖ ≤ B := by
  have e := norm_integral_le_of_norm_le_const
    (μ := μ.restrict s) (f := f) (Filter.Eventually.of_forall h)
  rw [measureReal_restrict_apply MeasurableSet.univ] at e
  exact e.trans (mul_le_of_le_one_right hB measureReal_le_one)

theorem path_bound (H : D.Integrated P μ J m V) (hn : n < J) (x : Y) (c : C) (t : Ω) :
    ‖D.coord (P.state n x c t) - D.coord x‖ ≤ m.τ * V := by
  rw [H.path n hn, norm_smul, Real.norm_eq_abs, abs_of_nonneg m.time_pos.le]
  apply mul_le_mul_of_nonneg_left _ m.time_pos.le
  apply prefix_bound H.speed
  intro v
  exact (components (H.bound n hn v (P.state n x c v) (P.control c v))).1

theorem norm_running (H : D.Integrated P μ J m V) (hn : n < J) (x : Y) (c : C) :
    ‖D.increment n x c‖ ≤ m.τ * V := by
  rw [H.endpoint n hn, norm_smul, Real.norm_eq_abs, abs_of_nonneg m.time_pos.le]
  apply mul_le_mul_of_nonneg_left _ m.time_pos.le
  have h := norm_integral_le_of_norm_le_const (μ := μ) (f := P.running n x c)
    (Filter.Eventually.of_forall (fun t => H.bound n hn t (P.state n x c t) (P.control c t)))
  simpa only [measureReal_univ_eq_one, mul_one] using h

theorem bounded (H : D.Integrated P μ J m V) : D.exact.Bounded J := by
  obtain ⟨M, ht⟩ := H.lower
  apply D.exact.bounded_of_lower J (max M (m.τ * V))
  · intro x
    exact (neg_le_neg (le_max_left _ _)).trans (ht x)
  · intro n hn x c
    exact (neg_le_neg (le_max_right _ _)).trans
      (abs_le.mp (components (H.norm_running hn x c)).2).1

/-- The Lipschitz assumptions give a pointwise `Cτ` bound for the
difference between the true and the frozen integrands. -/
theorem frozen_point (H : D.Integrated P μ J m V) (hn : n < J) (x : Y) (c : C) (t : Ω) :
    ‖P.running n x c t - D.pair n x (P.control c t)‖ ≤ m.C * m.τ := by
  let y := P.state n x c t
  let a := P.control c t
  have e₁ := H.timeLip n hn t y a
  have e₂ := H.frozenLip n hn y x a
  have e₃ := mul_le_mul_of_nonneg_left (H.path_bound hn x c t) m.lip_nonneg
  have e₄ := mul_le_mul_of_nonneg_right H.enough m.time_pos.le
  have e₅ := gap_triangle (P.field n t y a) (D.pair n y a) (D.pair n x a)
  dsimp only [Arcs.running, y, a] at *
  linarith only [e₁, e₂, e₃, e₄, e₅]

/-- Freezing the drift and the fee simultaneously gives the quadratic
local truncation estimate, derived from the integral dynamics. -/
theorem frozen_integral (H : D.Integrated P μ J m V) (hn : n < J) (x : Y) (c : C) :
    ‖D.increment n x c - m.τ • (∫ t, D.pair n x (P.control c t) ∂μ)‖ ≤
      m.C * m.τ ^ 2 := by
  rw [H.endpoint n hn, ← smul_sub, ← integral_sub (H.integrable n hn x c)
    (H.frozenInt n hn x c), norm_smul, Real.norm_eq_abs, abs_of_nonneg m.time_pos.le]
  have e := norm_integral_le_of_norm_le_const (μ := μ)
    (f := fun t => P.running n x c t - D.pair n x (P.control c t))
    (Filter.Eventually.of_forall (H.frozen_point hn x c))
  rw [measureReal_univ_eq_one, mul_one] at e
  exact (mul_le_mul_of_nonneg_left e m.time_pos.le).trans_eq (by ring)

variable [CompleteSpace E]

/-- Both one-sided consistency results follow from the actual integral
increments. Convexity is used only in the second direction. -/
theorem dynamics (H : D.Integrated P μ J m V) : D.Dynamics J m := by
  refine ⟨H.terminal, ?_, ?_, ?_, ?_⟩
  · intro n hn x y a
    exact (components (H.frozenLip n hn x y a)).1
  · intro n hn x y a
    exact (components (H.frozenLip n hn x y a)).2
  · intro n hn x a
    obtain ⟨c, h⟩ := H.constants a
    have e := H.frozen_integral hn x c
    simp only [h, integral_const, measureReal_univ_eq_one, one_smul] at e
    obtain ⟨hv, hc⟩ := components e
    refine ⟨c, ?_, (abs_le.mp hc).2⟩
    simpa only [increment, pair, Prod.fst_sub, Prod.smul_fst, sub_add_eq_sub_sub,
      euler] using hv
  · intro n hn x c
    obtain ⟨a, ha, hcost⟩ := Physical.realize_average (H.compact n hn x)
      (H.mixes n hn x) (P.control c) (H.frozenInt n hn x c)
    obtain ⟨hv, hc⟩ := components (H.frozen_integral hn x c)
    refine ⟨a, ?_, ?_⟩
    · rw [Prod.fst_sub, Prod.smul_fst, ← ha] at hv
      simpa only [increment, pair, sub_add_eq_sub_sub, euler] using hv
    · rw [Prod.snd_sub, Prod.smul_snd, smul_eq_mul] at hc
      have fee := mul_le_mul_of_nonneg_left hcost m.time_pos.le
      dsimp only [increment, pair] at *
      linarith only [(abs_le.mp hc).1, fee]

/-- Forward conic theorem for a supplied family of integral curves.
Every control type `C` is permitted provided it satisfies `Integrated`.
The exact value is the infimum over sequences of whole-slab controls. -/
theorem uniform_error [Fintype Q] [Nonempty Q] [Nonempty C]
    (H : D.Integrated P μ J m V) (hd : D.Discretization J m)
    {T : ℝ} (hT : (J:ℝ) * m.τ ≤ T) (n : ℕ) (hn : n ≤ J) (i : I) :
    |(D.scheme m).sweep n i - D.exact.value n (D.node i)| ≤
      (1 + m.G) * Real.exp (m.L * T) * (1 + T * (2 * m.C + 1)) *
        (m.τ + m.h ^ 2 / m.τ + m.h / Real.sqrt m.τ + m.η) :=
  Slab.uniform_error H.dynamics hd H.bounded hT n hn i

end Integrated
end Slab
end Conic
