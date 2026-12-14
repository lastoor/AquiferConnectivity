import Conic.Integral
import Conic.Restriction

/-!
# Equality of strict and relaxed conic values

The primitive inward hypothesis is a control operation, not a statement
about values or paths. It records that a contraction at the control level
is admissible, affine in velocity and convex in cost. We prove that
strict path values approximate relaxed values. Short progress intervals
(`2Lτ ≤ 1`) suffice. This is not equality of optimizers or trajectories.
-/

noncomputable section
namespace Conic.Slab
open MeasureTheory Set
variable {E I Q Y A C Ω : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
  {J n : ℕ} {m : Mesh} {V : ℝ} {D : Slab E Y I A C Q} {P : Arcs E Y A C Ω}
  {strict : C → Prop}

/-- For instance choose `d(t)=(1-ε)c(t)+εa₀` with fixed interior `a₀`.
The definition permits any anchor with the two pointwise properties. -/
structure Inward (D : Slab E Y I A C Q) (P : Arcs E Y A C Ω) (J : ℕ)
    (m : Mesh) (strict : C → Prop) : Prop where
  fieldLip : ∀ n < J, ∀ t x y a,
    ‖P.field n t x a - P.field n t y a‖ ≤ m.L * ‖D.coord x - D.coord y‖
  contract : ∀ c : C, ∀ ε : ℝ, 0 < ε → ε ≤ 1 → ∃ d : Subtype strict,
    ∀ n < J, ∀ t x, ∃ a,
      (P.field n t x (P.control d.val t)).1 =
        (1-ε) • (P.field n t x (P.control c t)).1 + ε • (P.field n t x a).1 ∧
      (P.field n t x (P.control d.val t)).2 ≤
        (1-ε) * (P.field n t x (P.control c t)).2 + ε * (P.field n t x a).2

namespace Integrated

theorem contraction_pair {u v w : E × ℝ} {ε : ℝ} (he : 0 ≤ ε)
    (hu : ‖u‖ ≤ V) (hv : ‖v‖ ≤ V)
    (hw : w.1 = (1-ε) • u.1 + ε • v.1)
    (hf : w.2 ≤ (1-ε)*u.2 + ε*v.2) :
    ‖w.1 - u.1‖ ≤ 2 * V * ε ∧ w.2 - u.2 ≤ 2 * V * ε := by
  obtain ⟨hu₁, hu₂⟩ := components hu
  obtain ⟨hv₁, hv₂⟩ := components hv
  constructor
  · have e : w.1 - u.1 = ε • (v.1 - u.1) := by
      rw [hw, sub_smul, one_smul, smul_sub]
      abel
    rw [e, norm_smul, Real.norm_eq_abs, abs_of_nonneg he]
    have h := (norm_sub_le v.1 u.1).trans (add_le_add hv₁ hu₁)
    linarith only [mul_le_mul_of_nonneg_left h he]
  · linarith only [hf, mul_le_mul_of_nonneg_left (abs_le.mp hu₂).1 he,
      mul_le_mul_of_nonneg_left (abs_le.mp hv₂).2 he]

/-- Prefix-integral stability of two realized trajectories. -/
theorem displaced {x y x' y' : E} {u v : Ω → E} {B : ℝ}
    (hu : Integrable u μ) (hv : Integrable v μ)
    (hB : 0 ≤ B) (h : ∀ t, ‖v t - u t‖ ≤ B)
    (s : Set Ω)
    (hx : x' - x = m.τ • ∫ t in s, u t ∂μ)
    (hy : y' - y = m.τ • ∫ t in s, v t ∂μ) :
    ‖y' - x'‖ ≤ ‖y - x‖ + m.τ * B := by
  have e : y' - x' = (y-x) + m.τ • (∫ t in s, v t - u t ∂μ) := by
    rw [integral_sub hv.integrableOn hu.integrableOn, smul_sub, ← hy, ← hx]
    abel
  rw [e]
  apply (norm_add_le _ _).trans
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg m.time_pos.le]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (prefix_bound hB h s) m.time_pos.le)

variable [CompleteSpace E]

omit [IsProbabilityMeasure μ] in
theorem endpoint_split (H : D.Integrated P μ J m V) (hn : n < J) (x : Y) (c : C) :
    D.coord (D.exact.move n x c) - D.coord x =
      m.τ • ∫ t, (P.running n x c t).1 ∂μ ∧
    D.exact.cost n x c = m.τ * ∫ t, (P.running n x c t).2 ∂μ := by
  have hi := H.integrable n hn x c
  have e := H.endpoint n hn x c
  have ep : (∫ t, P.running n x c t ∂μ) =
      ((∫ t, (P.running n x c t).1 ∂μ), (∫ t, (P.running n x c t).2 ∂μ)) :=
    integral_pair hi.fst hi.snd
  rw [ep] at e
  exact ⟨congrArg Prod.fst e, congrArg Prod.snd e⟩

theorem end_stability (H : D.Integrated P μ J m V) (hn : n < J)
    (y x : Y) (d c : C) {B : ℝ} (hB : 0 ≤ B)
    (h : ∀ t, ‖(P.running n y d t).1 - (P.running n x c t).1‖ ≤ B ∧
      (P.running n y d t).2 - (P.running n x c t).2 ≤ B) :
    ‖D.coord (D.exact.move n y d) - D.coord (D.exact.move n x c)‖ ≤
        ‖D.coord y - D.coord x‖ + m.τ * B ∧
    D.exact.cost n y d - D.exact.cost n x c ≤ m.τ * B := by
  obtain ⟨py, fy⟩ := H.endpoint_split hn y d
  obtain ⟨px, fx⟩ := H.endpoint_split hn x c
  have hi := H.integrable n hn y d
  have hj := H.integrable n hn x c
  constructor
  · apply displaced hj.fst hi.fst hB (fun t => (h t).1) univ
    · simpa using px
    · simpa using py
  · rw [fy, fx, ← mul_sub, ← integral_sub hi.snd hj.snd]
    apply mul_le_mul_of_nonneg_left _ m.time_pos.le
    have e := integral_mono (hi.snd.sub hj.snd) (integrable_const (μ := μ) B)
      (fun t => (h t).2)
    simpa only [Pi.sub_apply, integral_const, measureReal_univ_eq_one, one_smul] using e

variable [Nonempty Ω]

/-- Explicit path-and-cost stability under a control perturbation with
one-sided fee error `r`. Taking a supremum does not require a point at
which the worst trajectory separation is attained. -/
theorem trajectory_stability (H : D.Integrated P μ J m V) (small : 2 * m.L * m.τ ≤ 1)
    (hn : n < J) (y x : Y) (d c : C) {r : ℝ} (hr : 0 ≤ r)
    (h : ∀ t, let v := P.running n y d t; let u := P.running n x c t
              let g := ‖D.coord (P.state n y d t) - D.coord (P.state n x c t)‖
              ‖v.1 - u.1‖ ≤ m.L * g + r ∧ v.2 - u.2 ≤ m.L * g + r) :
    ‖D.coord (D.exact.move n y d) - D.coord (D.exact.move n x c)‖ ≤
        2 * ‖D.coord y - D.coord x‖ + 2 * m.τ * r ∧
    D.exact.cost n y d - D.exact.cost n x c ≤ ‖D.coord y - D.coord x‖ + 2 * m.τ * r := by
  let f := fun t => ‖D.coord (P.state n y d t) - D.coord (P.state n x c t)‖
  let R := sSup (range f)
  let g := ‖D.coord y - D.coord x‖
  have hb : BddAbove (range f) := by
    refine ⟨m.τ * V + (g + m.τ * V), ?_⟩
    rintro _ ⟨t, rfl⟩
    apply (gap_triangle _ (D.coord y) _).trans
    apply add_le_add (H.path_bound hn y d t)
    apply (gap_triangle _ (D.coord x) _).trans
    rw [norm_sub_rev (D.coord x)]
    exact add_le_add le_rfl (H.path_bound hn x c t)
  have sub : ∀ t, f t ≤ R := fun t => le_csSup hb (mem_range_self t)
  obtain ⟨t₀⟩ := ‹Nonempty Ω›
  have rn : 0 ≤ R := (norm_nonneg _).trans (sub t₀)
  have b₀ : 0 ≤ m.L * R + r := add_nonneg (mul_nonneg m.lip_nonneg rn) hr
  have b : ∀ t,
      ‖(P.running n y d t).1 - (P.running n x c t).1‖ ≤ m.L * R + r ∧
      (P.running n y d t).2 - (P.running n x c t).2 ≤ m.L * R + r := by
    intro t
    exact ⟨(h t).1.trans (add_le_add_right (mul_le_mul_of_nonneg_left (sub t) m.lip_nonneg) r),
      (h t).2.trans (add_le_add_right (mul_le_mul_of_nonneg_left (sub t) m.lip_nonneg) r)⟩
  have fix : R ≤ g + m.τ * (m.L * R + r) := by
    apply csSup_le (range_nonempty f)
    rintro _ ⟨t, rfl⟩
    exact displaced (H.integrable n hn x c).fst (H.integrable n hn y d).fst b₀
      (fun v => (b v).1) (P.prior t) (H.path n hn x c t) (H.path n hn y d t)
  have z : m.τ * (m.L * R + r) ≤ g + 2 * m.τ * r := by
    linarith only [fix, mul_le_mul_of_nonneg_right small rn]
  obtain ⟨endpt, fee⟩ := H.end_stability hn y x d c b₀ b
  dsimp only [g] at z
  exact ⟨by linarith only [endpt, z], fee.trans z⟩

theorem approximate (H : D.Integrated P μ J m V) (inward : D.Inward P J m strict)
    (small : 2 * m.L * m.τ ≤ 1) (hn : n < J) (y x : Y) (c : C) (δ : ℝ) (hδ : 0 < δ) :
    ∃ d : Subtype strict,
      ‖D.coord (D.exact.move n y d.val) - D.coord (D.exact.move n x c)‖ ≤
          2 * ‖D.coord y - D.coord x‖ + δ ∧
      D.exact.cost n y d.val - D.exact.cost n x c ≤ ‖D.coord y - D.coord x‖ + δ := by
  have hv := H.speed
  have ht := m.time_pos
  let ε := min 1 (δ / (1 + 4 * m.τ * V))
  have he : 0 < ε := lt_min zero_lt_one (div_pos hδ (by positivity))
  have e : 2 * m.τ * (2 * V * ε) ≤ δ := by
    have e' : ε * (1 + 4 * m.τ * V) ≤ δ :=
      (le_div_iff₀ (by positivity)).mp (min_le_right _ _)
    linarith only [e', he]
  obtain ⟨d, hd⟩ := inward.contract c ε he (min_le_left _ _)
  have perturb : ∀ t, let v := P.running n y d.val t; let u := P.running n x c t
              let g := ‖D.coord (P.state n y d.val t) - D.coord (P.state n x c t)‖
              ‖v.1 - u.1‖ ≤ m.L * g + 2*V*ε ∧ v.2 - u.2 ≤ m.L * g + 2*V*ε := by
    intro t
    let y' := P.state n y d.val t
    let x' := P.state n x c t
    obtain ⟨a, ha, hf⟩ := hd n hn t x'
    have e₀ := contraction_pair he.le (H.bound n hn t x' (P.control c t))
      (H.bound n hn t x' a) (w := P.field n t x' (P.control d.val t)) ha hf
    have e₁ := components (inward.fieldLip n hn t y' x' (P.control d.val t))
    refine ⟨(gap_triangle _ (P.field n t x' (P.control d.val t)).1 _).trans
      (add_le_add e₁.1 e₀.1), ?_⟩
    have e₂ := (abs_le.mp e₁.2).2
    rw [Prod.snd_sub] at e₂
    dsimp only [Arcs.running, x', y'] at *
    linarith only [e₂, e₀.2]
  obtain ⟨endpt, fee⟩ := H.trajectory_stability small hn y x d.val c
    (show 0 ≤ 2*V*ε by positivity) perturb
  exact ⟨d, endpt.trans (add_le_add_left e _), fee.trans (add_le_add_left e _)⟩

variable [Nonempty C] [Nonempty (Subtype strict)]

theorem strict_eq (H : D.Integrated P μ J m V) (inward : D.Inward P J m strict)
    (small : 2 * m.L * m.τ ≤ 1) (n : ℕ) (hn : n ≤ J) (x : Y) :
    (D.exact.restrict strict).value n x = D.exact.value n x :=
  D.exact.restriction_eq strict H.bounded D.coord m.terminal_nonneg H.terminal
    (fun _ h => H.approximate inward small h) n hn x

/-- The slab error bound with the genuine strict-cone control infimum,
even when the numerical scheme includes grazing controls. -/
theorem strict_error [Fintype Q] [Nonempty Q] (H : D.Integrated P μ J m V)
    (hd : D.Discretization J m) (inward : D.Inward P J m strict)
    (small : 2 * m.L * m.τ ≤ 1) {T : ℝ} (hT : (J:ℝ) * m.τ ≤ T)
    (n : ℕ) (hn : n ≤ J) (i : I) :
    |(D.scheme m).sweep n i - (D.exact.restrict strict).value n (D.node i)| ≤
      (1 + m.G) * Real.exp (m.L * T) * (1 + T * (2 * m.C + 1)) *
        (m.τ + m.h ^ 2 / m.τ + m.h / Real.sqrt m.τ + m.η) := by
  rw [H.strict_eq inward small n hn]
  exact H.uniform_error hd hT n hn i

end Integrated
end Conic.Slab
