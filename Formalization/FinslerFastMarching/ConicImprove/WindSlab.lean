import ConicImprove.WindGrid
import ConicImprove.Lift

/-!
# No assumed trajectory, contraction or interpolation hypotheses

The normalized transverse velocity of this wind is exactly the applied
control. Consequently **every** measurable disk-valued control has its
own primitive. We build the primitive, endpoint, and cost by integrals.
The spatially uniform but progress-dependent law admits both the
original physical-pair net and the new lifted action approximation.
-/

noncomputable section
namespace Conic.Wind
open MeasureTheory Set Clock
variable {Q : Type}
local instance diskBorel : BorelSpace A := Subtype.borelSpace {a : E | ‖a‖ ≤ 1}

/-- Progress at the entrance to a layer, with `n` still to go after it. -/
def entry (m : Mesh) (n : ℕ) := 1 - ((n:ℝ) + 1) * m.τ
def now (m : Mesh) (n : ℕ) (t : UnitTime) := m.τ * t.val + entry m n

def arcs (m : Mesh) : Arcs E E A (Segment A) UnitTime where
  field n t _ a := (a.val, fee (now m n t) a)
  state _ x c t := x + m.τ • ∫ v in Iio t, (c.val v).val
  control c t := c.val t
  prior t := Iio t

def endpoint (m : Mesh) (g : E → ℝ) : Exact E (Segment A) where
  terminal := g
  move _ x c := x + m.τ • ∫ t, (c.val t).val
  cost n _ c := m.τ * ∫ t, fee (now m n t) (c.val t)

def slab (m : Mesh) (g : E → ℝ) (rep : ℕ → I → Q → A) :
    Slab E E I A (Segment A) Q where
  exact := endpoint m g
  coord := id
  node := site m
  b _ _ a := a.val
  ell n _ a := fee (entry m n) a
  represented := rep
  point n i q := site m i + m.τ • (rep n i q).val
  kernel n i q := tri m (site m i + m.τ • (rep n i q).val)

/-- Scalar bounds and terminal data only. -/
structure Setup (m : Mesh) (g : E → ℝ) (J : ℕ) : Prop where
  horizon : (J : ℝ) * m.τ = 1
  lip : 2 ≤ m.L
  remainder : m.L * (1+3) ≤ m.C
  terminal : ∀ x y, |g x - g y| ≤ m.G * ‖x-y‖
  lower : ∃ M, ∀ x, -M ≤ g x

variable {m : Mesh} {J n : ℕ} {g : E → ℝ}

theorem entry_range (hJ : (J : ℝ) * m.τ = 1) (hn : n < J) :
    entry m n ∈ Icc (0:ℝ) 1 ∧ entry m n + m.τ ≤ 1 := by
  have h : (n:ℝ) + 1 ≤ J := by exact_mod_cast hn
  have hn₀ := mul_nonneg (Nat.cast_nonneg (α := ℝ) n) m.time_pos.le
  have hu := mul_le_mul_of_nonneg_right h m.time_pos.le
  unfold entry
  exact ⟨⟨by linarith, by linarith [m.time_pos]⟩, by linarith⟩

theorem now_range (hJ : (J : ℝ) * m.τ = 1) (hn : n < J) (t : UnitTime) :
    now m n t ∈ Icc (0:ℝ) 1 := by
  obtain ⟨he, h⟩ := entry_range hJ hn
  exact ⟨add_nonneg (mul_nonneg m.time_pos.le t.2.1) he.1,
    by unfold now; linarith [mul_le_mul_of_nonneg_left t.2.2.le m.time_pos.le]⟩

theorem time_fee (m : Mesh) (hl : 2 ≤ m.L) (n : ℕ) (t : UnitTime) (a : A) :
    ‖(a.val, fee (now m n t) a) - (a.val, fee (entry m n) a)‖ ≤ m.L * m.τ := by
  rw [Prod.norm_def, Prod.fst_sub, Prod.snd_sub, sub_self, norm_zero, Real.norm_eq_abs]
  apply max_le (mul_nonneg m.lip_nonneg m.time_pos.le)
  have e : fee (now m n t) a - fee (entry m n) a =
      m.τ * t.val * (Real.sqrt 2 - cap a) := by unfold now fee; ring
  have h₁ : 0 ≤ Real.sqrt 2 - cap a := sub_nonneg.mpr ((cap_bounds a).2.trans root_bounds.1.le)
  have h₂ : Real.sqrt 2 - cap a ≤ m.L := by linarith [root_bounds.2, (cap_bounds a).1]
  rw [e, abs_of_nonneg (mul_nonneg (mul_nonneg m.time_pos.le t.2.1) h₁), mul_comm m.L]
  exact mul_le_mul (by simpa using mul_le_mul_of_nonneg_left t.2.2.le m.time_pos.le)
    h₂ h₁ m.time_pos.le

theorem measurable_integrable {r : UnitTime → ℝ}
    (hr : Measurable r) (hb : ∀ t, r t ∈ Icc (0:ℝ) 1) (c : Segment A) :
    Integrable (fun t => ((c.val t).val, fee (r t) (c.val t))) := by
  apply (integrable_const (μ := (volume : Measure UnitTime)) (3:ℝ)).mono'
  · have hv := measurable_subtype_coe.comp c.2
    have hc := cap_continuous.measurable.comp c.2
    exact (hv.prodMk ((measurable_const.add hr).mul
      (measurable_const.sub hc))).aestronglyMeasurable
  · exact Filter.Eventually.of_forall fun t => pair_bound (hb t) _

theorem calendar (m : Mesh) (g : E → ℝ) (rep : ℕ → I → Q → A) (J : ℕ) :
    Global.Calendar (slab m g rep) (arcs m) law J m 1 := by
  refine ⟨fun _ _ => rfl, fun _ => rfl, ?_, ?_⟩
  · intro n _ x a
    rw [law_pair]
    rfl
  · intro n _ t x a
    rw [law_pair]
    rfl

theorem integrated (hs : Setup m g J) (rep : ℕ → I → Q → A) :
    (slab m g rep).Integrated (arcs m) volume J m 3 := by
  have hi (l : ℕ) (hl : l < J) (c : Segment A) :
      Integrable (fun t => ((c.val t).val, fee (now m l t) (c.val t))) :=
    measurable_integrable ((measurable_const.mul measurable_subtype_coe).add_const _)
      (now_range hs.horizon hl) c
  refine ⟨by norm_num, hs.remainder, hs.terminal, hs.lower, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro l _ x y a
    change ‖(a.val, fee (entry m l) a) - (a.val, fee (entry m l) a)‖ ≤ _
    rw [sub_self, norm_zero]
    exact mul_nonneg m.lip_nonneg (norm_nonneg _)
  · intro l _ t _ a
    exact time_fee m hs.lip l t a
  · intro l hl t _ a
    exact pair_bound (now_range hs.horizon hl t) a
  · intro l _ _
    exact cap_graph_compact (entry m l)
  · intro l hl _
    exact mixes (entry_range hs.horizon hl).1.1
  · intro a
    exact ⟨⟨fun _ => a, measurable_const⟩, fun _ => rfl⟩
  · intro l hl _ c
    exact hi l hl c
  · intro l hl _ c
    exact measurable_integrable measurable_const (fun _ => (entry_range hs.horizon hl).1) c
  · intro l _ x c t
    exact add_sub_cancel_left x _
  · intro l hl x c
    have hp := integral_pair (hi l hl c).fst (hi l hl c).snd
    change (x + m.τ • (∫ t, (c.val t).val) - x, m.τ * ∫ t, fee (now m l t) (c.val t)) =
      m.τ • ∫ t, ((c.val t).val, fee (now m l t) (c.val t))
    rw [add_sub_cancel_left, hp]
    rfl

theorem inward (m : Mesh) (g : E → ℝ) (rep : ℕ → I → Q → A) (J : ℕ)
    (hJ : (J : ℝ) * m.τ = 1) :
    (slab m g rep).Inward (arcs m) J m (valid allow) := by
  constructor
  · intro l _ t x y a
    change ‖(a.val, fee (now m l t) a) - (a.val, fee (now m l t) a)‖ ≤ _
    rw [sub_self, norm_zero]
    exact mul_nonneg m.lip_nonneg (norm_nonneg _)
  · intro c ε he he'
    let d : Segment A := ⟨inwardMap ε he he' ∘ c.val,
      (inwardMap_continuous he he').measurable.comp c.2⟩
    refine ⟨⟨d, fun t => inwardMap_allowed he he' _⟩, ?_⟩
    intro l hl t _
    exact ⟨origin, rfl, fee_mix (now_range hJ hl t).1 (c.val t) origin
      (sub_nonneg.mpr he') he.le (sub_add_cancel 1 ε)⟩

theorem geometry (m : Mesh) (g : E → ℝ) (rep : ℕ → I → Q → A) (J : ℕ) :
    Lift.Geometry (slab m g rep) J m := by
  constructor
  · intro l _ i q k
    exact tri_bound m (site m i + m.τ • (rep l i q).val) k
  · intro l _ i q
    change ‖(tri m _).mean (site m) - _‖ ≤ _
    rw [tri_mean]
    have he : site m i + m.τ • (rep l i q).val = (slab m g rep).point l i q := rfl
    rw [he, sub_self, norm_zero]
    exact mul_nonneg m.rem_nonneg (sq_nonneg _)
  · intro l _ i q
    have he : (slab m g rep).point l i q =
        (slab m g rep).euler m l ((slab m g rep).node i) ((slab m g rep).represented l i q) := rfl
    rw [he, sub_self, norm_zero]
    exact mul_nonneg m.rem_nonneg (sq_nonneg _)

end Conic.Wind
