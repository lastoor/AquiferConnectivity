import ConicImprove.WindSlab
import Mathlib.Analysis.SpecialFunctions.Integrals

/-!
# Sharper frozen-action estimates for the time-varying wind

Velocity is exactly the applied normalized control. The left-end frozen
fee underestimates the integral of any constant control, by at most
`3τ²/4`. Conversely every measurable path has the same endpoint as a
constant mean action and costs at least that mean's frozen fee.
-/

noncomputable section
namespace Conic.Wind
open MeasureTheory Set Clock
variable {m : Mesh} {J n : ℕ}

theorem mean_action (hJ : (J:ℝ)*m.τ = 1) (hn : n < J)
    (g : E → ℝ) (x : E) (c : Segment A) :
    ∃ a : A, (endpoint m g).move n x c = x + m.τ • a.val ∧
      m.τ * fee (entry m n) a ≤ (endpoint m g).cost n x c := by
  have hf := measurable_integrable measurable_const (fun _ => (entry_range hJ hn).1) c
  have ht := measurable_integrable ((measurable_const.mul measurable_subtype_coe).add_const _)
    (now_range hJ hn) c
  obtain ⟨a, hv, hc⟩ := Physical.realize_average (cap_graph_compact (entry m n))
    (mixes (entry_range hJ hn).1.1) c.val hf
  have hp := integral_pair hf.fst hf.snd
  change a.val = (∫ t, ((c.val t).val, fee (entry m n) (c.val t))).1 at hv
  change fee (entry m n) a ≤ (∫ t, ((c.val t).val, fee (entry m n) (c.val t))).2 at hc
  rw [hp] at hv hc
  refine ⟨a, ?_, mul_le_mul_of_nonneg_left (hc.trans (integral_mono hf.snd ht.snd ?_))
    m.time_pos.le⟩
  · change x + m.τ • (∫ t, (c.val t).val) = x + m.τ • a.val
    rw [hv]
  · intro t
    change fee (entry m n) (c.val t) ≤ fee (now m n t) (c.val t)
    apply mul_le_mul_of_nonneg_right _ (sub_nonneg.mpr
      ((cap_bounds _).2.trans root_bounds.1.le))
    exact add_le_add le_rfl (le_add_of_nonneg_left (mul_nonneg m.time_pos.le t.2.1))

theorem constant_fee (m : Mesh) (n : ℕ) (a : A) :
    (∫ t : UnitTime, fee (now m n t) a) =
    fee (entry m n) a + m.τ / 2 * (Real.sqrt 2 - cap a) := by
  have h (t : UnitTime) : fee (now m n t) a =
      fee (entry m n) a + m.τ * t.val * (Real.sqrt 2 - cap a) := by
    unfold fee now
    ring
  let f (t : ℝ) := fee (entry m n) a + m.τ * t * (Real.sqrt 2 - cap a)
  simp_rw [h]
  rw [integral_subtype (s := Ico (0:ℝ) 1) measurableSet_Ico f, integral_Ico_eq_integral_Ioo,
    ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le zero_le_one]
  dsimp only [f]
  have hi : IntervalIntegrable (fun t : ℝ => m.τ * t * (Real.sqrt 2 - cap a)) volume 0 1 :=
    ((continuous_const.mul continuous_id).mul continuous_const).intervalIntegrable _ _
  rw [intervalIntegral.integral_add intervalIntegrable_const hi,
    intervalIntegral.integral_const, intervalIntegral.integral_mul_const,
    intervalIntegral.integral_const_mul, integral_id, smul_eq_mul]
  ring

theorem constant_action (_hJ : (J:ℝ)*m.τ = 1) (_hn : n < J)
    (g : E → ℝ) (x : E) (a : A) :
    ∃ c : Segment A, (endpoint m g).move n x c = x + m.τ • a.val ∧
      (endpoint m g).cost n x c ≤ m.τ * fee (entry m n) a + 3/4 * m.τ^2 := by
  refine ⟨⟨fun _ => a, measurable_const⟩, ?_, ?_⟩
  · simp [endpoint]
  · change m.τ * (∫ t : UnitTime, fee (now m n t) a) ≤ _
    rw [constant_fee]
    have hb : Real.sqrt 2 - cap a ≤ 3/2 := by linarith [root_bounds.2, (cap_bounds a).1]
    linarith only [mul_le_mul_of_nonneg_left hb (sq_nonneg m.τ)]

end Conic.Wind
