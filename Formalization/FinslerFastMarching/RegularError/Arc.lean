import RegularError.Dynamic
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Continuous paths and the lower bound on arc cost

Along a C¹ arc, the drop in the auxiliary value is at most the actual
interval integral of F(γ,γ'). An upper bound for the forward Dini
derivative suffices: differentiability of the exit value is *not* assumed.
-/

namespace Finsler.RegularError
open MeasureTheory Filter Set
open scoped Topology
noncomputable section
variable {D : Domain} {Q : Gauge D}

/-- A C¹ arc in the closed body. Its velocity is the actual derivative.
Each piece is parametrized on [0,1] and can have zero velocity. -/
structure Arc (D : Domain) where
  γ : ℝ → E
  vel : ℝ → E
  mem : ∀ t ∈ Icc (0 : ℝ) 1, γ t ∈ D.body
  deriv : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt γ (vel t) t
  vel_cont : ContinuousOn vel (Icc 0 1)

theorem Arc.cont (P : Arc D) : ContinuousOn P.γ (Icc (0 : ℝ) 1) :=
  fun t ht => (P.deriv t ht).continuousAt.continuousWithinAt

/-- Comparison against a primitive, via the one-sided mean value theorem.
The constant extension is only used for applying FTC at the endpoints. -/
theorem dini_integral {f g : ℝ → ℝ} (hf : ContinuousOn f (Icc 0 1))
    (hg : ContinuousOn g (Icc 0 1)) (hzero : f 0 = 0)
    (h : ∀ x ∈ Ico (0 : ℝ) 1, ∀ r, g x < r → ∃ᶠ z in 𝓝[>] x, _root_.slope f x z < r) :
    f 1 ≤ ∫ t in (0 : ℝ)..1, g t := by
  let g' : ℝ → ℝ := (Icc (0 : ℝ) 1).restrict g ∘ projIcc 0 1 zero_le_one
  have hgc : Continuous g' := hg.restrict.comp continuous_projIcc
  have heq (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) : g' t = g t := by
    unfold g'
    rw [Function.comp_apply, projIcc_of_mem _ ht]
    rfl
  let B (s : ℝ) := ∫ t in (0 : ℝ)..s, g' t
  have hB : Continuous B := intervalIntegral.continuous_primitive
    (fun a b => hgc.intervalIntegrable a b) 0
  have hB' (x : ℝ) (hx : x ∈ Ico (0 : ℝ) 1) :
      HasDerivWithinAt B (g x) (Ici x) x := by
    rw [← heq x ⟨hx.1, hx.2.le⟩]
    exact (intervalIntegral.integral_hasDerivAt_right (hgc.intervalIntegrable 0 x)
      (hgc.stronglyMeasurableAtFilter _ _) hgc.continuousAt).hasDerivWithinAt
  have h0 : f 0 ≤ B 0 := by simp [B, hzero]
  have hf1 := image_le_of_liminf_slope_right_le_deriv_boundary hf h0 hB.continuousOn
    hB' h (right_mem_Icc.mpr zero_le_one)
  refine hf1.trans_eq (intervalIntegral.integral_congr ?_)
  rw [uIcc_of_le zero_le_one]
  exact fun t ht => heq t ht

namespace Gauge

theorem velocity_lip (hs : Q.Subadditive) {x : E} (hx : x ∈ D.body) (u v : E) :
    |Q.F x u - Q.F x v| ≤ Q.M * ‖u-v‖ := by
  have h1 := hs x hx (u-v) v
  have h2 := hs x hx (v-u) u
  rw [sub_add_cancel] at h1 h2
  have h3 := Q.upper x hx (v-u)
  rw [norm_sub_rev] at h3
  exact abs_le.mpr ⟨by linarith only [h2, h3], by linarith only [h1, Q.upper x hx (u-v)]⟩

theorem velocity_cont (hs : Q.Subadditive) {x : E} (hx : x ∈ D.body) : Continuous (Q.F x) := by
  have h : LipschitzWith ⟨Q.M, Q.Mpos.le⟩ (Q.F x) := by
    apply LipschitzWith.of_dist_le_mul
    intro u v
    rw [Real.dist_eq, dist_eq_norm]
    exact velocity_lip hs hx u v
  exact h.continuous

variable (Q)

def density (P : Arc D) (t : ℝ) : ℝ := Q.F (P.γ t) (P.vel t)

def length (P : Arc D) : ℝ := ∫ t in (0 : ℝ)..1, Q.density P t

theorem density_cont (hs : Q.Subadditive) (P : Arc D) :
    ContinuousOn (Q.density P) (Icc (0 : ℝ) 1) := by
  intro x hx
  have hv := tendsto_iff_norm_sub_tendsto_zero.mp (P.vel_cont x hx)
  have hp := tendsto_iff_norm_sub_tendsto_zero.mp (P.cont x hx)
  have hlim := (hv.const_mul Q.M).add ((hp.const_mul Q.L).mul_const ‖P.vel x‖)
  simp only [mul_zero, zero_mul, add_zero] at hlim
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ hlim
  filter_upwards [eventually_mem_nhdsWithin] with t ht
  rw [Real.norm_eq_abs]
  exact (abs_sub_le _ (Q.F (P.γ t) (P.vel x)) _).trans
    (add_le_add (velocity_lip hs (P.mem t ht) _ _) (Q.spatial _ (P.mem t ht) _ (P.mem x hx) _))

theorem arc_slope_bound (P : Arc D) {x z : ℝ} (hx : x ∈ Icc (0 : ℝ) 1)
    (hz : z ∈ Icc (0 : ℝ) 1) (h : x < z) :
    _root_.slope (fun s => Q.polyValue (P.γ 0) - Q.polyValue (P.γ s)) x z ≤
      Q.F (P.γ x) (_root_.slope P.γ x z) + Q.L * (z-x) * ‖_root_.slope P.γ x z‖^2 := by
  have dh := sub_pos.mpr h
  have he : P.γ z - P.γ x = (z-x) • (_root_.slope P.γ x z) := by
    rw [slope_def_module, smul_inv_smul₀ dh.ne']
  have hdrop : Q.polyValue (P.γ x) - Q.polyValue (P.γ z) ≤
      Q.F (P.γ x) (P.γ z - P.γ x) + Q.L * ‖P.γ z - P.γ x‖^2 := by
    have hfare : Q.polyValue (P.γ x) - Q.polyValue (P.γ z) ≤ Q.fare (P.γ x) (P.γ z) := by
      by_cases hxi : P.γ x ∈ D.inside
      · linarith only [Q.poly_prepend hxi (P.mem z hz)]
      · linarith only [Q.poly_zero hxi, Q.poly_nn (P.γ z), Q.fare_nn (P.mem x hx) (P.γ z)]
    exact hfare.trans (Q.fare_F _ _)
  rw [he, Q.hom _ (P.mem x hx) _ dh.le, norm_smul, Real.norm_of_nonneg dh.le] at hdrop
  rw [slope_def_field, sub_sub_sub_cancel_left, div_le_iff₀ dh]
  linarith only [hdrop]

theorem arc_drop (hs : Q.Subadditive) (P : Arc D) :
    Q.polyValue (P.γ 0) - Q.polyValue (P.γ 1) ≤ Q.length P := by
  have hu := (Q.poly_viscosity hs).continuous
  refine dini_integral
    (f := fun s => Q.polyValue (P.γ 0) - Q.polyValue (P.γ s))
    (continuousOn_const.sub (hu.comp_continuousOn P.cont)) (Q.density_cont hs P)
    (sub_self _) ?_
  intro x hx r hr
  have hxc : x ∈ Icc (0 : ℝ) 1 := ⟨hx.1, hx.2.le⟩
  have hslope := (hasDerivAt_iff_tendsto_slope.mp (P.deriv x hxc)).mono_left
    (nhdsGT_le_nhdsNE x)
  have hF := (velocity_cont hs (P.mem x hxc)).continuousAt.tendsto.comp hslope
  have hid : Tendsto (fun z : ℝ => z - x) (𝓝[>] x) (𝓝 0) := by
    simpa only [sub_self, id_eq] using
      (tendsto_id.mono_left (nhdsWithin_le_nhds (s := Ioi x) (a := x))).sub_const x
  have hlim := hF.add ((hid.const_mul Q.L).mul (hslope.norm.pow 2))
  simp only [mul_zero, zero_mul, add_zero, Function.comp_def] at hlim
  apply Eventually.frequently
  filter_upwards [hlim.eventually_lt_const hr, Ioc_mem_nhdsGT hx.2] with z hsmall hz
  exact (Q.arc_slope_bound P hxc ⟨hx.1.trans hz.1.le, hz.2⟩ hz.1).trans_lt hsmall

end Gauge
end
end Finsler.RegularError
