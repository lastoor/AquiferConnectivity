import Completion.Cartesian
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# The integral control models for the radial example and flat Kropina

The paths here have **integrable velocities**, not just finitely many
segments. `Reaches` states the integral ODE with a velocity constraint
almost everywhere. No discretization is used in these value identities.
-/

namespace Finsler.Completion
open scoped InnerProductSpace Interval
open MeasureTheory
noncomputable section

/-- Integral solution γ(s) = x + ∫₀ˢ v(r)dr. A null set of times may
violate the velocity constraint without changing the path. -/
def Reaches (K : E → Set E) (x y : E) (T : ℝ) : Prop :=
  0 ≤ T ∧ ∃ v : ℝ → E, IntervalIntegrable v volume 0 T ∧
    (∀ᵐ s : ℝ, s ∈ Ι 0 T → v s ∈ K (x + ∫ r in (0:ℝ)..s, v r)) ∧
    y = x + ∫ r in (0:ℝ)..T, v r

theorem straight {K : E → Set E} {x q : E} {T : ℝ} (hT : 0 ≤ T)
    (hv : ∀ s : ℝ, 0 ≤ s → s ≤ T → q ∈ K (x + s • q)) :
    Reaches K x (x + T • q) T := by
  refine ⟨hT, fun _ => q, intervalIntegrable_const, ?_, ?_⟩
  · apply Filter.Eventually.of_forall
    intro s hs
    rw [Set.uIoc_of_le hT] at hs
    rw [intervalIntegral.integral_const, sub_zero]
    exact hv s hs.1.le hs.2
  · rw [intervalIntegral.integral_const, sub_zero]

theorem Reaches.translated_ball {K : E → Set E} {x y b : E} {T : ℝ}
    (h : Reaches K x y T) (hK : ∀ z, ∀ w ∈ K z, ‖w-b‖ ≤ 1) :
    ‖(y-x) - T • b‖ ≤ T := by
  obtain ⟨ht,v,hv,ha,he⟩ := h
  have hm : ∀ᵐ s : ℝ, s ∈ Ι 0 T → ‖v s - b‖ ≤ 1 :=
    ha.mono (fun _ h' hs => hK _ _ (h' hs))
  have h := intervalIntegral.norm_integral_le_of_norm_le_const_ae
    (f := fun s => v s - b) hm
  rw [intervalIntegral.integral_sub hv (intervalIntegrable_const (c := b)),
    intervalIntegral.integral_const, sub_zero, abs_of_nonneg ht, one_mul] at h
  rw [he, add_sub_cancel_left]
  exact h

namespace Radial

theorem continuous_value {x : E} (hx : x ∈ domain.body) :
    IsLeast {T | ∃ y, y ∉ domain.inside ∧ Reaches field.K x y T} (value x) := by
  refine ⟨?_,?_⟩
  · obtain ⟨q,hq,he⟩ := radial x
    have h0 := intrinsic.nonneg x
    refine ⟨x+(value x) • q,?_,straight h0 ?_⟩
    · intro hy
      have h := (open_iff _).mp hy
      rw [radial_norm hq he h0, value_on hx] at h
      linarith only [h]
    · intro s hs _
      apply emits hq
      rw [radial_norm hq he hs, add_smul, ← he]
  · rintro T ⟨y,hy,h⟩
    have h1 : 1 ≤ ‖y‖ := le_of_not_gt (fun h' => hy ((open_iff _).mpr h'))
    have hs := h.translated_ball (b:=0) (by
      intro z w hw
      obtain ⟨q,hq,rfl⟩ := hw
      rw [sub_zero]
      exact speed z q ((closed_iff _).mp hq))
    rw [smul_zero, sub_zero] at hs
    rw [value_on hx]
    linarith only [h1,hs,norm_sub_norm_le y x]

/-- Intrinsic time defined by the infimum over all admissible integral
controls. Starting in the exterior allows an immediate stop. -/
def exitTime (x : E) : ℝ :=
  sInf {T | ∃ y, y ∉ domain.inside ∧ Reaches field.K x y T}

theorem exitTime_eq : exitTime = value := by
  funext x
  by_cases hx : x ∈ domain.body
  · exact (continuous_value hx).csInf_eq
  have hne : x ∉ domain.inside := fun h => hx (domain.incl h)
  rw [value_zero x hne]
  apply IsLeast.csInf_eq
  constructor
  · refine ⟨x,hne,le_rfl,fun _ => 0,intervalIntegrable_const,?_,?_⟩
    · apply Filter.Eventually.of_forall
      intro s hs
      simp at hs
    · simp
  · rintro t ⟨y,_,h⟩
    exact h.1

/-- Quantified only over mesh spacing and exact local-minimization cost.
The accuracy term uses the actual conic integral-control infimum. -/
theorem integral_fast_marching (h : ℝ) (hh : 0 < h) (c : ℕ) :
    (∃ i, (mesh h hh).active i) ∧
    (∀ W, (fan h hh).faceCount W = W.card * 768) ∧
    ∃ L U, Finsler.Regular.RegularResult (fan h hh) c exitTime L U := by
  rw [exitTime_eq]
  exact end_to_end h hh c

end Radial

namespace Kropina

/-- The flat normalized velocity body, a unit ball tangent to zero. -/
def velocities (_ : E) : Set E := {z | ‖z-e‖ ≤ 1}

theorem reach_bound {y : E} {T : ℝ} (h : Reaches velocities 0 y T) :
    ‖y‖^2 ≤ 2 * T * ⟪e,y⟫_ℝ := by
  have hm := h.translated_ball (b:=e) (fun _ _ hw => hw)
  rw [sub_zero] at hm
  have h2 := pow_le_pow_left₀ (norm_nonneg _) hm 2
  rw [norm_sub_sq_real,real_inner_smul_right,real_inner_comm e y,norm_smul,
    Real.norm_of_nonneg h.1, norm_e] at h2
  linarith only [h2]

theorem continuous_unreachable {y : E} (hy : y ≠ 0) (hn : ⟪e,y⟫_ℝ ≤ 0) :
    ¬ ∃ T, Reaches velocities 0 y T := by
  rintro ⟨T,hT⟩
  have hm := mul_nonpos_of_nonneg_of_nonpos (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) hT.1) hn
  exact not_lt_of_ge ((reach_bound hT).trans hm) (sq_pos_of_pos (norm_pos_iff.mpr hy))

theorem continuous_distance {y : E} (hy : 0 < ⟪e,y⟫_ℝ) :
    IsLeast {T | Reaches velocities 0 y T} (cost y) := by
  have hn : 0 < ‖y‖ := by
    apply norm_pos_iff.mpr
    intro he
    rw [he,inner_zero_right] at hy
    exact lt_irrefl _ hy
  have hp : 0 < cost y := div_pos (sq_pos_of_pos hn) (mul_pos (by norm_num) hy)
  constructor
  · have hv : ‖y - cost y • e‖ = cost y := by
      have he : ‖y - cost y • e‖^2 = (cost y)^2 := by
        rw [norm_sub_sq_real,real_inner_smul_right,real_inner_comm e y,norm_smul,
          Real.norm_of_nonneg hp.le, norm_e]
        have h := div_mul_cancel₀ (‖y‖^2) (by positivity : 2 * ⟪e,y⟫_ℝ ≠ 0)
        change cost y * (2 * ⟪e,y⟫_ℝ) = _ at h
        linarith only [h]
      exact (sq_eq_sq₀ (norm_nonneg _) hp.le).mp he
    let q := (cost y)⁻¹ • y
    have hv' : ‖q-e‖ ≤ 1 := by
      have h : q-e = (cost y)⁻¹ • (y - cost y • e) := by
        rw [smul_sub,smul_smul,inv_mul_cancel₀ hp.ne',one_smul]
      rw [h,norm_smul,Real.norm_of_nonneg (inv_pos.mpr hp).le,hv,inv_mul_cancel₀ hp.ne']
    have h := straight (K:=velocities) (x:=0) (q:=q) hp.le (fun _ _ _ => hv')
    have hq : (0 : E) + cost y • q = y := by
      unfold q
      rw [zero_add, smul_smul, mul_inv_cancel₀ hp.ne', one_smul]
    rw [hq] at h
    exact h
  · intro T h
    rw [cost,div_le_iff₀ (by positivity : 0 < 2 * ⟪e,y⟫_ℝ)]
    linarith only [reach_bound h]

/-- Stronger form of the polygonal obstruction for all integrable
velocity controls. In every neighborhood there is a reachable target
whose *attained* arrival time exceeds any given positive bound. -/
theorem continuous_unbounded {r M : ℝ} (hr : 0 < r) (hm : 0 < M) :
    ∃ y : E, ‖y‖ < r ∧ ∃ c, IsLeast {T | Reaches velocities 0 y T} c ∧ M < c := by
  obtain ⟨y,hu,hp,c,hmin,hc⟩ := unbounded_near_source hr hm
  have he : c = cost y := hmin.unique (distance_formula hp)
  exact ⟨y,hu,c,he.symm ▸ continuous_distance hp,hc⟩

end Kropina
end
end Finsler.Completion
