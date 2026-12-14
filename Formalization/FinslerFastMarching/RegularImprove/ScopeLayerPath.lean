import RegularImprove.ScopeLayer

/-!
# Calibration across a plane of discontinuity

The length of a C¹ arc uses the discontinuous integrand itself. Arcs need
not be transverse, stay on one side, or meet the interface finitely often.
At a crossing we use the first hitting time, not a presumed chain rule
for a discontinuous coefficient. Integrability is proved, not assumed.
-/
noncomputable section
namespace Finsler.Regular.Layer.Medium
open Finsler.Execute Finsler.Execute.Cube Finsler.RegularError
open MeasureTheory Set

variable (S : Medium)

def slowness (x : E) : ℝ := if x 0 < 1/2 then (S.a:ℝ) else (S.b:ℝ)
def F (x v : E) : ℝ := S.slowness x * fare v
def fee (x : E) : ℝ := 4 * (S.a:ℝ) * (1 - x 0)

def density (P : Arc Cube.domain) (t : ℝ) : ℝ := S.F (P.γ t) (P.vel t)
def length (P : Arc Cube.domain) : ℝ := ∫ t in (0:ℝ)..1, S.density P t

theorem slow_bounds (x : E) : (S.b:ℝ) ≤ S.slowness x ∧ S.slowness x ≤ S.a := by
  unfold slowness
  split <;> exact ⟨by first | exact le_rfl | exact S.order_real,
    by first | exact le_rfl | exact S.order_real⟩

theorem fare_x (v : E) : 4 * v 0 ≤ fare v := by
  have h : v 0 ≤ height v := (le_abs_self _).trans
    (Finset.le_sup' (fun j => |v j|) (Finset.mem_univ 0))
  have l : v 0 ≤ ∑ j, axisCost (v j) := by
    have h0 : v 0 ≤ axisCost (v 0) := by rw [axis_cost]; exact le_max_left _ _
    apply h0.trans
    apply Finset.single_le_sum (f := fun j : Fin 3 => axisCost (v j)) _ (Finset.mem_univ 0)
    intro j _
    exact add_nonneg (le_max_right _ _) (mul_nonneg (by norm_num) (le_max_right _ _))
  unfold fare
  linarith only [h,l]

def hitSet (P : Arc Cube.domain) := {t | t ∈ Icc (0:ℝ) 1 ∧ 1/2 ≤ P.γ t 0}

theorem hit_closed (P : Arc Cube.domain) : IsClosed (hitSet P) :=
  isClosed_Icc.isClosed_le continuousOn_const
    ((EuclideanSpace.proj (0 : Fin 3) : E →L[ℝ] ℝ).continuous.comp_continuousOn P.cont)

theorem integrable (P : Arc Cube.domain) : IntervalIntegrable (S.density P) volume 0 1 := by
  let g := fun t => fare (P.vel t)
  have hg : IntegrableOn g (Icc (0:ℝ) 1) volume := by
    have hf : Continuous fare := Gauge.velocity_cont Cube.subadd
      (P.mem 0 (left_mem_Icc.mpr zero_le_one))
    exact (hf.comp_continuousOn P.vel_cont).integrableOn_Icc
  apply (intervalIntegrable_iff_integrableOn_Icc_of_le zero_le_one).mpr
  have h := (hg.const_mul (S.a:ℝ)).add
    ((hg.indicator (hit_closed P).measurableSet).const_mul ((S.b:ℝ)-S.a))
  apply h.congr
  filter_upwards [ae_restrict_mem (μ := volume) measurableSet_Icc] with t ht
  by_cases ht' : P.γ t 0 < 1/2
  · have he : t ∉ hitSet P := fun h => not_le.mpr ht' h.2
    simp only [Pi.add_apply,density,F,slowness,if_pos ht',Set.indicator,if_neg he,g,mul_zero,add_zero]
  · have he : t ∈ hitSet P := ⟨ht,le_of_not_gt ht'⟩
    simp only [Pi.add_apply,density,F,slowness,if_neg ht',Set.indicator,if_pos he,g]
    ring

theorem integrable_piece (P : Arc Cube.domain) {u v : ℝ}
    (hu : 0 ≤ u) (hv : v ≤ 1) (huv : u ≤ v) :
    IntervalIntegrable (S.density P) volume u v := by
  apply (S.integrable P).mono_set
  rw [uIcc_of_le huv,uIcc_of_le zero_le_one]
  exact Icc_subset_Icc hu hv

theorem piece (P : Arc Cube.domain) {u v d : ℝ}
    (hu : 0 ≤ u) (hv : v ≤ 1) (huv : u ≤ v) (hd : 0 ≤ d)
    (h : ∀ t ∈ Ioo u v, d ≤ S.slowness (P.γ t)) :
    4 * d * (P.γ v 0 - P.γ u 0) ≤ ∫ t in u..v, S.density P t := by
  let pi0 := (EuclideanSpace.proj (0 : Fin 3) : E →L[ℝ] ℝ)
  let z := fun t => P.vel t 0
  have subset := Icc_subset_Icc hu hv
  have hz : IntervalIntegrable z volume u v :=
    ContinuousOn.intervalIntegrable_of_Icc huv
      (pi0.continuous.comp_continuousOn (P.vel_cont.mono subset))
  have eq : (∫ t in u..v, z t) = P.γ v 0 - P.γ u 0 := by
    apply intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => P.γ t 0) _ hz
    rw [uIcc_of_le huv]
    intro t ht
    exact pi0.hasFDerivAt.comp_hasDerivAt t (P.deriv t (subset ht))
  rw [← eq,← intervalIntegral.integral_const_mul]
  apply intervalIntegral.integral_mono_on_of_le_Ioo huv (hz.const_mul _)
    (S.integrable_piece P hu hv huv)
  intro t ht
  have hx := mul_le_mul_of_nonneg_left (fare_x (P.vel t)) hd
  have hh := mul_le_mul_of_nonneg_right (h t ht)
    ((norm_nonneg _).trans (fare_lower (P.vel t)))
  change 4 * d * P.vel t 0 ≤ S.slowness (P.γ t) * fare (P.vel t)
  linarith only [hx,hh]

theorem drop (P : Arc Cube.domain) :
    S.profile (1/2) (P.γ 0 0) - S.profile (1/2) (P.γ 1 0) ≤ S.length P := by
  have hpos := S.pos_real.le
  have ha := hpos.trans S.order_real
  have hnn := sub_nonneg.mpr S.order_real
  have hr := mul_nonneg hnn (le_max_right (1 / 2 - P.γ 1 0) 0)
  unfold profile length
  by_cases h0 : 1/2 ≤ P.γ 0 0
  · rw [max_eq_right (sub_nonpos.mpr h0)]
    have h := S.piece P le_rfl le_rfl zero_le_one hpos (fun _ _ => (S.slow_bounds _).1)
    linarith only [h,hr]
  rw [max_eq_left (sub_nonneg.mpr (le_of_not_ge h0))]
  by_cases he : (hitSet P).Nonempty
  · have hc : IsCompact (hitSet P) := isCompact_Icc.of_isClosed_subset
      (hit_closed P) (fun _ ht => ht.1)
    obtain ⟨t,ht,hfirst⟩ := hc.exists_isLeast he
    have hL := S.piece P le_rfl ht.1.2 ht.1.1 ha (fun r hr => by
      have e : P.γ r 0 < 1/2 := lt_of_not_ge fun hh =>
        (not_le_of_gt hr.2) (hfirst (show r ∈ hitSet P from
          ⟨⟨hr.1.le,hr.2.le.trans ht.1.2⟩,hh⟩))
      rw [slowness,if_pos e])
    have hR := S.piece P ht.1.1 le_rfl ht.1.2 hpos (fun _ _ => (S.slow_bounds _).1)
    rw [← intervalIntegral.integral_add_adjacent_intervals
      (S.integrable_piece P le_rfl ht.1.2 ht.1.1) (S.integrable_piece P ht.1.1 le_rfl ht.1.2)]
    linarith only [hL,hR,hr,mul_nonneg hnn (sub_nonneg.mpr ht.2)]
  · have low (t : ℝ) (ht : t ∈ Icc (0:ℝ) 1) : P.γ t 0 < 1/2 :=
      lt_of_not_ge fun hh => he ⟨t,ht,hh⟩
    rw [max_eq_left (sub_nonneg.mpr (low _ (right_mem_Icc.mpr zero_le_one)).le)]
    have h := S.piece P le_rfl le_rfl zero_le_one ha (fun t ht => by
      rw [slowness,if_pos (low t ⟨ht.1.le,ht.2.le⟩)])
    linarith only [h]

/-- The payoff is charged at the end of the piecewise-C¹ journey.
Under the closed-body convention boundary contact before stopping
is permitted inside an arc. -/
inductive Journey : E → ℝ → Prop
  | stop (x : E) (hx : x ∉ Cube.domain.inside) : Journey x (S.fee x)
  | join (P : Arc Cube.domain) (hi : P.γ 0 ∈ Cube.domain.inside) {c : ℝ}
      (tail : Journey (P.γ 1) c) : Journey (P.γ 0) (S.length P + c)

def pathValue (x : E) := sInf {c | S.Journey x c}

theorem body_le {x : E} (hx : x ∈ Cube.domain.body) : x 0 ≤ 1 :=
  closure_minimal (s := body) (t := {v : E | v 0 ≤ 1})
    (fun _ hy => (hy 0).2.le)
    (isClosed_le (EuclideanSpace.proj (0:Fin 3) : E →L[ℝ] ℝ).continuous continuous_const) hx

theorem below {x : E} {c : ℝ} (h : S.Journey x c) (hx : x ∈ Cube.domain.body) :
    S.profile (1/2) (x 0) ≤ c := by
  induction h with
  | stop x _ =>
    have he : max (1/2-x 0) 0 ≤ 1-x 0 :=
      max_le (by linarith) (sub_nonneg.mpr (body_le hx))
    unfold profile fee
    linarith only [mul_le_mul_of_nonneg_left he (sub_nonneg.mpr S.order_real)]
  | join P _ _ ih =>
    linarith only [S.drop P,ih (P.mem 1 (right_mem_Icc.mpr zero_le_one))]

end Finsler.Regular.Layer.Medium
end
