import ConicImprove.BoundaryAligned
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Nonconstant-aperture point-target benchmarks, including the front

Exact primitives for a(s) = 1/(1+s), as used by the numerical reference.
For c=1 the strict cone narrows from transverse slope one to one half
between s=0 and s=1. The strict/closed reachability front is at transverse
distance log 2, with finite closed cost.
-/

noncomputable section
namespace ConicImprove.Boundary.Aligned
open MeasureTheory Set

theorem Medium.of_continuous {c l r : ℝ} {a : ℝ → ℝ} (hc : 0 ≤ c) (hlr : l < r)
    (ha : ContinuousOn a (Icc l r)) (hp : ∀ s ∈ Icc l r, 0 < a s) :
    Medium c a l r := by
  have hb : ContinuousOn (fun s => base c (a s)) (Icc l r) := by
    have hw : ContinuousOn (fun s => wind c (a s)) (Icc l r) :=
      ((ha.pow 2).add continuousOn_const).sqrt
    exact continuousOn_const.div (hw.add ha)
      (fun _ hs => (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (hp _ hs)).ne')
  exact ⟨hc,hlr,(ae_restrict_mem measurableSet_Ioc).mono
    (fun t ht => hp t (Ioc_subset_Icc_self ht)),
    ha.integrableOn_Icc.mono_set Ioc_subset_Icc_self,
    hb.integrableOn_Icc.mono_set Ioc_subset_Icc_self⟩

namespace Reciprocal

def speed (s : ℝ) := 1/(1+s)
def phi (q : ℝ) := Real.sqrt (1+q^2) - Real.log (1 + Real.sqrt (1+q^2))

variable {c l r s : ℝ}

theorem speed_pos (hs : 0 ≤ s) : 0 < speed s := by unfold speed; positivity

theorem medium (hc : 0 ≤ c) (hl : 0 ≤ l) (hlr : l < r) : Medium c speed l r := by
  apply Medium.of_continuous hc hlr
  · exact continuousOn_const.div (continuousOn_const.add continuousOn_id) (by
      intro t ht
      change 1 + t ≠ 0
      have ht0 := hl.trans ht.1
      positivity)
  · exact fun _ hs => speed_pos (hl.trans hs.1)

theorem width_exact (hl : 0 ≤ l) (hlr : l < r) :
    width speed l r = Real.log ((1+r)/(1+l)) := by
  have hr := hl.trans hlr.le
  rw [width, seg,← intervalIntegral.integral_of_le hlr.le,
    Real.log_div (by positivity) (by positivity)]
  apply intervalIntegral.integral_eq_sub_of_hasDerivAt (f:=fun x => Real.log (1+x)) _
    ((intervalIntegrable_iff_integrableOn_Ioc_of_le hlr.le).mpr
      (medium le_rfl hl hlr).speed)
  rw [uIcc_of_le hlr.le]
  intro t ht
  have ht0 := hl.trans ht.1
  exact ((hasDerivAt_id' t).const_add (1:ℝ)).log (by positivity)

theorem base_strong (hs : 0 ≤ s) :
    base 1 (speed s) = (1+s) / (1 + Real.sqrt (1+(1+s)^2)) := by
  have hq : 0 < 1+s := by positivity
  have hw : wind 1 (speed s) = Real.sqrt (1+(1+s)^2) / (1+s) := by
    unfold speed wind
    have h1 : (1/(1+s))^2 + 1 = (1+(1+s)^2) / (1+s)^2 := by
      rw [div_pow,one_pow,add_div,div_self (pow_ne_zero 2 hq.ne')]
    rw [h1,Real.sqrt_div (by positivity),Real.sqrt_sq hq.le]
  rw [base,hw,speed,← add_div,add_comm _ (1:ℝ),div_div_eq_mul_div,one_mul]

theorem base_critical (hs : 0 ≤ s) :
    base 0 (speed s) = (1+s) / 2 := by
  rw [base,wind,add_zero,Real.sqrt_sq (speed_pos hs).le,speed,← add_div,div_div_eq_mul_div]
  ring

theorem phi_deriv (hs : 0 ≤ s) :
    HasDerivAt (fun t => phi (1+t)) (base 1 (speed s)) s := by
  have hp : 0 < 1+(1+s)^2 := by positivity
  have hg := ((((hasDerivAt_id' s).const_add (1:ℝ)).pow 2).const_add (1:ℝ)).sqrt hp.ne'
  have hj := (hg.const_add (1:ℝ)).log (by positivity)
  apply (hg.sub hj).congr_deriv
  rw [base_strong hs]
  norm_num
  have hq := Real.sqrt_pos.mpr hp
  field_simp
  ring

theorem strong_clock (hl : 0 ≤ l) (hlr : l < r) :
    axial 1 speed l r = phi (1+r) - phi (1+l) := by
  rw [axial,seg,← intervalIntegral.integral_of_le hlr.le]
  apply intervalIntegral.integral_eq_sub_of_hasDerivAt (f:=fun t => phi (1+t)) _
    ((intervalIntegrable_iff_integrableOn_Ioc_of_le hlr.le).mpr
      (medium zero_le_one hl hlr).clock)
  rw [uIcc_of_le hlr.le]
  exact fun _ ht => phi_deriv (hl.trans ht.1)

theorem critical_clock (hl : 0 ≤ l) (hlr : l < r) :
    axial 0 speed l r = ((1+r)^2 - (1+l)^2)/4 := by
  rw [axial,seg,← intervalIntegral.integral_of_le hlr.le,sub_div]
  apply intervalIntegral.integral_eq_sub_of_hasDerivAt (f:=fun t => (1+t)^2/4) _
    ((intervalIntegrable_iff_integrableOn_Ioc_of_le hlr.le).mpr
      (medium le_rfl hl hlr).clock)
  rw [uIcc_of_le hlr.le]
  intro t ht
  apply ((((hasDerivAt_id' t).const_add (1:ℝ)).pow 2).div_const 4).congr_deriv
  rw [base_critical (hl.trans ht.1)]
  norm_num
  ring


/-- The exact clock used by the reciprocal strong-wind test. -/
theorem strong_reference (hl : 0 ≤ l) (hlr : l < r) {D : Set Y} (hD : Convex ℝ D)
    {x y : Y} (hx : x ∈ D) (hy : y ∈ D)
    (hf : ‖y-x‖ < Real.log ((1+r)/(1+l))) :
    IsLeast {T | Flight true 1 speed l r D x y T}
      (phi (1+r) - phi (1+l) + ‖y-x‖^2 /
        (Real.log ((1+r)/(1+l)) + Real.sqrt (Real.log ((1+r)/(1+l))^2 - ‖y-x‖^2))) := by
  have h := medium zero_le_one hl hlr
  rw [← width_exact hl hlr] at hf
  have hr : 0 < rad 1 (width speed l r) (y-x) := by
    rw [rad,one_mul,sub_pos]
    exact (sq_lt_sq₀ (norm_nonneg _) h.width_pos.le).mpr hf
  have ht := (point_target true h hD hx hy).2 ⟨hr.le,fun _ => hr⟩
  rw [time,strong_clock hl hlr,extra,rad,one_mul,width_exact hl hlr] at ht
  exact ht

theorem critical_reference (hl : 0 ≤ l) (hlr : l < r) {D : Set Y} (hD : Convex ℝ D)
    {x y : Y} (hx : x ∈ D) (hy : y ∈ D) :
    IsLeast {T | Flight true 0 speed l r D x y T}
      (((1+r)^2 - (1+l)^2)/4 + ‖y-x‖^2 / (2 * Real.log ((1+r)/(1+l)))) := by
  have ht := critical true (medium le_rfl hl hlr) hD hx hy
  rw [critical_clock hl hlr,width_exact hl hlr] at ht
  exact ht

/-- Concrete bounded cylinder extending beyond the reachability front. -/
def R := Real.log 2
def box := Metric.closedBall (0 : Y) (2*R)
def point (z : ℝ) : Y := z • EuclideanSpace.single 0 (1:ℝ)
def arrival (z : ℝ) := phi 2 - phi 1 + R - Real.sqrt (R^2-z^2)

theorem R_pos : 0 < R := Real.log_pos (by norm_num)

theorem width_unit : width speed 0 1 = R := by
  rw [width_exact le_rfl zero_lt_one]
  norm_num [R]

theorem point_norm {z : ℝ} (hz : 0 ≤ z) : ‖point z‖ = z := by
  simp [point,norm_smul,abs_of_nonneg hz]

theorem distance {δ : ℝ} (hδ : 0 ≤ δ) :
    ‖point R - point (R-δ)‖ = δ := by
  rw [point,point,← sub_smul,sub_sub_cancel]
  exact point_norm hδ

theorem endpoint {z : ℝ} (hz : 0 ≤ z) (hb : z ≤ 2*R) :
    point z ∈ box := by
  rw [box,Metric.mem_closedBall,dist_zero_right,point_norm hz]; exact hb

theorem origin : 0 ∈ box := Metric.mem_closedBall_self (by have := R_pos; positivity)

/-- A continuously narrowing cone. Its front is at R = log 2, *not*
the aperture at either endpoint. -/
theorem reachability {z : ℝ} (hz : 0 ≤ z) (hb : z ≤ 2*R) :
    ((∃ T, Flight true 1 speed 0 1 box 0 (point z) T) ↔ z < R) ∧
    ((∃ T, Flight false 1 speed 0 1 box 0 (point z) T) ↔ z ≤ R) := by
  have h := medium zero_le_one le_rfl zero_lt_one
  have hD : Convex ℝ box := convex_closedBall _ _
  have hs := (point_target true h hD origin (endpoint hz hb)).1
  have hc := (point_target false h hD origin (endpoint hz hb)).1
  rw [← hs,← hc,rad,width_unit,sub_zero,one_mul,point_norm hz]
  have hm := sq_lt_sq₀ hz R_pos.le
  have hn := sq_le_sq₀ hz R_pos.le
  simp only [Test,sub_pos,sub_nonneg,hm,hn]
  exact ⟨⟨fun h' => h'.2 trivial,fun h' => ⟨h'.le,fun _ => h'⟩⟩,
    ⟨fun h' => h'.1,fun h' => ⟨h',by simp⟩⟩⟩

theorem least {z : ℝ} {strict : Bool} (hz : 0 ≤ z) (hb : z ≤ R)
    (hs : strict = true → z < R) :
    IsLeast {T | Flight strict 1 speed 0 1 box 0 (point z) T} (arrival z) := by
  have he := endpoint hz (show z ≤ 2*R by linarith only [hb,R_pos])
  have hr : Test strict (rad 1 R (point z)) := by
    rw [rad,one_mul,point_norm hz]
    exact ⟨sub_nonneg.mpr ((sq_le_sq₀ hz R_pos.le).mpr hb),
      fun ht => sub_pos.mpr ((sq_lt_sq₀ hz R_pos.le).mpr (hs ht))⟩
  have hi := (point_target strict (medium zero_le_one le_rfl zero_lt_one)
    (show Convex ℝ box from convex_closedBall _ _) origin he).2
  rw [width_unit,sub_zero] at hi
  have hh := hi hr
  have hg := extra_slack R_pos hr.1
  rw [rad,one_mul,one_mul,point_norm hz] at hg
  rw [time, strong_clock le_rfl zero_lt_one, width_unit,show (1:ℝ)+1=2 by norm_num,add_zero] at hh
  rw [arrival,show phi 2 - phi 1 + R - √(R^2-z^2) =
    phi 2 - phi 1 + extra 1 R (point z) by linarith only [hg]]
  exact hh

/-- A small perturbation on opposite sides of the front changes
reachability. At grazing itself only the closed extension arrives. -/
theorem front {δ : ℝ} (hδ : 0 < δ) (hb : δ ≤ R) :
    IsLeast {T | Flight true 1 speed 0 1 box 0 (point (R-δ)) T} (arrival (R-δ)) ∧
    IsLeast {T | Flight false 1 speed 0 1 box 0 (point R) T} (arrival R) ∧
    (¬∃ T, Flight true 1 speed 0 1 box 0 (point R) T) ∧
    (¬∃ T, Flight false 1 speed 0 1 box 0 (point (R+δ)) T) := by
  have hd := (reachability R_pos.le (by linarith only [R_pos])).1
  have hout := (reachability (add_pos R_pos hδ).le (by linarith only [hb])).2
  exact ⟨least (sub_nonneg.mpr hb) (sub_le_self _ hδ.le) (fun _ => sub_lt_self _ hδ),
    least R_pos.le le_rfl (by simp),mt hd.mp (lt_irrefl _),
    mt hout.mp (not_le.mpr (lt_add_of_pos_right _ hδ))⟩

/-- A sharp square-root cusp at a fixed strictly downstream slice. -/
theorem front_error {δ : ℝ} (hδ : 0 ≤ δ) (hb : δ ≤ R) :
    Real.sqrt (R*δ) ≤ arrival R - arrival (R-δ) ∧
      arrival R - arrival (R-δ) ≤ Real.sqrt (2*R*δ) := by
  have he : arrival R - arrival (R-δ) = Real.sqrt (R^2 - (R-δ)^2) := by
    rw [arrival,arrival,sub_self,Real.sqrt_zero]
    ring
  rw [he]
  exact ⟨Real.sqrt_le_sqrt (by linarith only [mul_le_mul_of_nonneg_right hb hδ]),
    Real.sqrt_le_sqrt (by linarith only [sq_nonneg δ])⟩

end Reciprocal
end ConicImprove.Boundary.Aligned
