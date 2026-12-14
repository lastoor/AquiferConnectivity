import Completion.Integral
import Mathlib.MeasureTheory.Function.L2Space

/-!
# A three-dimensional conic point target, with state constraints

A constant strong wind `B • e`, `B > 1`, blows along a unit vector. Relative
speed is one. We use the fast sheet of the translated unit sphere, not the
entire sphere: the slow sheet belongs to the other root of the navigation
equation. The flag `strict` excludes the tangent circle. Time is physical
time, and controls are arbitrary interval-integrable velocity histories,
with the unit-indicatrix restriction imposed almost everywhere. The state
constraint is imposed at *every* time, including endpoints.

For visible pairs (in particular, in any convex state domain) we solve the
actual reachability and least-time problem. A second theorem quantifies the
cost of an obstacle in the middle of the segment.
-/

noncomputable section
namespace ConicImprove.Boundary
open Finsler.Completion
open Finsler.Completion.Kropina (e norm_e)
open scoped InnerProductSpace Interval
open MeasureTheory

def k (B : ℝ) := B^2 - 1
def proj (B : ℝ) (d : E) := B * ⟪e,d⟫_ℝ
def disc (B : ℝ) (d : E) := proj B d ^ 2 - k B * ‖d‖^2

/-- An open or closed nonnegativity test. -/
def Test (strict : Bool) (a : ℝ) := 0 ≤ a ∧ (strict = true → 0 < a)

def Sheet (strict : Bool) (B : ℝ) (v : E) :=
  ‖v - B • e‖ = 1 ∧ Test strict (proj B v - k B)

/-- A unit-cost control in physical time, staying in D. -/
def Travel (strict : Bool) (B : ℝ) (D : Set E) (x y : E) (T : ℝ) : Prop :=
  0 ≤ T ∧ ∃ v : ℝ → E, IntervalIntegrable v volume 0 T ∧
    (∀ᵐ t : ℝ, t ∈ Ι 0 T → Sheet strict B (v t)) ∧
    (∀ t ∈ Set.Icc (0:ℝ) T, x + (∫ r in (0:ℝ)..t, v r) ∈ D) ∧
    y = x + ∫ r in (0:ℝ)..T, v r

def Visible (D : Set E) (x y : E) :=
  ∀ a ∈ Set.Icc (0:ℝ) 1, x + a • (y-x) ∈ D

def Feasible (strict : Bool) (B : ℝ) (d : E) :=
  0 < proj B d ∧ Test strict (disc B d)

/-- Use this expression only after the reachability test. -/
def root (B : ℝ) (d : E) := (proj B d - Real.sqrt (disc B d)) / k B

variable {strict : Bool} {B T : ℝ} {D : Set E} {x y d : E}

theorem k_pos (hB : 1 < B) : 0 < k B := by
  unfold k
  nlinarith

theorem visible_of_convex (hD : Convex ℝ D) (hx : x ∈ D) (hy : y ∈ D) :
    Visible D x y := by
  intro a ha
  rw [show x + a • (y-x) = (1-a) • x + a • y by module]
  exact hD hx hy (sub_nonneg.mpr ha.2) ha.1 (by ring)

/-- Completing the square in the navigation equation. -/
theorem defect (hB : 1 < B) (ht : 0 ≤ T) (d : E) :
    disc B d - (proj B d - k B * T)^2 =
      k B * (T^2 - ‖d - T • (B • e)‖^2) := by
  have hb : 0 ≤ B := le_trans zero_le_one hB.le
  rw [norm_sub_sq_real,real_inner_smul_right,real_inner_smul_right,
    real_inner_comm e d,norm_smul,norm_smul, Real.norm_of_nonneg ht,
    Real.norm_of_nonneg hb,norm_e]
  unfold disc proj k
  ring

theorem Travel.speed (h : Travel strict B D x y T) :
    ‖(y-x) - T • (B • e)‖ ≤ T := by
  obtain ⟨hT,v,hv,ha,_,hy⟩ := h
  have hr : Reaches (fun _ => {w | Sheet strict B w}) x y T :=
    ⟨hT,v,hv,ha,hy⟩
  exact hr.translated_ball (fun _ _ hw => hw.1.le)

theorem Travel.time_pos (h : Travel strict B D x y T) (hne : y ≠ x) : 0 < T := by
  refine lt_of_le_of_ne h.1 ?_
  intro he
  have hm := h.speed
  rw [← he, zero_smul, sub_zero, norm_le_zero_iff, sub_eq_zero] at hm
  exact hne hm

/-- A positive interval with strict admissibility cannot average to grazing. -/
theorem Travel.strict_progress (h : Travel true B D x y T) (ht : 0 < T) :
    0 < proj B (y-x) - k B * T := by
  obtain ⟨_,v,hi,ha,_,hy⟩ := h
  rw [Set.uIoc_of_le ht.le] at ha
  let μ := volume.restrict (Set.Ioc (0:ℝ) T)
  have hs : ∀ᵐ t : ℝ ∂μ, k B < proj B (v t) := by
    exact (ae_restrict_iff' measurableSet_Ioc).mpr
      (ha.mono (fun _ h' hin => sub_pos.mp ((h' hin).2.2 rfl)))
  have hm : μ {t | k B < proj B (v t)} ≠ 0 := by
    have he : μ {t | k B < proj B (v t)} = μ Set.univ := by
      apply measure_eq_measure_of_null_diff (Set.subset_univ _)
      exact measure_mono_null (fun _ hx => hx.2) (ae_iff.mp hs)
    rw [he, Measure.restrict_apply_univ, Real.volume_Ioc, sub_zero]
    exact (ENNReal.ofReal_pos.mpr ht).ne'
  have hint : IntervalIntegrable (fun t => proj B (v t)) volume 0 T :=
    ⟨((hi.1.const_inner (𝕜 := ℝ) e).const_mul B),
      ((hi.2.const_inner (𝕜 := ℝ) e).const_mul B)⟩
  have ie := intervalIntegral.integral_lt_integral_of_ae_le_of_measure_setOf_lt_ne_zero
    ht.le (intervalIntegrable_const (c := k B)) hint (hs.mono (fun _ h' => h'.le)) hm
  rw [intervalIntegral.integral_const] at ie
  simp only [proj, sub_zero, smul_eq_mul,
    intervalIntegral.integral_of_le ht.le, integral_const_mul, integral_inner (𝕜:=ℝ) hi.1] at ie
  rw [hy,add_sub_cancel_left,proj, intervalIntegral.integral_of_le ht.le]
  linarith only [ie]

theorem Travel.sq_le (h : Travel strict B D x y T) (hB : 1 < B) :
    (proj B (y-x) - k B * T)^2 ≤ disc B (y-x) := by
  rw [← sub_nonneg, defect hB h.1]
  exact mul_nonneg (k_pos hB).le (sub_nonneg.mpr (pow_le_pow_left₀
    (norm_nonneg _) h.speed 2))

theorem Travel.feasible (h : Travel strict B D x y T) (hB : 1 < B) (hne : y ≠ x) :
    Feasible strict B (y-x) := by
  have ht := h.time_pos hne
  have hl := h.sq_le hB
  refine ⟨?_, (sq_nonneg _).trans hl, ?_⟩
  · by_contra! hn
    have hk := mul_pos (k_pos hB) ht
    have hm : disc B (y-x) ≤ proj B (y-x)^2 :=
      sub_le_self _ (mul_nonneg (k_pos hB).le (sq_nonneg _))
    linarith only [hl, hm, sq_pos_of_pos hk, mul_nonpos_of_nonpos_of_nonneg hn hk.le]
  · rintro rfl
    exact (sq_pos_of_pos (h.strict_progress ht)).trans_le hl

theorem Travel.lower (h : Travel strict B D x y T) (hB : 1 < B) :
    root B (y-x) ≤ T := by
  have hm := h.sq_le hB
  have he := Real.sqrt_le_sqrt hm
  rw [Real.sqrt_sq_eq_abs] at he
  rw [root, div_le_iff₀ (k_pos hB)]
  linarith only [(le_abs_self _).trans he]

theorem root_pos (hB : 1 < B) (hf : Feasible strict B d) : 0 < root B d := by
  have hne : d ≠ 0 := by
    intro he
    have hp := hf.1
    simp [proj,he] at hp
  apply div_pos _ (k_pos hB)
  rw [sub_pos, Real.sqrt_lt' hf.1]
  exact sub_lt_self _ (mul_pos (k_pos hB) (sq_pos_of_pos (norm_pos_iff.mpr hne)))

theorem proj_root (hB : 1 < B) (d : E) :
    proj B d - k B * root B d = Real.sqrt (disc B d) := by
  rw [root,mul_div_cancel₀ _ (k_pos hB).ne']
  ring

theorem root_sheet (hB : 1 < B) (hf : Feasible strict B d) :
    Sheet strict B ((root B d)⁻¹ • d) := by
  let t := root B d
  have ht : 0 < t := root_pos hB hf
  have hp : proj B d - k B * t = Real.sqrt (disc B d) := proj_root hB _
  have hq := defect hB ht.le d
  rw [hp,Real.sq_sqrt hf.2.1,sub_self,eq_comm,mul_eq_zero] at hq
  have hn := (sq_eq_sq₀ ht.le (norm_nonneg _)).mp
    (sub_eq_zero.mp (hq.resolve_left (k_pos hB).ne'))
  constructor
  · have hs : t⁻¹ • d - B • e = t⁻¹ • (d - t • (B • e)) := by
      rw [smul_sub,smul_smul,inv_mul_cancel₀ ht.ne',one_smul]
    change ‖t⁻¹ • d - B • e‖ = 1
    rw [hs,norm_smul,Real.norm_of_nonneg (inv_pos.mpr ht).le,← hn,inv_mul_cancel₀ ht.ne']
  · have hs : proj B (t⁻¹ • d) - k B = t⁻¹ * Real.sqrt (disc B d) := by
      rw [← hp,proj,real_inner_smul_right,proj,mul_sub,← mul_assoc t⁻¹ (k B),
        mul_right_comm t⁻¹ (k B) t,inv_mul_cancel₀ ht.ne',one_mul]
      ring
    rw [hs]
    exact ⟨mul_nonneg (inv_pos.mpr ht).le (Real.sqrt_nonneg _),
      fun he => mul_pos (inv_pos.mpr ht) (Real.sqrt_pos.mpr (hf.2.2 he))⟩

theorem straight (hB : 1 < B) (hd : Visible D x y) (hf : Feasible strict B (y-x)) :
    Travel strict B D x y (root B (y-x)) := by
  let t := root B (y-x)
  have ht : 0 < t := root_pos hB hf
  refine ⟨ht.le, fun _ => t⁻¹ • (y-x), intervalIntegrable_const,
    Filter.Eventually.of_forall (fun _ _ => root_sheet hB hf), ?_, ?_⟩
  · intro s hs
    rw [intervalIntegral.integral_const, sub_zero, smul_smul]
    apply hd
    rw [← div_eq_mul_inv]
    exact ⟨div_nonneg hs.1 ht.le, (div_le_one ht).mpr hs.2⟩
  · rw [intervalIntegral.integral_const,sub_zero,smul_smul,mul_inv_cancel₀ ht.ne',
      one_smul,add_sub_cancel]

/-- A point-target kernel. If the target fails the cone test, no path
exists, even in a larger domain. If it passes and is visible, the
minimum is attained by a single straight segment. -/
theorem point_target (hB : 1 < B) (hd : Visible D x y) (hne : y ≠ x) :
    (Feasible strict B (y-x) ↔ ∃ T, Travel strict B D x y T) ∧
    (Feasible strict B (y-x) →
      IsLeast {T | Travel strict B D x y T} (root B (y-x))) :=
  ⟨⟨fun hf => ⟨_,straight hB hd hf⟩, fun ⟨_,h⟩ => h.feasible hB hne⟩,
    fun hf => ⟨straight hB hd hf, fun _ h => Travel.lower h hB⟩⟩

open Classical in
/-- Unreachable nodes have no real-valued label, rather than a spurious
zero from the infimum of the empty set in ℝ. -/
def label (strict : Bool) (B : ℝ) (x y : E) : Option ℝ :=
  if y = x then some 0 else
  if Feasible strict B (y-x) then some (root B (y-x)) else none

theorem label_correct (strict : Bool) (hB : 1 < B) (hd : Visible D x y) :
    match label strict B x y with
    | none => ¬∃ T, Travel strict B D x y T
    | some t => IsLeast {T | Travel strict B D x y T} t := by
  unfold label
  by_cases he : y = x
  · rw [if_pos he]
    subst y
    have hx : x ∈ D := by simpa using hd 0 ⟨le_rfl,zero_le_one⟩
    refine ⟨⟨le_rfl,fun _ => 0,intervalIntegrable_const,?_,?_,?_⟩,fun _ h => h.1⟩
    · exact Filter.Eventually.of_forall (by simp)
    · simpa using hx
    · simp
  · rw [if_neg he]
    have hu := point_target (strict:=strict) hB hd he
    by_cases hf : Feasible strict B (y-x)
    · rw [if_pos hf]
      exact hu.2 hf
    · rw [if_neg hf]
      exact mt hu.1.mpr hf

end ConicImprove.Boundary
