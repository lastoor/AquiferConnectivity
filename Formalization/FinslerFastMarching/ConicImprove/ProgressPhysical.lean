import ConicImprove.ProgressFrame

/-!
# Fast conic law in a turning Darcy field

This module eliminates the physical clock from the shifted ball, including
the slow branch. The open cone consists of rays meeting the open ball.
Even on such a ray *minimum* elapsed time is attained on the surface.
The normalized sections below are at ds=1; no extrapolated real-valued
formula is used on an infeasible input.
-/
noncomputable section
namespace Conic.Progress.Saddle
open Finsler.RegularError Set
open scoped InnerProductSpace

abbrev A := Wind.A
def β := (Real.sqrt 3)⁻¹
theorem βpos : 0 < β := by unfold β; positivity
theorem βle : β ≤ 1 := by
  apply inv_le_one_of_one_le₀
  exact Real.le_sqrt_of_sq_le (by norm_num)
theorem βsq : β^2 = 1/3 := by
  rw [β,inv_pow,Real.sq_sqrt (by norm_num),one_div]

/-- Differential of the inverse head chart. -/
def liftVel (x : Y) (q : ℝ) (b : Y) : E :=
  !₂[b 0,b 1,q-(x 1*b 0+x 0*b 1)]
theorem lift_progress (x b : Y) (q : ℝ) : ⟪w x, liftVel x q b⟫_ℝ = q := by
  rw [dot3]
  change x 1*b 0 + x 0*b 1 + 1*(q-(x 1*b 0+x 0*b 1))=q
  ring

theorem lift_flat (x : Y) (d : E) (q : ℝ) (h : ⟪w x,d⟫_ℝ = q) :
    liftVel x q (flat d) = d := by
  ext i
  fin_cases i
  · rfl
  · rfl
  · rw [dot3] at h
    change x 1*d 0 + x 0*d 1 + 1*d 2 = q at h
    change q-(x 1*d 0+x 0*d 1)=d 2
    linarith only [h]

def raw (x u : Y) : E := dir x + β • frame x u
def full (x u : Y) : E := (g x)⁻¹ • raw x u
def drift (x u : Y) := flat (full x u)
def cap (u : Y) := Real.sqrt (1-‖u‖^2)
def price (x u : Y) := ((g x)⁻¹)^2 * ((4-2*cap u)/3)
def tangent (x : Y) (q : ℝ) (b : Y) :=
  (Real.sqrt 3) • (g x • liftVel x q b - q • dir x)
def fast (x : Y) (q : ℝ) (b : Y) :=
  ((g x)⁻¹)^2 * ((4*q-2*Real.sqrt (q^2-‖tangent x q b‖^2))/3)

def law : Law Y Y A where
  b _ x a := drift x a.val
  F _ := fast

theorem full_progress (x u : Y) : ⟪w x,full x u⟫_ℝ = 1 := by
  rw [← dir_scale x,full,raw,real_inner_smul_left,real_inner_smul_right,
    inner_add_right,real_inner_smul_right,frame_orth,real_inner_self_eq_norm_sq,
    dir_norm,mul_zero,add_zero,one_pow,mul_one,mul_inv_cancel₀ (g_pos x).ne']

theorem lift_drift (x u : Y) : liftVel x 1 (drift x u) = full x u :=
  lift_flat x _ _ (full_progress x u)

theorem tangent_drift (x u : Y) : tangent x 1 (drift x u) = frame x u := by
  rw [tangent,lift_drift,full,smul_inv_smul₀ (g_pos x).ne',one_smul,raw,
    add_sub_cancel_left,β,smul_inv_smul₀ (by positivity)]

theorem tangent_orth (x b : Y) : ⟪dir x, tangent x 1 b⟫_ℝ = 0 := by
  have h := lift_progress x b 1
  rw [← dir_scale x,real_inner_smul_left] at h
  rw [tangent,real_inner_smul_right,inner_sub_right,real_inner_smul_right,h,
    one_smul,real_inner_self_eq_norm_sq,dir_norm]
  ring

/-- Surjectivity before imposing the radius test. Thus the normalized
law is not a manually restricted subset of the physical directions. -/
theorem drift_onto (x b : Y) : ∃ u : Y, drift x u = b := by
  obtain ⟨u,hu⟩ := frame_onto x _ (tangent_orth x b)
  refine ⟨u,?_⟩
  rw [drift,full,raw,hu,tangent,one_smul,β,inv_smul_smul₀ (by positivity),
    add_sub_cancel, inv_smul_smul₀ (g_pos x).ne']
  ext i; fin_cases i <;> rfl

theorem fast_one (x u : Y) : fast x 1 (drift x u) = price x u := by
  rw [fast,tangent_drift,frame_norm,one_pow,mul_one]
  rfl

theorem pair (σ : ℝ) (x : Y) (a : A) :
    law.pair σ x a = (drift x a.val,price x a.val) := by
  change (drift x a.val,fast x 1 (drift x a.val)) = _
  rw [fast_one]

theorem plane_slack (x u : Y) (t : ℝ) :
    12 * (g x)^2 * (‖full x u - t • w x‖^2 - (t*(g x / 2))^2) =
      (3*(g x)^2*t-4)^2 - 4*(1-‖u‖^2) := by
  have he : g x • (full x u - t • w x) =
      (1 - (g x)^2*t) • dir x + β • frame x u := by
    rw [smul_sub,full,smul_inv_smul₀ (g_pos x).ne',raw,← dir_scale x]
    module
  have hs : (g x)^2 * ‖full x u - t • w x‖^2 =
      (1 - (g x)^2*t)^2 + 1/3 * ‖u‖^2 := by
    rw [← mul_pow,← norm_smul_of_nonneg (g_pos x).le,he,norm_add_sq_real,
      real_inner_smul_left,real_inner_smul_right,frame_orth,norm_smul,norm_smul,
      Real.norm_eq_abs,Real.norm_eq_abs,mul_pow,mul_pow,sq_abs,sq_abs,βsq,
      dir_norm,frame_norm]
    ring
  linarith only [hs]

theorem plane_test (x u : Y) {t : ℝ} (ht : 0 < t) :
    ((full x u,t) ∈ Section (w x) (w x) (g x/2) ↔
      (3*(g x)^2*t-4)^2 ≤ 4*(1-‖u‖^2)) ∧
    ((full x u,t) ∈ StrictSection (w x) (w x) (g x/2) ↔
      (3*(g x)^2*t-4)^2 < 4*(1-‖u‖^2)) := by
  have hg := g_pos x
  have he := plane_slack x u t
  have h₀ : 0 < 12*(g x)^2 := by positivity
  have h₁ : 0 ≤ t*(g x/2) := by positivity
  simp only [Section,StrictSection,Set.mem_setOf_eq,full_progress,ht,true_and]
  constructor
  · rw [← sq_le_sq₀ (norm_nonneg _) h₁]
    constructor
    · intro h
      linarith only [he,mul_nonpos_of_nonneg_of_nonpos h₀.le (sub_nonpos.mpr h)]
    · intro h
      apply sub_nonpos.mp
      exact nonpos_of_mul_nonpos_right (he.trans_le (sub_nonpos.mpr h)) h₀
  · rw [← sq_lt_sq₀ (norm_nonneg _) h₁]
    constructor
    · intro h
      linarith only [he,mul_neg_of_pos_of_neg h₀ (sub_neg.mpr h)]
    · intro h
      exact sub_neg.mp (neg_of_mul_neg_right (he.trans_lt (sub_neg.mpr h)) h₀.le)

theorem price_bounds (x : Y) (a : A) : 0 < price x a.val ∧ price x a.val ≤ 2 := by
  have ha : 0 ≤ cap a.val ∧ cap a.val ≤ 1 := Wind.cap_bounds a
  have hg : 0 < ((g x)⁻¹)^2 := sq_pos_of_pos (inv_pos.mpr (g_pos x))
  have hs : ((g x)⁻¹)^2 ≤ 1 :=
    by simpa only [one_pow] using (sq_le_sq₀ (inv_pos.mpr (g_pos x)).le
      zero_le_one).mpr (inv_le_one_of_one_le₀ (g_floor x))
  have hm : 0 < (4-2*cap a.val)/3 := by linarith only [ha.2]
  exact ⟨mul_pos hg hm, (mul_le_of_le_one_left hm.le hs).trans (by linarith only [ha.1])⟩

theorem least_time (x : Y) (a : A) :
    IsLeast {t | (full x a.val,t) ∈ Section (w x) (w x) (g x/2)} (price x a.val) := by
  have hc : cap a.val ^ 2 = 1-‖a.val‖^2 := Wind.cap_sq a
  have he : 3*(g x)^2 * price x a.val - 4 = -2 * cap a.val := by
    unfold price
    have hg := (g_pos x).ne'
    field_simp
    ring
  refine ⟨(plane_test x _ (price_bounds x a).1).1.mpr ?_, ?_⟩
  · rw [he,mul_pow,hc]
    norm_num
  · intro t ht
    have hh := (plane_test x a.val (t:=t) ht.2.1).1.mp ht
    have hu : -(3*(g x)^2*t-4) ≤ 2*cap a.val := by
      apply le_of_sq_le_sq _ (mul_nonneg (by norm_num) ((show 0 ≤ cap a.val from Real.sqrt_nonneg _)))
      rw [neg_sq,mul_pow,hc]
      linarith only [hh]
    apply le_of_mul_le_mul_left _ (show 0 < 3*(g x)^2 from
      mul_pos (by norm_num) (sq_pos_of_pos (g_pos x)))
    linarith only [hu,he]

theorem penetrates (x u : Y) :
    (∃ t : ℝ, (full x u,t) ∈ StrictSection (w x) (w x) (g x/2)) ↔ ‖u‖ < 1 := by
  rw [← sq_lt_sq₀ (norm_nonneg u) zero_le_one,one_pow]
  constructor
  · rintro ⟨t,ht⟩
    have h := (plane_test x _ (t:=t) ht.2.1).2.mp ht
    linarith only [h,sq_nonneg (3*(g x)^2*t-4)]
  · intro h
    have hp : 0 < 3*(g x)^2 := mul_pos (by norm_num) (sq_pos_of_pos (g_pos x))
    refine ⟨4/(3*(g x)^2), (plane_test x u (div_pos (by norm_num) hp)).2.mpr ?_⟩
    rw [mul_div_cancel₀ _ hp.ne',sub_self]
    linarith only [h]

/-- Exact characterization of all normalized transverse velocities, the
strict domain, and the pointwise minimum over the physical time variable. -/
theorem physical_law (x b : Y) :
    ((∃ a : A, drift x a.val = b) ↔
      ∃ t : ℝ, (liftVel x 1 b,t) ∈ Section (w x) (w x) (g x/2)) ∧
    ((∃ a : A, Wind.allow a ∧ drift x a.val = b) ↔
      ∃ t : ℝ, (liftVel x 1 b,t) ∈ StrictSection (w x) (w x) (g x/2)) ∧
    ((∃ a : A, drift x a.val = b) →
      IsLeast {t | (liftVel x 1 b,t) ∈ Section (w x) (w x) (g x/2)} (fast x 1 b)) := by
  refine ⟨⟨?_,?_⟩,⟨?_,?_⟩,?_⟩
  · rintro ⟨a,rfl⟩
    rw [lift_drift]
    exact ⟨_,(least_time x a).1⟩
  · obtain ⟨u,rfl⟩ := drift_onto x b
    rw [lift_drift]
    rintro ⟨t,ht⟩
    have h := (plane_test x u (t:=t) ht.2.1).1.mp ht
    have hn : ‖u‖ ≤ 1 := by
      apply (sq_le_sq₀ (norm_nonneg _) zero_le_one).mp
      linarith only [h,sq_nonneg (3*(g x)^2*t-4)]
    exact ⟨⟨u,hn⟩,rfl⟩
  · rintro ⟨a,ha,rfl⟩
    rw [lift_drift]
    exact (penetrates _ _).mpr ha
  · obtain ⟨u,rfl⟩ := drift_onto x b
    rw [lift_drift,penetrates]
    exact fun hn => ⟨⟨u,hn.le⟩,hn,rfl⟩
  · rintro ⟨a,rfl⟩
    rw [lift_drift,fast_one]
    exact least_time x a

end Conic.Progress.Saddle
