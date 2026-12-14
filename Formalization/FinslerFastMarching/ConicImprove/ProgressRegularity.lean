import ConicImprove.ProgressPhysical
import ConicImprove.WindNet

/-!
# Uniform estimates for the turning saddle

The right-hand side and running fee are globally bounded by 2 and
7-Lipschitz in the transverse state. No control Lipschitz constant for
the fee at grazing is needed. The *same* finite graph net as for the
longitudinal example suffices because the reflection preserves distances
and the varying scalar coefficients here do not exceed the net weights.
-/
noncomputable section
namespace Conic.Progress.Saddle
open Finsler.RegularError Set
open scoped InnerProductSpace

theorem inv_le (x : Y) : (g x)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (g_floor x)
theorem inv_nonneg (x : Y) : 0 ≤ (g x)⁻¹ := (inv_pos.mpr (g_pos x)).le

theorem g_gap (x y : Y) : |g x - g y| ≤ ‖x-y‖ :=
  (abs_norm_sub_norm_le _ _).trans_eq (w_gap x y)
theorem inv_gap (x y : Y) : |(g x)⁻¹ - (g y)⁻¹| ≤ ‖x-y‖ := by
  have hx := g_pos x
  have hy := g_pos y
  rw [show (g x)⁻¹ - (g y)⁻¹ = (g y - g x)/(g x*g y) by field_simp,
    abs_div,abs_of_pos (mul_pos hx hy),abs_sub_comm]
  exact (div_le_self (abs_nonneg _) (one_le_mul_of_one_le_of_one_le
    (g_floor x) (g_floor y))).trans (g_gap x y)

theorem inv_sq_gap (x y : Y) : |((g x)⁻¹)^2 - ((g y)⁻¹)^2| ≤ 2*‖x-y‖ := by
  rw [sq_sub_sq,abs_mul,abs_of_nonneg (add_nonneg (inv_nonneg x) (inv_nonneg y))]
  exact mul_le_mul (by linarith only [inv_le x,inv_le y]) (inv_gap x y) (abs_nonneg _)
    (by norm_num)

theorem raw_bound (x : Y) (a : A) : ‖raw x a.val‖ ≤ 2 := by
  apply (norm_add_le _ _).trans
  rw [dir_norm,norm_smul_of_nonneg βpos.le,frame_norm]
  have h := mul_le_of_le_one_left (norm_nonneg a.val) βle
  linarith only [h,a.2]

theorem drift_bound (x : Y) (a : A) : ‖drift x a.val‖ ≤ 2 := by
  apply (flat_le _).trans
  rw [full,norm_smul_of_nonneg (inv_nonneg x)]
  exact (mul_le_of_le_one_left (norm_nonneg _) (inv_le x)).trans (raw_bound x a)

theorem raw_gap (x y : Y) (a : A) : ‖raw x a.val - raw y a.val‖ ≤ 5*‖x-y‖ := by
  rw [show raw x a.val - raw y a.val = dir x - dir y + β • (frame x a.val - frame y a.val)
    by unfold raw; module]
  apply (norm_add_le _ _).trans
  rw [norm_smul_of_nonneg βpos.le]
  have h := mul_le_of_le_one_left (norm_nonneg (frame x a.val - frame y a.val)) βle
  linarith only [h,frame_gap x y _ a.2,dir_gap x y]

theorem drift_gap (x y : Y) (a : A) :
    ‖drift x a.val - drift y a.val‖ ≤ 7*‖x-y‖ := by
  rw [drift,drift,← flat_sub]
  apply (flat_le _).trans
  rw [show full x a.val - full y a.val = (g x)⁻¹ • (raw x a.val - raw y a.val) +
      ((g x)⁻¹-(g y)⁻¹) • raw y a.val by unfold full; module]
  apply (norm_add_le _ _).trans
  rw [norm_smul_of_nonneg (inv_nonneg x),norm_smul,Real.norm_eq_abs]
  have h := (mul_le_of_le_one_left (norm_nonneg _) (inv_le x)).trans (raw_gap x y a)
  have k := mul_le_mul (inv_gap x y) (raw_bound y a) (norm_nonneg _) (norm_nonneg _)
  linarith only [h,k]

theorem price_gap (x y : Y) (a : A) :
    |price x a.val - price y a.val| ≤ 7*‖x-y‖ := by
  have ha : 0 ≤ cap a.val ∧ cap a.val ≤ 1 := Wind.cap_bounds a
  have hh : |(4-2*cap a.val)/3| ≤ 2 := abs_le.mpr
    ⟨by linarith only [ha.2],by linarith only [ha.1]⟩
  rw [price,price,← sub_mul,abs_mul]
  exact (mul_le_mul (inv_sq_gap x y) hh (abs_nonneg _) (by positivity)).trans
    (by linarith only [norm_nonneg (x-y)])

theorem drift_control (x u v : Y) : ‖drift x u - drift x v‖ ≤ ‖u-v‖ := by
  rw [drift,drift,← flat_sub]
  apply (flat_le _).trans
  rw [full,full,← smul_sub,norm_smul_of_nonneg (inv_nonneg x),raw,raw,
    add_sub_add_left_eq_sub,← smul_sub,norm_smul_of_nonneg βpos.le,
    ← frame_sub,frame_norm]
  exact (mul_le_of_le_one_left (mul_nonneg βpos.le (norm_nonneg _)) (inv_le x)).trans
    (mul_le_of_le_one_left (norm_nonneg _) βle)

theorem fee_control (x : Y) (a b : A) :
    |price x a.val - price x b.val| ≤ |Wind.fee 1 a - Wind.fee 1 b| := by
  have hp : 0 ≤ (g x)⁻¹^2/3 := by positivity
  have hs : (g x)⁻¹^2/3 ≤ 1 := by
    have hh := (sq_le_sq₀ (inv_nonneg x) zero_le_one).mpr (inv_le x)
    linarith only [hh]
  have he : price x a.val - price x b.val =
      (g x)⁻¹^2/3 * (Wind.fee 1 a - Wind.fee 1 b) := by
    unfold price cap Wind.fee Wind.cap
    ring
  rw [he,abs_mul,abs_of_nonneg hp]
  exact mul_le_of_le_one_left (abs_nonneg _) hs

def dataPair (x : Y) (a : A) : Y × ℝ := (drift x a.val,price x a.val)
theorem data_bound (x : Y) (a : A) : ‖dataPair x a‖ ≤ 2 := by
  rw [dataPair,Prod.norm_def,Real.norm_eq_abs,abs_of_pos (price_bounds x a).1]
  exact max_le (drift_bound x a) (price_bounds x a).2

theorem data_gap (x y : Y) (a : A) : ‖dataPair x a-dataPair y a‖ ≤ 7*‖x-y‖ := by
  rw [Prod.norm_def,Real.norm_eq_abs]
  exact max_le (drift_gap x y a) (price_gap x y a)

theorem drift_cont : Continuous (fun p : Y × A => drift p.1 p.2.val) := by
  suffices h : LipschitzWith 8 (fun p : Y × A => drift p.1 p.2.val) from h.continuous
  apply LipschitzWith.of_dist_le_mul
  rintro ⟨x,a⟩ ⟨y,b⟩
  simp only [Prod.dist_eq, Subtype.dist_eq,dist_eq_norm]
  push_cast
  have h := norm_sub_le_norm_sub_add_norm_sub (drift x a.val) (drift y a.val) (drift y b.val)
  linarith only [h,drift_gap x y a,drift_control y a.val b.val,
    le_max_left ‖x-y‖ ‖a.val-b.val‖,le_max_right ‖x-y‖ ‖a.val-b.val‖]

theorem g_cont : Continuous g := by
  suffices h : LipschitzWith 1 g from h.continuous
  apply LipschitzWith.of_dist_le_mul
  intro x y
  rw [Real.dist_eq,dist_eq_norm]
  simpa using g_gap x y

theorem data_cont : Continuous (fun p : Y × A => dataPair p.1 p.2) := by
  have hi : Continuous (fun p : Y × A => (g p.1)⁻¹) :=
    (g_cont.comp continuous_fst).inv₀ (fun p => (g_pos p.1).ne')
  have hc : Continuous (fun p : Y × A => cap p.2.val) :=
    Wind.cap_continuous.comp continuous_snd
  exact drift_cont.prodMk ((hi.pow 2).mul
    ((continuous_const.sub (continuous_const.mul hc)).div_const _))

theorem data_compact (x : Y) : IsCompact (range (dataPair x)) := by
  have hh : IsCompact {v : Y | ‖v‖ ≤ 1} := by
    simpa [Metric.closedBall] using isCompact_closedBall (0:Y) 1
  letI : CompactSpace A := isCompact_iff_compactSpace.mp hh
  have h : Continuous (fun a : A => (x,a)) := continuous_const.prodMk continuous_id
  have h' := isCompact_range (data_cont.comp h)
  exact h'

theorem drift_mix (x u v : Y) {p q : ℝ} (ht : p+q=1) :
    drift x (p • u + q • v) = p • drift x u + q • drift x v := by
  rw [drift,drift,drift,← flat_mix]
  apply congrArg flat
  simp only [full,raw,frame_mix]
  rw [show q=1-p by linarith only [ht]]
  module

theorem price_mix (x : Y) (a b : A) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (ht : p+q=1) :
    price x (Wind.mix a b p q hp hq ht).val ≤ p * price x a.val + q * price x b.val := by
  have h : p*cap a.val + q*cap b.val ≤ cap (Wind.mix a b p q hp hq ht).val :=
    Wind.cap_mix a b hp hq ht
  unfold price
  linarith only [mul_le_mul_of_nonneg_left h (sq_nonneg (g x)⁻¹),
    congrArg (fun t => t*((g x)⁻¹)^2) ht]

theorem data_mixes (x : Y) : Conic.Physical.Mixes (dataPair x) :=
  fun a b p q hp hq ht => ⟨Wind.mix a b p q hp hq ht,drift_mix x _ _ ht,price_mix x a b hp hq ht⟩

end Conic.Progress.Saddle
