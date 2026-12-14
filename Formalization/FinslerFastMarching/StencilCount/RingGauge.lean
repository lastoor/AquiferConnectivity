import StencilCount.Lower
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FinCases

/-! # The smooth asymmetric gauge in the 3D ring example -/

namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section

abbrev Space := EuclideanSpace ℝ (Fin 3)

/-- Euclidean 2-norm, in scalar coordinates. -/
def hyp (a b : ℝ) := Real.sqrt (a^2+b^2)

lemma hyp_nn (a b : ℝ) : 0 ≤ hyp a b := Real.sqrt_nonneg _

lemma hyp_sq (a b : ℝ) : hyp a b ^ 2 = a^2+b^2 :=
  Real.sq_sqrt (by positivity)

lemma hyp_abs (a b : ℝ) : |a| ≤ hyp a b := by
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (le_add_of_nonneg_right (sq_nonneg _))

lemma hyp_triangle (a b c d : ℝ) :
    hyp (a+c) (b+d) ≤ hyp a b + hyp c d := by
  have hcs : a*c + b*d ≤ hyp a b * hyp c d := by
    have h : (a*c + b*d)^2 ≤ (hyp a b * hyp c d)^2 := by
      rw [mul_pow, hyp_sq, hyp_sq]
      nlinarith only [sq_nonneg (a*d-b*c)]
    exact (le_abs_self _).trans ((sq_le_sq.mp h).trans_eq
      (abs_of_nonneg (mul_nonneg (hyp_nn a b) (hyp_nn c d))))
  apply (Real.sqrt_le_left (add_nonneg (hyp_nn a b) (hyp_nn c d))).mpr
  nlinarith only [hcs, hyp_sq a b, hyp_sq c d]

lemma hyp_scale (a b t : ℝ) (ht : 0 ≤ t) :
    hyp (t*a) (t*b) = t * hyp a b := by
  unfold hyp
  rw [mul_pow, mul_pow, ← mul_add, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq ht]

lemma hyp_upper (a b : ℝ) : hyp a b ≤ |a| + |b| := by
  apply (Real.sqrt_le_left (add_nonneg (abs_nonneg a) (abs_nonneg b))).mpr
  nlinarith only [sq_abs a, sq_abs b, mul_nonneg (abs_nonneg a) (abs_nonneg b)]

lemma hyp_mono {a b c d : ℝ} (ha : a ≤ c) (hb : 0 ≤ b) (hbd : b ≤ d) :
    a + hyp a b ≤ c + hyp c d := by
  have h : hyp a b ≤ hyp c b + (c-a) := by
    have t := hyp_triangle c b (a-c) 0
    rw [add_sub_cancel, add_zero, show hyp (a-c) 0 = c-a by
      simp [hyp, Real.sqrt_sq_eq_abs, abs_of_nonpos (sub_nonpos.mpr ha)]] at t
    exact t
  have h' : hyp c b ≤ hyp c d := Real.sqrt_le_sqrt (by nlinarith)
  linarith

def flat (ε : ℝ) (x : Space) : Space := !₂[x 0, x 1, ε * x 2]
def bend (ε : ℝ) (x : Space) := ‖flat ε x‖ - x 2
def base (ε : ℝ) (x : Space) := ε * ‖x‖

/-- Fε(v) = b + (a + √(a²+b²))/2, where b = ε‖v‖ and
a = √(v₁² + v₂² + ε² v₃²) − v₃. -/
def ringGauge (ε : ℝ) (x : Space) :=
  base ε x + (bend ε x + hyp (bend ε x) (base ε x))/2

lemma coord_sq (x : Space) : ‖x‖^2 = (x 0)^2 + (x 1)^2 + (x 2)^2 := by
  rw [PiLp.norm_sq_eq_of_L2]
  simp [Fin.sum_univ_succ, Real.norm_eq_abs, sq_abs, add_assoc]

lemma flat_sq (ε : ℝ) (x : Space) :
    ‖flat ε x‖^2 = (x 0)^2 + (x 1)^2 + (ε*x 2)^2 := by
  rw [coord_sq]
  rfl

lemma flat_add (ε : ℝ) (x y : Space) : flat ε (x+y) = flat ε x + flat ε y := by
  ext i
  fin_cases i
  · rfl
  · rfl
  · change ε * (x 2 + y 2) = ε*x 2 + ε*y 2
    ring

lemma flat_smul (ε t : ℝ) (x : Space) : flat ε (t • x) = t • flat ε x := by
  ext i
  fin_cases i
  · rfl
  · rfl
  · change ε * (t * x 2) = t * (ε * x 2)
    ring

lemma flat_ne {ε : ℝ} (he : 0 < ε) {x : Space} (hx : x ≠ 0) : flat ε x ≠ 0 := by
  intro h
  apply hx
  ext i
  have hh := congrArg (fun y : Space => y i) h
  fin_cases i
  · exact hh
  · exact hh
  · change ε * x 2 = 0 at hh
    exact (mul_eq_zero.mp hh).resolve_left he.ne'

lemma flat_le {ε : ℝ} (he : 0 < ε) (he1 : ε ≤ 1) (x : Space) :
    ‖flat ε x‖ ≤ ‖x‖ := by
  have h : ‖flat ε x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
    rw [flat_sq, coord_sq x, mul_pow]
    have he2 : ε^2 ≤ 1 := by nlinarith
    exact add_le_add le_rfl (mul_le_of_le_one_left (sq_nonneg _) he2)
  exact (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp h

lemma bend_add (ε : ℝ) (x y : Space) :
    bend ε (x+y) ≤ bend ε x + bend ε y := by
  unfold bend
  rw [flat_add, PiLp.add_apply]
  linarith only [norm_add_le (flat ε x) (flat ε y)]

lemma bend_smul (ε t : ℝ) (ht : 0 ≤ t) (x : Space) :
    bend ε (t • x) = t * bend ε x := by
  unfold bend
  rw [flat_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg ht, PiLp.smul_apply,
      smul_eq_mul, mul_sub]

lemma bend_le {ε : ℝ} (he : 0 < ε) (he1 : ε ≤ 1) (x : Space) :
    |bend ε x| ≤ 2 * ‖x‖ := by
  have h2 : |x 2| ≤ ‖x‖ := by
    rw [← abs_of_nonneg (norm_nonneg x)]
    apply sq_le_sq.mp
    rw [coord_sq]
    nlinarith only [sq_nonneg (x 0), sq_nonneg (x 1)]
  have h := abs_le.mp h2
  unfold bend
  exact abs_le.mpr ⟨by linarith [norm_nonneg (flat ε x), norm_nonneg x],
    by linarith [flat_le he he1 x]⟩

lemma ring_lower (ε : ℝ) (x : Space) : ε * ‖x‖ ≤ ringGauge ε x := by
  have h := abs_le.mp (hyp_abs (bend ε x) (base ε x))
  change base ε x ≤ _
  unfold ringGauge
  linarith only [h.1]

lemma ring_bend {ε : ℝ} (he : 0 < ε) (x : Space) : bend ε x ≤ ringGauge ε x := by
  have h := abs_le.mp (hyp_abs (bend ε x) (base ε x))
  have hb : 0 ≤ base ε x := mul_nonneg he.le (norm_nonneg _)
  unfold ringGauge
  linarith only [h.2, hb]

lemma ring_upper {ε : ℝ} (he : 0 < ε) (he1 : ε ≤ 1) (x : Space) :
    ringGauge ε x ≤ 4 * ‖x‖ := by
  have hb : 0 ≤ base ε x := mul_nonneg he.le (norm_nonneg _)
  have hb' : base ε x ≤ ‖x‖ := mul_le_of_le_one_left (norm_nonneg x) he1
  have hh := hyp_upper (bend ε x) (base ε x)
  rw [abs_of_nonneg hb] at hh
  unfold ringGauge
  linarith only [hh, hb', bend_le he he1 x, le_abs_self (bend ε x), norm_nonneg x]

lemma ring_sub {ε : ℝ} (he : 0 < ε) (x y : Space) :
    ringGauge ε (x+y) ≤ ringGauge ε x + ringGauge ε y := by
  have hb : base ε (x+y) ≤ base ε x + base ε y := by
    unfold base
    rw [← mul_add]
    exact mul_le_mul_of_nonneg_left (norm_add_le _ _) he.le
  have hnn : 0 ≤ base ε (x+y) := mul_nonneg he.le (norm_nonneg _)
  have hm := hyp_mono (bend_add ε x y) hnn hb
  have ht := hyp_triangle (bend ε x) (base ε x) (bend ε y) (base ε y)
  unfold ringGauge
  linarith only [hm, ht, hb]

lemma ring_hom (ε t : ℝ) (ht : 0 ≤ t) (x : Space) :
    ringGauge ε (t • x) = t * ringGauge ε x := by
  have hb : base ε (t • x) = t * base ε x := by
    unfold base
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg ht]
    ring
  unfold ringGauge
  rw [hb, bend_smul ε t ht, hyp_scale _ _ _ ht]
  ring

theorem ring_bounds {ε : ℝ} (he : 0 < ε) (he1 : ε ≤ 1) :
    GaugeBounds (ringGauge ε) ε 4 where
  positive := he
  ordered := by linarith
  sub := ring_sub he
  hom := ring_hom ε
  lo := ring_lower ε
  hi := ring_upper he he1

open scoped ContDiff

/-- Smoothness is genuine off zero, not a regularized limit. -/
theorem ring_smooth {ε : ℝ} (he : 0 < ε) {x : Space} (hx : x ≠ 0) :
    ContDiffAt ℝ ∞ (ringGauge ε) x := by
  let T : Space →ₗ[ℝ] Space := {
    toFun := flat ε
    map_add' := flat_add ε
    map_smul' := flat_smul ε }
  have ht : ContDiffAt ℝ ∞ (flat ε) x := T.toContinuousLinearMap.contDiff.contDiffAt
  have hz : ContDiffAt ℝ ∞ (fun y : Space => y 2) x :=
    (EuclideanSpace.proj 2 : Space →L[ℝ] ℝ).contDiff.contDiffAt
  have ha : ContDiffAt ℝ ∞ (bend ε) x := (ht.norm ℝ (flat_ne he hx)).sub hz
  have hb : ContDiffAt ℝ ∞ (base ε) x := contDiffAt_const.mul (contDiffAt_norm ℝ hx)
  have hpos : 0 < (bend ε x)^2 + (base ε x)^2 :=
    add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos (mul_pos he (norm_pos_iff.mpr hx)))
  have hc : ContDiffAt ℝ ∞ (fun y => hyp (bend ε y) (base ε y)) x :=
    ((ha.pow 2).add (hb.pow 2)).sqrt hpos.ne'
  exact hb.add ((ha.add hc).div_const 2)

end
end Finsler.StencilCount
