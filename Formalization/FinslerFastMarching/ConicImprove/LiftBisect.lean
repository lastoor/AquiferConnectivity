import ConicImprove.Lift
import ConicImprove.Wind

/-!
# A concrete support oracle for the variable longitudinal wind

This module contains the bisection algorithm over exact reals and its
accuracy proof. No minimization or regularity at the rim is assumed.
The sign uses a product, not division by a vanishing square root.
-/

noncomputable section
namespace Conic.Lift.Bisect
open scoped InnerProductSpace
open Wind

def root (r : ℝ) := Real.sqrt (1-r^2)

/-- `b` is the positive time multiplier, `p` the magnitude of a tilt. -/
def objective (B b p r : ℝ) := b*(Real.sqrt 2 - root r) + B*r^2 - p*r

/-- Sign of the radial derivative multiplied by the cap height.
This expression extends to the rim. -/
def test (B b p r : ℝ) := (2*B*r-p) * root r + b*r

def cut (B b p : ℝ) (z : ℝ × ℝ) : ℝ × ℝ :=
  let r := (z.1 + z.2)/2
  if test B b p r ≤ 0 then (r,z.2) else (z.1,r)

/-- One scalar sign test and one square root per cut. -/
def run (B b p : ℝ) : ℕ → ℝ × ℝ
  | 0 => (0,1)
  | t+1 => cut B b p (run B b p t)

structure Good (B b p : ℝ) (z : ℝ × ℝ) : Prop where
  left : 0 ≤ z.1
  lt : z.1 < z.2
  right : z.2 ≤ 1
  low : test B b p z.1 ≤ 0
  high : 0 ≤ test B b p z.2

variable {B b p r y : ℝ}

theorem good_cut {z : ℝ × ℝ} (h : Good B b p z) : Good B b p (cut B b p z) := by
  have hl : z.1 < (z.1 + z.2)/2 := by linarith only [h.lt]
  have hu : (z.1 + z.2)/2 < z.2 := by linarith only [h.lt]
  simp only [cut]
  split
  · exact ⟨h.left.trans hl.le, hu, h.right, by assumption, h.high⟩
  · exact ⟨h.left, hl, hu.le.trans h.right, h.low, le_of_not_ge (by assumption)⟩

theorem good (B : ℝ) (hb : 0 ≤ b) (hp : 0 ≤ p) (t : ℕ) : Good B b p (run B b p t) := by
  induction t with
  | zero =>
    exact ⟨le_rfl, zero_lt_one, le_rfl, by simp [run,test,root,hp], by simp [run,test,root,hb]⟩
  | succ t h => exact good_cut h

theorem width (B b p : ℝ) (t : ℕ) : (run B b p t).2 - (run B b p t).1 = 1 / (2:ℝ)^t := by
  induction t with
  | zero => simp [run]
  | succ t h =>
    rw [run, pow_succ, div_mul_eq_div_div, ← h]
    simp only [cut]
    split <;> dsimp only <;> ring

theorem root_sq (hr : 0 ≤ r) (hr' : r ≤ 1) : root r ^ 2 = 1-r^2 := by
  apply Real.sq_sqrt
  exact sub_nonneg.mpr (by simpa using pow_le_pow_left₀ hr hr' 2)

theorem root_pos (hr : 0 ≤ r) (hr' : r < 1) : 0 < root r := by
  apply Real.sqrt_pos.mpr
  exact sub_pos.mpr (by simpa using pow_lt_pow_left₀ hr' hr (by decide : (2:ℕ) ≠ 0))

/-- A support inequality obtained from the unit circle identity. -/
theorem lower_support (hB : 0 ≤ B) (hb : 0 ≤ b) (p : ℝ)
    (hr : 0 ≤ r) (hr' : r ≤ 1) (hy : 0 ≤ y) (hy' : y ≤ 1) :
    test B b p r * (y-r) ≤ root r * (objective B b p y - objective B b p r) := by
  have cap : r*(y-r) ≤ root r * (root r - root y) := by
    linarith only [root_sq hr hr', root_sq hy hy',
      sq_nonneg (root r - root y), sq_nonneg (r-y)]
  have hroot : 0 ≤ root r := Real.sqrt_nonneg _
  unfold test objective
  linarith only [mul_le_mul_of_nonneg_left cap hb,
    mul_nonneg (mul_nonneg hB hroot) (sq_nonneg (y-r))]

/-- A lower-endpoint return avoids a square-root loss: the fee and
quadratic term can only decrease, so the entire loss to any point
inside the bracket is at most the linear tilt times its width. -/
theorem close (hB : 0 ≤ B) (hb : 0 ≤ b) (hp : 0 ≤ p)
    (hr : 0 ≤ r) (hry : r ≤ y) {w : ℝ} (hy : y-r ≤ w) :
    objective B b p r ≤ objective B b p y + p*w := by
  have hsq := pow_le_pow_left₀ hr hry 2
  have hrt : root y ≤ root r := Real.sqrt_le_sqrt (sub_le_sub_left hsq 1)
  unfold objective
  linarith only [mul_le_mul_of_nonneg_left hsq hB, mul_le_mul_of_nonneg_left hrt hb,
    mul_le_mul_of_nonneg_left hy hp]

theorem bracket (hB : 0 ≤ B) (hb : 0 ≤ b) (hp : 0 ≤ p)
    {z : ℝ × ℝ} (h : Good B b p z) (hy : 0 ≤ y) (hy' : y ≤ 1) :
    objective B b p z.1 ≤ objective B b p y + p*(z.2-z.1) := by
  rcases le_total y z.1 with hyl | hyl
  · have aux := lower_support hB hb p h.left (h.lt.le.trans h.right) hy hy'
    have prod := mul_nonneg_of_nonpos_of_nonpos h.low (sub_nonpos.mpr hyl)
    have pos := root_pos h.left (h.lt.trans_le h.right)
    have good := nonneg_of_mul_nonneg_right (prod.trans aux) pos
    exact (sub_nonneg.mp good).trans
      (le_add_of_nonneg_right (mul_nonneg hp (sub_nonneg.mpr h.lt.le)))
  rcases le_or_gt y z.2 with hyu | hyu
  · exact close hB hb hp h.left hyl (sub_le_sub_right hyu _)
  · have aux := lower_support hB hb p (h.left.trans h.lt.le) h.right hy hy'
    have prod := mul_nonneg h.high (sub_nonneg.mpr hyu.le)
    have pos := root_pos (h.left.trans h.lt.le) (hyu.trans_le hy')
    have good := nonneg_of_mul_nonneg_right (prod.trans aux) pos
    exact (close hB hb hp h.left h.lt.le le_rfl).trans (add_le_add_right (sub_nonneg.mp good) _)

/-- Radial bisection error after exactly `t` scalar tests. -/
theorem accuracy (hB : 0 ≤ B) (hb : 0 ≤ b) (hp : 0 ≤ p)
    (t : ℕ) (hy : 0 ≤ y) (hy' : y ≤ 1) :
    objective B b p (run B b p t).1 ≤ objective B b p y + p/(2:ℝ)^t := by
  have h := bracket hB hb hp (good B hb hp t) hy hy'
  rwa [width, mul_one_div] at h

def tilt (v : E) (r : ℝ) := (-r / ‖v‖) • v

theorem tilt_short (v : E) (hr : 0 ≤ r) : ‖tilt v r‖ ≤ r := by
  by_cases hv : ‖v‖ = 0
  · simp [tilt, hv, hr]
  rw [tilt, norm_smul, Real.norm_eq_abs, abs_div, abs_neg, abs_of_nonneg hr,
    abs_of_nonneg (norm_nonneg _), div_mul_cancel₀ _ hv]

theorem tilt_inner (v : E) (r : ℝ) : ⟪v,tilt v r⟫_ℝ = -(‖v‖*r) := by
  rw [tilt, real_inner_smul_right, real_inner_self_eq_norm_sq]
  by_cases hv : ‖v‖ = 0
  · simp [hv]
  rw [sq, ← mul_assoc, div_mul_cancel₀ _ hv]
  ring

/-- A direction opposite the tilt with bisection's lower radius.
The `max` only extends the formula to unused indices outside the
physical progress interval. At a zero tilt, `tilt` gives the origin. -/
def action (B s : ℝ) (v : E) (t : ℕ) : A :=
  let z := run B (max 0 (1+s)) ‖v‖ t
  have h := good B (le_max_left 0 (1+s)) (norm_nonneg v) t
  ⟨tilt v z.1, (tilt_short v h.left).trans (h.lt.le.trans h.right)⟩

/-- Even the numerical action list is strictly inside the cone. -/
theorem action_strict (B s : ℝ) (v : E) (t : ℕ) : allow (action B s v t) := by
  have h := good B (le_max_left 0 (1+s)) (norm_nonneg v) t
  exact (tilt_short v h.left).trans_lt (h.lt.trans_le h.right)

/-- Full two-dimensional oracle guarantee. No derivative evaluation
or exact optimization is needed; the bisection has the stated budget. -/
theorem action_error (hB : 0 ≤ B) {s : ℝ} (hs : 0 ≤ s)
    (v : E) (t : ℕ) (a : A) :
    score B v (action B s v t).val (fee s (action B s v t)) ≤
      score B v a.val (fee s a) + ‖v‖/(2:ℝ)^t := by
  have hb : 0 ≤ 1+s := by positivity
  let ρ := (run B (1+s) ‖v‖ t).1
  have hr : 0 ≤ ρ := (good B hb (norm_nonneg v) t).left
  have approx : objective B (1+s) ‖v‖ ρ ≤ objective B (1+s) ‖v‖ ‖a.val‖ + ‖v‖/(2:ℝ)^t :=
    accuracy hB hb (norm_nonneg _) t (norm_nonneg _) a.2
  have e : (action B s v t).val = tilt v ρ := by
    simp [action, ρ, max_eq_right hb]
  have hsq := pow_le_pow_left₀ (norm_nonneg _) (tilt_short v hr) 2
  have hrt : root ρ ≤ root ‖tilt v ρ‖ := Real.sqrt_le_sqrt (sub_le_sub_left hsq 1)
  have hlin := (abs_le.mp (abs_real_inner_le_norm v a.val)).1
  unfold score fee cap
  rw [e, tilt_inner]
  unfold objective root at approx
  unfold root at hrt
  linarith only [approx, hlin, mul_le_mul_of_nonneg_left hsq hB,
    mul_le_mul_of_nonneg_left hrt hb]

end Conic.Lift.Bisect
