import RegularImprove.ExecuteCube

/-!
# A sharp transmission test with an actual jump in the physical cost

On the open unit cube, travel costs s(x)·F₀(v). Here F₀ is the
asymmetric max-plus-signed-linear fare of ExecuteCube, and the slowness
s drops from a to b at x₀=1/2. We prescribe 4a(1−x₀) on the boundary;
this is not the answer on the lateral faces. The downstream face is free.

At every resolution n the rational reference implementation samples the
*true* discontinuous coefficient at each node. The effective interface
of this update is the next mesh plane to the right. This file proves
the elementary geometry and the exact discrete calibration for that plane.
-/
namespace Finsler.Regular.Layer
open Finsler.Execute Finsler.Execute.Octants Finsler.Execute.Cube Finsler.RegularError

structure Medium where
  a : ℚ
  b : ℚ
  pos : 0 < b
  order : b ≤ a

namespace Medium
variable (S : Medium)

/-- Slowness is sampled on the cheap side at the interface itself. -/
def slow {n : ℕ} (i : Site n) : ℚ :=
  if 2 * (i 0).val < n+1 then S.a else S.b

def data (n : ℕ) : Octants (Site n) where
  interior := active n
  neighbor := Cube.neighbor
  b i := 3 * (S.slow i * step n)
  c i _ d := (if d then 1 else 2) * (S.slow i * step n)

def boundary (n : ℕ) (i : Site n) : ℚ :=
  4 * S.a * (1 - (i 0).val * step n)

def solve (n : ℕ) := (S.data n).solve (S.boundary n)

theorem slow_pos {n : ℕ} (i : Site n) : 0 < S.slow i := by
  unfold slow
  split
  · exact S.pos.trans_le S.order
  · exact S.pos

noncomputable section
variable {n : ℕ}

def layout (n : ℕ) : Layout Cube.domain (S.data n) where
  pos := point
  h := step n
  pos_h := by exact_mod_cast step_pos n
  inside := inside_iff
  step := position
  bnn i _ := mul_nonneg (by norm_num) (mul_pos (S.slow_pos i) (step_pos n)).le
  cpos i _ _ d := mul_pos (by cases d <;> norm_num) (mul_pos (S.slow_pos i) (step_pos n))

def plane (n : ℕ) : ℝ := (((n+2)/2 : ℕ) : ℝ) * (step n : ℝ)

theorem step_real (n : ℕ) : 0 < (step n : ℝ) := by exact_mod_cast step_pos n

theorem span (n : ℕ) : ((n:ℝ)+1) * (step n : ℝ) = 1 := by
  simp [step, mul_div_cancel₀, show (n:ℝ)+1 ≠ 0 by positivity]

theorem plane_bounds (n : ℕ) :
    1/2 ≤ plane n ∧ plane n ≤ 1/2 + (step n:ℝ)/2 ∧ plane n ≤ 1 := by
  have h : ((n:ℝ)+1) ≤ 2 * (((n+2)/2 : ℕ) : ℝ) := by exact_mod_cast (by omega :
    n+1 ≤ 2 * ((n+2)/2))
  have k : 2 * (((n+2)/2 : ℕ) : ℝ) ≤ ((n:ℝ)+2) := by exact_mod_cast (by omega :
    2 * ((n+2)/2) ≤ n+2)
  have e : (((n+2)/2 : ℕ) : ℝ) ≤ (n:ℝ)+1 := by exact_mod_cast (by omega : (n+2)/2 ≤ n+1)
  unfold plane
  have p := (step_real n).le
  refine ⟨?_,?_,?_⟩
  · linarith only [mul_le_mul_of_nonneg_right h p,span n]
  · linarith only [mul_le_mul_of_nonneg_right k p,span n]
  · exact (mul_le_mul_of_nonneg_right e p).trans_eq (span n)

theorem aligned (k : ℕ) : plane (2*k+1) = 1/2 := by
  have h : 2 * ((((2*k+1)+2)/2 : ℕ) : ℝ) = ((2*k+1:ℕ) : ℝ)+1 := by
    exact_mod_cast (by omega : 2 * (((2*k+1)+2)/2) = 2*k+1+1)
  unfold plane
  linarith only [congrArg (fun x => x * (step (2*k+1):ℝ)) h, span (2*k+1)]

theorem slow_eq (i : Site n) :
    (S.slow i : ℝ) = if point i 0 < 1/2 then (S.a:ℝ) else (S.b:ℝ) := by
  have e : 2 * (i 0).val < n+1 ↔ point i 0 < 1/2 := by
    have eq : point i 0 = ((i 0).val:ℝ) * (step n:ℝ) := rfl
    rw [eq]
    have h : 2 * (i 0).val < n+1 ↔ 2 * ((i 0).val:ℝ) < (n:ℝ)+1 := by norm_cast
    rw [h,← mul_lt_mul_iff_of_pos_right (step_real n),span]
    constructor <;> intro hh <;> linarith
  simp only [slow,e]; split <;> rfl

theorem order_real : (S.b:ℝ) ≤ S.a := by exact_mod_cast S.order

theorem pos_real : 0 < (S.b:ℝ) := by exact_mod_cast S.pos

/-- The integral of the one-dimensional longitudinal cost from x to 1. -/
def profile (q x : ℝ) := 4 * S.b * (1-x) + 4 * ((S.a:ℝ) - S.b) * max (q-x) 0

def predicted (n : ℕ) (i : Site n) :=
  if i ∈ active n then S.profile (plane n) (point i 0) else (S.boundary n i:ℝ)

theorem boundary_above (i : Site n) :
    S.profile (plane n) (point i 0) ≤ (S.boundary n i:ℝ) := by
  have e : ((i 0).val:ℝ) ≤ (n:ℝ)+1 := by exact_mod_cast (by omega : (i 0).val ≤ n+1)
  have h : point i 0 ≤ 1 :=
    (mul_le_mul_of_nonneg_right e (step_real n).le).trans_eq (span _)
  have k : max (plane n - point i 0) 0 ≤ 1-point i 0 :=
    max_le (sub_le_sub_right (plane_bounds n).2.2 _) (sub_nonneg.mpr h)
  have l := mul_le_mul_of_nonneg_left k (sub_nonneg.mpr S.order_real)
  rw [profile,boundary]
  push_cast
  change _ ≤ 4 * (S.a:ℝ) * (1 - point i 0)
  linarith only [l]

theorem predicted_ge (i : Site n) :
    S.profile (plane n) (point i 0) ≤ S.predicted n i := by
  rw [predicted]
  split
  · exact le_rfl
  · exact S.boundary_above i

theorem predicted_inside {i : Site n} (hi : i ∈ active n) :
    S.predicted n i = S.profile (plane n) (point i 0) := if_pos hi

theorem profile_lower (i : Site n) (z : ℝ) :
    S.profile (plane n) (point i 0) ≤
      4 * (S.slow i : ℝ) * (z - point i 0) + S.profile (plane n) z := by
  unfold profile slow
  split
  next h =>
    have hk : ((i 0).val:ℝ) ≤ (((n+2)/2 : ℕ):ℝ) := by
      exact_mod_cast (by omega : (i 0).val ≤ (n+2)/2)
    have hx : point i 0 ≤ plane n := mul_le_mul_of_nonneg_right hk (step_real n).le
    rw [max_eq_left (sub_nonneg.mpr hx)]
    linarith only [mul_le_mul_of_nonneg_left (le_max_left (plane n-z) 0)
      (sub_nonneg.mpr S.order_real)]
  next h =>
    have hk : (((n+2)/2 : ℕ):ℝ) ≤ ((i 0).val:ℝ) := by
      exact_mod_cast (by omega : (n+2)/2 ≤ (i 0).val)
    have hx : plane n ≤ point i 0 := mul_le_mul_of_nonneg_right hk (step_real n).le
    rw [max_eq_right (sub_nonpos.mpr hx)]
    linarith only [mul_nonneg (sub_nonneg.mpr S.order_real) (le_max_right (plane n-z) 0)]

theorem profile_step (i : Site n) :
    S.profile (plane n) (point i 0) =
      4 * (S.slow i:ℝ) * (step n:ℝ) + S.profile (plane n) (point i 0 + step n) := by
  unfold profile slow
  split
  next h =>
    have hk : ((i 0).val:ℝ)+1 ≤ (((n+2)/2 : ℕ):ℝ) := by
      exact_mod_cast (by omega : (i 0).val+1 ≤ (n+2)/2)
    have hx : point i 0 + (step n:ℝ) ≤ plane n := by
      simpa only [add_mul, one_mul] using mul_le_mul_of_nonneg_right hk (step_real n).le
    rw [max_eq_left (sub_nonneg.mpr (le_trans (le_add_of_nonneg_right
      (step_real n).le) hx)),max_eq_left (sub_nonneg.mpr hx)]
    ring
  next h =>
    have hk : (((n+2)/2 : ℕ):ℝ) ≤ ((i 0).val:ℝ) := by
      exact_mod_cast (by omega : (n+2)/2 ≤ (i 0).val)
    have hx : plane n ≤ point i 0 := mul_le_mul_of_nonneg_right hk (step_real n).le
    rw [max_eq_right (sub_nonpos.mpr hx),max_eq_right (sub_nonpos.mpr (hx.trans
      (le_add_of_nonneg_right (step_real n).le)))]
    ring

end
end Medium
end Finsler.Regular.Layer
