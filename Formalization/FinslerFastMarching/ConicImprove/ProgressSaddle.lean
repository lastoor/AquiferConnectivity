import ConicImprove.ProgressPaths

/-!
# Three-dimensional Darcy flow with no global linear progress coordinate

On all of Euclidean space take hydraulic head h=−(xy+z), unit scalar
mobility, and control radius half the local speed. The center trajectory
starting at (2,−1,0) actually reverses x direction. Even so, s=−h is a
global clock for all the admissible velocities. We give an explicit
center trajectory from any starting point and prove unique crossing of
every higher s-level. There are no lateral obstacles in this example.
-/
noncomputable section
namespace Conic.Progress.Saddle
open Finsler.RegularError Set
open scoped InnerProductSpace

def s (x : E) : ℝ := x 0 * x 1 + x 2
def V (x : E) : E := !₂[x 1,x 0,1]
def radius (x : E) : ℝ := ‖V x‖/2

theorem grad (x : E) : HasGradientAt s (V x) x := by
  let P (i : Fin 3) : E →L[ℝ] ℝ := EuclideanSpace.proj i
  have hp (i : Fin 3) : HasFDerivAt (fun y : E => y i) (P i) x :=
    (P i).hasFDerivAt
  have hd := ((hp 0).mul (hp 1)).add (hp 2)
  rw [hasGradientAt_iff_hasFDerivAt]
  convert hd using 1
  apply ContinuousLinearMap.ext
  intro z
  change ⟪V x,z⟫_ℝ = (x 0 * z 1 + x 1 * z 0) + z 2
  rw [PiLp.inner_apply, Fin.sum_univ_three]
  simp only [RCLike.inner_apply', conj_trivial]
  change x 1 * z 0 + x 0 * z 1 + 1 * z 2 = _
  ring

/-- Coordinate divergence of the actual gradient field is zero. -/
theorem divergence_free (x : E) :
    deriv (fun t : ℝ => V !₂[t,x 1,x 2] 0) (x 0) +
    deriv (fun t : ℝ => V !₂[x 0,t,x 2] 1) (x 1) +
    deriv (fun t : ℝ => V !₂[x 0,x 1,t] 2) (x 2) = 0 := by
  change deriv (fun _ : ℝ => x 1) (x 0) + deriv (fun _ : ℝ => x 0) (x 1) +
    deriv (fun _ : ℝ => (1 : ℝ)) (x 2) = 0
  simp

/-- The progress chart has a globally defined inverse. -/
def chart : E ≃ (ℝ × ℝ × ℝ) where
  toFun x := (s x, x 0, x 1)
  invFun y := !₂[y.2.1,y.2.2,y.1 - y.2.1 * y.2.2]
  left_inv x := by
    ext i
    fin_cases i
    · rfl
    · rfl
    · change x 0 * x 1 + x 2 - x 0 * x 1 = x 2
      ring
  right_inv y := by
    rcases y with ⟨a,b,c⟩
    change (b*c+(a-b*c), b,c) = (a,b,c)
    rw [add_sub_cancel]

theorem norm3 (x : E) : ‖x‖^2 = (x 0)^2 + (x 1)^2 + (x 2)^2 := by
  simp only [PiLp.norm_sq_eq_of_L2, Fin.sum_univ_three, Real.norm_eq_abs, sq_abs]

theorem speed (x : E) : 1 ≤ ‖V x‖ := by
  apply (sq_le_sq₀ zero_le_one (norm_nonneg _)).mp
  rw [norm3]
  change 1^2 ≤ x 1 ^ 2 + x 0 ^ 2 + (1:ℝ)^2
  linarith only [sq_nonneg (x 0), sq_nonneg (x 1)]

theorem strong (x : E) : 0 < radius x ∧ radius x < ‖V x‖ := by
  unfold radius
  constructor <;> linarith only [speed x]

theorem lower (x : E) : 1/2 ≤ margin (V x) (V x) (radius x) := by
  rw [margin, real_inner_self_eq_norm_sq, radius]
  nlinarith only [speed x]

theorem rays (x : E) {d : E} (hd : Ray (V x) (radius x) d) : 0 < ⟪V x,d⟫_ℝ :=
  ray_progress (lt_of_lt_of_le (by norm_num) (lower x)) hd

/-- Both v and −v are strict velocities, at different spatial points
on the same progress level, so even a rotated linear sweep fails. -/
theorem no_linear :
    ¬ ∃ q : E, ∀ x : E, s x = 0 → ∀ v : E, ‖v - V x‖ < radius x → 0 < ⟪q,v⟫_ℝ := by
  rintro ⟨q,hq⟩
  let v : E := !₂[3,0,0]
  have h₁ := hq !₂[0,3,0] (by change (0:ℝ)*3+0=0; norm_num) v
  have h₂ := hq !₂[0,-3,0] (by change (0:ℝ)*(-3)+0=0; norm_num) (-v)
  have step (x w : E) (h : ‖w - V x‖^2 = 1) (hh : ‖V x‖^2 = 10) :
      ‖w - V x‖ < radius x := by
    apply (sq_lt_sq₀ (norm_nonneg _) (strong x).1.le).mp
    rw [radius, div_pow, h, hh]
    norm_num
  have h₃ := h₁ (step _ _ (by rw [norm3]; change ((3:ℝ)-3)^2+(0-0)^2+(0-1)^2=1; norm_num)
    (by rw [norm3]; change (3:ℝ)^2+0^2+1^2=10; norm_num))
  have h₄ := h₂ (step _ _ (by rw [norm3]; change ((-3:ℝ)- -3)^2+(-0-0)^2+(-0-1)^2=1; norm_num)
    (by rw [norm3]; change (-3:ℝ)^2+0^2+1^2=10; norm_num))
  rw [inner_neg_right] at h₄
  linarith only [h₃,h₄]

/-- The two eigenmodes solve x'=y, y'=x. -/
def up (x : E) (t : ℝ) := (x 0 + x 1)/2 * Real.exp t
def down (x : E) (t : ℝ) := (x 0 - x 1)/2 * Real.exp (-t)
def flow (x : E) (t : ℝ) : E := !₂[up x t+down x t,up x t-down x t,x 2+t]

@[simp] theorem start (x : E) : flow x 0 = x := by
  ext i
  fin_cases i
  · change up x 0 + down x 0 = x 0
    simp [up,down]; ring
  · change up x 0 - down x 0 = x 1
    simp [up,down]; ring
  · change x 2 + 0 = x 2
    ring

theorem solves (x : E) (t : ℝ) : HasDerivAt (flow x) (V (flow x t)) t := by
  have hu : HasDerivAt (up x) (up x t) t :=
    (Real.hasDerivAt_exp t).const_mul _
  have hd : HasDerivAt (down x) (-down x t) t := by
    apply (HasDerivAt.const_mul ((x 0-x 1)/2) (hasDerivAt_id' t).neg.exp).congr_deriv
    unfold down
    ring
  let L := (PiLp.continuousLinearEquiv 2 ℝ (fun _ : Fin 3 => ℝ)).symm
  have h : HasDerivAt (fun r : ℝ => ![up x r+down x r,up x r-down x r,x 2+r])
      ![up x t-down x t,up x t+down x t,(1:ℝ)] t := by
    apply hasDerivAt_pi.mpr
    intro i
    fin_cases i
    · exact (hu.add hd).congr_deriv (by change up x t + -down x t = up x t-down x t; ring)
    · exact (hu.sub hd).congr_deriv (by change up x t - -down x t = up x t+down x t; ring)
    · exact (hasDerivAt_id' t).const_add (x 2)
  exact L.hasFDerivAt.comp_hasDerivAt t h

theorem reversal :
    let x : E := !₂[2,-1,0]
    0 < Real.log 2 ∧ V (flow x 0) 0 < 0 ∧ 0 < V (flow x (Real.log 2)) 0 := by
  dsimp only
  rw [start]
  refine ⟨Real.log_pos (by norm_num), by change (-1:ℝ) < 0; norm_num, ?_⟩
  change 0 < ((2:ℝ) + -1)/2 * Real.exp (Real.log 2) -
    (2 - -1)/2 * Real.exp (-Real.log 2)
  rw [Real.exp_neg, Real.exp_log (by norm_num)]
  norm_num

theorem all_controls {γ v : ℝ → E} {a b : ℝ}
    (hd : ∀ t ∈ Icc a b, HasDerivAt γ (v t) t)
    (hm : ∀ t ∈ Icc a b, Physical (V (γ t)) (radius (γ t)) (v t)) :
    Certified s V V radius γ v a b (1/2) :=
  ⟨fun _ _ => grad _, hd, hm, fun _ _ => lower _⟩

theorem center_strict (x : E) (t : ℝ) :
    ‖V (flow x t) - V (flow x t)‖ < radius (flow x t) := by
  simpa using (strong (flow x t)).1

/-- Constructive reachability of every higher progress surface, not of
every prescribed point of the surface. The bound t ≤ L−s(x) uses the
center field's sharper d s/d t ≥ 1. -/
theorem reaches (x : E) {L : ℝ} (hL : s x ≤ L) :
    ∃ t ∈ Icc 0 (L-s x), s (flow x t) = L ∧
      ∀ u : ℝ, 0 ≤ u → s (flow x u) = L → u = t := by
  have H (a b : ℝ) : Certified s V V (fun _ => 0) (flow x) (V ∘ flow x) a b 1 := by
    refine ⟨fun t _ => grad _, fun t _ => solves x t, fun t _ => ?_, fun t _ => ?_⟩
    · simp [Physical]
    · simp only [margin, real_inner_self_eq_norm_sq, zero_mul, sub_zero]
      exact one_le_pow₀ (speed _)
  obtain ⟨t,ht,he,_,_⟩ := (H 0 (L-s x)).crossing one_pos (sub_nonneg.mpr hL)
    L (by simpa using hL) (by simp)
  refine ⟨t,ht,he,fun u hu hue => ?_⟩
  exact ((H 0 (max t u)).ordered one_pos).injOn ⟨hu, le_max_right _ _⟩
    ⟨ht.1,le_max_left _ _⟩ (hue.trans he.symm)

end Conic.Progress.Saddle
