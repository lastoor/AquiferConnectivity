import RegularImprove.GroundwaterMarch

/-!
# A three-dimensional witness with turning directions and changing speeds

On the unit ball take V(x,y,z) = (2+x,-y/2,-z/2). This is the Darcy
field of the harmonic head -2x-x²/2+(y²+z²)/4 for unit conductivity and
porosity. The formal result below concerns the velocity, cost and march.
-/
noncomputable section
namespace Finsler.Groundwater.Example
open Finsler.RegularError Finsler.Regular Finsler.Accuracy
open scoped InnerProductSpace

def V (x : E) : E := !₂[2+x 0, -(x 1)/2, -(x 2)/2]

theorem norm3 (x : E) : ‖x‖^2 = (x 0)^2 + (x 1)^2 + (x 2)^2 := by
  simp only [PiLp.norm_sq_eq_of_L2, Fin.sum_univ_three, Real.norm_eq_abs, sq_abs]

theorem variation (x y : E) : ‖V x - V y‖ ≤ ‖x-y‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [norm3, norm3]
  change ((2+x 0)-(2+y 0))^2 + (-(x 1)/2 - -(y 1)/2)^2 +
    (-(x 2)/2 - -(y 2)/2)^2 ≤ (x 0 - y 0)^2 + (x 1 - y 1)^2 + (x 2-y 2)^2
  linarith only [sq_nonneg (x 1-y 1), sq_nonneg (x 2-y 2)]

theorem center : ‖V 0‖ = 2 := by
  apply (sq_eq_sq₀ (norm_nonneg _) (by norm_num)).mp
  rw [norm3]
  change ((2:ℝ)+0)^2 + (-0/2)^2 + (-0/2)^2 = 2^2
  norm_num

def flow : Flow where
  Ω := Metric.ball 0 1
  nonempty := ⟨0,Metric.mem_ball_self (by norm_num)⟩
  bounded := Metric.isBounded_ball
  isOpen := Metric.isOpen_ball
  convex := convex_ball _ _
  V := V
  lo := 1
  hi := 3
  D := 1
  positive := by norm_num
  Dnn := by norm_num
  speed := by
    intro x hx
    have hn := Metric.closure_ball_subset_closedBall hx
    rw [Metric.mem_closedBall, dist_zero_right] at hn
    have h := (abs_norm_sub_norm_le (V x) (V 0)).trans (variation x 0)
    rw [center, sub_zero] at h
    constructor <;> linarith only [(abs_le.mp h).1,(abs_le.mp h).2,hn]
  variation := by
    intro x _ y _
    rw [one_mul]
    exact variation x y

def sample : E := !₂[0,1/2,0]

theorem sample_in : sample ∈ flow.Ω := by
  change sample ∈ Metric.ball (0:E) 1
  rw [Metric.mem_ball, dist_zero_right]
  apply (sq_lt_sq₀ (norm_nonneg _) (by norm_num)).mp
  rw [norm3]
  change (0:ℝ)^2 + (1/2)^2 + 0^2 < 1^2
  norm_num

theorem varying : (0:E) ∈ flow.Ω ∧ sample ∈ flow.Ω ∧
    ‖flow.V 0‖ < ‖flow.V sample‖ ∧ flow.e 0 ≠ flow.e sample := by
  have hm : (0:E) ∈ flow.Ω := Metric.mem_ball_self (by norm_num : (0:ℝ) < 1)
  refine ⟨hm, sample_in, ?_, ?_⟩
  · change ‖V 0‖ < ‖V sample‖
    rw [center]
    apply (sq_lt_sq₀ (by norm_num) (norm_nonneg _)).mp
    rw [norm3]
    change (2:ℝ)^2 < (2+0)^2 + (-(1/2)/2)^2 + (-0/2)^2
    norm_num
  · intro he
    have hp := flow.speed_pos (subset_closure sample_in)
    have hh := congrArg (fun z : E => z 1) he
    change ‖flow.V 0‖⁻¹ * (-0/2) = ‖flow.V sample‖⁻¹ * (-(1/2)/2) at hh
    have hh' : 0 < ‖flow.V sample‖⁻¹ := inv_pos.mpr hp
    linarith only [hh,hh']

theorem ten_run {h : ℝ} (hh : 0 < h) (c : ℕ) :
    let B := hybridMesh (flow.data ten) hh
    ∃ L U, B.Switched c L U ∧ ShellEstimate B U ∧ Hybrid.Estimate B U := by
  let B := hybridMesh (flow.data ten) hh
  obtain ⟨L,U,r,hk,sh,_⟩ := flow.switched_3d ten hh c
  refine ⟨L,U,r,sh,r.accuracy (Hybrid.moderate_two_billion
    (zero_le_one.trans B.κ_ge) (hk.trans_le ?_))⟩
  change ten.peak * 3 / 1 ≤ 2000000000
  rw [ten_peak, div_one]
  have hb : Real.sqrt (4000/31) ≤ 12 := by rw [Real.sqrt_le_iff]; norm_num
  linarith

end Finsler.Groundwater.Example
end
