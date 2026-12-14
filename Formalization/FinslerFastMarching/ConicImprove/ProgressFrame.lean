import ConicImprove.ProgressSaddle
import ConicImprove.Wind

/-!
# A uniform transverse frame for the turning saddle

Use coordinates (s,x,y), where s=xy+z. A Householder reflection maps
the fixed horizontal disk to the plane perpendicular to the local head
gradient. The denominator is globally separated from zero because the
third component of ∇s is 1. All estimates here are global, not estimates
on a prescribed finite mesh.
-/
noncomputable section
namespace Conic.Progress.Saddle
open Finsler.RegularError Set
open scoped InnerProductSpace

abbrev Y := Wind.E

def point (σ : ℝ) (x : Y) : E := !₂[x 0,x 1,σ - x 0*x 1]
def flat (v : E) : Y := !₂[v 0,v 1]
def embed (u : Y) : E := !₂[u 0,u 1,0]
def axis : E := !₂[0,0,1]
def w (x : Y) : E := !₂[x 1,x 0,1]
def g (x : Y) := ‖w x‖
def unitize (v : E) := ‖v‖⁻¹ • v
def dir (x : Y) := unitize (w x)
def pole (x : Y) := unitize (axis + dir x)
def reflect (x : Y) (v : E) := v - (2*⟪pole x,v⟫_ℝ) • pole x
def frame (x u : Y) := reflect x (embed u)

@[simp] theorem point_s (σ : ℝ) (x : Y) : s (point σ x) = σ := by
  change x 0*x 1 + (σ-x 0*x 1) = σ
  ring
@[simp] theorem point_V (σ : ℝ) (x : Y) : V (point σ x) = w x := rfl

theorem norm2 (x : Y) : ‖x‖^2 = (x 0)^2 + (x 1)^2 := by
  simp only [PiLp.norm_sq_eq_of_L2, Fin.sum_univ_two, Real.norm_eq_abs, sq_abs]
theorem dot3 (u v : E) : ⟪u,v⟫_ℝ = u 0*v 0 + u 1*v 1 + u 2*v 2 := by
  simp only [PiLp.inner_apply, Fin.sum_univ_three,RCLike.inner_apply',conj_trivial]

theorem flat_sub (u v : E) : flat (u-v) = flat u - flat v := by
  ext i; fin_cases i <;> rfl
theorem flat_mix (u v : E) (p q : ℝ) :
    flat (p • u + q • v) = p • flat u + q • flat v := by
  ext i; fin_cases i <;> rfl
theorem flat_le (v : E) : ‖flat v‖ ≤ ‖v‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [norm2,norm3]
  exact le_add_of_nonneg_right (sq_nonneg _)
theorem embed_norm (u : Y) : ‖embed u‖ = ‖u‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [norm3,norm2]
  change (u 0)^2+(u 1)^2+(0:ℝ)^2=_
  ring
theorem embed_sub (u v : Y) : embed (u-v) = embed u - embed v := by
  ext i; fin_cases i
  · rfl
  · rfl
  · change (0:ℝ)=0-0; ring
theorem embed_mix (u v : Y) (p q : ℝ) :
    embed (p • u + q • v) = p • embed u + q • embed v := by
  ext i; fin_cases i
  · rfl
  · rfl
  · change (0:ℝ)=p*0+q*0; ring

theorem w_gap (x y : Y) : ‖w x - w y‖ = ‖x-y‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [norm3,norm2]
  change (x 1-y 1)^2+(x 0-y 0)^2+((1:ℝ)-1)^2=(x 0-y 0)^2+(x 1-y 1)^2
  ring
theorem g_floor (x : Y) : 1 ≤ g x := speed (point 0 x)
theorem g_pos (x : Y) : 0 < g x := zero_lt_one.trans_le (g_floor x)
theorem unit_norm {v : E} (h : 1 ≤ ‖v‖) : ‖unitize v‖ = 1 := by
  have hp := zero_lt_one.trans_le h
  rw [unitize, norm_smul_of_nonneg (inv_pos.mpr hp).le,inv_mul_cancel₀ hp.ne']
theorem unit_cancel {v : E} (h : 1 ≤ ‖v‖) : ‖v‖ • unitize v = v :=
  smul_inv_smul₀ (zero_lt_one.trans_le h).ne' _

theorem unit_gap {u v : E} (hu : 1 ≤ ‖u‖) (hv : 1 ≤ ‖v‖) :
    ‖unitize u - unitize v‖ ≤ ‖u-v‖ := by
  have e : ‖u-v‖^2 = (‖u‖-‖v‖)^2 + ‖u‖ * ‖v‖ * ‖unitize u - unitize v‖^2 := by
    have d := norm_sub_sq_real (‖u‖ • unitize u) (‖v‖ • unitize v)
    rw [real_inner_smul_left,real_inner_smul_right,unit_cancel hu, unit_cancel hv] at d
    rw [d,norm_sub_sq_real,unit_norm hu,unit_norm hv]
    ring
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [e]
  exact (le_mul_of_one_le_left (sq_nonneg _) (one_le_mul_of_one_le_of_one_le hu hv)).trans
    (le_add_of_nonneg_left (sq_nonneg _))

theorem dir_norm (x : Y) : ‖dir x‖ = 1 := unit_norm (g_floor x)
theorem dir_scale (x : Y) : g x • dir x = w x := unit_cancel (g_floor x)
theorem dir_gap (x y : Y) : ‖dir x - dir y‖ ≤ ‖x-y‖ :=
  (unit_gap (g_floor x) (g_floor y)).trans_eq (w_gap x y)
theorem axis_norm : ‖axis‖ = 1 := by
  apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
  rw [norm3]
  change (0:ℝ)^2+0^2+1^2=1^2
  norm_num
theorem axis_dot (v : E) : ⟪axis,v⟫_ℝ = v 2 := by
  rw [dot3]
  change 0*v 0+0*v 1+1*v 2=v 2
  ring
theorem sum_floor (x : Y) : 1 ≤ ‖axis + dir x‖ := by
  apply (sq_le_sq₀ zero_le_one (norm_nonneg _)).mp
  rw [norm_add_sq_real,axis_norm,dir_norm,dir,unitize,real_inner_smul_right,axis_dot]
  change 1^2 ≤ 1^2+2*((g x)⁻¹*1)+1^2
  linarith only [inv_pos.mpr (g_pos x)]
theorem pole_norm (x : Y) : ‖pole x‖ = 1 := unit_norm (sum_floor x)
theorem pole_gap (x y : Y) : ‖pole x - pole y‖ ≤ ‖x-y‖ := by
  apply (unit_gap (sum_floor x) (sum_floor y)).trans
  rw [add_sub_add_left_eq_sub]
  exact dir_gap x y

theorem reflect_norm (x : Y) (v : E) : ‖reflect x v‖ = ‖v‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [reflect,norm_sub_sq_real,real_inner_smul_right,real_inner_comm (pole x) v,
    norm_smul,Real.norm_eq_abs,mul_pow,sq_abs,pole_norm]
  ring
theorem reflect_square (x : Y) (v : E) : reflect x (reflect x v) = v := by
  rw [reflect,reflect,inner_sub_right,real_inner_smul_right,
    real_inner_self_eq_norm_sq,pole_norm]
  module
theorem reflect_sub (x : Y) (u v : E) : reflect x (u-v) = reflect x u - reflect x v := by
  simp only [reflect,inner_sub_right]
  module
theorem reflect_mix (x : Y) (u v : E) (p q : ℝ) :
    reflect x (p • u + q • v) = p • reflect x u + q • reflect x v := by
  simp only [reflect,inner_add_right,real_inner_smul_right]
  module

theorem reflect_swap (x : Y) (v : E) :
    ⟪dir x,reflect x v⟫_ℝ = -⟪axis,v⟫_ℝ ∧
    ⟪axis,reflect x v⟫_ℝ = -⟪dir x,v⟫_ℝ := by
  have h : ‖axis + dir x‖^2 = 2*(1+⟪axis,dir x⟫_ℝ) := by
    rw [norm_add_sq_real,axis_norm,dir_norm]; ring
  have pos := zero_lt_one.trans_le (sum_floor x)
  have aux : 2*(1+⟪axis,dir x⟫_ℝ)*‖axis + dir x‖⁻¹*‖axis + dir x‖⁻¹ = 1 := by
    rw [← h]; field_simp; ring
  simp only [reflect,pole,unitize,inner_sub_right,real_inner_smul_right,real_inner_smul_left,
    inner_add_left,inner_add_right,real_inner_self_eq_norm_sq,dir_norm,axis_norm,
    real_inner_comm axis (dir x)]
  constructor <;> linarith only [congrArg (fun t => t*(⟪axis,v⟫_ℝ+⟪dir x,v⟫_ℝ)) aux]

theorem frame_orth (x u : Y) : ⟪dir x, frame x u⟫_ℝ = 0 := by
  rw [frame,(reflect_swap x _).1,axis_dot]
  change -(0:ℝ)=0
  simp
theorem frame_norm (x u : Y) : ‖frame x u‖ = ‖u‖ := by
  rw [frame,reflect_norm,embed_norm]
theorem frame_sub (x u v : Y) : frame x (u-v) = frame x u - frame x v := by
  rw [frame,embed_sub,reflect_sub]; rfl
theorem frame_mix (x u v : Y) (p q : ℝ) :
    frame x (p • u + q • v) = p • frame x u + q • frame x v := by
  rw [frame,embed_mix,reflect_mix]; rfl
theorem frame_onto (x : Y) (v : E) (hv : ⟪dir x,v⟫_ℝ = 0) :
    ∃ u : Y, frame x u = v := by
  have h := (reflect_swap x v).2
  rw [hv,neg_zero,axis_dot] at h
  have he : embed (flat (reflect x v)) = reflect x v := by
    ext i; fin_cases i
    · rfl
    · rfl
    · exact h.symm
  exact ⟨flat (reflect x v), by rw [frame,he,reflect_square]⟩

theorem frame_gap (x y u : Y) (hu : ‖u‖ ≤ 1) :
    ‖frame x u - frame y u‖ ≤ 4*‖x-y‖ := by
  have h₁ : |⟪pole x, embed u⟫_ℝ| ≤ 1 := by
    apply (abs_real_inner_le_norm _ _).trans
    rw [pole_norm,embed_norm,one_mul]
    exact hu
  have h₂ : |⟪pole x - pole y,embed u⟫_ℝ| ≤ ‖x-y‖ := by
    apply (abs_real_inner_le_norm _ _).trans
    rw [embed_norm]
    exact (mul_le_of_le_one_right (norm_nonneg _) hu).trans (pole_gap x y)
  have he : frame x u - frame y u =
      (-2 * ⟪pole x,embed u⟫_ℝ) • (pole x-pole y) +
      (-2 * ⟪pole x-pole y,embed u⟫_ℝ) • pole y := by
    rw [inner_sub_left]
    unfold frame reflect
    module
  rw [he]
  apply (norm_add_le _ _).trans
  rw [norm_smul,norm_smul,Real.norm_eq_abs,Real.norm_eq_abs,abs_mul,abs_mul,pole_norm]
  rw [show |(-2:ℝ)|=2 by norm_num]
  linarith only [mul_le_mul_of_nonneg_right h₁ (norm_nonneg (pole x-pole y)),h₂,pole_gap x y]

end Conic.Progress.Saddle
