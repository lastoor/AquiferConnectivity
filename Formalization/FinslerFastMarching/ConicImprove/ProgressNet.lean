import ConicImprove.ProgressGrid
import ConicImprove.LiftGrid

/-!
# One explicit list of strict directions for the whole turning field

Stereographic projection turns a square lattice into a hemisphere net.
We shrink the inverse image toward 0 by 1/k *before* rounding, so the
approximants always have positive height. There is no optimizer call in
the construction. Outside-disk lattice points duplicate the center and
may be skipped. Coverage is in lifted three-dimensional distance.
-/
noncomputable section
namespace Conic.Progress.CapList
open Finsler.RegularError Saddle
open scoped InnerProductSpace

def hemi (a : A) : E := !₂[a.val 0,a.val 1,cap a.val]
def den (u : Y) := 1+‖u‖^2
def sphere (u : Y) : E :=
  !₂[2*u 0/den u,2*u 1/den u,(1-‖u‖^2)/den u]

theorem hemi_norm (a : A) : ‖hemi a‖ = 1 := by
  apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
  rw [norm3]
  change (a.val 0)^2+(a.val 1)^2+cap a.val^2=1^2
  rw [show cap a.val^2 = 1-‖a.val‖^2 from Wind.cap_sq a, norm2]
  ring

theorem den_ge (u : Y) : 1 ≤ den u := le_add_of_nonneg_right (sq_nonneg _)
theorem den_pos (u : Y) : 0 < den u := zero_lt_one.trans_le (den_ge u)
theorem sphere_norm (u : Y) : ‖sphere u‖ = 1 := by
  apply (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp
  rw [norm3]
  change (2*u 0/den u)^2+(2*u 1/den u)^2+((1-‖u‖^2)/den u)^2=1^2
  have hp := (den_pos u).ne'
  field_simp
  rw [den,norm2]
  ring

theorem sphere_dot (u v : Y) :
    den u * den v * ⟪sphere u,sphere v⟫_ℝ =
      4*⟪u,v⟫_ℝ + (1-‖u‖^2)*(1-‖v‖^2) := by
  rw [dot3]
  have h : ⟪u,v⟫_ℝ = u 0*v 0 + u 1*v 1 := by
    simp only [PiLp.inner_apply,Fin.sum_univ_two,RCLike.inner_apply',conj_trivial]
  rw [h]
  change den u * den v * (2*u 0/den u * (2*v 0/den v) + 2*u 1/den u * (2*v 1/den v) +
    (1-‖u‖^2)/den u * ((1-‖v‖^2)/den v)) = _
  have hu := (den_pos u).ne'
  have hv := (den_pos v).ne'
  field_simp
  ring

theorem sphere_gap (u v : Y) : ‖sphere u-sphere v‖^2 ≤ 4*‖u-v‖^2 := by
  have e : den u * den v * ‖sphere u-sphere v‖^2 = 4*‖u-v‖^2 := by
    rw [norm_sub_sq_real,norm_sub_sq_real,sphere_norm,sphere_norm]
    have h := sphere_dot u v
    unfold den at *
    linarith only [h]
  exact (le_mul_of_one_le_left (sq_nonneg _)
    (one_le_mul_of_one_le_of_one_le (den_ge u) (den_ge v))).trans_eq e

theorem flat_sq (v : E) : ‖flat v‖^2 + (v 2)^2 = ‖v‖^2 := by
  rw [norm2,norm3]
  rfl

theorem hemisphere_onto (v : E) (hv : ‖v‖=1) (hz : 0 ≤ v 2) :
    ∃ u : Y, ‖u‖ ≤ 1 ∧ sphere u = v := by
  let u := (1+v 2)⁻¹ • flat v
  have hp : 0 < 1+v 2 := by linarith
  have he := flat_sq v
  rw [hv] at he
  have hn : ‖u‖^2=(1-v 2)/(1+v 2) := by
    unfold u
    rw [norm_smul_of_nonneg (inv_pos.mpr hp).le]
    field_simp
    linarith only [congrArg (fun t => t*(1+v 2)) he]
  have hd : den u = 2/(1+v 2) := by
    rw [den,hn]
    field_simp
    ring
  refine ⟨u, (sq_le_sq₀ (norm_nonneg _) zero_le_one).mp ?_, ?_⟩
  · rw [hn,one_pow]
    exact (div_le_one hp).mpr (by linarith only [hz])
  · ext i
    fin_cases i
    · change 2*((1+v 2)⁻¹ * v 0)/den u = v 0
      rw [hd]
      field_simp
    · change 2*((1+v 2)⁻¹ * v 1)/den u = v 1
      rw [hd]
      field_simp
    · change (1-‖u‖^2)/den u = v 2
      rw [hd,hn]
      field_simp

theorem interior (u : Y) (hu : ‖u‖ < 1) : 0 < sphere u 2 ∧ ‖flat (sphere u)‖ < 1 := by
  have hp : 0 < sphere u 2 := div_pos
    (sub_pos.mpr (by simpa only [one_pow] using
      (sq_lt_sq₀ (norm_nonneg _) zero_le_one).mpr hu)) (den_pos u)
  refine ⟨hp,(sq_lt_sq₀ (norm_nonneg _) zero_le_one).mp ?_⟩
  have h := flat_sq (sphere u)
  rw [sphere_norm] at h
  linarith only [h,sq_pos_of_pos hp]

def disk (u : Y) : A :=
  if hu : ‖u‖ < 1 then ⟨flat (sphere u),(interior u hu).2.le⟩ else Wind.origin

theorem disk_strict (u : Y) : Wind.allow (disk u) := by
  unfold disk
  split
  next hu => exact (interior u hu).2
  next => exact Wind.origin_allowed

theorem disk_hemi {u : Y} (hu : ‖u‖ < 1) : hemi (disk u) = sphere u := by
  rw [disk,dif_pos hu]
  ext i
  fin_cases i
  · rfl
  · rfl
  · change Real.sqrt (1-‖flat (sphere u)‖^2) = sphere u 2
    have h := flat_sq (sphere u)
    rw [sphere_norm] at h
    rw [show 1-‖flat (sphere u)‖^2=(sphere u 2)^2 by linarith only [h],
      Real.sqrt_sq (interior u hu).1.le]

def action (k : ℕ) (q : Lift.Index k) := disk (Lift.grid k 1 q)
theorem action_strict (k : ℕ) (q : Lift.Index k) : Wind.allow (action k q) := disk_strict _

theorem cover {k : ℕ} (hk : 0 < k) (v : E) (hv : ‖v‖ = 1) (hz : 0 ≤ v 2) :
    ∃ q : Lift.Index k, ‖hemi (action k q) - v‖^2 ≤ 16 * (1/(k:ℝ))^2 := by
  obtain ⟨u,hu,rfl⟩ := hemisphere_onto v hv hz
  let ε : ℝ := 1/k
  have hk' : (1:ℝ) ≤ k := by exact_mod_cast hk
  have he : 0 < ε := one_div_pos.mpr (by positivity)
  have hl : ε ≤ 1 := one_div_le_one_div_of_le zero_lt_one hk' |>.trans (by norm_num)
  let w := (1-ε) • u
  have hw : ‖w‖ ≤ 1-ε := by
    rw [show w = _ from rfl, norm_smul_of_nonneg (sub_nonneg.mpr hl)]
    exact mul_le_of_le_one_right (sub_nonneg.mpr hl) hu
  obtain ⟨q,hq⟩ := Lift.grid_cover hk zero_lt_one w (hw.trans (sub_le_self _ he.le))
  have hq' : ‖Lift.grid k 1 q - w‖ < ε := by
    rw [norm_sub_rev]
    apply (sq_lt_sq₀ (norm_nonneg _) he.le).mp
    change _ ≤ 2*(ε/2)^2 at hq
    linarith only [hq,sq_pos_of_pos he]
  have hq₁ : ‖Lift.grid k 1 q‖ < 1 := by
    have h := norm_sub_norm_le (Lift.grid k 1 q) w
    linarith only [hw,h,hq']
  have hu' : ‖w - u‖ ≤ ε := by
    rw [show w-u = -(ε • u) by unfold w; module,norm_neg,norm_smul_of_nonneg he.le]
    exact mul_le_of_le_one_right he.le hu
  have hδ : ‖Lift.grid k 1 q - u‖ ≤ 2*ε :=
    (norm_sub_le_norm_sub_add_norm_sub _ w _).trans (by linarith only [hq',hu'])
  refine ⟨q, ?_⟩
  rw [action,disk_hemi hq₁]
  apply (sphere_gap _ _).trans
  change _ ≤ 16*ε^2
  linarith only [(sq_le_sq₀ (norm_nonneg _) (by positivity)).mpr hδ]

end Conic.Progress.CapList
