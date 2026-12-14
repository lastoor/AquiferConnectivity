import RegularImprove.SoftMinAngle
import RegularImprove.SoftMinPolytope
import Regular.Main

/-!
# Uniform cube: an automatic aperture bound

The normalized interpolation loss on the lower side is independent of
the anisotropy. Primitive lattice scaling is handled before comparing
transformed rays, so uneven ray lengths do not contribute spurious error.
-/
namespace Finsler.SoftMin
open Finsler.RegularError Finsler.Geometry Finsler.Regular
open scoped InnerProductSpace
noncomputable section

theorem axis_smul {t : ℝ} (ht : 0 < t) (x : E) : axis (t • x) = axis x := by
  rw [axis,axis,norm_smul,Real.norm_of_nonneg ht.le,smul_smul,mul_inv_rev,
      mul_assoc,inv_mul_cancel₀ ht.ne',mul_one]

theorem aperture_near {x y : E} {σ : ℝ} (hx : 0 < ‖x‖)
    (hd : 2*‖x-y‖ ≤ ‖x‖) (hσ : 2*‖x-y‖ ≤ σ) :
    Aperture σ (axis x) y := by
  let v := axis x
  have hv : ‖v‖ = 1 := norm_axis (norm_pos_iff.mp hx)
  have hproj : ⟪v,x⟫_ℝ = ‖x‖ := inner_axis (norm_pos_iff.mp hx)
  have hh := real_inner_le_norm v (x-y)
  rw [inner_sub_right,hv,one_mul,hproj] at hh
  have hp : 0 < ⟪v,y⟫_ℝ := by linarith only [hh,hd,hx]
  have hl : ‖x-y‖ ≤ ⟪v,y⟫_ℝ := by linarith only [hh,hd]
  let r := ‖y-⟪v,y⟫_ℝ • v‖
  have hr : r ≤ ‖x-y‖ := by
    apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    have hxy : ⟪x,y⟫_ℝ = ‖x‖ * ⟪v,y⟫_ℝ := by
      rw [← real_inner_smul_left, show ‖x‖ • v = x by
        rw [← hproj]; exact recover (norm_pos_iff.mp hx)]
    change ‖y-⟪v,y⟫_ℝ • v‖^2 ≤ _
    rw [projected_sq hv,norm_sub_sq_real,hxy]
    linarith only [sq_nonneg (‖x‖ - ⟪v,y⟫_ℝ)]
  refine ⟨hp,?_⟩
  change r^2 ≤ (σ-r) * ⟪v,y⟫_ℝ
  have hr' : r ≤ σ-r := by linarith only [hσ,hr]
  rw [sq]
  exact mul_le_mul hr' (hr.trans hl) (norm_nonneg _) ((norm_nonneg _).trans hr')

variable {D : Domain} {Q : Gauge D}
variable (T : E ≃ₗ[ℝ] E) (b : E)
    (metric : ∀ x ∈ D.body, ∀ w, Q.F x w = ‖T w‖ - ⟪b,w⟫_ℝ)
include metric

/-- The drift cancels in the symmetric part. Its conditioning is no worse
than the comparison constants for the original asymmetric gauge. -/
theorem sym_bounds {x : E} (hx : x ∈ D.body) (z : E) :
    Q.m * ‖z‖ ≤ ‖T z‖ ∧ ‖T z‖ ≤ Q.M * ‖z‖ := by
  have l := Q.lower x hx z
  have l' := Q.lower x hx (-z)
  have h := Q.upper x hx z
  have h' := Q.upper x hx (-z)
  simp only [metric x hx, map_neg, norm_neg, inner_neg_right] at l l' h h'
  constructor <;> linarith only [l,l',h,h']

/-- Aperture estimate for one side of a cube chart cell. Vector x is the
normalized mean; y is a corner, t its physical primitive scaling. -/
theorem corner {p x y : E} (hp : p ∈ D.body) {t h K : ℝ} (hk : 0 < K)
    (hK : 4 * Q.M ≤ Q.m*K) (ht : 0 < t) (ht' : t ≤ h*K)
    (hx : 1 ≤ ‖x‖) (hxy : ‖x-y‖ ≤ Real.sqrt 3 * K⁻¹) :
    Aperture (4 * Q.M * h) (axis (T x)) (t • T y) := by
  have hm := Q.mpos
  have hM := Q.Mpos
  have hx' := (le_mul_of_one_le_right hm.le hx).trans (sym_bounds T b metric hp x).1
  have bound : ‖T x - T y‖ ≤ 2 * Q.M / K := by
    rw [← map_sub,div_eq_mul_inv,mul_comm (2:ℝ),mul_assoc]
    apply (sym_bounds T b metric hp (x-y)).2.trans
    exact mul_le_mul_of_nonneg_left (hxy.trans
      (mul_le_mul_of_nonneg_right (Real.sqrt_le_iff.mpr (by norm_num))
        (inv_pos.mpr hk).le)) hM.le
  rw [← axis_smul ht (T x)]
  apply aperture_near
  · rw [norm_smul,Real.norm_of_nonneg ht.le]
    exact mul_pos ht (hm.trans_le hx')
  · rw [← smul_sub,norm_smul,norm_smul,Real.norm_of_nonneg ht.le,mul_left_comm]
    apply mul_le_mul_of_nonneg_left _ ht.le
    have h' : 2*Q.M/K ≤ Q.m/2 := (div_le_iff₀ hk).mpr (by linarith only [hK])
    linarith only [bound,h',hx']
  · rw [← smul_sub,norm_smul,Real.norm_of_nonneg ht.le]
    have bound' := mul_le_mul ht' bound (norm_nonneg _) (ht.le.trans ht')
    apply (mul_le_mul_of_nonneg_left bound' (by norm_num : (0:ℝ) ≤ 2)).trans_eq
    field_simp
    ring

theorem cartesian_angle (C : Cartesian D) (hK : 4*Q.M ≤ Q.m*C.K)
    (i : C.Site) (hi : C.grid.active i) (a : FaceAction C.Face) (ha : C.grid.admissible i a)
    (j : Fin 3) :
    Aperture (4*Q.M*C.h) (axis (T (C.grid.w i a))) (T (C.grid.z i a j)) := by
  let f := a.1
  let z := Cube.point f
  let s := Cube.scale C.Kpos f
  have hp : Simplex a.2 := ha
  obtain ⟨q,R,hq,hR,hw⟩ := ray_chart z (C.scale_lower f) hp.1 (by rw [hp.2]; exact zero_lt_one)
  have hR' : 0 < R := lt_of_lt_of_le (by rw [hp.2]; exact zero_lt_one) hR
  have hmean : C.grid.w i a = (C.h*R) • bary z q := by
    rw [mul_smul,← hw]
    change (∑ k, a.2 k • (C.pos (C.neighbor i f k) - C.pos i)) = _
    simp only [C.displacement hi, Cube.offset, bary, Finset.smul_sum,
      smul_comm C.h, s, z]
  have hstep : C.grid.z i a j = (C.h * s j) • z j := by
    rw [mul_smul]
    exact C.displacement hi f j
  rw [hmean, map_smul, axis_smul (mul_pos C.hpos hR'), hstep, map_smul]
  have hs : 1 ≤ s j ∧ s j ≤ C.K := Cube.scale_bounds C.Kpos f j
  apply corner T b metric (C.grid.mem hi) (by exact_mod_cast C.Kpos : 0 < (C.K:ℝ)) hK
    (mul_pos C.hpos (zero_lt_one.trans_le hs.1)) (mul_le_mul_of_nonneg_left hs.2 C.hpos.le)
  · exact chart_no_cancel (Cube.normal_unit _ _) (Cube.point_normal f) hq
  · exact bary_near hq (fun k => Cube.point_dist C.Kpos f k j)

end
end Finsler.SoftMin
