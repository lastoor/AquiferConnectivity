import RegularImprove.ScopeLayerPath

/-!
# Exact C¹-arc continuum value and a genuine jump

The optimizing route goes straight downstream, split at the interface
when necessary. The competing class contains *all* piecewise-C¹ paths
in the closed cube with a boundary endpoint. We also show why no spatial
Lipschitz constant for this jump can be supplied to the smooth theorem.
-/
noncomputable section
namespace Finsler.Regular.Layer.Medium
open Finsler.Execute Finsler.Execute.Cube Finsler.RegularError Set

def east : E := EuclideanSpace.single 0 1

theorem east_fare : fare east = 4 := by
  have h : height east = 1 := by
    apply le_antisymm
    · apply (height_upper _).trans
      simp [east]
    · have he := Finset.le_sup' (fun j => |east j|) (Finset.mem_univ (0:Fin 3))
      exact le_trans (by simp [east]) he
  rw [fare,h,Fin.sum_univ_three]
  norm_num [axisCost,east,show (2:Fin 3) ≠ 0 by decide]

def planePoint (x : E) (z : ℝ) := x + (z-x 0) • east

theorem planePoint_zero (x : E) (z : ℝ) : planePoint x z 0 = z := by
  simp [planePoint,east]

theorem planePoint_maps {x : E} (hx : x ∈ body) : MapsTo (planePoint x) (Ioo 0 1) body := by
  intro z hz j
  by_cases hj : j = 0
  · rw [hj,planePoint_zero]
    exact hz
  · simpa [planePoint,east,hj] using hx j

theorem planePoint_mem {x : E} (hx : x ∈ body) {z : ℝ} (hz : z ∈ Icc (0:ℝ) 1) :
    planePoint x z ∈ Cube.domain.body := by
  have hc : Continuous (planePoint x) := by unfold planePoint; fun_prop
  apply (planePoint_maps hx).closure hc
  rw [closure_Ioo (by norm_num : (0:ℝ) ≠ 1)]
  exact hz

variable (S : Medium)

theorem straight {x : E} (hx : x ∈ body) {z : ℝ} (hz : z ∈ Icc (0:ℝ) 1)
    (h : x 0 ≤ z) {c : ℝ} (tail : S.Journey (planePoint x z) c) :
    ∃ t, S.Journey x t ∧ t ≤ 4 * S.slowness x * (z-x 0) + c := by
  let P : Arc Cube.domain := lineArc (Cube.domain.incl hx) (planePoint_mem hx hz)
  have h0 : P.γ 0 = x := line_start _ _
  have h1 : P.γ 1 = planePoint x z := line_end _ _
  have hj : S.Journey x (S.length P + c) := by
    have ht : S.Journey (P.γ 1) c := by rw [h1]; exact tail
    have m := Journey.join (S := S) P (by rw [h0]; exact hx) ht
    rwa [h0] at m
  refine ⟨_,hj,add_le_add ?_ le_rfl⟩
  have bound (t : ℝ) (ht : t ∈ Icc (0:ℝ) 1) : S.density P t ≤ 4 * S.slowness x * (z-x 0) := by
    have hv : P.vel t = (z - x 0) • east := by
      change planePoint x z - x = _
      simp [planePoint]
    have hm : S.slowness (P.γ t) ≤ S.slowness x := by
      by_cases hx' : x 0 < 1/2
      · exact ((S.slow_bounds _).2.trans_eq (if_pos hx').symm)
      · have hc : x 0 ≤ P.γ t 0 := by
          change x 0 ≤ (x + t • (planePoint x z - x)) 0
          rw [PiLp.add_apply,PiLp.smul_apply,PiLp.sub_apply,planePoint_zero,smul_eq_mul]
          exact le_add_of_nonneg_right (mul_nonneg ht.1 (sub_nonneg.mpr h))
        rw [slowness,if_neg (not_lt.mpr ((le_of_not_gt hx').trans hc)),slowness,if_neg hx']
    unfold density F
    rw [hv,fare_hom _ (sub_nonneg.mpr h),east_fare]
    linarith only [mul_le_mul_of_nonneg_right hm (sub_nonneg.mpr h)]
  have cmp := intervalIntegral.integral_mono_on zero_le_one (S.integrable P)
    intervalIntegrable_const bound
  rw [intervalIntegral.integral_const,sub_zero,one_smul] at cmp
  exact cmp

theorem downstream {x : E} (hx : x ∈ body) (h : 1/2 ≤ x 0) :
    ∃ t, S.Journey x t ∧ t ≤ 4 * (S.b:ℝ) * (1 - x 0) := by
  have he : planePoint x 1 ∉ Cube.domain.inside := by
    intro hy
    have h' := (show planePoint x 1 ∈ body from hy) 0
    rw [planePoint_zero] at h'
    exact lt_irrefl _ h'.2
  obtain ⟨t,ht,hc⟩ := S.straight hx (right_mem_Icc.mpr zero_le_one)
    (hx 0).2.le (.stop _ he)
  rw [slowness,if_neg (not_lt.mpr h),fee,planePoint_zero,sub_self,mul_zero,add_zero] at hc
  exact ⟨t,ht,hc⟩

theorem attaining {x : E} (hx : x ∈ body) :
    S.Journey x (S.profile (1/2) (x 0)) := by
  suffices hh : ∃ t, S.Journey x t ∧ t ≤ S.profile (1/2) (x 0) by
    obtain ⟨t,ht,h⟩ := hh
    rwa [le_antisymm (S.below ht (Cube.domain.incl hx)) h]
  by_cases ha : x 0 < 1/2
  · have hy := planePoint_maps hx (show 1/2 ∈ Ioo (0:ℝ) 1 by norm_num)
    obtain ⟨t,ht,hc⟩ := S.downstream hy (planePoint_zero _ _).symm.le
    obtain ⟨u,hu,hb⟩ := S.straight hx (show 1/2 ∈ Icc (0:ℝ) 1 by norm_num) ha.le ht
    rw [slowness,if_pos ha] at hb
    rw [planePoint_zero] at hc
    refine ⟨u,hu,?_⟩
    rw [profile,max_eq_left (sub_nonneg.mpr ha.le)]
    linarith only [hc,hb]
  · have h := le_of_not_gt ha
    rw [profile,max_eq_right (sub_nonpos.mpr h),mul_zero,add_zero]
    exact S.downstream hx h

/-- The equality is with the infimum of the physical discontinuous
integral plus boundary fee, not a redefinition of that value. -/
theorem pathValue_eq {x : E} (hx : x ∈ body) :
    S.pathValue x = S.profile (1/2) (x 0) :=
  IsLeast.csInf_eq (show IsLeast {c | S.Journey x c} (S.profile (1/2) (x 0)) from
    ⟨S.attaining hx,fun _ hc => S.below hc (Cube.domain.incl hx)⟩)

theorem no_spatial_lip (hab : S.b < S.a) (L : ℝ) :
    ¬ ∀ x ∈ body, ∀ y ∈ body, ∀ v, |S.F x v - S.F y v| ≤ L * ‖x-y‖ * ‖v‖ := by
  intro h
  obtain ⟨x,hx⟩ := body_nonempty
  have hp : 0 < (S.a:ℝ) - S.b := sub_pos.mpr (by exact_mod_cast hab)
  let t := min (1/4) (((S.a:ℝ)-S.b)/(|L| + 1))
  have ht : 0 < t := lt_min (by norm_num) (div_pos hp (by positivity))
  have hsmall : t ≤ 1/4 := min_le_left _ _
  have hlt : L * t < (S.a:ℝ)-S.b := by
    have h1 := (le_div_iff₀ (by positivity : 0 < |L| + 1)).mp
      (show t ≤ ((S.a:ℝ)-S.b)/(|L|+1) from min_le_right _ _)
    linarith only [h1,ht,mul_le_mul_of_nonneg_right (le_abs_self L) ht.le]
  have hnorm : ‖east‖ = 1 := by simp [east]
  have hd : ‖planePoint x (1/2-t) - planePoint x (1/2)‖ = t := by
    unfold planePoint
    rw [add_sub_add_left_eq_sub,← sub_smul,show (1/2 - t - x 0) - (1/2-x 0) = -t by ring,
      norm_smul,hnorm,mul_one,norm_neg,Real.norm_of_nonneg ht.le]
  have he := h _ (planePoint_maps hx (show 1/2 - t ∈ Ioo (0:ℝ) 1 from
    ⟨by linarith,by linarith⟩)) _ (planePoint_maps hx
      (show 1/2 ∈ Ioo (0:ℝ) 1 by norm_num)) east
  rw [F,F,slowness,slowness,planePoint_zero,planePoint_zero,
    if_pos (sub_lt_self _ ht),if_neg (lt_irrefl _),east_fare,hd,hnorm] at he
  linarith only [hlt,hp,(abs_le.mp he).2]

end Finsler.Regular.Layer.Medium
end
