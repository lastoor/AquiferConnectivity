import StencilCount.Inset

/-! # The normalized planar inset theorem without atlas hypotheses -/
namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section

abbrev Plane := EuclideanSpace ℝ (Fin 2)

def anchors : Fin 4 → Plane := ![!₂[1,0],!₂[-1,0],!₂[0,1],!₂[0,-1]]
def directions : Fin 4 → Plane := ![!₂[0,1],!₂[0,1],!₂[1,0],!₂[1,0]]

lemma norm_plane (x : Plane) : ‖x‖^2 = (x 0)^2 + (x 1)^2 := by
  rw [PiLp.norm_sq_eq_of_L2]
  simp [Fin.sum_univ_succ, Real.norm_eq_abs, sq_abs]

lemma ratio_aux {x y : ℝ} (h : |y| ≤ |x|) :
    ∃ t : ℝ, |t| ≤ 1 ∧ y = |x| * t := by
  rcases (abs_nonneg x).eq_or_lt with hx | hx
  · have hy := abs_le.mp h
    exact ⟨0, by norm_num, by linarith⟩
  · refine ⟨y / |x|,?_,(mul_div_cancel₀ y hx.ne').symm⟩
    rw [abs_div, abs_abs, div_le_iff₀ hx, one_mul]
    exact h

def planeAtlas : Atlas Plane where
  u := anchors
  e := directions
  unit := by
    intro i
    apply (sq_le_sq₀ (norm_nonneg _) zero_le_one).mp
    rw [norm_plane]
    fin_cases i <;> norm_num [directions]
  away := by
    intro i t
    apply (sq_le_sq₀ zero_le_one (norm_nonneg _)).mp
    rw [norm_plane]
    fin_cases i <;> norm_num [anchors,directions] <;> positivity
  cover := by
    intro x
    rcases le_total |x 1| |x 0| with h | h
    · obtain ⟨t,ht,hv⟩ := ratio_aux h
      rcases le_total 0 (x 0) with hs | hs
      · refine ⟨0,t,|x 0|,ht,abs_nonneg _,?_⟩
        ext i; fin_cases i
        · change x 0 = |x 0| * (1 + t*0)
          rw [abs_of_nonneg hs]; ring
        · change x 1 = |x 0| * (0 + t*1)
          simpa using hv
      · refine ⟨1,t,|x 0|,ht,abs_nonneg _,?_⟩
        ext i; fin_cases i
        · change x 0 = |x 0| * (-1 + t*0)
          rw [abs_of_nonpos hs]; ring
        · change x 1 = |x 0| * (0 + t*1)
          simpa using hv
    · obtain ⟨t,ht,hv⟩ := ratio_aux h
      rcases le_total 0 (x 1) with hs | hs
      · refine ⟨2,t,|x 1|,ht,abs_nonneg _,?_⟩
        ext i; fin_cases i
        · change x 0 = |x 1| * (0 + t*1)
          simpa using hv
        · change x 1 = |x 1| * (1 + t*0)
          rw [abs_of_nonneg hs]; ring
      · refine ⟨3,t,|x 1|,ht,abs_nonneg _,?_⟩
        ext i; fin_cases i
        · change x 0 = |x 1| * (0 + t*1)
          simpa using hv
        · change x 1 = |x 1| * (-1 + t*0)
          rw [abs_of_nonpos hs]; ring

theorem plane_inset {G : Plane → ℝ} (hg : GaugeBounds G (1/16) 1)
    {d : ℝ} (hd : 0 < d) (hd1 : d ≤ 1/2) :
    ∃ S : Finset (Fin 3 → Plane), (S.card : ℝ) ≤ 621441504 * Real.sqrt (1/d) ∧
      (∀ z ∈ S, ∀ x y, Hit z x → Hit z y → G ((2:ℝ) • x - y) ≤ 1) ∧
      ∀ x, G x ≤ 1-257*d/256 → ∃ z ∈ S, Hit z x :=
  normalized_inset hg planeAtlas hd hd1

end
end Finsler.StencilCount
