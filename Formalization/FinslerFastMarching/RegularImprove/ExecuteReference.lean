import RegularImprove.ExecuteBench
import RegularImprove.AccuracySupport

/-! # The benchmark's two analytic reference solutions are actual path values

In the homogeneous problem the fastest continuous exit is a straight run
along one signed axis. The grid solver can nevertheless mix three neighbors.
In the layer problem the reference uses the *true* plane, not its mesh image.
-/
namespace Finsler.Execute.Fast.Bench
open Finsler.Execute.Cube Finsler.RegularError Finset Finsler.Accuracy
noncomputable section

theorem signed_bound (v : E) (j : Axis) :
    4 * v j ≤ fare v ∧ -5 * v j ≤ fare v := by
  have h₁ : |v j| ≤ height v := le_sup' (fun k => |v k|) (mem_univ j)
  have h₂ : max (v j) (-2*v j) ≤ ∑ k, axisCost (v k) := by
    rw [← axis_cost]
    apply single_le_sum (f := fun k => axisCost (v k)) _ (mem_univ j)
    intro k _
    unfold axisCost
    exact add_nonneg (le_max_right _ _) (mul_nonneg (by norm_num) (le_max_right _ _))
  unfold fare
  constructor
  · linarith only [h₁,le_abs_self (v j),(le_max_left _ _).trans h₂]
  · linarith only [h₁,neg_le_abs (v j),(le_max_right _ _).trans h₂]

theorem signed_fare (j : Axis) (t : ℝ) :
    fare (EuclideanSpace.single j t) = 3 * |t| + axisCost t := by
  have he : height (EuclideanSpace.single j t) = |t| := by
    apply le_antisymm
    · apply (height_upper _).trans
      simp
    · have h := le_sup' (fun i => |(EuclideanSpace.single j t : E) i|) (mem_univ j)
      simpa [height,top] using h
  rw [fare,he,Finset.sum_eq_single j]
  · simp
  · intro k _ hk
    simp [hk,axisCost]
  · simp

def faces (x : E) (j : Axis) := min (5*x j) (4*(1-x j))

theorem face_upper {x : E} (hx : x ∈ body) (j : Axis) :
    gauge.polyValue x ≤ faces x j := by
  have step' (t : ℝ) (ht : x j + t ∉ Set.Ioo (0:ℝ) 1) :
      gauge.polyValue x ≤ 3 * |t| + axisCost t := by
    have he : x + EuclideanSpace.single j t ∉ domain.inside := by
      intro h
      exact ht (by simpa using (show x + EuclideanSpace.single j t ∈ body from h) j)
    have h := chord_exit gauge hx (EuclideanSpace.single j t)
    rw [gauge.poly_zero he,show gauge.L = 0 from rfl, zero_mul,add_zero,add_zero] at h
    exact h.trans_eq (signed_fare j t)
  obtain ⟨h₀,h₁⟩ := hx j
  apply le_min
  · apply (step' (-x j) (by simp)).trans
    rw [abs_neg,abs_of_pos h₀,axisCost,max_eq_right (neg_nonpos.mpr h₀.le),
      neg_neg,max_eq_left h₀.le]
    linarith
  · apply (step' (1-x j) (by simp)).trans
    have hn := sub_nonneg.mpr h₁.le
    rw [abs_of_nonneg hn,axisCost,max_eq_left hn,max_eq_right (neg_nonpos.mpr hn)]
    linarith

theorem cube_value {x : E} (hx : x ∈ body) :
    gauge.pathValue x = min (faces x 0) (min (faces x 1) (faces x 2)) := by
  rw [gauge.pathValue_eq_polyValue subadd]
  apply le_antisymm
  · exact le_min (face_upper hx 0) (le_min (face_upper hx 1) (face_upper hx 2))
  apply le_csInf (gauge.tickets_ne x)
  intro c hc
  obtain ⟨z,_,he,hc'⟩ := straight_exit subadd rfl (domain.incl hx) hc (domain.incl hx)
  have hz : ¬ ∀ j, z j ∈ Set.Ioo (0:ℝ) 1 := he
  obtain ⟨j,hj⟩ := not_forall.mp hz
  have low : min (faces x 0) (min (faces x 1) (faces x 2)) ≤ faces x j := by
    fin_cases j
    · exact min_le_left _ _
    · exact le_trans (min_le_right _ _) (min_le_left _ _)
    · exact le_trans (min_le_right _ _) (min_le_right _ _)
  apply low.trans
  apply le_trans _ hc'
  obtain ⟨hp,hm⟩ := signed_bound (z-x) j
  rw [PiLp.sub_apply] at hp hm
  by_cases h : 0 < z j
  · have h' : 1 ≤ z j := le_of_not_gt (fun hh => hj ⟨h,hh⟩)
    exact (min_le_right _ _).trans (le_trans (by linarith : 4*(1-x j) ≤ 4*(z j-x j)) hp)
  · exact (min_le_left _ _).trans (le_trans (by linarith : 5*x j ≤ -5*(z j-x j)) hm)

theorem cube_reference {n : ℕ} (i : Site n) (hi : i ∈ active n) :
    (reference false i : ℝ) = gauge.pathValue (point i) := by
  rw [cube_value ((inside_iff i).mp hi)]
  simp only [reference,Bool.false_eq_true,if_false,faces,point,WithLp.equiv_symm_pi_apply]
  push_cast
  rfl

theorem layer_reference {n : ℕ} (i : Site n) (hi : i ∈ active n) :
    (reference true i : ℝ) = medium.pathValue (point i) := by
  rw [medium.pathValue_eq ((inside_iff i).mp hi)]
  simp only [reference,if_true,Finsler.Regular.Layer.Medium.profile,medium,point,
    WithLp.equiv_symm_pi_apply]
  push_cast
  ring

end
end Finsler.Execute.Fast.Bench
