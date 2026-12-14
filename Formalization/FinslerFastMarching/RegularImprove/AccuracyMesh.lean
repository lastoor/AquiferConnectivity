import RegularImprove.AccuracyLower

/-!
# A transverse rather than radial variance bound on cube faces

For a cube chart cell at resolution N, interpolation chooses integer
neighbors h sⱼ uⱼ, where the sⱼ are primitive denominators in [1,N].
The correct mean direction is weighted by the sⱼ. Holding that direction
fixed while retaining each sⱼ gives the transverse variance constant
h/(2N): a cell in the two-dimensional chart has squared circumradius
1/(2N²). The resulting estimate does not require a bound on the aspect
ratio of the simplices in physical coordinates.
-/

namespace Finsler.Accuracy
open Finsler.RegularError Finsler.Geometry
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} {I A : Type*} {G : Grid D I A} {i : I} {a : A}
variable {N : ℕ} {h : ℝ}

lemma center_sq (i : Fin 3) (b : Bool) (x y u v : ℝ) :
    ‖Cube.chart i b x y - Cube.chart i b u v‖^2 = (x-u)^2+(y-v)^2 := by
  rw [EuclideanSpace.norm_eq, Real.sq_sqrt (Finset.sum_nonneg (fun _ _ => sq_nonneg _))]
  rw [← Equiv.sum_comp (Equiv.swap 0 i)]
  simp only [PiLp.sub_apply, Cube.chart_apply, Fin.sum_univ_three, Real.norm_eq_abs, sq_abs]
  simp

def center (f : Cube.Face N) :=
  Cube.chart f.1 f.2.1 (Cube.Adaptive.ctr f.2.2.1) (Cube.Adaptive.ctr f.2.2.2.1)

theorem cell_sq (hn : 0 < N) (f : Cube.Face N) (j : Fin 3) :
    ‖Cube.point f j - center f‖^2 ≤ 1/(2*(N:ℝ)^2) := by
  have hn' : 0 < (N:ℝ) := by exact_mod_cast hn
  rw [Cube.point, center, center_sq]
  obtain ⟨hx,hy⟩ := Cube.corner_unit f.2.2.2.2 j
  have hu := Cube.Adaptive.coord_ctr hn f.2.2.1 hx
  have hv := Cube.Adaptive.coord_ctr hn f.2.2.2.1 hy
  have hu' := sq_le_sq.mpr (hu.trans (le_abs_self _))
  have hv' := sq_le_sq.mpr (hv.trans (le_abs_self _))
  refine (add_le_add hu' hv').trans_eq ?_
  unfold Cube.Adaptive.step
  field_simp
  ring

/-- The weighted mean minimizes the weighted sum of squared distances.
The weights here add to the projected step length, not to one. -/
lemma centered_sq (p : Fin 3 → ℝ) (u : Fin 3 → E) (c d : E) {T : ℝ} (ht : 0 ≤ T)
    (htot : ∑ j, p j = T) (hd : ∑ j, p j • u j = T • d) :
    (∑ j, p j * ‖u j - d‖^2) ≤ ∑ j, p j * ‖u j - c‖^2 := by
  have hinner (x : E) : ∑ j, p j * ⟪x,u j⟫_ℝ = T * ⟪x,d⟫_ℝ := by
    simp only [← real_inner_smul_right, ← inner_sum, hd]
  have dec (x : E) : (∑ j, p j * ‖u j - x‖^2) =
      (∑ j, p j * ‖u j‖^2) - 2 * (T * ⟪x,d⟫_ℝ) + T * ‖x‖^2 := by
    rw [← hinner, ← htot]
    simp only [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib,
      ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    rw [norm_sub_sq_real, real_inner_comm]
    ring
  rw [dec d, dec c, real_inner_self_eq_norm_sq]
  have h := mul_nonneg ht (sq_nonneg ‖c-d‖)
  rw [norm_sub_sq_real] at h
  linarith only [h]

theorem split_face (hi : G.active i) (ha : G.admissible i a)
    (hn : 0 < N) (hh : 0 < h) (f : Cube.Face N)
    (s : Fin 3 → ℝ) (hs : ∀ j, 1 ≤ s j ∧ s j ≤ N)
    (hz : ∀ j, G.z i a j = h • s j • Cube.point f j) :
    Nonempty (Split G i a (h/(2*N)) (Real.sqrt 3 * G.δ)) := by
  let p := G.p i a
  let u := Cube.point f
  let l := fun j => h * s j
  let b := fun j => p j * l j
  let T := ∑ j, b j
  let d := T⁻¹ • G.w i a
  let n := Cube.normal f.1 f.2.1
  have hn1 : ‖n‖ = 1 := Cube.normal_unit _ _
  have hp : Simplex p := ⟨G.pnn i hi a ha,G.normalized i hi a ha⟩
  have hs' : ∀ j, 0 < l j := fun j => mul_pos hh (zero_lt_one.trans_le (hs j).1)
  have hb : ∀ j, 0 ≤ b j := fun j => mul_nonneg (hp.1 j) (hs' j).le
  have hT : 0 < T := by
    calc
      0 < h := hh
      _ = ∑ j, p j * h := (G.weighted_const hi ha h).symm
      _ ≤ T := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left
        (le_mul_of_one_le_right hh.le (hs j).1) (hp.1 j)
  have he (j : Fin 3) : G.z i a j = l j • u j := by
    rw [hz j, show l j = h*s j from rfl, mul_smul]
  have hw : G.w i a = T • d := by
    unfold d
    rw [smul_smul, mul_inv_cancel₀ hT.ne', one_smul]
  have hd : ∑ j, b j • u j = T • d := by
    rw [← hw]
    simp only [Grid.w, he, b, p, smul_smul]
  have hnorm : ‖d‖ ≤ Real.sqrt 3 := by
    have hq := simplex_normalize hT hb rfl
    have hr := norm_bary_le hq (z := u) (Cube.point_norm hn f)
    rw [bary_scale u b, show bary u b = T • d from hd, smul_smul,
      inv_mul_cancel₀ hT.ne', one_smul] at hr
    exact hr
  have hnormal (j) : ⟪n,G.z i a j⟫_ℝ = l j := by
    rw [he,real_inner_smul_right,show ⟪n,u j⟫_ℝ = 1 from Cube.point_normal f j,mul_one]
  have hproj : T ≤ ‖G.w i a‖ := by
    have h := real_inner_le_norm n (G.w i a)
    rw [hn1,one_mul,G.dot_w] at h
    simp only [hnormal] at h
    exact h
  let v := fun j => l j • d
  refine ⟨⟨v,?_,?_,?_,?_⟩⟩
  · intro j
    exact ⟨l j * T⁻¹, mul_nonneg (hs' j).le (inv_pos.mpr hT).le, by rw [mul_smul]⟩
  · rw [hw]
    simp only [v, smul_smul, ← Finset.sum_smul]
    rfl
  · intro j
    have hu := real_inner_le_norm n (G.z i a j)
    rw [hn1, one_mul, hnormal] at hu
    have hl := hu.trans (G.offset_le i hi a ha j)
    rw [show v j = l j • d from rfl, norm_smul, Real.norm_of_nonneg (hs' j).le,
      mul_comm (l j)]
    exact mul_le_mul hnorm hl (hs' j).le (Real.sqrt_nonneg _)
  · have hn' : 0 < (N:ℝ) := by exact_mod_cast hn
    calc
      _ ≤ h*N * ∑ j, b j * ‖u j-d‖^2 := by
        rw [Finset.mul_sum]
        apply Finset.sum_le_sum
        intro j _
        rw [he, show v j = l j • d from rfl, ← smul_sub, norm_smul,
          Real.norm_of_nonneg (hs' j).le]
        have hl := mul_le_mul_of_nonneg_left (hs j).2 hh.le
        have hterm := mul_le_mul_of_nonneg_right
          (show l j ≤ h*N from hl) (mul_nonneg (hb j) (sq_nonneg ‖u j-d‖))
        exact le_trans (le_of_eq (by dsimp only [b,p]; ring)) hterm
      _ ≤ h*N * ∑ j, b j * ‖u j-center f‖^2 :=
        mul_le_mul_of_nonneg_left (centered_sq b u (center f) d hT.le rfl hd) (by positivity)
      _ ≤ h*N * (T * (1/(2*(N:ℝ)^2))) := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        unfold T
        rw [Finset.sum_mul]
        exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left
          (cell_sq hn f j) (hb j)
      _ = (h/(2*N)) * T := by field_simp; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hproj (by positivity)

theorem cartesian_quality (B : Finsler.Regular.Cartesian D) :
    Quality B.grid (B.h/(2*B.K)) (Real.sqrt 3 * B.grid.δ) := by
  intro i hi a ha
  exact split_face hi ha B.Kpos B.hpos a.1 (Cube.scale B.Kpos a.1)
    (Cube.scale_bounds B.Kpos a.1) (B.displacement hi a.1)

theorem adaptive_quality (B : Finsler.Regular.AdaptiveGrid) :
    Quality B.grid (B.h/2) (Real.sqrt 3 * B.grid.δ) := by
  intro i hi a ha
  obtain ⟨S⟩ := split_face (G := B.grid) hi ha (N := 2^a.1.1)
    (by positivity) B.positive a.1.2 (Cube.Adaptive.repScale a.1)
    (Cube.scale_bounds (by positivity) a.1.2) (B.displacement hi ha.1)
  refine ⟨{ S with spread := S.spread.trans ?_ }⟩
  apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
  apply div_le_div_of_nonneg_left B.positive.le (by norm_num)
  exact le_mul_of_one_le_right (by norm_num) (by exact_mod_cast
    (show 1 ≤ 2^a.1.1 from Nat.one_le_two_pow))

end
end Finsler.Accuracy
