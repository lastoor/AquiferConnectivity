import RegularImprove.ScopeBoundary

/-! # A lower barrier for nonsmooth compatible exit fees

The norm of a barycentric mean can be much smaller than the mean
Euclidean radius. A naive lower cone would require p ≤ m/√3. By
smoothing and retaining the second moment, one gets the full p ≤ m
range, including equality.
-/
noncomputable section
namespace Finsler.Regular.Dirichlet
open Finsler.RegularError
open scoped InnerProductSpace
variable {D : Domain} {Q : Gauge D} {I A : Type*}
variable {G : Grid D I A} {g : Payoff Q} {U : I → ℝ} {ε a : ℝ}

def R (η : ℝ) (x : E) := Real.sqrt (η^2 + ‖x‖^2)

theorem R_sq (η : ℝ) (x : E) : R η x ^ 2 = η^2 + ‖x‖^2 :=
  Real.sq_sqrt (by positivity)

theorem le_R (η : ℝ) (x : E) : η ≤ R η x ∧ ‖x‖ ≤ R η x :=
  ⟨Real.le_sqrt_of_sq_le (by nlinarith), Real.le_sqrt_of_sq_le (by nlinarith)⟩

theorem R_upper {η : ℝ} (hη : 0 ≤ η) (x : E) : R η x ≤ η + ‖x‖ := by
  exact (Real.sqrt_le_iff.mpr ⟨by positivity,
    by linarith only [mul_nonneg hη (norm_nonneg x)]⟩)

theorem R_taylor (η : ℝ) (x z : E) :
    2 * R η x * R η (x+z) ≤ 2 * R η x * R η x + 2 * ⟪x,z⟫_ℝ + ‖z‖^2 := by
  have h := R_sq η (x+z)
  rw [norm_add_sq_real] at h
  linarith only [h,R_sq η x,sq_nonneg (R η (x+z)-R η x)]

theorem R_mean {i : I} {b : A} (hi : G.active i) (hb : G.admissible i b)
    (η : ℝ) (y : E) :
    2 * R η (G.pos i-y) * G.avg i b (fun j => R η (G.pos j-y)) ≤
      2 * R η (G.pos i-y) * R η (G.pos i-y) +
        2 * ⟪G.pos i-y,G.w i b⟫_ℝ + G.moment i b := by
  let x := G.pos i-y
  have h (j : Fin 3) : 2 * R η x * R η (G.pos (G.next i b j)-y) ≤
      2 * R η x * R η x + 2 * ⟪x,G.z i b j⟫_ℝ + ‖G.z i b j‖^2 := by
    have he : x + G.z i b j = G.pos (G.next i b j)-y := by
      unfold x Grid.z
      abel
    rw [← he]
    exact R_taylor η x (G.z i b j)
  have hh := G.weighted_le hi hb h
  change 2 * R η x * G.avg i b (fun j => R η (G.pos j-y)) ≤
      2 * R η x * R η x + 2 * ⟪x,G.w i b⟫_ℝ + G.moment i b
  rw [G.dot_w]
  simp only [Grid.avg, Grid.moment, Finset.mul_sum]
  simp only [mul_add, Finset.sum_add_distrib, G.weighted_const hi hb,
    mul_left_comm _ (2 * R η x), mul_left_comm _ (2:ℝ)] at hh
  simpa only [← Finset.mul_sum, G.weighted_const hi hb] using hh

theorem R_action {i : I} {b : A} (hi : G.active i) (hb : G.admissible i b)
    (he : 0 < ε) (ha : price G Q ε < a) (y : E) :
    G.avg i b (fun j => R (Q.m*ε) (G.pos j-y)) ≤
      R (Q.m*ε) (G.pos i-y) + (1+a) * ‖G.w i b‖ := by
  let η := Q.m * ε
  let x := G.pos i-y
  have ha0 := (price_nn G Q he).trans ha.le
  have hR : 0 < R η x := (mul_pos Q.mpos he).trans_le (le_R η x).1
  have hg := price_gap ha
  have hgap : Real.sqrt 3 * G.δ ≤ 2 * η * a := by
    have hln := mul_nonneg (mul_nonneg Q.Lnn Q.Mpos.le) he.le
    have h' : kpen ε * Real.sqrt 3 * G.δ ≤ a * Q.m := by linarith only [hg, hln]
    rw [kpen, mul_assoc, inv_mul_le_iff₀ (by positivity)] at h'
    unfold η
    linarith only [h']
  have hr : Real.sqrt 3 * G.δ ≤ 2 * R η x * a :=
    hgap.trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (le_R η x).1 (by norm_num)) ha0)
  have h1 := (G.second_moment hi hb).trans (mul_le_mul_of_nonneg_right hr (norm_nonneg _))
  have h2 := (real_inner_le_norm x (G.w i b)).trans
    (mul_le_mul_of_nonneg_right (le_R η x).2 (norm_nonneg _))
  have h3 := R_mean hi hb η y
  apply le_of_mul_le_mul_left _ (mul_pos (by norm_num : (0:ℝ) < 2) hR)
  unfold x η at *
  linarith only [h1,h2,h3]

theorem Solves.below [Fintype I] (s : Solves G g U)
    (he : 0 < ε) (ha : price G Q ε < a) (ha' : a < 1)
    (k : I) (y : E) :
    (1-a) * g.fee y - U k ≤ g.p * ‖G.pos k - y‖ + g.p * Q.m * ε := by
  let η := Q.m * ε
  let V (j : I) := (1-a) * g.fee y - ((1-a)*g.p) * R η (G.pos j-y)
  have ha0 := (price_nn G Q he).trans ha.le
  have hα := sub_nonneg.mpr ha'.le
  have hp := mul_nonneg hα g.pnn
  have hw : (1-a)*g.p*(1+a) ≤ Q.m := by
    have hlo := mul_nonneg g.pnn (sq_nonneg a)
    linarith only [hlo, g.compatible]
  have hl : V k ≤ U k := by
    apply compare G V U (fun j b => Q.F (G.pos j) (G.w j b))
      (fun _ hj _ hb => G.cost_pos Q hj hb) _ _ _ k
    · intro i hi
      refine ⟨?_, s.nonneg _⟩
      have hf := g.fee_diff y (G.pos i)
      rw [norm_sub_rev] at hf
      have h₁ := mul_le_mul_of_nonneg_left hf hα
      have h₂ := mul_le_mul_of_nonneg_left (le_R η (G.pos i-y)).2 hp
      unfold V
      rw [s.terminal i hi]
      linarith only [h₁,h₂,mul_nonneg ha0 (g.nonneg (G.pos i))]
    · intro i hi b hb
      have h := mul_le_mul_of_nonneg_left (R_action hi hb he ha y) hp
      have h' := (mul_le_mul_of_nonneg_right hw (norm_nonneg _)).trans (Q.lower _ (G.mem hi) (G.w i b))
      unfold V η
      rw [G.avg_sub, G.avg_const hi hb, G.avg_mul]
      linarith only [h,h']
    · intro i hi
      obtain ⟨b,hb,h⟩ := s.attains i hi
      exact ⟨b,hb,h.ge⟩
  have hR := R_upper (mul_pos Q.mpos he).le (G.pos k-y)
  have hb : (1-a)*g.p ≤ g.p := by linarith only [mul_nonneg ha0 g.pnn]
  have h := mul_le_mul hb hR ((norm_nonneg _).trans (le_R _ _).2) g.pnn
  unfold V η at hl
  linarith only [h,hl]

end Finsler.Regular.Dirichlet
end
