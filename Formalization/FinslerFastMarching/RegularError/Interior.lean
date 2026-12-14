import RegularError.Contacts

/-!
# Interior exclusion in the doubling-of-variables proof

The upper estimate tests a direction chosen by the continuum value;
the lower estimate must test the actual minimizing discrete action.
-/

namespace Finsler.RegularError
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} {I A : Type*} {G : Grid D I A} {Q : Gauge D}
variable {u : E → ℝ} {U : I → ℝ} {ε a : ℝ}

def price (G : Grid D I A) (Q : Gauge D) (ε : ℝ) : ℝ :=
  (Q.L * Q.M * ε + kpen ε * Real.sqrt 3 * G.δ) / Q.m

theorem price_nn (G : Grid D I A) (Q : Gauge D) (he : 0 < ε) : 0 ≤ price G Q ε := by
  unfold price
  have := Q.Lnn
  have := Q.Mpos
  have := Q.mpos
  have := G.radius_pos
  have := kpen_pos he
  positivity

theorem price_gap (ha : price G Q ε < a) :
    0 < a * Q.m - Q.L * Q.M * ε - kpen ε * Real.sqrt 3 * G.δ := by
  have hg := (div_lt_iff₀ Q.mpos).mp ha
  linarith only [hg]

theorem variation {i : I} (hi : G.active i) {y : E} (hy : y ∈ D.body) (d : E)
    (hs : ‖G.pos i - y‖ ≤ Q.M * ε) :
    |Q.F (G.pos i) d - Q.F y d| ≤ Q.L * Q.M * ε * ‖d‖ := by
  refine (Q.spatial _ (G.mem hi) _ hy d).trans ?_
  rw [mul_assoc Q.L Q.M ε]
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hs Q.Lnn) (norm_nonneg _)

theorem weighted_moment {i : I} {d : A} (hi : G.active i) (hd : G.admissible i d)
    (he : 0 < ε) :
    kpen ε * G.moment i d ≤ kpen ε * Real.sqrt 3 * G.δ * ‖G.w i d‖ := by
  simpa only [mul_assoc] using
    mul_le_mul_of_nonneg_left (G.second_moment hi hd) (kpen_pos he).le

theorem upper_impossible (s : G.Solves Q U) (v : Viscosity Q u) (he : 0 < ε)
    (ha : price G Q ε < a) (ha' : a < 1)
    {i : I} (hi : G.active i) {y : E} (hy : y ∈ D.inside)
    (mx : ∀ j, (1-a) * U j - pen ε (G.pos j) y ≤ (1-a) * U i - pen ε (G.pos i) y)
    (my : ∀ z ∈ D.body, pen ε (G.pos i) y - pen ε (G.pos i) z ≤ u z - u y) :
    False := by
  have hsep := separation he hy Q.Mpos
    (fun z hz => (my z hz).trans (abs_le.mp (v.lip z y)).2)
  have gap := price_gap ha
  let η := a * Q.m - Q.L * Q.M * ε - kpen ε * Real.sqrt 3 * G.δ
  let p := slope ε (G.pos i) y
  have touch : ∀ z ∈ D.body, ⟪p, z-y⟫_ℝ - kpen ε * ‖z-y‖^2 ≤ u z - u y := by
    intro z hz
    unfold p
    linarith only [my z hz, pen_change he (G.pos i) y z]
  obtain ⟨d, hd, hdir⟩ := v.lower y hy p (kpen ε) (kpen_pos he).le touch η gap
  obtain ⟨b, hb, t, ht, hwt⟩ := G.along hi hd
  have hw : Q.F y (G.w i b) + ⟪p, G.w i b⟫_ℝ < η * ‖G.w i b‖ := by
    rw [hwt, Q.hom _ (D.incl hy) _ ht.le, real_inner_smul_right, norm_smul,
      Real.norm_of_nonneg ht.le]
    linarith only [mul_lt_mul_of_pos_left hdir ht]
  have havg := G.avg_le hi hb
    (U := fun j => (1-a) * U j - pen ε (G.pos j) y)
    (V := fun _ => (1-a) * U i - pen ε (G.pos i) y) (fun j => mx _)
  rw [G.avg_sub, G.avg_mul, G.avg_pen hi hb he, G.avg_const hi hb] at havg
  have hsub := mul_le_mul_of_nonneg_left (s.sub i hi b hb) (sub_nonneg.mpr ha'.le)
  unfold Grid.trial at hsub
  have hx := (abs_le.mp (variation hi (D.incl hy) (G.w i b) hsep)).2
  have hlo := mul_le_mul_of_nonneg_left (Q.lower _ (G.mem hi) (G.w i b))
    ((price_nn G Q he).trans ha.le)
  unfold η p at hw
  linarith only [hw, havg, hsub, hx, hlo, weighted_moment hi hb he]

theorem lower_impossible (s : G.Solves Q U) (v : Viscosity Q u) (he : 0 < ε)
    (ha : price G Q ε < a) (ha' : a < 1)
    {i : I} (hi : G.active i) {y : E} (hy : y ∈ D.inside)
    (mx : ∀ j, U i + pen ε (G.pos i) y ≤ U j + pen ε (G.pos j) y)
    (my : ∀ z ∈ D.body, pen ε (G.pos i) y - pen ε (G.pos i) z ≤ (1-a) * (u y - u z)) :
    False := by
  have hα : 0 < 1-a := sub_pos.mpr ha'
  have ha0 : 0 ≤ a := (price_nn G Q he).trans ha.le
  have hsep : ‖G.pos i - y‖ ≤ Q.M * ε := by
    apply separation he hy Q.Mpos
    intro z hz
    have h0 : 0 ≤ Q.M * ‖z-y‖ := mul_nonneg Q.Mpos.le (norm_nonneg _)
    have hl := (abs_le.mp (v.lip z y)).1
    have hl' : u y - u z ≤ Q.M * ‖z-y‖ := by linarith only [hl]
    linarith only [my z hz, mul_le_mul_of_nonneg_left hl' hα.le, mul_nonneg ha0 h0]
  let p := slope ε (G.pos i) y
  have touch : ∀ z ∈ D.body, u z - u y ≤
      ⟪(-(1-a)⁻¹) • p, z-y⟫_ℝ + (kpen ε / (1-a)) * ‖z-y‖^2 := by
    intro z hz
    rw [real_inner_smul_left]
    apply le_of_mul_le_mul_left _ hα
    rw [mul_add, ← mul_assoc, mul_neg, mul_inv_cancel₀ hα.ne', ← mul_assoc (1-a),
      mul_div_cancel₀ _ hα.ne']
    unfold p
    linarith only [my z hz, pen_change he (G.pos i) y z]
  obtain ⟨b, hb, heq⟩ := s.attains i hi
  have hdir := v.upper y hy _ _ (div_nonneg (kpen_pos he).le hα.le) touch (G.w i b)
  rw [real_inner_smul_left] at hdir
  have hdual := mul_nonneg hα.le hdir
  rw [mul_add, ← mul_assoc (1-a) (-_), mul_neg, mul_inv_cancel₀ hα.ne'] at hdual
  have havg := G.avg_le hi hb (V := fun j => U j - (-1) * pen ε (G.pos j) y)
    (U := fun _ => U i + pen ε (G.pos i) y) (by
      intro j
      simpa only [neg_one_mul, sub_neg_eq_add] using mx (G.next i b j))
  rw [G.avg_sub, G.avg_mul, G.avg_pen hi hb he, G.avg_const hi hb] at havg
  have hx := (abs_le.mp (variation hi (D.incl hy) (G.w i b) hsep)).1
  have hlo := mul_le_mul_of_nonneg_left (Q.lower _ (D.incl hy) (G.w i b)) ha0
  have hgap := mul_pos (price_gap ha) (G.wpos hi hb)
  unfold Grid.trial at heq
  unfold p at hdual
  linarith only [hdual, havg, heq, hx, hlo, weighted_moment hi hb he, hgap]

end
end Finsler.RegularError
