import RegularImprove.ScopeCone

/-!
# The full nonlinear Dirichlet estimate

Both doubled maxima are compared to a genuinely nonconstant boundary.
The proof uses the interpolation *face* controls and the terminal
extension, not a value shift or an assumed affine trace.
-/

noncomputable section
namespace Finsler.Regular.Dirichlet
open Finsler.RegularError
open scoped InnerProductSpace
variable {D : Domain} {Q : Gauge D} {I A : Type*}
variable {G : Grid D I A} {g : Payoff Q} {U : I → ℝ} {ε a : ℝ}

theorem Payoff.uniform (g : Payoff Q) {x : E} (hx : x ∈ D.inside) :
    g.polyValue x ≤ g.cap + g.K * D.r := by
  obtain ⟨y,hy,he,hr⟩ := D.near _ hx
  have h := (g.poly_diff (D.incl hx) hy).trans
    (mul_le_mul g.M_le_K hr (norm_nonneg _) g.kpos.le)
  linarith only [h, g.poly_stop he, g.bounded y]

theorem Payoff.outer (g : Payoff Q) {x y : E} (hx : x ∉ D.inside)
    (hy : y ∈ D.inside) : g.polyValue y - g.fee x ≤ g.K * ‖x-y‖ := by
  obtain ⟨z,hz,he,hr⟩ := Domain.cross hy hx
  have hyz := g.poly_diff (D.incl hy) hz
  rw [norm_sub_rev y z] at hyz
  have hyz' := hyz.trans (mul_le_mul_of_nonneg_left hr Q.Mpos.le)
  have hzx := norm_sub_le_norm_sub_add_norm_sub z y x
  rw [norm_sub_rev y x] at hzx
  have hdist : ‖z-x‖ ≤ (Real.sqrt 3 + 1) * ‖x-y‖ := by
    have h : (1:ℝ) ≤ Real.sqrt 3 := Real.le_sqrt_of_sq_le (by norm_num)
    linarith only [hzx,hr,mul_le_mul_of_nonneg_right h (norm_nonneg (x-y))]
  have hzx' := (g.fee_diff z x).trans (mul_le_mul_of_nonneg_left hdist g.pnn)
  unfold Payoff.K Payoff.C
  linarith only [hyz', hzx', g.poly_stop he]

theorem compact_max_on [Fintype I] (k : I) (x : E) (hx : x ∈ D.body)
    (f : I → E → ℝ) (hc : ∀ i, ContinuousOn (f i) D.body) :
    ∃ i y, y ∈ D.body ∧ ∀ j z, z ∈ D.body → f j z ≤ f i y := by
  have h (i : I) : ∃ y ∈ D.body, IsMaxOn (f i) D.body y :=
    D.compact.exists_isMaxOn ⟨x,hx⟩ (hc i)
  choose y hym hymx using h
  obtain ⟨i, _, hi⟩ := Finset.exists_max_image Finset.univ (fun j => f j (y j))
    ⟨k, Finset.mem_univ _⟩
  exact ⟨i,y i,hym i,fun j _ hz => (hymx j hz).trans (hi j (Finset.mem_univ _))⟩

theorem upper_impossible (s : Solves G g U) (hs : Q.Subadditive) (he : 0 < ε)
    (ha : price G Q ε < a) (ha' : a < 1)
    {i : I} (hi : G.active i) {y : E} (hy : y ∈ D.inside)
    (mx : ∀ j, (1-a) * U j - pen ε (G.pos j) y ≤ (1-a) * U i - pen ε (G.pos i) y)
    (my : ∀ z ∈ D.body, pen ε (G.pos i) y - pen ε (G.pos i) z ≤ g.polyValue z - g.polyValue y) :
    False := by
  have hsep := separation he hy Q.Mpos
    (fun z hz => (my z hz).trans (abs_le.mp (g.poly_lip hz (D.incl hy))).2)
  have gap := price_gap ha
  let η := a * Q.m - Q.L * Q.M * ε - kpen ε * Real.sqrt 3 * G.δ
  let p := slope ε (G.pos i) y
  have touch : ∀ z ∈ D.body, ⟪p, z-y⟫_ℝ - kpen ε * ‖z-y‖^2 ≤ g.polyValue z - g.polyValue y := by
    intro z hz
    unfold p
    linarith only [my z hz, pen_change he (G.pos i) y z]
  obtain ⟨d, hd, hdir⟩ := g.poly_lower hs y hy p (kpen ε) (kpen_pos he).le touch η gap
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

theorem lower_impossible (s : Solves G g U) (he : 0 < ε)
    (ha : price G Q ε < a) (ha' : a < 1)
    {i : I} (hi : G.active i) {y : E} (hy : y ∈ D.inside)
    (mx : ∀ j, U i + pen ε (G.pos i) y ≤ U j + pen ε (G.pos j) y)
    (my : ∀ z ∈ D.body, pen ε (G.pos i) y - pen ε (G.pos i) z ≤ (1-a) * (g.polyValue y - g.polyValue z)) :
    False := by
  have hα : 0 < 1-a := sub_pos.mpr ha'
  have ha0 : 0 ≤ a := (price_nn G Q he).trans ha.le
  have hsep : ‖G.pos i - y‖ ≤ Q.M * ε := by
    apply separation he hy Q.Mpos
    intro z hz
    have h0 : 0 ≤ Q.M * ‖z-y‖ := mul_nonneg Q.Mpos.le (norm_nonneg _)
    have hl := (abs_le.mp (g.poly_lip hz (D.incl hy))).1
    have hl' : g.polyValue y - g.polyValue z ≤ Q.M * ‖z-y‖ := by linarith only [hl]
    linarith only [my z hz, mul_le_mul_of_nonneg_left hl' hα.le, mul_nonneg ha0 h0]
  let p := slope ε (G.pos i) y
  have touch : ∀ z ∈ D.body, g.polyValue z - g.polyValue y ≤
      ⟪(-(1-a)⁻¹) • p, z-y⟫_ℝ + (kpen ε / (1-a)) * ‖z-y‖^2 := by
    intro z hz
    rw [real_inner_smul_left]
    apply le_of_mul_le_mul_left _ hα
    rw [mul_add, ← mul_assoc, mul_neg, mul_inv_cancel₀ hα.ne', ← mul_assoc (1-a),
      mul_div_cancel₀ _ hα.ne']
    unfold p
    linarith only [my z hz, pen_change he (G.pos i) y z]
  obtain ⟨b, hb, heq⟩ := s.attains i hi
  have hdir := g.poly_upper y hy _ _ (div_nonneg (kpen_pos he).le hα.le) touch (G.w i b)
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

variable [Fintype I]

theorem upper_doubled (s : Solves G g U) (hs : Q.Subadditive) (he : 0 < ε)
    (ha : price G Q ε < a) (ha' : a < 1) (k : I) (hk : G.active k) :
    (1-a) * U k - g.polyValue (G.pos k) ≤ (1-a) * (g.C * G.δ) + g.K^2 / 2 * ε := by
  let f (i : I) (y : E) := (1-a) * U i - g.polyValue y - pen ε (G.pos i) y
  have hc (i : I) : ContinuousOn (f i) D.body :=
    (continuousOn_const.sub g.poly_cont).sub (pen_cont ε (G.pos i)).continuousOn
  obtain ⟨i, y, hy, hmx⟩ := compact_max_on k (G.pos k) (G.mem hk) f hc
  have hk' := hmx k (G.pos k) (G.mem hk)
  unfold f at hk'
  rw [pen_self, sub_zero] at hk'
  refine hk'.trans ?_
  have hα : 0 < 1-a := sub_pos.mpr ha'
  have ha0 := (price_nn G Q he).trans ha.le
  by_cases hi : G.active i
  · by_cases hy' : y ∈ D.inside
    · exfalso
      apply upper_impossible s hs he ha ha' hi hy'
      · intro j
        have hm := hmx j y hy
        unfold f at hm
        linarith only [hm]
      · intro z hz
        have hm := hmx i z hz
        unfold f at hm
        linarith only [hm]
    · have hbd := s.boundary i hi y hy hy'
      have h0 := mul_nonneg ha0 (add_nonneg (g.nonneg y)
        (mul_nonneg g.kpos.le (norm_nonneg (G.pos i - y))))
      linarith only [mul_le_mul_of_nonneg_left hbd hα.le, g.poly_stop hy',
        pen_young he g.K (G.pos i) y, h0]
  · have h := (g.fee_diff (G.pos i) y).trans
      (mul_le_mul_of_nonneg_right g.p_le_K (norm_nonneg _))
    rw [s.terminal i hi]
    linarith only [h, g.poly_fee y, mul_nonneg ha0 (g.nonneg (G.pos i)),
      mul_nonneg hα.le (mul_nonneg g.cpos.le G.radius_pos.le), pen_young he g.K (G.pos i) y]

theorem lower_doubled (s : Solves G g U) (he : 0 < ε)
    (ha : price G Q ε < a) (ha' : a < 1) (k : I) (hk : G.active k) :
    (1-a) * g.polyValue (G.pos k) - U k ≤ (g.K^2 / 2 + g.p*Q.m) * ε := by
  let f (i : I) (y : E) := (1-a) * g.polyValue y - U i - pen ε (G.pos i) y
  have hc (i : I) : ContinuousOn (f i) D.body :=
    ((continuousOn_const.mul g.poly_cont).sub continuousOn_const).sub
      (pen_cont ε (G.pos i)).continuousOn
  obtain ⟨i, y, hy, hmx⟩ := compact_max_on k (G.pos k) (G.mem hk) f hc
  have hk' := hmx k (G.pos k) (G.mem hk)
  unfold f at hk'
  rw [pen_self, sub_zero] at hk'
  refine hk'.trans ?_
  by_cases hy' : y ∈ D.inside
  · by_cases hi : G.active i
    · exfalso
      apply lower_impossible s he ha ha' hi hy'
      · intro j
        have hm := hmx j y hy
        unfold f at hm
        linarith only [hm]
      · intro z hz
        have hm := hmx i z hz
        unfold f at hm
        linarith only [hm]
    · have hext : G.pos i ∉ D.inside := fun hx => hi ((G.inside_iff i).mpr hx)
      have h0 := mul_nonneg ((price_nn G Q he).trans ha.le) (g.poly_nn y)
      have hη := mul_nonneg (mul_nonneg g.pnn Q.mpos.le) he.le
      linarith only [s.terminal i hi, g.outer hext hy', pen_young he g.K (G.pos i) y, h0,hη]
  · rw [g.poly_stop hy']
    have h := mul_le_mul_of_nonneg_right g.p_le_K (norm_nonneg (G.pos i-y))
    linarith only [s.below he ha ha' i y, h, pen_young he g.K (G.pos i) y]

theorem error_scaled (s : Solves G g U) (hs : Q.Subadditive) (he : 0 < ε)
    (i : I) (hi : G.active i) :
    |U i - g.polyValue (G.pos i)| ≤
      g.C * G.δ + (g.K^2 / 2 + g.p*Q.m) * ε + price G Q ε * (g.cap + g.K * D.r) := by
  have hmr := add_nonneg g.cap_nn (mul_nonneg g.kpos.le D.radius_nonneg)
  have hb := mul_nonneg g.cpos.le G.radius_pos.le
  have hη := mul_nonneg (mul_nonneg g.pnn Q.mpos.le) he.le
  have hug := s.uniform i hi
  have huc := g.uniform ((G.inside_iff i).mp hi)
  by_cases hlt : price G Q ε < 1
  · apply close_left hmr hlt
    intro a ha ha'
    have ha0 := ((price_nn G Q he).trans ha.le)
    rw [abs_le]
    constructor
    · linarith only [hb, lower_doubled s he ha ha' i hi, mul_le_mul_of_nonneg_left huc ha0]
    · linarith only [upper_doubled s hs he ha ha' i hi,hη, mul_le_mul_of_nonneg_left hug ha0]
  · have hmul := mul_le_mul_of_nonneg_right (le_of_not_gt hlt) hmr
    have hn : 0 ≤ g.K^2 / 2 * ε := by positivity
    rw [abs_le]
    constructor
    · linarith only [hb, hmul, hn, hη, huc, s.nonneg i]
    · linarith only [hmul, hn, hη, hug, g.poly_nn (G.pos i)]

/-- Error versus the actual piecewise C¹ integral with an endpoint fee. -/
theorem estimate (s : Solves G g U) (hs : Q.Subadditive) (he : 0 < ε)
    (i : I) (hi : G.active i) :
    |U i - g.pathValue (G.pos i)| ≤ g.C * G.δ +
      (g.K ^ 2 / 2 + g.p * Q.m + Q.L * Q.M * (g.cap + g.K * D.r) / Q.m) * ε +
      (Real.sqrt 3 * (g.cap + g.K * D.r) / (2 * Q.m)) * G.δ / ε := by
  rw [g.pathValue_eq_polyValue hs]
  refine (error_scaled s hs he i hi).trans_eq ?_
  unfold price kpen
  have hm := Q.mpos
  field_simp
  ring

theorem optimized (s : Solves G g U) (hs : Q.Subadditive)
    (i : I) (hi : G.active i) :
    |U i - g.pathValue (G.pos i)| ≤ g.C * G.δ + 2 * Real.sqrt
      ((g.K ^ 2 / 2 + g.p * Q.m + Q.L * Q.M * (g.cap + g.K * D.r) / Q.m) *
       (Real.sqrt 3 * (g.cap + g.K * D.r) / (2 * Q.m) * G.δ)) := by
  have hr := radius_pos_of_active G hi
  have hm := Q.mpos
  have hM := Q.Mpos
  have hL := Q.Lnn
  have hδ := G.radius_pos
  have hK := g.kpos
  have hc := g.cap_nn
  have hp := g.pnn
  apply balance (by positivity) (by positivity)
  intro ε he
  exact estimate s hs he i hi

end Finsler.Regular.Dirichlet
end
