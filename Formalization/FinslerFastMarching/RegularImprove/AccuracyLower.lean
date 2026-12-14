import RegularImprove.AccuracyCore

/-! # A nodal one-sided bound without a raw second-moment radius

Use a doubled maximum of u(y) − (1+a)U(i) − |xᵢ−y|²/(2ε). At the
successors compare y+vⱼ to xᵢ+zⱼ. Thus *only* zⱼ−vⱼ enters the
quadratic penalty and the remainder of the cost is proportional to
the chosen length. The resulting estimate can use the actual label U(i).
-/
namespace Finsler.Accuracy
open Finsler.RegularError
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} {I A : Type*} {G : Grid D I A} {Q : Gauge D} {U : I → ℝ}
variable {q R ε a : ℝ}

theorem expected_drop {i : I} {b : A} (hi : G.active i) (hb : G.admissible i b)
    (S : Split G i b q R) {y : E} (hy : y ∈ D.inside) (sep : ‖G.pos i-y‖ ≤ Q.M*ε) :
    (∑ j, G.p i b j * (Q.polyValue y - Q.polyValue (y + S.v j))) ≤
      Q.F (G.pos i) (G.w i b) + Q.L*(Q.M*ε + R) * ‖G.w i b‖ := by
  rw [← S.weighted_ray hi hb (Q.hom _ (G.mem hi)),
      ← S.weighted_norm hi hb, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro j _
  rw [mul_left_comm (Q.L * _) (G.p i b j), ← mul_add]
  apply mul_le_mul_of_nonneg_left _ (G.pnn i hi b hb j)
  have h := (abs_le.mp (variation hi (D.incl hy) (S.v j) sep)).1
  have h' := mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_right (S.radius j) (norm_nonneg (S.v j))) Q.Lnn
  linarith only [h,h',chord_exit Q hy (S.v j)]

theorem lower_exclusion (s : G.Solves Q U) (quality : Quality G q R) (he : 0 < ε)
    (gap : Q.L*(Q.M*ε + R) + kpen ε*q < a*Q.m)
    (ha : 0 ≤ a) {i : I} (hi : G.active i) {y : E} (hy : y ∈ D.inside)
    (sep : ‖G.pos i-y‖ ≤ Q.M*ε)
    (mx : ∀ j z, Q.polyValue z - (1+a)*U j - pen ε (G.pos j) z ≤
                  Q.polyValue y - (1+a)*U i - pen ε (G.pos i) y) : False := by
  obtain ⟨b,hb,hmin⟩ := s.attains i hi
  obtain ⟨S⟩ := quality i hi b hb
  have h := G.weighted_le hi hb
    (f := fun _ => (1+a)*U i + pen ε (G.pos i) y)
    (g := fun j => Q.polyValue y - Q.polyValue (y + S.v j) +
      ((1+a)*U (G.next i b j) + pen ε (G.pos (G.next i b j)) (y + S.v j)))
    (fun j => by dsimp only; linarith only [mx (G.next i b j) (y + S.v j)])
  simp only [mul_add, Finset.sum_add_distrib] at h
  rw [G.weighted_const hi hb ((1+a)*U i), G.weighted_const hi hb (pen ε (G.pos i) y)] at h
  have ha' : (∑ j, G.p i b j * ((1+a)*U (G.next i b j))) = (1+a)*G.avg i b U :=
    G.avg_mul i b (1+a) U
  rw [ha'] at h
  unfold Grid.trial at hmin
  have hu := mul_le_mul_of_nonneg_left (Q.lower _ (G.mem hi) (G.w i b)) ha
  have hcost := mul_lt_mul_of_pos_right gap (G.wpos hi hb)
  rw [hmin] at h
  linarith only [h,hu,hcost,expected_drop hi hb S hy sep,S.weighted_pen hi hb he y]

variable [Fintype I]

theorem lower_price (s : G.Solves Q U) (hs : Q.Subadditive)
    (quality : Quality G q R) (hR : 0 ≤ R) (hq : 0 ≤ q) (he : 0 < ε)
    (k : I) (hk : G.active k) :
    Q.polyValue (G.pos k) - U k ≤ Q.M^2 / 2 * ε +
      ((Q.L*(Q.M*ε + R) + kpen ε*q) / Q.m) * U k := by
  let a₀ := (Q.L*(Q.M*ε + R) + kpen ε*q) / Q.m
  have ha₀ : 0 ≤ a₀ := by
    have := Q.Lnn
    have := Q.Mpos
    have := Q.mpos
    have := kpen_pos he
    unfold a₀
    positivity
  have hm : 0 ≤ Q.M^2 / 2 * ε := by positivity
  apply close_left (s.nonneg k) (lt_add_one a₀)
  intro a ha _
  let f (i : I) (y : E) := Q.polyValue y - (1+a)*U i - pen ε (G.pos i) y
  have hc (i : I) : Continuous (f i) :=
    ((Q.poly_viscosity hs).continuous.sub continuous_const).sub (pen_cont ε (G.pos i))
  obtain ⟨i,y,hy,mx⟩ := compact_max k (G.pos k) (G.mem hk) f hc
  have hk' := mx k (G.pos k) (G.mem hk)
  dsimp only [f] at hk'
  rw [pen_self] at hk'
  have sunny : 0 ≤ 1 + a := by linarith
  have need : f i y ≤ Q.M^2 / 2 * ε := by
    by_contra! h
    have mx' (j : I) (z : E) : f j z ≤ f i y := by
      by_cases hz : z ∈ D.body
      · exact mx j z hz
      apply le_trans _ h.le
      dsimp only [f]
      rw [Q.poly_zero (fun hz' => hz (D.incl hz'))]
      linarith only [hm, mul_nonneg sunny (s.nonneg j), pen_nonneg he (G.pos j) z]
    have hiy : y ∈ D.inside := by
      by_contra he'
      dsimp only [f] at h
      rw [Q.poly_zero he'] at h
      linarith only [h,hm,mul_nonneg sunny (s.nonneg i),pen_nonneg he (G.pos i) y]
    have hix : G.active i := by
      by_contra he'
      have hzero := Q.poly_zero (fun hz => he' ((G.inside_iff i).mpr hz))
      have hdiff := Q.poly_diff y (G.pos i)
      rw [norm_sub_rev, hzero] at hdiff
      dsimp only [f] at h
      rw [s.terminal i he'] at h
      linarith only [h,hdiff,pen_young he Q.M (G.pos i) y]
    have sep : ‖G.pos i - y‖ ≤ Q.M * ε := by
      apply separation he hiy Q.Mpos
      intro z hz
      have hdiff := Q.poly_diff y z
      rw [norm_sub_rev] at hdiff
      have hh := mx i z hz
      dsimp only [f] at hh
      linarith only [hh,hdiff]
    exact lower_exclusion s quality he ((div_lt_iff₀ Q.mpos).mp ha)
      (ha₀.trans ha.le) hix hiy sep mx'
  linarith only [need,hk']

theorem label_pos (s : G.Solves Q U) (k : I) (hk : G.active k) : 0 < U k := by
  obtain ⟨a, ha, h⟩ := s.attains k hk
  rw [h, Grid.trial]
  have h₀ := G.avg_le hk ha (U := fun _ => 0) (V := U) (fun j => s.nonneg _)
  rw [G.avg_const hk ha] at h₀
  exact add_pos_of_pos_of_nonneg (G.cost_pos Q hk ha) h₀

/-- An a posteriori bound with the computed label inside the square root. -/
theorem lower_nodal (s : G.Solves Q U) (hs : Q.Subadditive)
    (quality : Quality G q R) (hR : 0 ≤ R) (hq : 0 < q) (k : I) (hk : G.active k) :
    Q.pathValue (G.pos k) - U k ≤ Q.L*R/Q.m * U k + 2 * Real.sqrt
      ((Q.M^2/2 + Q.L*Q.M/Q.m * U k) * (q*U k/(2*Q.m))) := by
  have hu := label_pos s k hk
  have hm := Q.mpos
  have hM := Q.Mpos
  have hL := Q.Lnn
  rw [Q.pathValue_eq_polyValue hs]
  apply balance (by positivity) (by positivity)
  intro ε he
  refine (lower_price s hs quality hR hq.le he k hk).trans_eq ?_
  unfold kpen
  field_simp
  ring

/-- The a priori version uses u(x) ≤ M·r only on the side U ≤ u. -/
theorem lower_global (s : G.Solves Q U) (hs : Q.Subadditive)
    (quality : Quality G q R) (hR : 0 ≤ R) (hq : 0 < q) (k : I) (hk : G.active k) :
    Q.pathValue (G.pos k) - U k ≤ (Q.L*R/Q.m)*(Q.M*D.r) + 2 * Real.sqrt
      ((Q.M^2/2 + Q.L*Q.M^2*D.r/Q.m) * (q*(Q.M*D.r)/(2*Q.m))) := by
  have hu := label_pos s k hk
  have hm := Q.mpos
  have hM := Q.Mpos
  have hL := Q.Lnn
  have hr := D.radius_nonneg
  by_cases hv : U k ≤ Q.pathValue (G.pos k)
  · have hU := hv.trans ((Q.path_viscosity hs).uniform ((G.inside_iff k).mp hk))
    apply (lower_nodal s hs quality hR hq k hk).trans
    refine add_le_add (mul_le_mul_of_nonneg_left hU (by positivity)) ?_
    apply mul_le_mul_of_nonneg_left _ (by norm_num)
    apply Real.sqrt_le_sqrt
    refine mul_le_mul ?_ (div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left hU hq.le) (by positivity)) (by positivity) (by positivity)
    apply add_le_add le_rfl
    exact (mul_le_mul_of_nonneg_left hU (by positivity : 0 ≤ Q.L*Q.M/Q.m)).trans_eq (by ring)
  · apply le_trans (sub_nonpos.mpr (le_of_not_ge hv))
    positivity

end
end Finsler.Accuracy
