import RegularImprove.AccuracyUpper

/-!
# Two-sided continuum bounds for spatially varying regular gauges

The leading square-root term is transverse, in both directions. The
first-order terms are larger; the previous radius-only estimate can and
should be retained and the smaller valid bound used on coarse grids.
-/

namespace Finsler.Accuracy
open Finsler.RegularError
noncomputable section
variable {D : Domain} {I A : Type*} [Fintype I] {G : Grid D I A} {Q : Gauge D} {U : I → ℝ}
variable {q R ε a b : ℝ}

omit [Fintype I] in
theorem boundary_near {y : E} (hy : y ∈ D.body) (hR : 0 ≤ R)
    (h : ¬ ∀ z : E, ‖z-y‖ ≤ R → z ∈ D.inside) :
    ∃ z ∈ D.body, z ∉ D.inside ∧ ‖z-y‖ ≤ R := by
  by_cases hi : y ∈ D.inside
  · push_neg at h
    obtain ⟨z,hz,hout⟩ := h
    obtain ⟨w,hw,he,hd⟩ := Domain.cross hi hout
    exact ⟨w,hw,he,hd.trans hz⟩
  · exact ⟨y,hy,hi,by simpa using hR⟩

theorem upper_doubled (s : G.Solves Q U) (hs : Q.Subadditive)
    (quality : Quality G q R) (hR : 0 < R) (hq : 0 ≤ q) (he : 0 < ε)
    (hb : 0 ≤ b) (sh : G.Shield Q b)
    (gap : charge Q q R ε < a) (ha : a < 1) (k : I) (hk : G.active k) :
    (1-a)*U k - Q.polyValue (G.pos k) ≤ (1-a)*(b+Q.M*R) + Q.M^2/2*ε := by
  let f (i : I) (y : E) := (1-a)*U i - Q.polyValue y - pen ε (G.pos i) y
  have hc (i : I) : Continuous (f i) :=
    (continuous_const.sub (Q.poly_viscosity hs).continuous).sub (pen_cont ε (G.pos i))
  obtain ⟨i,y,hy,mx⟩ := compact_max k (G.pos k) (G.mem hk) f hc
  have hk' := mx k (G.pos k) (G.mem hk)
  unfold f at hk'
  rw [pen_self, sub_zero] at hk'
  refine hk'.trans ?_
  have hα : 0 ≤ 1-a := sub_nonneg.mpr ha.le
  have ha₀ : 0 ≤ a := (charge_nn Q hq hR.le he).trans gap.le
  have hM := Q.Mpos
  by_cases hi : G.active i
  · by_cases ball : ∀ z : E, ‖z-y‖ ≤ R → z ∈ D.inside
    · have hy' := ball y (by simpa using hR.le)
      exact (upper_exclusion s hs quality hR hq he gap ha hi hy' ball mx).elim
    obtain ⟨z,hz,he',hd⟩ := boundary_near hy hR.le ball
    have hnear : U i ≤ Q.M * ‖G.pos i-y‖ + (b+Q.M*R) := by
      have hd' := norm_sub_le (G.pos i-y) (z-y)
      rw [sub_sub_sub_cancel_right] at hd'
      have hd'' := hd'.trans (add_le_add le_rfl hd)
      linarith only [s.boundary hb sh i hi z hz he',mul_le_mul_of_nonneg_left hd'' hM.le]
    have hp : 0 ≤ a*(Q.M*‖G.pos i-y‖) := by positivity
    linarith only [mul_le_mul_of_nonneg_left hnear hα, hp, pen_young he Q.M (G.pos i) y,
      Q.poly_nn y]
  · rw [s.terminal i hi, mul_zero]
    have hp : 0 ≤ (1-a)*(b+Q.M*R) + Q.M^2/2*ε := by positivity
    linarith only [hp,Q.poly_nn y,pen_nonneg he (G.pos i) y]

/-- t is any nonnegative allowance above the boundary contribution, so
one can use either the actual positive part or an a priori estimate. -/
theorem upper_price (s : G.Solves Q U) (hs : Q.Subadditive)
    (quality : Quality G q R) (hR : 0 < R) (hq : 0 ≤ q) (he : 0 < ε)
    (hb : 0 ≤ b) (sh : G.Shield Q b) (k : I) (hk : G.active k)
    {t : ℝ} (ht : 0 ≤ t) (ht' : U k ≤ b + Q.M*R + t) :
    U k - Q.polyValue (G.pos k) ≤ b + Q.M*R + Q.M^2/2*ε + charge Q q R ε * t := by
  by_cases h : charge Q q R ε < 1
  · apply close_left ht h
    intro a gap ha
    have ha₀ := (charge_nn Q hq hR.le he).trans gap.le
    linarith only [upper_doubled s hs quality hR hq he hb sh gap ha k hk,
      mul_le_mul_of_nonneg_left ht' ha₀]
  · linarith only [mul_le_mul_of_nonneg_right (le_of_not_gt h) ht,ht',
      Q.poly_nn (G.pos k), show 0 ≤ Q.M^2/2*ε by positivity]

theorem upper_nodal (s : G.Solves Q U) (hs : Q.Subadditive)
    (quality : Quality G q R) (hR : 0 < R) (hq : 0 < q)
    (hb : 0 ≤ b) (sh : G.Shield Q b) (k : I) (hk : G.active k)
    {t : ℝ} (ht : 0 ≤ t) (ht' : U k ≤ b + Q.M*R + t) :
    U k - Q.pathValue (G.pos k) ≤ b + Q.M*R + 3*shift Q R*t +
      2 * Real.sqrt ((Q.M^2/2 + Q.L*Q.M/Q.m*t) * (q*t/(2*Q.m))) := by
  rw [Q.pathValue_eq_polyValue hs]
  rcases ht.eq_or_lt with ht₀ | ht₀
  · rw [← ht₀] at ht' ⊢
    simp only [mul_zero,zero_div,Real.sqrt_zero,add_zero]
    linarith only [ht',Q.poly_nn (G.pos k)]
  have hm := Q.mpos
  have hM := Q.Mpos
  have hL := Q.Lnn
  apply balance (by positivity) (by positivity)
  intro ε he
  apply (upper_price s hs quality hR hq.le he hb sh k hk ht ht').trans_eq
  unfold charge kpen
  field_simp
  ring

def transverse (κ g q r : ℝ) := Real.sqrt ((1+2*g*r) * (q*κ*r))

omit [Fintype I] in
theorem factor (Q : Gauge D) (q r : ℝ) :
    2 * Real.sqrt ((Q.M^2/2 + Q.L*Q.M^2*r/Q.m) * (q*(Q.M*r)/(2*Q.m))) =
      Q.M * transverse (Q.M/Q.m) (Q.L/Q.m) q r := by
  unfold transverse
  calc
    _ = Real.sqrt (2^2 * ((Q.M^2/2 + Q.L*Q.M^2*r/Q.m) * (q*(Q.M*r)/(2*Q.m)))) := by
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by norm_num)]
    _ = Real.sqrt (Q.M^2 * ((1+2*(Q.L/Q.m)*r)*(q*(Q.M/Q.m)*r))) := by congr 1; ring
    _ = _ := by rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq Q.Mpos.le]

/-- **General two-sided estimate**. No smoothness, symmetry, finite-branch
representation or additional PDE hypotheses. Only the grid shape enters
through q, R and the certified boundary allowance b. -/
theorem variable_error (s : G.Solves Q U) (hs : Q.Subadditive)
    (quality : Quality G q R) (hR : 0 < R) (hq : 0 < q)
    (hb : 0 ≤ b) (sh : G.Shield Q b) (k : I) (hk : G.active k) :
    |U k - Q.pathValue (G.pos k)| ≤ b + Q.M *
      ((1+3*(Q.L/Q.m)*D.r)*R + transverse (Q.M/Q.m) (Q.L/Q.m) q D.r) := by
  have hm := Q.mpos
  have hM := Q.Mpos
  have hL := Q.Lnn
  have hr := D.radius_nonneg
  have hmR : 0 ≤ Q.M*R := by positivity
  have hmr : 0 ≤ Q.M*D.r := by positivity
  have ht : U k ≤ b + Q.M*R + Q.M*D.r := by linarith only [s.uniform hb sh k hk,hmR]
  have h₁ := upper_nodal s hs quality hR hq hb sh k hk hmr ht
  have h₂ := lower_global s hs quality hR.le hq k hk
  rw [show Q.L*Q.M/Q.m*(Q.M*D.r) = Q.L*Q.M^2*D.r/Q.m by ring, factor] at h₁
  rw [factor] at h₂
  unfold shift at h₁
  rw [abs_le]
  have hnn : 0 ≤ Q.L*Q.M*D.r*R/Q.m := by positivity
  simp only [div_eq_mul_inv] at h₁ h₂ hnn ⊢
  exact ⟨by linarith only [h₂,hnn,hb,hmR], by linarith only [h₁]⟩

end
end Finsler.Accuracy
