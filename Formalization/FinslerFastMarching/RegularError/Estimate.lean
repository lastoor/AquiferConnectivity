import RegularError.Interior

/-!
# Uniform error theorem for 3D regular Finsler fast marching

This is the two-sided estimate (3), including the absorbing boundary.
The site and action types are arbitrary; I must be finite but A need not be.
The proof does not assume a smooth or symmetric gauge, nor a smooth value
function. `error_of_shield` accepts a smaller certified boundary allowance,
while `error` derives the general Mδ term. `optimized` eliminates ε.
-/

namespace Finsler.RegularError
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} {I A : Type*} [Fintype I] {G : Grid D I A} {Q : Gauge D}
variable {u : E → ℝ} {U : I → ℝ} {ε a b : ℝ}

theorem pen_cont (ε : ℝ) (x : E) : Continuous (fun y => pen ε x y) :=
  continuous_const.mul ((continuous_const.sub continuous_id).norm.pow 2)

theorem upper_doubled (s : G.Solves Q U) (v : Viscosity Q u) (he : 0 < ε)
    (ha : price G Q ε < a) (ha' : a < 1) (hb : 0 ≤ b) (sh : G.Shield Q b)
    (k : I) (hk : G.active k) :
    (1-a) * U k - u (G.pos k) ≤ (1-a) * b + Q.M^2 / 2 * ε := by
  let f (i : I) (y : E) := (1-a) * U i - u y - pen ε (G.pos i) y
  have hc (i : I) : Continuous (f i) :=
    (continuous_const.sub v.continuous).sub (pen_cont ε (G.pos i))
  obtain ⟨i, y, hy, hmx⟩ := compact_max k (G.pos k) (G.mem hk) f hc
  have hk' := hmx k (G.pos k) (G.mem hk)
  unfold f at hk'
  rw [pen_self, sub_zero] at hk'
  refine hk'.trans ?_
  have hα : 0 < 1-a := sub_pos.mpr ha'
  by_cases hi : G.active i
  · by_cases hy' : y ∈ D.inside
    · exfalso
      apply upper_impossible s v he ha ha' hi hy'
      · intro j
        have hm := hmx j y hy
        unfold f at hm
        linarith only [hm]
      · intro z hz
        have hm := hmx i z hz
        unfold f at hm
        linarith only [hm]
    · have hbd := s.boundary hb sh i hi y hy hy'
      have h0 := mul_nonneg ((price_nn G Q he).trans ha.le)
        (mul_nonneg Q.Mpos.le (norm_nonneg (G.pos i - y)))
      linarith only [mul_le_mul_of_nonneg_left hbd hα.le, v.zero y hy',
        pen_young he Q.M (G.pos i) y, h0]
  · rw [s.terminal i hi, mul_zero]
    have hn : 0 ≤ Q.M^2 / 2 * ε := by positivity
    linarith only [v.nonneg y, pen_nonneg he (G.pos i) y, mul_nonneg hα.le hb, hn]

theorem lower_doubled (s : G.Solves Q U) (v : Viscosity Q u) (he : 0 < ε)
    (ha : price G Q ε < a) (ha' : a < 1) (k : I) (hk : G.active k) :
    (1-a) * u (G.pos k) - U k ≤ Q.M^2 / 2 * ε := by
  let f (i : I) (y : E) := (1-a) * u y - U i - pen ε (G.pos i) y
  have hc (i : I) : Continuous (f i) :=
    ((continuous_const.mul v.continuous).sub continuous_const).sub (pen_cont ε (G.pos i))
  obtain ⟨i, y, hy, hmx⟩ := compact_max k (G.pos k) (G.mem hk) f hc
  have hk' := hmx k (G.pos k) (G.mem hk)
  unfold f at hk'
  rw [pen_self, sub_zero] at hk'
  refine hk'.trans ?_
  by_cases hy' : y ∈ D.inside
  · by_cases hi : G.active i
    · exfalso
      apply lower_impossible s v he ha ha' hi hy'
      · intro j
        have hm := hmx j y hy
        unfold f at hm
        linarith only [hm]
      · intro z hz
        have hm := hmx i z hz
        unfold f at hm
        linarith only [hm]
    · have hext : G.pos i ∉ D.inside := fun hx => hi ((G.inside_iff i).mpr hx)
      have hbound := (abs_le.mp (v.lip (G.pos i) y)).1
      rw [v.zero _ hext] at hbound
      have h0 := mul_nonneg ((price_nn G Q he).trans ha.le) (v.nonneg y)
      linarith only [s.terminal i hi, hbound, pen_young he Q.M (G.pos i) y, h0]
  · rw [v.zero _ hy', mul_zero]
    have hn : 0 ≤ Q.M^2 / 2 * ε := by positivity
    linarith only [s.nonneg i, pen_nonneg he (G.pos i) y, hn]

theorem error_scaled (s : G.Solves Q U) (v : Viscosity Q u) (he : 0 < ε)
    (hb : 0 ≤ b) (sh : G.Shield Q b) (i : I) (hi : G.active i) :
    |U i - u (G.pos i)| ≤ b + Q.M^2 / 2 * ε + price G Q ε * (Q.M * D.r) := by
  have hmr := mul_nonneg Q.Mpos.le D.radius_nonneg
  have hug := s.uniform hb sh i hi
  have huc := v.uniform ((G.inside_iff i).mp hi)
  by_cases hlt : price G Q ε < 1
  · apply close_left hmr hlt
    intro a ha ha'
    have ha0 := ((price_nn G Q he).trans ha.le)
    rw [abs_le]
    constructor
    · linarith only [hb, lower_doubled s v he ha ha' i hi,
        mul_le_mul_of_nonneg_left huc ha0]
    · linarith only [upper_doubled s v he ha ha' hb sh i hi,
        mul_le_mul_of_nonneg_left hug ha0]
  · have hmul := mul_le_mul_of_nonneg_right (le_of_not_gt hlt) hmr
    have hn : 0 ≤ Q.M^2 / 2 * ε := by positivity
    rw [abs_le]
    constructor
    · linarith only [hb, hmul, hn, huc, s.nonneg i]
    · linarith only [hmul, hn, hug, v.nonneg (G.pos i)]

theorem error_of_shield (s : G.Solves Q U) (v : Viscosity Q u)
    (hb : 0 ≤ b) (sh : G.Shield Q b) {ε : ℝ} (he : 0 < ε) (i : I) (hi : G.active i) :
    |U i - u (G.pos i)| ≤ b + (Q.M ^ 2 / 2 + Q.L * Q.M ^ 2 * D.r / Q.m) * ε +
      (Real.sqrt 3 * Q.M * D.r / (2 * Q.m)) * G.δ / ε := by
  refine (error_scaled s v he hb sh i hi).trans_eq ?_
  unfold price kpen
  have hm := Q.mpos
  field_simp
  ring

/-- The regular global error estimate, equation (3), for every positive ε. -/
theorem error (s : G.Solves Q U) (v : Viscosity Q u)
    {ε : ℝ} (he : 0 < ε) (i : I) (hi : G.active i) :
    |U i - u (G.pos i)| ≤ Q.M * G.δ +
      (Q.M ^ 2 / 2 + Q.L * Q.M ^ 2 * D.r / Q.m) * ε +
      (Real.sqrt 3 * Q.M * D.r / (2 * Q.m)) * G.δ / ε :=
  error_of_shield s v (mul_nonneg Q.Mpos.le G.radius_pos.le) (G.general_shield Q) he i hi

omit [Fintype I] in
theorem radius_pos_of_active (G : Grid D I A) {i : I} (hi : G.active i) : 0 < D.r := by
  have hx := (G.inside_iff i).mp hi
  obtain ⟨y, _, hy, h⟩ := D.near _ hx
  have hne : G.pos i ≠ y := fun heq => hy (heq ▸ hx)
  exact (norm_pos_iff.mpr (sub_ne_zero.mpr hne)).trans_le h

theorem balance {x b c d : ℝ} (hc : 0 < c) (hd : 0 < d)
    (h : ∀ ε : ℝ, 0 < ε → x ≤ b + c * ε + d / ε) :
    x ≤ b + 2 * Real.sqrt (c * d) := by
  let r := Real.sqrt (c * d)
  have hr : 0 < r := Real.sqrt_pos.mpr (mul_pos hc hd)
  have hr2 : r^2 = c * d := Real.sq_sqrt (mul_pos hc hd).le
  have he := div_pos hr hc
  have heq : d / (r / c) = r := by
    apply (div_eq_iff he.ne').mpr
    field_simp
    linarith only [hr2]
  have hm := h _ he
  rw [mul_div_cancel₀ _ hc.ne', heq] at hm
  change x ≤ b + 2 * r
  linarith only [hm]

/-- The optimized global bound b + 2√(ABδ). -/
theorem optimized_of_shield (s : G.Solves Q U) (v : Viscosity Q u)
    (hb : 0 ≤ b) (sh : G.Shield Q b) (i : I) (hi : G.active i) :
    |U i - u (G.pos i)| ≤ b + 2 * Real.sqrt
      ((Q.M ^ 2 / 2 + Q.L * Q.M ^ 2 * D.r / Q.m) *
        (Real.sqrt 3 * Q.M * D.r / (2 * Q.m) * G.δ)) := by
  have hr := radius_pos_of_active G hi
  have hm := Q.mpos
  have hM := Q.Mpos
  have hL := Q.Lnn
  have hδ := G.radius_pos
  apply balance (by positivity) (by positivity)
  intro ε he
  exact error_of_shield s v hb sh he i hi

theorem optimized (s : G.Solves Q U) (v : Viscosity Q u) (i : I) (hi : G.active i) :
    |U i - u (G.pos i)| ≤ Q.M * G.δ + 2 * Real.sqrt
      ((Q.M ^ 2 / 2 + Q.L * Q.M ^ 2 * D.r / Q.m) *
        (Real.sqrt 3 * Q.M * D.r / (2 * Q.m) * G.δ)) :=
  optimized_of_shield s v (mul_nonneg Q.Mpos.le G.radius_pos.le)
    (G.general_shield Q) i hi

end
end Finsler.RegularError
