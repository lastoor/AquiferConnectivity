import RegularError.Rate

/-!
# A deterministic lower-bound certificate at a tie

Write X,Y for two affine coordinates decreasing the remaining cost at the
same rate under a fixed action. Set s = 1 + Kh - (X+Y)/2, d = X-Y and
T = √h. The hypotheses below ask for conditional first and second moments
at a *single* step, not a distribution of exit times or a lower error bound.
If the step has mean μh and difference variance σ²h², take c = σ²/μ.
An explicit barrier then gives a loss of order T without Wald's identity.
-/

namespace Finsler.RegularError
noncomputable section
variable {D : Domain} {I A : Type*} {G : Grid D I A} {Q : Gauge D} {U : I → ℝ}

structure Tie (G : Grid D I A) (Q : Gauge D) where
  s : I → ℝ
  d : I → ℝ
  T : ℝ
  c : ℝ
  ht : 0 < T
  ht1 : T ≤ 1
  hc : 0 < c
  lo : ∀ i, |d i| ≤ 2 * s i
  high : ∀ i, s i ≤ 3
  move : ∀ i, G.active i → ∃ a, G.admissible i a ∧
    G.avg i a s = s i - Q.F (G.pos i) (G.w i a) ∧
    G.avg i a d = d i ∧
    d i ^ 2 + c * T^2 * Q.F (G.pos i) (G.w i a) ≤ G.avg i a (fun j => d j ^ 2) ∧
    ∀ j, |d (G.next i a j) - d i| ≤ T

namespace Tie
variable (W : Tie G Q)

def Z : ℝ := (6 * W.c + 4) * W.T

def quad (i : I) : ℝ := W.c * W.T ^ 2 * W.s i + W.d i ^ 2

def reward (i : I) : ℝ :=
  if |W.d i| ≤ W.T then max (W.quad i) (W.Z * |W.d i| / 2) else W.Z * |W.d i| / 2

def barrier (i : I) := W.s i - W.Z⁻¹ * W.reward i

theorem Zpos : 0 < W.Z := by
  have := W.hc
  have := W.ht
  unfold Z
  positivity

theorem nonneg (i : I) : 0 ≤ W.barrier i := by
  unfold barrier
  apply sub_nonneg.mpr
  rw [inv_mul_le_iff₀ W.Zpos]
  have hs : 0 ≤ W.s i := by linarith only [W.lo i, abs_nonneg (W.d i)]
  unfold reward
  split
  next h =>
    refine max_le ?_ (by linarith only [mul_le_mul_of_nonneg_left (W.lo i) W.Zpos.le])
    have h1 := mul_le_mul_of_nonneg_right h (abs_nonneg (W.d i))
    rw [← sq, sq_abs] at h1
    have h2 := mul_le_mul_of_nonneg_left (W.lo i) W.ht.le
    have h3 := mul_le_mul_of_nonneg_right W.ht1
      (mul_nonneg (mul_nonneg W.hc.le W.ht.le) hs)
    have h4 := mul_nonneg (mul_nonneg W.hc.le W.ht.le) hs
    have h5 := mul_nonneg W.ht.le hs
    unfold quad Z
    linarith only [h1,h2,h3,h4,h5]
  next _ =>
    linarith only [mul_le_mul_of_nonneg_left (W.lo i) W.Zpos.le]

theorem collar {j : I} (h : |W.d j| ≤ 2 * W.T) : W.quad j ≤ W.reward j := by
  unfold reward
  split
  · exact le_max_left _ _
  next hj =>
    have h1 := mul_le_mul_of_nonneg_right h (abs_nonneg (W.d j))
    rw [← sq, sq_abs] at h1
    have h2 := mul_le_mul_of_nonneg_left (W.high j) (mul_nonneg W.hc.le (sq_nonneg W.T))
    have h3 := mul_le_mul_of_nonneg_left (le_of_not_ge hj) (mul_nonneg W.hc.le W.ht.le)
    unfold quad Z
    linarith only [h1,h2,h3]

theorem floor (j : I) : W.Z / 2 * |W.d j| ≤ W.reward j := by
  rw [div_mul_eq_mul_div]
  unfold reward
  split
  · exact le_max_right _ _
  · exact le_rfl

theorem reward_mean {i : I} (hi : G.active i) {a : A} (ha : G.admissible i a)
    (hd : G.avg i a W.d = W.d i) :
    W.Z * |W.d i| / 2 ≤ G.avg i a W.reward := by
  have hz := (div_pos W.Zpos zero_lt_two).le
  have h1 := G.avg_le hi ha (U := fun j => W.Z / 2 * W.d j) (V := W.reward)
    (fun j => (mul_le_mul_of_nonneg_left (le_abs_self _) hz).trans (W.floor _))
  have h2 := G.avg_le hi ha (U := fun j => (-(W.Z / 2)) * W.d j) (V := W.reward) (by
    intro j
    dsimp only
    rw [neg_mul, ← mul_neg]
    exact (mul_le_mul_of_nonneg_left (neg_le_abs _) hz).trans (W.floor _))
  rw [G.avg_mul, hd] at h1 h2
  rcases le_total 0 (W.d i) with h|h
  · rw [abs_of_nonneg h]
    linarith only [h1]
  · rw [abs_of_nonpos h]
    linarith only [h2]

theorem reward_gain {i : I} (hi : G.active i) :
    ∃ a, G.admissible i a ∧ G.avg i a W.s = W.s i - Q.F (G.pos i) (G.w i a) ∧
      W.reward i ≤ G.avg i a W.reward := by
  obtain ⟨a, ha, hs, hd, hv, hj⟩ := W.move i hi
  refine ⟨a, ha, hs, ?_⟩
  have hmean := W.reward_mean hi ha hd
  by_cases h : |W.d i| ≤ W.T
  · rw [reward, if_pos h]
    refine max_le ?_ hmean
    have hquad := G.avg_le hi ha (U := fun j => W.c * W.T^2 * W.s j - (-1) * (W.d j)^2)
      (V := W.reward) (by
        intro j
        dsimp only
        rw [neg_one_mul, sub_neg_eq_add]
        apply W.collar
        have h0 := abs_sub_le (W.d (G.next i a j)) (W.d i) 0
        rw [sub_zero, sub_zero] at h0
        linarith only [h0, h, hj j])
    rw [G.avg_sub, G.avg_mul, G.avg_mul, hs] at hquad
    unfold quad
    linarith only [hquad, hv]
  · rw [reward, if_neg h]
    exact hmean

theorem upper [Fintype I] (s : G.Solves Q U) (k : I) : U k ≤ W.barrier k := by
  apply G.discrete_compare U W.barrier (fun i a => Q.F (G.pos i) (G.w i a))
    (fun _ hi _ ha => G.cost_pos Q hi ha) _ s.sub _ k
  · intro i hi
    exact ⟨(s.terminal i hi).le, W.nonneg i⟩
  · intro i hi
    obtain ⟨a, ha, hs, hr⟩ := W.reward_gain hi
    refine ⟨a, ha, ?_⟩
    unfold barrier
    rw [G.avg_sub, G.avg_mul, hs]
    dsimp only
    linarith only [mul_le_mul_of_nonneg_left hr (inv_pos.mpr W.Zpos).le]

/-- Quantitative loss at the tie. For s k = 1 + Kh this gives
1 - U k ≥ c/(6c+4) * √h - Kh. -/
theorem loss [Fintype I] (s : G.Solves Q U) (k : I)
    (hd : W.d k = 0) (hs : 1 ≤ W.s k) :
    W.c / (6 * W.c + 4) * W.T ≤ W.s k - U k := by
  have h := W.upper s k
  unfold barrier at h
  have h0 : |W.d k| ≤ 2 * W.T := by rw [hd, abs_zero]; linarith only [W.ht]
  have hq := W.collar h0
  unfold quad at hq
  rw [hd, zero_pow (by decide : 2 ≠ 0), add_zero] at hq
  have hq' : W.c * W.T^2 ≤ W.reward k := by
    have h1 := mul_le_mul_of_nonneg_left hs (mul_nonneg W.hc.le (sq_nonneg W.T))
    linarith only [h1, hq]
  have eq : W.c / (6 * W.c + 4) * W.T = W.Z⁻¹ * (W.c * W.T^2) := by
    have hc := W.hc
    have ht := W.ht
    unfold Z
    field_simp
    ring
  rw [eq]
  linarith only [h, mul_le_mul_of_nonneg_left hq' (inv_pos.mpr W.Zpos).le]

end Tie
end
end Finsler.RegularError
