import RegularImprove.ScopePayoff

/-! # The numerical Dirichlet model and boundary barriers

The three-point update is unchanged even for stencils reaching beyond
the domain. Only exterior labels differ: they read the supplied extension
of the fee. The upper barrier uses a supporting plane and the chart
condition. The lower barrier smooths a downward cone so that a Lipschitz
constant as large as m is permitted, without a differentiability assumption.
-/

noncomputable section
namespace Finsler.Regular.Dirichlet
open Finsler.RegularError
open scoped InnerProductSpace
variable {D : Domain} {Q : Gauge D} {I A : Type*}
variable {G : Grid D I A} {g : Payoff Q} {U : I → ℝ}

structure Solves (G : Grid D I A) (g : Payoff Q) (U : I → ℝ) : Prop where
  terminal : ∀ i, ¬ G.active i → U i = g.fee (G.pos i)
  sub : ∀ i, G.active i → ∀ a, G.admissible i a → U i ≤ G.trial Q i a U
  attains : ∀ i, G.active i → ∃ a, G.admissible i a ∧ U i = G.trial Q i a U

theorem compare [Fintype I] (G : Grid D I A) (U V : I → ℝ) (K : I → A → ℝ)
    (hK : ∀ i, G.active i → ∀ a, G.admissible i a → 0 < K i a)
    (terminal : ∀ i, ¬ G.active i → U i ≤ V i ∧ 0 ≤ V i)
    (sub : ∀ i, G.active i → ∀ a, G.admissible i a → U i ≤ K i a + G.avg i a U)
    (sup : ∀ i, G.active i → ∃ a, G.admissible i a ∧ K i a + G.avg i a V ≤ V i)
    (k : I) : U k ≤ V k := by
  have hh : U k ≤ V k + 0 * |U k| := by
    apply close_left (abs_nonneg (U k)) zero_lt_one
    intro t ht ht'
    have hscaled : (1 - t) * U k ≤ V k := by
      obtain ⟨i, _, hmax⟩ := Finset.exists_max_image Finset.univ
        (fun j => (1 - t) * U j - V j) ⟨k, Finset.mem_univ _⟩
      by_cases hi : G.active i
      · obtain ⟨a, ha, ha'⟩ := sup i hi
        have h := G.avg_le hi ha (U := fun j => (1-t) * U j - V j)
          (V := fun _ => (1-t) * U i - V i) (fun j => hmax _ (Finset.mem_univ _))
        rw [G.avg_sub, G.avg_mul, G.avg_const hi ha] at h
        have hs := mul_le_mul_of_nonneg_left (sub i hi a ha) (sub_nonneg.mpr ht'.le)
        exfalso
        linarith only [hs, ha', h, mul_pos ht (hK i hi a ha)]
      · obtain ⟨hl, hr⟩ := terminal i hi
        have hn := mul_le_mul_of_nonneg_left hl (sub_nonneg.mpr ht'.le)
        have htV := mul_nonneg ht.le hr
        have hk := hmax k (Finset.mem_univ _)
        linarith only [hn, htV, hk]
    linarith only [hscaled, mul_le_mul_of_nonneg_left (le_abs_self (U k)) ht.le]
  simpa using hh

theorem Solves.nonneg [Fintype I] (s : Solves G g U) (k : I) : 0 ≤ U k := by
  apply G.discrete_compare (fun _ => 0) U (fun i a => Q.F (G.pos i) (G.w i a))
    (fun _ hi _ ha => G.cost_pos Q hi ha) _ _ _ k
  · intro i hn
    exact ⟨le_rfl, (g.nonneg _).trans_eq (s.terminal i hn).symm⟩
  · intro i hi a ha
    rw [G.avg_const hi ha, add_zero]
    exact (G.cost_pos Q hi ha).le
  · intro i hi
    obtain ⟨a, ha, eq⟩ := s.attains i hi
    exact ⟨a, ha, eq.ge⟩

theorem avg_add (G : Grid D I A) (i : I) (a : A) (v w : I → ℝ) :
    G.avg i a (fun j => v j + w j) = G.avg i a v + G.avg i a w := by
  simp only [Grid.avg, mul_add, Finset.sum_add_distrib]

theorem average_radius {i : I} {a : A} (hi : G.active i) (ha : G.admissible i a)
    (y : E) :
    G.avg i a (fun j => ‖G.pos j - y‖) ≤ ‖G.pos i - y‖ + Real.sqrt 3 * ‖G.w i a‖ := by
  obtain ⟨n,hn,hz⟩ := G.chart i hi a ha
  have hx : G.avg i a (fun j => ‖G.pos j - y‖) ≤
      ∑ j, G.p i a j * (‖G.pos i - y‖ + Real.sqrt 3 * ⟪n, G.z i a j⟫_ℝ) := by
    apply G.weighted_le hi ha (f := fun j => ‖G.pos (G.next i a j) - y‖)
    intro j
    have ht := norm_sub_le_norm_sub_add_norm_sub (G.pos (G.next i a j)) (G.pos i) y
    unfold Grid.z
    linarith only [ht,hz j]
  simp only [mul_add, Finset.sum_add_distrib, G.weighted_const hi ha,
    mul_left_comm _ (Real.sqrt 3), ← Finset.mul_sum, ← G.dot_w] at hx
  have hdot : ⟪n, G.w i a⟫_ℝ ≤ ‖G.w i a‖ := by
    simpa only [hn,one_mul] using real_inner_le_norm n (G.w i a)
  exact hx.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left hdot (Real.sqrt_nonneg _)))

theorem linear_barrier_avg {i : I} {a : A} (hi : G.active i)
    (ha : G.admissible i a) (n y : E) (c : ℝ) (hc : 0 ≤ c)
    (hn : ‖n‖ = 1) (hs : 0 ≤ ⟪n,y-G.pos i⟫_ℝ) :
    G.avg i a (fun j => max 0 (c * (⟪n,y-G.pos j⟫_ℝ + G.δ))) =
      c * (⟪n,y-G.pos i⟫_ℝ + G.δ) - c * ⟪n,G.w i a⟫_ℝ := by
  have hv (j : Fin 3) : max 0 (c * (⟪n,y-G.pos (G.next i a j)⟫_ℝ + G.δ)) =
      c * (⟪n,y-G.pos i⟫_ℝ + G.δ) - c * ⟪n,G.z i a j⟫_ℝ := by
    have he : y-G.pos (G.next i a j) = y-G.pos i - G.z i a j := by simp [Grid.z]
    have h := real_inner_le_norm n (G.z i a j)
    rw [hn, one_mul] at h
    have hz : ⟪n,G.z i a j⟫_ℝ ≤ G.δ := h.trans (G.offset_le i hi a ha j)
    rw [he, inner_sub_right, max_eq_right (mul_nonneg hc (by linarith only [hs,hz]))]
    ring
  simp only [Grid.avg, hv, mul_sub, Finset.sum_sub_distrib, G.weighted_const hi ha,
    G.dot_w, Finset.mul_sum, mul_left_comm _ c]
  rw [← Finset.mul_sum, G.weighted_const hi ha]

def Payoff.C (g : Payoff Q) := Q.M + Real.sqrt 3 * g.p

def Payoff.K (g : Payoff Q) := g.C + g.p

theorem Payoff.cpos (g : Payoff Q) : 0 < g.C :=
  add_pos_of_pos_of_nonneg Q.Mpos (mul_nonneg (Real.sqrt_nonneg _) g.pnn)

theorem Payoff.kpos (g : Payoff Q) : 0 < g.K :=
  add_pos_of_pos_of_nonneg g.cpos g.pnn

theorem Payoff.p_le_K (g : Payoff Q) : g.p ≤ g.K := le_add_of_nonneg_left g.cpos.le

theorem Payoff.M_le_K (g : Payoff Q) : Q.M ≤ g.K :=
  le_trans (le_add_of_nonneg_right (mul_nonneg (Real.sqrt_nonneg _) g.pnn))
    (le_add_of_nonneg_right g.pnn)

theorem Solves.boundary [Fintype I] (s : Solves G g U) (k : I) (hk : G.active k)
    (y : E) (hy : y ∈ D.body) (he : y ∉ D.inside) :
    U k ≤ g.fee y + g.K * ‖G.pos k - y‖ + g.C * G.δ := by
  obtain ⟨n,hn,hs⟩ := D.support y hy he
  let V (j : I) := g.fee y + g.p * ‖G.pos j-y‖ + max 0 (g.C * (⟪n,y-G.pos j⟫_ℝ + G.δ))
  have eq (j : I) (hj : G.active j) :
      V j = g.fee y + g.p * ‖G.pos j-y‖ + g.C * (⟪n,y-G.pos j⟫_ℝ + G.δ) := by
    have h := hs _ ((G.inside_iff j).mp hj)
    unfold V
    rw [max_eq_right (mul_nonneg g.cpos.le (add_nonneg h G.radius_pos.le))]
  have hu : U k ≤ V k := by
    apply compare G U V (fun i a => Q.F (G.pos i) (G.w i a))
      (fun _ hi _ ha => G.cost_pos Q hi ha) _ s.sub _ k
    · intro i hi
      have h : U i ≤ V i := by
        rw [s.terminal i hi]
        exact (by linarith only [g.fee_diff (G.pos i) y] :
          g.fee (G.pos i) ≤ g.fee y + g.p * ‖G.pos i-y‖).trans
            (le_add_of_nonneg_right (le_max_left _ _))
      exact ⟨h, (s.nonneg _).trans h⟩
    · intro i hi
      obtain ⟨a,ha,t,ht,hw⟩ := G.cover i hi n hn
      refine ⟨a,ha,?_⟩
      have hproj : ⟪n,G.w i a⟫_ℝ = ‖G.w i a‖ := by
        change G.w i a = t • n at hw
        rw [hw, real_inner_smul_right, real_inner_self_eq_norm_sq, norm_smul,
          Real.norm_of_nonneg ht.le, hn]
        ring
      have hv : G.avg i a V ≤
          g.fee y + g.p * (‖G.pos i - y‖ + Real.sqrt 3 * ‖G.w i a‖) +
          (g.C * (⟪n,y-G.pos i⟫_ℝ + G.δ) - g.C * ‖G.w i a‖) := by
        unfold V
        rw [avg_add, avg_add, G.avg_const hi ha, G.avg_mul,
          linear_barrier_avg hi ha _ _ _ g.cpos.le hn (hs _ ((G.inside_iff i).mp hi)), hproj]
        exact add_le_add (add_le_add le_rfl
          (mul_le_mul_of_nonneg_left (average_radius hi ha y) g.pnn)) le_rfl
      rw [eq i hi]
      unfold Payoff.C at *
      linarith only [hv,Q.upper _ (G.mem hi) (G.w i a)]
  rw [eq k hk] at hu
  have hd := real_inner_le_norm n (y-G.pos k)
  rw [hn,one_mul,norm_sub_rev] at hd
  unfold Payoff.K
  linarith only [hu,mul_le_mul_of_nonneg_left hd g.cpos.le]

theorem Solves.uniform [Fintype I] (s : Solves G g U) (k : I) (hk : G.active k) :
    U k ≤ g.cap + g.K * D.r + g.C * G.δ := by
  obtain ⟨y,hy,he,hr⟩ := D.near _ ((G.inside_iff _).mp hk)
  exact (s.boundary k hk y hy he).trans (add_le_add (add_le_add (g.bounded _)
    (mul_le_mul_of_nonneg_left hr g.kpos.le)) le_rfl)

end Finsler.Regular.Dirichlet
end
