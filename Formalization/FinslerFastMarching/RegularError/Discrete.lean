import RegularError.Core

/-!
# Finite comparison and the boundary contribution

The argument works for arbitrary positive costs. The angular causality
condition is *not* needed once a solution of the discrete equation is given.
A supporting plane needs to control only the three vertices of its chosen
action; no restriction on the overshoot in other actions is necessary.
-/

namespace Finsler.RegularError.Grid
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} {I A : Type*}
variable (G : Grid D I A) (Q : Gauge D)

theorem avg_mul (i : I) (a : A) (c : ℝ) (U : I → ℝ) :
    G.avg i a (fun j => c * U j) = c * G.avg i a U := by
  simp only [avg, Finset.mul_sum, mul_left_comm c]

theorem avg_sub (i : I) (a : A) (U V : I → ℝ) :
    G.avg i a (fun j => U j - V j) = G.avg i a U - G.avg i a V := by
  simp only [avg, mul_sub, Finset.sum_sub_distrib]

theorem avg_const {i : I} {a : A} (hi : G.active i) (ha : G.admissible i a)
    (c : ℝ) : G.avg i a (fun _ => c) = c := G.weighted_const hi ha c

theorem avg_le {i : I} {a : A} (hi : G.active i) (ha : G.admissible i a)
    {U V : I → ℝ} (h : ∀ j, U (G.next i a j) ≤ V (G.next i a j)) :
    G.avg i a U ≤ G.avg i a V :=
  G.weighted_le hi ha (f := fun j => U (G.next i a j)) (g := fun j => V (G.next i a j)) h

/-- A strict rescaling of the subsolution rules out a positive interior
maximum of the difference. Closed endpoint follows by an algebraic limit. -/
theorem discrete_compare [Fintype I] (U V : I → ℝ) (K : I → A → ℝ)
    (hK : ∀ i, G.active i → ∀ a, G.admissible i a → 0 < K i a)
    (terminal : ∀ i, ¬ G.active i → U i ≤ 0 ∧ 0 ≤ V i)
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
        have hn := mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr ht'.le) hl
        have hk := hmax k (Finset.mem_univ _)
        linarith only [hn, hr, hk]
    linarith only [hscaled, mul_le_mul_of_nonneg_left (le_abs_self (U k)) ht.le]
  simpa using hh

variable {G Q} {U : I → ℝ}

theorem Solves.nonneg [Fintype I] (s : G.Solves Q U) (k : I) : 0 ≤ U k := by
  apply G.discrete_compare (fun _ => 0) U (fun i a => Q.F (G.pos i) (G.w i a))
    (fun _ hi _ ha => G.cost_pos Q hi ha) _ _ _ k
  · intro i hn
    exact ⟨le_rfl, (s.terminal i hn).ge⟩
  · intro i hi a ha
    rw [G.avg_const hi ha, add_zero]
    exact (G.cost_pos Q hi ha).le
  · intro i hi
    obtain ⟨a, ha, eq⟩ := s.attains i hi
    exact ⟨a, ha, eq.ge⟩

variable (G Q)

/-- The support normal may depend on the boundary point. In a box,
use a coordinate normal and the axial singleton action, giving b = M h. -/
def Shield (b : ℝ) : Prop :=
  ∀ y ∈ D.body, y ∉ D.inside → ∃ n : E, ‖n‖ = 1 ∧
    (∀ i, G.active i → 0 ≤ ⟪n, y - G.pos i⟫_ℝ) ∧
    ∀ i, G.active i → ∃ a, G.admissible i a ∧
      (∃ t : ℝ, 0 < t ∧ G.w i a = t • n) ∧
      ∀ j, 0 < G.p i a j → Q.M * ⟪n, G.z i a j⟫_ℝ ≤ b

theorem general_shield : G.Shield Q (Q.M * G.δ) := by
  intro y hy he
  obtain ⟨n, hn, hs⟩ := D.support y hy he
  refine ⟨n, hn, fun i hi => hs _ ((G.inside_iff i).mp hi), ?_⟩
  intro i hi
  obtain ⟨a, ha, ht⟩ := G.cover i hi n hn
  refine ⟨a, ha, ht, ?_⟩
  intro j _
  apply mul_le_mul_of_nonneg_left _ Q.Mpos.le
  have h := real_inner_le_norm n (G.z i a j)
  rw [hn, one_mul] at h
  exact h.trans (G.offset_le i hi a ha j)

theorem boundary_avg {i : I} {a : A} (hi : G.active i) (ha : G.admissible i a)
    (n y : E) (b : ℝ) (hs : 0 ≤ ⟪n, y - G.pos i⟫_ℝ)
    (h : ∀ j, 0 < G.p i a j → Q.M * ⟪n, G.z i a j⟫_ℝ ≤ b) :
    G.avg i a (fun j => max 0 (Q.M * ⟪n, y - G.pos j⟫_ℝ + b)) =
      Q.M * ⟪n, y - G.pos i⟫_ℝ + b - Q.M * ⟪n, G.w i a⟫_ℝ := by
  have step (j : Fin 3) : G.p i a j * max 0 (Q.M * ⟪n, y - G.pos (G.next i a j)⟫_ℝ + b) =
      G.p i a j * (Q.M * ⟪n, y - G.pos i⟫_ℝ + b) -
        Q.M * (G.p i a j * ⟪n, G.z i a j⟫_ℝ) := by
    rcases (G.pnn i hi a ha j).eq_or_lt with hz | hp
    · simp [← hz]
    have eq : y - G.pos (G.next i a j) = y - G.pos i - G.z i a j := by
      simp [z]
    rw [eq, inner_sub_right]
    have hn := mul_nonneg Q.Mpos.le hs
    rw [max_eq_right (by linarith only [h j hp, hn])]
    ring
  simp only [avg, step, Finset.sum_sub_distrib, G.weighted_const hi ha, G.dot_w,
    Finset.mul_sum]

variable {G Q} {b : ℝ}

theorem Solves.boundary [Fintype I] (s : G.Solves Q U) (hb : 0 ≤ b) (shield : G.Shield Q b)
    (k : I) (hk : G.active k) (y : E) (hy : y ∈ D.body) (he : y ∉ D.inside) :
    U k ≤ Q.M * ‖G.pos k - y‖ + b := by
  obtain ⟨n, hn, hs, hact⟩ := shield y hy he
  let V (j : I) : ℝ := max 0 (Q.M * ⟪n, y - G.pos j⟫_ℝ + b)
  have eq (j : I) (hj : G.active j) : V j = Q.M * ⟪n, y - G.pos j⟫_ℝ + b :=
    max_eq_right (add_nonneg (mul_nonneg Q.Mpos.le (hs j hj)) hb)
  have hbound : U k ≤ V k := by
    apply G.discrete_compare U V (fun i a => Q.F (G.pos i) (G.w i a))
      (fun _ hi _ ha => G.cost_pos Q hi ha) _ s.sub _ k
    · intro i hi
      exact ⟨(s.terminal i hi).le, le_max_left _ _⟩
    · intro i hi
      obtain ⟨a, ha, ⟨t, ht, heq⟩, h⟩ := hact i hi
      refine ⟨a, ha, ?_⟩
      have hh : ‖G.w i a‖ = ⟪n, G.w i a⟫_ℝ := by
        rw [heq, norm_smul, Real.norm_of_nonneg ht.le, real_inner_smul_right,
          real_inner_self_eq_norm_sq, hn]
        ring
      have hv := G.boundary_avg Q hi ha n y b (hs i hi) h
      change G.avg i a V = _ at hv
      have hcost := Q.upper _ (G.mem hi) (G.w i a)
      rw [hh] at hcost
      rw [hv, eq i hi]
      linarith only [hcost]
  rw [eq k hk] at hbound
  have hdot := real_inner_le_norm n (y - G.pos k)
  rw [hn, one_mul, norm_sub_rev] at hdot
  exact hbound.trans (add_le_add_right (mul_le_mul_of_nonneg_left hdot Q.Mpos.le) b)

theorem Solves.uniform [Fintype I] (s : G.Solves Q U) (hb : 0 ≤ b) (shield : G.Shield Q b)
    (i : I) (hi : G.active i) : U i ≤ Q.M * D.r + b := by
  obtain ⟨y, hy, he, hr⟩ := D.near _ ((G.inside_iff i).mp hi)
  exact (s.boundary hb shield i hi y hy he).trans
    (add_le_add_right (mul_le_mul_of_nonneg_left hr Q.Mpos.le) b)

end
end Finsler.RegularError.Grid
