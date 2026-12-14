import Conic.Slab

/-!
# Restricting a control set without changing the infimum

A strictly admissible path approximating a relaxed control on one slab
does not have to end at the exact same transverse point. The proof
allows this displacement and propagates it through a finite number of
layers. A terminal cost on the whole slice is essential.
-/

noncomputable section
namespace Conic.Exact
variable {E Y C : Type*} [NormedAddCommGroup E]
  (X : Exact Y C) (strict : C → Prop)

def restrict : Exact Y (Subtype strict) where
  terminal := X.terminal
  move n x c := X.move n x c.val
  cost n x c := X.cost n x c.val

theorem restrict_payoff (n : ℕ) (x : Y) (a : ℕ → Subtype strict) :
    (X.restrict strict).payoff n x a = X.payoff n x (fun k => (a k).val) := by
  induction n generalizing x a with
  | zero => rfl
  | succ n ih => rw [payoff, payoff, ih]; rfl

theorem restrict_bounded {J : ℕ} (hb : X.Bounded J) : (X.restrict strict).Bounded J := by
  intro n hn x
  obtain ⟨r, hr⟩ := hb n hn x
  refine ⟨r, ?_⟩
  rintro z ⟨a, rfl⟩
  rw [X.restrict_payoff]
  exact hr (Set.mem_range_self _)

variable [Nonempty C] [Nonempty (Subtype strict)]

theorem le_restrict {J n : ℕ} (hb : X.Bounded J) (hn : n ≤ J) (x : Y) :
    X.value n x ≤ (X.restrict strict).value n x := by
  apply ((X.restrict strict).value_glb (X.restrict_bounded strict hb) hn x).2
  rintro z ⟨a, rfl⟩
  rw [X.restrict_payoff]
  exact (X.value_glb hb hn x).1 (Set.mem_range_self _)

/-- Approximation in both state and one-sided cost suffices. The constants
2 and 1 below arise from a single short-step contraction bound. -/
theorem restriction_eq {J : ℕ} (hb : X.Bounded J) (coord : Y → E)
    {G : ℝ} (hG : 0 ≤ G)
    (h₀ : ∀ x y, |X.terminal x - X.terminal y| ≤ G * ‖coord x - coord y‖)
    (approx : ∀ n < J, ∀ y x c, ∀ δ : ℝ, 0 < δ → ∃ d : Subtype strict,
      ‖coord (X.move n y d.val) - coord (X.move n x c)‖ ≤ 2 * ‖coord y - coord x‖ + δ ∧
      X.cost n y d.val - X.cost n x c ≤ ‖coord y - coord x‖ + δ)
    (n : ℕ) (hn : n ≤ J) (x : Y) :
    (X.restrict strict).value n x = X.value n x := by
  have cross : ∀ k ≤ J, ∃ K : ℝ, 0 ≤ K ∧ ∀ y z,
      (X.restrict strict).value k y - X.value k z ≤ K * ‖coord y - coord z‖ := by
    intro k hk
    induction k with
    | zero =>
      refine ⟨G, hG, ?_⟩
      intro y z
      rw [value_zero, value_zero]
      exact (abs_le.mp (h₀ y z)).2
    | succ k ih =>
      obtain ⟨K, hK, cross⟩ := ih (Nat.le_of_succ_le hk)
      refine ⟨1 + 2*K, by positivity, ?_⟩
      intro y z
      rw [sub_le_iff_le_add', add_comm (X.value (k+1) z), ← sub_le_iff_le_add']
      apply X.le_value hb hk
      intro c
      apply le_of_forall_pos_le_add
      intro ε hε
      let δ := ε / (1+K)
      have hδ : 0 < δ := div_pos hε (by positivity)
      have hδeq : δ * (1+K) = ε := div_mul_cancel₀ _ (by positivity)
      obtain ⟨d, endpt, fee⟩ := approx k hk y z c δ hδ
      have pay := (X.restrict strict).value_le (X.restrict_bounded strict hb) hk y d
      change (X.restrict strict).value (k+1) y ≤
          X.cost k y d.val + (X.restrict strict).value k (X.move k y d.val) at pay
      have future := cross (X.move k y d.val) (X.move k z c)
      linarith only [pay, fee, future, mul_le_mul_of_nonneg_left endpt hK, hδeq]
  obtain ⟨K, _, h⟩ := cross n hn
  have e := h x x
  rw [sub_self, norm_zero, mul_zero] at e
  exact le_antisymm (sub_nonpos.mp e) (X.le_restrict strict hb hn x)

end Conic.Exact
