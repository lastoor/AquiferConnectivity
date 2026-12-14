import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.GeomSum
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-! # Aggregating face and operation counts across scales -/
namespace Finsler.StencilCount

private lemma two_sum (J : ℕ) : (∑ j ∈ Finset.range J, 2^j) + 1 = (2:ℕ)^J := by
  induction J with
  | zero => simp
  | succ J ih => rw [Finset.sum_range_succ, pow_succ]; omega

theorem dyadic_exact (J : ℕ) :
    (∑ j ∈ Finset.range J, 2^j * (1+J-j)) + (J+3) = 3 * 2^J := by
  induction J with
  | zero => simp
  | succ J ih =>
    rw [Finset.sum_range_succ, pow_succ]
    have h : (∑ j ∈ Finset.range J, 2^j * (1+J.succ-j)) =
        (∑ j ∈ Finset.range J, 2^j * (1+J-j)) + ∑ j ∈ Finset.range J, 2^j := by
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro j hj
      have hj' := Finset.mem_range.mp hj
      rw [show 1+J.succ-j = (1+J-j)+1 by omega, mul_add, mul_one]
    rw [h, show 1+J.succ-J = 2 by omega]
    have h' := two_sum J
    omega

theorem dyadic_sum (J : ℕ) :
    (∑ j ∈ Finset.range J, 2^j * (1+J-j)) ≤ 3 * 2^J := by
  have h := dyadic_exact J
  omega

end Finsler.StencilCount
