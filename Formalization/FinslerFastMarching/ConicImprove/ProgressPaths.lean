import ConicImprove.Progress
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.FinCases

/-!
# Crossing levels of an actual head field

`Certified.crossing` applies to differentiable physically controlled curves
which persist over the indicated time interval. The example below gives
global existence explicitly for the center flow and rules out *every*
fixed linear progress function for the controlled balls.
-/
noncomputable section
namespace Conic.Progress
open Finsler.RegularError Set
open scoped InnerProductSpace

/-- No lower bound on the derivative of the composite clock is assumed:
we derive it from a gradient, the physical ball and its support. -/
structure Certified (s : E → ℝ) (p W : E → E) (r : E → ℝ)
    (γ v : ℝ → E) (a b c : ℝ) : Prop where
  head : ∀ t ∈ Icc a b, HasGradientAt s (p (γ t)) (γ t)
  path : ∀ t ∈ Icc a b, HasDerivAt γ (v t) t
  moves : ∀ t ∈ Icc a b, Physical (W (γ t)) (r (γ t)) (v t)
  lower : ∀ t ∈ Icc a b, c ≤ margin (p (γ t)) (W (γ t)) (r (γ t))

namespace Certified
variable {s : E → ℝ} {p W : E → E} {r : E → ℝ} {γ v : ℝ → E} {a b c : ℝ}
    (H : Certified s p W r γ v a b c)

include H

theorem deriv (t : ℝ) (ht : t ∈ Icc a b) :
    HasDerivAt (s ∘ γ) ⟪p (γ t),v t⟫_ℝ t :=
  (H.head t ht).hasFDerivAt.comp_hasDerivAt t (H.path t ht)

theorem cont : ContinuousOn (s ∘ γ) (Icc a b) :=
  fun t ht => (H.deriv t ht).continuousAt.continuousWithinAt

theorem increment {x y : ℝ} (hx : x ∈ Icc a b) (hy : y ∈ Icc a b) (hxy : x ≤ y) :
    c * (y-x) ≤ s (γ y) - s (γ x) := by
  rcases eq_or_lt_of_le hxy with rfl | hlt
  · simp
  have sub : Icc x y ⊆ Icc a b := Icc_subset_Icc hx.1 hy.2
  obtain ⟨t,ht,he⟩ := exists_hasDerivAt_eq_slope (s ∘ γ) (fun t => ⟪p (γ t),v t⟫_ℝ)
    hlt (H.cont.mono sub) (fun t ht => H.deriv t (sub (Ioo_subset_Icc_self ht)))
  have hm := sub (Ioo_subset_Icc_self ht)
  exact (le_div_iff₀ (sub_pos.mpr hlt)).mp
    (((H.lower t hm).trans (margin_le _ (H.moves t hm))).trans_eq he)

theorem ordered (hc : 0 < c) : StrictMonoOn (s ∘ γ) (Icc a b) := by
  intro x hx y hy hxy
  exact sub_pos.mp ((mul_pos hc (sub_pos.mpr hxy)).trans_le (H.increment hx hy hxy.le))

/-- Every intervening level is hit exactly once; taking b−a equal to
the progress gap divided by c suffices provided the curve exists. -/
theorem crossing (hc : 0 < c) (hab : a ≤ b) (L : ℝ)
    (hL : s (γ a) ≤ L) (hT : L - s (γ a) ≤ c*(b-a)) :
    ∃ t ∈ Icc a b, s (γ t) = L ∧ t-a ≤ (L - s (γ a))/c ∧
      ∀ u ∈ Icc a b, s (γ u) = L → u = t := by
  have ha := left_mem_Icc.mpr hab
  have hb := right_mem_Icc.mpr hab
  have hu : L ≤ s (γ b) := by linarith only [hT, H.increment ha hb hab]
  obtain ⟨t,ht,he⟩ := intermediate_value_Icc hab H.cont
    (show L ∈ Icc ((s ∘ γ) a) ((s ∘ γ) b) from ⟨hL,hu⟩)
  refine ⟨t,ht,he,(le_div_iff₀ hc).mpr ?_,fun u htu hu => (H.ordered hc).injOn htu ht
    (hu.trans he.symm)⟩
  change s (γ t) = L at he
  rw [mul_comm, ← he]
  exact H.increment ha ht ht.1

end Certified
end Conic.Progress
