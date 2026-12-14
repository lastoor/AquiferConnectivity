import StencilCount.Lower
import StencilCount.LayerCost

/-!
# Adaptive angular work for the planar inset construction

This is a discrete proof: no distributional derivatives are used.
For a convex radial gauge section g with subslopes in [−1,1], the
seven-times-expanded midpoint defects at one dyadic level sum to at
most 98h. The slope difference telescopes with an offset of exactly
seven mesh points. We count **all** failures, including intervals an
adaptive algorithm might never visit. This upper bounds every actual
binary subdivision tree. The cutoffs here are those for R=16 in the
constructive version of the inset argument.
-/
namespace Finsler.StencilCount
open Finsler.Geometry
noncomputable section

structure Slopes (g p : ℝ → ℝ) : Prop where
  lower : ∀ x y, g x + p x * (y - x) ≤ g y
  bounded : ∀ x, |p x| ≤ 1

/-- Construct the slopes directly from a normalized sublinear gauge on a
chart line. In the paper this is the gauge of the normalized planar body. -/
theorem gauge_slopes {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    {G : V → ℝ} {m : ℝ} (hg : GaugeBounds G m 1)
    (u e : V) (he : ‖e‖ ≤ 1) :
    ∃ p, Slopes (fun t : ℝ => G (u + t • e)) p := by
  choose L hL hl using fun t : ℝ => support hg (u + t • e)
  refine ⟨fun t => L t e, ?_, ?_⟩
  · intro x y
    rw [← hL x]
    have h := hl x (u + y • e)
    simp only [map_add, map_smul, smul_eq_mul] at h ⊢
    linarith
  · intro x
    have h1 := (hl x e).trans (hg.hi e)
    have h2 := (hl x (-e)).trans (hg.hi (-e))
    rw [map_neg, norm_neg] at h2
    exact abs_le.mpr ⟨by linarith, by linarith⟩

def defect (g : ℝ → ℝ) (c h : ℝ) := g (c+7*h) + g (c-7*h) - 2 * g c

lemma defect_bounds {g p : ℝ → ℝ} (hp : Slopes g p) (c h : ℝ) :
    0 ≤ defect g c h ∧ defect g c h ≤ 7*h*(p (c+7*h)-p (c-7*h)) := by
  unfold defect
  constructor
  · linarith only [hp.lower c (c+7*h), hp.lower c (c-7*h)]
  · linarith only [hp.lower (c+7*h) c, hp.lower (c-7*h) c]

lemma offset_sum (p : ℕ → ℝ) (hb : ∀ j, |p j| ≤ 1) (n k : ℕ) :
    (∑ j ∈ Finset.range n, (p (k+j) - p j)) ≤ 2 * k := by
  have h1 : (∑ j ∈ Finset.range k, p (n+j)) ≤ (k:ℝ) := by
    have h := Finset.sum_le_card_nsmul (Finset.range k) (fun j => p (n+j)) 1
      (fun j _ => (abs_le.mp (hb (n+j))).2)
    simpa using h
  have h2 : -(k:ℝ) ≤ (∑ j ∈ Finset.range k, p j) := by
    calc
      _ = ∑ _j ∈ Finset.range k, (-1:ℝ) := by simp
      _ ≤ _ := Finset.sum_le_sum (fun j _ => (abs_le.mp (hb j)).1)
  rw [Finset.sum_sub_distrib]
  have hsum := Finset.sum_range_add p k n
  rw [Nat.add_comm k n, Finset.sum_range_add p n k] at hsum
  linarith only [h1,h2,hsum]

def center (h : ℝ) (i : ℕ) := -1 + (2*(i:ℝ)+1)*h

/-- Scale-wise total defect. Only the number seven, not the number of grid
intervals, appears in the telescoping boundary terms. -/
theorem defect_budget {g p : ℝ → ℝ} (hp : Slopes g p) {h : ℝ} (hh : 0 < h) (n : ℕ) :
    (∑ i ∈ Finset.range n, defect g (center h i) h) ≤ 98 * h := by
  let u := fun i => p (center h i - 7*h)
  have hu := offset_sum u (fun i => hp.bounded _) n 7
  norm_num at hu
  calc
    _ ≤ ∑ i ∈ Finset.range n, 7*h*(u (7+i)-u i) := by
      apply Finset.sum_le_sum
      intro i _
      have e : center h (7+i) - 7*h = center h i + 7*h := by
        simp only [center, Nat.cast_add, Nat.cast_ofNat]
        ring
      unfold u
      rw [e]
      exact (defect_bounds hp _ _).2
    _ ≤ _ := by
      rw [← Finset.mul_sum, Finset.sum_sub_distrib]
      linarith only [mul_le_mul_of_nonneg_left hu hh.le]

/-- Every failed interval at depth j in the constructive R=16 test. -/
def failures (g : ℝ → ℝ) (d : ℝ) (j : ℕ) : Finset ℕ :=
  let h := 1 / (2:ℝ)^j
  (Finset.range (2^j)).filter (fun i =>
    1/32 < 2*h ∨ d/128 < defect g (center h i) h)

lemma failure_size (g : ℝ → ℝ) (d : ℝ) (j : ℕ) :
    ((failures g d j).card : ℝ) ≤ (2:ℝ)^j := by
  have hc : (failures g d j).card ≤ 2^j := by
    unfold failures
    dsimp
    exact (Finset.card_filter_le _ _).trans_eq (Finset.card_range _)
  exact_mod_cast hc

theorem failure_decay {g p : ℝ → ℝ} (hp : Slopes g p) {d : ℝ}
    (hd : 0 < d) (hd1 : d ≤ 1) (j : ℕ) :
    ((failures g d j).card : ℝ) ≤ (12544/d) / (2:ℝ)^j := by
  let h := 1 / (2:ℝ)^j
  have hh : 0 < h := by unfold h; positivity
  have h2 : (2:ℝ)^j * h = 1 := by
    unfold h
    field_simp
  rw [div_right_comm, le_div_iff₀' hd]
  by_cases hw : 1/32 < 2*h
  · have hl : (2:ℝ)^j < 64 := by
      apply lt_of_mul_lt_mul_right _ hh.le
      linarith only [h2, hw]
    have hs := failure_size g d j
    have hlt : d * ((failures g d j).card : ℝ) < 64 :=
      lt_of_le_of_lt (mul_le_of_le_one_left (Nat.cast_nonneg _) hd1) (lt_of_le_of_lt hs hl)
    rw [show (12544:ℝ) / 2^j = 12544*h by unfold h; ring]
    linarith only [hw,hlt]
  · let S := failures g d j
    have ht : (S.card:ℝ) * (d/128) ≤ 98 * h := by
      calc
        _ = ∑ _i ∈ S, d/128 := by simp
        _ ≤ ∑ i ∈ S, defect g (center h i) h := by
          apply Finset.sum_le_sum
          intro i hi
          exact ((Finset.mem_filter.mp hi).2.resolve_left hw).le
        _ ≤ ∑ i ∈ Finset.range (2^j), defect g (center h i) h :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
            (fun i _ _ => (defect_bounds hp _ _).1)
        _ ≤ _ := defect_budget hp hh _
    rw [show (12544:ℝ) / 2^j = 12544*h by unfold h; ring]
    change d * (S.card:ℝ) ≤ _
    linarith only [ht]

/-- Uniform summation, with no logarithmic loss.  Split once at 2^j ≈ X. -/
lemma sum_dyadic_tails {X C : ℝ} (hx : 1 ≤ X) (hc : 0 ≤ C) (f : ℕ → ℝ)
    (hn : ∀ j, 0 ≤ f j) (ha : ∀ j, f j ≤ 2^j) (hb : ∀ j, f j ≤ C * X^2 / 2^j)
    (n : ℕ) : (∑ j ∈ Finset.range n, f j) ≤ (2 + 2*C) * X := by
  obtain ⟨k, h1, h2⟩ := exists_nat_pow_near hx (by norm_num : (1:ℝ) < 2)
  let K := k+1
  have hk : (2:ℝ)^K ≤ 2*X := by unfold K; rw [pow_succ]; linarith
  have hfront : (∑ j ∈ Finset.range K, f j) ≤ 2 * X := by
    apply (Finset.sum_le_sum (s := Finset.range K) (fun j _ => ha j)).trans
    linarith only [geom_sum_mul (2:ℝ) K, hk]
  have hsmall : C*X^2 / 2^K ≤ C*X := by
    rw [div_le_iff₀ (by positivity)]
    have hl : 0 ≤ C*X := mul_nonneg hc (by linarith)
    have hz : X ≤ (2:ℝ)^K := h2.le
    linarith only [mul_le_mul_of_nonneg_left hz hl]
  have htail : (∑ j ∈ Finset.range n, f (K+j)) ≤ 2*C*X := by
    calc
      _ ≤ ∑ j ∈ Finset.range n, C * X * (1/2)^j := by
        apply Finset.sum_le_sum
        intro j _
        apply (hb (K+j)).trans
        rw [pow_add, ← div_div, div_eq_mul_one_div (C * X ^ 2 / 2 ^ K), one_div_pow]
        exact mul_le_mul_of_nonneg_right hsmall (by positivity)
      _ ≤ _ := by
        rw [← Finset.mul_sum]
        have ht : (∑ j ∈ Finset.range n, (1/2:ℝ)^j) ≤ 2 := by
          linarith only [geom_sum_mul_neg (1/2:ℝ) n, pow_nonneg (by norm_num : 0 ≤ (1/2:ℝ)) n]
        linarith only [mul_le_mul_of_nonneg_left ht (mul_nonneg hc (by linarith : 0 ≤ X))]
  have hsub : (∑ j ∈ Finset.range n, f j) ≤ ∑ j ∈ Finset.range (K+n), f j :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (by omega)) (fun j _ _ => hn j)
  rw [Finset.sum_range_add] at hsub
  linarith only [hsub,hfront,htail]

/-- At most O(d^(−1/2)) failures on one side, independently of depth. In
a binary tree the number of final intervals is one plus the split count. -/
theorem angular_count {g p : ℝ → ℝ} (hp : Slopes g p) {d : ℝ}
    (hd : 0 < d) (hd1 : d ≤ 1) (n : ℕ) :
    ((∑ j ∈ Finset.range n, (failures g d j).card : ℕ) : ℝ) ≤
      25090 * Real.sqrt (1/d) := by
  have hx : 1 ≤ Real.sqrt (1/d) := by
    apply (Real.le_sqrt (by norm_num) (by positivity)).mpr
    rw [le_div_iff₀ hd]
    linarith
  rw [Nat.cast_sum, show (25090:ℝ) = 2 + 2 * 12544 by norm_num]
  apply sum_dyadic_tails hx (by norm_num) _ (fun _ => Nat.cast_nonneg _) (failure_size g d)
  intro j
  rw [Real.sq_sqrt (by positivity : (0:ℝ) ≤ 1 / d), ← mul_div_assoc, mul_one]
  exact failure_decay hp hd hd1 j

/-- No arbitrarily deep subdivision is needed. -/
theorem angular_stop {g p : ℝ → ℝ} (hp : Slopes g p) {d : ℝ}
    (hd : 0 < d) (hd1 : d ≤ 1) {j : ℕ} (hj : 12544/d < (2:ℝ)^j) :
    failures g d j = ∅ := by
  have h : ((failures g d j).card:ℝ) < 1 :=
    (failure_decay hp hd hd1 j).trans_lt (by
      rw [div_lt_iff₀ (by positivity), one_mul]
      exact hj)
  have h' : (failures g d j).card < 1 := by exact_mod_cast h
  exact Finset.card_eq_zero.mp (by omega)

end
end Finsler.StencilCount
