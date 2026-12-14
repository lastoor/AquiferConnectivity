import RegularImprove.ExecuteRandersGrid
import Mathlib.Data.Nat.Sqrt
import Mathlib.Data.Rat.Floor

/-!
# Produce a certified enclosure from a proposed rational primal weight

Even if the optimizer supplies no dual information, exact integer square
root and rational arithmetic suffice to construct a valid witness.
The scale controls rounding of the Euclidean length, not the total width:
a poor proposed optimizer can and should lead to a wide interval.
-/
namespace Finsler.Execute.Randers
open Finset

def gridRoot (q : ℚ) (k : ℕ) : ℕ := Nat.sqrt ⌊q * ((k:ℚ)+1)^2⌋₊

def radius (q : ℚ) (k : ℕ) : ℚ :=
  let r := (gridRoot q k:ℚ) / ((k:ℚ)+1)
  if 0 < r ∧ r^2 = q then r else (↑(gridRoot q k) + 1) / ((k:ℚ)+1)

theorem radius_pos (q : ℚ) (k : ℕ) : 0 < radius q k := by
  simp only [radius]
  split
  · exact ‹_ ∧ _›.1
  · positivity

theorem radius_sq (q : ℚ) (k : ℕ) : q ≤ (radius q k)^2 := by
  simp only [radius]
  split
  · rename_i h
    exact h.2.symm.le
  · rw [div_pow,le_div_iff₀ (by positivity)]
    apply (Nat.lt_floor_add_one _).le.trans
    have h := Nat.lt_succ_sqrt' ⌊q * ((k:ℚ)+1)^2⌋₊
    unfold gridRoot
    exact_mod_cast (show ⌊q * ((k:ℚ)+1)^2⌋₊ + 1 ≤ _ from h)

/-- The length enclosure has additive width at most 1/(k+1).
This says nothing by itself about the optimizer's suboptimality. -/
theorem radius_width {q : ℚ} (h : 0 ≤ q) (k : ℕ) :
    (radius q k : ℝ) ≤ Real.sqrt (q:ℝ) + 1 / ((k:ℝ)+1) := by
  have he : ((gridRoot q k:ℚ)/((k:ℚ)+1))^2 ≤ q := by
    rw [div_pow,div_le_iff₀ (by positivity)]
    have h' : (↑(gridRoot q k):ℚ)^2 ≤ (↑⌊q * ((k:ℚ)+1)^2⌋₊:ℚ) := by
      unfold gridRoot
      exact_mod_cast Nat.sqrt_le' _
    exact h'.trans (Nat.floor_le (by positivity))
  have hlow : (gridRoot q k:ℝ) / ((k:ℝ)+1) ≤ Real.sqrt (q:ℝ) := by
    apply Real.le_sqrt_of_sq_le
    have hq := Rat.cast_le (K := ℝ) |>.mpr he
    push_cast at hq
    exact hq
  simp only [radius]
  split
  · push_cast
    exact hlow.trans (le_add_of_nonneg_right (by positivity))
  · push_cast
    rw [add_div]
    exact add_le_add hlow le_rfl

def against (F : Face) (u : Triple) (j : Axis) := dot u (F.y j) + F.d j

def make (F : Face) (p : Triple) (k : ℕ) : Witness :=
  let y := mix F p
  let r := radius (dot y y) k
  let u := fun j => y j / r
  ⟨p,u,r,univ.inf' univ_nonempty (against F u),r + dot p F.d⟩

theorem dual_norm (y : Triple) (k : ℕ) :
    let r := radius (dot y y) k
    dot (fun j => y j / r) (fun j => y j / r) ≤ 1 := by
  let r := radius (dot y y) k
  have h : 0 < r := radius_pos _ _
  have he : dot (fun j => y j / r) (fun j => y j / r) = dot y y / r^2 := by
    unfold dot
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro j _
    rw [div_mul_div_comm,sq]
  change dot (fun j => y j / r) (fun j => y j / r) ≤ 1
  rw [he,div_le_iff₀ (sq_pos_of_pos h),one_mul]
  exact radius_sq _ _

theorem make_checked (F : Face) {p : Triple} (hp : ∀ j, 0 ≤ p j)
    (hs : ∑ j, p j = 1) (k : ℕ) : check F (make F p k) = true := by
  apply decide_eq_true
  exact ⟨hp,hs,dual_norm (mix F p) k,
    fun j => inf'_le (against F _) (mem_univ j),
    (radius_pos _ _).le,radius_sq _ _,le_rfl⟩

/-- A real irrational optimum: F on this face is the l² norm of p,
whose minimum is 1/√3. The interval is generated without real arithmetic. -/
def unit : Face where
  y := ![![1,0,0],![0,1,0],![0,0,1]]
  d := 0

def irrational (k : ℕ) : Witness := make unit (fun _ => 1/3) k

theorem irrational_checked (k : ℕ) : check unit (irrational k) = true :=
  make_checked unit (p := fun _ => 1/3) (by intro; norm_num)
    (by norm_num [Fin.sum_univ_three]) k

end Finsler.Execute.Randers
