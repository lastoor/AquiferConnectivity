import Regular.Triangles
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Rat.Cast.Order

/-!
# Seven exact candidates for a continuous triangular update

On a signed axis face the positively homogeneous cost
`F(v) = b * ‖v‖∞ + ∑ c_j(sign v_j) |v_j|` gives the objective
`b * max p + ∑ p_j (c_j + d_j)`, after absorbing the spacing in b, c.
The coefficients may be asymmetric and site-dependent. The max term is
what makes a true face-interior update useful. There is no angular or
barycentric quantization in replacing the infimum by these seven tests.
-/
namespace Finsler.Execute
open Finset Finsler.Geometry
abbrev Axis := Fin 3
abbrev Mask := Finset Axis

/-- No use of non-executable Finset.toList. -/
def masks : List Mask :=
  [{0}, {1}, {2}, {0,1}, {0,2}, {1,2}, {0,1,2}]

theorem masks_complete (s : Mask) : s ∈ masks ↔ s.Nonempty := by
  have h : masks.toFinset = (Finset.univ : Finset Axis).powerset.erase ∅ := by decide
  rw [← List.mem_toFinset, h, mem_erase, mem_powerset]
  simp [Finset.nonempty_iff_ne_empty]

theorem mask_count : masks.length = 7 := rfl

noncomputable section
def cost (b : ℝ) (x : Axis → ℝ) (s : Mask) :=
  (b + ∑ j ∈ s, x j) / (s.card : ℝ)

def top (p : Axis → ℝ) := Finset.univ.sup' Finset.univ_nonempty p

def objective (b : ℝ) (x p : Axis → ℝ) :=
  b * top p + ∑ j, p j * x j

def spread (s : Mask) (j : Axis) : ℝ := if j ∈ s then (s.card : ℝ)⁻¹ else 0

theorem spread_simplex {s : Mask} (hs : s.Nonempty) : Simplex (spread s) := by
  have hc : (s.card:ℝ) ≠ 0 := by exact_mod_cast (card_pos.mpr hs).ne'
  refine ⟨fun i => ?_, ?_⟩
  · unfold spread
    split <;> positivity
  · simp only [spread]
    rw [sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul, mul_inv_cancel₀ hc]

theorem spread_pos {s : Mask} {j : Axis} (hj : j ∈ s) : 0 < spread s j := by
  have hc := card_pos.mpr ⟨j,hj⟩
  rw [spread, if_pos hj]
  positivity

theorem spread_top {s : Mask} (hs : s.Nonempty) : top (spread s) = (s.card:ℝ)⁻¹ := by
  apply le_antisymm
  · apply sup'_le
    intro i _
    rw [spread]
    split <;> first | exact le_rfl | positivity
  · obtain ⟨i,hi⟩ := hs
    exact le_trans (by simp [spread, hi]) (le_sup' (spread s) (mem_univ i))

theorem spread_exact {s : Mask} (hs : s.Nonempty) (b : ℝ) (x : Axis → ℝ) :
    objective b x (spread s) = cost b x s := by
  rw [objective, spread_top hs, cost, div_eq_mul_inv, add_mul, mul_comm (∑ j ∈ s, x j), mul_sum]
  congr 1
  simp only [spread, ite_mul, zero_mul]
  rw [sum_ite_mem, univ_inter]

/-- Deficit lemma. This inequality quantifies over *all real* simplex
weights; the hypotheses check only seven supports. Setting p to zero
outside a ready subface yields the same result on any accepted subface. -/
theorem face_bound {t b : ℝ} (hb : 0 ≤ b) (x p : Axis → ℝ) (hp : Simplex p)
    (h : ∀ s : Mask, s.Nonempty → (∀ i ∈ s, 0 < p i) → t ≤ cost b x s) :
    t ≤ objective b x p := by
  let s : Mask := univ.filter (fun j => 0 < p j ∧ x j < t)
  have cap : (∑ j ∈ s, (t - x j)) ≤ b := by
    by_cases hs : s.Nonempty
    · have hc : 0 < (s.card:ℝ) := by exact_mod_cast card_pos.mpr hs
      have h1 := (le_div_iff₀ hc).mp (h s hs (fun j hj => (mem_filter.mp hj).2.1))
      rw [sum_sub_distrib, sum_const, nsmul_eq_mul]
      linarith
    · simpa [not_nonempty_iff_eq_empty.mp hs] using hb
  have ht : 0 ≤ top p := (hp.1 0).trans (le_sup' p (mem_univ 0))
  have bound : (∑ j, p j * (t - x j)) ≤ b * top p := by
    calc
      _ ≤ ∑ j, if j ∈ s then (t - x j) * top p else 0 := by
        apply sum_le_sum
        intro j _
        split
        next hj =>
          rw [mul_comm]
          apply mul_le_mul_of_nonneg_left (le_sup' p (mem_univ j))
          exact sub_nonneg.mpr (mem_filter.mp hj).2.2.le
        next hj =>
          by_cases hpos : 0 < p j
          · exact mul_nonpos_of_nonneg_of_nonpos hpos.le (sub_nonpos.mpr
              (le_of_not_gt fun hlt => hj (mem_filter.mpr ⟨mem_univ _,hpos,hlt⟩)))
          · rw [le_antisymm (le_of_not_gt hpos) (hp.1 j), zero_mul]
      _ = (∑ j ∈ s, (t - x j)) * top p := by rw [sum_ite_mem, univ_inter, sum_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_right cap ht
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, hp.2, one_mul] at bound
  exact sub_le_iff_le_add.mp bound

/-- A complete dual certificate for the continuous optimum on an
arbitrary subface, including its attainment. -/
theorem face_exact {t b : ℝ} (hb : 0 ≤ b) (x : Axis → ℝ) (ready : Axis → Prop)
    (attained : ∃ s : Mask, s.Nonempty ∧ (∀ i ∈ s, ready i) ∧ cost b x s = t)
    (minimal : ∀ s : Mask, s.Nonempty → (∀ i ∈ s, ready i) → t ≤ cost b x s) :
    IsLeast {r : ℝ | ∃ p, Simplex p ∧ (∀ i, 0 < p i → ready i) ∧ objective b x p = r} t := by
  constructor
  · obtain ⟨s,hs,hr,hh⟩ := attained
    refine ⟨spread s, spread_simplex hs, ?_, (spread_exact hs b x).trans hh⟩
    intro i hi
    apply hr
    by_contra h
    simp [spread,h] at hi
  · rintro _ ⟨p,hp,hr,rfl⟩
    exact face_bound hb x p hp (fun s hs hu => minimal s hs fun i hi => hr i (hu i hi))

/-- Every active neighbor of *every minimizing support* is causal. -/
theorem support_bound {b : ℝ} (hb : 0 ≤ b) (x : Axis → ℝ) {s : Mask} (hs : s.Nonempty)
    (minimal : ∀ t : Mask, t.Nonempty → t ⊆ s → cost b x s ≤ cost b x t)
    {j : Axis} (hj : j ∈ s) : x j ≤ cost b x s := by
  have hc : (s.card:ℝ) ≠ 0 := by exact_mod_cast (card_pos.mpr hs).ne'
  have eq : cost b x s * s.card = b + ∑ k ∈ s, x k := div_mul_cancel₀ _ hc
  have del : cost b x s * ((s.erase j).card:ℝ) ≤ b + ∑ k ∈ s.erase j, x k := by
    by_cases h : (s.erase j).Nonempty
    · apply (le_div_iff₀ (by exact_mod_cast card_pos.mpr h : (0:ℝ) < (s.erase j).card)).mp
      exact minimal _ h (erase_subset _ _)
    · simpa [not_nonempty_iff_eq_empty.mp h] using hb
  have hc' : ((s.erase j).card:ℝ) + 1 = s.card := by exact_mod_cast card_erase_add_one hj
  rw [← hc', mul_add, mul_one, ← add_sum_erase _ x hj] at eq
  linarith

end
end Finsler.Execute
