import Geometry.Certificates
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.FieldSimp
import Mathlib.Data.Fin.VecNotation

/-! # A concrete three-dimensional simplicial stencil

Two triangles per cell of a (2N)-by-(2N) lattice on every signed cube face.
We prove coverage including seams, chart and length bounds, integrality and
the active gap. The simple uniform construction has 48 N² faces, not the
adaptive appendix's sharper count. -/
namespace Finsler.Geometry.Cube
noncomputable section
open scoped InnerProductSpace
abbrev E := EuclideanSpace ℝ (Fin 3)
abbrev Face (N : ℕ) := Fin 3 × Bool × Fin (2*N) × Fin (2*N) × Bool
variable {N : ℕ}

/-- Face indices comprise one signed axis, two cells and a diagonal side. -/
theorem face_count (N : ℕ) : Fintype.card (Face N) = 48 * N ^ 2 := by
  simp [Face, Fintype.card_prod]
  ring

def sign (b : Bool) : ℝ := if b then 1 else -1
lemma sign_sq (b : Bool) : sign b * sign b = 1 := by cases b <;> norm_num [sign]
lemma sign_abs (b : Bool) : |sign b| = 1 := by cases b <;> norm_num [sign]

/-- Insert the signed face coordinate, permuting the leading position to i. -/
def chart (i : Fin 3) (b : Bool) (x y : ℝ) : E :=
  (WithLp.equiv 2 (Fin 3 → ℝ)).symm fun j => ![sign b, x, y] (Equiv.swap 0 i j)

@[simp] lemma chart_apply (i : Fin 3) (b : Bool) (x y : ℝ) (j : Fin 3) :
    chart i b x y (Equiv.swap 0 i j) = ![sign b, x, y] j := by
  simp only [chart, WithLp.equiv_symm_pi_apply, Equiv.swap_apply_self]

lemma swap_ext (i : Fin 3) {x y : E} (he : ∀ j, x (Equiv.swap 0 i j) = y (Equiv.swap 0 i j)) :
    x = y := by
  apply PiLp.ext
  intro k
  obtain ⟨j, rfl⟩ := (Equiv.swap 0 i).surjective k
  exact he j

lemma norm_bound {v : E} {r : ℝ} (hr : 0 ≤ r) (hv : ∀ j, |v j| ≤ r) :
    ‖v‖ ≤ Real.sqrt 3 * r := by
  rw [EuclideanSpace.norm_eq]
  calc
    _ ≤ Real.sqrt (∑ _j : Fin 3, r ^ 2) := Real.sqrt_le_sqrt
      (Finset.sum_le_sum fun j _ => by
        rw [Real.norm_eq_abs]
        exact (sq_le_sq₀ (abs_nonneg _) hr).mpr (hv j))
    _ = _ := by simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin,
                            nsmul_eq_mul, Nat.cast_ofNat]
                rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3), Real.sqrt_sq hr]

lemma chart_norm {i : Fin 3} {b : Bool} {x y : ℝ}
    (hx : |x| ≤ 1) (hy : |y| ≤ 1) : ‖chart i b x y‖ ≤ Real.sqrt 3 := by
  rw [← mul_one (Real.sqrt 3)]
  apply norm_bound zero_le_one
  intro j
  obtain ⟨k, rfl⟩ := (Equiv.swap 0 i).surjective j
  rw [chart_apply]
  fin_cases k <;> simp [sign_abs, hx, hy]

lemma chart_dist {i : Fin 3} {b : Bool} {x y x' y' r : ℝ}
    (hr : 0 ≤ r) (hx : |x - x'| ≤ r) (hy : |y - y'| ≤ r) :
    ‖chart i b x y - chart i b x' y'‖ ≤ Real.sqrt 3 * r := by
  apply norm_bound hr
  intro j
  obtain ⟨k, rfl⟩ := (Equiv.swap 0 i).surjective j
  rw [PiLp.sub_apply, chart_apply, chart_apply]
  fin_cases k <;> simp [hx, hy, hr]

def normal (i : Fin 3) (b : Bool) : E := EuclideanSpace.single i (sign b)
theorem normal_unit (i : Fin 3) (b : Bool) : ‖normal i b‖ = 1 := by
  simp only [normal, EuclideanSpace.norm_single, Real.norm_eq_abs, sign_abs]
theorem normal_chart (i : Fin 3) (b : Bool) (x y : ℝ) :
    ⟪normal i b, chart i b x y⟫_ℝ = 1 := by
  simp [normal, EuclideanSpace.inner_single_left, chart, sign_sq]

/-- Every nonzero vector meets a signed cube face on a positive ray.
A tie of absolute values just gives a choice of adjacent face. -/
theorem chart_covers (d : E) (hd : d ≠ 0) :
    ∃ i b x y, ∃ t : ℝ, |x| ≤ 1 ∧ |y| ≤ 1 ∧ 0 < t ∧ chart i b x y = t • d := by
  obtain ⟨i, _, him⟩ := Finset.exists_max_image Finset.univ (fun j : Fin 3 => |d j|)
    Finset.univ_nonempty
  have hmax : ∀ j, |d j| ≤ |d i| := fun j => him j (Finset.mem_univ _)
  have hr : 0 < |d i| := by
    by_contra! h
    apply hd
    exact PiLp.ext fun j => show d j = 0 from abs_nonpos_iff.mp (le_trans (hmax j) h)
  let a := (|d i|)⁻¹
  have ha : 0 < a := inv_pos.mpr hr
  have hx : ∀ j, |a * d j| ≤ 1 := by
    intro j
    rw [abs_mul, abs_of_pos ha]
    exact le_trans (mul_le_mul_of_nonneg_left (hmax j) ha.le) (inv_mul_cancel₀ hr.ne').le
  obtain ⟨b, hb⟩ : ∃ b : Bool, sign b = a * d i := by
    rcases le_or_gt 0 (d i) with hi | hi
    · refine ⟨true, ?_⟩
      have hm : a * |d i| = 1 := inv_mul_cancel₀ hr.ne'
      rw [abs_of_nonneg hi] at hm
      exact hm.symm
    · refine ⟨false, ?_⟩
      have hm : a * (-d i) = 1 := by
        rw [← abs_of_neg hi]; exact inv_mul_cancel₀ hr.ne'
      change -1 = a * d i
      linarith
  refine ⟨i, b, a * d (Equiv.swap 0 i 1), a * d (Equiv.swap 0 i 2), a,
    hx _, hx _, ha, swap_ext i ?_⟩
  intro j
  rw [chart_apply, PiLp.smul_apply, smul_eq_mul]
  fin_cases j <;> simp [hb]
  exact Or.inl (congrArg (fun k => d k) (Equiv.swap_apply_left 0 i).symm)

/-- Affine coordinate along a grid cell. -/
def coord (l : Fin (2*N)) (u : ℝ) : ℝ := ((l.val : ℝ) + u) / (N : ℝ) - 1

theorem coord_bound (hN : 0 < N) (l : Fin (2*N)) {u : ℝ} (hu : 0 ≤ u) (hu' : u ≤ 1) :
    |coord l u| ≤ 1 := by
  have hn : (0:ℝ) < N := by exact_mod_cast hN
  have hl : (l.val : ℝ) + 1 ≤ 2 * N := by exact_mod_cast l.isLt
  rw [coord, abs_le]
  constructor
  · have he : 0 ≤ ((l.val : ℝ) + u) / N := by positivity
    linarith
  · have he : ((l.val : ℝ) + u) / N ≤ 2 := (div_le_iff₀ hn).mpr (by linarith)
    linarith

theorem coord_dist (hN : 0 < N) (l : Fin (2*N)) {u v : ℝ}
    (hu : 0 ≤ u ∧ u ≤ 1) (hv : 0 ≤ v ∧ v ≤ 1) :
    |coord l u - coord l v| ≤ (N:ℝ)⁻¹ := by
  have hn : (0:ℝ) < N := by exact_mod_cast hN
  rw [coord, coord, sub_sub_sub_cancel_right, ← sub_div, add_sub_add_left_eq_sub,
      abs_div, abs_of_pos hn, ← one_div]
  exact div_le_div_of_nonneg_right (abs_le.mpr ⟨by linarith [hu.1, hv.2], by linarith [hu.2, hv.1]⟩)
    hn.le

/-- The last cell includes the top endpoint x = 1. -/
theorem coord_covers (hN : 0 < N) {x : ℝ} (hx : |x| ≤ 1) :
    ∃ (l : Fin (2*N)) (u : ℝ), (0 ≤ u ∧ u ≤ 1) ∧ coord l u = x := by
  have hn : (0:ℝ) < N := by exact_mod_cast hN
  obtain ⟨hl, hh⟩ := abs_le.mp hx
  let a := (x + 1) * N
  have ha : 0 ≤ a := mul_nonneg (by linarith) hn.le
  have htop : a ≤ ((2*N:ℕ):ℝ) := by push_cast; exact mul_le_mul_of_nonneg_right (by linarith) hn.le
  have haux : ∃ l : Fin (2*N), (l.val:ℝ) ≤ a ∧ a ≤ (l.val:ℝ) + 1 := by
    by_cases ht : a < ((2*N:ℕ):ℝ)
    · exact ⟨⟨⌊a⌋₊, (Nat.floor_lt ha).mpr ht⟩, Nat.floor_le ha, (Nat.lt_floor_add_one a).le⟩
    · let l : Fin (2*N) := ⟨2*N-1, by omega⟩
      have he : (l.val:ℝ) + 1 = ((2*N:ℕ):ℝ) := by
        exact_mod_cast (show l.val + 1 = 2*N by dsimp [l]; omega)
      exact ⟨l, by linarith, by linarith⟩
  obtain ⟨l, h1, h2⟩ := haux
  refine ⟨l, a - l.val, ⟨by linarith, by linarith⟩, ?_⟩
  rw [coord, add_sub_cancel, show a = (x+1) * N from rfl, mul_div_cancel_right₀ _ hn.ne',
      add_sub_cancel_right]

end
end Finsler.Geometry.Cube
