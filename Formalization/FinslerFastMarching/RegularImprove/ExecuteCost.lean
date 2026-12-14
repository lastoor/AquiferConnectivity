import RegularImprove.ExecuteTheorem
import Regular.Domain

/-! # A fixed asymmetric 3D gauge and physical unit cube for the program -/
noncomputable section
namespace Finsler.Execute.Cube
open Finsler.RegularError Finset

def body : Set E := {x | ∀ j, x j ∈ Set.Ioo 0 1}

theorem body_open : IsOpen body := by
  have h : body = ⋂ j, (EuclideanSpace.proj j : E →L[ℝ] ℝ) ⁻¹' Set.Ioo 0 1 := by
    ext x
    simp [body]
  rw [h]
  exact isOpen_iInter_of_finite fun j => isOpen_Ioo.preimage (EuclideanSpace.proj j).continuous

theorem body_convex : Convex ℝ body := by
  intro x hx y hy a b ha hb hab j
  exact (convex_Ioo (0:ℝ) 1) (hx j) (hy j) ha hb hab

theorem body_nonempty : body.Nonempty :=
  ⟨(WithLp.equiv 2 (Fin 3 → ℝ)).symm (fun _ => 1/2),fun _ => ⟨by norm_num, by norm_num⟩⟩

theorem l1 (x : E) : ‖x‖ ≤ ∑ j, |x j| := by
  rw [EuclideanSpace.norm_eq]
  simp only [Real.norm_eq_abs]
  exact Real.sqrt_le_iff.mpr ⟨sum_nonneg (fun _ _ => abs_nonneg _),
    sum_sq_le_sq_sum_of_nonneg (fun _ _ => abs_nonneg _)⟩

theorem body_bounded : Bornology.IsBounded body := by
  apply (Metric.isBounded_closedBall (x := (0:E)) (r := 3)).subset
  intro x hx
  rw [Metric.mem_closedBall, dist_zero_right]
  apply (l1 x).trans
  calc
    _ ≤ ∑ _ : Fin 3, (1:ℝ) := sum_le_sum fun j _ => by
      rw [abs_of_pos (hx j).1]
      exact (hx j).2.le
    _ = 3 := by simp

def domain := Regular.domain body_nonempty body_open body_convex body_bounded

/-- Use `3 max |v_j| + ∑ max(v_j,−2v_j)`. Upstream and downstream
have different costs. This norm is polyhedral, not strictly convex. -/
def axisCost (t : ℝ) := max t 0 + 2 * max (-t) 0

def height (v : E) := top (fun j => |v j|)

def fare (v : E) := 3 * height v + ∑ j, axisCost (v j)

theorem axis_cost (t : ℝ) : axisCost t = max t (-2*t) := by
  unfold axisCost
  rcases le_total 0 t with h|h
  · rw [max_eq_left h,max_eq_right (neg_nonpos.mpr h),max_eq_left (by linarith : t ≥ -2*t)]
    ring
  · rw [max_eq_right h,max_eq_left (neg_nonneg.mpr h),max_eq_right (by linarith : t ≤ -2*t)]
    ring

theorem height_nn (x : E) : 0 ≤ height x :=
  (abs_nonneg (x 0)).trans (le_sup' (fun j => |x j|) (mem_univ 0))

theorem height_upper (x : E) : height x ≤ ‖x‖ := by
  unfold height top; apply sup'_le
  intro i _
  exact (Real.norm_eq_abs _).symm.le.trans (PiLp.norm_apply_le x i)

theorem fare_lower (x : E) : ‖x‖ ≤ fare x := by
  apply (l1 x).trans
  apply le_add_of_nonneg_of_le (mul_nonneg (by norm_num) (height_nn x))
  apply sum_le_sum
  intro i _
  rw [axis_cost]
  rcases le_total 0 (x i) with h|h
  · rw [abs_of_nonneg h]
    exact le_max_left _ _
  · rw [abs_of_nonpos h]
    exact le_max_of_le_right (by linarith)

theorem fare_upper (x : E) : fare x ≤ 9 * ‖x‖ := by
  have hsum : (∑ j, axisCost (x j)) ≤ ∑ _ : Fin 3, 2 * ‖x‖ := by
    apply sum_le_sum
    intro i _
    have he := abs_le.mp ((Real.norm_eq_abs _).symm.le.trans (PiLp.norm_apply_le x i))
    rw [axis_cost]
    apply max_le <;> linarith [norm_nonneg x]
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
  norm_num at hsum
  unfold fare
  linarith [height_upper x]

theorem fare_hom (t : ℝ) (ht : 0 ≤ t) (v : E) : fare (t • v) = t * fare v := by
  have height_eq : height (t • v) = t * height v := by
    obtain ⟨j,hj,hmax⟩ := exists_mem_eq_sup' (univ_nonempty (α := Axis)) (fun j => |v j|)
    apply le_antisymm
    · unfold height top; apply sup'_le
      intro i hi
      rw [PiLp.smul_apply,smul_eq_mul,abs_mul,abs_of_nonneg ht]
      exact mul_le_mul_of_nonneg_left (le_sup' (fun j => |v j|) hi) ht
    · change t * top (fun j => |v j|) ≤ _
      rw [top,hmax]
      have h := le_sup' (fun j => |(t • v) j|) hj
      change |t * v j| ≤ _ at h
      rwa [abs_mul,abs_of_nonneg ht] at h
  unfold fare
  rw [height_eq,mul_add,mul_left_comm t 3,mul_sum]
  congr 1
  apply sum_congr rfl
  intro i _
  rw [PiLp.smul_apply,smul_eq_mul,axis_cost,axis_cost,mul_max_of_nonneg _ _ ht]
  congr 1
  ring

theorem fare_subadd (v w : E) : fare (v+w) ≤ fare v + fare w := by
  have ha : height (v+w) ≤ height v + height w := by
    unfold height top; apply sup'_le
    intro i hi
    exact (abs_add_le (v i) (w i)).trans
      (add_le_add (le_sup' (fun j => |v j|) hi) (le_sup' (fun j => |w j|) hi))
  have hb : (∑ j, axisCost ((v+w) j)) ≤ ∑ j, (axisCost (v j) + axisCost (w j)) := by
    apply sum_le_sum
    intro j _
    rw [PiLp.add_apply,axis_cost,axis_cost,axis_cost]
    apply max_le
    · exact add_le_add (le_max_left _ _) (le_max_left _ _)
    · rw [mul_add]
      exact add_le_add (le_max_right _ _) (le_max_right _ _)
  rw [sum_add_distrib] at hb
  unfold fare
  linarith only [ha,hb]

def gauge : Gauge domain where
  F _ := fare
  m := 1
  M := 9
  L := 0
  mpos := by norm_num
  Mpos := by norm_num
  Lnn := le_rfl
  lower _ _ v := by simpa using fare_lower v
  upper _ _ := fare_upper
  hom _ _ := fare_hom
  spatial _ _ _ _ _ := by simp

theorem subadd : gauge.Subadditive := fun _ _ => fare_subadd

end Finsler.Execute.Cube
end
