import Geometry.Adaptive
import RegularImprove.StencilRecord

/-!
# An earlier stopping rule for the adaptive fallback

The four-probe criterion is useful on flat parts of a chart but forces an
unnecessarily severe worst-case stopping depth. Add two cheap sufficient
tests: (i) high central cost relative to the cell diameter, and (ii) a
universal diameter cutoff. For a level-N cell a planar half-diagonal is at
most 5/(7N). Every failed parent therefore bounds the physical cost of its
four children, even when a child is very far out on an integer ray.
-/
noncomputable section
namespace Finsler.Regular.Hybrid
open Finsler.Geometry Finsler.Geometry.Cube Finsler.Geometry.Cube.Adaptive
open scoped Classical InnerProductSpace
variable {N j : ℕ} {i : Fin 3} {b : Bool} {F : E → ℝ} {m M : ℝ}

def Pass (F : E → ℝ) (m M : ℝ) (i : Fin 3) (b : Bool) (c : UnitCell N) : Prop :=
  Good F i b c ∨ 9*M/4 ≤ F (center i b c) * N ∨ 3*M/2 ≤ m * N

lemma planar_distance {x y x' y' r : ℝ} (hr : 0 ≤ r)
    (hx : |x-x'| ≤ r) (hy : |y-y'| ≤ r) :
    ‖chart i b x y - chart i b x' y'‖ ≤ 10 * r / 7 := by
  let v := chart i b x y - chart i b x' y'
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity : 0 ≤ 10*r/7)).mp
  change ‖v‖ ^ 2 ≤ _
  rw [PiLp.norm_sq_eq_of_L2]
  have e : (∑ k, ‖v k‖ ^ 2) = (∑ k, ‖v (Equiv.swap 0 i k)‖^2) :=
    (Equiv.sum_comp (Equiv.swap 0 i) (fun k => ‖v k‖ ^ 2)).symm
  rw [e,Fin.sum_univ_three]
  simp only [v,PiLp.sub_apply,chart_apply,Matrix.cons_val_zero,Matrix.cons_val_one,
    Matrix.cons_val_fin_one,Matrix.cons_val_succ,Real.norm_eq_abs,sq_abs]
  have h₁ := (sq_le_sq₀ (abs_nonneg _) hr).mpr hx
  have h₂ := (sq_le_sq₀ (abs_nonneg _) hr).mpr hy
  rw [sq_abs] at h₁ h₂
  norm_num
  change (x-x')^2 + (y-y')^2 ≤ (10*r/7)^2
  nlinarith only [h₁,h₂,sq_nonneg r]

lemma center_distance (hN : 0 < N) {c : UnitCell N} {x y : ℝ} (hc : Contains c x y) :
    ‖chart i b x y - center i b c‖ ≤ 5 * (N:ℝ)⁻¹ / 7 := by
  obtain ⟨u,v,hu,hv,rfl,rfl⟩ := hc
  apply le_trans (planar_distance (by unfold step; positivity)
    (coord_ctr hN _ hu) (coord_ctr hN _ hv))
  unfold step
  exact le_of_eq (by ring)

lemma corner_center (hN : 0 < N) (c : UnitCell N) (u : Bool) (k : Fin 3) :
    ‖point (N := N) (i,b,c.1,c.2,u) k - center i b c‖ ≤ 5 * (N:ℝ)⁻¹ / 7 :=
  center_distance hN ⟨ξ u k,υ u k,(corner_unit u k).1,(corner_unit u k).2,rfl,rfl⟩

theorem pass_margin (G : GaugeBounds F m M) (hN : 0 < N) {c : UnitCell N}
    (hp : Pass F m M i b c) (u : Bool) :
    ChartMargin F (point (N := N) (i,b,c.1,c.2,u)) (m/32) := by
  have hn : 0 < (N:ℝ) := by exact_mod_cast hN
  let z := point (N := N) (i,b,c.1,c.2,u)
  let a := center i b c
  let r := 5 * (N:ℝ)⁻¹ / 7
  have hz : ∀ k, ‖z k - a‖ ≤ r := corner_center hN c u
  have hm := G.positive
  have hM := G.upper_pos
  intro q hq k
  have hq' : ‖bary z q - a‖ ≤ r := bary_near hq hz
  have hd : ‖(2:ℝ) • bary z q - z k - bary z q‖ ≤ r + r := by
    rw [show (2:ℝ) • bary z q - z k - bary z q = bary z q - z k by module]
    exact (norm_sub_le_norm_sub_add_norm_sub _ a _).trans
      (add_le_add hq' (by rw [norm_sub_rev]; exact hz k))
  have hshift := (G.shift ((2:ℝ) • bary z q - z k) (bary z q)).trans
    (add_le_add le_rfl (mul_le_mul_of_nonneg_left hd hM.le))
  change m/32 ≤ 2 * F (bary z q) - F ((2:ℝ) • bary z q - z k)
  rcases hp with h | h | h
  · have hc : m/4 ≤ 2 * F (bary z q) - F ((2:ℝ) • bary z q - z k) :=
      good_margin G hN h u q hq k
    linarith only [hc,hm]
  · have hcenter : m ≤ F a := ctr_lo G _ _ _ _
    have hh : 9*M/4 * (N:ℝ)⁻¹ ≤ F a := (div_le_iff₀ hn).mpr h
    have hlow := (G.shift a (bary z q)).trans
      (add_le_add le_rfl (mul_le_mul_of_nonneg_left
        (show ‖a - bary z q‖ ≤ r by rw [norm_sub_rev]; exact hq') hM.le))
    unfold r at hshift hlow
    linarith only [hh,hcenter,hlow,hshift,hm]
  · have hh : 3*M/2 * (N:ℝ)⁻¹ ≤ m := (div_le_iff₀ hn).mpr h
    have hl : m ≤ F (bary z q) := by
      have hnz : 1 ≤ ‖bary z q‖ :=
        chart_no_cancel (normal_unit i b) (point_normal (N := N) (i,b,c.1,c.2,u)) hq
      exact le_trans (le_mul_of_one_le_right hm.le hnz) (G.lo _)
    unfold r at hshift
    linarith only [hh,hl,hshift,hm]

lemma child_coord (l : Fin (2*2^j)) (r : Digit) {u : ℝ} (hu : 0 ≤ u ∧ u ≤ 1) :
    ∃ v : ℝ, (0 ≤ v ∧ v ≤ 1) ∧ coord l v = coord (down l r) u := by
  refine ⟨(r.val+u)/2, ⟨by have := hu.1; positivity,?_⟩,?_⟩
  · have hr : (r.val:ℝ) ≤ 1 := by exact_mod_cast (show r.val ≤ 1 by omega)
    linarith only [hr,hu.2]
  · simp only [coord,down,pow_succ]
    push_cast
    ring

lemma child_center (c : UnitCell (2^j)) (r : Digit × Digit) (u : Bool) (k : Fin 3) :
    ‖point (recFace i b ⟨j+1,subcell c r⟩ u).2 k - center i b c‖ ≤ 5 * ((2:ℝ)^j)⁻¹ / 7 := by
  obtain ⟨s,hs,es⟩ := child_coord c.1 r.1 (corner_unit u k).1
  obtain ⟨t,ht,et⟩ := child_coord c.2 r.2 (corner_unit u k).2
  have h := center_distance (i := i) (b := b) (by positivity : 0 < (2:ℕ)^j)
    (c := c) (show Contains c (coord (down c.1 r.1) (ξ u k)) (coord (down c.2 r.2) (υ u k)) from
      ⟨s,t,hs,ht,es,et⟩)
  push_cast at h
  exact h

theorem child_cost (G : GaugeBounds F m M) {c : UnitCell (2^j)}
    (hf : ¬Pass F m M i b c) (r : Digit × Digit) (u : Bool) (k : Fin 3) :
    F (vertex (recFace i b ⟨j+1,subcell c r⟩ u) k) ≤ 6 * M := by
  let f := recFace i b ⟨j+1,subcell c r⟩ u
  have hbad : F (center i b c) * (2:ℝ)^j < 9*M/4 := by
    have hbad : F (center i b c) * ((2^j:ℕ):ℝ) < 9*M/4 :=
      lt_of_not_ge (fun h => hf (Or.inr (Or.inl h)))
    push_cast at hbad
    exact hbad
  have hM := G.upper_pos
  have hs : repScale f k ≤ (2:ℝ)^(j+1) := by
    have hs := (scale_bounds (by positivity : 0 < (2:ℕ)^(j+1)) f.2 k).2
    push_cast at hs
    exact hs
  have hp : 0 ≤ F (point f.2 k) :=
    (mul_nonneg G.positive.le (norm_nonneg _)).trans (G.lo _)
  have hnear : F (point f.2 k) ≤ F (center i b c) + M * (5 * ((2:ℝ)^j)⁻¹ / 7) :=
    (G.shift _ _).trans (add_le_add le_rfl
      (mul_le_mul_of_nonneg_left (child_center c r u k) hM.le))
  change F (repScale f k • point f.2 k) ≤ _
  rw [G.hom _ (zero_le_one.trans (repScale_ge f k))]
  apply (mul_le_mul hs hnear hp (by positivity)).trans
  rw [show (2:ℝ)^(j+1) * (F (center i b c) + M * (5 * ((2:ℝ)^j)⁻¹ / 7)) =
      2 * (F (center i b c) * (2:ℝ)^j) + 10*M/7 by
      rw [pow_succ]; field_simp; ring]
  linarith only [hbad,hM]

end Finsler.Regular.Hybrid
end
