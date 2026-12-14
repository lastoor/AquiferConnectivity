import RegularImprove.SoftMinLog

/-!
# Face estimates for a Randers gauge in three dimensions

The metric is Euclidean after a linear change of variables and subtraction
of a single drift form at the current point. We do not differentiate the
minimum of branches and do not require uniqueness of an active branch.
-/
namespace Finsler.SoftMin
open Finsler.RegularError
open scoped InnerProductSpace
noncomputable section

def axis (y : E) : E := ‖y‖⁻¹ • y

theorem norm_axis {y : E} (hy : y ≠ 0) : ‖axis y‖ = 1 := by
  have hp := norm_pos_iff.mpr hy
  rw [axis,norm_smul,Real.norm_of_nonneg (inv_pos.mpr hp).le,inv_mul_cancel₀ hp.ne']

theorem inner_axis {y : E} (hy : y ≠ 0) : ⟪axis y, y⟫_ℝ = ‖y‖ := by
  rw [axis,real_inner_smul_left,real_inner_self_eq_norm_sq,sq,
      ← mul_assoc, inv_mul_cancel₀ (norm_pos_iff.mpr hy).ne', one_mul]

theorem recover {y : E} (hy : y ≠ 0) : ⟪axis y, y⟫_ℝ • axis y = y := by
  rw [inner_axis hy, axis, smul_smul, mul_inv_cancel₀ (norm_pos_iff.mpr hy).ne', one_smul]

variable {D : Domain} {I A B : Type*}
variable {G : Grid D I A} {Q : Gauge D} {ℓ : I → B → ℝ} {σ ρ : ℝ} {i : I}

/-- Local differential data. The two-sided remainder is imposed on
individual branches, not on a value function or a Bellman residual. -/
structure Chart (G : Grid D I A) (Q : Gauge D) (ℓ : I → B → ℝ) (σ ρ : ℝ) (i : I) where
  T : E ≃ₗ[ℝ] E
  drift : E
  u : B → E
  t : A → Fin 3 → ℝ
  metric : ∀ w, Q.F (G.pos i) w = ‖T w‖ - ⟪drift,w⟫_ℝ
  unit : ∀ d, ‖u d‖ = 1
  aperture : ∀ a, G.admissible i a → ∀ j,
    Aperture σ (axis (T (G.w i a))) (T (G.z i a j))
  expansion : ∀ a, G.admissible i a → ∀ j d,
    |ℓ i d - ℓ (G.next i a j) d -
      (⟪u d, T (G.z i a j)⟫_ℝ - ⟪drift, G.z i a j⟫_ℝ)| ≤ t a j
  budget : ∀ a, G.admissible i a →
    (∑ j, G.p i a j * t a j) ≤ ρ * Q.F (G.pos i) (G.w i a)

theorem mean_dot (G : Grid D I A) (i : I) (a : A) (T : E ≃ₗ[ℝ] E) (v : E) :
    (∑ j, G.p i a j * ⟪v,T (G.z i a j)⟫_ℝ) = ⟪v,T (G.w i a)⟫_ℝ := by
  simp only [Grid.w,map_sum,map_smul,inner_sum,real_inner_smul_right]

theorem centered (G : Grid D I A) {i : I} {a : A} (hi : G.active i)
    (ha : G.admissible i a) (T : E ≃ₗ[ℝ] E) (m : E) :
    let v := axis (T (G.w i a))
    (∑ j, G.p i a j * ⟪m,T (G.z i a j) - ⟪v,T (G.z i a j)⟫_ℝ • v⟫_ℝ) = 0 := by
  let v := axis (T (G.w i a))
  have hne : T (G.w i a) ≠ 0 := (map_ne_zero_iff T T.injective).mpr (G.nonzero i hi a ha)
  have eq : ⟪m,T (G.w i a)⟫_ℝ = ⟪v,T (G.w i a)⟫_ℝ * ⟪m,v⟫_ℝ := by
    rw [← real_inner_smul_right, show ⟪v,T (G.w i a)⟫_ℝ • v = T (G.w i a) from recover hne]
  dsimp only
  simp only [inner_sub_right, real_inner_smul_right, mul_sub, ← mul_assoc,
    Finset.sum_sub_distrib, ← Finset.sum_mul, mean_dot, eq, sub_self]
  exact sub_self _

namespace Chart

variable (C : Chart G Q ℓ σ ρ i)
include C

/-- For an arbitrary action the transverse correction has zero mean. -/
theorem sub [Fintype B] [Nonempty B] (hσ : 0 < σ) (hi : G.active i)
    (a : A) (ha : G.admissible i a) :
    soft σ (ℓ i) ≤ (1+ρ) * Q.F (G.pos i) (G.w i a) +
      G.avg i a (fun k => soft σ (ℓ k)) := by
  let v := axis (C.T (G.w i a))
  let m := blend σ (ℓ i) C.u
  have hne : C.T (G.w i a) ≠ 0 :=
    (map_ne_zero_iff C.T C.T.injective).mpr (G.nonzero i hi a ha)
  have step (j : Fin 3) :
      soft σ (ℓ i) - soft σ (ℓ (G.next i a j)) ≤
        ⟪v,C.T (G.z i a j)⟫_ℝ - ⟪C.drift,G.z i a j⟫_ℝ + C.t a j +
          ⟪m,C.T (G.z i a j) - ⟪v,C.T (G.z i a j)⟫_ℝ • v⟫_ℝ := by
    apply soft_step hσ C.unit (norm_axis hne) (C.aperture a ha j)
    intro d
    linarith only [(abs_le.mp (C.expansion a ha j d)).2]
  have hs := G.weighted_le hi ha step
  simp only [mul_add, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    G.weighted_const hi ha, mean_dot, ← G.dot_w, centered G hi ha C.T m, add_zero,
    show ⟪v, C.T (G.w i a)⟫_ℝ = ‖C.T (G.w i a)‖ from inner_axis hne,
    ← C.metric] at hs
  unfold Grid.avg
  linarith only [hs, C.budget a ha, centered G hi ha C.T m]

/-- Surjectivity of the linear change and directional coverage give an
action in contact with any selected branch, not necessarily a vertex. -/
theorem sup (hi : G.active i) (d : B) :
    ∃ a, G.admissible i a ∧
      (1-ρ) * Q.F (G.pos i) (G.w i a) + G.avg i a (fun k => ℓ k d) ≤ ℓ i d := by
  have hpos : 0 < ‖C.T.symm (C.u d)‖ := by
    apply norm_pos_iff.mpr
    apply (map_ne_zero_iff C.T.symm C.T.symm.injective).mpr
    exact norm_pos_iff.mp (by rw [C.unit]; exact zero_lt_one)
  obtain ⟨a,ha,t,ht,hw⟩ := G.along hi hpos
  have eq : ⟪C.u d, C.T (G.w i a)⟫_ℝ = ‖C.T (G.w i a)‖ := by
    rw [hw, map_smul, C.T.apply_symm_apply, norm_smul, Real.norm_of_nonneg ht.le,
      real_inner_smul_right, real_inner_self_eq_norm_sq, C.unit]
    ring
  refine ⟨a,ha,?_⟩
  have step (j : Fin 3) :
      ⟪C.u d,C.T (G.z i a j)⟫_ℝ - ⟪C.drift,G.z i a j⟫_ℝ - C.t a j ≤
        ℓ i d - ℓ (G.next i a j) d := by
    linarith only [(abs_le.mp (C.expansion a ha j d)).1]
  have hs := G.weighted_le hi ha step
  simp only [mul_sub, Finset.sum_sub_distrib, G.weighted_const hi ha,
    mean_dot, ← G.dot_w, eq, ← C.metric] at hs
  unfold Grid.avg
  linarith only [hs, C.budget a ha]

end Chart
end
end Finsler.SoftMin
