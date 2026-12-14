import ConicImprove.StaticMoments
import ConicImprove.StaticReflection
import ConicImprove.StaticLog
import RegularImprove.AccuracyMesh

/-!
# One-sided barriers directly against the uncompleted control problem

The only discrete input is an exact solution on the specified grid.
The next file supplies that solution and the face estimates, including
for the anisotropy-adaptive algorithm.
-/

namespace Finsler.Completion.Ellipsoid.Shape
open scoped InnerProductSpace
open Finsler.Regular Finsler.RegularError Finsler.Accuracy
noncomputable section

variable (D : Shape) {I J : Type*}

/-- The completed gauge still controls the reference length. -/
theorem dominates (x v : E) : ‖D.A v‖ ≤ D.Q.F x v := by
  apply le_csInf (fill_absorbent (D.field.K x) zero_lt_one).gauge_set_nonempty
  rintro t ⟨ht,hm⟩
  obtain ⟨u,hu,rfl⟩ := Set.mem_smul_set.mp hm
  rw [map_smul,norm_smul,Real.norm_of_nonneg ht.le]
  exact mul_le_of_le_one_right ht.le (D.filled_speed x u hu)

/-- In the outward direction the lower bound is attained. -/
theorem outward_cost {x q : E} (hq : ‖q‖ = 1) (hr : D.A x = ‖D.A x‖ • q) :
    D.Q.F x (D.S q) = 1 := by
  have hm : D.S q ∈ fill (D.field.K x) 1 :=
    subset_convexHull ℝ _ (Or.inl ⟨q,Radial.emits hq hr,rfl⟩)
  have hl := D.dominates x (D.S q)
  rw [AS,hq] at hl
  exact le_antisymm (gauge_le_one_of_mem hm) hl

variable {D} {G : Grid D.domain I J} {U : I → ℝ} {b q R : ℝ}

private theorem transformed_mean (D : Shape) {G : Grid D.domain I J} (i : I) (a : J) :
    ∑ j, G.p i a j • D.A (G.z i a j) = D.A (G.w i a) := by
  simp only [Grid.w,map_sum,map_smul]

private theorem transform_step (D : Shape) {G : Grid D.domain I J} (i : I) (a : J)
    (j : Fin 3) : D.A (G.pos i) + D.A (G.z i a j) = D.A (G.pos (G.next i a j)) := by
  rw [Grid.z,map_sub,add_sub_cancel]

theorem lower_compare [Fintype I] (sol : G.Solves D.Q U)
    (φ : ℝ → ℝ) (mon : ∀ s : ℝ, 1 ≤ s → φ 1 ≤ φ s)
    (loss : ∀ r : ℝ, 0 ≤ r → 1-r-(φ 1-φ r) ≤ b)
    (step : ∀ i, G.active i → ∀ a, G.admissible i a →
      (∑ j, G.p i a j * φ ‖D.A (G.pos i) + D.A (G.z i a j)‖) - φ ‖D.A (G.pos i)‖ ≤
      D.Q.F (G.pos i) (G.w i a))
    (k : I) (hk : G.active k) : D.field.exit (G.pos k) - U k ≤ b := by
  let V := fun i => φ 1 - φ ‖D.A (G.pos i)‖
  have h : V k ≤ U k := by
    apply G.discrete_compare V U (fun i a => D.Q.F (G.pos i) (G.w i a))
      (fun _ hi _ ha => G.cost_pos D.Q hi ha) _ _ _ k
    · intro i hi
      have hn : 1 ≤ ‖D.A (G.pos i)‖ :=
        le_of_not_gt (fun h => hi ((G.inside_iff i).mpr ((D.inside _).mpr h)))
      exact ⟨sub_nonpos.mpr (mon _ hn),(sol.terminal i hi).ge⟩
    · intro i hi a ha
      have hj := step i hi a ha
      simp only [transform_step] at hj
      unfold V
      rw [G.avg_sub,G.avg_const hi ha]
      unfold Grid.avg
      linarith only [hj]
    · intro i hi
      obtain ⟨a,ha,he⟩ := sol.attains i hi
      exact ⟨a,ha,he.ge⟩
  rw [D.exit_eq,D.value_on ((G.inside_iff _).mp hk)]
  unfold V at h
  linarith only [h,loss _ (norm_nonneg (D.A (G.pos k)))]

/-- An outward action achieving the reference speed of one, in the
direction of a radial support. -/
private theorem outward_action {i : I} (hi : G.active i) :
    ∃ a, G.admissible i a ∧ ‖D.A (G.pos i)‖ + D.Q.F (G.pos i) (G.w i a) ≤
      G.avg i a (fun j => ‖D.A (G.pos j)‖) := by
  obtain ⟨n,hn,hx⟩ := Radial.radial (D.A (G.pos i))
  have hs : 0 < ‖D.S n‖ := by
    apply norm_pos_iff.mpr
    intro hz
    have eq : n = 0 := by rw [← D.AS n,hz,map_zero]
    rw [eq,norm_zero] at hn
    exact zero_ne_one hn
  obtain ⟨a,ha,t,ht,he⟩ := G.along hi hs
  refine ⟨a,ha,?_⟩
  have hdot : ⟪n,D.A (G.pos i)⟫_ℝ = ‖D.A (G.pos i)‖ := by
    conv_lhs => rw [hx,real_inner_smul_right,real_inner_self_eq_norm_sq,hn,one_pow,mul_one]
  have hj (j : Fin 3) : ‖D.A (G.pos i)‖ + ⟪n,D.A (G.z i a j)⟫_ℝ ≤
      ‖D.A (G.pos (G.next i a j))‖ := by
    rw [← hdot,← inner_add_right,transform_step]
    simpa only [hn,one_mul] using real_inner_le_norm n (D.A (G.pos (G.next i a j)))
  have h := G.weighted_le hi ha hj
  simp only [mul_add,Finset.sum_add_distrib,G.weighted_const hi ha,
    ← real_inner_smul_right,← inner_sum,transformed_mean] at h
  rw [he,map_smul,AS,real_inner_smul_right,real_inner_self_eq_norm_sq,hn,one_pow,mul_one] at h
  rw [he,D.Q.hom _ (G.mem hi) _ ht.le,D.outward_cost hn hx,mul_one]
  exact h

/-- No cost of varying coefficients is paid in the upper barrier:
only transformed overshoot of the terminal surface. -/
theorem upper_compare [Fintype I] (sol : G.Solves D.Q U) (hb : 0 ≤ b)
    (cap : ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j, ‖D.A (G.z i a j)‖ ≤ b)
    (k : I) (hk : G.active k) : U k - D.field.exit (G.pos k) ≤ b := by
  let V := fun i => max 0 (1+b - ‖D.A (G.pos i)‖)
  have hi' (i : I) (hi : G.active i) : ‖D.A (G.pos i)‖ ≤ 1 :=
    ((D.inside _).mp ((G.inside_iff i).mp hi)).le
  have eq (i : I) (hi : G.active i) : V i = 1+b-‖D.A (G.pos i)‖ :=
    max_eq_right (sub_nonneg.mpr ((hi' i hi).trans (le_add_of_nonneg_right hb)))
  have h : U k ≤ V k := by
    apply G.discrete_compare U V (fun i a => D.Q.F (G.pos i) (G.w i a))
      (fun _ hi _ ha => G.cost_pos D.Q hi ha) _ sol.sub _ k
    · exact fun i hi => ⟨(sol.terminal i hi).le,le_max_left _ _⟩
    · intro i hi
      obtain ⟨a,ha,he⟩ := outward_action hi
      refine ⟨a,ha,?_⟩
      have hc (j : Fin 3) :
          V (G.next i a j) ≤ 1+b - ‖D.A (G.pos (G.next i a j))‖ := by
        apply max_le _ le_rfl
        apply sub_nonneg.mpr
        rw [← transform_step]
        exact (norm_add_le _ _).trans (add_le_add (hi' i hi) (cap i hi a ha j))
      have h' := G.avg_le hi ha (U:=V) (V:=fun j => 1+b - ‖D.A (G.pos j)‖) hc
      rw [G.avg_sub,G.avg_const hi ha] at h'
      rw [eq i hi]
      linarith only [h',he]
  rw [eq k hk] at h
  rw [D.exit_eq,D.value_on ((G.inside_iff _).mp hk)]
  linarith only [h]

/-- A two-scale alternative useful on a uniform cube chart. -/
theorem transverse_lower [Fintype I] (sol : G.Solves D.Q U)
    (hR : 0 < R) (hq : 0 ≤ q) (quality : Quality G q R)
    (k : I) (hk : G.active k) :
    D.field.exit (G.pos k) - U k ≤ Barrier.loss R (D.k*q) := by
  have ht := mul_nonneg D.pos.le hq
  apply lower_compare sol (Barrier.profile R (D.k*q))
    (fun _ h => Barrier.mono hR ht zero_le_one h) _ _ k hk
  · intro r hr
    unfold Barrier.loss
    linarith only [Barrier.below_identity hR ht hr]
  intro i hi a ha
  obtain ⟨S⟩ := quality i hi a ha
  let u := fun j => D.A (S.v j)
  have hmu : ∑ j, G.p i a j • u j = D.A (G.w i a) := by
    simp only [u,← map_smul,← map_sum,S.mean]
  have hlen : ∑ j, G.p i a j * ‖u j‖ = ‖D.A (G.w i a)‖ :=
    S.weighted_ray hi ha (f:=fun v => ‖D.A v‖)
      (fun t h v => by dsimp only; rw [map_smul,norm_smul,Real.norm_of_nonneg h])
  have he : (∑ j, G.p i a j * ‖D.A (G.z i a j)-u j‖^2) ≤ (D.k*q)*‖D.A (G.w i a)‖ := by
    refine le_trans ?_ (S.spread.trans ((mul_le_mul_of_nonneg_left
      (D.reverse_bound _) hq).trans_eq (by ring)))
    apply G.weighted_le hi ha
    intro j
    unfold u
    rw [← map_sub]
    exact pow_le_pow_left₀ (norm_nonneg _) (D.shrink _) 2
  exact (Barrier.radial_step hR ht (G.pnn _ hi _ ha) (G.normalized _ hi _ ha)
    (D.transformed_mean i a) hmu hlen (fun j => (D.shrink _).trans (S.radius j)) he
    (D.A (G.pos i))).trans (D.dominates _ _)

theorem cost_error {G : Grid D.domain I (FaceAction J)} [Fintype I]
    (T : Triangles G D.Q) (sol : G.Solves D.Q U)
    (hb : 0 < b) (cap : StepCap G D.Q b)
    (k : I) (hk : G.active k) :
    U k - D.field.exit (G.pos k) ≤ b ∧
    D.field.exit (G.pos k) - U k ≤ b * Real.log ((1+b)/b) := by
  refine ⟨upper_compare sol hb.le
    (fun i hi a ha j => (D.dominates _ _).trans (cap i hi a ha j)) k hk,?_⟩
  apply lower_compare sol (damp b) (fun _ h => damp_mono hb zero_le_one h)
    (fun _ hr => damp_loss hb hr) _ k hk
  intro i hi a ha
  exact damp_step hb (G.pnn _ hi _ ha) (G.normalized _ hi _ ha) (D.transformed_mean i a)
    (D.dominates _ _) (face_moment T (fun x _ v => D.dominates x v) hb.le cap hi ha)
    (D.A (G.pos i))

end
end Finsler.Completion.Ellipsoid.Shape
