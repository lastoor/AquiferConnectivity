import RegularImprove.AccuracyLower

/-!
# Supporting-plane comparison for translation-invariant asymmetric gauges

The discrete solver can overestimate the integrated exit time only by the
cost of overshooting the supporting plane. This direction of the estimate
is *first order*, without smoothness of the gauge, the domain, or the value.
No differentiability of a dual optimizer is needed.
-/

namespace Finsler.Accuracy
open Finsler.RegularError
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} {I A : Type*} {G : Grid D I A} {Q : Gauge D} {U : I → ℝ}
variable {x y : E} {b : ℝ}

/-- Spatial constancy only needs to hold in the body. -/
theorem spatially_constant (hL : Q.L = 0) (hx : x ∈ D.body) (hy : y ∈ D.body) :
    Q.F x = Q.F y := by
  ext v
  have h := Q.spatial _ hx _ hy v
  rw [hL, zero_mul, zero_mul] at h
  exact sub_eq_zero.mp (abs_nonpos_iff.mp h)

theorem continuous_at_base (hs : Q.Subadditive) (hx : x ∈ D.body) :
    Continuous (Q.F x) := by
  have h : LipschitzWith ⟨Q.M,Q.Mpos.le⟩ (Q.F x) := by
    apply LipschitzWith.of_dist_le_mul
    intro a b
    rw [Real.dist_eq, dist_eq_norm]
    have h₁ := hs x hx (a-b) b
    have h₂ := hs x hx (b-a) a
    rw [sub_add_cancel] at h₁ h₂
    have h₃ := Q.upper _ hx (a-b)
    have h₄ := Q.upper _ hx (b-a)
    rw [norm_sub_rev] at h₄
    change |Q.F x a - Q.F x b| ≤ Q.M * ‖a-b‖
    exact abs_le.mpr ⟨by linarith only [h₂,h₄], by linarith only [h₁,h₃]⟩
  exact h.continuous

/-- A rescaled normal supporting the gauge at some nonzero velocity. -/
theorem contact (hs : Q.Subadditive) (hx : x ∈ D.body) {n : E} (hn : ‖n‖ = 1) :
    ∃ p d : E, 0 < ‖d‖ ∧
      (∀ v, 0 ≤ ⟪n,v⟫_ℝ → 0 ≤ ⟪p,v⟫_ℝ) ∧
      (∀ v, Q.M * ⟪p,v⟫_ℝ ≤ Q.F x v) ∧ Q.M * ⟪p,d⟫_ℝ = Q.F x d := by
  let K := {v : E | Q.F x v ≤ 1}
  have positive (v : E) (hv : 0 < ‖v‖) : 0 < Q.F x v :=
    (mul_pos Q.mpos hv).trans_le (Q.lower x hx v)
  have mem (v : E) (hv : 0 < ‖v‖) : (Q.F x v)⁻¹ • v ∈ K := by
    change Q.F x _ ≤ 1
    rw [Q.hom _ hx _ (inv_pos.mpr (positive v hv)).le,
        inv_mul_cancel₀ (positive v hv).ne']
  have compact : IsCompact K := by
    apply (isCompact_closedBall (0:E) (1/Q.m)).of_isClosed_subset
      (isClosed_le (continuous_at_base hs hx) continuous_const)
    intro v hv
    rw [Metric.mem_closedBall, dist_zero_right, le_div_iff₀ Q.mpos, mul_comm]
    exact (Q.lower x hx v).trans hv
  have nn : 0 < ‖n‖ := by rw [hn]; exact zero_lt_one
  obtain ⟨d,hd,hmax⟩ := compact.exists_isMaxOn ⟨_,mem n nn⟩
    (f := fun v => ⟪n,v⟫_ℝ) (continuous_const.inner continuous_id).continuousOn
  have hdn : 0 < ⟪n,d⟫_ℝ := by
    apply lt_of_lt_of_le _ (hmax (mem n nn))
    dsimp only
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq, hn]
    simpa using inv_pos.mpr (positive n nn)
  have dne : 0 < ‖d‖ := norm_pos_iff.mpr (by
    intro h
    rw [h,inner_zero_right] at hdn
    exact lt_irrefl _ hdn)
  let p := (Q.M * ⟪n,d⟫_ℝ)⁻¹ • n
  have hM := Q.Mpos
  have eq (v : E) : Q.M * ⟪p,v⟫_ℝ = ⟪n,v⟫_ℝ / ⟪n,d⟫_ℝ := by
    unfold p
    rw [real_inner_smul_left, ← mul_assoc, mul_inv_rev, mul_left_comm Q.M,
        mul_inv_cancel₀ hM.ne', mul_one, inv_mul_eq_div]
  have dual (v : E) : Q.M * ⟪p,v⟫_ℝ ≤ Q.F x v := by
    rw [eq, div_le_iff₀ hdn]
    by_cases h : v = 0
    · subst v
      rw [inner_zero_right]
      exact mul_nonneg ((mul_nonneg hM.le (norm_nonneg (0:E))).trans
        (by simpa using Q.lower x hx 0)) hdn.le
    have hv := norm_pos_iff.mpr h
    have key : ⟪n,(Q.F x v)⁻¹ • v⟫_ℝ ≤ ⟪n,d⟫_ℝ := hmax (mem v hv)
    rw [real_inner_smul_right] at key
    exact (inv_mul_le_iff₀ (positive v hv)).mp key
  refine ⟨p,d,dne,?_,dual,le_antisymm (dual d) ?_⟩
  · intro v hv
    exact nonneg_of_mul_nonneg_right (by rw [eq]; exact div_nonneg hv hdn.le) hM
  · rw [eq,div_self hdn.ne']
    exact hd

/-- A single priced chord is no dearer than any route to the same exit. -/
theorem straight_exit (hs : Q.Subadditive) (hL : Q.L = 0) (hx : x ∈ D.body)
    {c : ℝ} (r : Q.Route y c) (hy : y ∈ D.body) :
    ∃ z ∈ D.body, z ∉ D.inside ∧ Q.F x (z-y) ≤ c := by
  induction r with
  | stop y he =>
    refine ⟨y,hy,he,?_⟩
    simpa using Q.upper x hx (y-y)
  | step u v hu hv _ ih =>
    obtain ⟨z,hz,he,hc⟩ := ih hv
    refine ⟨z,hz,he,?_⟩
    have hf := Q.fare_major (D.incl hu) v
    rw [spatially_constant hL hy hx] at hf
    have h := hs x hx (v-u) (z-v)
    rw [show v-u+(z-v) = z-u by abel] at h
    exact h.trans (add_le_add hf hc)

/-- An action-independent ceiling on the gauge costs of actual grid offsets. -/
def StepCap (G : Grid D I A) (Q : Gauge D) (b : ℝ) : Prop :=
  ∀ i, G.active i → ∀ a, G.admissible i a → ∀ j, Q.F (G.pos i) (G.z i a j) ≤ b

theorem radius_cap (G : Grid D I A) (Q : Gauge D) : StepCap G Q (Q.M*G.δ) :=
  fun i hi a ha j => (Q.upper _ (G.mem hi) _).trans
    (mul_le_mul_of_nonneg_left (G.offset_le i hi a ha j) Q.Mpos.le)

variable [Fintype I]

/-- Dual supporting plane with a shift exactly large enough to pay
for the active action's overshoot, truncated at zero. -/
theorem affine_bound (s : G.Solves Q U) (hb : 0 ≤ b) {p z : E}
    (safe : ∀ i, G.active i → 0 ≤ ⟪p,z-G.pos i⟫_ℝ)
    (act : ∀ i, G.active i → ∃ a, G.admissible i a ∧
      Q.F (G.pos i) (G.w i a) ≤ Q.M * ⟪p,G.w i a⟫_ℝ ∧
      ∀ j, 0 < G.p i a j → Q.M * ⟪p,G.z i a j⟫_ℝ ≤ b)
    (k : I) (hk : G.active k) : U k ≤ Q.M * ⟪p,z-G.pos k⟫_ℝ + b := by
  let V (j : I) : ℝ := max 0 (Q.M * ⟪p,z-G.pos j⟫_ℝ + b)
  have eq (j : I) (hj : G.active j) : V j = Q.M * ⟪p,z-G.pos j⟫_ℝ + b :=
    max_eq_right (add_nonneg (mul_nonneg Q.Mpos.le (safe j hj)) hb)
  rw [← eq k hk]
  apply G.discrete_compare U V (fun i a => Q.F (G.pos i) (G.w i a))
    (fun _ hi _ ha => G.cost_pos Q hi ha) _ s.sub _ k
  · intro i hi
    exact ⟨(s.terminal i hi).le, le_max_left _ _⟩
  · intro i hi
    obtain ⟨a,ha,h,hj⟩ := act i hi
    refine ⟨a,ha,?_⟩
    have hv := G.boundary_avg Q hi ha p z b (safe i hi) hj
    change G.avg i a V = _ at hv
    rw [hv, eq i hi]
    linarith only [h]

theorem homogeneous_upper (s : G.Solves Q U) (hs : Q.Subadditive) (hL : Q.L = 0)
    (cap : StepCap G Q b) (hb : 0 ≤ b) (k : I) (hk : G.active k) :
    U k - Q.pathValue (G.pos k) ≤ b := by
  rw [sub_le_comm,Q.pathValue_eq_polyValue hs]
  apply le_csInf (Q.tickets_ne _)
  intro c hc
  obtain ⟨z,hz,he,hc'⟩ := straight_exit hs hL (G.mem hk) hc (G.mem hk)
  obtain ⟨n,hn,hn'⟩ := D.support z hz he
  obtain ⟨p,d,hd,safe,dual,cal⟩ := contact hs (G.mem hk) hn
  have bound : U k ≤ Q.M * ⟪p,z-G.pos k⟫_ℝ + b := by
    apply affine_bound s hb
      (fun i hi => safe _ (hn' _ ((G.inside_iff i).mp hi))) _ k hk
    intro i hi
    obtain ⟨a,ha,t,ht,ht'⟩ := G.along hi hd
    refine ⟨a,ha,?_,?_⟩
    · rw [spatially_constant hL (G.mem hi) (G.mem hk), ht', Q.hom _ (G.mem hk) _ ht.le,
        real_inner_smul_right, ← cal, mul_left_comm t]
    · intro j _
      apply (dual _).trans
      rw [spatially_constant hL (G.mem hk) (G.mem hi)]
      exact cap i hi a ha j
  linarith only [bound, (dual _).trans hc']

end
end Finsler.Accuracy
