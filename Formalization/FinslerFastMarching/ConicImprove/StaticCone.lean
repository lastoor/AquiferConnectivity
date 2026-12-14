import ConicImprove.StaticValue

/-!
# Genuine critical cones and a non-spherical, non-reversible completion

On the entire outer half-shell in reference coordinates, the admissible
nonzero rays are exactly a proper open half-space. Their travel-time
gauge is a Kropina quotient. At a strict interior point the *maximally*
filled body has unequal widths and unequal forward and reverse supports.
The maximal radius is sharp for the actual controlled exit problem.
-/

namespace Finsler.Completion.Ellipsoid.Shape
open scoped InnerProductSpace
open Kropina (e f norm_e norm_f orthogonal)
noncomputable section
variable (D : Shape) {x q v : E}

theorem shell_body (hs : 1/2 ≤ ‖D.A x‖) (hq : ‖q‖ = 1)
    (hr : D.A x = ‖D.A x‖ • q) (v : E) :
    v ∈ D.field.K x ↔ ‖D.A v‖^2 ≤ ⟪q,D.A v⟫_ℝ := by
  have hw : ‖Radial.wind (D.A x)‖ = 1/2 := by
    rw [Radial.wind_norm,Radial.scale,max_eq_left (by linarith only [hs] : 1 ≤ 2*‖D.A x‖),
      div_eq_iff (by linarith only [hs] : 2*‖D.A x‖ ≠ 0)]
    ring
  have hv (z : E) : Radial.vel (D.A x) z = (1/2:ℝ) • q + (1/2:ℝ) • z := by
    rw [Radial.vel,hw,Radial.aligned hr,hw]; module
  have he : ‖(2:ℝ) • D.A v - q‖ ≤ 1 ↔ ‖D.A v‖^2 ≤ ⟪q,D.A v⟫_ℝ := by
    rw [← sq_le_sq₀ (norm_nonneg _) zero_le_one,norm_sub_sq_real,
      norm_smul,Real.norm_of_nonneg (by norm_num : (0:ℝ) ≤ 2),real_inner_smul_left,
      real_inner_comm q (D.A v),hq]
    constructor <;> intro h <;> linarith only [h]
  rw [D.mem_iff,← he]
  constructor
  · rintro ⟨z,hz,he'⟩
    rw [← he',hv,show (2:ℝ) • ((1/2:ℝ) • q + (1/2:ℝ) • z) - q = z by module]
    exact (Radial.closed_iff _).mp hz
  · intro hz
    refine ⟨_,(Radial.closed_iff _).mpr hz,?_⟩
    rw [hv]; module

/-- Feasibility from frozen local data for displacement v and allotted time t. -/
theorem shell_time (hs : 1/2 ≤ ‖D.A x‖) (hq : ‖q‖ = 1)
    (hr : D.A x = ‖D.A x‖ • q) (v : E) {t : ℝ} (ht : 0 < t) :
    t⁻¹ • v ∈ D.field.K x ↔ ‖D.A v‖^2 ≤ t * ⟪q,D.A v⟫_ℝ := by
  rw [D.shell_body hs hq hr,map_smul,norm_smul,Real.norm_of_nonneg (inv_pos.mpr ht).le,
    real_inner_smul_right,mul_pow,inv_pow,inv_mul_le_iff₀ (pow_pos ht 2)]
  rw [← mul_assoc,sq t,mul_assoc t t t⁻¹,mul_inv_cancel₀ ht.ne',mul_one]

theorem positive_square (hv : v ≠ 0) : 0 < ‖D.A v‖^2 := by
  apply sq_pos_of_pos
  apply norm_pos_iff.mpr
  intro hz
  exact hv (by rw [← D.SA v,hz,map_zero])

/-- Exact Kropina formula. This is the local homogeneous time, not a claim
that the global trajectory sees the same velocity body at every point. -/
theorem shell_kropina (hs : 1/2 ≤ ‖D.A x‖) (hq : ‖q‖ = 1)
    (hr : D.A x = ‖D.A x‖ • q) (hp : 0 < ⟪q,D.A v⟫_ℝ) :
    IsLeast {t : ℝ | 0 < t ∧ t⁻¹ • v ∈ D.field.K x} (‖D.A v‖^2 / ⟪q,D.A v⟫_ℝ) := by
  have hv : v ≠ 0 := by intro hz; rw [hz,map_zero,inner_zero_right] at hp; exact lt_irrefl _ hp
  have ht := div_pos (D.positive_square hv) hp
  refine ⟨⟨ht,(D.shell_time hs hq hr v ht).mpr (div_mul_cancel₀ _ hp.ne').ge⟩,?_⟩
  rintro t ⟨ht',hm⟩
  exact (div_le_iff₀ hp).mpr ((D.shell_time hs hq hr v ht').mp hm)

theorem shell_cone (hs : 1/2 ≤ ‖D.A x‖) (hq : ‖q‖ = 1)
    (hr : D.A x = ‖D.A x‖ • q) (hv : v ≠ 0) :
    (∃ t : ℝ, 0 < t ∧ t⁻¹ • v ∈ D.field.K x) ↔ 0 < ⟪q,D.A v⟫_ℝ := by
  constructor
  · rintro ⟨t,ht,hm⟩
    exact pos_of_mul_pos_right ((D.positive_square hv).trans_le
      ((D.shell_time hs hq hr v ht).mp hm)) ht.le
  · intro hp; exact ⟨_,(D.shell_kropina hs hq hr hp).1⟩

/-- Interior probe, three quarters of the way along the long semiaxis. -/
def probe := D.S ((3/4:ℝ) • e)

theorem probe_radius : ‖D.A D.probe‖ = 3/4 := by
  rw [probe,AS,norm_smul,Real.norm_of_nonneg (by norm_num : (0:ℝ) ≤ 3/4),norm_e,mul_one]

theorem probe_inside : D.probe ∈ D.domain.inside :=
  (D.inside _).mpr (by rw [D.probe_radius]; norm_num)

theorem probe_alignment : D.A D.probe = ‖D.A D.probe‖ • e := by
  rw [D.probe_radius,probe,AS]

theorem probe_cone (hv : v ≠ 0) :
    (∃ t : ℝ, 0 < t ∧ t⁻¹ • v ∈ D.field.K D.probe) ↔ 0 < ⟪e,v⟫_ℝ := by
  rw [D.shell_cone (by rw [D.probe_radius]; norm_num) norm_e D.probe_alignment hv,
    A,axis_self,axis_e,real_inner_smul_left]
  exact mul_pos_iff_of_pos_left (inv_pos.mpr D.pos)

theorem original_support :
    support (D.field.K D.probe) e = D.k ∧ support (D.field.K D.probe) (-e) = 0 := by
  have hx := D.domain.incl D.probe_inside
  constructor
  · have hm : Maximizes (D.field.K D.probe) e D.k := by
      refine ⟨⟨D.S e,⟨e,Radial.emits norm_e D.probe_alignment,rfl⟩,?_⟩,?_⟩
      · rw [S,axis_e,real_inner_smul_right,real_inner_self_eq_norm_sq,norm_e]; ring
      · intro v hv
        have h := real_inner_le_norm e v
        rw [norm_e,one_mul] at h
        exact h.trans (D.field.bound _ hx _ hv)
    exact hm.eq_support
  · have hm : Maximizes (D.field.K D.probe) (-e) 0 := by
      refine ⟨⟨0,D.field.zero _ hx,inner_zero_right _⟩,?_⟩
      intro v hv
      rw [inner_neg_left,neg_nonpos]
      by_cases h : v = 0
      · rw [h,inner_zero_right]
      exact ((D.probe_cone h).mp ⟨1,zero_lt_one,by simpa using hv⟩).le
    exact hm.eq_support

theorem transverse (v : E) (hv : v ∈ fill (D.field.K D.probe) 1) : |⟪f,v⟫_ℝ| ≤ 1 := by
  have h := abs_real_inner_le_norm f (D.A v)
  rw [A,axis_self,axis_f,norm_f,one_mul] at h
  exact h.trans (D.filled_speed _ v hv)

/-- The four *exact* support values of the maximally filled body. -/
theorem filled_support :
    let K := fill (D.field.K D.probe) 1
    support K e = D.k ∧ support K (-e) = 1 ∧ support K f = 1 ∧ support K (-f) = 1 := by
  have hx := D.domain.incl D.probe_inside
  have fill_eq := support_fill (D.field.compact _ hx) ⟨0,D.field.zero _ hx⟩ zero_le_one
  refine ⟨?_,?_,?_,?_⟩
  · rw [fill_eq, D.original_support.1, norm_e, one_mul, max_eq_left D.ge]
  · rw [fill_eq, D.original_support.2, norm_neg, norm_e, one_mul, max_eq_right zero_le_one]
  · apply Maximizes.eq_support
    refine ⟨⟨f,subset_convexHull ℝ _ (Or.inr (show ‖f‖ ≤ 1 from norm_f.le)),?_⟩,?_⟩
    · rw [real_inner_self_eq_norm_sq,norm_f,one_pow]
    · exact fun v hv => (abs_le.mp (D.transverse v hv)).2
  · apply Maximizes.eq_support
    refine ⟨⟨-f,subset_convexHull ℝ _ (Or.inr
      (show ‖-f‖ ≤ 1 by rw [norm_neg,norm_f])),?_⟩,?_⟩
    · rw [real_inner_self_eq_norm_sq,norm_neg,norm_f,one_pow]
    · intro v hv
      rw [inner_neg_left]; exact neg_le.mp (abs_le.mp (D.transverse v hv)).1

private theorem ball_support (b : E) {r : ℝ} (hr : 0 ≤ r) {n : E} (hn : ‖n‖ = 1) :
    support (Metric.closedBall b r) n = ⟪n,b⟫_ℝ + r := by
  apply Maximizes.eq_support
  refine ⟨⟨b + r • n,?_,?_⟩,?_⟩
  · rw [Metric.mem_closedBall,dist_eq_norm,add_sub_cancel_left,norm_smul,
      Real.norm_of_nonneg hr,hn,mul_one]
  · rw [inner_add_right,real_inner_smul_right,real_inner_self_eq_norm_sq,hn,one_pow,mul_one]
  · intro z hz
    rw [Metric.mem_closedBall,dist_eq_norm] at hz
    have h := real_inner_le_norm n (z-b)
    rw [inner_sub_right,hn,one_mul] at h
    linarith only [h,hz]

/-- Unequal widths rule out even translated balls, not just origin-centered ones. -/
theorem filled_not_ball (hk : 1 < D.k) (b : E) (r : ℝ) :
    fill (D.field.K D.probe) 1 ≠ Metric.closedBall b r := by
  intro he
  have hz : (0:E) ∈ Metric.closedBall b r := by
    rw [← he]; exact subset_convexHull ℝ _ (Or.inr (show ‖(0:E)‖ ≤ 1 by simp))
  have hr := (dist_nonneg (x:=(0:E)) (y:=b)).trans (Metric.mem_closedBall.mp hz)
  obtain ⟨h₁,h₂,h₃,h₄⟩ := D.filled_support
  rw [he,ball_support b hr norm_e] at h₁
  rw [he,ball_support b hr ((norm_neg e).trans norm_e),inner_neg_left] at h₂
  rw [he,ball_support b hr norm_f] at h₃
  rw [he,ball_support b hr ((norm_neg f).trans norm_f),inner_neg_left] at h₄
  linarith only [hk,h₁,h₂,h₃,h₄]

/-- Any larger Euclidean fill **changes** the optimal value: a straight
transverse path from the center already beats the original optimum. -/
theorem larger_fill_shortcut {a : ℝ} (ha : 1 < a) :
    ∃ T, T < D.field.exit 0 ∧ ∃ y, y ∉ D.domain.inside ∧
      Reaches (fun z => fill (D.field.K z) a) 0 y T := by
  have hp : 0 < a := zero_lt_one.trans ha
  have h0 : D.field.exit 0 = 1 := by rw [exit_eq,value,map_zero,Radial.value]; norm_num
  refine ⟨a⁻¹,by rw [h0]; exact inv_lt_one_of_one_lt₀ ha,
    (0:E) + a⁻¹ • a • f,?_,straight (inv_pos.mpr hp).le ?_⟩
  · intro h
    have hl := (D.inside _).mp h
    rw [zero_add,smul_smul,inv_mul_cancel₀ hp.ne',one_smul,A,axis_f,norm_f] at hl
    exact lt_irrefl _ hl
  · intro _ _ _
    exact subset_convexHull ℝ _ (Or.inr (show ‖a • f‖ ≤ a by
      rw [norm_smul,Real.norm_of_nonneg hp.le,norm_f,mul_one]))

end
end Finsler.Completion.Ellipsoid.Shape
