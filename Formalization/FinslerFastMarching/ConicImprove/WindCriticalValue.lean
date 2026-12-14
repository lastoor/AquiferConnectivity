import ConicImprove.WindCritical

/-!
# Critical wind: compact truncation and Hopf–Lax minimization

For a full transverse terminal fee with Lipschitz constant `G` the
unbounded critical problem has an optimizer with `‖v(t)‖≤G/(1+t)`.
No lower bound on that fee and no bounded state space are required.
The argument is global: project a candidate's *momentum*, not an
arbitrary trajectory's instantaneous velocities. For a point target
the terminal fee hypothesis is not available.
-/

noncomputable section
namespace Conic.Wind.Critical
open MeasureTheory Set Clock
variable {s T G : ℝ} {p x z : E} {g : E → ℝ}
    {R : E → Prop} {u : Input R} {y : ℝ → E}

def Terminal (G : ℝ) (g : E → ℝ) := ∀ x y, |g x - g y| ≤ G * ‖x-y‖

theorem terminal_continuous (hG : 0 ≤ G) (hg : Terminal G g) : Continuous g := by
  have h : LipschitzWith ⟨G,hG⟩ g := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    rw [Real.dist_eq,dist_eq_norm]
    exact hg x y
  exact h.continuous

theorem objective_continuous (s T : ℝ) (x : E) (hG : 0 ≤ G) (hg : Terminal G g) :
    Continuous (objective s T x g) := by
  have ha : Continuous (action s T) := continuous_const.add
    ((continuous_const.mul (continuous_id.norm.pow 2)).div_const 2)
  have he : Continuous (endpoint s T x) :=
    continuous_const.add (continuous_const.smul continuous_id)
  exact ha.add ((terminal_continuous hG hg).comp he)

/-- Projecting to the ball saves at least half the squared radial
overshoot, multiplied by the effective duration. -/
theorem radial_improvement (hs : 0 ≤ s) (hst : s ≤ T) (hG : 0 ≤ G)
    (hg : Terminal G g) (x : E) (hp : G < ‖p‖) :
    ∃ q : E, ‖q‖ = G ∧ objective s T x g q + duration s T * (‖p‖-G)^2/2 ≤
      objective s T x g p := by
  have hn := hG.trans_lt hp
  have ha := duration_nonneg hs hst
  let q := (G/‖p‖) • p
  have hq : ‖q‖ = G := by
    rw [show q = _ from rfl, norm_smul_of_nonneg (div_nonneg hG hn.le), div_mul_cancel₀ _ hn.ne']
  have hd : ‖p-q‖ = ‖p‖-G := by
    have e : p-q = (1-G/‖p‖) • p := by rw [sub_smul,one_smul]
    rw [e, norm_smul_of_nonneg (sub_nonneg.mpr ((div_le_one hn).mpr hp.le)), sub_mul,
      one_mul, div_mul_cancel₀ _ hn.ne']
  have he : ‖endpoint s T x q - endpoint s T x p‖ = duration s T * (‖p‖-G) := by
    rw [endpoint, endpoint, add_sub_add_left_eq_sub, ← smul_sub, norm_smul_of_nonneg ha,
      norm_sub_rev, hd]
  have h := (abs_le.mp (hg (endpoint s T x q) (endpoint s T x p))).2
  rw [he] at h
  refine ⟨q,hq,?_⟩
  simp only [objective, action, hq]
  linarith only [h]

/-- Existence on a compact ball *and* global optimality. -/
theorem momentum_min (hs : 0 ≤ s) (hst : s ≤ T) (hG : 0 ≤ G)
    (hg : Terminal G g) (x : E) :
    ∃ p : E, ‖p‖ ≤ G ∧ ∀ q, objective s T x g p ≤ objective s T x g q := by
  have hc : IsCompact {v : E | ‖v‖ ≤ G} := by
    simpa [Metric.closedBall] using isCompact_closedBall (0 : E) G
  obtain ⟨p,hp,hmin⟩ := hc.exists_isMinOn (show {v : E | ‖v‖ ≤ G}.Nonempty from
    ⟨0,by simpa using hG⟩) (objective_continuous s T x hG hg).continuousOn
  refine ⟨p,hp,fun q => ?_⟩
  rcases le_or_gt ‖q‖ G with hq|hq
  · exact hmin hq
  · obtain ⟨r,hr,h⟩ := radial_improvement hs hst hG hg x hq
    exact (hmin (show r ∈ {v : E | ‖v‖ ≤ G} from hr.le)).trans
      ((le_add_of_nonneg_right (div_nonneg
        (mul_nonneg (duration_nonneg hs hst) (sq_nonneg _)) (by norm_num))).trans h)

/-- Every admissible payoff is bounded below by an objective at its
endpoint momentum; on a zero-duration slab the endpoint is fixed. -/
theorem objective_lower (hs : 0 ≤ s) (hst : s ≤ T) {w : ℝ}
    (hw : w ∈ law.attainable id g R s T x) : ∃ p, objective s T x g p ≤ w := by
  obtain ⟨u,y,z,traj,rfl⟩ := hw
  rcases hst.eq_or_lt with h|h
  · subst T
    have he : z-x = 0 := by simpa using traj.terminal
    rw [sub_eq_zero.mp he]
    refine ⟨0, ?_⟩
    simp [objective,action,endpoint,base]
  · let p := momentum s T x z
    have he : endpoint s T x p = z := momentum_reaches hs h x z
    have h' : law.Solves id s T x u y (endpoint s T x p) := by rw [he]; exact traj
    refine ⟨p, ?_⟩
    rw [objective,he]
    exact add_le_add (optimal_to_endpoint hs h.le h') le_rfl

theorem objective_least (hs : 0 ≤ s) (hst : s ≤ T)
    (hmin : ∀ q, objective s T x g p ≤ objective s T x g q)
    (hr : ∀ t, R (speed p t)) :
    IsLeast (law.attainable id g R s T x) (objective s T x g p) := by
  refine ⟨objective_attained hs hst x g p hr,?_⟩
  intro w hw
  obtain ⟨q,hq⟩ := objective_lower hs hst hw
  exact (hmin q).trans hq

/-- No compact-control assumption: this supplies a common optimizer
for the whole plane and the closed disk. -/
theorem common_minimum (hs : 0 ≤ s) (hst : s ≤ T) (hG : 0 ≤ G)
    (hg : Terminal G g) (x : E) :
    ∃ p, ‖p‖ ≤ G ∧ (∀ t ≥ (0:ℝ), ‖speed p t‖ ≤ G/(1+t)) ∧
      IsLeast (law.attainable id g admissible s T x) (objective s T x g p) ∧
      IsLeast (law.attainable id g (bounded G) s T x) (objective s T x g p) := by
  obtain ⟨p,hp,hmin⟩ := momentum_min hs hst hG hg x
  refine ⟨p,hp,?_,objective_least hs hst hmin (fun _ => normalized _),
    objective_least hs hst hmin (fun t => ⟨normalized _,(speed_bound p t).trans hp⟩)⟩
  intro t ht
  rw [speed,norm_smul_of_nonneg (inv_pos.mpr (weight_pos _)).le, weight,max_eq_right ht,
    div_eq_inv_mul]
  exact mul_le_mul_of_nonneg_left hp (by positivity)

/-- Exact compact truncation, including the terminal slice. -/
theorem compact_truncation (hs : 0 ≤ s) (hst : s ≤ T) (hG : 0 ≤ G)
    (hg : Terminal G g) (x : E) :
    law.value id g admissible s T x = law.value id g (bounded G) s T x := by
  obtain ⟨_,_,_,hu,hb⟩ := common_minimum hs hst hG hg x
  exact hu.csInf_eq.trans hb.csInf_eq.symm

/-- Exact Hopf–Lax kernel with an explicit compact search radius. -/
theorem hopf_lax (hs : 0 ≤ s) (hst : s < T) (hG : 0 ≤ G)
    (hg : Terminal G g) (x : E) :
    ∃ z : E, ‖z-x‖ ≤ duration s T * G ∧
      law.value id g admissible s T x = kernel s T x z + g z ∧
      ∀ y : E, kernel s T x z + g z ≤ kernel s T x y + g y := by
  obtain ⟨p,hp,hmin⟩ := momentum_min hs hst.le hG hg x
  have h := objective_least hs hst.le hmin (R := admissible) (fun _ => normalized _)
  let z := endpoint s T x p
  have hd := duration_pos hs hst
  have he : ‖z-x‖ = duration s T * ‖p‖ := by
    rw [show z = endpoint s T x p from rfl, endpoint, add_sub_cancel_left, norm_smul_of_nonneg hd.le]
  have hz : objective s T x g p = kernel s T x z + g z := by
    rw [objective,kernel,he,action]
    change base s T + duration s T * ‖p‖^2 / 2 + g z = _
    field_simp
    ring
  refine ⟨z,he.le.trans (mul_le_mul_of_nonneg_left hp hd.le), h.csInf_eq.trans hz, ?_⟩
  intro y
  have hq := hmin (momentum s T x y)
  rw [hz,objective,momentum_reaches hs hst, momentum_action hs hst] at hq
  exact hq

/-- No positive progress is left. Do not divide by the zero duration. -/
theorem at_terminal (hs : 0 ≤ s) (g : E → ℝ) (x : E) :
    law.value id g admissible s s x = g x := by
  have hx (p : E) : objective s s x g p = g x := by
    simp [objective,endpoint,action,duration,base,show 1+s ≠ 0 by positivity]
  have hm : ∀ p, objective s s x g 0 ≤ objective s s x g p := by intro p; rw [hx,hx]
  exact (objective_least hs le_rfl hm (R := admissible) (fun _ => normalized _)).csInf_eq.trans (hx 0)

end Conic.Wind.Critical
