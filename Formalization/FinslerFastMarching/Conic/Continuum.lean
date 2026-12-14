import Conic.Uniqueness

/-!
# A grid-independent value and the main conic error theorem

`Law.value` involves no discrete objects, charts, control samplers or
layers. It is the infimum over all real-time measurable inputs and
*all* integral trajectories with those inputs. Paths and their terminal
points are quantified separately to use half-open intervals; the terminal
integral equation fixes the endpoint. The law only evaluates `F` on
velocities of allowed controls. This is the normalized forward-slab
problem, not an arbitrary conic exit problem.
-/

noncomputable section
namespace Conic
open MeasureTheory Set Clock

namespace Law
variable {E Y A : Type*} [MeasurableSpace A] [NormedAddCommGroup E] [NormedSpace ℝ E]
  {allow : A → Prop} (L : Law E Y A) (coord : Y → E)

/-- An arbitrary controlled solution of the ODE in integral form. -/
structure Solves (s T : ℝ) (x : Y) (u : Input allow) (y : ℝ → Y) (z : Y) : Prop where
  vel : IntervalIntegrable (fun t => L.b t (y t) (u.val t)) volume s T
  cost : IntervalIntegrable (fun t => L.F t (y t) 1 (L.b t (y t) (u.val t))) volume s T
  path : ∀ r ∈ Ico s T, coord (y r) - coord x = ∫ t in s..r, L.b t (y t) (u.val t)
  terminal : coord z - coord x = ∫ t in s..T, L.b t (y t) (u.val t)

/-- All admissible costs from a given point, with terminal fee `g`. -/
def attainable (g : Y → ℝ) (allow : A → Prop) (s T : ℝ) (x : Y) : Set ℝ :=
  {w | ∃ (u : Input allow) (y : ℝ → Y) (z : Y), L.Solves coord s T x u y z ∧
    (∫ r in s..T, L.F r (y r) 1 (L.b r (y r) (u.val r))) + g z = w}

def value (g : Y → ℝ) (allow : A → Prop) (s T : ℝ) (x : Y) :=
  sInf (L.attainable coord g allow s T x)

variable {L coord}

/-- Uniqueness under the same control, including the terminal endpoint. -/
theorem Solves.unique (inj : Function.Injective coord) {n : ℕ} {s T τ K V : ℝ}
    (ht : 0 < τ) (hT : start s τ n = T) (hK : 0 ≤ K) (small : 2 * K * τ ≤ 1)
    (hV : 0 ≤ V) (bounded : ∀ t ∈ Ico s T, ∀ y a, ‖L.b t y a‖ ≤ V)
    (lip : ∀ t ∈ Ico s T, ∀ y z a,
      ‖L.b t y a - L.b t z a‖ ≤ K * ‖coord y - coord z‖)
    {x z z' : Y} {y y' : ℝ → Y} {u : Input allow}
    (h₁ : L.Solves coord s T x u y z) (h₂ : L.Solves coord s T x u y' z') :
    EqOn y y' (Ico s T) ∧ z = z' := by
  let f := fun t => L.b t (y t) (u.val t) - L.b t (y' t) (u.val t)
  let d := fun t => ‖coord (y t) - coord (y' t)‖
  have hb : ∀ t ∈ Ico s T, ‖f t‖ ≤ V + V := by
    intro t h
    exact (norm_sub_le _ _).trans (add_le_add (bounded t h _ _) (bounded t h _ _))
  have eq : ∀ t ∈ Ico s T, d t = ‖∫ r in s..t, f r‖ := by
    intro t h
    have vel₁ := integrable_sub h₁.vel le_rfl h.1 h.2.le
    have vel₂ := integrable_sub h₂.vel le_rfl h.1 h.2.le
    dsimp only [f, d]
    rw [intervalIntegral.integral_sub vel₁ vel₂, ← h₁.path t h, ← h₂.path t h,
      sub_sub_sub_cancel_right]
  have zero := integral_unique n ht hT hK small (add_nonneg hV hV) (h₁.vel.sub h₂.vel)
    hb d eq (fun t h => lip t h _ _ _)
  have paths : EqOn y y' (Ico s T) :=
    fun t h => inj (sub_eq_zero.mp (norm_eq_zero.mp (zero t h)))
  refine ⟨paths, inj ((sub_left_inj (a := coord x)).mp ?_)⟩
  have st : s ≤ T := by
    rw [← hT]
    exact le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg _) ht.le)
  have he : coord z - coord x = coord z' - coord x := by
    rw [h₁.terminal, h₂.terminal]
    apply integral_ext st
    intro t h
    dsimp only
    rw [paths h]
  exact he

end Law

namespace Global
variable {E I Q Y A : Type*} [MeasurableSpace A]
    {T : ℝ} {J n : ℕ} {m : Mesh} {V : ℝ} {allow : A → Prop}
    {D : Slab E Y I A (Segment A) Q} {P : Arcs E Y A (Segment A) UnitTime}
    {L : Law E Y A}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

/-- Construct a full-time solution for every measurable input. -/
theorem solves (H : Calendar D P L J m T) (h : D.Integrated P volume J m V)
    (hn : n ≤ J) (x : Y) (u : Input allow) :
    L.Solves D.coord (first T m n) T x u (path D P T m n x u) (arrival D T m n x u) := by
  let s := first T m n
  have hend : start s m.τ n = T := by simp [s, start, first]
  refine ⟨?_, ?_, fun r hr => path_ode H h hn x u r hr.1 hr.2, arrival_ode H h hn x u⟩
  · have e := IntervalIntegrable.trans_iterate (a := start s m.τ) (n := n)
      (fun k hk => integrable_cell m.time_pos k (fun r => (integrand D P L T m n x u r).1)
        (velocity_integrable H h hn x u k hk))
    rw [start_zero, hend] at e
    exact e
  · have e : ∀ k < n, Integrable
        (fun t => (integrand D P L T m n x u (time s m.τ k t)).2) := by
      intro k hk
      dsimp only [s]
      simp_rw [at_time H hn x u k hk]
      exact (h.integrable _ (by omega) _ _).snd
    have h' := IntervalIntegrable.trans_iterate (a := start s m.τ) (n := n)
      (fun k hk => integrable_cell m.time_pos k (fun r => (integrand D P L T m n x u r).2)
        (e k hk))
    rw [start_zero, hend] at h'
    exact h'

omit [CompleteSpace E] [InnerProductSpace ℝ E] [NormedAddCommGroup E] in
theorem calendar_cover (H : Calendar D P L J m T) (hn : n ≤ J)
    (r : ℝ) (hr : r ∈ Ico (first T m n) T) :
    ∃ l < J, ∃ t, ∀ y a, L.pair r y a = P.field l t y a := by
  have hend : start (first T m n) m.τ n = T := by simp [start, first]
  obtain ⟨k, hk, t, he⟩ := Clock.cover m.time_pos hr.1 (show r < start (first T m n) m.τ n
    by rw [hend]; exact hr.2)
  refine ⟨n-(k+1), by omega, t, ?_⟩
  intro y a
  rw [H.localLaw _ (by omega), he, time, start, first, Nat.cast_sub hk, Nat.cast_succ]
  congr 1
  ring

/-- Equality with the continuum infimum. No equality of values,
identification of exact optimizers or uniqueness of curves is assumed. -/
theorem continuum_value (H : Calendar D P L J m T) (h : D.Integrated P volume J m V)
    (inj : Function.Injective D.coord) (hi : D.Inward P J m (valid allow))
    (small : 2*m.L*m.τ ≤ 1) (hn : n ≤ J) (x : Y) :
    L.value D.coord D.exact.terminal allow (first T m n) T x =
      value D P L T m allow n x := by
  let s := first T m n
  have st : s ≤ T := sub_le_self _ (mul_nonneg (Nat.cast_nonneg _) m.time_pos.le)
  have hend : start s m.τ n = T := by simp [start, first, s]
  have bound : ∀ t ∈ Ico s T, ∀ y a, ‖L.b t y a‖ ≤ V := by
    intro t ht y a
    obtain ⟨l, hl, v, hv⟩ := calendar_cover H hn t ht
    change ‖(L.pair t y a).1‖ ≤ V
    rw [hv]
    exact (Slab.Integrated.components (h.bound l hl v y a)).1
  have lip : ∀ t ∈ Ico s T, ∀ y z a,
      ‖L.b t y a - L.b t z a‖ ≤ m.L * ‖D.coord y - D.coord z‖ := by
    intro t ht y z a
    obtain ⟨l, hl, v, hv⟩ := calendar_cover H hn t ht
    change ‖(L.pair t y a - L.pair t z a).1‖ ≤ _
    rw [hv, hv]
    exact (Slab.Integrated.components (hi.fieldLip l hl v y z a)).1
  unfold Law.value value
  apply congrArg sInf
  ext w
  constructor
  · rintro ⟨u, y, z, hy, rfl⟩
    obtain ⟨paths, endpoint⟩ := (solves H h hn x u).unique inj m.time_pos hend
      m.lip_nonneg small h.speed bound lip hy
    refine ⟨u, ?_⟩
    rw [travel, endpoint]
    apply congrArg (fun q => q + D.exact.terminal z)
    apply integral_ext st
    intro t ht
    dsimp only [integrand, Law.pair]
    rw [paths ht]
  · rintro ⟨u, rfl⟩
    exact ⟨u, _, _, solves H h hn x u, rfl⟩

/-- Conic slab theorem relative to the *grid-independent* measured-control
infimum. The initial progress is `T - nτ`, with `T = Jτ`. -/
theorem conic_error [Fintype Q] [Nonempty Q]
    [Nonempty (Segment A)] [Nonempty (Subtype (valid allow))]
    (H : Calendar D P L J m T) (h : D.Integrated P volume J m V)
    (inj : Function.Injective D.coord)
    (hd : D.Discretization J m) (hi : D.Inward P J m (valid allow))
    (small : 2*m.L*m.τ ≤ 1) (hT : (J:ℝ) * m.τ = T)
    (n : ℕ) (hn : n ≤ J) (i : I) :
    |(D.scheme m).sweep n i -
      L.value D.coord D.exact.terminal allow (T - n*m.τ) T (D.node i)| ≤
      (1 + m.G) * Real.exp (m.L * T) * (1 + T * (2 * m.C + 1)) *
        (m.τ + m.h ^ 2 / m.τ + m.h / Real.sqrt m.τ + m.η) := by
  change |(D.scheme m).sweep n i -
    L.value D.coord D.exact.terminal allow (first T m n) T (D.node i)| ≤ _
  rw [continuum_value H h inj hi small hn]
  exact strict_slab_error H h hd hi small hT n hn i

end Global
end Conic
