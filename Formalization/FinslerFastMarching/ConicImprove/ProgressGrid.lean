import ConicImprove.ProgressRegularity
import ConicImprove.ProgressODE

/-!
# A turning 3-D conic example in the strict measurable-control theorem

There is no assumed solution map. Banach contraction constructs each
short integral trajectory for each measurable input. The state variable
is (x,y); physical position on layer σ is (x,y,σ−xy). The mesh is the
infinite Cartesian lattice in this chart, with a finite action set at
each visited node. There is no lateral wall or point target.
-/
noncomputable section
namespace Conic.Progress.Saddle
open MeasureTheory Set Clock
open scoped BoundedContinuousFunction

abbrev I := Wind.I
local instance diskBorel : BorelSpace A := Subtype.borelSpace {a : Y | ‖a‖ ≤ 1}

structure Step (m : Mesh) : Prop where
  lip : 7 ≤ m.L
  small : 2*m.L*m.τ ≤ 1

structure Setup (m : Mesh) (G : Y → ℝ) (J : ℕ) : Prop extends Step m where
  horizon : (J:ℝ) * m.τ = 1
  remainder : m.L * (1+2) ≤ m.C
  terminal : ∀ x y, |G x-G y| ≤ m.G * ‖x-y‖
  lower : ∃ M, ∀ x, -M ≤ G x

variable {m : Mesh} {J n : ℕ} {G : Y → ℝ} {Q : Type}

theorem data_int (f : UnitTime →ᵇ Y) (c : Segment A) :
    Integrable (fun t => dataPair (f t) (c.val t)) := by
  apply (integrable_const (μ := (volume : Measure UnitTime)) (2:ℝ)).mono'
  · exact (data_cont.measurable.comp (f.continuous.measurable.prodMk c.2)).aestronglyMeasurable
  · exact Filter.Eventually.of_forall (fun _ => data_bound _ _)

def driven (c : Segment A) (t : UnitTime) (x : Y) := drift x (c.val t).val

theorem ode_bounds (h : Step m) (c : Segment A) : ODE.Bounds m (driven c) 2 :=
  ⟨h.small, by norm_num, fun _ _ => drift_bound _ _,
    fun _ x y => (drift_gap x y _).trans (mul_le_mul_of_nonneg_right h.lip (norm_nonneg _)),
    fun f => (data_int f c).fst⟩

def state (h : Step m) (x : Y) (c : Segment A) := (ode_bounds h c).curve x

def arcs (h : Step m) : Arcs Y Y A (Segment A) UnitTime where
  field _ _ := dataPair
  state _ x c := state h x c
  control c t := c.val t
  prior t := Iio t

def endpoint (h : Step m) (G : Y → ℝ) : Exact Y (Segment A) where
  terminal := G
  move _ x c := x + m.τ • ∫ t, driven c t (state h x c t)
  cost _ x c := m.τ * ∫ t, price (state h x c t) (c.val t).val

def depart (m : Mesh) (i : I) (a : A) :=
  Wind.site m i + m.τ • drift (Wind.site m i) a.val

def slab (h : Step m) (G : Y → ℝ) (rep : ℕ → I → Q → A) :
    Slab Y Y I A (Segment A) Q where
  exact := endpoint h G
  coord := id
  node := Wind.site m
  b _ x a := drift x a.val
  ell _ x a := price x a.val
  represented := rep
  point l i q := depart m i (rep l i q)
  kernel l i q := Wind.tri m (depart m i (rep l i q))

theorem calendar (h : Step m) (G : Y → ℝ) (rep : ℕ → I → Q → A) (J : ℕ) :
    Global.Calendar (slab h G rep) (arcs h) law J m 1 := by
  refine ⟨fun _ _ => rfl, fun _ => rfl, ?_, ?_⟩
  · intro l _ x a; rw [pair]; rfl
  · intro l _ t x a; rw [pair]; rfl

theorem integrated (h : Setup m G J) (rep : ℕ → I → Q → A) :
    (slab h.toStep G rep).Integrated (arcs h.toStep) volume J m 2 := by
  refine ⟨by norm_num, h.remainder, h.terminal, h.lower, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro _ _ x y a
    exact (data_gap x y a).trans (mul_le_mul_of_nonneg_right h.lip (norm_nonneg _))
  · intro _ _ t x a
    change ‖dataPair x a - dataPair x a‖ ≤ _
    rw [sub_self,norm_zero]
    exact mul_nonneg m.lip_nonneg m.time_pos.le
  · intro _ _ _ x a; exact data_bound x a
  · intro _ _ x; exact data_compact x
  · intro _ _ x; exact data_mixes x
  · intro a; exact ⟨⟨fun _ => a,measurable_const⟩,fun _ => rfl⟩
  · intro _ _ x c; exact data_int (state h.toStep x c) c
  · intro _ _ x c; exact data_int (BoundedContinuousFunction.const UnitTime x) c
  · intro _ _ x c t; exact (ode_bounds h.toStep c).solves x t
  · intro _ _ x c
    let f := state h.toStep x c
    change (x + m.τ • (∫ t, driven c t (f t)) - x,
      m.τ * ∫ t, price (f t) (c.val t).val) =
        m.τ • ∫ t, dataPair (f t) (c.val t)
    rw [add_sub_cancel_left, integral_pair (data_int f c).fst (data_int f c).snd]
    rfl

theorem inward (h : Step m) (G : Y → ℝ) (rep : ℕ → I → Q → A) (J : ℕ) :
    (slab h G rep).Inward (arcs h) J m (valid Wind.allow) := by
  constructor
  · intro _ _ _ x y a
    exact (data_gap x y a).trans (mul_le_mul_of_nonneg_right h.lip (norm_nonneg _))
  · intro c ε he he'
    let d : Segment A := ⟨Wind.inwardMap ε he he' ∘ c.val,
      (Wind.inwardMap_continuous he he').measurable.comp c.2⟩
    refine ⟨⟨d, fun t => Wind.inwardMap_allowed he he' _⟩, ?_⟩
    intro _ _ t x
    exact ⟨Wind.origin, drift_mix x _ _ (sub_add_cancel 1 ε), price_mix x (c.val t)
      Wind.origin (sub_nonneg.mpr he') he.le (sub_add_cancel 1 ε)⟩

theorem geometry (h : Step m) (G : Y → ℝ) (rep : ℕ → I → Q → A) (J : ℕ) :
    Lift.Geometry (slab h G rep) J m := by
  constructor
  · intro l _ i q k; exact Wind.tri_bound m (depart m i (rep l i q)) k
  · intro l _ i q
    change ‖(Wind.tri m (depart m i (rep l i q))).mean (Wind.site m) - depart m i (rep l i q)‖ ≤ _
    rw [Wind.tri_mean,sub_self,norm_zero]
    exact mul_nonneg m.rem_nonneg (sq_nonneg _)
  · intro l _ i q
    change ‖depart m i (rep l i q) - depart m i (rep l i q)‖ ≤ _
    rw [sub_self,norm_zero]
    exact mul_nonneg m.rem_nonneg (sq_nonneg _)

theorem discretization (h : Setup m G J) {rep : Q → A} (hn : Wind.Net m.η rep) :
    (slab h.toStep G (fun _ _ => rep)).Discretization J m := by
  have r := geometry h.toStep G (fun _ _ => rep) J
  refine ⟨?_,r.triangle,r.bias,r.retract⟩
  intro l _ i a
  obtain ⟨q,hq⟩ := hn a
  exact ⟨q,(add_le_add (drift_control (Wind.site m i) (rep q).val a.val)
    (fee_control (Wind.site m i) (rep q) a)).trans hq⟩

theorem net_error [Fintype Q] [Nonempty Q] (h : Setup m G J)
    {rep : Q → A} (hnet : Wind.Net m.η rep) (hn : n ≤ J) (i : I) :
    |((slab h.toStep G (fun _ _ => rep)).scheme m).sweep n i -
      law.value id G Wind.allow (1 - n*m.τ) 1 (Wind.site m i)| ≤ m.prefactor 1 * m.rate :=
  Global.conic_error (calendar h.toStep G (fun _ _ => rep) J)
    (integrated h (fun _ _ => rep)) Function.injective_id (discretization h hnet)
    (inward h.toStep G (fun _ _ => rep) J) h.small h.horizon n hn i

/-- A strictly conic continuum value with turning, varying velocity
and no linear progress direction on physical space. For every positive
net tolerance some *finite* action list works uniformly at all nodes. -/
theorem finite_sweep (h : Setup m G J) (hη : 0 < m.η) :
    ∃ f : Finset A, ∃ _ : Nonempty (↥f), ∀ n ≤ J, ∀ i : I,
      |((slab h.toStep G (fun _ _ (q : ↥f) => q.val)).scheme m).sweep n i -
        law.value id G Wind.allow (1 - n*m.τ) 1 (Wind.site m i)| ≤ m.prefactor 1 * m.rate := by
  obtain ⟨f,hf,hn⟩ := Wind.net_exists hη
  letI : Nonempty (↥f) := ⟨⟨hf.choose,hf.choose_spec⟩⟩
  exact ⟨f,inferInstance,fun _ h' i => net_error h hn h' i⟩

/-- Each measurable strict input has an actual integral trajectory;
the continuum infimum above does not refer to the empty set. -/
theorem trajectories (h : Setup m G J) (hn : n ≤ J) (x : Y) (u : Input Wind.allow) :
    ∃ y z, law.Solves id (1 - n*m.τ) 1 x u y z := by
  let rep : ℕ → I → Unit → A := fun _ _ _ => Wind.origin
  exact ⟨_,_,Global.solves (calendar h.toStep G rep J) (integrated h rep) hn x u⟩

end Conic.Progress.Saddle
