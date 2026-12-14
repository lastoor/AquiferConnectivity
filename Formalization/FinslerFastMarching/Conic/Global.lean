import Conic.Clock

/-!
# One measurable control on the entire physical progress interval

The infimum is over arbitrary measurable functions of a real argument,
not just constant or sampled controls. The integral is with respect to
unscaled progress on `[T-nτ,T]`. The chosen trajectories are supplied as
normalized integral curves, not presumed smooth.
-/

noncomputable section
namespace Conic
open MeasureTheory Clock

namespace Exact
variable {Y C : Type*} (X : Exact Y C)

/-- Physical states at increasing progress, starting with n layers left. -/
def walk (n : ℕ) (x : Y) (a : ℕ → C) : ℕ → Y
  | 0 => x
  | k+1 => X.move (n-(k+1)) (walk n x a k) (a k)

theorem walk_tail (n : ℕ) (x : Y) (a : ℕ → C) (k : ℕ) :
    X.walk (n+1) x a (k+1) = X.walk n (X.move n x (a 0)) (fun l => a (l+1)) k := by
  induction k with
  | zero => simp only [walk, Nat.add_sub_cancel]
  | succ k ih =>
    rw [walk, ih, walk]
    simp only [Nat.add_sub_add_right]

theorem sum_cost (n : ℕ) (x : Y) (a : ℕ → C) :
    X.payoff n x a =
      (∑ k ∈ Finset.range n, X.cost (n-(k+1)) (X.walk n x a k) (a k)) +
        X.terminal (X.walk n x a n) := by
  induction n generalizing x a with
  | zero => simp [walk, payoff]
  | succ n ih =>
    rw [payoff, ih, Finset.sum_range_succ']
    simp only [walk_tail, Nat.add_sub_add_right, Nat.add_sub_cancel,
      show X.walk (n+1) x a 0 = x from rfl]
    ring

end Exact

/-- A physical law in progress coordinates. `F s x q v` is only used
at `q=1` and on the velocities allowed by the normalized control set. -/
structure Law (E Y A : Type*) where
  b : ℝ → Y → A → E
  F : ℝ → Y → ℝ → E → ℝ

namespace Law
variable {E Y A : Type*}
def pair (L : Law E Y A) (s : ℝ) (x : Y) (a : A) :=
  (L.b s x a, L.F s x 1 (L.b s x a))
end Law

namespace Global
variable {E I Q Y A : Type*} [MeasurableSpace A]
    {T : ℝ} {J n : ℕ} {m : Mesh} {V : ℝ} {allow : A → Prop}
    {D : Slab E Y I A (Segment A) Q} {P : Arcs E Y A (Segment A) UnitTime}
    {L : Law E Y A}

/-- The physical law used by the integral curves agrees with the frozen
law used by the finite update at every starting layer. -/
structure Calendar (D : Slab E Y I A (Segment A) Q) (P : Arcs E Y A (Segment A) UnitTime)
    (L : Law E Y A) (J : ℕ) (m : Mesh) (T : ℝ) : Prop where
  control : ∀ c t, P.control c t = c.val t
  prior : ∀ t, P.prior t = Set.Iio t
  atStart : ∀ l < J, ∀ x a, D.pair l x a = L.pair (T - ((l:ℝ)+1) * m.τ) x a
  localLaw : ∀ l < J, ∀ t x a, P.field l t x a =
      L.pair (m.τ * t.val + (T - ((l:ℝ)+1) * m.τ)) x a

def first (T : ℝ) (m : Mesh) (n : ℕ) := T - (n:ℝ) * m.τ

def actions (T : ℝ) (m : Mesh) (n : ℕ) (u : Input allow) (k : ℕ) :=
  (Clock.split (first T m n) m.τ u k).val

/-- A single trajectory on the half-open real interval. Its endpoint is
`arrival`. The harmless extension outside the interval is not evaluated
by the objective (a single endpoint has zero Lebesgue mass). -/
def path (D : Slab E Y I A (Segment A) Q) (P : Arcs E Y A (Segment A) UnitTime)
    (T : ℝ) (m : Mesh) (n : ℕ) (x : Y) (u : Input allow) : ℝ → Y :=
  paste (first T m n) m.τ fun k =>
    P.state (n-(k+1)) (D.exact.walk n x (actions T m n u) k) (actions T m n u k)

def arrival (D : Slab E Y I A (Segment A) Q) (T : ℝ) (m : Mesh) (n : ℕ) (x : Y)
    (u : Input allow) := D.exact.walk n x (actions T m n u) n

def integrand (D : Slab E Y I A (Segment A) Q) (P : Arcs E Y A (Segment A) UnitTime)
    (L : Law E Y A) (T : ℝ) (m : Mesh) (n : ℕ) (x : Y) (u : Input allow) (r : ℝ) :=
  L.pair r (path D P T m n x u r) (u.val r)

/-- The actual integral of F(1,v) plus terminal data at the endpoint. -/
def travel (D : Slab E Y I A (Segment A) Q) (P : Arcs E Y A (Segment A) UnitTime)
    (L : Law E Y A) (T : ℝ) (m : Mesh) (n : ℕ) (x : Y) (u : Input allow) : ℝ :=
  (∫ r in first T m n..T, (integrand D P L T m n x u r).2) +
    D.exact.terminal (arrival D T m n x u)

def value (D : Slab E Y I A (Segment A) Q) (P : Arcs E Y A (Segment A) UnitTime)
    (L : Law E Y A) (T : ℝ) (m : Mesh) (allow : A → Prop) (n : ℕ) (x : Y) :=
  sInf (Set.range (travel D P L T m n x (allow := allow)))

theorem at_time (H : Calendar D P L J m T) (hn : n ≤ J) (x : Y) (u : Input allow)
    (k : ℕ) (hk : k < n) (t : UnitTime) :
    integrand D P L T m n x u (time (first T m n) m.τ k t) =
      P.running (n-(k+1)) (D.exact.walk n x (actions T m n u) k)
        (actions T m n u k) t := by
  have h0 : start (first T m n) m.τ k = T - ((↑(n-(k+1):ℕ) : ℝ)+1) * m.τ := by
    rw [start, first, Nat.cast_sub hk, Nat.cast_succ]
    ring
  rw [integrand, path, paste_time m.time_pos, Arcs.running,
    H.localLaw _ (by omega), H.control, ← h0]
  rfl

variable [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

theorem travel_eq (H : Calendar D P L J m T) (h : D.Integrated P volume J m V)
    (hn : n ≤ J) (x : Y) (u : Input allow) :
    travel D P L T m n x u = D.exact.payoff n x (actions T m n u) := by
  let a := actions T m n u
  let f := fun r => (integrand D P L T m n x u r).2
  have cell : ∀ k < n,
      (fun t => f (time (first T m n) m.τ k t)) =
        fun t => (P.running (n-(k+1)) (D.exact.walk n x a k) (a k) t).2 := by
    intro k hk
    funext t
    exact congrArg Prod.snd (at_time H hn x u k hk t)
  have ints : ∀ k < n, Integrable (fun t => f (time (first T m n) m.τ k t)) := by
    intro k hk
    rw [cell k hk]
    exact (h.integrable _ (by omega) _ _).snd
  have partition := integral_partition m.time_pos f n ints
  have end_time : start (first T m n) m.τ n = T := by simp [first, start]
  rw [end_time] at partition
  rw [travel, Exact.sum_cost]
  apply congrArg (fun z => z + D.exact.terminal (arrival D T m n x u))
  refine partition.trans (Finset.sum_congr rfl ?_)
  intro k hk
  have hk' := Finset.mem_range.mp hk
  rw [cell k hk', smul_eq_mul]
  exact (h.endpoint_split (n := n-(k+1)) (by omega) (D.exact.walk n x a k) (a k)).2.symm

/-- No loss from writing the measurable-control problem as a finite
sequence of measurable segments. Both inclusions are constructive. -/
theorem value_eq (H : Calendar D P L J m T) (h : D.Integrated P volume J m V)
    (allow : A → Prop) (hn : n ≤ J) (x : Y) :
    value D P L T m allow n x = (D.exact.restrict (valid allow)).value n x := by
  have eq : ∀ u : Input allow, travel D P L T m n x u =
      (D.exact.restrict (valid allow)).payoff n x (Clock.split (first T m n) m.τ u) := by
    intro u
    rw [travel_eq H h hn, Exact.restrict_payoff]
    rfl
  unfold value Exact.value
  apply congrArg sInf
  ext z
  constructor
  · rintro ⟨u, rfl⟩
    exact ⟨Clock.split _ _ u, (eq u).symm⟩
  · rintro ⟨a, rfl⟩
    refine ⟨glue (first T m n) m.τ a, ?_⟩
    rw [eq, split_glue m.time_pos]

/-- Main theorem for one measurable strict-cone control in real progress
time. The displayed value is an integral infimum, not a recursion. -/
theorem strict_slab_error [Fintype Q] [Nonempty Q]
    [Nonempty (Segment A)] [Nonempty (Subtype (valid allow))]
    (H : Calendar D P L J m T) (h : D.Integrated P volume J m V)
    (hd : D.Discretization J m) (hi : D.Inward P J m (valid allow))
    (small : 2 * m.L * m.τ ≤ 1) (hT : (J:ℝ) * m.τ = T)
    (n : ℕ) (hn : n ≤ J) (i : I) :
    |(D.scheme m).sweep n i - value D P L T m allow n (D.node i)| ≤
      (1 + m.G) * Real.exp (m.L * T) * (1 + T * (2 * m.C + 1)) *
        (m.τ + m.h ^ 2 / m.τ + m.h / Real.sqrt m.τ + m.η) := by
  rw [value_eq H h _ hn]
  exact h.strict_error hd hi small hT.le n hn i

end Global
end Conic
