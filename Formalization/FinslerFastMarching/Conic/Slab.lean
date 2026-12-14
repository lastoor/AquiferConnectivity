import Conic.Comparison

/-!
# The normalized conic slab theorem

`E` is the ambient real inner product space of the transverse embedding,
`Y` the transverse state, `I` a node, `A` a frozen normalized control,
`C` a whole one-slab control and `Q` a finite candidate index. The
three read vertices in `Triangle` implement transverse dimension two.
Time in this file is progress, not travel time. A control at physical
progress `s_j` is indexed by `n = J-j-1`.
-/

noncomputable section
namespace Conic
variable {E I Q Y A C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

structure Slab (E Y I A C Q : Type*) where
  exact : Exact Y C
  coord : Y → E
  node : I → Y
  b : ℕ → Y → A → E
  ell : ℕ → Y → A → ℝ
  represented : ℕ → I → Q → A
  point : ℕ → I → Q → E
  kernel : ℕ → I → Q → Triangle I

namespace Slab
variable (D : Slab E Y I A C Q)

def site (i : I) := D.coord (D.node i)

def euler (m : Mesh) (n : ℕ) (x : Y) (a : A) :=
  D.coord x + m.τ • D.b n x a

/-- Formula (3): stage cost plus barycentric interpolation at the
retracted departure point. -/
def scheme (m : Mesh) : Scheme I Q where
  terminal i := D.exact.terminal (D.node i)
  cost n i q := m.τ * D.ell n (D.node i) (D.represented n i q)
  kernel := D.kernel

/-- Local hypotheses on the flow within a single interval, not on a
solution of the Bellman equations. A constant-control trajectory is
sufficient for `realize`; the average of an arbitrary control works for
`average`. The latter costs only *one-sided* Jensen consistency. -/
structure Dynamics (J : ℕ) (m : Mesh) : Prop where
  terminal : ∀ x y,
    |D.exact.terminal x - D.exact.terminal y| ≤ m.G * ‖D.coord x - D.coord y‖
  driftLip : ∀ n < J, ∀ x y a,
    ‖D.b n x a - D.b n y a‖ ≤ m.L * ‖D.coord x - D.coord y‖
  costLip : ∀ n < J, ∀ x y a,
    |D.ell n x a - D.ell n y a| ≤ m.L * ‖D.coord x - D.coord y‖
  realize : ∀ n < J, ∀ x a, ∃ c,
    ‖D.coord (D.exact.move n x c) - D.euler m n x a‖ ≤ m.C * m.τ ^ 2 ∧
    D.exact.cost n x c - m.τ * D.ell n x a ≤ m.C * m.τ ^ 2
  average : ∀ n < J, ∀ x c, ∃ a,
    ‖D.coord (D.exact.move n x c) - D.euler m n x a‖ ≤ m.C * m.τ ^ 2 ∧
    m.τ * D.ell n x a - D.exact.cost n x c ≤ m.C * m.τ ^ 2

/-- Occurrence of a cost in the net is physical-pair approximation.
`bias` can be discharged using `Triangle.chart_bias` on each chart.
`retract` asks for a first-order retraction, not a zero curvature error. -/
structure Discretization (J : ℕ) (m : Mesh) : Prop where
  net : ∀ n < J, ∀ i a, ∃ q,
    ‖D.b n (D.node i) (D.represented n i q) - D.b n (D.node i) a‖ +
    |D.ell n (D.node i) (D.represented n i q) - D.ell n (D.node i) a| ≤ m.η
  triangle : ∀ n < J, ∀ i q k,
    ‖D.site ((D.kernel n i q).vertex k) - D.point n i q‖ ≤ m.h
  bias : ∀ n < J, ∀ i q,
    ‖(D.kernel n i q).mean D.site - D.point n i q‖ ≤ m.C * m.h ^ 2
  retract : ∀ n < J, ∀ i q,
    ‖D.point n i q - D.euler m n (D.node i) (D.represented n i q)‖ ≤ m.C * m.τ ^ 2

omit [InnerProductSpace ℝ E] in
theorem gap_triangle (a b c : E) : ‖a-c‖ ≤ ‖a-b‖ + ‖b-c‖ := by
  simpa only [dist_eq_norm] using dist_triangle a b c

variable {D} {J : ℕ} {m : Mesh}

/-- Deterministic part of a one-step coupling. The triangle noise
itself is handled by `Triangle.avg_rad`, not by this inequality. -/
theorem Discretization.advance (hd : D.Discretization J m) (hc : D.Dynamics J m)
    {n : ℕ} (hn : n < J) (i : I) (x : Y) (q : Q) (c : C) (a : A)
    (near : ‖D.b n (D.node i) (D.represented n i q) - D.b n (D.node i) a‖ ≤ m.η)
    (flow : ‖D.coord (D.exact.move n x c) - D.euler m n x a‖ ≤ m.C * m.τ ^ 2) :
    Advance m (D.kernel n i q) D.site (D.site i - D.coord x) (D.coord (D.exact.move n x c)) := by
  refine ⟨⟨D.point n i q, hd.triangle n hn i q⟩, ?_⟩
  let a' := D.represented n i q
  have vel : ‖D.b n (D.node i) a' - D.b n x a‖ ≤
      m.η + m.L * ‖D.site i - D.coord x‖ :=
    (gap_triangle _ (D.b n (D.node i) a) _).trans
      (add_le_add near (hc.driftLip n hn (D.node i) x a))
  have eu : ‖D.euler m n (D.node i) a' - D.euler m n x a‖ ≤
      ‖D.site i - D.coord x‖ + m.τ * (m.η + m.L * ‖D.site i - D.coord x‖) := by
    rw [euler, euler, add_sub_add_comm, ← smul_sub]
    apply (norm_add_le _ _).trans
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg m.time_pos.le]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left vel m.time_pos.le)
  have a₁ := gap_triangle ((D.kernel n i q).mean D.site) (D.point n i q)
    (D.coord (D.exact.move n x c))
  have a₂ := gap_triangle (D.point n i q) (D.euler m n (D.node i) a')
    (D.coord (D.exact.move n x c))
  have a₃ := gap_triangle (D.euler m n (D.node i) a') (D.euler m n x a)
    (D.coord (D.exact.move n x c))
  rw [norm_sub_rev] at flow
  rw [Mesh.κ, Mesh.defect]
  dsimp only [a'] at eu a₂ a₃
  linarith only [a₁, a₂, a₃, eu, flow, hd.bias n hn i q, hd.retract n hn i q]

theorem coupling (hc : D.Dynamics J m) (hd : D.Discretization J m) :
    Coupling J m (D.scheme m) D.exact D.site D.coord := by
  have hh := mul_nonneg m.rem_nonneg (sq_nonneg m.h)
  have ht := mul_nonneg m.rem_nonneg (sq_nonneg m.τ)
  have hη := mul_nonneg m.time_pos.le m.net_nonneg
  refine ⟨fun i x => hc.terminal (D.node i) x, ?_, ?_⟩
  · intro n hn i x q
    let a := D.represented n i q
    obtain ⟨c, flow, cost⟩ := hc.realize n hn x a
    refine ⟨c, hd.advance hc hn i x q c a (by simp [a, m.net_nonneg]) flow, ?_⟩
    have lip := mul_le_mul_of_nonneg_left (abs_le.mp
      (hc.costLip n hn (D.node i) x a)).1 m.time_pos.le
    dsimp only [scheme, Mesh.κ, Mesh.defect, site, a] at *
    linarith only [lip, cost, hh, ht, hη]
  · intro n hn i x c
    obtain ⟨a, flow, cost⟩ := hc.average n hn x c
    obtain ⟨q, net⟩ := hd.net n hn i a
    have vel := (le_add_of_nonneg_right (abs_nonneg _)).trans net
    have fee := (le_add_of_nonneg_left (norm_nonneg _)).trans net
    refine ⟨q, hd.advance hc hn i x q c a vel flow, ?_⟩
    have lip := mul_le_mul_of_nonneg_left
      (abs_le.mp (hc.costLip n hn (D.node i) x a)).2 m.time_pos.le
    have rep := mul_le_mul_of_nonneg_left (abs_le.mp fee).2 m.time_pos.le
    dsimp only [scheme, Mesh.κ, Mesh.defect, site] at *
    linarith only [lip, cost, rep, hh, ht]

/-- Main nodal bound for the normalized forward slab.

The horizon only needs to bound the elapsed progress `Jτ`. The exact
value is the infimum of *all* control-sequence payoffs. No discrete
optimizer, smoothness of the value or a tracking martingale estimate
is assumed. -/
theorem uniform_error [Fintype Q] [Nonempty Q] [Nonempty C]
    (hc : D.Dynamics J m) (hd : D.Discretization J m) (hb : D.exact.Bounded J)
    {T : ℝ} (hT : (J:ℝ) * m.τ ≤ T) (n : ℕ) (hn : n ≤ J) (i : I) :
    |(D.scheme m).sweep n i - D.exact.value n (D.node i)| ≤
      (1 + m.G) * Real.exp (m.L * T) * (1 + T * (2 * m.C + 1)) *
        (m.τ + m.h ^ 2 / m.τ + m.h / Real.sqrt m.τ + m.η) :=
  (coupling hc hd).error hb hT n hn i (D.node i) rfl

end Slab
end Conic
