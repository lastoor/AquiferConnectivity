import ConicImprove.LiftComparison
import Conic.Scaling

/-!
# Error against the grid-independent strict-control infimum

The only alteration to the old slab theorem is the support list in
place of a point net, and one additional τ in the explicit estimate.
This is still a forward slab, not a first-exit or obstacle solver.
-/

noncomputable section
namespace Conic.Lift
open MeasureTheory Clock
variable {E I Q Y A C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {D : Slab E Y I A C Q} {J n : ℕ} {m : Mesh} {B T : ℝ}

def budget (m : Mesh) (T : ℝ) := (1+m.G)*Real.exp (m.L*T)

theorem budget_pos (m : Mesh) (T : ℝ) : 0 < budget m T :=
  mul_pos (add_pos_of_pos_of_nonneg zero_lt_one m.terminal_nonneg) (Real.exp_pos _)

theorem budget_le (m : Mesh) {T : ℝ} (hT : 0 ≤ T) : budget m T ≤ m.prefactor T := by
  apply le_mul_of_one_le_right (budget_pos m T).le
  exact le_add_of_nonneg_right (mul_nonneg hT (by have := m.rem_nonneg; positivity))

theorem diagonal (m : Mesh) (n : ℕ) (ht : (n:ℝ)*m.τ ≤ T) :
    m.penalty n (radius m) ≤ m.prefactor T * (m.rate + m.τ) := by
  have hT := (mul_nonneg (Nat.cast_nonneg n) m.time_pos.le).trans ht
  have h : m.slope n ≤ m.prefactor T :=
    (le_add_of_nonneg_left zero_le_one).trans ((m.gronwall n ht).trans (budget_le m hT))
  calc
    _ = m.penalty n m.ρ + m.slope n * m.τ := by unfold radius Mesh.penalty; ring
    _ ≤ _ := by rw [mul_add]; exact add_le_add (m.diagonal n ht) (mul_le_mul_of_nonneg_right h m.time_pos.le)

/-- Existence of exact support minimizers follows from the same compact
physical graph as the old integrated theorem. No continuity in the
control parameter itself is needed. -/
theorem score_min [Nonempty A] {f : A → E × ℝ} (hf : IsCompact (Set.range f))
    (B : ℝ) (p : E) : ∃ a, ∀ a',
      score B p (f a).1 (f a).2 ≤ score B p (f a').1 (f a').2 := by
  have hc : Continuous (fun x : E × ℝ => score B p x.1 x.2) :=
    (continuous_snd.add (continuous_const.mul (continuous_fst.norm.pow 2))).add
      (continuous_const.inner continuous_fst)
  obtain ⟨w, ⟨a, rfl⟩, ha⟩ := hf.exists_isMinOn (Set.range_nonempty _) hc.continuousOn
  exact ⟨a, fun a' => ha (Set.mem_range_self a')⟩

/-- A list can be selected independently for each frozen graph before
the reverse sweep. This proves existence, not a cost bound for finding
the minimizer. Choices outside the computational layers never matter. -/
theorem list_exists [Nonempty A] {f : ℕ → I → A → E × ℝ}
    (h : ∀ n < J, ∀ i, IsCompact (Set.range (f n i))) (B : ℝ) (grid : Q → E) :
    ∃ rep : ℕ → I → Q → A, ∀ n < J, ∀ i q a,
      score B (grid q) (f n i (rep n i q)).1 (f n i (rep n i q)).2 ≤
      score B (grid q) (f n i a).1 (f n i a).2 := by
  classical
  let rep := fun (n : ℕ) (i : I) (q : Q) =>
    if hn : n < J then Classical.choose (score_min (h n hn i) B (grid q))
    else Classical.arbitrary A
  refine ⟨rep, ?_⟩
  intro n hn i q a
  simp only [rep, dif_pos hn]
  exact Classical.choose_spec (score_min (h n hn i) B (grid q)) a

variable [Fintype Q] [Nonempty Q]

/-- Generic two-sided coupling with a chosen error potential. -/
def Compatible (S : Scheme I Q) (X : Exact Y C) (P : ℕ → I → Y → ℝ)
    (n : ℕ) (i : I) (x : Y) : Prop :=
  let future := fun q c => (S.kernel n i q).avg (fun j => P n j (X.move n x c))
  (∀ q, ∃ c, X.cost n x c - S.cost n i q + future q c ≤ P (n+1) i x) ∧
  (∀ c, ∃ q, S.cost n i q - X.cost n x c + future q c ≤ P (n+1) i x)

theorem bellman [Nonempty C] (S : Scheme I Q) (X : Exact Y C) (P : ℕ → I → Y → ℝ)
    (hb : X.Bounded J) (terminal : ∀ i x, |S.terminal i - X.terminal x| ≤ P 0 i x)
    (step : ∀ n < J, ∀ i x, Compatible S X P n i x)
    (n : ℕ) (hn : n ≤ J) (i : I) (x : Y) :
    |S.sweep n i - X.value n x| ≤ P n i x := by
  induction n generalizing i x with
  | zero => rw [Scheme.sweep_zero, Exact.value_zero]; exact terminal i x
  | succ n ih =>
    have prev := ih (Nat.le_of_succ_le hn)
    let R := P (n+1) i x
    obtain ⟨follow, sample⟩ := step n hn i x
    have lower : X.value (n+1) x - R ≤ S.sweep (n+1) i := by
      rw [S.sweep_succ]
      apply S.le_step
      intro q
      obtain ⟨c,hc'⟩ := follow q
      let p := S.kernel n i q
      let y := X.move n x c
      have hav : p.avg (fun j => X.value n y - S.sweep n j) ≤
          p.avg (fun j => P n j y) := by
        apply p.avg_mono
        intro j
        linarith only [(abs_le.mp (prev j y)).1]
      rw [p.avg_sub, p.avg_const] at hav
      change _ ≤ S.cost n i q + p.avg (S.sweep n)
      have exact_dp := X.value_le hb hn x c
      dsimp only [R, y, p] at *
      linarith only [hc', exact_dp, hav]
    have upper : S.sweep (n+1) i - R ≤ X.value (n+1) x := by
      apply X.le_value hb hn
      intro c
      obtain ⟨q, hc'⟩ := sample c
      let p := S.kernel n i q
      let y := X.move n x c
      have hav : p.avg (fun j => S.sweep n j - X.value n y) ≤
          p.avg (fun j => P n j y) :=
        p.avg_mono (fun j => (abs_le.mp (prev j y)).2)
      rw [p.avg_sub, p.avg_const] at hav
      have step := S.step_le n (S.sweep n) i q
      rw [S.sweep_succ]
      dsimp only [R, y, p, Scheme.candidate] at *
      linarith only [hc', step, hav]
    dsimp only [R] at upper lower
    exact abs_le.mpr ⟨by linarith only [lower], by linarith only [upper]⟩

/-- Bellman induction at arbitrary offsets; no smoothness, uniqueness
or attainment of the continuum optimum is used. -/
theorem compare [Nonempty C] (hc : D.Dynamics J m) (hd : Geometry D J m)
    (hv : Covers D J m B) (hb : D.exact.Bounded J)
    (slope : ∀ l < J, m.slope l ≤ B) (n : ℕ) (hn : n ≤ J) (i : I) (x : Y) :
    |(D.scheme m).sweep n i - D.exact.value n x| ≤
      m.penalty n (rad (radius m) (D.site i - D.coord x)) := by
  apply bellman (D.scheme m) D.exact
    (fun l j y => m.penalty l (rad (radius m) (D.site j - D.coord y))) hb _ _ n hn i x
  · intro j y
    simp only [Mesh.penalty, m.slope_zero, m.offset_zero, add_zero]
    exact (hc.terminal (D.node j) y).trans
      (mul_le_mul_of_nonneg_left (norm_le_rad _ _) m.terminal_nonneg)
  · intro l hl j y
    exact coupled hc hd hv hl (slope l hl) j y

theorem uniform_error [Nonempty C] (hc : D.Dynamics J m) (hd : Geometry D J m)
    (hv : Covers D J m B) (hb : D.exact.Bounded J) (hB : budget m T ≤ B)
    (hT : (J:ℝ)*m.τ ≤ T) (n : ℕ) (hn : n ≤ J) (i : I) :
    |(D.scheme m).sweep n i - D.exact.value n (D.node i)| ≤
      m.prefactor T * (m.rate + m.τ) := by
  have time : ∀ l ≤ J, (l:ℝ)*m.τ ≤ T := fun l hl =>
    (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hl) m.time_pos.le).trans hT
  have hs : ∀ l < J, m.slope l ≤ B := fun l hl =>
    (le_add_of_nonneg_left zero_le_one).trans ((m.gronwall l (time l hl.le)).trans hB)
  have e := compare hc hd hv hb hs n hn i (D.node i)
  rw [Slab.site, sub_self, rad_zero (radius_pos m)] at e
  exact e.trans (diagonal m n (time n hn))

variable [MeasurableSpace A] [CompleteSpace E] {V : ℝ} {allow : A → Prop}
    {D' : Slab E Y I A (Segment A) Q} {P : Arcs E Y A (Segment A) UnitTime}
    {L : Law E Y A}

/-- The reference value is the infimum over *all* strict measurable
inputs and integral paths of the physical law, not the discrete model. -/
theorem conic_error [Nonempty (Segment A)] [Nonempty (Subtype (valid allow))]
    (H : Global.Calendar D' P L J m T) (h : D'.Integrated P volume J m V)
    (inj : Function.Injective D'.coord) (hd : Geometry D' J m)
    (hv : Covers D' J m B) (hB : budget m T ≤ B)
    (hi : D'.Inward P J m (valid allow))
    (small : 2*m.L*m.τ ≤ 1) (hT : (J:ℝ)*m.τ = T)
    (n : ℕ) (hn : n ≤ J) (i : I) :
    |(D'.scheme m).sweep n i -
      L.value D'.coord D'.exact.terminal allow (T - n*m.τ) T (D'.node i)| ≤
      m.prefactor T * (m.rate + m.τ) := by
  change |(D'.scheme m).sweep n i -
    L.value D'.coord D'.exact.terminal allow (Global.first T m n) T (D'.node i)| ≤ _
  rw [Global.continuum_value H h inj hi small hn, Global.value_eq H h _ hn,
    h.strict_eq hi small n hn]
  exact uniform_error h.dynamics hd hv h.bounded hB hT.le n hn i

end Conic.Lift
