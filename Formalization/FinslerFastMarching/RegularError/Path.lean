import RegularError.Arc
import RegularError.Estimate

/-!
# The regular error theorem for the actual continuum exit distance

The value is the infimum of sums of interval integrals ∫ F(γ, γ') over
arbitrary finite piecewise C¹ paths in the body, ending on the absorbing
boundary. Infima are used: no existence of an optimal path is postulated.
We prove that this definition yields the quadratic-test viscosity solution
needed by the numerical estimate.
-/

namespace Finsler.RegularError
open Set MeasureTheory
noncomputable section
variable {D : Domain} {x y : E}

def lineArc (hx : x ∈ D.body) (hy : y ∈ D.body) : Arc D where
  γ := fun t => x + t • (y-x)
  vel := fun _ => y-x
  mem := by
    intro t ht
    apply D.convex.segment_subset hx hy
    rw [segment_eq_image']
    exact ⟨t, ht, rfl⟩
  deriv := by
    intro t _
    simpa only [one_smul] using (((hasDerivAt_id' t).smul_const (y-x)).const_add x)
  vel_cont := continuousOn_const

theorem line_start (hx : x ∈ D.body) (hy : y ∈ D.body) : (lineArc hx hy).γ 0 = x :=
  by simp [lineArc]

theorem line_end (hx : x ∈ D.body) (hy : y ∈ D.body) : (lineArc hx hy).γ 1 = y :=
  by simp [lineArc]

namespace Gauge
variable (Q : Gauge D)

theorem line_density (hx : x ∈ D.body) (hy : y ∈ D.body) (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) :
    Q.density (lineArc hx hy) t ≤ Q.fare x y := by
  have hp := (lineArc hx hy).mem t ht
  apply le_min
  · exact Q.upper _ hp (y-x)
  · have h1 := (abs_le.mp (Q.spatial _ hp x hx (y-x))).2
    have h2 : ‖(lineArc hx hy).γ t - x‖ ≤ ‖y-x‖ := by
      change ‖x + t • (y-x) - x‖ ≤ _
      rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg ht.1]
      exact mul_le_of_le_one_left (norm_nonneg _) ht.2
    have h3 := mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left h2 Q.Lnn) (norm_nonneg (y-x))
    change Q.F ((lineArc hx hy).γ t) (y-x) ≤ _
    linarith only [h1, h3]

theorem line_length (hs : Q.Subadditive) (hx : x ∈ D.body) (hy : y ∈ D.body) :
    Q.length (lineArc hx hy) ≤ Q.fare x y := by
  have hint : IntervalIntegrable (Q.density (lineArc hx hy)) volume 0 1 := by
    apply ContinuousOn.intervalIntegrable
    rw [uIcc_of_le zero_le_one]
    exact Q.density_cont hs _
  have h := intervalIntegral.integral_mono_on (g := fun _ => Q.fare x y)
    zero_le_one hint intervalIntegrable_const (Q.line_density hx hy)
  simpa only [length, intervalIntegral.integral_const, sub_zero, one_smul] using h

/-- A piecewise C¹ escape path, recording its start and Finsler length.
All arcs remain in the closed body; after the last arc the endpoint is
in the body and not in the interior. The degenerate path on the entire
exterior implements the zero extension. -/
inductive Journey : E → ℝ → Prop
  | stop (x : E) (he : x ∉ D.inside) : Journey x 0
  | join (P : Arc D) (hi : P.γ 0 ∈ D.inside) {c : ℝ}
      (tail : Journey (P.γ 1) c) : Journey (P.γ 0) (Q.length P + c)

/-- The infimum of the actual continuum action to the boundary. -/
def pathValue (x : E) : ℝ := sInf {c | Q.Journey x c}

theorem poly_le_path (hs : Q.Subadditive) {c : ℝ} (h : Q.Journey x c) :
    Q.polyValue x ≤ c := by
  induction h with
  | stop x he => exact (Q.poly_zero he).le
  | join P _ _ ih => linarith only [Q.arc_drop hs P, ih]

theorem path_of_route (hs : Q.Subadditive) {c : ℝ} (h : Q.Route x c) :
    ∃ c', Q.Journey x c' ∧ c' ≤ c := by
  induction h with
  | stop x he => exact ⟨0, .stop x he, le_rfl⟩
  | step x y hx hy _ ih =>
    obtain ⟨c', hj, hc⟩ := ih
    let P := lineArc (D.incl hx) hy
    have hx' : P.γ 0 = x := line_start _ _
    have hy' : P.γ 1 = y := line_end _ _
    have hpath : Q.Journey x (Q.length P + c') := by
      have hp := Journey.join (Q := Q) P (hx'.symm ▸ hx) (by rw [hy']; exact hj : Q.Journey (P.γ 1) c')
      rwa [hx'] at hp
    exact ⟨_, hpath, add_le_add (Q.line_length hs _ _) hc⟩

theorem pathValue_eq_polyValue (hs : Q.Subadditive) : Q.pathValue = Q.polyValue := by
  funext x
  have hb : BddBelow {c | Q.Journey x c} := ⟨Q.polyValue x, fun _ h => Q.poly_le_path hs h⟩
  have hn : {c | Q.Journey x c}.Nonempty := by
    obtain ⟨c, hc⟩ := Q.tickets_ne x
    obtain ⟨c', h, _⟩ := Q.path_of_route hs hc
    exact ⟨c', h⟩
  apply le_antisymm
  · apply le_csInf (Q.tickets_ne x)
    intro c hc
    obtain ⟨c', h, h'⟩ := Q.path_of_route hs hc
    exact (csInf_le hb h).trans h'
  · exact le_csInf hn fun _ h => Q.poly_le_path hs h

/-- The viscosity contacts and Lipschitz estimates follow from the path
integral representation, not as additional inputs to the main theorem. -/
theorem path_viscosity (hs : Q.Subadditive) : Viscosity Q Q.pathValue := by
  rw [Q.pathValue_eq_polyValue hs]
  exact Q.poly_viscosity hs

end Gauge

variable {Q : Gauge D} {I A : Type*} [Fintype I] {G : Grid D I A} {U : I → ℝ}

/-- Regular theorem (3) with continuum action written out in `Gauge.pathValue`. -/
theorem path_error (s : G.Solves Q U) (hs : Q.Subadditive)
    {ε : ℝ} (he : 0 < ε) (i : I) (hi : G.active i) :
    |U i - Q.pathValue (G.pos i)| ≤ Q.M * G.δ +
      (Q.M ^ 2 / 2 + Q.L * Q.M ^ 2 * D.r / Q.m) * ε +
      (Real.sqrt 3 * Q.M * D.r / (2 * Q.m)) * G.δ / ε :=
  error s (Q.path_viscosity hs) he i hi

theorem path_optimized (s : G.Solves Q U) (hs : Q.Subadditive) (i : I) (hi : G.active i) :
    |U i - Q.pathValue (G.pos i)| ≤ Q.M * G.δ + 2 * Real.sqrt
      ((Q.M ^ 2 / 2 + Q.L * Q.M ^ 2 * D.r / Q.m) *
        (Real.sqrt 3 * Q.M * D.r / (2 * Q.m) * G.δ)) :=
  optimized s (Q.path_viscosity hs) i hi

end
end Finsler.RegularError
