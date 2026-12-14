import Conic.Budget

/-!
# A two-sided Bellman comparison

The finite scheme and the exact problem need not have the same actions.
A represented action can be compared with a *constant* physical control,
whereas any exact one-slab control can be compared with a representative
of its *average*. The one-sided running-cost inequalities run in opposite
directions. This distinction permits Jensen's inequality rather than a
two-sided approximation of the integrated cost by the cost of the average.
-/

noncomputable section
namespace Conic

variable {E I Q Y C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Starting offset `z`, stochastic departure `p`, exact endpoint `x'`. -/
structure Advance (m : Mesh) (p : Triangle I) (site : I → E) (z x' : E) : Prop where
  size : ∃ point : E, ∀ k, ‖site (p.vertex k) - point‖ ≤ m.h
  drift : ‖p.mean site - x'‖ ≤ (1 + m.κ) * ‖z‖ + m.defect

theorem Advance.propagate {m : Mesh} {p : Triangle I} {site : I → E} {z x' : E}
    (h : Advance m p site z x') (n : ℕ) {costDiff : ℝ}
    (hc : costDiff ≤ m.κ * ‖z‖ + m.defect) :
    costDiff + p.avg (fun i => m.penalty n (rad m.ρ (site i - x'))) ≤
      m.penalty (n+1) (rad m.ρ z) := by
  obtain ⟨point, small⟩ := h.size
  have h₁ := p.avg_rad site point x' m.ρ_pos small
  have h₂ := rad_drift m.ρ m.κ_nonneg m.defect_nonneg h.drift
  have h₃ : p.avg (fun i => rad m.ρ (site i - x')) ≤
      (1 + m.κ) * rad m.ρ z + m.quantum := by
    rw [Mesh.quantum]
    linarith only [h₁, h₂]
  have h₄ := mul_le_mul_of_nonneg_left (norm_le_rad m.ρ z) m.κ_nonneg
  refine le_trans ?_ (m.penalty_step n (rad m.ρ z))
  simp only [Mesh.penalty, p.avg_add, p.avg_const, p.avg_scale]
  linarith only [hc, h₄, mul_le_mul_of_nonneg_left h₃ (m.slope_nonneg n)]

/-- The local coupling interface, later proved from ordinary consistency
and triangle assumptions. It contains no hypotheses on the error of the
computed or exact value functions. -/
structure Coupling (J : ℕ) (m : Mesh) (S : Scheme I Q) (X : Exact Y C)
    (site : I → E) (coord : Y → E) : Prop where
  terminal : ∀ i x, |S.terminal i - X.terminal x| ≤ m.G * ‖site i - coord x‖
  follow : ∀ n < J, ∀ i x q, ∃ c,
    Advance m (S.kernel n i q) site (site i - coord x) (coord (X.move n x c)) ∧
    X.cost n x c - S.cost n i q ≤ m.κ * ‖site i - coord x‖ + m.defect
  sample : ∀ n < J, ∀ i x c, ∃ q,
    Advance m (S.kernel n i q) site (site i - coord x) (coord (X.move n x c)) ∧
    S.cost n i q - X.cost n x c ≤ m.κ * ‖site i - coord x‖ + m.defect

namespace Coupling
variable {J : ℕ} {m : Mesh} {S : Scheme I Q} {X : Exact Y C}
    {site : I → E} {coord : Y → E} [Fintype Q] [Nonempty Q] [Nonempty C]

/-- Comparison for all pairs of current states, including different starts.
The infimum in the exact problem need not be attained. -/
theorem compare (H : Coupling J m S X site coord) (hb : X.Bounded J) :
    ∀ n ≤ J, ∀ i x,
      |S.sweep n i - X.value n x| ≤ m.penalty n (rad m.ρ (site i - coord x)) := by
  intro n hn
  induction n with
  | zero =>
    intro i x
    rw [Scheme.sweep_zero, Exact.value_zero, Mesh.penalty, m.slope_zero, m.offset_zero, add_zero]
    exact (H.terminal i x).trans (mul_le_mul_of_nonneg_left (norm_le_rad _ _) m.terminal_nonneg)
  | succ n ih =>
    intro i x
    have prev := ih (Nat.le_of_succ_le hn)
    let R := m.penalty (n+1) (rad m.ρ (site i - coord x))
    have lower : X.value (n+1) x - R ≤ S.sweep (n+1) i := by
      rw [S.sweep_succ]
      apply S.le_step
      intro q
      obtain ⟨c, adv, hc⟩ := H.follow n hn i x q
      let p := S.kernel n i q
      let y := X.move n x c
      have hav : p.avg (fun j => X.value n y - S.sweep n j) ≤
          p.avg (fun j => m.penalty n (rad m.ρ (site j - coord y))) := by
        apply p.avg_mono
        intro j
        linarith only [(abs_le.mp (prev j y)).1]
      rw [p.avg_sub, p.avg_const] at hav
      change _ ≤ S.cost n i q + p.avg (S.sweep n)
      have bound := adv.propagate n hc
      have exact_dp := X.value_le hb hn x c
      dsimp only [R, y, p] at *
      linarith only [bound, exact_dp, hav]
    have upper : S.sweep (n+1) i - R ≤ X.value (n+1) x := by
      apply X.le_value hb hn
      intro c
      obtain ⟨q, adv, hc⟩ := H.sample n hn i x c
      let p := S.kernel n i q
      let y := X.move n x c
      have hav : p.avg (fun j => S.sweep n j - X.value n y) ≤
          p.avg (fun j => m.penalty n (rad m.ρ (site j - coord y))) :=
        p.avg_mono (fun j => (abs_le.mp (prev j y)).2)
      rw [p.avg_sub, p.avg_const] at hav
      have bound := adv.propagate n hc
      have step := S.step_le n (S.sweep n) i q
      rw [S.sweep_succ]
      dsimp only [R, y, p, Scheme.candidate] at *
      linarith only [bound, step, hav]
    exact abs_le.mpr ⟨by linarith only [lower], by linarith only [upper]⟩

/-- Uniform same-node nodal value estimate at all computed layers. -/
theorem error (H : Coupling J m S X site coord) (hb : X.Bounded J)
    {T : ℝ} (hT : (J:ℝ)*m.τ ≤ T) (n : ℕ) (hn : n ≤ J)
    (i : I) (x : Y) (hx : site i = coord x) :
    |S.sweep n i - X.value n x| ≤
      m.prefactor T * (m.τ + m.h ^ 2 / m.τ + m.h / Real.sqrt m.τ + m.η) := by
  have e := H.compare hb n hn i x
  rw [hx, sub_self, rad_zero m.ρ_pos] at e
  exact e.trans (m.diagonal n ((mul_le_mul_of_nonneg_right
    (Nat.cast_le.mpr hn) m.time_pos.le).trans hT))

end Coupling
end Conic
