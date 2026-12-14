import RegularError.Path

/-!
# Radius-dependent convergence and certified residuals

The explicit square-root estimate is uniform over stencils with a given
radius bound, for fixed gauge parameters. A bound on a truncated or
heuristically minimized Bellman residual is not sufficient here.
-/

namespace Finsler.RegularError
open scoped InnerProductSpace
noncomputable section
variable {D : Domain} {I A : Type*} [Fintype I] {G : Grid D I A} {Q : Gauge D}
variable {U V : I → ℝ} {ρ h C : ℝ}

def coeffA (Q : Gauge D) : ℝ := Q.M ^ 2 / 2 + Q.L * Q.M ^ 2 * D.r / Q.m

def coeffB (Q : Gauge D) : ℝ := Real.sqrt 3 * Q.M * D.r / (2 * Q.m)

def rateConstant (Q : Gauge D) (C : ℝ) : ℝ :=
  Q.M * C + 2 * Real.sqrt (coeffA Q * (coeffB Q * C))

/-- Explicit O(√(hκ)) for a family with δ ≤ C h κ, κ = M/m.
Only the refinement regime h κ ≤ 1 is needed. -/
theorem path_rate (s : G.Solves Q U) (hs : Q.Subadditive)
    (hh : 0 < h) (hc : 0 ≤ C) (hrad : G.δ ≤ C * (h * (Q.M / Q.m)))
    (hsmall : h * (Q.M / Q.m) ≤ 1) (i : I) (hi : G.active i) :
    |U i - Q.pathValue (G.pos i)| ≤ rateConstant Q C * Real.sqrt (h * (Q.M / Q.m)) := by
  let t := h * (Q.M / Q.m)
  have hr := D.radius_nonneg
  have hm := Q.mpos
  have hM := Q.Mpos
  have hL := Q.Lnn
  have ht : 0 < t := mul_pos hh (div_pos hM hm)
  have ha : 0 ≤ coeffA Q := by unfold coeffA; positivity
  have hb : 0 ≤ coeffB Q := by unfold coeffB; positivity
  have ht' : t ≤ Real.sqrt t := by
    rw [Real.le_sqrt ht.le ht.le]
    nlinarith only [show t ≤ 1 from hsmall, ht]
  have h1 := mul_le_mul_of_nonneg_left
    (hrad.trans (mul_le_mul_of_nonneg_left ht' hc)) hM.le
  have h2 := Real.sqrt_le_sqrt
    (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hrad hb) ha)
  have eq : coeffA Q * (coeffB Q * (C * t)) = (coeffA Q * (coeffB Q * C)) * t := by ring
  change Real.sqrt (coeffA Q * (coeffB Q * G.δ)) ≤
    Real.sqrt (coeffA Q * (coeffB Q * (C * t))) at h2
  rw [eq, Real.sqrt_mul (mul_nonneg ha (mul_nonneg hb hc))] at h2
  have e := path_optimized s hs i hi
  change |U i - Q.pathValue (G.pos i)| ≤ Q.M * G.δ +
    2 * Real.sqrt (coeffA Q * (coeffB Q * G.δ)) at e
  change |U i - Q.pathValue (G.pos i)| ≤ rateConstant Q C * Real.sqrt t
  unfold rateConstant
  linarith only [h1, h2, e]

namespace Grid

/-- Direct two-sided residual certificate: the lower side uses *all*
admissible actions, and the upper side requires a witness. -/
structure Residual (G : Grid D I A) (Q : Gauge D) (V : I → ℝ) (ρ : ℝ) : Prop where
  terminal : ∀ i, ¬ G.active i → V i = 0
  sub : ∀ i, G.active i → ∀ a, G.admissible i a → V i ≤ G.trial Q i a V + ρ
  sup : ∀ i, G.active i → ∃ a, G.admissible i a ∧ G.trial Q i a V ≤ V i + ρ

omit [Fintype I] in
/-- A signed chart component at least h implies the action length
lower bound used in the relative residual estimate. -/
theorem step_bound (G : Grid D I A) {i : I} (hi : G.active i) {a : A}
    (ha : G.admissible i a) {n : E} (hn : ‖n‖ = 1)
    (hproj : ∀ j, h ≤ ⟪n, G.z i a j⟫_ℝ) : h ≤ ‖G.w i a‖ := by
  have h1 := G.weighted_le hi ha (f := fun _ => h)
    (g := fun j => ⟪n, G.z i a j⟫_ℝ) hproj
  rw [G.weighted_const hi ha, ← G.dot_w] at h1
  exact h1.trans (by simpa only [hn, one_mul] using real_inner_le_norm n (G.w i a))

theorem residual_sandwich (s : G.Solves Q U) (cert : G.Residual Q V ρ)
    (hh : 0 < h) (hstep : ∀ i, G.active i → ∀ a, G.admissible i a → h ≤ ‖G.w i a‖)
    (hn : 0 ≤ ρ) (hρ : ρ < Q.m * h) (k : I) :
    (1 - ρ / (Q.m * h)) * U k ≤ V k ∧ V k ≤ (1 + ρ / (Q.m * h)) * U k := by
  let θ := ρ / (Q.m * h)
  have hmh := mul_pos Q.mpos hh
  have hθ : 0 ≤ θ := div_nonneg hn hmh.le
  have hθ' : θ < 1 := (div_lt_one hmh).mpr hρ
  have hL : 0 < 1-θ := sub_pos.mpr hθ'
  have hH : 0 < 1+θ := by linarith
  have cost (i : I) (hi : G.active i) (a : A) (ha : G.admissible i a) :
      ρ ≤ θ * Q.F (G.pos i) (G.w i a) := by
    have h1 := (mul_le_mul_of_nonneg_left (hstep i hi a ha) Q.mpos.le).trans
      (Q.lower _ (G.mem hi) _)
    exact (div_mul_cancel₀ ρ hmh.ne').symm.le.trans (mul_le_mul_of_nonneg_left h1 hθ)
  constructor
  · apply G.discrete_compare (fun j => (1-θ) * U j) V
      (fun i a => (1-θ) * Q.F (G.pos i) (G.w i a))
      (fun _ hi _ ha => mul_pos hL (G.cost_pos Q hi ha)) _ _ _ k
    · intro i hi
      simp [s.terminal i hi, cert.terminal i hi]
    · intro i hi a ha
      rw [G.avg_mul, ← mul_add]
      exact mul_le_mul_of_nonneg_left (s.sub i hi a ha) hL.le
    · intro i hi
      obtain ⟨a, ha, e⟩ := cert.sup i hi
      refine ⟨a, ha, ?_⟩
      unfold trial at e
      dsimp only
      linarith only [cost i hi a ha, e]
  · apply G.discrete_compare V (fun j => (1+θ) * U j)
      (fun i a => (1+θ) * Q.F (G.pos i) (G.w i a))
      (fun _ hi _ ha => mul_pos hH (G.cost_pos Q hi ha)) _ _ _ k
    · intro i hi
      simp [s.terminal i hi, cert.terminal i hi]
    · intro i hi a ha
      have e := cert.sub i hi a ha
      unfold trial at e
      dsimp only
      linarith only [cost i hi a ha, e]
    · intro i hi
      obtain ⟨a, ha, e⟩ := s.attains i hi
      refine ⟨a, ha, ?_⟩
      rw [G.avg_mul, ← mul_add]
      exact (congrArg (fun v => (1+θ) * v) e).ge

theorem residual_error (s : G.Solves Q U) (cert : G.Residual Q V ρ)
    (hh : 0 < h) (hstep : ∀ i, G.active i → ∀ a, G.admissible i a → h ≤ ‖G.w i a‖)
    (hn : 0 ≤ ρ) (hρ : ρ < Q.m * h) {b : ℝ} (hb : 0 ≤ b) (sh : G.Shield Q b)
    (k : I) (hk : G.active k) :
    |V k - U k| ≤ ρ / (Q.m * h) * (Q.M * D.r + b) := by
  obtain ⟨hl, hu⟩ := residual_sandwich s cert hh hstep hn hρ k
  have hmul := mul_le_mul_of_nonneg_left (s.uniform hb sh k hk)
    (div_nonneg hn (mul_pos Q.mpos hh).le)
  exact abs_le.mpr ⟨by linarith only [hl, hmul], by linarith only [hu, hmul]⟩

end Grid
end
end Finsler.RegularError
