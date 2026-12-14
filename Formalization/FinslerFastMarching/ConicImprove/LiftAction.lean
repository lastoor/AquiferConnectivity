import ConicImprove.Lift

/-!
# Deterministic support selection and smoothed-distance comparison

The target linear term is the gradient of our *comparison penalty*,
not of the unknown Bellman value. The comparison proof may choose an
index depending on this term; the algorithm only takes a minimum over
the same precomputed list, independently of the downstream values.
-/

noncomputable section
namespace Conic.Lift
open scoped InnerProductSpace
variable {E I Q Y A C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Completion of squares in the dual parameter. No smoothness, strong
convexity, or even convexity of the physical graph is required here. -/
theorem support {B c d δ η : ℝ} {v w p t : E} (hB : 0 < B)
    (near : ‖(p - (2*B) • v) - t‖^2 ≤ 2*B*(η-δ))
    (minim : score B t w d ≤ score B t v c + δ) :
    d - c + ⟪p,w-v⟫_ℝ + B/2 * ‖w-v‖^2 ≤ η := by
  let e := (p - (2*B) • v) - t
  have young : ⟪e,w-v⟫_ℝ ≤ η - δ + B/2 * ‖w-v‖^2 := by
    apply (mul_le_mul_left (show 0 < 2*B by positivity)).mp
    have err := sq_nonneg ‖e - B • (w-v)‖
    rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
      abs_of_nonneg hB.le] at err
    change ‖e‖^2 ≤ _ at near
    linarith only [err, near]
  dsimp only [e] at young
  rw [inner_sub_left, inner_sub_left, real_inner_smul_left,
    inner_sub_right, inner_sub_right, inner_sub_right, real_inner_self_eq_norm_sq,
    real_inner_comm w v, norm_sub_sq_real] at young
  rw [norm_sub_sq_real, inner_sub_right]
  unfold score at minim
  linarith only [young, minim]

/-- A finite support grid gives the required tilted approximations. -/
theorem Oracle.covers {B δ V : ℝ} {J : ℕ} {m : Mesh} {grid : Q → E}
    {D : Slab E Y I A C Q} (hor : Oracle D J B δ grid)
    (hB : 0 < B) (speed : ∀ n < J, ∀ i a, ‖D.b n (D.node i) a‖ ≤ V)
    (cover : ∀ u, ‖u‖ ≤ B + 2*B*V → ∃ q, ‖u - grid q‖^2 ≤ 2*B*(m.η-δ)) :
    Covers D J m B := by
  intro n hn i a p hp
  let v := D.b n (D.node i) a
  have h : ‖p - (2*B) • v‖ ≤ B + 2*B*V := by
    apply (norm_sub_le _ _).trans
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity : 0 ≤ 2*B)]
    exact add_le_add hp (mul_le_mul_of_nonneg_left (speed n hn i a) (by positivity))
  obtain ⟨q, hq⟩ := cover _ h
  exact ⟨q, support hB hq (hor n hn i q a)⟩

/-- One-step quadratic upper support for the smoothed norm. At radius
at least the time step `τ`, its penalty curvature costs at most B/2
per unit time. The linear slope has norm ≤ B. -/
theorem tangent (u : E) {r τ s B : ℝ} (ht : 0 < τ) (hr : τ ≤ r)
    (hs : 0 ≤ s) (hsB : s ≤ B) :
    ∃ p : E, ‖p‖ ≤ B ∧ ∀ z : E,
      s * rad r (u + τ • z) ≤ s * rad r u + τ * (⟪p,z⟫_ℝ + B/2*‖z‖^2) := by
  have hu : τ ≤ rad r u := hr.trans (rho_le_rad _ _)
  have hp : 0 < rad r u := ht.trans_le hu
  refine ⟨(s / rad r u) • u, ?_, ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hs hp.le)]
    calc
      _ ≤ (s / rad r u) * rad r u :=
        mul_le_mul_of_nonneg_left (norm_le_rad _ _) (div_nonneg hs hp.le)
      _ ≤ B := by rw [div_mul_cancel₀ _ hp.ne']; exact hsB
  · intro z
    have eq := rad_sq r (u + τ • z)
    rw [norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
      abs_of_nonneg ht.le] at eq
    have e : 2 * rad r u * rad r (u + τ • z) ≤
        2 * rad r u ^ 2 + 2*τ*⟪u,z⟫_ℝ + τ^2 * ‖z‖^2 := by
      linarith only [eq, rad_sq r u, sq_nonneg (rad r u - rad r (u + τ • z))]
    have b : s * τ ≤ B * rad r u := mul_le_mul hsB hu ht.le (hs.trans hsB)
    rw [real_inner_smul_left]
    apply (mul_le_mul_left (show 0 < 2 * rad r u by positivity)).mp
    have eq' : rad r u * ((s / rad r u) * ⟪u,z⟫_ℝ) = s * ⟪u,z⟫_ℝ := by
      rw [← mul_assoc, mul_div_cancel₀ _ hp.ne']
    linarith only [mul_le_mul_of_nonneg_left e hs,
      mul_le_mul_of_nonneg_right b (show 0 ≤ τ*‖z‖^2 by positivity),
      congrArg (fun x => 2*τ*x) eq']

end Conic.Lift
