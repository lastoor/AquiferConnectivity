import Regular.Growth

/-!
# From input spacing and metric bounds to a certified, complete solve

For the uniform cube construction K = ceil(4 M/m), not a free stencil
parameter. The implementation-independent proof gives the explicit
square-root rate, plus a linear-in-N event bound at fixed metric.
-/
noncomputable section
namespace Finsler.Regular.Cartesian
open Finsler.Geometry Finsler.RegularError Triangles
variable {D : Domain} (Q : Gauge D) {h : ℝ}

/-- This is a *sufficient* resolution for the simple uniform construction,
not the optimal adaptive count. -/
def automatic (hh : 0 < h) : Cartesian D where
  K := ⌈4 * Q.M / Q.m⌉₊
  Kpos := Nat.ceil_pos.mpr (div_pos (mul_pos (by norm_num) Q.Mpos) Q.mpos)
  h := h
  hpos := hh

theorem resolved (hh : 0 < h) : 4 * Q.M ≤ Q.m * (automatic Q hh).K := by
  rw [mul_comm Q.m]
  exact (div_le_iff₀ Q.mpos).mp (Nat.le_ceil _)

def fan (hs : Subadditive Q) (hh : 0 < h) :=
  (automatic Q hh).triangles Q hs (resolved Q hh)

theorem fan_size (hs : Subadditive Q) (hh : 0 < h) (W : Finset (automatic Q hh).Site) :
    (fan Q hs hh).faceCount W = W.card * (48 * ⌈4 * Q.M / Q.m⌉₊ ^ 2) :=
  (automatic Q hh).count Q hs (resolved Q hh) W

theorem resolution_le (hh : 0 < h) (hm : Q.m ≤ Q.M) :
    ((automatic Q hh).K : ℝ) ≤ 5 * (Q.M/Q.m) := by
  have h1 : 1 ≤ Q.M/Q.m := (one_le_div Q.mpos).mpr hm
  have h2 := Nat.ceil_lt_add_one (div_nonneg (mul_nonneg (by norm_num : (0:ℝ) ≤ 4)
    Q.Mpos.le) Q.mpos.le)
  change (⌈4 * Q.M / Q.m⌉₊ : ℝ) ≤ 5 * (Q.M/Q.m)
  rw [mul_div_assoc] at h2 ⊢
  linarith only [h1,h2]

theorem radius_le (hh : 0 < h) (hm : Q.m ≤ Q.M) :
    (automatic Q hh).radius ≤ 5 * Real.sqrt 3 * (h * (Q.M/Q.m)) := by
  calc
    _ ≤ h * (Real.sqrt 3 * (5 * (Q.M/Q.m))) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (resolution_le Q hh hm)
        (Real.sqrt_nonneg _)) hh.le
    _ = _ := by ring

/-- Explicit prefactor for the estimate at hκ ≤ 1, independent of h. -/
def rateConstant : ℝ :=
  Q.M * (5 * Real.sqrt 3) + 2 * Real.sqrt
    ((Q.M^2 / 2 + Q.L * Q.M^2 * D.r / Q.m) *
      (Real.sqrt 3 * Q.M * D.r / (2 * Q.m) * (5 * Real.sqrt 3)))

theorem rate (hs : Subadditive Q) (hh : 0 < h) {u : E → ℝ} (v : Viscosity Q u)
    {U : (automatic Q hh).Site → ℝ} (s : (automatic Q hh).grid.Solves Q U)
    (hsmall : h * (Q.M/Q.m) ≤ 1) (i : (automatic Q hh).Site)
    (hi : (automatic Q hh).active i) :
    |U i - u ((automatic Q hh).pos i)| ≤ rateConstant Q * Real.sqrt (h * (Q.M/Q.m)) := by
  let A := Q.M^2 / 2 + Q.L * Q.M^2 * D.r / Q.m
  let B := Real.sqrt 3 * Q.M * D.r / (2 * Q.m)
  let R := 5 * Real.sqrt 3
  let t := h * (Q.M/Q.m)
  have hm := Q.mpos
  have hM := Q.Mpos
  have hL := Q.Lnn
  have hr := D.radius_nonneg
  have hA : 0 ≤ A := by unfold A; positivity
  have hB : 0 ≤ B := by unfold B; positivity
  have htt : 0 ≤ t := mul_nonneg hh.le (div_nonneg hM.le hm.le)
  have ht : t ≤ Real.sqrt t := Real.le_sqrt_of_sq_le (by
    rw [sq]; exact mul_le_of_le_one_right htt hsmall)
  have hR : 0 ≤ R := by unfold R; positivity
  have hδ : (automatic Q hh).grid.δ ≤ R*t :=
    radius_le Q hh ((automatic Q hh).bounds Q hs hi).ordered
  have h1 : Q.M * (automatic Q hh).grid.δ ≤ Q.M * R * Real.sqrt t := by
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left
      (hδ.trans (mul_le_mul_of_nonneg_left ht hR)) hM.le
  have h2 : Real.sqrt (A * (B * (automatic Q hh).grid.δ)) ≤
      Real.sqrt (A * (B*R)) * Real.sqrt t := by
    rw [← Real.sqrt_mul' _ htt, mul_assoc A (B*R), mul_assoc B R]
    exact Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left hδ hB) hA)
  refine le_trans (RegularError.optimized s v i hi) ?_
  change Q.M * (automatic Q hh).grid.δ + 2 * Real.sqrt (A * (B * (automatic Q hh).grid.δ)) ≤
    (Q.M * R + 2 * Real.sqrt (A * (B*R))) * Real.sqrt t
  rw [add_mul (Q.M*R) _ (Real.sqrt t), mul_assoc (2:ℝ)]
  exact add_le_add h1 (mul_le_mul_of_nonneg_left h2 (by norm_num))

/-- The extra conclusions for the explicitly generated Cartesian fan.
Linear work is stated at *every* h below the positive inner-ball scale.
The upper and lower event bounds apply to the run in `result`. -/
structure ConstructedResult (hs : Subadditive Q) (hh : 0 < h) (c : ℕ) (u : E → ℝ)
    (L : List (automatic Q hh).Site) (U : (automatic Q hh).Site → ℝ) : Prop where
  result : RegularResult (fan Q hs hh) c u L U
  count : ∀ W, (fan Q hs hh).faceCount W = W.card * (48 * ⌈4 * Q.M / Q.m⌉₊ ^ 2)
  sqrt_rate : h * (Q.M/Q.m) ≤ 1 → ∀ i, (automatic Q hh).active i →
    |U i - u ((automatic Q hh).pos i)| ≤ rateConstant Q * Real.sqrt (h * (Q.M/Q.m))
  box_error : IsBox D → ∀ i, (automatic Q hh).active i →
    |U i - u ((automatic Q hh).pos i)| ≤ Q.M * h + 2 * Real.sqrt
      ((Q.M^2 / 2 + Q.L * Q.M^2 * D.r / Q.m) *
        (Real.sqrt 3 * Q.M * D.r / (2 * Q.m) * (automatic Q hh).radius))
  fixed_metric : ∀ x : E, ∀ ρ : ℝ, 0 < ρ → Metric.ball x (2*ρ) ⊆ D.inside → h ≤ ρ →
    let B := automatic Q hh
    let W := (march B.grid Q (bucket (B.h*(Q.m/2)))).interior
    let cost := (fan Q hs hh).work W L c (B.numberOfBins Q)
    W.card ≤ cost ∧ (cost : ℝ) ≤ B.linearFactor Q ρ c * W.card

/-- No mesh, precomputed stencil, minimization oracle, trial vector or
solution is supplied. This version accepts the quadratic tests; the
intrinsic distance version is in Regular.Main. -/
theorem constructed (hs : Subadditive Q) (hh : 0 < h) (c : ℕ)
    {u : E → ℝ} (v : Viscosity Q u) :
    ∃ L U, ConstructedResult Q hs hh c u L U := by
  obtain ⟨L,U,r⟩ := regular_fast_marching (fan Q hs hh) c v
  exact ⟨L,U,r,fan_size Q hs hh,rate Q hs hh v r.solves,
    fun box => (automatic Q hh).box_accuracy Q box v r.solves,
    fun _ _ hr hb h' => (automatic Q hh).linear_work Q hs (resolved Q hh)
      hr hb h' c r.execution⟩

end Finsler.Regular.Cartesian
end
