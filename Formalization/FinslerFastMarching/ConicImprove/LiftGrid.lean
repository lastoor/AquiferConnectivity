import ConicImprove.LiftError
import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# Explicit support grid in two transverse dimensions

The parameter rectangle is fixed by the slope budget and the velocity
bound, never by the unknown value. Rounding the shifted tilt to the
nearest coordinate gives squared error ≤ R²/(2k²) on a (2k+1)² grid;
hence k proportional to ε^(-1/2) suffices. Projection, support evaluation
and point-location costs are separate from the candidate count.
-/

noncomputable section
namespace Conic.Lift
abbrev Plane := EuclideanSpace ℝ (Fin 2)
abbrev Axis (k : ℕ) := Fin (2*k+1)
abbrev Index (k : ℕ) := Axis k × Axis k

def axis {k : ℕ} (R : ℝ) (j : Axis k) : ℝ := ((j.val:ℝ) - k) * (R/k)

def grid (k : ℕ) (R : ℝ) (q : Index k) : Plane :=
  (WithLp.equiv 2 (Fin 2 → ℝ)).symm ![axis R q.1, axis R q.2]

theorem axis_bound {k : ℕ} (hk : 0 < k) (R : ℝ) (hR : 0 < R) (j : Axis k) :
    |axis R j| ≤ R := by
  have h : (j.val:ℝ) ≤ 2*(k:ℝ) := by exact_mod_cast (Nat.le_of_lt_succ j.isLt)
  have h' := Nat.cast_nonneg (α := ℝ) j.val
  have hk' : 0 < (k:ℝ) := by exact_mod_cast hk
  have he : (k:ℝ) * (R/k) = R := mul_div_cancel₀ _ hk'.ne'
  have step : 0 ≤ R/(k:ℝ) := by positivity
  unfold axis
  apply abs_le.mpr
  constructor <;> linarith only [mul_le_mul_of_nonneg_right h step, mul_nonneg h' step, he]

theorem axis_cover {k : ℕ} (hk : 0 < k) {R x : ℝ} (hR : 0 < R) (hx : |x| ≤ R) :
    ∃ j : Axis k, |x - axis R j| ≤ (R/k)/2 := by
  have hk' : 0 < (k:ℝ) := by exact_mod_cast hk
  let h := R/(k:ℝ)
  have hp : 0 < h := div_pos hR hk'
  have he : (k:ℝ) * h = R := mul_div_cancel₀ _ hk'.ne'
  have hu : x/h ≤ (k:ℝ) := (div_le_iff₀ hp).mpr (he.symm ▸ (abs_le.mp hx).2)
  have hl : -(k:ℝ) ≤ x/h := (le_div_iff₀ hp).mpr (by rw [neg_mul, he]; exact (abs_le.mp hx).1)
  let y := x/h + k + 1/2
  have hy : 0 ≤ y := by dsimp only [y]; linarith only [hl]
  have hlt : ⌊y⌋₊ < 2*k+1 := by
    apply (Nat.floor_lt hy).mpr
    push_cast
    dsimp only [y]
    linarith only [hu]
  let j : Axis k := ⟨⌊y⌋₊,hlt⟩
  refine ⟨j, ?_⟩
  have flo : (j.val:ℝ) ≤ y := Nat.floor_le hy
  have cei : y < (j.val:ℝ) + 1 := Nat.lt_floor_add_one y
  have eq : y*h = x + (k:ℝ)*h + h/2 := by
    unfold y
    rw [add_mul,add_mul,div_mul_cancel₀ _ hp.ne']
    ring
  change |x - ((j.val:ℝ) - (k:ℝ))*h| ≤ h/2
  apply abs_le.mpr
  have f := mul_le_mul_of_nonneg_right flo hp.le
  have c := mul_lt_mul_of_pos_right cei hp
  rw [eq] at f c
  constructor <;> linarith! only [f, c]

theorem grid_bound {k : ℕ} (hk : 0 < k) {R : ℝ} (hR : 0 < R) (q : Index k) :
    ‖grid k R q‖ ≤ 2*R := by
  rw [EuclideanSpace.norm_eq, Fin.sum_univ_two]
  apply Real.sqrt_le_iff.mpr
  refine ⟨by positivity, ?_⟩
  change ‖axis R q.1‖ ^ 2 + ‖axis R q.2‖ ^ 2 ≤ _
  rw [Real.norm_eq_abs, Real.norm_eq_abs]
  linarith only [pow_le_pow_left₀ (abs_nonneg _) (axis_bound hk R hR q.1) 2,
    pow_le_pow_left₀ (abs_nonneg _) (axis_bound hk R hR q.2) 2, sq_nonneg R]

theorem grid_cover {k : ℕ} (hk : 0 < k) {R : ℝ} (hR : 0 < R)
    (u : Plane) (hu : ‖u‖ ≤ R) :
    ∃ q : Index k, ‖u - grid k R q‖^2 ≤ 2*((R/k)/2)^2 := by
  have h (i : Fin 2) : |u i| ≤ R := by
    rw [← Real.norm_eq_abs]
    exact (PiLp.norm_apply_le u i).trans hu
  obtain ⟨j,hj⟩ := axis_cover hk hR (h 0)
  obtain ⟨l,hl⟩ := axis_cover hk hR (h 1)
  refine ⟨(j,l), ?_⟩
  rw [PiLp.norm_sq_eq_of_L2, Fin.sum_univ_two, PiLp.sub_apply, PiLp.sub_apply,
    Real.norm_eq_abs, Real.norm_eq_abs]
  change |u 0 - axis R j| ^ 2 + |u 1 - axis R l| ^ 2 ≤ _
  rw [two_mul]
  exact add_le_add (pow_le_pow_left₀ (abs_nonneg _) hj 2)
    (pow_le_pow_left₀ (abs_nonneg _) hl 2)

/-- Squared accuracy pays for both tilt rounding and an inexact support
oracle. No action-count hypothesis occurs here. -/
theorem grid_covers {I Y A C : Type*} {k J : ℕ} {m : Mesh}
    {D : Slab Plane Y I A C (Index k)} {B δ V : ℝ}
    (hk : 0 < k) (hB : 0 < B) (hV : 0 ≤ V)
    (speed : ∀ n < J, ∀ i a, ‖D.b n (D.node i) a‖ ≤ V)
    (hor : Oracle D J B δ (grid k (B+2*B*V)))
    (acc : (((B+2*B*V)/k)/2)^2 ≤ B*(m.η-δ)) : Covers D J m B := by
  apply hor.covers hB speed
  intro u hu
  obtain ⟨q,hq⟩ := grid_cover hk (by positivity : 0 < B+2*B*V) u hu
  exact ⟨q,hq.trans (by linarith only [acc])⟩

theorem grid_size (k : ℕ) : Fintype.card (Index k) = (2*k+1)^2 := by
  rw [Fintype.card_prod, Fintype.card_fin, sq]

/-- Set τ=η=k⁻² and use d k points per half-axis. Both d and the slope
budget can be fixed independently of k. The remaining half of η pays for
the optimizer. -/
theorem balanced_cover {I Y A C : Type*} {k d J : ℕ} {m : Mesh}
    {D : Slab Plane Y I A C (Index (d*k))} {B V : ℝ}
    (hk : 0 < k) (hd : 0 < d) (hB : 0 < B) (hV : 0 ≤ V)
    (speed : ∀ n < J, ∀ i a, ‖D.b n (D.node i) a‖ ≤ V)
    (hor : Oracle D J B (m.η/2) (grid (d*k) (B+2*B*V)))
    (size : (B+2*B*V)^2 ≤ 2*B*(d:ℝ)^2) (net : m.η = 1/(k:ℝ)^2) :
    Covers D J m B := by
  apply grid_covers (Nat.mul_pos hd hk) hB hV speed hor
  rw [net, Nat.cast_mul]
  have hk' : 0 < (k:ℝ) := by positivity
  have hd' : 0 < (d:ℝ) := by positivity
  field_simp
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  linarith only [mul_le_mul_of_nonneg_right size (sq_nonneg (k:ℝ))]

theorem candidate_schedule {I : Type*} [Fintype I] {k d J cJ cP : ℕ} (hk : 0 < k)
    (levels : J ≤ cJ*k^2) (space : Fintype.card I ≤ cP*k^6) :
    Fintype.card (Fin J × I × Index (d*k)) ≤ cJ*cP*(2*d+1)^2*k^10 ∧
    Fintype.card (Fin 2 × I) ≤ 2*cP*k^6 := by
  have hq : Fintype.card (Index (d*k)) ≤ (2*d+1)^2*k^2 := by
    rw [grid_size, ← mul_pow]
    apply Nat.pow_le_pow_left
    rw [add_mul,one_mul,← mul_assoc]
    exact Nat.add_le_add_left hk _
  have sp : Fintype.card I ≤ cP*(k^2)^3 := by convert space using 1; ring
  obtain ⟨-, count, store⟩ := schedule_scaling J (k^2) cJ cP ((2*d+1)^2) I
    (Index (d*k)) levels sp
  exact ⟨(count hq).trans_eq (by ring), store.trans_eq (by ring)⟩

end Conic.Lift
