import ConicImprove.LiftAction

/-!
# Bellman comparison using tilted supports

We increase the comparison smoothing radius by one step, to
`h/√τ + τ`. This ensures the quadratic term of the slope estimate
is absorbed by the lift even on meshes much finer than τ^(3/2).
The numerical scheme itself is unchanged.
-/

noncomputable section
namespace Conic.Lift
open scoped InnerProductSpace
variable {E I Q Y A C : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def radius (m : Mesh) := m.ρ + m.τ

theorem radius_le (m : Mesh) : m.τ ≤ radius m :=
  le_add_of_nonneg_left m.ρ_pos.le

theorem radius_pos (m : Mesh) : 0 < radius m := m.time_pos.trans_le (radius_le m)

variable {D : Slab E Y I A C Q} {J n : ℕ} {m : Mesh} {B : ℝ}

/-- The interpolation and retraction errors are estimated *after*
retaining the signed velocity increment from the support list. -/
theorem Geometry.round (hd : Geometry D J m) (hn : n < J)
    (i : I) (q : Q) (a : A) (y : E) :
    let u := D.euler m n (D.node i) a - y
    let z := D.b n (D.node i) (D.represented n i q) - D.b n (D.node i) a
    (D.kernel n i q).avg (fun j => rad (radius m) (D.site j - y)) ≤
      rad (radius m) (u + m.τ • z) + m.C * m.h^2 + m.C * m.τ^2 + m.h^2 / m.ρ := by
  let w := D.euler m n (D.node i) (D.represented n i q)
  let s := (D.kernel n i q).mean D.site
  have h₁ : ‖s - w‖ ≤ m.C*m.h^2 + m.C*m.τ^2 :=
    (Slab.gap_triangle _ (D.point n i q) _).trans
      (add_le_add (hd.bias n hn i q) (hd.retract n hn i q))
  have h₂ : ‖s - y‖ ≤ ‖w - y‖ + (m.C*m.h^2 + m.C*m.τ^2) := by
    rw [add_comm]
    exact (Slab.gap_triangle _ w _).trans (add_le_add h₁ le_rfl)
  have h₃ := rad_shift (radius m) ((norm_nonneg _).trans h₁) h₂
  have h₄ := (D.kernel n i q).avg_rad D.site (D.point n i q) y (radius_pos m)
    (hd.triangle n hn i q)
  have h₅ : m.h^2 / radius m ≤ m.h^2 / m.ρ :=
    div_le_div_of_nonneg_left (sq_nonneg _) m.ρ_pos (le_add_of_nonneg_right m.time_pos.le)
  have he : D.euler m n (D.node i) a - y + m.τ •
      (D.b n (D.node i) (D.represented n i q) - D.b n (D.node i) a) = w - y := by
    dsimp only [w, Slab.euler]
    rw [smul_sub]
    abel
  dsimp only
  rw [he]
  dsimp only [s] at h₃
  linarith only [h₃, h₄, h₅]

/-- Compare the *nominal* represented-at-node step (before replacing
the velocity by a finite sample) to its exact continuous endpoint. -/
theorem drift (hc : D.Dynamics J m) (hn : n < J) (i : I) (x : Y) (a : A) (y : E)
    (flow : ‖y - D.euler m n x a‖ ≤ m.C*m.τ^2) :
    rad (radius m) (D.euler m n (D.node i) a - y) ≤
      (1 + m.κ) * rad (radius m) (D.site i - D.coord x) + m.C*m.τ^2 := by
  apply rad_drift _ m.κ_nonneg (mul_nonneg m.rem_nonneg (sq_nonneg _))
  apply (Slab.gap_triangle _ (D.euler m n x a) _).trans
  rw [norm_sub_rev] at flow
  apply add_le_add _ flow
  rw [Slab.euler, Slab.euler, add_sub_add_comm, ← smul_sub]
  apply (norm_add_le _ _).trans
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg m.time_pos.le, Mesh.κ, Slab.site]
  linarith only [mul_le_mul_of_nonneg_left (hc.driftLip n hn (D.node i) x a) m.time_pos.le]

/-- Single-step comparison, both signs. For the lower bound use the
same action and α = 0. The upper bound uses a supported action, and α
is its signed excess running cost per unit time. -/
theorem propagate (m : Mesh) (n : ℕ) (p u z e : E) (site : I → E)
    (tri : Triangle I) (y : E) (fee α : ℝ)
    (nominal : rad (radius m) u ≤ (1 + m.κ) * rad (radius m) e + m.C*m.τ^2)
    (rounded : tri.avg (fun j => rad (radius m) (site j - y)) ≤
      rad (radius m) (u + m.τ • z) + m.C*m.h^2 + m.C*m.τ^2 + m.h^2 / m.ρ)
    (cost : fee ≤ m.κ * ‖e‖ + m.C*m.τ^2 + m.τ*α)
    (tilt : m.slope n * rad (radius m) (u + m.τ • z) ≤ m.slope n * rad (radius m) u +
      m.τ * (⟪p,z⟫_ℝ + B/2 * ‖z‖^2))
    (supportFee : α + ⟪p,z⟫_ℝ + B/2 * ‖z‖^2 ≤ m.η) :
    fee + tri.avg (fun j => m.penalty n (rad (radius m) (site j - y))) ≤
      m.penalty (n+1) (rad (radius m) e) := by
  refine le_trans ?_ (m.penalty_step n (rad (radius m) e))
  simp only [Mesh.penalty, Triangle.avg_add, Triangle.avg_const, Triangle.avg_scale,
    Mesh.quantum, Mesh.defect]
  have sn := m.slope_nonneg n
  linarith only [tilt, cost, mul_le_mul_of_nonneg_left supportFee m.time_pos.le,
    mul_le_mul_of_nonneg_left nominal sn, mul_le_mul_of_nonneg_left rounded sn,
    mul_le_mul_of_nonneg_left (norm_le_rad (radius m) e) m.κ_nonneg,
    mul_nonneg m.rem_nonneg (sq_nonneg m.τ), mul_nonneg m.rem_nonneg (sq_nonneg m.h),
    mul_nonneg sn (mul_nonneg m.time_pos.le m.net_nonneg)]

/-- The integral one-step coupling uses deterministic candidates only. -/
theorem coupled (hc : D.Dynamics J m) (hd : Geometry D J m)
    (hv : Covers D J m B) (hn : n < J) (hs : m.slope n ≤ B) (i : I) (x : Y) :
    let S := D.scheme m
    let X := D.exact
    let R := m.penalty (n+1) (rad (radius m) (D.site i - D.coord x))
    let future := fun q c => (S.kernel n i q).avg
      (fun j => m.penalty n (rad (radius m) (D.site j - D.coord (X.move n x c))))
    (∀ q, ∃ c, X.cost n x c - S.cost n i q + future q c ≤ R) ∧
    (∀ c, ∃ q, S.cost n i q - X.cost n x c + future q c ≤ R) := by
  constructor
  · intro q
    let a := D.represented n i q
    obtain ⟨c, flow, fee⟩ := hc.realize n hn x a
    let u := D.euler m n (D.node i) a - D.coord (D.exact.move n x c)
    obtain ⟨p, -, htan⟩ := tangent u m.time_pos (radius_le m) (m.slope_nonneg n) hs
    have hh := hd.round hn i q a (D.coord (D.exact.move n x c))
    change _ ≤ rad _ (u + m.τ • (D.b n (D.node i) a - D.b n (D.node i) a)) + _ + _ + _ at hh
    rw [sub_self] at hh
    refine ⟨c, propagate m n p u 0 _ _ _ _ _ 0
      (drift hc hn i x a _ flow) hh ?_ (htan 0) ?_⟩
    · have lip := mul_le_mul_of_nonneg_left
        (abs_le.mp (hc.costLip n hn (D.node i) x a)).1 m.time_pos.le
      dsimp only [Slab.scheme, Mesh.κ, Slab.site, a] at *
      linarith only [lip, fee]
    · simp [m.net_nonneg]
  · intro c
    obtain ⟨a, flow, fee⟩ := hc.average n hn x c
    let u := D.euler m n (D.node i) a - D.coord (D.exact.move n x c)
    obtain ⟨p, hp, htan⟩ := tangent u m.time_pos (radius_le m) (m.slope_nonneg n) hs
    obtain ⟨q, hq⟩ := hv n hn i a p hp
    refine ⟨q, propagate m n p u _ _ _ _ _ _
      (D.ell n (D.node i) (D.represented n i q) - D.ell n (D.node i) a)
      (drift hc hn i x a _ flow) (hd.round hn i q a _) ?_ (htan _) hq⟩
    have lip := mul_le_mul_of_nonneg_left
      (abs_le.mp (hc.costLip n hn (D.node i) x a)).2 m.time_pos.le
    dsimp only [Slab.scheme, Mesh.κ, Slab.site]
    linarith only [lip, fee]

end Conic.Lift
