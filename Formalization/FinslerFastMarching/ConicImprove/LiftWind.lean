import ConicImprove.LiftGrid
import ConicImprove.LiftBisect
import ConicImprove.WindMean

/-!
# A strictly feasible, costed action list and a sharper wind estimate

The normalized drift is a translation and the frozen fee has no spatial
dependence. Thus the penalty slope never grows: it equals the terminal
Lipschitz constant. We also use the square's circumradius to bound
interpolation variance, and the exact frozen-control time comparison.
-/

noncomputable section
namespace Conic.Lift.Wind
open Conic.Wind Clock
open scoped InnerProductSpace

variable {m : Mesh} {J n k d t : ℕ} {g : E → ℝ} {B : ℝ}

/-- Support computation shared across all nodes of one layer. -/
def rep (m : Mesh) (B : ℝ) (k t : ℕ) (n : ℕ) (_i : I) (q : Index k) : A :=
  Bisect.action B (entry m n) (grid k (B+2*B*1) q) t

theorem rep_strict (m : Mesh) (B : ℝ) (k t n : ℕ) (i : I) (q : Index k) :
    allow (rep m B k t n i q) := Bisect.action_strict _ _ _ _

theorem rep_oracle (hJ : (J:ℝ)*m.τ = 1) (hk : 0 < k) (hB : 0 < B)
    (precision : 6*B/(2:ℝ)^t ≤ m.η/2) :
    Oracle (slab m g (rep m B k t)) J B (m.η/2) (grid k (B+2*B*1)) := by
  intro n hn i q a
  have h := Bisect.action_error hB.le (entry_range hJ hn).1.1 (grid k (B+2*B*1) q) t a
  have b : ‖grid k (B+2*B*1) q‖ ≤ 6*B :=
    (grid_bound hk (by positivity) q).trans_eq (by ring)
  exact h.trans (add_le_add le_rfl ((div_le_div_of_nonneg_right b (by positivity)).trans precision))

theorem rep_covers (hJ : (J:ℝ)*m.τ = 1) (hk : 0 < k) (hd : 0 < d) (hB : 0 < B)
    (precision : 6*B/(2:ℝ)^t ≤ m.η/2)
    (size : 9*B ≤ 2*(d:ℝ)^2) (net : m.η = 1/(k:ℝ)^2) :
    Covers (slab m g (rep m B (d*k) t)) J m B := by
  exact balanced_cover hk hd hB zero_le_one (fun _ _ _ a => a.2)
    (rep_oracle hJ (Nat.mul_pos hd hk) hB precision)
    (by linarith only [mul_le_mul_of_nonneg_left size hB.le]) net

/-- The triangle is half of a square of side h/2. Its three vertices
are equidistant from the square center, including triangle seams. -/
def center (m : Mesh) (u : E) : E :=
  (WithLp.equiv 2 (Fin 2 → ℝ)).symm (fun j => site m (corner m u) j + m.h/4)

theorem circumradius (m : Mesh) (u : E) (k : Fin 3) :
    ‖site m ((tri m u).vertex k) - center m u‖ ^ 2 = m.h^2/8 := by
  have h (j : Fin 2) : ‖(site m ((tri m u).vertex k) - center m u) j‖ ^ 2 = (m.h/4)^2 := by
    rw [PiLp.sub_apply, Real.norm_eq_abs, sq_abs]
    change (site m ((tri m u).vertex k) j - (site m (corner m u) j + m.h/4))^2 = _
    rcases tri_vertices m u k j with he | he <;> rw [he] <;> ring
  rw [PiLp.norm_sq_eq_of_L2, Fin.sum_univ_two, h, h]
  ring

/-- Direct second-moment estimate, with all constants explicit. -/
theorem interpolate (m : Mesh) (u y : E) :
    (tri m u).avg (fun j => rad m.τ (site m j - y)) ≤
      rad m.τ (u - y) + m.h^2 / (16*m.τ) := by
  let p := tri m u
  let a := rad m.τ (u - y)
  have ha : m.τ ≤ a := rho_le_rad _ _
  have hp := m.time_pos.trans_le ha
  have hs : p.avg (fun j => ‖site m j - center m u‖^2) = m.h^2/8 := by
    unfold Triangle.avg
    simp only [p, circumradius, ← Finset.sum_mul, Triangle.total, one_mul]
  have hvar : p.avg (fun j => ‖site m j - y‖^2) ≤ ‖u-y‖^2 + m.h^2/8 := by
    have he : p.mean (site m) = u := tri_mean m u
    rw [p.parallel_axis, he] at hs ⊢
    linarith only [hs, sq_nonneg ‖u - center m u‖]
  have h₂ : p.avg (fun i => (2*a)*rad m.τ (site m i - y)) ≤
      p.avg (fun i => (a^2 + m.τ^2) + ‖site m i - y‖^2) := by
    apply p.avg_mono
    intro i
    linarith only [sq_nonneg (a - rad m.τ (site m i-y)), rad_sq m.τ (site m i-y)]
  rw [p.avg_scale, p.avg_add, p.avg_const] at h₂
  have h₃ : m.h^2/8 ≤ 2*a*(m.h^2/(16*m.τ)) := by
    have ht := m.time_pos
    calc
      _ = 2*m.τ*(m.h^2/(16*m.τ)) := by field_simp; ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith only [ha]) (by positivity)
  have h₄ : a^2 = m.τ^2 + ‖u-y‖^2 := rad_sq _ _
  apply (mul_le_mul_left (show 0 < 2*a by positivity)).mp
  change 2*a*p.avg _ ≤ 2*a*(a + _)
  linarith only [h₂,hvar,h₃,h₄]

/-- One-step defect, including the support and interpolation terms. -/
def debt (m : Mesh) := m.τ^2 + m.G * (m.h^2/(16*m.τ))

def potential (m : Mesh) (n : ℕ) (i : I) (x : E) :=
  m.G * rad m.τ (site m i - x) + n * debt m

theorem next (m : Mesh) (n : ℕ) (i : I) (x : E) (a b : A) :
    (tri m (site m i + m.τ • b.val)).avg (fun j => potential m n j (x + m.τ • a.val)) ≤
      m.G * rad m.τ ((site m i - x) + m.τ • (b.val-a.val)) +
      m.G * (m.h^2/(16*m.τ)) + n * debt m := by
  have h := interpolate m (site m i + m.τ • b.val) (x + m.τ • a.val)
  rw [add_sub_add_comm, ← smul_sub] at h
  simp only [potential,Triangle.avg_add, Triangle.avg_const, Triangle.avg_scale]
  linarith only [mul_le_mul_of_nonneg_left h m.terminal_nonneg]

variable {Q : Type} {r : ℕ → I → Q → A}

theorem compatible (hJ : (J:ℝ)*m.τ = 1) (hn : n < J) (i : I) (x : E)
    (hv : Covers (slab m g r) J m B) (hB : m.G ≤ B) (hm : m.η ≤ m.τ) :
    Compatible ((slab m g r).scheme m) (endpoint m g) (potential m) n i x := by
  constructor
  · intro q
    let a := r n i q
    obtain ⟨c,hc,fee⟩ := constant_action hJ hn g x a
    refine ⟨c, ?_⟩
    change (endpoint m g).cost n x c - m.τ * Conic.Wind.fee (entry m n) a +
      (tri m (site m i + m.τ • a.val)).avg
      (fun j => potential m n j ((endpoint m g).move n x c)) ≤ potential m (n+1) i x
    rw [hc]
    have h := next m n i x a a
    rw [sub_self, smul_zero, add_zero] at h
    rw [potential, Nat.cast_succ]
    unfold debt at *
    linarith only [fee,h,sq_nonneg m.τ]
  · intro c
    obtain ⟨a,hc,fee⟩ := mean_action hJ hn g x c
    obtain ⟨p,hp,ht⟩ := tangent (site m i - x) m.time_pos le_rfl m.terminal_nonneg hB
    obtain ⟨q,hq⟩ := hv n hn i a p hp
    let b := r n i q
    change Conic.Wind.fee (entry m n) b - Conic.Wind.fee (entry m n) a +
      ⟪p,b.val-a.val⟫_ℝ + B/2*‖b.val-a.val‖^2 ≤ m.η at hq
    refine ⟨q, ?_⟩
    change m.τ * Conic.Wind.fee (entry m n) b - (endpoint m g).cost n x c +
      (tri m (site m i + m.τ • b.val)).avg
      (fun j => potential m n j ((endpoint m g).move n x c)) ≤ potential m (n+1) i x
    rw [hc,potential, Nat.cast_succ]
    have h := next m n i x a b
    unfold debt at *
    linarith only [fee,h,ht (b.val-a.val),mul_le_mul_of_nonneg_left (hq.trans hm) m.time_pos.le]

theorem diagonal (m : Mesh) (n : ℕ) (i : I) (h : m.h^2 ≤ m.τ^3)
    (hn : (n:ℝ)*m.τ ≤ 1) :
    potential m n i (site m i) ≤ (1 + 17/16 * m.G) * m.τ := by
  have ht := m.time_pos
  have hg := m.terminal_nonneg
  have h₁ : m.h^2 / (16*m.τ) ≤ m.τ^2/16 := by
    rw [div_le_iff₀ (by positivity)]
    linarith only [h]
  have h₂ : debt m ≤ m.τ * ((1+m.G/16)*m.τ) := by
    unfold debt
    linarith only [mul_le_mul_of_nonneg_left h₁ hg]
  rw [potential, sub_self, rad_zero ht]
  linarith only [mul_le_mul_of_nonneg_left h₂ (Nat.cast_nonneg n),
    mul_le_mul_of_nonneg_right hn (show 0 ≤ (1 + m.G/16)*m.τ by positivity)]

variable [Fintype Q] [Nonempty Q]

/-- Sharpened estimate for the progress-dependent wind. No exponential
factor, arbitrary Lipschitz terminal data bounded from below. -/
theorem wind_error (hs : Setup m g J)
    (hv : Covers (slab m g r) J m B) (hB : m.G ≤ B)
    (h : m.h^2 ≤ m.τ^3) (hm : m.η ≤ m.τ) (small : 2*m.L*m.τ ≤ 1)
    (hn : n ≤ J) (i : I) :
    |((slab m g r).scheme m).sweep n i -
      law.value id g allow (1 - n*m.τ) 1 (site m i)| ≤
      (1 + 17/16 * m.G) * m.τ := by
  have H := calendar m g r J
  have hi := integrated hs r
  have hv' := inward m g r J hs.horizon
  have eq := (Global.continuum_value H hi Function.injective_id hv' small hn (site m i)).trans
    ((Global.value_eq H hi allow hn (site m i)).trans (hi.strict_eq hv' small n hn (site m i)))
  change law.value id g allow (1 - n*m.τ) 1 (site m i) = (endpoint m g).value n (site m i) at eq
  rw [eq]
  have time := (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hn) m.time_pos.le).trans_eq hs.horizon
  refine (bellman _ (endpoint m g) (potential m) hi.bounded ?_
    (fun _ hl j x => compatible hs.horizon hl j x hv hB hm) n hn i (site m i)).trans
    (diagonal m n i h time)
  intro j x
  simp only [potential, Nat.cast_zero, zero_mul, add_zero]
  exact (hs.terminal (site m j) x).trans
    (mul_le_mul_of_nonneg_left (norm_le_rad _ _) m.terminal_nonneg)

/-- The bisection list instantiates the strict-cone error result. -/
theorem listed_error (hs : Setup m g J) (hk : 0 < k) (hd : 0 < d)
    (hB : 0 < B) (slope : m.G ≤ B) (precision : 6*B/(2:ℝ)^t ≤ m.η/2)
    (size : 9*B ≤ 2*(d:ℝ)^2) (net : m.η = 1/(k:ℝ)^2)
    (h : m.h^2 ≤ m.τ^3) (hm : m.η ≤ m.τ) (small : 2*m.L*m.τ ≤ 1)
    (hn : n ≤ J) (i : I) :
    |((slab m g (rep m B (d*k) t)).scheme m).sweep n i -
      law.value id g allow (1 - n*m.τ) 1 (site m i)| ≤
      (1 + 17/16 * m.G) * m.τ :=
  wind_error hs (rep_covers hs.horizon hk hd hB precision size net)
    slope h hm small hn i

end Conic.Lift.Wind
