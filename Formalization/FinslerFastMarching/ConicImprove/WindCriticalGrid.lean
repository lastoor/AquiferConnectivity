import ConicImprove.WindCriticalValue
import Mathlib.Data.Int.Interval

/-!
# Uniform finite-grid bound for the exact critical transform

For a full Lipschitz terminal fee the infimum is an ordinary quadratic
distance transform. On the transverse lattice the estimate is one-sided,
uniform all the way to the terminal time. Crucially, it does not lose a
factor inverse to the remaining progress. The lattice pitch is `m.h/2`;
there is no intermediate-slice discretization or control sampler here.

Compare with (i) staying at the query node and (ii) barycentric rounding
at a true optimal endpoint. The better of these two upper estimates
is at most `(2+√2)/4` times the terminal Lipschitz constant times the pitch.
-/

noncomputable section
namespace Conic.Wind.Critical
open Set

variable {m : Mesh} {s T G : ℝ} {x z : E} {g : E → ℝ} {P : Finset I}

/-- The circumradius of a square of pitch m.h/2. -/
def radius (m : Mesh) := m.h * Real.sqrt 2 / 4

def allowance (m : Mesh) (G : ℝ) := (2 + Real.sqrt 2) / 4 * G * (m.h/2)

theorem radius_pos (m : Mesh) : 0 < radius m := by
  have := m.mesh_pos
  unfold radius
  positivity

theorem radius_sq (m : Mesh) : radius m ^ 2 = m.h^2/8 := by
  rw [radius, div_pow, mul_pow, Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2)]
  ring

theorem allowance_eq (m : Mesh) (G : ℝ) :
    allowance m G = (1+Real.sqrt 2)*G*radius m/2 := by
  rw [allowance,radius]
  linear_combination -(G*m.h/8) * (Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2))

private def center (m : Mesh) (z : E) : E :=
  (WithLp.equiv 2 (Fin 2 → ℝ)).symm (fun j => site m (corner m z) j + m.h/4)

private theorem centered (m : Mesh) (z : E) (k : Fin 3) :
    ‖site m ((tri m z).vertex k) - center m z‖^2 = radius m ^ 2 := by
  have h (j : Fin 2) :
      ‖(site m ((tri m z).vertex k) - center m z) j‖^2 = (m.h/4)^2 := by
    rw [PiLp.sub_apply, Real.norm_eq_abs, sq_abs]
    change (site m ((tri m z).vertex k) j - (site m (corner m z) j + m.h/4))^2 = _
    rcases tri_vertices m z k j with e|e <;> rw [e] <;> ring
  rw [PiLp.norm_sq_eq_of_L2, Fin.sum_univ_two, h, h, radius_sq]
  ring

theorem variance (m : Mesh) (z x : E) :
    (tri m z).avg (fun i => ‖site m i - x‖^2) ≤ ‖z-x‖^2 + radius m ^ 2 := by
  let p := tri m z
  have h : p.avg (fun i => ‖site m i - center m z‖^2) = radius m ^ 2 := by
    unfold Triangle.avg
    simp only [p,centered,← Finset.sum_mul, Triangle.total, one_mul]
  rw [Triangle.parallel_axis, tri_mean]
  rw [Triangle.parallel_axis, show p.mean (site m) = z from tri_mean _ _] at h
  unfold p at h
  linarith only [h,sq_nonneg ‖z-center m z‖]

theorem mean_distance (m : Mesh) (z : E) :
    (tri m z).avg (fun i => ‖site m i - z‖) ≤ radius m := by
  let t := tri m z
  have h : t.avg (fun i => (2*radius m)*‖site m i-z‖) ≤
      t.avg (fun i => ‖site m i-z‖^2 + radius m ^ 2) := by
    apply t.avg_mono
    intro i
    linarith only [sq_nonneg (‖site m i-z‖ - radius m)]
  rw [t.avg_scale, t.avg_add, t.avg_const] at h
  have hv := variance m z z
  rw [sub_self,norm_zero,zero_pow (by decide : 2 ≠ 0), zero_add] at hv
  apply le_of_mul_le_mul_left _ (radius_pos m)
  unfold t at h
  linarith only [h,hv]

theorem avg_payoff (m : Mesh) (hG : 0 ≤ G) (hg : Terminal G g) (z : E) :
    (tri m z).avg (fun i => g (site m i)) ≤ g z + G*radius m := by
  have h : (tri m z).avg (fun i => g (site m i)) ≤
      (tri m z).avg (fun i => g z + G * ‖site m i-z‖) := by
    apply Triangle.avg_mono
    intro i
    linarith only [(abs_le.mp (hg (site m i) z)).2]
  rw [Triangle.avg_add,Triangle.avg_const,Triangle.avg_scale] at h
  exact h.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left (mean_distance m z) hG))

theorem avg_kernel (m : Mesh) (hs : 0 ≤ s) (hst : s < T) (x z : E) :
    (tri m z).avg (fun i => kernel s T x (site m i)) ≤
      kernel s T x z + radius m ^ 2/(2*duration s T) := by
  have hd := duration_pos hs hst
  have h := mul_le_mul_of_nonneg_left (variance m z x)
    (show 0 ≤ (2*duration s T)⁻¹ by positivity)
  simp only [kernel,div_eq_inv_mul,Triangle.avg_add,Triangle.avg_const,Triangle.avg_scale]
  linarith only [h]

theorem fallback (hs : 0 ≤ s) (hst : s < T) (hg : Terminal G g) (x z : E) :
    kernel s T x x + g x ≤ kernel s T x z + g z + duration s T * G^2/2 := by
  have hd := duration_pos hs hst
  have h := (abs_le.mp (hg x z)).2
  rw [norm_sub_rev] at h
  have hq : G * ‖z-x‖ ≤ ‖z-x‖^2 / (2*duration s T) + duration s T * G^2 / 2 := by
    field_simp
    rw [le_div_iff₀ (by positivity)]
    linarith only [sq_nonneg (‖z-x‖ - duration s T * G)]
  simp only [kernel, sub_self, norm_zero, zero_pow (by decide : 2 ≠ 0), zero_div]
  linarith only [h,hq]

private theorem combine {r a d G : ℝ} (hr : 0 < r) (ha : 0 < a) (hG : 0 ≤ G)
    (h₁ : d ≤ a*G^2/2) (h₂ : d ≤ G*r + r^2/(2*a)) :
    d ≤ (1+Real.sqrt 2)*G*r/2 := by
  have hroot := Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2)
  rcases le_total (a*G) ((1+Real.sqrt 2)*r) with h|h
  · linarith only [h₁,mul_le_mul_of_nonneg_right h hG]
  · have hb : r^2/(2*a) ≤ (Real.sqrt 2 - 1)*G*r/2 := by
      rw [div_le_iff₀ (by positivity)]
      have hc := mul_le_mul_of_nonneg_right h
        (mul_nonneg (sub_nonneg.mpr root_bounds.1.le) hr.le)
      linarith only [hc,congrArg (fun t => t*r^2) hroot]
    linarith only [h₂,hb]

/-- The finite terminal transform. At s=T take the terminal data instead. -/
def transform (m : Mesh) (s T : ℝ) (x : E) (g : E → ℝ) (P : Finset I) (hp : P.Nonempty) :=
  P.inf' hp (fun i => kernel s T x (site m i) + g (site m i))

/-- A flexible coverage condition: it suffices to dominate every
queried triangle vertex, for example by keeping that vertex in P. -/
def Covered (m : Mesh) (s T G : ℝ) (x : E) (g : E → ℝ) (P : Finset I)
    (hp : P.Nonempty) : Prop :=
  transform m s T x g P hp ≤ kernel s T x x + g x ∧
  ∀ z : E, ‖z-x‖ ≤ duration s T * G → ∀ k : Fin 3,
    transform m s T x g P hp ≤
      kernel s T x (site m ((tri m z).vertex k)) + g (site m ((tri m z).vertex k))

theorem transform_error (hs : 0 ≤ s) (hst : s < T) (hG : 0 ≤ G) (hg : Terminal G g)
    {hp : P.Nonempty} (cover : Covered m s T G x g P hp) :
    0 ≤ transform m s T x g P hp - law.value id g admissible s T x ∧
    transform m s T x g P hp - law.value id g admissible s T x ≤ allowance m G := by
  obtain ⟨z,hz,hv,hm⟩ := hopf_lax hs hst hG hg x
  rw [hv,allowance_eq]
  constructor
  · exact sub_nonneg.mpr (Finset.le_inf' hp _ (fun i _ => hm (site m i)))
  · apply combine (radius_pos m) (duration_pos hs hst) hG
    · linarith only [cover.1,fallback hs hst hg x z]
    · let t := tri m z
      let f := fun i => kernel s T x (site m i) + g (site m i)
      have hu : transform m s T x g P hp ≤ t.avg f := by
        rw [← t.avg_const (transform m s T x g P hp)]
        apply Finset.sum_le_sum
        intro k _
        exact mul_le_mul_of_nonneg_left (cover.2 z hz k) (t.nonneg k)
      dsimp only [t,f] at hu
      rw [Triangle.avg_add] at hu
      linarith only [hu,avg_kernel m hs hst x z,avg_payoff m hG hg z]

end Conic.Wind.Critical
