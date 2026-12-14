import ConicImprove.ProgressTilt
import ConicImprove.LiftWind

/-!
# Two conic slabs with the same explicit, strictly interior list

The list depends only on its resolution k. The tilted slope p and the
reference control are used in the proof of coverage, never in building
the list. A scan uses (2k+1)² candidates per visited node, with a bounded
number of real operations per candidate in a unit-cost arithmetic model
including square roots, floor, and table reads. The list has no numerical
minimization oracle. This is a count per updated node, not a count of
nodes on the infinite transverse chart.
-/
noncomputable section
namespace Conic.Progress.CapList
open Finsler.RegularError Saddle
open scoped InnerProductSpace

def listAt (k : ℕ) (_ : ℕ) (_ : I) := action k

theorem adj_flat (p : Y) (v : E) : ⟪p,flat v⟫_ℝ = ⟪embed p,v⟫_ℝ := by
  rw [dot2,dot3]
  change p 0*v 0+p 1*v 1=p 0*v 0+p 1*v 1+0*v 2
  ring

theorem adj_reflect (x : Y) (u v : E) :
    ⟪u,reflect x v⟫_ℝ = ⟪reflect x u,v⟫_ℝ := by
  rw [reflect,reflect,inner_sub_right,inner_sub_left,real_inner_smul_right,
    real_inner_smul_left,real_inner_comm (pole x) u]
  ring

def pull (x p : Y) : Y := (g x)⁻¹ • β • flat (reflect x (embed p))

theorem pull_norm (x p : Y) : ‖pull x p‖ ≤ ‖p‖ := by
  rw [pull,norm_smul_of_nonneg (inv_nonneg x),norm_smul_of_nonneg βpos.le]
  apply (mul_le_of_le_one_left (mul_nonneg βpos.le (norm_nonneg _)) (inv_le x)).trans
  apply (mul_le_of_le_one_left (norm_nonneg _) βle).trans
  exact (flat_le _).trans_eq (by rw [reflect_norm,embed_norm])

theorem pull_dot (x p u v : Y) :
    ⟪p,drift x u - drift x v⟫_ℝ = ⟪pull x p,u-v⟫_ℝ := by
  rw [drift,drift,← flat_sub,full,full,← smul_sub,raw,raw,add_sub_add_left_eq_sub,
    ← smul_sub,← frame_sub,frame,adj_flat,real_inner_smul_right,real_inner_smul_right,
    adj_reflect,pull,real_inner_smul_left,real_inner_smul_left]
  congr 2
  rw [real_inner_comm (u-v) _,adj_flat,real_inner_comm (embed (u-v)) _]

def coeff (x : Y) := 2/3 * ((g x)⁻¹)^2

theorem coeff_bounds (x : Y) : 0 < coeff x ∧ coeff x ≤ 2 := by
  have h := (sq_le_sq₀ (inv_nonneg x) zero_le_one).mpr (inv_le x)
  unfold coeff
  exact ⟨mul_pos (by norm_num) (sq_pos_of_pos (inv_pos.mpr (g_pos x))),
    by linarith only [h]⟩

theorem price_diff (x u v : Y) : price x u - price x v = -coeff x*(cap u-cap v) := by
  unfold price coeff
  ring

variable {k J n : ℕ} {m : Mesh} {B : ℝ} {G : Y → ℝ}

theorem turning_covers (h : Setup m G J) (hk : 0 < k)
    (acc : 16*(B+1)*(1/(k:ℝ))^2 ≤ m.η) :
    Lift.Covers (slab h.toStep G (listAt k)) J m B := by
  intro _ _ i a p hp
  let x := Wind.site m i
  obtain ⟨q,hq⟩ := tilt hk a (coeff_bounds x).1 (coeff_bounds x).2
    (pull x p) ((pull_norm x p).trans hp) acc
  let b := action k q
  refine ⟨q,?_⟩
  change price x b.val - price x a.val + ⟪p,drift x b.val - drift x a.val⟫_ℝ +
    B/2*‖drift x b.val - drift x a.val‖^2 ≤ m.η
  rw [price_diff,pull_dot]
  exact (add_le_add le_rfl (mul_le_mul_of_nonneg_left
    ((sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mpr (drift_control x b.val a.val))
    (div_nonneg ((norm_nonneg p).trans hp) (by norm_num)))).trans hq

/-- No assumed support routine, control net, trajectory map, or chart
regularity constants. All represented actions are strictly admissible. -/
theorem turning_error (h : Setup m G J) (hk : 0 < k)
    (slope : Lift.budget m 1 ≤ B) (acc : 16*(B+1)*(1/(k:ℝ))^2 ≤ m.η)
    (hn : n ≤ J) (i : I) :
    |((slab h.toStep G (listAt k)).scheme m).sweep n i -
      law.value id G Wind.allow (1 - n*m.τ) 1 (Wind.site m i)| ≤
        m.prefactor 1 * (m.rate + m.τ) :=
  Lift.conic_error (calendar h.toStep G (listAt k) J)
    (integrated h (listAt k)) Function.injective_id (geometry h.toStep G (listAt k) J)
    (turning_covers h hk acc) slope (inward h.toStep G (listAt k) J)
    h.small h.horizon n hn i

theorem longitudinal_covers (h : Wind.Setup m G J) (hk : 0 < k)
    (acc : 16*(B+1)*(1/(k:ℝ))^2 ≤ m.η) :
    Lift.Covers (Wind.slab m G (listAt k)) J m B := by
  intro l hl _ a p hp
  let s := Wind.entry m l
  have h₁ : s ∈ Set.Icc (0:ℝ) 1 := (Wind.entry_range h.horizon hl).1
  obtain ⟨q,hq⟩ := tilt hk a (by linarith only [h₁.1] : 0 < 1+s)
    (by linarith only [h₁.2]) p hp acc
  let b := action k q
  refine ⟨q,?_⟩
  change Wind.fee s b - Wind.fee s a + ⟪p,b.val-a.val⟫_ℝ + B/2*‖b.val-a.val‖^2 ≤ _
  have he : Wind.fee s b - Wind.fee s a = -(1+s)*(cap b.val-cap a.val) := by
    unfold Wind.fee Wind.cap cap
    ring
  rw [he]
  exact hq

/-- The same precomputed list also instantiates the sharper longitudinal
estimate, without bisection or an optimizer. -/
theorem longitudinal_error (h : Wind.Setup m G J) (hk : 0 < k)
    (acc : 16*(m.G+1)*(1/(k:ℝ))^2 ≤ m.η) (hs : m.h^2 ≤ m.τ^3)
    (hm : m.η ≤ m.τ) (small : 2*m.L*m.τ ≤ 1) (hn : n ≤ J) (i : I) :
    |((Wind.slab m G (listAt k)).scheme m).sweep n i -
      Wind.law.value id G Wind.allow (1 - n*m.τ) 1 (Wind.site m i)| ≤
      (1 + 17/16 * m.G) * m.τ :=
  Lift.Wind.wind_error h (longitudinal_covers h hk acc) le_rfl hs hm small hn i

/-- Resolution d·k supplies O(k²) actions for tolerance 1/k². -/
theorem schedule {d : ℕ} (hk : 0 < k) (hd : 0 < d)
    (size : 16*(B+1) ≤ (d:ℝ)^2) :
    16*(B+1)*(1/((d*k:ℕ):ℝ))^2 ≤ 1/(k:ℝ)^2 ∧
    Fintype.card (Lift.Index (d*k)) = (2*(d*k)+1)^2 := by
  refine ⟨?_,Lift.grid_size _⟩
  have hd' : 0 < (d : ℝ) := by exact_mod_cast hd
  have hk' : 0 < (k : ℝ) := by exact_mod_cast hk
  rw [Nat.cast_mul]
  field_simp
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  linarith only [mul_le_mul_of_nonneg_right size (sq_nonneg (k:ℝ))]

end Conic.Progress.CapList
