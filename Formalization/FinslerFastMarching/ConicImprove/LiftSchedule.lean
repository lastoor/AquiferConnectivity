import ConicImprove.LiftTable
import Mathlib.Data.Nat.Log

/-!
# Finite error and work certificate with explicit scalar parameters

Choose k ≥ 2. Layers J=k², τ=η=k⁻², lattice pitch 1/(2k³),
Q=(2dk+1)², P=(10k³+1)². Candidate count J P Q, in addition to
J Q t bisection cuts with t = ⌈log₂(⌈12B⌉ k²)⌉, since the support
list is shared over the entire transverse slice. Rolling storage uses
two value vectors and one action vector. Counts refer to the stated
tabulation schedule, treating arithmetic, square roots, floor, indexing
and field/data queries in a real-arithmetic oracle model. They do not
bound floating-point rounding errors, bit complexity or compiler cost.
-/

noncomputable section
namespace Conic.Lift.Wind
open Conic.Wind

variable {k d n : ℕ} {G B : ℝ} {i : I} {g : E → ℝ}

/-- The choice of `C=8` and `L=2` suffices for the old continuum-law
identification. They do not enter the sharpened coefficient. -/
def mesh (hk : 2 ≤ k) (hG : 0 ≤ G) : Mesh where
  τ := 1/(k:ℝ)^2
  h := 1/(k:ℝ)^3
  η := 1/(k:ℝ)^2
  L := 2
  G := G
  C := 8
  time_pos := by have : 0 < k := by omega
                 positivity
  mesh_pos := by have : 0 < k := by omega
                 positivity
  net_nonneg := by positivity
  lip_nonneg := by norm_num
  terminal_nonneg := hG
  rem_nonneg := by norm_num

theorem horizon (hk : 2 ≤ k) (hG : 0 ≤ G) : ((k^2:ℕ):ℝ) * (mesh hk hG).τ = 1 := by
  have hp : 0 < k := by omega
  rw [Nat.cast_pow]
  exact mul_one_div_cancel (by positivity)

theorem fine (hk : 2 ≤ k) (hG : 0 ≤ G) : (mesh hk hG).h ≤ (mesh hk hG).τ := by
  have hp : (1:ℝ) ≤ k := by exact_mod_cast (show 1 ≤ k by omega)
  exact one_div_le_one_div_of_le (by positivity : 0 < (k:ℝ)^2)
    (pow_le_pow_right₀ hp (by decide : 2 ≤ 3))

theorem balanced (hk : 2 ≤ k) (hG : 0 ≤ G) : (mesh hk hG).h^2 ≤ (mesh hk hG).τ^3 := by
  change (1/(k:ℝ)^3)^2 ≤ (1/(k:ℝ)^2)^3
  exact le_of_eq (by ring)

theorem step_small (hk : 2 ≤ k) (hG : 0 ≤ G) :
    2*(mesh hk hG).L*(mesh hk hG).τ ≤ 1 := by
  have hh : (2:ℝ) ≤ k := by exact_mod_cast hk
  change 2*2*(1/(k:ℝ)^2) ≤ 1
  rw [mul_one_div,div_le_iff₀ (by positivity)]
  linarith only [pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 2) hh 2]

def cuts (B : ℝ) (k : ℕ) := Nat.clog 2 (⌈12*B⌉₊ * k^2)
def density (B : ℝ) := ⌈Real.sqrt (9*B/2)⌉₊

theorem cuts_enough (hk : 2 ≤ k) (B : ℝ) :
    6*B/(2:ℝ)^cuts B k ≤ (1/(k:ℝ)^2)/2 := by
  have hp : 0 < k := by omega
  have h : (⌈12*B⌉₊:ℝ) * (k:ℝ)^2 ≤ (2:ℝ)^cuts B k := by
    exact_mod_cast Nat.le_pow_clog (by decide : 1 < 2) (⌈12*B⌉₊*k^2)
  rw [← div_mul_eq_div_div, div_le_div_iff₀ (by positivity) (by positivity)]
  linarith only [h, mul_le_mul_of_nonneg_right (Nat.le_ceil (12*B)) (sq_nonneg (k:ℝ))]

theorem density_pos (hB : 0 < B) : 0 < density B :=
  Nat.ceil_pos.mpr (by positivity)

theorem density_enough (hB : 0 < B) : 9*B ≤ 2*(density B:ℝ)^2 := by
  have h := pow_le_pow_left₀ (Real.sqrt_nonneg _) (Nat.le_ceil (Real.sqrt (9*B/2))) 2
  rw [Real.sq_sqrt (by positivity)] at h
  unfold density
  linarith only [h]

/-- The indices of the dense update loop, each responsible for one
three-vertex interpolant. No angular enumeration is hidden in a visit. -/
abbrev Visits (k d : ℕ) := Fin (k^2) × ↥(box k) × Index (d*k)
/-- The action table is generated only once per layer. -/
abbrev Tests (k d t : ℕ) := Fin (k^2) × Index (d*k) × Fin t

theorem exact_schedule (k d t : ℕ) :
    Fintype.card (Visits k d) = k^2 * (10*k^3+1)^2 * (2*d*k+1)^2 ∧
    Fintype.card (Tests k d t) = k^2 * (2*d*k+1)^2 * t ∧
    Fintype.card (Fin 2 × ↥(box k)) + Fintype.card (Index (d*k)) =
      2 * (10*k^3+1)^2 + (2*d*k+1)^2 := by
  rw [(candidate_count (k^2) (↥(box k)) (Index (d*k))).1,
    (candidate_count (k^2) (Index (d*k)) (Fin t)).1,
    (candidate_count (k^2) (↥(box k)) (Index (d*k))).2.2,
    Fintype.card_fin,Fintype.card_coe,box_card,grid_size]
  simp only [mul_assoc, and_self]


theorem scaled_schedule (hk : 0 < k) (d t : ℕ) :
    Fintype.card (Visits k d) ≤ 121*(2*d+1)^2*k^10 ∧
    Fintype.card (Tests k d t) ≤ (2*d+1)^2*k^4*t ∧
    Fintype.card (Fin 2 × ↥(box k)) ≤ 242*k^6 ∧
    Fintype.card (Index (d*k)) ≤ (2*d+1)^2*k^2 := by
  have hs : Fintype.card (↥(box k)) ≤ 121*k^6 := by
    rw [Fintype.card_coe,box_card]
    calc
      _ ≤ (10*k^3+k^3)^2 := Nat.pow_le_pow_left (Nat.add_le_add_left (Nat.pow_pos hk) _) _
      _ = _ := by ring
  have hq : Fintype.card (Index (d*k)) ≤ (2*d+1)^2*k^2 := by
    rw [grid_size, ← mul_pow]
    apply Nat.pow_le_pow_left
    rw [add_mul,one_mul,← mul_assoc]
    exact Nat.add_le_add_left hk _
  obtain ⟨hh,hv⟩ := candidate_schedule (d := d) hk (le_of_eq (one_mul (k^2)).symm) hs
  refine ⟨hh.trans_eq (by ring),?_,hv.trans_eq (by ring),hq⟩
  rw [(candidate_count (k^2) (Index (d*k)) (Fin t)).1,Fintype.card_fin]
  exact (Nat.mul_le_mul_right t (Nat.mul_le_mul_left (k^2) hq)).trans_eq (by ring)

/-- Full finite-vector theorem for any bounded-below Lipschitz terminal
cost. The only free discretization parameter is k. The budget B ≥ G
is fixed and positive (for example max 1 G). -/
theorem finite_wind (hk : 2 ≤ k) (hG : 0 ≤ G) (hB : 0 < B) (hGB : G ≤ B)
    (lip : ∀ x y, |g x - g y| ≤ G * ‖x-y‖) (low : ∃ M, ∀ x, -M ≤ g x)
    (hn : n ≤ k^2) (hi : requested (mesh hk hG) i) :
    |output k (mesh hk hG) g B (density B*k) (cuts B k) n i -
      law.value id g allow (1 - n*(1/(k:ℝ)^2)) 1 (site (mesh hk hG) i)| ≤
      (1 + 17/16*G) * (1/(k:ℝ)^2) := by
  have hp : 0 < k := by omega
  have hs : Setup (mesh hk hG) g (k^2) :=
    ⟨horizon hk hG,le_rfl,by norm_num [mesh],lip,low⟩
  rw [output_correct _ _ _ _ hp hs.horizon (fine hk hG) rfl hn hi]
  exact listed_error hs hp (density_pos hB) hB hGB (cuts_enough hk B) (density_enough hB)
    rfl (balanced hk hG) le_rfl (step_small hk hG) hn i

end Conic.Lift.Wind
