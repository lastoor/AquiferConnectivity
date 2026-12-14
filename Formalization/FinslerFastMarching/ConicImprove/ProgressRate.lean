import ConicImprove.ProgressTable

/-!
# An explicit error and work pair for the turning saddle

Take k ≥ 4, J = k² and pitch 1/(2k³). All other numerical parameters
are fixed by k and the terminal Lipschitz constant H. A single list is
materialized once. Its entries are shared by all layers and nodes.
The constants are conservative, particularly the factor exp(7).
The theorem counts visits and stored entries, not bit complexity or
error from floating-point arithmetic.
-/
noncomputable section
namespace Conic.Progress.CapList
open Saddle

variable {k n : ℕ} {H : ℝ} {G : Y → ℝ} {i : I}

def mesh (hk : 4 ≤ k) (hH : 0 ≤ H) : Mesh where
  τ := 1/(k:ℝ)^2
  h := 1/(k:ℝ)^3
  η := 1/(k:ℝ)^2
  L := 7
  G := H
  C := 21
  time_pos := by have : 0 < k := by omega
                 positivity
  mesh_pos := by have : 0 < k := by omega
                 positivity
  net_nonneg := by positivity
  lip_nonneg := by norm_num
  terminal_nonneg := hH
  rem_nonneg := by norm_num

def slope (H : ℝ) := (1+H)*Real.exp 7
def density (H : ℝ) := ⌈Real.sqrt (16*(slope H + 1))⌉₊

theorem slope_pos (hH : 0 ≤ H) : 0 < slope H := by unfold slope; positivity

theorem size (hH : 0 ≤ H) :
    0 < density H ∧ 16*(slope H+1) ≤ (density H:ℝ)^2 := by
  have hb := slope_pos hH
  unfold density
  refine ⟨Nat.ceil_pos.mpr (by positivity),?_⟩
  have e := pow_le_pow_left₀ (Real.sqrt_nonneg _)
    (Nat.le_ceil (Real.sqrt (16*(slope H+1)))) 2
  rwa [Real.sq_sqrt (by positivity)] at e

theorem step (hk : 4 ≤ k) (hH : 0 ≤ H) : Step (mesh hk hH) := by
  have hh : (4:ℝ) ≤ k := by exact_mod_cast hk
  refine ⟨le_rfl,?_⟩
  change 2*7*(1/(k:ℝ)^2) ≤ 1
  rw [mul_one_div,div_le_iff₀ (by positivity)]
  linarith only [pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 4) hh 2]

theorem budget_eq (hk : 4 ≤ k) (hH : 0 ≤ H) :
    Lift.budget (mesh hk hH) 1 = slope H := by simp [Lift.budget,mesh,slope]

theorem balanced_rate (hk : 4 ≤ k) (hH : 0 ≤ H) :
    (mesh hk hH).prefactor 1 * ((mesh hk hH).rate + (mesh hk hH).τ) =
      44 * slope H * (4/(k:ℝ)^2 + 1/(k:ℝ)^4) := by
  have hp : 0 < (k:ℝ) := by exact_mod_cast (show 0 < k by omega)
  have hh : Real.sqrt (1/(k:ℝ)^2) = 1/(k:ℝ) := by
    rw [Real.sqrt_div zero_le_one,Real.sqrt_one,Real.sqrt_sq hp.le]
  simp only [Mesh.prefactor,Mesh.rate,mesh,hh,mul_one,slope]
  field_simp
  ring

/-- Full statement for every requested output and every layer. -/
theorem turning_table (hk : 4 ≤ k) (hH : 0 ≤ H)
    (lip : ∀ x y, |G x-G y| ≤ H * ‖x-y‖) (low : ∃ M, ∀ x, -M ≤ G x)
    (hn : n ≤ k^2) (hi : Lift.Wind.requested (mesh hk hH) i) :
    |output k (density H*k) (step hk hH) G n i -
      law.value id G Wind.allow (1 - n*(1/(k:ℝ)^2)) 1 (Wind.site (mesh hk hH) i)| ≤
      44 * slope H * (4/(k:ℝ)^2 + 1/(k:ℝ)^4) := by
  have hp : 0 < k := by omega
  have h2 : 2 ≤ k := by omega
  have setup : Setup (mesh hk hH) G (k^2) :=
    ⟨step hk hH,Lift.Wind.horizon h2 hH,by norm_num [mesh],lip,low⟩
  rw [← balanced_rate hk hH]
  exact finite_error setup hp (size hH).1
    (by rw [budget_eq];exact (size hH).2) (Lift.Wind.fine h2 hH) rfl rfl hn hi

/-- The action count is for a single shared table; no bisection cuts,
nor a different list per point, are needed in this variant. -/
theorem turning_counts (hk : 4 ≤ k) (H : ℝ) :
    Fintype.card (Lift.Wind.Visits k (density H)) ≤ 121*(2*density H+1)^2*k^10 ∧
    Fintype.card (Fin 2 × ↥(Lift.Wind.box k)) ≤ 242*k^6 ∧
    Fintype.card (Lift.Index (density H*k)) ≤ (2*density H+1)^2*k^2 := by
  have t := Lift.Wind.scaled_schedule (show 0 < k by omega) (density H) 0
  exact ⟨t.1,t.2.2⟩

/-- An explicit nonconstant terminal penalty gives a nonvacuous setup
for each k ≥ 4 and every layer, no analytic premises required. -/
theorem turning_distance (hk : 4 ≤ k) (z : Y) (hn : n ≤ k^2)
    (hi : Lift.Wind.requested (mesh hk zero_le_one) i) :
    |output k (density 1*k) (step hk zero_le_one) (fun x => ‖x-z‖) n i -
      law.value id (fun x => ‖x-z‖) Wind.allow (1 - n*(1/(k:ℝ)^2)) 1
        (Wind.site (mesh hk zero_le_one) i)| ≤
      44 * slope 1 * (4/(k:ℝ)^2 + 1/(k:ℝ)^4) := by
  apply turning_table hk zero_le_one _ _ hn hi
  · intro x y
    simpa only [sub_sub_sub_cancel_right,one_mul] using abs_norm_sub_norm_le (x-z) (y-z)
  · exact ⟨0, fun _ => by rw [neg_zero]; exact norm_nonneg _⟩

end Conic.Progress.CapList
