import RegularError.Core
import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-!
# A physical progress clock for shifted velocity balls

The physical velocities are in a Euclidean ball of radius `r` centered at
`W`. Strong wind means `r < ‖W‖`; its positive rays omit whole directions.
We characterize the progress covectors exactly, specialize to scalar
Darcy mobility and bound the first crossing time on any differentiable
trajectory that exists for long enough. No existence through lateral
walls, point-target reachability, or first arrival by passive advection is
inferred from this local clock.
-/

noncomputable section
namespace Conic.Progress
open Finsler.RegularError Set
open scoped InnerProductSpace

/-- Admissible velocity in physical time, including the boundary. -/
def Physical (W : E) (r : ℝ) (v : E) : Prop := ‖v - W‖ ≤ r

/-- Positive rays through the closed velocity ball. Under strong wind
even the closed ball excludes zero, so all these rays are nonzero. -/
def Ray (W : E) (r : ℝ) (d : E) : Prop :=
  ∃ v : E, Physical W r v ∧ ∃ t : ℝ, 0 < t ∧ d = t • v

/-- Minimum progress per unit physical time. -/
def margin (p W : E) (r : ℝ) : ℝ := ⟪p,W⟫_ℝ - r * ‖p‖

variable {p W v d : E} {r c : ℝ}

theorem margin_le (p : E) (hv : Physical W r v) :
    margin p W r ≤ ⟪p,v⟫_ℝ := by
  have h := (abs_real_inner_le_norm p (v-W)).trans
    (mul_le_mul_of_nonneg_left hv (norm_nonneg p))
  rw [inner_sub_right] at h
  unfold margin
  linarith only [(abs_le.mp h).1]

theorem attained (p W : E) (hr : 0 ≤ r) :
    ∃ v, Physical W r v ∧ ⟪p,v⟫_ℝ = margin p W r := by
  by_cases hp : p = 0
  · refine ⟨W, ?_, ?_⟩ <;> simp [Physical, margin, hp, hr]
  have hp' := norm_pos_iff.mpr hp
  refine ⟨W - (r/‖p‖) • p, ?_, ?_⟩
  · unfold Physical
    rw [sub_right_comm, sub_self, zero_sub, norm_neg,
      norm_smul_of_nonneg (div_nonneg hr hp'.le), div_mul_cancel₀ _ hp'.ne']
  · rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq, margin,
      sq, ← mul_assoc, div_mul_cancel₀ _ hp'.ne']

/-- The test is necessary, not just a sufficient angle condition. -/
theorem sharp (p W : E) (hr : 0 ≤ r) :
    (∀ v, Physical W r v → c ≤ ⟪p,v⟫_ℝ) ↔ c ≤ margin p W r := by
  obtain ⟨v,hv,e⟩ := attained p W hr
  exact ⟨fun h => (h v hv).trans_eq e, fun h _ hv => h.trans (margin_le p hv)⟩

theorem ray_progress (hm : 0 < margin p W r) (hd : Ray W r d) : 0 < ⟪p,d⟫_ℝ := by
  obtain ⟨v,hv,t,ht,rfl⟩ := hd
  rw [real_inner_smul_right]
  exact mul_pos ht (hm.trans_le (margin_le p hv))

theorem strict_iff (p W : E) (hr : 0 ≤ r) :
    (∀ d, Ray W r d → 0 < ⟪p,d⟫_ℝ) ↔ r * ‖p‖ < ⟪p,W⟫_ℝ := by
  obtain ⟨v,hv,e⟩ := attained p W hr
  constructor
  · intro h
    exact sub_pos.mp ((h v ⟨v,hv,1,one_pos,(one_smul ℝ v).symm⟩).trans_eq e)
  · exact fun h _ hd => ray_progress (sub_pos.mpr h) hd

/-- Take p = ∇s for s = −head. Scalar Darcy mobility k = K/porosity
makes W = k p; anisotropic tensor mobility would require the sharp test. -/
theorem darcy_margin (p : E) {k : ℝ} (hk : 0 ≤ k) (r : ℝ) :
    margin p (k • p) r = ‖p‖ * (‖k • p‖ - r) := by
  rw [margin, real_inner_smul_right, real_inner_self_eq_norm_sq, norm_smul_of_nonneg hk]
  ring

theorem darcy_strong {k : ℝ} (hk : 0 ≤ k) (hr : 0 ≤ r)
    (hW : r < ‖k • p‖) : 0 < margin p (k • p) r := by
  rw [darcy_margin p hk]
  have hp : p ≠ 0 := by
    intro h; simp [h, not_lt.mpr hr] at hW
  exact mul_pos (norm_pos_iff.mpr hp) (sub_pos.mpr hW)

/-- An explicit spatially uniform margin if the gradient has a floor
and the allowed perturbation is at most a fixed fraction of speed. -/
theorem darcy_floor {k k₀ g θ : ℝ} (hg : 0 ≤ g) (hp : g ≤ ‖p‖)
    (hk₀ : 0 ≤ k₀) (hk : k₀ ≤ k) (hθ : θ ≤ 1) (hr : r ≤ θ * ‖k • p‖) :
    (1-θ) * k₀ * g^2 ≤ margin p (k • p) r := by
  rw [darcy_margin p (hk₀.trans hk)]
  have ha := sub_nonneg.mpr hθ
  calc
    _ ≤ (1-θ) * k * ‖p‖^2 :=
      mul_le_mul (mul_le_mul_of_nonneg_left hk ha)
        ((sq_le_sq₀ hg (norm_nonneg p)).mpr hp) (sq_nonneg _)
        (mul_nonneg ha (hk₀.trans hk))
    _ = ‖p‖ * (‖k • p‖ - θ * ‖k • p‖) := by
      rw [norm_smul_of_nonneg (hk₀.trans hk)]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (sub_le_sub_left hr _) (norm_nonneg p)

/-- A critical ball contains zero, yet every *nonzero* physical velocity
still advances along W. The estimate is quadratic, not a uniform margin. -/
theorem critical_progress (hv : Physical W ‖W‖ v) (hn : v ≠ 0) :
    0 < ⟪W,v⟫_ℝ := by
  have h := (sq_le_sq₀ (norm_nonneg _) (norm_nonneg W)).mpr hv
  rw [norm_sub_sq_real, real_inner_comm W v] at h
  linarith only [h, sq_pos_of_pos (norm_pos_iff.mpr hn)]

/-- If the velocity ball reaches the origin, no covector has a positive
uniform lower bound. This includes stagnation W=0 at every radius r≥0. -/
theorem obstruction (p : E) (h : ‖W‖ ≤ r) : margin p W r ≤ 0 := by
  have hv : Physical W r 0 := by simpa [Physical] using h
  simpa using margin_le p hv

/-- Progress-normalized drift and elapsed physical time per unit progress. -/
def normalize (p v : E) : E × ℝ := ((⟪p,v⟫_ℝ)⁻¹ • v, (⟪p,v⟫_ℝ)⁻¹)

/-- A perspective section of the conic velocity-time body. -/
def Section (p W : E) (r : ℝ) : Set (E × ℝ) :=
  {x | ⟪p,x.1⟫_ℝ = 1 ∧ 0 < x.2 ∧ ‖x.1 - x.2 • W‖ ≤ x.2 * r}

def StrictSection (p W : E) (r : ℝ) : Set (E × ℝ) :=
  {x | ⟪p,x.1⟫_ℝ = 1 ∧ 0 < x.2 ∧ ‖x.1 - x.2 • W‖ < x.2 * r}

theorem physical_normalize (hv : Physical W r v) (h : 0 < ⟪p,v⟫_ℝ) :
    normalize p v ∈ Section p W r := by
  refine ⟨?_, inv_pos.mpr h, ?_⟩
  · simp only [normalize, real_inner_smul_right, inv_mul_cancel₀ h.ne']
  · simp only [normalize, ← smul_sub, norm_smul_of_nonneg (inv_pos.mpr h).le]
    exact mul_le_mul_of_nonneg_left hv (inv_pos.mpr h).le

theorem reconstruct {x : E × ℝ} (hx : x ∈ Section p W r) :
    Physical W r (x.2⁻¹ • x.1) ∧ 0 < ⟪p,x.2⁻¹ • x.1⟫_ℝ ∧
    normalize p (x.2⁻¹ • x.1) = x := by
  obtain ⟨hs,ht,hb⟩ := hx
  have e : ⟪p,x.2⁻¹ • x.1⟫_ℝ = x.2⁻¹ := by rw [real_inner_smul_right, hs, mul_one]
  refine ⟨?_, e.symm ▸ inv_pos.mpr ht, ?_⟩
  · have h := mul_le_mul_of_nonneg_left hb (inv_pos.mpr ht).le
    rw [← norm_smul_of_nonneg (inv_pos.mpr ht).le, smul_sub, inv_smul_smul₀ ht.ne',
      ← mul_assoc, inv_mul_cancel₀ ht.ne', one_mul] at h
    exact h
  · simp only [normalize, e, inv_inv, smul_inv_smul₀ ht.ne', Prod.mk.eta]

theorem section_eq_image (hm : 0 < margin p W r) :
    Section p W r = normalize p '' {v | Physical W r v} := by
  ext x
  constructor
  · intro hx; exact ⟨_, (reconstruct hx).1, (reconstruct hx).2.2⟩
  · rintro ⟨v,hv,rfl⟩
    exact physical_normalize hv (hm.trans_le (margin_le p hv))

theorem section_bounds {x : E × ℝ} (hx : x ∈ Section p W r)
    (hm : 0 < margin p W r) :
    x.2 ≤ (margin p W r)⁻¹ ∧ ‖x.1‖ ≤ (margin p W r)⁻¹ * (‖W‖+r) := by
  rw [section_eq_image hm] at hx
  obtain ⟨v,hv,rfl⟩ := hx
  have h := margin_le p hv
  have hi := one_div_le_one_div_of_le hm h
  rw [one_div, one_div] at hi
  have hn : ‖v‖ ≤ ‖W‖ + r := by
    have hh := norm_add_le W (v-W)
    rw [add_sub_cancel] at hh
    exact hh.trans (add_le_add le_rfl hv)
  refine ⟨hi, ?_⟩
  simp only [normalize, norm_smul_of_nonneg (inv_pos.mpr (hm.trans_le h)).le]
  exact mul_le_mul hi hn (norm_nonneg _) (inv_pos.mpr hm).le

end Conic.Progress
