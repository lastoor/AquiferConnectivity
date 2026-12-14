import Conic.Geometry
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Constants in the conic estimate

All constants are explicit. `C` bounds a one-step ODE remainder, a
quadrature remainder, the retraction remainder and the chart bias.
`L` bounds the spatial Lipschitz constants of the frozen drift and cost.
`G` is the terminal Lipschitz constant in the embedding. None of them
needs to grow with the number of layers.
-/

noncomputable section
namespace Conic

structure Mesh where
  τ : ℝ
  h : ℝ
  η : ℝ
  L : ℝ
  G : ℝ
  C : ℝ
  time_pos : 0 < τ
  mesh_pos : 0 < h
  net_nonneg : 0 ≤ η
  lip_nonneg : 0 ≤ L
  terminal_nonneg : 0 ≤ G
  rem_nonneg : 0 ≤ C

namespace Mesh
variable (m : Mesh)

def κ := m.L * m.τ
def ρ := m.h / Real.sqrt m.τ
def defect := 2 * m.C * m.τ ^ 2 + m.C * m.h ^ 2 + m.τ * m.η
def quantum := m.defect + m.h ^ 2 / m.ρ
def slope (n : ℕ) := (1 + m.G) * (1 + m.κ) ^ n - 1
def offset (n : ℕ) := (1 + m.slope n) * n * m.quantum
def penalty (n : ℕ) (r : ℝ) := m.slope n * r + m.offset n
def rate := m.τ + m.h ^ 2 / m.τ + m.h / Real.sqrt m.τ + m.η
def prefactor (T : ℝ) := (1 + m.G) * Real.exp (m.L * T) * (1 + T * (2 * m.C + 1))

theorem κ_nonneg : 0 ≤ m.κ := mul_nonneg m.lip_nonneg m.time_pos.le

theorem ρ_pos : 0 < m.ρ := div_pos m.mesh_pos (Real.sqrt_pos.mpr m.time_pos)

theorem defect_nonneg : 0 ≤ m.defect := by
  have := m.rem_nonneg
  have := m.time_pos
  have := m.net_nonneg
  unfold defect
  positivity

theorem defect_le_quantum : m.defect ≤ m.quantum :=
  le_add_of_nonneg_right (div_nonneg (sq_nonneg _) m.ρ_pos.le)

theorem quantum_nonneg : 0 ≤ m.quantum := m.defect_nonneg.trans m.defect_le_quantum

@[simp] theorem slope_zero : m.slope 0 = m.G := by simp [slope]
@[simp] theorem offset_zero : m.offset 0 = 0 := by simp [offset]

theorem slope_succ (n : ℕ) : m.slope (n+1) = m.κ + m.slope n * (1 + m.κ) := by
  simp only [slope, pow_succ]
  ring

theorem slope_nonneg (n : ℕ) : 0 ≤ m.slope n := by
  induction n with
  | zero => simpa using m.terminal_nonneg
  | succ n ih =>
    rw [m.slope_succ]
    exact add_nonneg m.κ_nonneg (mul_nonneg ih (add_nonneg zero_le_one m.κ_nonneg))

theorem slope_mono (n : ℕ) : m.slope n ≤ m.slope (n+1) := by
  rw [m.slope_succ]
  linarith only [m.κ_nonneg, mul_nonneg (m.slope_nonneg n) m.κ_nonneg]

theorem penalty_step (n : ℕ) (r : ℝ) :
    m.κ * r + m.defect + m.slope n * ((1 + m.κ) * r + m.quantum) + m.offset n
      ≤ m.penalty (n+1) r := by
  have mono := mul_le_mul_of_nonneg_right
    (add_le_add_left (m.slope_mono n) 1)
    (mul_nonneg (show 0 ≤ (n:ℝ) + 1 by positivity) m.quantum_nonneg)
  unfold penalty offset
  rw [Nat.cast_succ]
  linarith only [m.defect_le_quantum, mono,
    congrArg (fun t => t * r) (m.slope_succ n)]

/-- `h²/ρ` per step is `τ(h/√τ)`, so it is of strictly smaller order
than a pointwise `h` rounding estimate at each step. -/
theorem round_identity : m.h ^ 2 / m.ρ = m.τ * m.ρ := by
  have hp := Real.sqrt_pos.mpr m.time_pos
  have hh := m.mesh_pos
  unfold ρ
  field_simp
  nlinarith only [congrArg (fun t => m.h ^ 2*t) (Real.sq_sqrt m.time_pos.le)]

theorem ρ_le_rate : m.ρ ≤ m.rate := by
  unfold ρ rate
  linarith only [m.time_pos, div_nonneg (sq_nonneg m.h) m.time_pos.le, m.net_nonneg]

theorem rate_pos : 0 < m.rate := m.ρ_pos.trans_le m.ρ_le_rate

theorem quantum_rate : m.quantum ≤ m.τ * ((2 * m.C + 1) * m.rate) := by
  have h₁ : 0 ≤ m.h ^ 2 / m.τ := div_nonneg (sq_nonneg _) m.time_pos.le
  have h₂ : m.τ * (m.h ^ 2 / m.τ) = m.h ^ 2 := by
    have := m.time_pos
    field_simp
  calc
    _ = m.τ * (2*m.C*m.τ + m.C*(m.h^2/m.τ) + m.η + m.ρ) := by
      rw [quantum, m.round_identity, defect]
      linarith only [congrArg (fun x => m.C * x) h₂]
    _ ≤ _ := by
      apply mul_le_mul_of_nonneg_left _ m.time_pos.le
      change _ ≤ (2 * m.C + 1) * (m.τ + m.h^2/m.τ + m.ρ + m.η)
      linarith only [m.time_pos, h₁, mul_nonneg m.rem_nonneg h₁,
        mul_nonneg m.rem_nonneg m.ρ_pos.le, mul_nonneg m.rem_nonneg m.net_nonneg]

theorem gronwall (n : ℕ) {T : ℝ} (ht : (n:ℝ) * m.τ ≤ T) :
    1 + m.slope n ≤ (1 + m.G) * Real.exp (m.L * T) := by
  rw [slope, add_sub_cancel]
  apply mul_le_mul_of_nonneg_left _ (add_nonneg zero_le_one m.terminal_nonneg)
  calc
    (1 + m.κ)^n ≤ (Real.exp m.κ)^n := by
      apply pow_le_pow_left₀ (add_nonneg zero_le_one m.κ_nonneg)
      simpa [add_comm] using Real.add_one_le_exp m.κ
    _ = Real.exp (n * m.κ) := (Real.exp_nat_mul _ _).symm
    _ ≤ Real.exp (m.L * T) := by
      apply Real.exp_le_exp.mpr
      rw [κ]
      linarith only [mul_le_mul_of_nonneg_left ht m.lip_nonneg]

/-- Explicit uniform rate, valid on every layer up to time horizon `T`. -/
theorem diagonal (n : ℕ) {T : ℝ} (ht : (n:ℝ) * m.τ ≤ T) :
    m.penalty n m.ρ ≤ m.prefactor T * m.rate := by
  have ha : (n:ℝ) * m.quantum ≤ T * ((2 * m.C + 1) * m.rate) := by
    have hn : 0 ≤ (n:ℝ) := by positivity
    calc
      _ ≤ n * (m.τ * ((2*m.C+1) * m.rate)) :=
        mul_le_mul_of_nonneg_left m.quantum_rate hn
      _ = (n * m.τ) * ((2*m.C+1) * m.rate) := (mul_assoc _ _ _).symm
      _ ≤ _ := mul_le_mul_of_nonneg_right ht (by
        have := m.rem_nonneg
        have := m.rate_pos
        positivity)
  calc
    _ ≤ (1 + m.slope n) * (m.ρ + n * m.quantum) := by
      unfold penalty offset
      linarith only [m.ρ_pos]
    _ ≤ (1 + m.G) * Real.exp (m.L * T) * (m.rate + T * ((2 * m.C + 1) * m.rate)) :=
      mul_le_mul (m.gronwall n ht) (add_le_add m.ρ_le_rate ha)
        (add_nonneg m.ρ_pos.le (mul_nonneg (by positivity) m.quantum_nonneg))
        (mul_nonneg (add_nonneg zero_le_one m.terminal_nonneg) (Real.exp_pos _).le)
    _ = _ := by unfold prefactor; ring

end Mesh
end Conic
