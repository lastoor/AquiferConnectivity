import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Convex.Basic
import Mathlib.Topology.Order.Compact
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Module

/-!
# Regular 3D Finsler marching: hypotheses and elementary estimates

The ambient space is Euclidean 3-space (not the product sup norm).
`Domain` spells out the geometric data actually used; `inside` is the open
domain and `body` its compact convex closure. `Grid` includes its absorbing
vertices, so every transition has a valid index. An action encodes a face
and a continuous barycentric coordinate on it; the action type need not be finite.
-/

namespace Finsler.RegularError

open scoped InnerProductSpace

noncomputable section

abbrev E := EuclideanSpace ℝ (Fin 3)

structure Domain where
  inside : Set E
  body : Set E
  r : ℝ
  radius_nonneg : 0 ≤ r
  incl : inside ⊆ body
  isOpen : IsOpen inside
  compact : IsCompact body
  convex : Convex ℝ body
  near : ∀ x ∈ inside, ∃ y ∈ body, y ∉ inside ∧ ‖x - y‖ ≤ r
  support : ∀ y ∈ body, y ∉ inside →
    ∃ n : E, ‖n‖ = 1 ∧ ∀ x ∈ inside, 0 ≤ ⟪n, y - x⟫_ℝ

structure Gauge (D : Domain) where
  F : E → E → ℝ
  m : ℝ
  M : ℝ
  L : ℝ
  mpos : 0 < m
  Mpos : 0 < M
  Lnn : 0 ≤ L
  lower : ∀ x ∈ D.body, ∀ v, m * ‖v‖ ≤ F x v
  upper : ∀ x ∈ D.body, ∀ v, F x v ≤ M * ‖v‖
  hom : ∀ x ∈ D.body, ∀ t : ℝ, 0 ≤ t → ∀ v, F x (t • v) = t * F x v
  spatial : ∀ x ∈ D.body, ∀ y ∈ D.body, ∀ v,
    |F x v - F y v| ≤ L * ‖x-y‖ * ‖v‖

variable {D : Domain} {I A : Type*}

structure Grid (D : Domain) (I A : Type*) where
  pos : I → E
  active : I → Prop
  inside_iff : ∀ i, active i ↔ pos i ∈ D.inside
  admissible : I → A → Prop
  next : I → A → Fin 3 → I
  p : I → A → Fin 3 → ℝ
  δ : ℝ
  radius_pos : 0 < δ
  pnn : ∀ i, active i → ∀ a, admissible i a → ∀ j, 0 ≤ p i a j
  normalized : ∀ i, active i → ∀ a, admissible i a → ∑ j, p i a j = 1
  offset_le : ∀ i, active i → ∀ a, admissible i a → ∀ j, ‖pos (next i a j) - pos i‖ ≤ δ
  chart : ∀ i, active i → ∀ a, admissible i a →
    ∃ n : E, ‖n‖ = 1 ∧ ∀ j, ‖pos (next i a j) - pos i‖ ≤
      Real.sqrt 3 * ⟪n, pos (next i a j) - pos i⟫_ℝ
  nonzero : ∀ i, active i → ∀ a, admissible i a →
    (∑ j, p i a j • (pos (next i a j) - pos i)) ≠ 0
  cover : ∀ i, active i → ∀ d : E, ‖d‖ = 1 →
    ∃ a, admissible i a ∧ ∃ t : ℝ, 0 < t ∧
      (∑ j, p i a j • (pos (next i a j) - pos i)) = t • d

namespace Grid

variable (G : Grid D I A) (Q : Gauge D)

def z (i : I) (a : A) (j : Fin 3) : E := G.pos (G.next i a j) - G.pos i

def w (i : I) (a : A) : E := ∑ j, G.p i a j • G.z i a j

def avg (i : I) (a : A) (v : I → ℝ) : ℝ := ∑ j, G.p i a j * v (G.next i a j)

def moment (i : I) (a : A) : ℝ := ∑ j, G.p i a j * ‖G.z i a j‖ ^ 2

def trial (i : I) (a : A) (U : I → ℝ) : ℝ := Q.F (G.pos i) (G.w i a) + G.avg i a U

/-- Pointwise form of the discrete Hopf–Lax equation (1). -/
structure Solves (U : I → ℝ) : Prop where
  terminal : ∀ i, ¬ G.active i → U i = 0
  sub : ∀ i, G.active i → ∀ a, G.admissible i a → U i ≤ G.trial Q i a U
  attains : ∀ i, G.active i → ∃ a, G.admissible i a ∧ U i = G.trial Q i a U

theorem mem {i : I} (hi : G.active i) : G.pos i ∈ D.body :=
  D.incl ((G.inside_iff i).mp hi)

theorem wpos {i : I} {a : A} (hi : G.active i) (ha : G.admissible i a) :
    0 < ‖G.w i a‖ := norm_pos_iff.mpr (G.nonzero i hi a ha)

theorem cost_pos {i : I} {a : A} (hi : G.active i) (ha : G.admissible i a) :
    0 < Q.F (G.pos i) (G.w i a) :=
  lt_of_lt_of_le (mul_pos Q.mpos (G.wpos hi ha)) (Q.lower _ (G.mem hi) _)

theorem dot_w (i : I) (a : A) (n : E) :
    ⟪n, G.w i a⟫_ℝ = ∑ j, G.p i a j * ⟪n, G.z i a j⟫_ℝ := by
  simp only [w, inner_sum, real_inner_smul_right]

/-- The crucial estimate (5). The length of the barycenter need not be
comparable to the maximum offset; a naive radius-squared bound is weaker. -/
theorem second_moment {i : I} {a : A} (hi : G.active i) (ha : G.admissible i a) :
    G.moment i a ≤ Real.sqrt 3 * G.δ * ‖G.w i a‖ := by
  obtain ⟨n, hn, h⟩ := G.chart i hi a ha
  have hδ := G.radius_pos
  have h3 : 0 ≤ Real.sqrt 3 := Real.sqrt_nonneg _
  calc
    G.moment i a ≤ Real.sqrt 3 * G.δ * ⟪n, G.w i a⟫_ℝ := by
      rw [G.dot_w, Finset.mul_sum]
      apply Finset.sum_le_sum
      intro j _
      have hz : ‖G.z i a j‖ ≤ G.δ := G.offset_le i hi a ha j
      have hnz : ‖G.z i a j‖ ≤ Real.sqrt 3 * ⟪n, G.z i a j⟫_ℝ := h j
      have h1 := mul_le_mul_of_nonneg_left hz (norm_nonneg (G.z i a j))
      have h2 := mul_le_mul_of_nonneg_right hnz hδ.le
      have h3' : ‖G.z i a j‖ ^ 2 ≤ Real.sqrt 3 * G.δ * ⟪n, G.z i a j⟫_ℝ := by
        linarith only [h1, h2]
      convert mul_le_mul_of_nonneg_left h3' (G.pnn i hi a ha j) using 1
      ring
    _ ≤ Real.sqrt 3 * G.δ * ‖G.w i a‖ := by
      apply mul_le_mul_of_nonneg_left _ (mul_nonneg h3 hδ.le)
      simpa only [hn, one_mul] using real_inner_le_norm n (G.w i a)

theorem along {i : I} (hi : G.active i) {d : E} (hd : 0 < ‖d‖) :
    ∃ a, G.admissible i a ∧ ∃ t : ℝ, 0 < t ∧ G.w i a = t • d := by
  have h : ‖(‖d‖⁻¹ : ℝ) • d‖ = 1 := by
    rw [norm_smul, Real.norm_of_nonneg (inv_pos.mpr hd).le, inv_mul_cancel₀ hd.ne']
  obtain ⟨a, ha, t, ht, eq⟩ := G.cover i hi _ h
  exact ⟨a, ha, t * ‖d‖⁻¹, mul_pos ht (inv_pos.mpr hd), by rw [mul_smul]; exact eq⟩

theorem weighted_le {i : I} {a : A} (hi : G.active i) (ha : G.admissible i a)
    {f g : Fin 3 → ℝ} (h : ∀ j, f j ≤ g j) :
    (∑ j, G.p i a j * f j) ≤ ∑ j, G.p i a j * g j :=
  Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (h j) (G.pnn i hi a ha j)

theorem weighted_const {i : I} {a : A} (hi : G.active i) (ha : G.admissible i a)
    (c : ℝ) : ∑ j, G.p i a j * c = c := by
  rw [← Finset.sum_mul, G.normalized _ hi _ ha, one_mul]

end Grid

/-- Algebraic endpoint argument; no continuity of a family of minimizers
is needed when taking the strict comparison parameter to its endpoint. -/
theorem close_left {x y c a b : ℝ} (hc : 0 ≤ c) (hab : a < b)
    (h : ∀ t : ℝ, a < t → t < b → x ≤ y + t * c) : x ≤ y + a * c := by
  by_contra! hn
  have hp : 0 < c + 1 := by linarith
  have hpos : 0 < min (b-a) ((x - (y + a*c))/(c+1)) :=
    lt_min (by linarith) (div_pos (by linarith) hp)
  obtain ⟨s, hs, hs'⟩ := exists_between hpos
  have hl := (lt_min_iff.mp hs').1
  have hr := (lt_div_iff₀ hp).mp (lt_min_iff.mp hs').2
  have hx := h (a+s) (by linarith) (by linarith)
  linarith

end
end Finsler.RegularError
