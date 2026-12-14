import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Fintype.Prod
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# A single reverse pass through the conic slab

An index counts layers **remaining** to the terminal slice. A `Triangle`
records exactly the three nodal reads of a barycentric update on a
two-dimensional transverse mesh. There is no assumption that the physical
control can jump to each returned vertex. Repetition of candidate actions
pads a varying nonempty action list to a common finite size.

The fold models a tabulated update over real numbers. The work count is
the cardinality of the dense candidate schedule, not a bound for compiling
or evaluating Lean functions without memoization.
-/

noncomputable section
namespace Conic
open Finset

variable {I Q Y C : Type*}

structure Triangle (I : Type*) where
  vertex : Fin 3 → I
  weight : Fin 3 → ℝ
  nonneg : ∀ k, 0 ≤ weight k
  total : ∑ k, weight k = 1

namespace Triangle
variable (p : Triangle I)

def avg (f : I → ℝ) : ℝ := ∑ k, p.weight k * f (p.vertex k)

@[simp] theorem avg_const (a : ℝ) : p.avg (fun _ => a) = a := by
  rw [avg, ← sum_mul, p.total, one_mul]

theorem avg_mono {f g : I → ℝ} (h : ∀ i, f i ≤ g i) : p.avg f ≤ p.avg g := by
  exact sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (h _) (p.nonneg k)

theorem avg_add (f g : I → ℝ) :
    p.avg (fun i => f i + g i) = p.avg f + p.avg g := by
  simp only [avg, mul_add, sum_add_distrib]

theorem avg_sub (f g : I → ℝ) :
    p.avg (fun i => f i - g i) = p.avg f - p.avg g := by
  simp only [avg, mul_sub, sum_sub_distrib]

theorem avg_scale (a : ℝ) (f : I → ℝ) :
    p.avg (fun i => a * f i) = a * p.avg f := by
  unfold avg
  rw [mul_sum]
  exact sum_congr rfl fun i _ => mul_left_comm _ _ _

end Triangle

structure Scheme (I Q : Type*) where
  terminal : I → ℝ
  cost : ℕ → I → Q → ℝ
  kernel : ℕ → I → Q → Triangle I

namespace Scheme
variable (S : Scheme I Q)

def candidate (n : ℕ) (U : I → ℝ) (i : I) (q : Q) :=
  S.cost n i q + (S.kernel n i q).avg U

variable [Fintype Q] [Nonempty Q]

def step (n : ℕ) (U : I → ℝ) (i : I) : ℝ :=
  univ.inf' univ_nonempty (S.candidate n U i)

theorem step_le (n : ℕ) (U : I → ℝ) (i : I) (q : Q) :
    S.step n U i ≤ S.candidate n U i q :=
  inf'_le _ (mem_univ q)

theorem le_step {n : ℕ} {U : I → ℝ} {i : I} {a : ℝ}
    (h : ∀ q, a ≤ S.candidate n U i q) : a ≤ S.step n U i :=
  le_inf' _ _ (fun q _ => h q)

theorem step_attained (n : ℕ) (U : I → ℝ) (i : I) :
    ∃ q, S.step n U i = S.candidate n U i q := by
  obtain ⟨q, _, h⟩ := exists_mem_eq_inf' univ_nonempty (S.candidate n U i)
  exact ⟨q, h⟩

theorem step_mono (n : ℕ) {U V : I → ℝ} (h : ∀ i, U i ≤ V i) (i : I) :
    S.step n U i ≤ S.step n V i := by
  apply S.le_step
  intro q
  exact (S.step_le n U i q).trans
    (add_le_add_left ((S.kernel n i q).avg_mono h) _)

theorem step_nonexpansive (n : ℕ) {U V : I → ℝ} {r : ℝ}
    (h : ∀ i, U i ≤ V i + r) (i : I) : S.step n U i ≤ S.step n V i + r := by
  obtain ⟨q, hq⟩ := S.step_attained n V i
  rw [hq]
  refine (S.step_le n U i q).trans ?_
  have e := (S.kernel n i q).avg_mono h
  rw [Triangle.avg_add, Triangle.avg_const] at e
  unfold candidate
  linarith only [e]

/-- Rolling values: the `n`th step reads only the previous row. -/
def sweep (J : ℕ) : I → ℝ :=
  (List.range J).foldl (fun U n => S.step n U) S.terminal

@[simp] theorem sweep_zero : S.sweep 0 = S.terminal := rfl
theorem sweep_succ (n : ℕ) : S.sweep (n+1) = S.step n (S.sweep n) := by
  simp [sweep, List.range_succ]

/-- Every tableau solving the finite-layer equations agrees with the fold. -/
theorem unique (J : ℕ) (V : ℕ → I → ℝ)
    (h₀ : V 0 = S.terminal) (hs : ∀ n < J, V (n+1) = S.step n (V n)) :
    ∀ n ≤ J, V n = S.sweep n := by
  intro n hn
  induction n with
  | zero => exact h₀
  | succ n ih => rw [hs n hn, S.sweep_succ, ih (Nat.le_of_succ_le hn)]

end Scheme

/-- Candidate-clock accounting: a materialized sweep at `J` layers of
`P` rows and `Q` controls; three vertex reads per candidate. -/
theorem candidate_count (J : ℕ) (I Q : Type*) [Fintype I] [Fintype Q] :
    Fintype.card (Fin J × I × Q) = J * Fintype.card I * Fintype.card Q ∧
    Fintype.card ((Fin J × I × Q) × Fin 3) = J * Fintype.card I * Fintype.card Q * 3 ∧
    Fintype.card (Fin 2 × I) = 2 * Fintype.card I := by
  simp [Fintype.card_prod, mul_assoc]

/-- A control can encode a whole admissible (possibly time-dependent)
one-slab control. No compactness, attained exact minimum or differentiability
of the value is used by the dynamic programming argument. -/
structure Exact (Y C : Type*) where
  terminal : Y → ℝ
  cost : ℕ → Y → C → ℝ
  move : ℕ → Y → C → Y

namespace Exact
variable (X : Exact Y C)

/-- A policy here is a sequence of controls on consecutive layers;
only its first `n` entries are read. -/
def payoff : ℕ → Y → (ℕ → C) → ℝ
  | 0, x, _ => X.terminal x
  | n+1, x, a => X.cost n x (a 0) +
      payoff n (X.move n x (a 0)) (fun i => a (i+1))

def value (n : ℕ) (x : Y) := sInf (Set.range (X.payoff n x))

def Bounded (J : ℕ) : Prop :=
  ∀ n ≤ J, ∀ x, BddBelow (Set.range (X.payoff n x))

theorem bounded_of_lower (J : ℕ) (b : ℝ) (ht : ∀ x, -b ≤ X.terminal x)
    (hc : ∀ n < J, ∀ x a, -b ≤ X.cost n x a) : X.Bounded J := by
  have low : ∀ n ≤ J, ∀ x a, -((n:ℝ) + 1) * b ≤ X.payoff n x a := by
    intro n hn
    induction n with
    | zero => simpa [payoff] using (fun (x : Y) (_ : ℕ → C) => ht x)
    | succ n ih =>
      intro x a
      rw [payoff, Nat.cast_succ]
      linarith only [hc n hn x (a 0),
        ih (Nat.le_of_succ_le hn) (X.move n x (a 0)) (fun i => a (i+1))]
  intro n hn x
  refine ⟨-((n:ℝ) + 1) * b, ?_⟩
  rintro _ ⟨a, rfl⟩
  exact low n hn x a

variable [Nonempty C]

@[simp] theorem value_zero (x : Y) : X.value 0 x = X.terminal x := by
  simp [value, show X.payoff 0 x = fun _ => X.terminal x from rfl, Set.range_const]

theorem value_glb {J n : ℕ} (hb : X.Bounded J) (hn : n ≤ J) (x : Y) :
    IsGLB (Set.range (X.payoff n x)) (X.value n x) :=
  isGLB_csInf (Set.range_nonempty _) (hb n hn x)

/-- The exact one-slab dynamic programming principle, upper half. -/
theorem value_le {J n : ℕ} (hb : X.Bounded J) (hn : n < J) (x : Y) (c : C) :
    X.value (n+1) x ≤ X.cost n x c + X.value n (X.move n x c) := by
  rw [add_comm (X.cost n x c), ← sub_le_iff_le_add]
  apply (X.value_glb hb hn.le _).2
  rintro _ ⟨a, rfl⟩
  let u : ℕ → C := fun k => Nat.casesOn k c a
  have e := (X.value_glb hb (show n + 1 ≤ J from hn) x).1 (Set.mem_range_self u)
  rw [payoff] at e
  change X.value (n + 1) x ≤ X.cost n x c + X.payoff n (X.move n x c) a at e
  linarith only [e]

/-- The exact one-slab dynamic programming principle, lower half. -/
theorem le_value {J n : ℕ} (hb : X.Bounded J) (hn : n < J) (x : Y) {r : ℝ}
    (h : ∀ c, r ≤ X.cost n x c + X.value n (X.move n x c)) :
    r ≤ X.value (n+1) x := by
  apply (X.value_glb hb (show n+1 ≤ J from hn) x).2
  rintro _ ⟨a, rfl⟩
  rw [payoff]
  exact (h (a 0)).trans (add_le_add_left
    ((X.value_glb hb hn.le _).1 (Set.mem_range_self _)) _)

end Exact
end Conic
