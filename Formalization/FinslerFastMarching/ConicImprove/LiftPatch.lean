import ConicImprove.LiftWind
import Mathlib.Data.Int.Interval

/-!
# A finite table with a proved dependency halo

The continuum problem has no artificial transverse boundary. The
numerical table is nevertheless finite: when only the physical window
[-1,1]² is requested, all dependencies out to the terminal slice lie
inside [-5/2,5/2]². The redirect-to-origin convention at unused edge
rows cannot affect any requested value.
-/

noncomputable section
namespace Conic.Lift
namespace Patch
variable {I Q : Type*} [DecidableEq I]

/-- The alternative vertex can be arbitrary on unused halo rows. -/
def clip (P : Finset I) (o : ↥P) (i : I) : ↥P :=
  if hi : i ∈ P then ⟨i,hi⟩ else o

def finite (S : Scheme I Q) (P : Finset I) (o : ↥P) : Scheme (↥P) Q where
  terminal i := S.terminal i.val
  cost n i := S.cost n i.val
  kernel n i q :=
    { vertex := fun j => clip P o ((S.kernel n i.val q).vertex j)
      weight := (S.kernel n i.val q).weight
      nonneg := (S.kernel n i.val q).nonneg
      total := (S.kernel n i.val q).total }

variable [Fintype Q] [Nonempty Q]

/-- Exact dependency closure proves equality of the finite fold, not
just equality of one formal candidate-count expression. -/
theorem exact_patch (S : Scheme I Q) (P : Finset I) (o : ↥P)
    (safe : ℕ → I → Prop) (inside : ∀ n i, safe n i → i ∈ P)
    (child : ∀ n i, safe (n+1) i → ∀ q j, safe n ((S.kernel n i q).vertex j))
    (n : ℕ) (i : I) (hi : safe n i) :
    (finite S P o).sweep n (clip P o i) = S.sweep n i := by
  induction n generalizing i with
  | zero =>
    rw [Scheme.sweep_zero, Scheme.sweep_zero]
    simp only [clip, dif_pos (inside 0 i hi), finite]
  | succ n ih =>
    rw [Scheme.sweep_succ, Scheme.sweep_succ]
    have same (q : Q) : (finite S P o).candidate n ((finite S P o).sweep n) (clip P o i) q =
        S.candidate n (S.sweep n) i q := by
      have eq : (clip P o i).val = i := by simp [clip, inside _ _ hi]
      simp only [Scheme.candidate, finite, eq, Triangle.avg]
      congr 1
      apply Finset.sum_congr rfl
      intro j _
      exact congrArg (fun z => (S.kernel n i q).weight j * z) (ih _ (child n i hi q j))
    exact congrArg (fun f : Q → ℝ => Finset.univ.inf' Finset.univ_nonempty f)
      (funext same)

end Patch

namespace Wind
open Conic.Wind

def box (k : ℕ) : Finset I :=
  let v := Finset.Icc (-(5*(k:ℤ)^3)) (5*(k:ℤ)^3)
  v ×ˢ v

theorem box_card (k : ℕ) : (box k).card = (10*k^3+1)^2 := by
  simp only [box, Finset.card_product, Int.card_Icc]
  have he : 5*(k:ℤ)^3 + 1 - -(5*(k:ℤ)^3) = ((10*k^3+1 : ℕ) : ℤ) := by
    push_cast
    ring
  rw [he, Int.toNat_natCast, sq]

def base (k : ℕ) : ↥(box k) :=
  ⟨(0,0), by
    simp only [box, Finset.mem_product, Finset.mem_Icc]
    have h : (0:ℤ) ≤ 5*(k:ℤ)^3 := by positivity
    exact ⟨⟨neg_nonpos.mpr h,h⟩,⟨neg_nonpos.mpr h,h⟩⟩⟩

/-- The requested physical window. -/
def requested (m : Mesh) (i : I) : Prop := ∀ j, |site m i j| ≤ 1

/-- At layer n (n steps before the terminal) keep a margin for the
remaining dependencies. Every node with `requested` is safe. -/
def safe (m : Mesh) (J n : ℕ) (i : I) : Prop :=
  ∀ j, |site m i j| ≤ 1 + ((J:ℝ) - n) * (m.τ + m.h/2)

variable {m : Mesh} {J k n : ℕ} {i : I}

theorem safe_start (hn : n ≤ J) (hi : requested m i) : safe m J n i := by
  intro j
  have := m.mesh_pos
  have := m.time_pos
  exact (hi j).trans (le_add_of_nonneg_right
    (mul_nonneg (sub_nonneg.mpr (Nat.cast_le.mpr hn)) (by positivity)))

theorem safe_child (hi : safe m J (n+1) i) (a : A) (l : Fin 3) :
    safe m J n ((tri m (site m i + m.τ • a.val)).vertex l) := by
  intro j
  have d := tri_coordinate m (site m i + m.τ • a.val) l j
  rw [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul] at d
  have hab : |a.val j| ≤ 1 := by
    rw [← Real.norm_eq_abs]
    exact (PiLp.norm_apply_le _ _).trans a.2
  have hvel : |m.τ * a.val j| ≤ m.τ := by
    rw [abs_mul, abs_of_pos m.time_pos]
    exact mul_le_of_le_one_right m.time_pos.le hab
  have h := hi j
  rw [Nat.cast_succ] at h
  apply abs_le.mpr
  constructor <;> linarith only [(abs_le.mp h).1, (abs_le.mp h).2, (abs_le.mp d).1,
    (abs_le.mp d).2, (abs_le.mp hvel).1, (abs_le.mp hvel).2]

theorem inside (hk : 0 < k) (hJ : (J:ℝ)*m.τ = 1) (hf : m.h ≤ m.τ)
    (h : m.h = 1/(k:ℝ)^3) (hi : safe m J n i) : i ∈ box k := by
  have ht := m.time_pos
  have hh := m.mesh_pos
  have size (j : Fin 2) : |site m i j| ≤ 5/2 := by
    have hn : 0 ≤ (n:ℝ)*(m.τ+m.h/2) := by positivity
    linarith only [hi j,hJ,hn,mul_le_mul_of_nonneg_left hf (Nat.cast_nonneg J)]
  have coord (a : ℤ) (ha : |m.h/2 * (a:ℝ)| ≤ 5/2) :
      a ∈ Finset.Icc (-(5*(k:ℤ)^3)) (5*(k:ℤ)^3) := by
    rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ m.h/2), h] at ha
    have hk' : 0 < (k:ℝ) := by positivity
    have hb : |(a:ℝ)| ≤ 5*(k:ℝ)^3 := by
      field_simp at ha
      rw [div_le_iff₀ (by positivity)] at ha
      linarith only [ha]
    rw [Finset.mem_Icc, ← abs_le]
    exact_mod_cast hb
  exact Finset.mem_product.mpr ⟨coord _ (size 0),coord _ (size 1)⟩

/-- Restrict to a box with fixed physical extent. -/
def table {Q : Type} (k : ℕ) (m : Mesh) (g : E → ℝ) (r : ℕ → I → Q → A) :=
  Patch.finite ((slab m g r).scheme m) (box k) (base k)

theorem table_eq {Q : Type} [Fintype Q] [Nonempty Q] (g : E → ℝ) (r : ℕ → I → Q → A)
    (hk : 0 < k) (hJ : (J:ℝ)*m.τ = 1) (hf : m.h ≤ m.τ) (h : m.h = 1/(k:ℝ)^3)
    (hn : n ≤ J) (hi : requested m i) :
    (table k m g r).sweep n (Patch.clip (box k) (base k) i) =
      ((slab m g r).scheme m).sweep n i :=
  Patch.exact_patch ((slab m g r).scheme m) (box k) (base k) (safe m J) (fun _ _ => inside hk hJ hf h)
    (fun l v hv q j => safe_child hv (r l v q) j) n i (safe_start hn hi)

end Wind
end Conic.Lift
