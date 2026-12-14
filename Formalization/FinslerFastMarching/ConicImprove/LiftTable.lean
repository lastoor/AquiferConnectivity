import ConicImprove.LiftPatch

/-!
# Materialized action and value layers

A `Vector` stores the support list for a whole layer. Another stores
the previous row of values; the step tabulates a fresh row. The action
list is shared across transverse sites because the particular physical
law depends on progress only. This tabulation property does *not*
extend to spatially varying winds without separate analysis.

The index bijections are abstract dense layouts. Work counts concern
the tabulated real-arithmetic schedule, not the runtime of the kernel,
a chosen compiler, or an implementation of real numbers.
-/

noncomputable section
namespace Conic.Lift

namespace Dense
variable {I V : Type*} [Fintype I]

abbrev Row (I : Type*) [Fintype I] (V : Type*) := Vector V (Fintype.card I)

def tabulate (f : I → V) : Row I V :=
  Vector.ofFn (fun i => f ((Fintype.equivFin I).symm i))

def read (u : Row I V) (i : I) : V :=
  u[((Fintype.equivFin I) i).val]'((Fintype.equivFin I) i).isLt

@[simp] theorem read_tabulate (f : I → V) (i : I) : read (I := I) (tabulate f) i = f i := by
  rw [read,tabulate,Vector.getElem_ofFn]
  exact congrArg f ((Fintype.equivFin I).symm_apply_apply i)

end Dense

namespace Wind
open Conic.Wind Dense

/-- Construct the next row using exactly the current action vector. -/
def buildRow (k : ℕ) (m : Mesh) (g : E → ℝ) (B : ℝ) (a t n : ℕ)
    (previous : Row (↥(box k)) ℝ) : Row (↥(box k)) ℝ :=
  let actions := tabulate (rep m B a t n (0,0))
  let active := table k m g (fun _ _ => read (I := Index a) actions)
  tabulate (active.step n (read (I := ↥(box k)) previous))

def rows (k : ℕ) (m : Mesh) (g : E → ℝ) (B : ℝ) (a t : ℕ) : ℕ → Row (↥(box k)) ℝ
  | 0 => tabulate (fun i : ↥(box k) => g (site m i.val))
  | n+1 => buildRow k m g B a t n (rows k m g B a t n)

theorem step_same {Q : Type} [Fintype Q] [Nonempty Q] (k : ℕ) (m : Mesh) (g : E → ℝ)
    {r r' : ℕ → I → Q → A} (n : ℕ) (hr : r n = r' n) (U : ↥(box k) → ℝ) (i : ↥(box k)) :
    (table k m g r).step n U i = (table k m g r').step n U i := by
  simp only [Scheme.step,Scheme.candidate,table,Patch.finite,Slab.scheme,slab,hr]

/-- Equality of the rolling-vector solver and the tabulation-free
mathematical fold on the finite patch. -/
theorem rows_correct (k : ℕ) (m : Mesh) (g : E → ℝ) (B : ℝ) (a t n : ℕ) (i : ↥(box k)) :
    read (I := ↥(box k)) (rows k m g B a t n) i = (table k m g (rep m B a t)).sweep n i := by
  induction n generalizing i with
  | zero =>
    rw [rows,read_tabulate,Scheme.sweep_zero]
    rfl
  | succ n ih =>
    simp only [rows,buildRow,read_tabulate,Scheme.sweep_succ]
    have he : read (I := Index a) (tabulate (rep m B a t n (0,0))) =
        rep m B a t n (0,0) := funext (read_tabulate _)
    rw [he, show read (I := ↥(box k)) (rows k m g B a t n) =
        (table k m g (rep m B a t)).sweep n by exact funext ih]
    apply step_same
    rfl

/-- Evaluating `output` on any number of requested nodes of layer n
requires just one shared `rows` vector, not recomputing predecessor
trees. The error theorem applies only inside the requested window. -/
def output (k : ℕ) (m : Mesh) (g : E → ℝ) (B : ℝ) (a t n : ℕ) : I → ℝ :=
  let values := rows k m g B a t n
  fun i => read (I := ↥(box k)) values (Patch.clip (box k) (base k) i)

theorem output_correct {k J n : ℕ} {m : Mesh} (g : E → ℝ) (B : ℝ) (a t : ℕ)
    (hk : 0 < k) (hJ : (J:ℝ)*m.τ = 1) (hf : m.h ≤ m.τ) (h : m.h = 1/(k:ℝ)^3)
    (hn : n ≤ J) {i : I} (hi : requested m i) :
    output k m g B a t n i = ((slab m g (rep m B a t)).scheme m).sweep n i :=
  (rows_correct k m g B a t n (Patch.clip (box k) (base k) i)).trans
    (table_eq g (rep m B a t) hk hJ hf h hn hi)

end Wind
end Conic.Lift
