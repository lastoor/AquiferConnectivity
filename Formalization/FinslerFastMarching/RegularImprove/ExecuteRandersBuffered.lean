import RegularImprove.ExecuteRandersSearch

/-!
# Eager local Randers proposal evaluation

Lean may recompute a function-valued vector at every use. Packing a triple
of rational coordinates explicitly prevents this for the inverse solves,
candidate weights, and clipping step. The output is propositionally equal
to the original certified search, including on degenerate data.
-/
namespace Finsler.Execute.Randers.Buffered
open Finset

abbrev Record := ℚ × ℚ × ℚ

@[noinline] def pack (x : Triple) : Record := (x 0,x 1,x 2)
@[noinline] def unpack (x : Record) : Triple := ![x.1,x.2.1,x.2.2]

@[simp] theorem unpack_pack (x : Triple) : unpack (pack x) = x := by
  funext j
  fin_cases j <;> rfl

def candidate (F : Face) (s : Mask) (k : ℕ) : Record :=
  let one : Triple := fun j => if j ∈ s then 1 else 0
  let d : Triple := fun j => if j ∈ s then F.d j else 0
  let u := unpack (pack (linearSolve (gram F s) one))
  let v := unpack (pack (linearSolve (gram F s) d))
  let A := dot one u
  let B := dot one v
  let C := dot d v
  let t := (B + radius (B^2 - A*(C-1)) k) / A
  pack fun j => if j ∈ s then t*u j - v j else 0

theorem candidate_eq (F : Face) (s : Mask) (k : ℕ) :
    unpack (candidate F s k) = proposal F s k := by
  simp only [candidate,unpack_pack,proposal]

def test (F : Face) (k : ℕ) (s : Mask) : Witness :=
  let p := pack (clip (unpack (candidate F s k)))
  make F (unpack p) k

theorem test_eq (F : Face) (k : ℕ) : test F k = attempt F k := by
  funext s
  simp only [test,unpack_pack,candidate_eq,attempt]

def run (F : Face) (k : ℕ) : Witness :=
  let best := (masks.map (test F k)).argmin gap
  match best with
  | some c => c
  | none => test F k {0}

theorem run_eq (F : Face) (k : ℕ) : run F k = solve F k := by
  simp only [run,solve,test_eq]
  cases (masks.map (attempt F k)).argmin gap <;> rfl

theorem checked (F : Face) (k : ℕ) : check F (run F k) = true := by
  rw [run_eq]
  exact solve_checked _ _

def report (F : Face) (k : ℕ) : ℚ × ℚ × Record :=
  let c := run F k
  (c.lo,c.hi,pack c.p)

theorem report_eq (F : Face) (k : ℕ) : report F k = summary F k := by
  simp only [report,summary,run_eq,pack]

/-- Unit speed along the positive first axis, penalties 10 upstream and
transverse, face offsets the three positive unit axes, labels (6,1,1).
This local example does not assert causality of that face. -/
def ten : Face := ⟨![![11/2,0,0],![0,10,0],![0,0,10]],![6-9/2,1,1]⟩

end Finsler.Execute.Randers.Buffered
