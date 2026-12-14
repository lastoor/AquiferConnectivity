import RegularImprove.ExecutePriority

/-!
# Reproducible exact-label benchmark

Run `lake exe finsler_bench 1 2 3 4 6 8 12` after building.
Quick interpreter replay without native compilation:
`lake env lean --run RegularImprove/ExecuteBench.lean 1 2`.

The timed part builds the instance and solves once, excluding I/O, slow/fast
comparison and error statistics. Times are observations, not a work theorem.
The reported bit lengths refer to returned rational labels, not intermediates.
-/
namespace Finsler.Execute.Fast.Bench
open Finsler.Execute.Cube

def medium : Finsler.Regular.Layer.Medium := ⟨5,2,by decide,by decide⟩

def reference {n : ℕ} (layer : Bool) (i : Site n) : ℚ :=
  let x := fun j => (i j).val * step n
  if layer then 8 * (1-x 0) + 12 * max ((1:ℚ)/2-x 0) 0
  else
    let face := fun j => min (5*x j) (4*(1-x j))
    min (face 0) (min (face 1) (face 2))

def bits (a : ℕ) : ℕ := if a = 0 then 0 else a.log2 + 1

def trial (n : ℕ) (layer : Bool) : IO Unit := do
  let kind := if layer then "layer" else "cube"
  let start ← IO.monoNanosNow
  let r := if layer then medium.priority n else march n
  let nodes := r.order.length
  unless nodes = n^3 && r.visits = 8*n^3 && r.batches = n^3 + 3*n^2*(n-1) do
    throw (IO.userError s!"unexpected count at {kind} n={n}")
  let elapsed := ((← IO.monoNanosNow) - start) / 1000
  let g := if layer then medium.boundary n else (0 : Site n → ℚ)
  let price := fun i => ((Box.addr n).read r.values i).getD (g i)
  let mut slowUs := "NA"
  let mut same := "NA"
  if n ≤ 3 then
    let begin ← IO.monoNanosNow
    let slow := if layer then medium.solve n else run n
    unless slow.1.length = nodes do
      throw (IO.userError "reference terminated early")
    slowUs := toString (((← IO.monoNanosNow) - begin) / 1000)
    unless (boxList n).all (fun i => price i == slow.2 i) do
      throw (IO.userError s!"different rational labels at {kind} n={n}")
    same := "yes"
  let mut maxErr : ℚ := 0
  let mut total : ℚ := 0
  let mut num := 0
  let mut den := 0
  for i in Box.interior n do
    let z := price i
    let err := |z - reference layer i|
    maxErr := max maxErr err
    total := total + err
    num := max num (bits z.num.natAbs)
    den := max den (bits z.den)
  if layer then
    let expected := if n % 2 = 1 || n = 0 then 0 else 6*step n
    unless maxErr = expected do
      throw (IO.userError s!"unexpected misalignment error at n={n}")
  let avg := if nodes = 0 then 0 else total / nodes
  IO.println s!"{kind},{n},{nodes},{r.visits},{r.batches},{7*r.batches},{28*nodes*(nodes+1)},{elapsed},{slowUs},{same},{num},{den},{maxErr},{avg}"
  (← IO.getStdout).flush

end Finsler.Execute.Fast.Bench

def main (args : List String) : IO Unit := do
  let sizes := if args.isEmpty then ["1","2","3","4","6","8","12"] else args
  IO.println "case,n,nodes,refreshes,batches,mask_checks,scan_mask_checks,priority_us,scan_us,labels_equal,max_num_bits,max_den_bits,max_abs_error,mean_abs_error"
  for arg in sizes do
    let some n := arg.toNat? | throw (IO.userError s!"expected a grid size, got: {arg}")
    Finsler.Execute.Fast.Bench.trial n false
    Finsler.Execute.Fast.Bench.trial n true
