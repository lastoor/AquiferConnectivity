import RegularImprove.ExecuteRandersBuffered
open Finsler.Execute.Randers
def oblique : Face := ⟨![![263/125,-216/125,-36/25],![-216/125,137/125,-48/25],![-36/25,-48/25,5]],![1/3,1/5,2/3]⟩
#print axioms Buffered.run_eq
#print axioms Buffered.checked
#print axioms Buffered.report_eq
def main : IO Unit := do
  for (F,k) in [(demoFace,999),(unit,999999),(Buffered.ten,999999),(oblique,999999)] do
    let start ← IO.monoNanosNow
    let w := Buffered.run F k
    unless check F w do
      throw (IO.userError "failed primal/dual verification")
    let dt := ((← IO.monoNanosNow) - start)/1000
    IO.println s!"{(w.lo,w.hi,w.p 0,w.p 1,w.p 2)} elapsed={dt}us"
