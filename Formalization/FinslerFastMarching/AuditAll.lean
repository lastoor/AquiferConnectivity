import FinslerFastMarching
import Lean.Util.CollectAxioms

/-! Audit every theorem introduced by the imported project modules, not
just the theorem entry points printed by Audit.lean. One shared traversal
visits each transitively referenced declaration at most once. -/
open Lean Elab Command

set_option maxHeartbeats 0 in
run_cmd do
  let env ← getEnv
  let roots : List Name := [`Regular, `RegularError, `RegularImprove, `Geometry,
    `Conic, `ConicImprove, `Completion, `StencilCount, `FinslerFastMarching]
  let mut names : Array Name := #[]
  let mut modules : Nat := 0
  for i in [:env.header.moduleNames.size] do
    if roots.any (fun p => p.isPrefixOf env.header.moduleNames[i]!) then
      modules := modules + 1
      for c in env.header.moduleData[i]!.constants do
        if let .thmInfo _ := c then
          names := names.push c.name
  if names.isEmpty then
    throwError "No project theorems selected."
  let (_, state) := ((names.forM Lean.CollectAxioms.collect).run env).run {}
  let permitted : List Name := [`propext, `Classical.choice, `Quot.sound]
  let extra := state.axioms.filter (fun n => !permitted.contains n)
  if !extra.isEmpty then
    throwError "Unexpected axiom dependencies: {extra}"
  logInfo m!"Audited {names.size} project theorems across {modules} modules; only standard Lean foundations."
