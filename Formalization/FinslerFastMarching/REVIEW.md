# Review and reproduction record

This was a regular-case revision. The conic modules and their stated
hypotheses were left untouched. No GitHub branch was pushed, no PR was
opened, and no existing numerical files were changed.

The work used native GPT‑6.3 Astra subagents in Persistent mode on the
cloud computer. Workstreams were discrete error bounds, sharp integer
stencils, affine normalization and scheduling, executable solving and
certification, boundary and interface scope, numerical experiments,
and the velocity-to-gauge theorem.

## Iterations

1. **Local proofs and independent references.** The first proofs
   established improved transverse errors and local rounding. Review
   asked whether a sharp real cover survived integer rounding, whether
   a finite action list really solved the real-weight triangle minimum,
   and whether the path value was assumed instead of proved.
2. **End-to-end integration.** The sharp proof was changed to clip the
   cover, enclose each clipped vertex by lattice corners and recover
   triangles without a minimum-angle assumption. It gained a smaller
   face bound, matching worst-case exponent, and two scheduling regimes.
   The scope review pointed out that an absolute fee offset needlessly
   enters the cost and error bounds; the signed-data theorem now removes
   it. The executable list scan was replaced by a verified dense-vector
   and priority-tree variant for its restricted rational metric.
3. **Stress tests and cross-checks.** The error proofs were revisited
   against the actual fan used in each result. Independent reviewers
   checked angle tests, boundary overshoot, and the distinction between
   a Lipschitz field and a jump. A Lean proof of a square-root
   counterexample and exact rational runs check that the improved
   first-order results are not silently extrapolated to all gauges.
4. **Groundwater-specific closeout.** The speed and directional
   assumptions were proved directly from a Lipschitz pore-velocity
   field bounded away from zero. A nonconstant-speed, turning example
   instantiates the theorem in Lean. Separate numerical cases exercise
   genuinely spatially varying anisotropy and drift against an
   independently derived analytic solution.

## Reproduction

- Run `lake exe cache get && ./verify.sh` for the Lean build and an
  axiom audit over the project theorems. The audit shares its dependency
  traversal across theorems and rejects dependencies beyond the three
  standard Lean foundations. As a negative control, adding an independent
  theorem deriving False from a new axiom was rejected by the audit.
- For selected names and exact dependencies, run `./verify.sh --anchors`.
- [regular_validation/README.md](regular_validation/README.md) and
  [regular_validation/hetero_randers/README.md](regular_validation/hetero_randers/README.md)
  reproduce the actual numerical solver experiments. An independent
  replay reproduced the summary values exactly at 8 and 16 intervals
  for both extra spatially varying asymmetric cases; this is a
  reproducibility check, not an interval certificate.
- The executable Lean example is an exact-rational polyhedral solver,
  not the floating-point Randers source benchmarked in Python.
