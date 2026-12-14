# Verification and limits of the conic revision

The conic additions were built with Lean 4.19.0 and the pinned mathlib.
Run `lake exe cache get && ./verify.sh` for the project build and
transitive axiom audit. This checks theorems, not title claims: see the
precise assumptions of each entry point.

The work separated geometry, state constraints, finite work accounting,
numerical implementation, hydraulic-head progress, and static
completion. Native GPT‑6.3 Astra Persistent subagents on the cloud
cross-reviewed these components; the root rebuilt successive integrated
snapshots, checked named theorem signatures, and independently replayed
the analytic/numerical comparisons.

- **Cone geometry and values:** verify the strict and closed branches,
  including equality of the relaxed and strict *value* for an appropriate
  full terminal fee. A point at grazing may be unreachable in the strict
  model nonetheless. For point targets the closed forms use a visible
  path/convex transverse domain; the obstacle result is a sufficient
  obstruction, not a general obstacle solver.
- **Numerical methods:** the weighted threshold transform applies only
  to longitudinal constant-gap media. The warped-velocity manufactured
  test instead uses a local piecewise-affine triangular sweep.
  Their measured error and work must be reported separately.
- **Darcy relevance:** the head criterion can give a progressing chart
  where a Cartesian axis fails. The turning example is an analytic
  harmonic field. Its transverse Lipschitz and trajectory bounds are
  chart-based, not global ambient bounds. It is not a new set of
  particle-tracking experiments or a test on a fitted groundwater model.
  The turning-flow table is a constructive reference, not a practical
  baseline: even the smallest certified resolution at H=1 allows
  2,265,025 actions per node in its shared list.
- **Complexity:** the lifted finite-table proof verifies counts of real
  arithmetic stages and shared scalar bisection cuts. The separate
  periodic distance-transform timings are compiled Python/Numba
  experiments, not Lean runtime proofs. The exact-real critical rectangular transform has a separate
  Lean proof of its two-pass stack-inspection count. It does not certify
  strong-wind clock search or floating-point rounding. A full-volume output bound does
  not imply that producing a single slice or an implicit representation
  costs as much.
- **Static completion:** the anisotropic ellipsoid example proves
  equality of optimal values under a verified fill, not preservation
  of all paths. Its stronger logarithmic error estimate is tied to the
  explicit radial structure after the ellipsoidal transform.

Independent numeric replay matched 60 constrained local triangle
minimizations to 1.15×10⁻¹³ and 80 exact-kernel flight integrals to
3.34×10⁻¹⁶ absolute in float64. The root also ran all 30 solver tests with the pinned original
`Algorithm` source supplied.
These are reproducibility checks, not interval certificates.
