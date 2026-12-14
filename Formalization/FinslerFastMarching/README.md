# 3D Finsler fast marching — Lean 4 formalization

For the revised regular theorem, see [Regular 3D revision](REGULAR_REVISION.md).
For the new conic results, start with [Conic 3D revision](CONIC_REVISION.md) and [verification and limits](CONIC_REVIEW.md). The prior regular and conic proofs remain in the project.

The two schemes use different causal orderings. The regular scheme minimizes a frozen Finsler cost over a simplicial stencil and orders labels using a strict predecessor gap. The conic scheme here is the positive-progress slab scheme; it orders slices by a prescribed increasing coordinate. It is not a theorem for arbitrary cones that lack such an ordering.

## Reproduce

This project pins Lean 4.19.0 and mathlib 4.19.0 (see `lean-toolchain` and `lake-manifest.json`). With the [Lean toolchain manager](https://github.com/leanprover/elan) installed, run from the extracted directory:

```sh
lake exe cache get
./verify.sh
```

Plain `lake build` checks the project without the extra axiom audit. `verify.sh` builds the project and checks the transitive axiom dependencies of every theorem in the imported project modules. Pass `--anchors` to print a per-theorem report for the named entry points. The allowed foundations are `propext`, `Classical.choice`, and `Quot.sound`. Explicit local theorem hypotheses are not new axioms; consult the scope notes below before interpreting a conditional result as an end-to-end proof.

## Mathematical sources

- Jean-Marie Mirebeau, [*Efficient Fast Marching with Finsler Metrics*](https://arxiv.org/abs/1208.1430). The 3D constructions in the accompanying regular theorem are extensions, not a formalization of a theorem already stated there.
- Miguel Ángel Javaloyes, Enrique Pendás-Recondo and Miguel Sánchez, [arXiv:2203.13391](https://arxiv.org/abs/2203.13391), for the geometric conic setting. The numerical slab scheme is the one in the accompanying conic theorem.

## Start here

| Case | Entry point | What the theorem checks |
| --- | --- | --- |
| Regular 3D | `Finsler.Regular.adaptive_3d` | Constructs a finite Cartesian stencil and exact single-pass solution; gives the boundary-inclusive error versus the infimum of integrated Finsler length of piecewise-`C¹` exit paths, along with oracle work bounds. |
| Regular, supplied stencil | `Finsler.Regular.regular_fast_marching` | Proves uniqueness, exact bucket ordering (with unrounded labels), one write per interior node, reverse face-incidence counts, and the error for a certified triangular stencil. |
| Conic forward slab | `Conic.Global.conic_error` | Proves the rate against the strictly admissible measurable-control value, for normalized trajectories on a forward slab; retains the geometric moment, retraction, physical net, and trajectory hypotheses. |
| Conic static completion | `Finsler.Completion.conic_3d` | Shows the filled convex velocity body preserves a certified Lipschitz intrinsic eikonal value and transfers the regular solver and estimate. |
| Kropina counterexample | `Finsler.Completion.Kropina.continuous_unbounded` | Proves unbounded finite arrival costs for reachable points arbitrarily close to the source, so a uniform theorem without reachability hypotheses is not valid. |

For the regular solver, the uniform error is bounded by
`b + A*ε + B*δ/ε`, optimized as `b + 2√(ABδ)`, with the constants
in the written theorem and `δ` an upper bound on the largest physical offset. The
Cartesian bound at fixed gauge is `O(√(hκ))` in the stated refinement
regime. For a conic slab the bound has terms `τ + h²/τ + h/√τ + η`.
The conic sweep counts exactly `J*P*Q` candidates for `J` layers,
`P` nodes and a padded table of `Q` representative controls per node.
Work counts are in an explicit oracle/sweep model: they do not verify a
particular heap, mesh generator, point-location routine, or Python solver.

The regular and conic results concern values, not convergence of the
selected minimizing curves. Static completion in particular does not
make every trajectory of the completed problem physically admissible.

## Scope and remaining bridges

- **Regular geometry.** The end-to-end adaptive theorem uses an explicit
  causal, complete triangular cover with primitive integer rays,
  `O(κ)` faces per node and lattice radius `O(κ)`, for
  `κ = M/m`. The `O(√κ)` lower bound in the all-data causal
  simplex class is checked for an explicit family
  (`Finsler.StencilCount.sharp_lower`). The separate revision proves a matching O(√κ) upper count for a
  complete integer-ray cover and connects it to the solver. This is not
  a small-constant or construction-time theorem. The probe
  count excludes integer-ray reduction and assembly.
- **Conic forward slabs.** This requires an everywhere-forward
  normalized model with a full terminal slice. The theorem takes the
  local integral trajectories and Lipschitz/convex structural
  assumptions, a net of attainable velocity/cost pairs, and certified
  retraction and barycentric errors as inputs. It proves the comparison
  against an infimum over measurable controls with an integral flow
  equation, not a discrete control value in disguise. It does not
  construct a manifold atlas, prove general ODE existence, or claim
  the faster lifted implementation from the written analysis.
- **Conic static completion.** The generic theorem requires
  reachability, a Lipschitz original conic exit value, and the
  original Hamiltonian test inequalities. The separate radial example
  proves these properties for a concrete conic control field.
- **Numerics.** The proof does not certify floating-point code. A
  separate theorem bounds the accumulated error of any candidate
  label vector with a certified full Bellman residual.
