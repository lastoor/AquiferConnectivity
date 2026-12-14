# Genuinely conic Finsler travel time: Lean 4 revision

This revision separates four questions: which directions are physically
allowed, when a specified target is reachable, when a forward slab can
be discretized and swept, and whether static completion preserves the
original value. They are not interchangeable. Nothing in this package
changes the combined regular-solver pull request.

## 1. Velocity cones, not arbitrary action sets

Write the physical velocity as `W+a u`, with `‖u‖≤1` and `a>0`. A direction is admissible only if its positive ray intersects
that shifted ball. When `‖W‖>a`, some forward directions are already
forbidden. A grazing ray may have a finite closed relaxation time even
when the strict, non-grazing problem is unreachable. “Interior of the
velocity ball” is stronger than “direction strictly inside the cone”:
the fastest velocity in a non-grazing direction is typically on the
sphere, not in the interior.

The varying-wind Lean slab has two transverse coordinates, axial wind
`√2/(1+s)`, and physical self-speed `1/(1+s)`. It is strong-wind
everywhere on `0≤s≤1`. Its normalized directions form a disk; velocities
outside the disk are excluded. The finite-net theorem derives the
strict measurable-control comparison, inward approximation and actual
triangular interpolation for a supplied Lipschitz terminal fee.
It also proves a continuum exact formula for a clipped affine
(nonconstant) terminal payoff and reaches the finite table result
in §5. The
slab is a semi-Lagrangian reverse sweep in a **known progress
coordinate**, not regular label-setting fast marching.

## 2. Point targets and obstacles

In constant strong wind a visible path to a given point has a closed
form (the smaller travel-time root). The Lean theorem quantifies over
integral physical-time controls; it does not assume the candidate
straight segment is optimal. Convex state domains provide visibility.
A separate theorem shows how a forbidden ball at the midpoint makes
the straight-line reachability test insufficient. In one checked
example an axial target reachable in one third of a time unit becomes unreachable
after inserting the obstacle. This is an obstruction, not a solver for
arbitrary obstacles.

For a varying aligned medium with `W(s)²−a(s)²=c≥0` constant,
let `A=∫ ds/(W+a)`, `S=∫ a ds`, and let `d` be the transverse
displacement to the target. On a visible straight transverse segment,
the exact minimum is

```
A + |d|² / (S + sqrt(S² − c|d|²)).
```

Lean proves the lower bound against measurable progress-parametrized
trajectories as well as a minimizing steering control. The strict
reachable condition for `c>0` is `c|d|²<S²`. The relaxed problem
includes equality. For the critical case `c=0` the extra cost is
`|d|²/(2S)`; there is no finite transverse reachability radius. The reciprocal-speed
strong example checks a square-root cusp at the reachable front. An
arbitrarily small endpoint change there can turn a strict reachable
target into an unreachable one; it is not a uniform first-order
point-target regime.

## 3. A head coordinate in Darcy flow

For scalar conductivity and a velocity parallel to `−∇H`,
the proposed progress variable is `−H`. The pointwise
condition `d(-H)(V)>a‖dH‖` makes physical progress positive for every
velocity in the closed control ball, even at points with negative
Cartesian x-velocity. The proof includes a harmonic saddle example
where no common linear progress coordinate works over the whole
domain. This is not a theorem that an arbitrary discretized aquifer has
a nonstagnating velocity field, a global product chart, or a reachable
outlet. Stagnation and grazing require separate assumptions.
The turning-wind Lean example goes further: it derives the affine
control representation and integral trajectories in the head chart,
and instantiates the strict slab error theorem with a finite action
net. The transverse domain for that continuum example is the whole plane, not
an impermeable aquifer with lateral walls. A further theorem,
`Conic.Progress.CapList.turning_table`, supplies a **finite
computational halo**, a concrete strict action list, and an error bound
for requested nodes. Its stereographic net is shared once across all
layers and nodes and does not require a local minimization oracle.
For k≥4 it has O(k¹⁰) visited action entries, two O(k⁶) rows and
one O(k²) action list, and an O(k⁻²) certified value error for the
prescribed spacing. The explicit constant depends on the terminal
Lipschitz bound and is deliberately conservative. The halo is not a
physical lateral wall, and the normalized chart and physical cone are
identified pointwise rather than by assuming the chart is globally
bi-Lipschitz.

## 4. Static completion can remain anisotropic

The ellipsoidal example proves original controlled exit and completed
exit have the same value. Its conic outer shell has a proper Kropina
domain. The completed velocity body is not any translated Euclidean
ball for a nontrivial axis stretch, unlike the earlier radial ball
example. For this family the same hybrid marching output satisfies
`U−u≤b` and `u−U≤b log(1+1/b)`, with `b=23h` for all
allowed axis stretches and `b=6h` for the moderate range in the
formalization. This is an end-to-end example under the completion theorem,
not a license to fill an arbitrary habitat's forbidden directions.
Value preservation does not force a path extracted after completion
to be admissible in the original cone.

## 5. A finite lifted sweep with an audited operation count

For the strong-wind slab in §1, the lifted construction samples tilted
support problems, not a point net of allowable directions. Each support
problem has a scalar bisection implementation with strictly admissible
returned controls. For integer k ≥ 2 and a one-Lipschitz terminal fee
bounded below, Lean proves the value error bound `33/(16 k²)` on the
requested transverse window [−1,1]². The actual lattice pitch is
`1/(2k³)`; progress step is `1/k²`. The finite halo
[−5/2,5/2]² is enough to reproduce all needed values.

For this same algorithm the counted schedule has
`J=k²` layers, `P=(10k³+1)²` halo nodes, and `Q=(6k+1)²`
controls per layer, shared across nodes. It counts `JPQ` candidate
updates, `JQ ceil(log₂(12k²))` scalar bisection cuts, and `2P+Q`
rolling value/action entries. Including bisection work in the real
arithmetic model, this gives O(ε⁻⁵) work for the stated error ε and
this geometry. It is not a general optimality result or compiler
benchmark. The nonlinear terminal distance example is a fee on the
whole terminal slice, not a point constraint.

## 6. A different endpoint method in the aligned constant-gap class

Under the hypotheses of the exact point kernel in §2 with c>0,
a shifted arrival threshold can be tested by a positive-part squared
distance criterion. Lean checks the strict test and a finite sampled
terminal estimate on rectangles: at a grid starting node, a witness
from the first successful time level gives an actual admissible
flight within `δ+√2 K h` of the continuous value (terminal fee
Lipschitz constant K, time threshold spacing δ, transverse pitch h).
The proof rounds an arbitrary terminal competitor inward, retaining
strict reachability even near the front.
With approximate axial integral B and width U, the verified full-terminal
value bound adds `|B−A| + β|U−S|` with
`β=K²/(1+√(1+cK²))`. The chosen witness remains strictly reachable
in the true medium when U≤S (a conservative width). If U>S, the
value bound alone cannot certify feasibility of that witness. These
statements are for a Lipschitz terminal fee, not point-target robustness
at the grazing front.

In the separate numerical implementation periodic squared-distance
transforms perform these threshold tests, and a distinct quadratic
transform handles the critical kernel. The numerical transform's separable
linear-time routine is from the method of
[Felzenszwalb and Huttenlocher](https://theoryofcomputing.org/articles/v008a019/).
Output-linear work for these aligned cases is an operation-count
argument and a numerical test, not a Lean proof of the compiled
transform. Unlike the local slab solver, this endpoint reduction
requires a separable longitudinal medium. Specifically, the numerical
threshold algorithm uses O(N) weighted two-dimensional transforms at
mesh and clock spacing O(1/N) for a fixed strong gap c>0, bounded
Lipschitz terminal data, and O(N) output layers. It takes Θ(N³)
arithmetic work to emit the complete volume, with O(N²) auxiliary
memory aside from stored volume/indices. Constants are not uniform as
c tends to zero; the critical solver uses the separate quadratic
kernel.

For the critical scaled family in §1 with wind reduced to equal the
self speed, Lean derives the endpoint kernel directly and proves that
the full-terminal optimization may safely cap the normalized control
speed by G/(1+t), where G is the terminal Lipschitz constant. The finite
quadratic transform has one-sided error at most
`(2+√2) G h/4` for actual pitch h on a covered grid. This includes
complete rectangles when projection to the box cannot increase the
terminal fee (for example, weighted interior distance wells), or a
sufficient explicit halo. Critical point targets do not inherit that
cap. The exact-real rectangular algorithm is also proved:
`Conic.Envelope.line` verifies the monotone lower-envelope construction
and all minimizing-column outputs of one scan, with at most
`2n+m` stack inspections for n source columns and m sorted queries.
`Conic.Wind.Critical.edt_error` connects two such passes to the
continuum estimate on a box, and `edt_slices` proves at most
`6JP` stack inspections for J nonterminal slices of P sites each.
This is a shared-table operation count. It does not include coordinate
generation, time integrals, the reduction cost of Lean definitions, or
floating-point rounding. This code checks the critical quadratic
kernel, not the strong-wind clock search.

## 7. Numerical validation

See [the Python numerical packet](conic_validation/README.md) for the
actual sampled solver comparisons, independent exact references and
raw tables. The replacement algorithm performs continuous
minimization over each positively interpolated triangle for frozen
aligned-wind data, not a search through preset angular directions.
The physical metric, discretization error and numerical minimization
are still separate. These Python timings and floating-point errors
are not proved by Lean.

## Lean entry points

- Real cones, grazing, and a complete aligned strong-wind slab:
  `Conic.Wind.cone_iff`, `Conic.Wind.grazing_unique`, `Conic.Lift.Wind.finite_wind`,
  `Conic.Lift.Wind.benchmark_error`, and `Conic.Lift.Wind.benchmark_schedule`.
- Point targets, visibility limits, and strict sampled threshold results:
  `ConicImprove.Boundary.point_target`, `ConicImprove.Boundary.obstacle_example`,
  `ConicImprove.Boundary.Aligned.point_target`,
  `ConicImprove.Boundary.Aligned.Ball.finite_transform`, and
  `ConicImprove.Boundary.Aligned.Ball.robust`.
- Critical wind: `Conic.Wind.Critical.endpoint_least`,
  `Conic.Wind.Critical.edt_error`, `Conic.Wind.Critical.edt_halo_error`,
  and `Conic.Wind.Critical.edt_slices`.
- Turning hydraulic-head example: `Conic.Progress.Saddle.physical_law`,
  `Conic.Progress.Saddle.no_linear`, `Conic.Progress.Saddle.reversal`,
  `Conic.Progress.CapList.turning_table`, and
  `Conic.Progress.CapList.turning_counts`.
- Non-isotropic static completion: `Finsler.Completion.Ellipsoid.Shape.filled_not_ball`,
  `Finsler.Completion.Ellipsoid.Shape.larger_fill_shortcut`, and
  `Finsler.Completion.Ellipsoid.Shape.static_3d`.
