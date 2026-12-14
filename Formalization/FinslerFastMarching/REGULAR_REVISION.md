# Regular 3D Finsler fast marching: revised theorems

This revision separates stencil size, marching work, accuracy, and
performance of an implemented solver. They are not interchangeable.

## Target metric

The application is a **heterogeneous, anisotropic regular Randers
metric**, with the preferred direction and cost obtained from the
local pore velocity. The proof is for the value of the Randers
variational problem, not the arrival time of a passive Darcy particle.
A finite upstream penalty is not an excluded cone direction. The
general theorems below permit spatial variation under uniform
nondegeneracy and spatial Lipschitz bounds.

The application entry point is `Finsler.Groundwater.Flow.switched_3d`.
Given a Lipschitz pore-velocity field V with `0 < s_min ≤ ‖V‖ ≤ s_max`
on the whole closed domain, Lean derives the gauge hypotheses from the
field itself. In the calibrated 10× upstream and cross-flow case the
supplied comparison constants are
`m=1/s_max`, `M=√(4000/31)/s_min`, and
`L=√(6511/31) Lip(V)/s_min²`. The positive speed assumption is
essential. Stagnation, jumps in the input rather than a Lipschitz
interpolant, and uncertainty in the input velocity are not covered.
The supplied contrast includes speed variation and oblique directions;
the two directional 10× requirements do not imply κ=10.
`Finsler.Groundwater.ten_oblique` proves the angular peak is attained
at signed directional cosine `−√(10/31)` to the local velocity.
`Finsler.Groundwater.Example.ten_run` instantiates the theorem for
`V(x,y,z)=(2+x,−y/2,−z/2)` on the unit ball. Lean checks that both
speed and direction vary, and checks the bounds and march for all
positive spacings. This is a manufactured field; it does not certify a
numerical Darcy solve or reconstruct a transport path. The sharper
bounds for homogeneous media are special cases, not the primary
application.

## Main theorem

Let Ω be a nonempty bounded open convex subset of ℝ³. The escape value
is the infimum of the integrated Finsler cost over actual piecewise-C¹
paths from the current point to the boundary. The zero-exit case uses
zero data on the whole exterior stencil collar. Each gauge is convex,
positively one-homogeneous, uniformly comparable to the Euclidean norm
with constants m and M, and Lipschitz in position with constant L.
Write κ=M/m, h for the lattice spacing, r for the inradius,
N for the number of interior grid sites, and δ for the physical radius
bound of the stencil.

`Finsler.Regular.switched_3d` and `sharp_3d` prove the existence of complete primitive
integer directional covers with O(√κ) triangular records per site and
O(κ) integer radius, and that one exact label-setting pass solves the
resulting triangular Bellman system uniquely. Affine normalization,
the real inset cover, clipping, and integer rounding that preserves
directional coverage are proved in the package, not taken as inputs.
Faces can overlap and need not form a conforming triangulation.
`Finsler.Regular.sharp_worst_case` gives a matching worst-case lower
bound on records for the all-data causal triangular-cover model,
not a lower bound for arbitrary solvers or an implementation benchmark.

The existing first-order and square-root terms in the general certified
value estimate do not yield a κ-uniform O(√(hκ)) bound. For example,
if m, L and the domain are fixed, substituting δ≤Cκh in the old
estimate gives O(κ²√h+κ²h). This point matters when comparing metrics
at the same spatial resolution. Absolute and relative errors must
also be distinguished; an error normalized by Mr is not necessarily
an error normalized by the actual maximal escape time.

## What work is counted

The sharp integer cover has a certified factor 1,865,493,510 in
front of √κ. The hybrid theorem instead chooses the smaller of that
count and the dyadic budget min(41,616κ, 576κ²). In the dyadic branch
the radius bound is 3√3κ grid units and the cost of an individual
physical ray is at most 6Mh.

The switched theorem uses dense exact buckets when N≥κ and a blocked
priority scheme otherwise. In the stated real-arithmetic event model,
with the certified geometry, point/face incidence data and exact face
minimum oracle already available, it gives O(N√κ(1+c)) marching work
for fixed domain shape, including the priority operations.
`Finsler.Regular.switched_worst_case` gives the matching lower bound
in that model for the broader gauge class. We have not proved the
matching lower bound restricted to the velocity-aligned Randers
subclass. `Finsler.Regular.pruned_3d` also bounds exact gauge
queries for the dyadic branch by `N min(104040κ,1440κ²)`; this does
not count integer conversion, incidence assembly, or shell setup. The sharp proof bounds records and
performs exact mathematical comparisons of local minima. It does not benchmark the construction,
verify floating point, or make the black-box face minimization free.
The asymptotic sharp face theorem has a large certified universal
constant and does not predict that the sharp construction wins on
realistic cases. The executable rational priority proof and the compiled
floating-point benchmark below use different, explicitly identified
stencils. Neither counts as an implementation of the sharp general
integer cover.

## Accuracy and scope beyond the baseline

- For constant-in-space gauges, `Finsler.Accuracy.homogeneous_error`
  separates a first-order upper boundary term from an underestimation
  term controlled by the transverse spread of the three rays.
  `adaptive_homogeneous_3d` and `cartesian_homogeneous_3d` instantiate
  that result for their own certified stencils.
- `Finsler.Regular.Dirichlet.adaptive_3d` extends the result to
  compatible nonnegative terminal fees with Lipschitz constant at
  most m. It proves the estimate for the integral exit value plus
  the terminal fee, not arbitrary boundary traces or a point source.
- `Finsler.Execute.face_exact` reduces the continuous simplex
  minimization to at most seven exact candidates in the specified
  octant polyhedral model; this is not graph Dijkstra or a
  discretization of barycentric weights. `Finsler.Execute.Cube.cube_3d`
  checks a rational 3D implementation against the full real-weight
  Bellman problem and its actual continuum exit value. `Finsler.Execute.Fast.priority_3d` verifies the dense-vector and
  priority-tree implementation for this class, with a counted number
  of readiness/refresh and face candidate events. Exact rational
  arithmetic is distinct from a floating-point certification and the
  event count is not a bound in bit operations.
- For node-dependent Randers faces, `Finsler.Execute.Randers.check_sound`
  proves an exact rational primal/dual enclosure of a triangle's
  continuum-in-weights minimum, not just a sampled residual.
  `Submission.full_residual` and `Submission.certified_path_error`
  show how complete and faithful face data would certify the residual
  and propagate it to a value error bound.
  `Finsler.Groundwater.Flow.certified` connects that certificate to
  the velocity-defined marcher. To use it, all nodes and faces must
  be covered and the supplied rational transforms must faithfully
  enclose those of the physical metric. The particular end-to-end
  certificate requires the audited residual to be smaller than
  `h/s_max` and the moderate contrast condition
  `κ ≤ 2×10⁹`. This package does not run
  such a certificate over the existing floating-point production
  fields; a production optimizer and independently verified
  materialization of its entire face data are still needed.

## Which accuracy claims can be sharp?

- **General Lipschitz gauges.** A second, geometry-sensitive estimate
  uses the transverse defect of the three interpolation rays about their
  mean direction. It preserves constant-gauge asymmetry and works with
  position-dependent F through controlled changes of a near-optimal path.
  Its certificate-level bound has the form
  `b + M[(1+3Lr/m)R + √((1+2Lr/m)qκr)]`,
  with a boundary shield b, a step reach bound R, and a transverse
  spread-to-step budget q. For example, the dyadic moderate branch
  derives q≤h/2 and R≤9κh, not merely assumptions. See
  `Finsler.Accuracy.variable_error`, `sharp_general` and
  `Finsler.Regular.moderate_3d`.
  It is not uniformly tighter at every coarse mesh; where both bounds
  apply one may use the smaller.
- **Homogeneous Randers polytopes.** `Finsler.SoftMin.cartesian_polytope_3d`
  proves first-order convergence on each fixed such polytope for the
  constructed Cartesian fan, including at ridges of the value function.
  A soft minimum of affine plane costs absorbs interpolation spread
  without paying the generic square-root loss. The supplied-fan theorem
  gives `max(b, σ log k)` under its finite angular certificate,
  with b the collar overrun and k the number of supporting planes.
  `Finsler.Accuracy.randers_3d` gives O(h log(1/h)) for a
  homogeneous Randers gauge on arbitrary bounded open convex domains.
  Neither rate is asserted for arbitrary heterogeneous Randers fields.
- **The square-root rate cannot just be replaced by O(h).**
  `Finsler.Regular.OctantTie.sharp_3d` proves an explicit matching
  square-root obstruction in the broad class, for a fixed asymmetric
  nonsmooth octant gauge on its own unit ball and a fixed exact causal
  stencil. Two equally good exit directions make interpolation spread
  matter at first order in the stochastic displacement. This does not
  contradict the smoother Randers result and is not a lower bound for
  all possible schemes.

The checked material-interface example
`Finsler.Regular.Layer.Medium.transmission_3d` treats a single planar
step in a calibrated 3D problem: the exact same rational priority update
is exact when the grid contains the interface and has a closed-form
first-order error otherwise. Its lateral exit penalty is chosen for
calibration and need not be the continuous lateral trace of the
interior value. The separate thin-sheet obstruction proves
that an unfitted nodal method cannot in general recover propagation
along a zero-thickness fast inclusion that it never samples. Neither
is a general transmission or obstacle theorem.

## Numerical evidence

[Benchmark scripts, exact references and results](regular_validation/README.md)
exercise the published AquiferConnectivity numerical code with analytic
escape-time references, including oblique asymmetric and smoothly
varying metrics. This is not a test of the noncomputable construction.
Errors are maximum nodal absolute errors divided by maximum exact
nodal value. Across 35 fields and an independent orientation sweep,
the compiled solver agreed closely with the exact reference as the
mesh was refined; on the 2,048,383-node κ=10 tilted drift instance
the measured normalized error was 1.016%. At fixed κ=10, variation
across grid orientations was substantial. See the figure and raw CSVs
rather than interpreting a worst-case bound as a prediction.

A separate [heterogeneous Randers benchmark](regular_validation/hetero_randers/README.md)
adds spatial speed variation and nonzero drift in the *same* 3D field.
For 10× upstream and transverse costs the supplied contrast was about
22.72; at 2,048,383 interior nodes the measured normalized maximum
error was **0.997%**, and relative L² was **0.438%**. The strongest
test kept fixed orientation and local cost ratios while speed doubled
across the cube. The general theoretical bound evaluated on that fan
was still over 4,000% of its peak. These are analytic-reference
experiments, not formal error enclosures or evidence of a general
first-order rate for varying directions. The written special graded
calculation has extra branch structure not present in arbitrary fields.
