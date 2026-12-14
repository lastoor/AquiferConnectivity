# A shared distance transform for all downstream slices

**Scope.** A longitudinal Euclidean navigation problem in three physical dimensions, not a general manifold algorithm. The transverse state is a closed rectangle, with state constraints at its sides. The prescribed velocity in physical time is
`(w(x),0,0) + a(x)e`, where `|e|=1`, `a>0` and `c=w²−a² ≥ 0` is **constant**. Thus both speeds and the local aperture can vary. The code takes exact suffix integrals as data; any quadrature error is separate. A flat periodic extension and sparse terminal masks are tested separately. There is no interior obstacle mask, lateral exit fee, or dependence on transverse position here. See [README](README.md) for a distinct local solver that accepts transverse variations.

## 1. Physical kernel and reachability

Write the path as a graph over strictly increasing downstream position x. For a transverse slope v per unit x, the positive clock t satisfies
`(1−wt)²+|v|²=a²t²`. Choose the smaller root, including its critical limit:

    L(x,v) = 1/(w+a) + |v|²/(a+√(a²−c|v|²)).

The strict branch has positive discriminant. Indeed the physical velocity dotted into the unit self-direction equals `√(a²−c|v|²)/(at)`. For each requested x before the outlet X define

    A(x) = ∫[x,X] 1/(w+a) ds,    S(x) = ∫[x,X] a ds.

For a displacement d in the transverse plane, set r=|d|. A prescribed point is strictly reachable iff `c r² < S²`, and its least time is

    P(x,r) = A + r² / (S + √(S²−c r²)).

For the relaxed problem replace < by ≤. At x=X only the coincident point is reachable in this graph model. The distinction is material: at `a=1/(1+x)`, `w=√(1+a²)`, x=0, X=1, the critical displacement is r=log 2. Just inside, the cost approaches 1.2220161771. Exactly there, a strict trajectory does not exist. The relaxed one does. Beyond the front neither reaches. This is not a reachable point with a large regularized penalty.

**Proof.** In transverse time `dσ=a dx` the excess over A is the integral of `f(b)=|b|²/(1+√(1−c|b|²))`, where `b=v/a`. For c>0 this is `(1−√(1−c|b|²))/c`, convex on the closed ball; for c=0 it is `|b|²/2`. A strictly interior average stays strictly inside since positive slack integrates to a positive number. Jensen gives the lower bound `S f(d/S)`. Equality is attained by `v=a d/S`, so the transverse path stays on the straight segment between the two endpoints in any convex transverse domain. The displacement is **not** in general linear in x. This argument uses finite clock and integrable speed. [BoundaryAligned.lean](../ConicImprove/BoundaryAligned.lean) proves the integral result by support inequalities; [BoundaryKernel.lean](../ConicImprove/BoundaryKernel.lean) proves navigation and root selection. [BoundaryReciprocal.lean](../ConicImprove/BoundaryReciprocal.lean) treats the varying test profile and the front.

## 2. One decision plane serves every strong-wind slice

Let the terminal fee be G and the start y be a grid node. For c>0 subtract `A+S/c` from total cost. For terminal z, the remaining expression, on the strict domain, is

    G(z) − √(S²−c|y−z|²)/c.

The key is to query a **half-line** rather than a single point on a ball. For a threshold t, an admissible site with shifted cost strictly below t exists precisely when

    D_t(y) = min_z { c|y−z|² + [c max(G(z)−t, 0)]² } < S².

This equivalence follows immediately by taking the positive square root, using the strict comparison to preserve strict feasibility. The positive part matters when t passes G(z): an arbitrarily narrow near-grazing interval cannot be skipped. A full square without the positive part would fail that test. [BoundaryBall.lean](../ConicImprove/BoundaryBall.lean) gives the score equivalence and first-hit criterion.

For clock spacing δ>0, put `L=ceil((max G−min G + Smax/c)/δ)` over finite terminal sites. Set `t₀=max G−Lδ`. It cannot hit; the last threshold `t_L=max G` captures every strictly reachable grid problem. The code visits `t_j=t₀+jδ`, j=1,…,L. At each y the suffix widths S are sorted from largest to smallest. When the strict test first passes, recover the terminal site witnessing the minimum and compute **its actual feasible cost** `P(x,|y−z|)+G(z)`, not the clock threshold. Advance that y's cursor until the next radius fails, then continue with the next threshold. The same distance plane and its same minimizer apply to every S that passed. This is a global endpoint algorithm, not a layer-by-layer numerical time integrator.

**One-sided error.** At a first hit t, the preceding level t−δ did not hit. The selected site's shifted cost is below t, while every eligible grid site has shifted cost at least t−δ. The clock loss is therefore at most δ, with no angular sampling or lower clearance assumption. For an arbitrary feasible continuum endpoint, round each coordinate of its displacement toward the source by truncating its magnitude to a multiple of h. The new site remains in the rectangle, is no farther from the source and moves by at most √2 h. Thus neither feasibility nor running cost worsens, and a K-Lipschitz fee increases by at most √2 Kh. No assumption that an optimal endpoint is attained is needed:

    0 ≤ recovered cost − continuum infimum ≤ δ + √2 K h.

[BoundaryGrid.lean](../ConicImprove/BoundaryGrid.lean) and [BoundaryCertificate.lean](../ConicImprove/BoundaryCertificate.lean), theorem `ConicImprove.Boundary.Aligned.Ball.finite_transform`, formalize the exact-real rectangular result. In the code the theorem's lower bound b is `max G−Lδ+Smax/c ≤ min G`. This theorem does not certify the compiled distance transform, its timing or floating-point comparisons.

## 3. Implementation and operation count

In [ball_transform.py](ball_transform.py), `_edt2` separates the y and z minimizations. Each one-dimensional line minimizes `f_i + b(j−i)²` with b>0. After the common `b j²` is removed, lines have slopes ordered by i. Keep active sites and their first winning abscissas on a stack. The intersection of p<q occurs at `(p+q)/2 + (f_q−f_p)/(2b(q−p))`. Pop while the intersection precedes the current site's first win. Such a popped site cannot win over a positive interval; ties are immaterial. Each site is pushed once and popped at most once; queries in increasing j use one advancing pointer. Carry argmins through both passes. This is the familiar [squared Euclidean distance-transform primitive](https://theoryofcomputing.org/articles/v008a019/), not a novel claim about that primitive. Periodic lines use three copies, sufficient to include a nearest image for every query.

With P transverse nodes, J nonterminal slices, and L thresholds, the actual algorithm takes **O(P(L+J))** scalar operations in a unit-cost real-arithmetic model. Each threshold requires O(P) for weights, transforms and one failed or completed cursor check per node. All successful checks together advance at most JP times. Storage is O(P) working memory plus O(JP) returned values and optional terminal witnesses. Input A,S requires O(J) storage. With `J≈N`, `P≈N²`, `h≈δ≈1/N`, fixed positive c and bounded terminal range and Smax, the volume needs **Θ(N³)** work and has **O(1/N)** maximum absolute error. The lower bound is only the cost of writing the explicit volume. The factor Smax/c can be large near critical wind; this is not a uniform-in-c complexity result. No complexity claim here covers the cost of obtaining general integrals to prescribed accuracy.

**Exactly critical, c=0.** The kernel is `A+r²/(2S)`. Compute one weighted transform per slice with weights G and quadratic coefficient `h²/(2S)`, and no clock grid. This gives the exact finite-site minimum in O(PJ) operations. The same rounding proof yields √2 Kh; this conservative common bound is in the CSV and figure. On the reciprocal closed-box test [WindCriticalGrid.lean](../ConicImprove/WindCriticalGrid.lean) gives the stronger bound `(2+√2)Kh/4` with its coverage condition. In that test projecting any external lattice vertex onto the grid-aligned rectangle cannot increase its distance to either well or the start. Hence the finite transform dominates every such candidate in the required direction. At h=1/128 and K=1.35 the stronger bound is 0.00900232 absolute, or **0.4610%** of the maximum exact sampled value, compared with 0.3701% measured.

**Extensions and exclusions.** For a flat torus use a shortest lift, round toward the source, then wrap. For excluded terminals, `+inf` denotes no allowed endpoint there. The finite-site clock estimate still holds when a feasible site exists; a non-hit at the final threshold indicates no strictly reachable site. The continuum K-Lipschitz estimate does **not** apply to a sparse mask. The code checks the strict radial inequality again before evaluating a witness; as in any unvalidated float64 calculation, do not infer a proof of near-grazing classification from those comparisons. The mask is for terminal points only, never intermediate obstacles.

## 4. Measurements

Run `python ball_benchmark.py` from this directory. [volume.csv](ball_results/volume.csv) uses the reciprocal field, the two off-grid wells defined in [README](README.md), exact A,S, h=2/n, J=n/4, and δ=h when c=1. In the box n is the **interval count** and there are n+1 nodes on each axis. The periodic grid omits the duplicate endpoint. Timings are median wall seconds over three warmed CPU solves, including the output allocation, excluding reference values, integral preparation and compilation.

| Domain and gap | Nodes incl. terminal | 2D transforms | Measured maximum / scale | Common bound / scale | Seconds |
|---|---:|---:|---:|---:|---:|
| Box c=1 | 257² × 65 | 287 | 0.4391% | 1.2689% | 0.631 |
| Box c=0 | 257² × 65 | 64 | 0.3701% | 0.7638% | 0.189 |
| Periodic c=1 | 256² × 65 | 232 | 0.5949% | 1.7190% | 1.433 |
| Periodic c=0 | 256² × 65 | 64 | 0.4941% | 1.0197% | 0.339 |

Here scale is the maximum absolute exact value on the same volume, not a pointwise relative denominator. [clock.csv](ball_results/clock.csv) holds the closed 33×33 grid and eight layers fixed. Against all terminal pairs, reducing δ from 1/4 to 1/1024 reduced maximum clock error from 0.09299 to 0.000493; the spatial discrepancy stayed at 0.04389.

[sparse.csv](ball_results/sparse.csv) uses one exact target at the center of an 81×81 grid with h=1/64, c=1, a=1, w=√2 and 32 nonterminal progress widths. Of 209,952 queries, 35,572 are strictly reachable, 216 exactly grazing and 174,164 outside. The integer squared-radius oracle and transform agreed on every mask entry; the largest finite discrepancy was 4.44×10⁻¹⁶. [hinges.csv](ball_results/hinges.csv) tests interior, switching and zero-fee branches of the clipped-affine examples. Neither reachability nor an optimal-control time is a measurement of passive particle transport.
