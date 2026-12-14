# Independent 3D check: heterogeneous anisotropic Randers

These two extra families add **asymmetry and genuine spatial variation at once**. The orientation and anisotropy ratios stay fixed; speed doubles along x as s(x)=1+x. Both frozen gauge matrix and drift vector vary as 1/s. This is not the general rotating-direction/variable-ratio case, nor a model of a particular aquifer. The exact spatial drift term is a total derivative, so it affects exit choice and times without changing fixed-endpoint geodesic curves.

## Metric and exact reference

On the open unit cube, use escape to the whole exterior with zero data, as in the original numerical validation. Physical time per displacement v is

    F_x(v) = (‖A v‖ − c v_x)/s(x),
    A = diag(a,b,b), a = (β+1)/2, c = (β−1)/2.

Downstream, upstream and transverse unit prices are 1/s, β/s and b/s. The two cases have (β,b)=(3,4),(10,10). The worst-to-best Euclidean gauge bounds on the whole cube have ratios 8.327 and 22.718; these are not just max(β,b) because of speed variation and oblique directions.

Set X=Ax, S=1+λX₁, λ=1/a and η=c/a. Length in the transformed coordinates is Euclidean upper-half-space length divided by S, **minus** the endpoint increment (η/λ)(log S_end−log S). The two x-plane times are β log S and log(2/S). For a transverse plane at signed inward distance d≥0, put R=λbd/S and J=1+R². A minimizing endpoint lies on the perpendicular transverse line; varying its vertical coordinate gives a one-variable objective

    [acosh((w²+J)/(2w)) − η log w]/λ,   w=S_end/S.

With q=log(w/√J), the first term is acosh(√J cosh q), whose derivative increases from −1 to +1 for R>0. The unique optimum is q=asinh(ηR/√[(1−η²)J]). The Python implementation evaluates the first term at the optimum as asinh(R/√(1−η²)), avoiding cancellation near the boundary. At R=0 the optimal value is exactly zero. The minimum over the six support planes equals the first-exit time: every exit path pays at least its hit plane's unconstrained cost; conversely the geodesic to the minimizing plane may be stopped at its first boundary crossing, with no increase in positive-cost travel time. Thus none of these references uses the grid or its solver.

## Results and limits

| Grid intervals | 3× upstream, 4× sideways: sup / relative L² | 10× upstream and sideways: sup / relative L² |
|---:|---:|---:|
| 8 | 4.668% / 4.956% | 6.408% / 4.545% |
| 16 | 2.943% / 2.552% | 4.115% / 2.987% |
| 32 | 3.521% / 1.671% | 3.627% / 1.704% |
| 64 | 2.885% / 1.435% | 1.943% / 0.870% |
| 128 | not run | 0.997% / 0.438% |

Sup error is divided by the maximum exact value sampled on the interior grid. The 3×/4× sequence is **not** monotone in the max norm. These are value checks, not checks of path error, stochastic travel times, or optimal asymptotic convergence order. The actual program kept 2,352 or 768 triangles per node, respectively. Neither fan is assumed to coincide with the formally constructed shell/dyadic fan. The generic transverse estimates for these particular numerical fans are still very conservative (2,244% and 8,343% at n=64); they should not be presented as practical guarantees just because they improve the convergence coefficient under their general hypotheses.

The numerical audit independently recomputes full Bellman minima (all vertices, edges and interiors) at selected grid nodes, checks the six individual analytic branches with a two-step finite-difference dual-Eikonal test, and reoptimizes endpoint height for 256 points per case with a derivative-free interval search. At the coarsest grid it also re-solves with the unmodified NumPy path, including its queue fallback. No reference, floating-point run, or reported benchmark residual is a Lean-checked numerical enclosure.

## Reproduce

From the parent directory, set ALG to the AquiferConnectivity Algorithm directory at the pinned commit (listed in checks.json, with hashes of both required solver source files). Run with the same Python dependencies as the parent benchmark:

    export ALG=/path/to/AquiferConnectivity/Algorithm
    export OPENBLAS_NUM_THREADS=1
    python hetero_randers.py --algorithm "$ALG"
    python hetero_randers.py --algorithm "$ALG" --n 128 --cases graded_randers_10x10 --out hetero_randers/fine

The main and fine outputs are separate. results.csv records all runs, not only the better ones. The numerical code used by this script is unmodified.

## Relation to the finite-branch theorem

This special reference also has the structure needed for the first-order comparison in the companion math: extend each transverse branch via the same signed asinh formula to d<0. Write its value as G(R)/λ. Differentiation simplifies to

    G'(R) = [√(1−η²+R²) − ηR] / (1+R²),
    [η + R G'(R)]² + G'(R)² = 1.

Thus each branch has the calibrated transformed unit gradient, including across its own extended plane. The x branches have it directly. Each extended branch is smooth on S>0; on a fixed stencil collar (S≥1/2 for fine enough h), its second derivatives are bounded uniformly. For fixed acute transformed rays, the one-step aperture budget and overshoot are O(h). The weighted Taylor remainder relative to the positive action cost is also O(h), by the projected-length bound in the parent BARRIER.md. This yields first-order **for this analytic family** once h is sufficiently small; it is not a claim for arbitrary heterogeneous Randers fields. Strict transformed acuteness of the two numerical fans was checked in integer arithmetic independently of the solver's causality test: form doubled transformed offsets by multiplying each original integer ray coordinate by (β+1,2b,2b). The minimum within-triangle dot product is then 16 or 121, respectively. Floating-point minimum cosines for reference are 0.92717 and 0.84119. The geometric checks and the identification of these calibrated branches are not encoded in Lean. The conservative generic bound in the CSV does not use this first-order structure.
