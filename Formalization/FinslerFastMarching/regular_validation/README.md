# Regular 3D box-escape validation

This is a reproducible experiment with the actual [AquiferConnectivity numerical solver](https://github.com/lastoor/AquiferConnectivity/tree/07a08f525fad5245e09c277c884b5b90b01ec170/Algorithm). It is **not** a floating-point verification by Lean or a timing experiment on the adaptive proof construction. The numerical code uses a smaller, norm-specific uniform cube fan and exact-order binary heap. The figure compares the original radius-based estimate with the revised transverse and soft-minimum estimates, each evaluated for the **actual offsets** of this fan. It never substitutes a different fan into an automatic or adaptive theorem.

## Reproduce

From this directory, set ALG to the numerical checkout's Algorithm directory at the revision linked above. The formalization branch need not include that numerical branch. Two source files are verified by SHA-256 before importing. Python 3.12.16, NumPy 2.5.5 and Numba 0.68.1 were used for the tables; Matplotlib 3.10.8 for the figure. The normal 2D dependencies, FlowSimulation, GPU and external datasets are not needed.

```sh
export ALG=/path/to/AquiferConnectivity/Algorithm
export OPENBLAS_NUM_THREADS=1
python benchmark.py --algorithm "$ALG"
python benchmark.py --algorithm "$ALG" --out fine_results --n 128 \
    --cases drift_tilt10 randers_10x graded_tilt4
python checks.py --algorithm "$ALG"
python barrier.py --algorithm "$ALG"
python quality.py --algorithm "$ALG"
python figure.py
```

The first sweep took 31 seconds, the three fine runs 122 seconds, and the orientation check 10 seconds on the shared CPU. Timings include warm-up and audits; the separate setup and heap columns exclude JIT compilation. Field errors and timings are not expected to be bitwise identical across machines.

## What was solved

Interior nodes of the open unit cube are (i,j,k)/n, i,j,k=1,…,n−1. The entire exterior stencil collar has zero cost, not just the surface nodes. At each node, the metric is

    F_x(v) = (‖A v‖ − c e·v) / s(x),    A = b I + (a−b) e eᵀ,
    a = (β+1)/2,  c = (β−1)/2,  s(x) = 1+g x₁.

The code uses direction=to_source, speed vector s(x)e, perp_ratio=1/b and back_factor=β. This is an escape value **from** the current point, not an arrival value from sources. The eight deterministic cases are listed in benchmark.py. In these cases b≥a≥1, so the minimum unit cost is 1/(1+g); the maximum is obtained by maximizing the concave scalar function √(b²−(b²−a²)t²)−ct over −1≤t≤1. Its maximum is M, and gM bounds the spatial Lipschitz constant. The 10× upstream/sideways case is **not** κ=10: oblique directions raise κ to 11.3592.

For g=0, the unit ball is an ellipsoid centered at c e/β, with longitudinal radius a/β and transverse radius a/(b√β). Its support H(n) is computed analytically. For a face with outward normal n and inward distance d, the time to the supporting plane is d/H(n). The minimum over the six planes is exact: no path can cover the required normal distance faster, and a supporting velocity gives a straight path to a minimizing plane. Hitting another plane earlier would contradict minimality.

For g>0 we use β=1 and e perpendicular to the x-axis. In coordinates X=A x, S=1+g x₁=1+(g/b)X₁ and the metric is Euclidean length divided by S. Put λ=g/b. This is the upper half-space metric scaled by 1/λ. The two x-plane times are log S / λ and log[(1+g)/S] / λ. To a transverse face the time is asinh[λ d/(S H(n))]/λ, where H(n)=‖A⁻ᵀ n‖ and d is the original Cartesian face distance. Indeed the transformed transverse plane is vertical, and its signed distance function above has Euclidean gradient norm 1/S in X-coordinates. The perpendicular hyperbolic semicircle realizes equality; equivalently follow the negative metric gradient to the plane. Taking the minimum again gives the full exit value. No grid solution enters either reference.

## Audits and interpretation

- See regular_accuracy.pdf or .png and the raw CSVs under results/ and fine_results/. In the first sweep n=8,16,32,64; three more demanding cases additionally use n=128 (2,048,383 interior unknowns). Errors are normalized **maximum absolute** error divided by the maximum exact sampled value, not the maximum of pointwise percentages. Relative L² is separately recorded. Results do not certify general convergence order.
- At κ=10 (tilted drift), the normalized maximum error fell from 13.31% to 1.02%. At κ=4 and n=64 the axis-aligned and tilted ellipsoids gave 0.115% and 3.253%. An 18-direction hemisphere sweep for the κ=10 drift at n=32 gave 0.406%–4.155%, median 2.316%. The three additional orientation controls are separately labeled. Orientation matters even with identical principal costs.
- On the coarsest mesh of each primary case, the unmodified NumPy direct-collar solver (bucket or documented heap fallback) and the compiled heap with an explicit padded exterior agreed to 1.78×10⁻¹⁵. Replacing the collar by a single surface layer **changes the optimization problem** for longer rays; the maximum observed discrepancy was 0.164 in absolute time. The thin-mask columns record this control, not the primary results. Unrun entries are blank.
- The NumPy support minimizer independently recomputed every ray, edge and triangle at 3,464 deterministic sample nodes, including the largest error location in each field. The maximum sampled absolute Bellman defect was 1.34×10⁻¹⁵ or less. This neither encloses rounding errors nor certifies an unsampled global residual. All 32,768 random continuum checks passed the two-scale gradient consistency test and had dual Eikonal residual below 2.8×10⁻¹⁰. The references vanish on each face; reversing the original drift and reflecting the box preserved the numerical solution.
- For tilted drift at κ=10, n=128 the original / transverse / soft-min bounds are 553.48% / 78.19% / 15.53%, versus 1.016% measured. For tilted graded speed at κ=8 they are 1,139.59% / 564.06% / 34.53%, versus 1.064% measured. Transverse can be sharper than soft-min (see the axis-aligned ellipsoid); neither expanded theorem dominates the other for every mesh.
- See BARRIER.md for derivations, exact Lean scope and how the geometric checks relate to the numerical observations. The numerical results are not path convergence tests, injection-to-outlet predictions, a discontinuous-aquifer theorem, or measurements of Lean runtime.
