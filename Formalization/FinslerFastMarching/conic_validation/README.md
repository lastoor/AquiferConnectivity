# Numerical checks: genuine 3D wind cones

There are two different numerical methods here. Neither is a label-setting fast-marching method or a passive Darcy tracer.

* [ball_transform.py](ball_transform.py): **global terminal transform** for a longitudinal wind with constant squared gap, including critical wind. This is the fastest and best-controlled option for that family. [Derivation, Lean scope and timings](BALL_TRANSFORM.md). On the largest closed box, 4,293,185 values took 0.631 s for strong and 0.189 s for critical wind. Maximum errors were 0.439% and 0.370% of the corresponding maximum reference values.
* [aligned.py](aligned.py): **downstream layer sweep** with continuous actions and piecewise-affine interpolation. It also accepts speeds that vary across each transverse plane and different strong/critical regions. Unlike a sampled sphere, this algorithm eliminates the angular discretization in its local problem. It does not eliminate spatial interpolation or coefficient-freezing error.

The [transform figure](conic_transform.pdf) and [slab figure](conic_slab.pdf) are also supplied as PNGs. These are new, synthetic, controlled navigation tests. They are **not** a 3D aquifer experiment, the regular Randers solver, or a verification of the floating-point implementation by Lean.

## Reproduction

From this directory, in a Python environment with NumPy, Numba, SciPy, pytest and Matplotlib. Tested versions: Python 3.12.16, NumPy 2.5.5, Numba 0.68.1, SciPy 1.17.0, pytest 9.2.0, Matplotlib 3.11.2. The two solvers themselves require only NumPy and Numba. No GPU, external data, aquifer solver or 2D package dependencies are needed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ALG=/path/to/AquiferConnectivity/Algorithm
python -m pytest -q test_aligned.py test_ball_transform.py
python audit_crosscheck.py
python benchmark.py --algorithm "$ALG"
python ball_benchmark.py
python figure.py
```

The full suite passes **30 tests when ALG is set**. Without it only the production integration test skips; the independent solvers, ball benchmark and saved tables still work. Both benchmarks accept `--quick` and use separate quick-output directories by default. For the baseline, set ALG to a checkout containing [the original 3D solver](https://github.com/lastoor/AquiferConnectivity/blob/07a08f525fad5245e09c277c884b5b90b01ec170/Algorithm/src/fmm_core/fm_3d.py) or its compatible regular update. The two accepted full-file SHA-256 digests are pinned in [benchmark.py](benchmark.py); their conic solver and helpers match. The measured source digest is in [run.json](results/run.json). The numerical comparison directly calls the unmodified `solve_conic_slab_3d`, not an in-house emulation. Do not overwrite the saved full CSVs with partial runs.

For new data, the choices of boundary, coordinates and sample positions are explicit:

```python
import numpy as np
from aligned import solve_aligned
from ball_transform import solve_ball
from reference import coefficients, integrals, grid, payoff

J, n = 16, 64
g = payoff(*grid(n))                               # shape (z,y), periodic
w, a = coefficients('strong', (np.arange(J)+.5)/J) # one sample per step
tri = solve_aligned(g, w, a, dx=1/J, h=2/n, boundary='periodic', policy=True)
A, S, c = integrals('strong', np.arange(J+1)/J)      # include terminal 0,0
ball = solve_ball(g, axial=A, width=S, gap2=c, h=2/n, dt=2/n,
                  boundary='periodic', policy=True)
# Values are (z, y, x). The first output has a local minimizing (dy,dz)
# at each grid node. The second has a flattened terminal-site index.
```

## What the layer solver minimizes

Let x denote progress and Y=(y,z) a transverse point. At the start node of one layer freeze `W=(w,0,0)` and self-speed a, with w≥a>0, and set `c=(w−a)(w+a)`, `B=aτ`, τ=layer thickness. In physical time the velocity is `W+a e`, with a unit vector e. Solving the navigation quadratic for the first arrival gives, for a displacement d in the next plane,

    C(d) = τ/(w+a) + |d|²/(B+√(B²−c|d|²)),      B²−c|d|²>0.

This is exactly the fast root; see [the point kernel](BALL_TRANSFORM.md). No directions outside the projected disk are allowed. At critical wind c=0 the entire transverse plane is available at positive progress, with quadratic cost. Upstream progress is not modeled. Each update takes the minimum of `C(d)+I_h V(Y+d)` where V is the next layer, h is the common y,z pitch, and I is barycentric interpolation over two triangles per square, split along the anti-diagonal. Periodic wraps use no duplicate endpoint. In box mode chords stay in a convex closed rectangle, not a domain with lateral exit fees.

**Exact local minimization in real arithmetic.** On a triangle the interpolant gradient is constant p. The derivative of the excess over the axial time is `d/√(B²−c|d|²)`. Its Hessian is positive definite. Therefore the only interior candidate is `−B p/√(1+c|p|²)` if it lies in the triangle. On an edge write `d=b+t e` with e a unit tangent and b perpendicular to it. For scalar interpolant slope q along the edge and `D=B²−c|b|²>0`, the unconstrained minimizer is `t=−q√(D/(1+c q²))`. Clamp to the segment and discard any inadmissible result. If D≤0 the edge has no strict feasible interior. A radial boundary minimum cannot be missed: toward any strict point in the triangle, the square-root gain leaving grazing dominates the linear variation of the interpolant. A purely tangent triangle has no strict feasible point. Each square tests two interior formulas and five edges, including the internal diagonal.

**Search radius.** Let G be the Euclidean norm of the two maximum absolute coordinate slopes of the actual next-layer interpolant. This bounds its Lipschitz constant. Along any ray, C grows faster than G beyond `B G/√(1+c G²)`. Shortening such a displacement strictly improves the candidate, so it suffices to scan nearby squares. On a flat torus use a shortest lift. The implementation computes a fresh bound even in transversely varying media. With P nodes per slice and a uniform bound on aG, work is `O(JP(1+τ/h)²)` and the output uses O(JP) memory. For longitudinal winds on a periodic grid, shifts commute with every update, which is order-preserving and nonexpansive in the maximum norm. Thus coordinate differences never exceed those of the terminal data (G≤√2 K for a K-Lipschitz fee). No uniform G is asserted for arbitrary transverse fields.

## Independent references

The domain is 0≤x≤1, Y in a square of side two. The paired sweep uses the periodic grid `[-1,1)²`. The transform additionally uses the closed box `[-1,1]²`. For the two-well tests, define `r_i` as distance from Y to each site, using the corresponding metric. The terminal fee is

    g(Y) = min{ r₁, 0.067+1.35 r₂ },
    Y₁ = (0.171,−0.309),  Y₂ = (−0.557,0.481).

Both wells are off the tested grids; the minimum has a switching ridge. K=1.35. The first three profiles below depend only on x; the fourth has genuinely transverse coefficient variation.

1. **Strong.** `a=1/(1+x)`, `w=√(1+a²)`. The allowed transverse slope shrinks from 1 to 1/2.
2. **Critical.** `w=a=1/(1+x)`. For both first profiles use the exact A,S of [BoundaryReciprocal.lean](../ConicImprove/BoundaryReciprocal.lean). For a well of slope k at distance r, the optimal travel displacement along a shortest segment is `d=min(r,Sk/√(1+c k²))`. This minimizes `P(x,d)+k(r−d)` since the first term has derivative `d/√(S²−c d²)`. Take the lesser of the two costs including fees.
3. **Mixed.** `a=1`, `w=√(1+b²)`, `b=max(0,2x−1)`. The first half is critical; the second is strong. Define `M(p)=∫[x,1] p²/(1+√(1+b²p²)) ds`. For one well its exact value without fee is `M(1)+max_{0≤p≤k}(p r−M(p))`. Indeed the fast running cost dominates its supporting plane at transverse speed `p/√(1+b²p²)`; following this speed toward the well attains equality, with `M'(p)=r` unless capped by k. The residual distance then incurs the terminal fee. [reference.py](reference.py) uses the analytic primitive and 48 bisections on that scalar derivative. Independent quadrature checks both functions.
4. **3D varying.** Set `φ=.30+.15 sin(πy) cos(πz)+.07 cos(2πz)`, `Q=.45+.08 cos(πx)`, `D=√(Q²+|∇φ|²)`, `f=(.4+.15 sin(π(y+z))) max(0,sin(2πx))²`. Prescribe `a=(1−f)/(Q+D)`, `w=a+f/Q`. Both speeds depend on x,y,z; there are critical and strong regions. The manufactured value is `U=φ+.45(1−x)−.08 sin(πx)/π`. It satisfies `1−w Q−a D=0`. Along every physical trajectory `dU/dt≥−1`; equality holds for `e=(Q,−∇φ)/D`, strictly on the fast branch with positive progress. Integrating to x=1 proves optimality. Independent DOP853 trajectories use finite-difference gradients. This is a verification field, not a measured flow.

### Why the longitudinal error columns are valid

For the first three profiles, [paired.csv](results/paired.csv) reports a conservative **absolute** bound for the triangle solver only. The support formula in case 3 generalizes to `A=∫1/(w+a)`, and `M(p)=∫ a p²/(1+√(1+c p²))`, with c allowed to vary in x. For one well evaluate `A+max_{0≤p≤k}(p r−M(p))`. Replacing integrals by frozen sums changes this expression by at most the uniform quadrature error of

    H(x,p) = −1/(w+a) + a p²/(1+√(1+c p²)),   0≤p≤K.

Minima and maxima preserve that bound. For cases 1–2, `|H'|≤(1+K²)/2` and `|H''|≤1.5+K²`: differentiate `q/(1+√(1+cq²))` with q=1+x and c=0,1. For case 3 use `R(t)=1/(1+√(1+t²))`; `|R'|,|R''|≤1/4` and R'(0)=0, giving `|H'|≤(1+K³)/2` and Lipschitz derivative constant `1+K⁴` across the join. The time budgets are `sup|H'|/(2J)` at left endpoints and `Lip(H')/(24J²)` at midpoints.

For the frozen, transverse-translation-invariant problem, replacing a control by its layer-average does not increase the cost by convexity. Interpret positive barycentric interpolation as rounding randomly to triangle vertices. Conditional mean displacement error is zero and total conditional variance ≤h²/2, since each coordinate rounds to two neighboring values. After J layers, the accumulated deviation has expected norm ≤h√(J/2) on a lifted grid. Replay any optimal frozen control sequence under rounding, or replay each realization of an optimal rounded policy in the continuous frozen problem. Running costs do not change in either coupling because they are independent of transverse position. Terminal costs differ in expectation by at most Kh√(J/2). Adding the time budget gives the reported bound. This proof is specific to the stated longitudinal examples, **not** a checked Lean theorem for the Python program or a bound for case 4.

## Results and checks

Maximum absolute error divided by the maximum absolute reference over the same full volume, expressed in percent. On the common 128²×33 periodic grid (32 layers) the production code samples 134 directions with left freezing and bilinear interpolation. The new local code uses continuous actions and triangular interpolation. The global method has exact A,S and is applicable only in the first two columns.

| Method | Strong | Critical | Mixed | 3D varying |
|---|---:|---:|---:|---:|
| Production sampled | 1.663% | 1.206% | 2.450% | 1.289% |
| Triangle, left | 1.417% | 0.959% | 1.659% | 0.813% |
| Triangle, midpoint | 1.737% | 1.351% | 1.551% | 0.624% |
| Global transform | 1.079% | 0.920% | — | — |

* **Midpoint is not always better.** The paired results vary both interpolation and controls. Timings for the sampled NumPy code versus Numba triangles are implementation-specific single warmed wall times, not an algorithmic speedup guarantee. On the 3D varying case these were 7.399, 0.599 and 0.563 seconds respectively. Counts in the CSV are sampled trials vs visited rectangles, not equivalent floating-point operations.
* **Control isolation.** [controls.csv](results/controls.csv) uses `w=√2/(1+x)`, `a=1/(1+x)`, `g=max(0,2+y)`. At y=z=0 the exact value is `2+∫[(1+x)√2−√((1+x)²+1)]dx = 2.311228203166767`, also verified in [the wind development](../ConicImprove/WindValue.lean). Over eight steps of length h=1/8 the interpolated center cannot see the kink or exterior. The sampled optimum can be checked directly by summing the minimum of `(1+x+e_y)/(√2+e_x)` over fast directions at each layer. With Q=6→3072 directions, control-only error fell from 0.03540 to 0.000163, but total error rose from 0.00187 to 0.03710 because coarse angular error had canceled left quadrature error.
* **Layer isolation.** [layers.csv](results/layers.csv) uses the same active branch and h=τ. The triangle solution agrees with the frozen analytic sum to 8.9×10⁻¹⁶. At J=128, left and midpoint errors were 0.002315 and 4.76×10⁻⁷. The kink is harder: see [hinges.csv](ball_results/hinges.csv) and the all-branch reference in [ball_benchmark.py](ball_benchmark.py). The strong clipped-payoff profile has nonconstant gap and is not a ball-transform case.
* **Space isolation.** [spatial.csv](results/spatial.csv) keeps 16 midpoint layers and strong two-well coefficients fixed. Against the exact frozen-in-x value, maximum errors fell from 0.14439 at 16² to 0.00767 at 256². The frozen-vs-continuum discrepancy was 0.000108.
* **Independent checks.** The tests include cell-level convex dual lower bounds, partially intersected edges, pruned vs full scans, monotonicity, physical steering, an independent ODE replay, exhaustive small-grid transforms, sparse targets, threshold witnesses and grazing. [audit_crosscheck.py](audit_crosscheck.py) additionally compares 60 constrained minimizations and 80 flight quadratures. These checks do not certify all floating-point results, prove path convergence or establish optimality outside the stated problem classes.
