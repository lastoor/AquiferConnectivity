# Checking and improving regular 3-D Randers traces

A grid label, the action of a reconstructed polyline and the travel time of a
passive particle are different quantities. Refining a trace does **not**
change the fast-marching stencil, accepted labels or velocity field.

## Reproduce the supplement

After the [paired benchmark](REGULAR_BENCHMARK.md) with `--pool16`, run
from `Algorithm/` with its `src` directory on `PYTHONPATH`. Here `DATA` holds
the FlowSimulation files and `RUN` holds the `adaptive/` and `uniform/`
subdirectories from the paired benchmark. The local optimizer needs SciPy
and Numba; plotting also needs Matplotlib. Use one BLAS thread per worker.

```bash
python validation3d/regular_action_audit.py --inputs DATA --out RUN --pool16 --csv RUN/audit/action_audit.csv
python validation3d/regular_multistart.py --inputs DATA --out RUN
python validation3d/regular_switches.py --out RUN
python -m pytest -q tests/test_action_3d.py
```

The multistart stages can also be run separately: `--stage search`,
`--stage stability`, then `--stage report`. Search and stability need only
the hydraulic fields, saved adaptive policy and, for stability, the initial
candidate files. They do **not** load a particle trajectory or inlet. The
report reads the pooled particle results after selection. Its CSV files and
the two-switch figure are in `RUN/multistart/`.

## Objective and reconstruction

For displacement $v$ and trilinearly interpolated vertex wind $w$, let
$s=|w|$, $e=w/s$, $a=(1+\text{back_factor})/2$, $b=1/\text{perp_ratio}$,
and $c=a-1$. The action is the line integral of

$$
 F_x(v)=\frac{\sqrt{a^2(e\cdot v)^2 + b^2|v-(e\cdot v)e|^2}
                 -c(e\cdot v)}{s}.
$$

The benchmark uses $(a,b,c)=(5.5,10,4.5)$. This cost allows steering.
It is not Pollock's clock. The unit-grid formulas below use positions
in $(x,y,z)$ order and arrays indexed by $[z,y,x]$.

1. **Raw:** integrate the settled FMM policy by RK4, ending at the first
   hit on the outlet plane. Keep this curve and label.
2. **Alternative seed:** sample in path order at about one cell of arc
   spacing. Keep each station's $x$ and consider the original point plus
   all in-box transverse offsets within three grid steps of the nearest
   $(y,z)$ node, clipping at the walls. The inlet remains fixed.
   Dynamic programming chooses a low-action sequence under three-point
   Gauss quadrature; neighboring stations may differ by at most three cells
   in either transverse coordinate. This finite corridor is used only for
   initialization, **not** as the fast-marching scheme.
3. **Continuous refinement:** start separately from the raw curve and the
   alternative. Resample at about 0.5 cell, fix the resulting $x$ stations,
   and optimize all transverse positions except the launch using bounded
   L-BFGS-B. The outlet may slide on its plane. A three-point Gauss
   surrogate has an analytic gradient within cells; at grid faces the wind
   is continuous but its spatial derivative can jump. Keep the best measured
   curve including the raw baseline, then repeat on it at 0.125 cell.
   Each stage is capped at 2,000 iterations. The fine-grid station spacing
   is a parameter of the initializer, not a constraint after optimization.
   The transverse optimizer cannot discover arbitrary new longitudinal folds.
4. **Accept by separate integration:** split every candidate segment at all
   crossed grid planes. The wind is cubic along each resulting piece.
   Use its four Bernstein controls to detect possible between-sample
   cancellation and bisect until their spread from the midpoint wind is
   less than one third of its speed. Reject unresolved or singular pieces
   instead of flooring the speed. Compare 8- and 16-point Gauss quadrature.
   Accept a decrease only if it exceeds both quadrature discrepancies added
   together plus a relative $10^{-12}$ guard. The discrepancy is a check,
   not a rigorous error bound. Return the 16-point action.

Use `fmm_core.action_3d.path_action` for an arbitrary physical polyline
(including reversals), `refine_to_outlet` for the optional optimization, and
`path_action_bounds` for the fixed-curve check below. A shared-start run
conditions on the particle launch, not on any later point of its path.

## Action enclosures for a fixed polyline

This is an analytic estimate evaluated in float64, **not** outward-rounded
interval arithmetic, a Lean certificate or a bound on the gap to a global
minimum. The upper endpoint for a feasible curve bounds the continuum
infimum in exact arithmetic. The lower endpoint pertains only to that
curve.

On each cell segment let $S=w\cdot w$, $q=v\cdot w$, and
$B=b^2|v|^2 S + (a^2-b^2)q^2$. Then $F=(\sqrt{B}-cq)/S$. Subdivide more
tightly than in the primary quadrature: control spread at most $1/40$ of
midpoint speed. Since the Bernstein weights are nonnegative and sum to
one, a quadratic form of the interpolated wind is a convex combination
of the associated bilinear form on all control pairs. This gives positive
ranges $[S_-,S_+]$, $[B_-,B_+]$ using also
$B\geq\min(a,b)^2|v|^2 S$ for nonzero $v$.

Let $S_m,B_m$ be the range midpoints, $u=S/S_m-1$ and $t=B/B_m-1$.
Use the exact identity and Taylor formula

$$
\frac1S = \frac{(1-u)(1+u^2)}{S_m}+\frac{u^4}{S},\qquad
\sqrt B = \sqrt{B_m}\left(1+\frac t2-\frac{t^2}8+\frac{t^3}{16}
-\frac{5t^4}{128}(\xi/B_m)^{-7/2}\right),
$$

where $\xi$ lies between $B$ and $B_m$. Replacing $S$ and $\xi$ in the
two remainders by their interval extrema gives upper and lower polynomials.
The reciprocal lower bound is positive and the true numerator is positive,
so the corresponding products bound $F$ even if the numerator lower bound
is negative. Both $S$ and $B$ have degree at most six; the products have
degree at most 48. A 25-point Gauss rule integrates these *polynomials*
exactly in real arithmetic. The separate audit also evaluates every curve
using direct trilinear interpolation with midpoint substeps of at most
0.002 cell. Repeated curves across primary and pooled references are not
independent observations.

## Eight-inlet sensitivity experiment

Order the adaptive inlet **nodes** by label, accepting the first remaining
node and excluding subsequent nodes within a strict five-cell radius. Ties
use row-major $(z,y)$ order. Keep eight nodes per field. Optimize the
outlet route at each fixed node as above and choose by re-integrated action
alone. This is a supplemental search, not the raw march and not a guarantee
of finding the continuum minimum. It differs from the separate passive
launch screen.

`candidates_SEED.npz` stores all raw and refined paths with one-based rank
suffixes. `all_starts.csv` and `best_routes.csv` record the eight individual
outcomes and the winners. The pooled passive reference is the earlier
sampled arrival from the original and denser independent launch searches.
`halfstep.csv` compares the same raw initializations at 0.0625-cell final
knot spacing. This checks sensitivity to optimization resolution, **not**
to the hydraulic mesh, stencil or number of starting points. The supplied
figure shows both changed inlet choices for seeds 133–142, not an unselected
sample of routes. One nonwinning candidate (seed 140, rank 4) hit its
iteration limit; all ten selected candidates met a solver stopping test.
