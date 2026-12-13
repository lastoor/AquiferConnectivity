# Fastest paths in ten 3D conductivity realizations

Run from the `Algorithm` directory. Install NumPy, SciPy, Numba and
Matplotlib (3.6 or newer). Use the 3D-enabled
[FlowSimulation](https://github.com/lastoor/FlowSimulation) checkout beside
AquiferConnectivity, or point `FLOWSIM_PATH` at its root.

```bash
export FLOWSIM_PATH="${FLOWSIM_PATH:-../../FlowSimulation}"
export OPENBLAS_NUM_THREADS=1
DATA=output/ensemble3d
python "$FLOWSIM_PATH/scripts/run_3d_ensemble.py" --output-dir "$DATA"
python validation3d/finsler_paths.py --directory "$DATA"
python validation3d/ensemble_figures.py --input-dir "$DATA" --output-dir "$DATA/figures"
```

The first step runs the shared Darcy solves and searches the inlet with
Pollock tracking. The second solves a separate Randers fast-marching
problem on each field. The last step reads only the `flow_SEED.npz`,
`pt_SEED.npz` and `fm_SEED.npz` files. It is intentionally specific to
the default ten seeds, 123 through 132, with 100 × 80 × 80 unit cells in
(x,y,z), log-conductivity SD 0.55 and nominal correlation length 1.8 cells.
The arrays stored in the flow files use (z,y,x) order; path coordinates
are physical (x,y,z).

## Outputs

- **Fastest_paths_10_fields.pdf** and standalone PNGs show both orthogonal
  projections, per-field separation and model times, and two 3D sensitivity
  examples. The examples use ranks 5 and 10 by increasing free-inlet
  symmetric Hausdorff distance, ties broken by seed.
- **path_comparison.csv** records all ten pairs. The alternative particle
  is the fastest other sampled trajectory starting at least five inlet cell
  widths away in the default experiment. This condition does not imply
  separation at every downstream plane.
- **path_summary.json** contains definitions and descriptive statistics.
  One realization, not one particle, is the unit for these statistics.

## Interpretation

The free-inlet comparison allows different initial positions on x = 0.
Particle tracking selects the fastest **sampled** passive trajectory.
Fast marching chooses the lowest label on the inlet grid. The shared-start
diagnostic traces the same Randers policy from the winning particle's
initial point; it does not fix the outlet. The common destination is the
whole downstream plane at x = 100.

Particle time, the Randers grid label and the integrated Randers cost
of the extracted curve are distinct. The finite Randers model allows
steering across streamlines. It also uses vertex-averaged pore velocities
rather than the tracker's local face interpolation. Differences therefore
include modeling and discretization effects, not just numerical error.

All geometric comparisons use three-dimensional coordinates and arclength,
not the displayed projections. The code resamples each recorded polyline
at equal arclength intervals of at most 0.02 cell, including both endpoints.
The Hausdorff distance is the maximum of both directed maximum-nearest
distances. Its resampling error is at most 0.01 cell **for the stored
polylines**, not a bound on solver error or true continuum paths. No
monotonicity of the downstream coordinate is assumed.

The figures also accept other conductivity contrasts and Randers penalties
without code changes. The files must share the grid and seeds above, and
the caption checks the actual standard deviation, correlation length,
`perp_ratio` and `back_factor` declared in the inputs. For the 1.5 standard
deviation and 10× pure cross-flow/upstream cost experiment, use a separate
data dir and add `--std 1.5` to the FlowSimulation command and
`--perp-ratio .1 --back-factor 10` to `finsler_paths.py`. Choose a
different destination directory and optionally set `--pdf-name` on
`ensemble_figures.py`. The added directional-cost panel shows how to
read the penalty: ratios are relative to the cost along the local pore
velocity. Finite costs still allow steering, and arbitrary oblique
directions do not necessarily have one of the axis costs.
