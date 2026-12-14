# Regular 3D Randers paths versus passive first arrivals

The question is whether **two independently selected paths** cross the
aquifer through the same corridor. A second, deliberately conditional test
gives the Randers solver the exact inlet of the fastest sampled passive
particle. The outlet remains free in both tests. Giving the solver that
inlet is not an out-of-sample prediction.

## Reproduce the paired comparison

Run from `AquiferConnectivity/Algorithm` in the Python environment described
in the [project README](../README.md). Use NumPy, SciPy, Numba, Matplotlib
3.6+ and the 3D-enabled [FlowSimulation](https://github.com/lastoor/FlowSimulation/pull/1)
checkout. The reference inputs use FlowSimulation commit
`7bbf9df5a534f82df2b1e5ad366ef755792a13a7`. Allow about 2 GB of disk for
both native flow runs, policies and reports. No CUDA dependency is needed.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export FLOWSIM_PATH="${FLOWSIM_PATH:-../../FlowSimulation}"
export PYTHONPATH="src:$FLOWSIM_PATH:${PYTHONPATH:-}"
python "$FLOWSIM_PATH/scripts/run_3d_ensemble.py" --shape 80 80 100 \
  --seed 133 --count 10 --std 1.5 --correlation-length 1.8 --porosity .3 \
  --factors 1 4 8 --basins 64 --refinements 6 --separation 5 --output-dir DATA
```

For the primary search alone, skip the next block and omit `--pool16`
in **all** subsequent commands. Otherwise generate a second, denser search
without overwriting the primary files. Check that each counterpart really
uses the same hydraulic field before copying the particle outcome.

```bash
python "$FLOWSIM_PATH/scripts/run_3d_ensemble.py" --shape 80 80 100 \
  --seed 133 --count 10 --std 1.5 --correlation-length 1.8 --porosity .3 \
  --factors 16 --basins 64 --refinements 6 --separation 5 --output-dir CHECK
python - <<'PY'
import numpy as np
from shutil import copyfile
for s in range(133, 143):
    with np.load(f"DATA/flow_{s}.npz") as a, np.load(f"CHECK/flow_{s}.npz") as b:
        for k in ("k_field", "head", "vx", "vy", "vz", "spacing", "porosity", "seed"):
            np.testing.assert_array_equal(a[k], b[k])
    copyfile(f"CHECK/pt_{s}.npz", f"DATA/challenge16_{s}.npz")
PY
```

The particle audit package, if supplied, offers a faster alternative:
`reproduce.py` generates `DATA` including both searches and the factor-8
arrival maps. Its runner checks accelerated results against the native
tracker. The commands above use the native tracker directly.

```bash
python validation3d/regular_benchmark.py --inputs DATA --out RUN --pool16
python validation3d/regular_report.py --base RUN --out FIGURES --pool16
python -m unittest discover -s tests -p test_regular_benchmark.py -v
```

For a single case add `--seeds 133` to the benchmark. It can also run
`--stage march` (hydraulic files only) followed by `--stage measure`
(which loads the saved policies and reference particles). Use `--stencils
adaptive` for one solver or leave the default for both. The paired report
needs **both** stencils and all ten fields. Run it again after adding any
optional controls described below. Use a fresh output directory for each
configuration to avoid stale optional plots.

## What is fixed

- **Hydraulics.** Independent seeds 133–142, 100 × 80 × 80 unit cells
  in physical x, y, z order. Storage uses z, y, x. A Gaussian filter
  of standard deviation 1.8/√2 cells smooths independent Gaussian noise
  with reflecting boundaries. Rescale each field to mean 0 and population
  SD 1.5, then exponentiate to obtain K. These are short-range lognormal
  fields, not fractional Brownian motion. Heads are 1 and 0 at the two x
  faces, with impermeable lateral walls and porosity 0.30.
- **Passive reference.** Pollock trajectories use face-linear pore
  velocities, including local upstream motion. For every inlet face,
  compare 1², 4² and 8² subface centers, then refine 64 candidates over
  six rounds. The optional 16² search selects and refines its own 64
  starts. The two midpoint grids are not nested. The pooled winner is
  the faster of these two sampled winners per field, with a primary tie
  break. Launch counts include local refinements and may include repeated
  positions. No continuum minimum is asserted.
- **Fast marching.** Average each component of face velocity onto the
  adjacent vertices and interpolate trilinearly. Both runs use the same
  81 × 81 × 101 nodal array, heap queue, `direction="to_source"`,
  `back_factor=10`, `perp_ratio=0.1`, zero terminal cost on x = 100
  only and a box constraint elsewhere. For local speed s and displacement
  components p along flow (signed) and q transverse (magnitude), cost is
  `(hypot(5.5 p, 10 q) − 4.5 p) / s`. Pure upstream and transverse
  displacements cost ten times as much as downstream. This permits
  steering. The outlet-only setup differs from an all-boundary exit
  theorem, and a discrete causality check does not prove continuum accuracy.
- **Tracing.** Choose the inlet grid node with lowest label (ties in
  z-major, then y order). Integrate the policy by RK4. For the conditional
  test only, replace the inlet by the particle winner's exact coordinates
  and interpolate the label there. Never fit the policy or the curve to
  the particle trajectory. Raw traces are the primary comparison.
  [Local action refinement](REGULAR_ACTION.md) is a separate test with
  fixed launch and a freely sliding outlet. The reported J values use
  16-point Gauss quadrature split at cell crossings.

## Interpreting the output

`RUN/{uniform,adaptive}/policy_SEED.npz` stores the label array T,
unit policy P, setup and marching times, stencil diagnostics, parameters
and input checksum. `trace_SEED.npz` stores the primary reference,
`pooled_SEED.npz` the optional pooled reference. Each includes the same
free-inlet trace, the reference-specific conditional trace, and separate
raw and refined curves. Use `np.load(path, allow_pickle=False)`.

`FIGURES/{primary,pooled}_paths.csv` has one row per seed, stencil,
inlet and trace type. Distances are in cells. Symmetric 3D Hausdorff
distance measures the largest nearest-point separation in either direction.
Sampling the saved polylines at arclength spacing ≤0.02 contributes at
most 0.01 cell to this distance, not to the error relative to unknown
continuous trajectories. RMS pairs equal arclength fractions. Neither
metric assumes monotone x. Only `particle_time` is a native passive clock.
`particle_action` rescores that curve using the Randers gauge, whereas
`action` scores the FMM curve. `gap_pct = 100 (action / fm_label − 1)`
is a reconstruction discrepancy, not a travel-time or PDE error bound.
Summary JSON files contain medians, ranges and SHA-256 provenance.

The reference run used the original R4 uniform solver at
`0543560b66c49a2604d732265a688272c7a09aee`; the revised solver keeps
uniform mode as its default. Across the ten paired fields:

| Raw trace vs pooled reference | Uniform R4 | Adaptive |
|---|---:|---:|
| Median free-inlet Hausdorff (cells) | 40.34 | 43.01 |
| Median shared-inlet Hausdorff (cells) | 7.90 | 7.47 |
| Median absolute free-inlet action/label discrepancy | 24.44% | 13.26% |
| Median of mean triangles per node | 768 | 77.52 |
| Median process CPU seconds for setup and march | 29.36 | 12.99 |

These measurements show faster marching and improved raw action/label
agreement, **not** better prediction of the independently selected
passive corridor. The median of paired CPU ratios was 2.30×. Times
include compiled startup as incurred, omit flow, tracking, tracing and
refinement, and come from separate single-threaded processes under
different concurrent loads. These are neither end-to-end speedups nor
complexity guarantees.

## Optional controls

```bash
python validation3d/regular_screen.py --inputs DATA --fm-dir RUN/uniform --pool16
python validation3d/regular_screen.py --inputs DATA --fm-dir RUN/adaptive --pool16
python validation3d/regular_action_audit.py --inputs DATA --out RUN --pool16 --csv RUN/audit/action_audit.csv
```

Screening ranks passive inlet releases, not steered paths. The separate
dense ranking test requires `DATA/grid8_SEED.npz` maps for every field.
With both pooled dense tables, the report includes an exploratory
screening page. The particle audit package also provides
`velocity_replay.py` and `compare_replays.py`: placing their comparison
at `RUN/velocity/same_wind_actions.csv` adds a matched-inlet velocity
control. This control advects a particle in the trilinear field, which is
different from rescoring the original face-linear particle curve. See
[the action checks](REGULAR_ACTION.md) for the separate multiple-inlet
refinement experiment.
