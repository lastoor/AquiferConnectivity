# FMM_FastestPath/Algorithm

Utilities and scripts for fastest-path and Monte Carlo runs in this repository.

## Environment

Use:

```bash
./scripts/run_in_fmm_env.sh <command>
```

Example:

```bash
./scripts/run_in_fmm_env.sh python ./scripts/run_fmm.py --help
```

## 3D CPU travel times

The 3D solvers are separate from the 2D Monte Carlo runners and their output
schema. From this directory use Python with NumPy and SciPy
('scikit-fmm' is only needed for the original scikit solver):

~~~bash
PYTHONPATH=src python -m unittest discover -s tests -p test_fm_3d.py -v
~~~

The array layout is **(nz, ny, nx)**. Each vector has components **(x, y, z)**
in physical length/time. Supply **nodal pore velocity**, not staggered face
fluxes or Darcy flux without the porosity correction. Spacing is **(dx, dy, dz)**;
there are nx−1 x-intervals. The two examples below solve *different* equations.

~~~python
import numpy as np
from fmm_core import FMASR3D, solve_conic_slab_3d

W = np.zeros((5, 6, 11, 3))
W[..., 0] = 2.0
spacing = (0.5, 0.5, 0.5)
outlet = np.zeros(W.shape[:-1], dtype=bool)
outlet[..., -1] = True
march = FMASR3D.from_velocity_field(W, spacing=spacing, direction="to_source")
T_randers = march.solve(outlet)                    # inlet: 2.5
T_adv = solve_conic_slab_3d(W, spacing=spacing)      # inlet: 2.5
T_wind = solve_conic_slab_3d(W, spacing=spacing, self_speed=0.5)  # inlet: 2.0
~~~

**Static Randers solver.** In the local direction of W the effective speed
is |W|, opposite to it |W|/back_factor, and transverse to it
perp_ratio × |W|, following the 2D calibration. Use isotropic_only=True
for scalar speed. Zero speeds are rejected unless min_speed is explicitly
set (regularization, not exclusion of obstacles). The default
direction="from_source" propagates outward from a zero-valued source;
"to_source" gives cost *to* that mask. Without a mask, solve() instead
sets the exterior stencil collar to zero. With a mask the graph stays in
the rectangular grid. It does not model internal obstacles or blocked edges.

FMASR3D refines a common cube fan until a strictly positive lower bound
on the directional derivative holds over every full triangle. If the
original bounds find no certified radius up to max_radius, it also tests
a transformed-angle bound: when the physical angular diameter is δ and
the elliptic metric factor A has condition number κ, the cosine of any
pair after applying A is at least (1−q²)/(1+q²) for q=κ tan(δ/2)<1.
This certifies the Randers directional derivative when that cosine
exceeds the fractional drift bound. For example, on unit cubic cells,
perp_ratio=0.1 and back_factor=10 need only R=4 by this bound.
Its 48R² triangles use primitive integer rays. It tests singleton, edge and
triangle supports by analytic Hopf–Lax minimization, not only graph edges.
The shared fan is conservative, not the asymptotically smallest fan.
An insufficient max_radius raises an error rather than accepting a
noncausal stencil. Inspect radius, face_count, bucket_width and queue_used.
The default direct buckets use the certified gap, with no rounding of
travel times. A large range of possible labels falls back to a heap;
queue="heap" forces that reference implementation. With fixed radius and
bounded speed range the dense-bucket march visits O(N) incidences on N
nodes. This does not imply linear work for arbitrary anisotropy.


**Locally adaptive regular fan.** Pass `stencil="adaptive"` to
`FMASR3D` to enable the revised fan; `stencil="uniform"` retains the
original common fan for compatibility and paired comparisons. The
adaptive mode starts with the six signed cube charts and refines failed
cones via primitive lattice mediants. A positive local support-gap test
certifies a whole retained cone against all barycentric combinations.
An orientation-independent certificate terminates the tree. The
result is a complete cover, not a conforming finite-element mesh.
Incidence patterns are shared only when the split decisions are
identical; velocity directions are not quantized or replaced by a bin
representative. If the tree exceeds the radius budget, the solver
reverts to an independently certified uniform fan, or errors if that
also cannot be certified.

`faces_at((z, y, x))` gives the active integer offset triangles at a
node. `radius` and `face_count` are maxima and `stencil_stats` reports
means, maximum physical ray length and fallback counts. Local updates
still test all triangle, edge and vertex supports. This implementation
does not use the theoretical sharp asymptotic cover from the formal
existence result; its accelerator uses ordinary floating-point
arithmetic, not an interval certificate.

**Downstream slab.** solve_conic_slab_3d computes cost to the full last
x-plane, with optional terminal costs of shape (nz, ny). It requires
W_x > 0 and 0 ≤ self_speed ≤ W_x everywhere. For positive self-speed s it
samples velocities W+s u on the fast Zermelo branch with n_controls unit
directions (default 64). For s=0 it approximates deterministic advection
alone. The step is a frozen-velocity departure to the next plane followed
by bilinear interpolation. Refine the grid and positive-speed angular
sampling separately. This is **not** a solver for arbitrary mixed winds,
nor the output-optimal special longitudinal transform.

The default boundary="reject" disallows out-of-grid departures. A value of
+inf means no finite discrete update, not a proof of physical nonreachability:
all positive-weight interpolation vertices must be viable, even if the
exact characteristic would stay inside. Supply wall-consistent nodal
velocities, or choose boundary="periodic" for nonduplicated periodic grids
or boundary="edge" for constant extension of transverse values. The latter
does not impose a no-flow boundary. A Randers or positive self-speed optimum
is generally **not** a Pollock particle trajectory. These routines return
values, not reconstructed paths.

### 3D Finsler path reconstruction

For the static solver, install Numba alongside NumPy and SciPy. The
following optional CPU implementation uses the same certified triangular
fan and analytic simplex updates as the reference solve, with exact binary
heap ordering (even when the reference uses buckets). At fixed fan radius
it requires O(N log N) time and O(N) storage. It also saves the unit
physical direction to the winning barycentric predecessor at each node.
Following that control differs from descending the Euclidean gradient.

~~~python
from fmm_core import trace_to_outlet

# Continue the nodal example above. The zero set is the whole last x-plane.
T, policy = march.solve_with_policy(outlet)
k, j = np.unravel_index(T[..., 0].argmin(), T[..., 0].shape)
start = (0., j*spacing[1], k*spacing[2])
path_xyz = trace_to_outlet(policy, start, spacing=spacing)
~~~

The path uses normalized trilinear interpolation of predecessor directions,
fourth-order Runge–Kutta in arc length and intersection with the outlet. The
last interval continues the penultimate direction field because the terminal
policy is zero. Interpolation through competing characteristics may smooth
a corner or select a different branch. A reconstructed path is not a proof
of a unique or exactly minimizing continuum geodesic. The diagnostic below
keeps its integrated action separate from both the marching label and the
advective particle time. Failed traces raise errors instead of adding an
unverified final segment.

From this directory, with `flow_SEED.npz` files from the 3D FlowSimulation
solver and optional `pt_SEED.npz` files containing `fastest_path_xyz`:

~~~bash
PYTHONPATH=src python -m unittest discover -s tests -p test_policy_3d.py -v
python validation3d/finsler_paths.py --directory output/ensemble --seeds 123 124
# One tenth of local pore speed in the pure transverse and upstream directions:
python validation3d/finsler_paths.py --directory output/strong --perp-ratio 0.1 --back-factor 10
~~~

The default seeds are 123–132. The script averages each face velocity
component over its adjacent tangential faces to obtain nodal velocity
(one-sided at walls). It minimizes the inlet label on that grid, checks
the minimum on the eight-per-cell transverse midpoint lattice and writes
`fm_SEED.npz` with `T_inlet`, `fm_time`, `dense_fm_time`, `path_xyz`,
`length`, `action_time` (midpoint quadrature in trilinearly interpolated
wind), and step-halving diagnostics. Here `perp_ratio` describes pure
transverse motion; it does not cap the transverse component while steering
along the wind. The archive flags `action_label_warning` when the
integrated trace action and grid label differ by more than 10%; neither a
flag nor its absence certifies continuum accuracy. When a particle file is present,
`*_same_start` fields describe a second trace from the fastest sampled
particle launch. Particle data do not enter the front solve.


#### Revised regular path benchmark

With the 3D FlowSimulation outputs in `DATA`, run from `Algorithm/`:

~~~bash
python validation3d/regular_benchmark.py --inputs DATA --out RUN --pool16
python validation3d/regular_screen.py --inputs DATA --fm-dir RUN/uniform --pool16
python validation3d/regular_screen.py --inputs DATA --fm-dir RUN/adaptive --pool16
python validation3d/regular_report.py --base RUN --out FIGURES --pool16
~~~

Pass `--pool16` only when the independent `challenge16_SEED.npz`
files are available; otherwise omit it in all four commands. See each
script's `--help` for seed subsets, two-stage execution, and screening
output. The optional `grid8_SEED.npz` time maps enable retrospective
dense inlet-rank diagnostics and independent replay checks. The benchmark uses separate uniform and adaptive
paths, stores the inlet grid label separately from any path action,
and reports independent launches as well as matched inlets. The
optional 16× challenge adds a second independently refined particle
search and keeps the original 1×/4×/8× reference for sensitivity.
“Fastest particle” means fastest **sampled** passive release, not a
global optimum over all inlet points.

Cell-split quadrature integrates the same directional Randers gauge
along both raw and optionally polished polylines. The polishing stage
changes the transverse path coordinates while holding the launch fixed,
constraining the curve to the box and letting its endpoint slide on
the outlet. It uses the raw Finsler trace and velocity field, not the
particle trajectory, and does not change the FMM inlet choice or
grid label. Both raw and polished curves are recorded. A decrease in
the Randers action need not make a curve more like passive advection.
The optional launch screen instead starts **passive** particles on
a shortlist picked from the FMM inlet map; it is not another Finsler
path or a speedup claim.

For the reproducible paired comparison, place the 3D-enabled
[FlowSimulation](https://github.com/lastoor/FlowSimulation) checkout beside
AquiferConnectivity and run:

~~~bash
PYTHONPATH=src:../../FlowSimulation python validation3d/compare.py --output-dir output/validation3d
~~~

The figures require Matplotlib 3.6 or newer; pass `--no-plots` for numerical
checks and data only. See [validation3d](validation3d/) for the mapping between face velocities,
physical boundaries, release points and the nodal target plane.

## Local Modules

FMM-specific code lives in `./src/fmm_core`:

- `fmm.py`: travel-time solvers (`custom`, `scikit`) and path backtracking (`discrete`, `continuous`).
- `fsm.py`: velocity-driven FSM travel-time solve/path extraction for `v·∇T = 1`, including residual-field and residual-MSE helpers for convergence checks.
- `fm_asr.py`: 2D Mirebeau-style FM-ASR solver for smooth Finsler norms, with paper-style exterior discrete boundary handling for escape-time solves.
- `fm_asr_conic.py`: mixed Randers/conic FM-ASR solver for arbitrary-wind Zermelo metrics. Subcritical cells use the Randers equivalent; critical/strong-wind cells use one-sided conic stencils. It also provides PyPar2-style dispersion tensor helpers.
- `metrics.py`: path comparison metrics (`distance_distribution`).

## Dependency on FlowSimulation

This project depends on a sibling project at `../../FlowSimulation`.

The wrapper script `./scripts/run_in_fmm_env.sh` injects both `./src` and `../../FlowSimulation` into `PYTHONPATH`.

## Output Schema

`scripts/run_fmm.py` and `scripts/run_fmm_gpu_worker.py` write schema v17 outputs:

- Per MC run: `mainOutput_size{field_size}_mc{mc_index}.npz`
- Per size aggregate: `mainOutput_size{field_size}.npz`

Core fields include status, lengths (`len_*`), travel times (`travel_time_*`), resistance, Hausdorff-like distances, endpoint deltas, FMM diagnostics, particle-tracking solver metadata, exact particle-count metadata, and seed metadata. The saved fastest-path outputs are solver-neutral (`len_fp`, `travel_time_fp`, `fp_size...npy`) regardless of whether the backend is Pollock or RK45.

Each CPU or GPU invocation also writes a unique `run_manifest_<run_id>.json` in the simulation folder. It records the command, resolved configuration, seeds, output schema, Git revision/dirty status, Python and core package versions, and run status. The manifest is updated atomically; a process killed before cleanup leaves its status as `running`.

## Fastest-Path Runner Options

Use the CPU-oriented runner for CPU particle tracking:

```bash
./scripts/run_in_fmm_env.sh python ./scripts/run_fmm.py \
  --path_workdir ./output/run_pollock \
  --num_mc 10 \
  --field_size 64 \
  --covariance exp \
  --length_scale 0.1 \
  --std 1.0 \
  --solver pollock \
  --backend cpu \
  --velocity-location face \
  --no-align-with-modflow-velocity
```

Use the GPU-worker runner for Pollock GPU:

```bash
./scripts/run_in_fmm_env.sh python ./scripts/run_fmm_gpu_worker.py \
  --path_workdir ./output/run_pollock_gpu \
  --num_mc 10 \
  --field_size 64 \
  --covariance exp \
  --length_scale 0.1 \
  --std 1.0 \
  --solver pollock \
  --backend gpu \
  --num_particles 1000000 \
  --cpu_workers 6 \
  --velocity-location face \
  --no-align-with-modflow-velocity
```

Options:

- `--covariance`: `exp` or `fbm`
- `--solver`: `pollock` or `rk45`
- `--backend`: `cpu` for `run_fmm.py`, `gpu` for `run_fmm_gpu_worker.py`
- `--num_particles`: exact particle-count override for fastest-path tracking
- `--velocity-location`: `face` or `cell`
- `--align-with-modflow-velocity` / `--no-align-with-modflow-velocity`
- `--mc-success-mode retry-until-complete` (default): retry a field unless Pollock FP, Dijkstra/FMM FP, Dijkstra/FMM LRP, and each enabled PAR2/FM-ASR method produce valid paths and finite positive costs. `--mc-success-mode keep-partial` preserves a field when only PAR2 or FM-ASR fails.
- `--mc-max-attempts`: maximum field generations per MC slot, default `200`. Exhausted slots are logged and saved with their last method-specific failure details; the sweep continues and may contain fewer than the requested number of complete samples.
- `--fm_asr` / `--no-fm_asr`: enable or disable FM-ASR comparison paths
- `--fm_asr_perp_ratio`: sideways anisotropic speed ratio for FM-ASR, default `0.5`
- `--fm_asr_back_factor`: backward speed reduction factor for FM-ASR, default `2.0`
- `--fm_asr_min_speed`: velocity magnitude floor for FM-ASR; defaults to `--fmm_min_speed`
- `--fm_asr_velocity_multiplier`: dimensionless multiplier applied to the velocity field before FM-ASR Randers construction, default `1.0`
- `--fm_asr_max_steps`: FM-ASR backtracking step cap, default `200000`
- `--fm_asr_conic` / `--no-fm_asr_conic`: enable or disable the mixed Randers/conic FM-ASR comparison path (`fp_fm_asr_conic`)
- `--fm_asr_conic_self_velocity`: self-motivated metric for conic/mixed FM-ASR, `dispersion` or `unit`, default `dispersion`
- `--fm_asr_conic_velocity_multiplier`: multiplier applied to the flow velocity used as Zermelo wind, default `1.0`
- `--fm_asr_conic_lambda_threshold`: regime split; cells with `lambda = 1 - g(W,W)` above this value use Randers, otherwise conic, default `0.0`
- `--fm_asr_conic_dispersion_c`: global calibration factor for the dispersion self-velocity, default `1.0`
- `--fm_asr_conic_dispersion_tau`: global calibration timescale for the dispersion self-velocity, default `1.0`
- `--fm_asr_conic_dispersion_eigenvalue_floor`: floor applied to local dispersion tensor eigenvalues before inversion, default `1e-12`
- `--fm_asr_conic_stencil_radius`: conic stencil search radius for integer directions, default `8`
- `--fm_asr_conic_edge_samples`: edge-search sample count for conic updates, default `64`
- `--fm_asr_conic_max_steps`: mixed/conic FM-ASR backtracking step cap, default `200000`

Defaults:

- `--covariance exp`
- `--solver pollock`
- `scripts/run_fmm.py --backend cpu`
- `scripts/run_fmm_gpu_worker.py --backend gpu`
- `--velocity-location face`
- `--no-align-with-modflow-velocity`
- `--fm_asr`
- `--fm_asr_conic`

Notes:

- `--covariance exp` requires `--length_scale` and exactly one of `--std` / `--var`.
- `--covariance fbm` requires `--fbm_alpha` and `--fbm_c`.
- Output folders are covariance-specific: `Covexp_LengthScale{L}_Size{N}` or `Covfbm_Alpha{A}_C{C}_Size{N}`.
- Pollock uses the full staggered face velocity layout from `simulation.hydraulic.compute_velocity(..., output_location="face", face_output="full")`.
- `--solver pollock` requires `--velocity-location face`.
- If `--num_particles` is provided, it overrides the older density-based seeding logic.
- The saved fastest-path outputs are solver-neutral: `len_fp`, `travel_time_fp`, and `fp_size...npy`.
- `scripts/run_fmm.py` rejects `--backend gpu` and redirects GPU usage to `scripts/run_fmm_gpu_worker.py`.
- `scripts/run_fmm_gpu_worker.py` currently supports `--solver pollock` only.
- The current persistent GPU worker is intended to run one field size and one exact `--num_particles` value per job. Mixed tracker shapes in one worker process are rejected explicitly.
- The GPU worker uses a single dedicated GPU process, compact `seed_spec` payloads, shared-memory transfer for `vx` / `vy` / face arrays, and exact winner replay in arrival mode.
- `scripts/run_fmm_gpu_worker.py` is compatible with newer FlowSimulation Pollock GPU trackers that return extra snapshot arrays from `tracker.run()`; the worker uses the first two outputs (`travel_times`, `status`) and ignores additional values in the summary path.
- FM-ASR comparison paths are non-fatal diagnostics. If an FM-ASR solve fails, the MC trial can still succeed and the FM-ASR fields are saved as `NaN` with an error string in the per-MC consolidated output.
- `fp_fm_asr_conic` uses the full face Darcy velocity after face-to-cell conversion as the deterministic flow used to build dispersion. With `--fm_asr_conic_self_velocity dispersion`, the local dispersion tensor `D(x)` is built from the PyPar2 parameters (`Dm`, `alpha_l`, `alpha_t`, and optional velocity floor), and the Zermelo advection wind is Ito-corrected as `v_a = v_Darcy + div(D)` before applying `--fm_asr_conic_velocity_multiplier`. The deterministic self-velocity scale is calibrated by global `C` and `tau`:
  `v_i(x) = C * sqrt(lambda_i(D(x)) / tau)`.
  Equivalently, the metric tensor eigenvalues are `tau / (C^2 * lambda_i(D(x)))`. PyPar2 `dt` is not used in this deterministic scale.

Example FBM run:

```bash
./scripts/run_in_fmm_env.sh python ./scripts/run_fmm.py \
  --path_workdir ./output/run_fbm \
  --num_mc 10 \
  --field_size 64 \
  --covariance fbm \
  --fbm_alpha 0.8 \
  --fbm_c 1.0 \
  --var 1.0 \
  --solver pollock \
  --backend cpu \
  --velocity-location face \
  --no-align-with-modflow-velocity
```

## FMM Solver Options

`scripts/run_fmm.py` supports selecting both the travel-time solver and the backtracking method for all FMM-based paths (`LRP(FMM)` and `FP(FMM)`):

```bash
./scripts/run_in_fmm_env.sh python ./scripts/run_fmm.py \
  --path_workdir ./output/run_scikit_continuous \
  --num_mc 10 \
  --field_size 64 \
  --covariance exp \
  --length_scale 0.1 \
  --std 1.0 \
  --fmm_solver scikit \
  --fmm_backtracking continuous
```

Options:

- `--fmm_solver`: `scikit` or `custom`
- `--fmm_backtracking`: `continuous` or `discrete`

Defaults:

- `--fmm_solver scikit`
- `--fmm_backtracking continuous`

## FM-ASR Finsler Solver

`FMASR2D` supports smooth Finsler/Randers norms, including metrics built from a cell-centered velocity field. A source-line travel-time solve can be run directly from a `(ny, nx, 2)` velocity array:

```python
import numpy as np
from fmm_core import FMASR2D

ny, nx = 101, 101
W = np.zeros((ny, nx, 2), dtype=float)
W[..., 0] = 1.0  # rightward local velocity

source = np.zeros((ny, nx), dtype=bool)
source[:, 0] = True

solver = FMASR2D.from_velocity_field(
    W,
    h=1.0,
    perp_ratio=0.5,
    back_factor=2.0,
    direction="from_source",
)
T = solver.solve(source)
```

Use `isotropic_only=True` to reduce the local indicatrix to a circle whose radius is the velocity magnitude. Use `direction="to_source"` for the backward/escape orientation.

## Mixed/Conic FM-ASR Solver

`MixedFMASR2D` handles the arbitrary-wind Zermelo case with a per-cell regime split. It accepts a cell-centered wind field and an optional SPD ground metric field:

```python
import numpy as np
from fmm_core import MixedFMASR2D, extract_mixed_fm_asr_path

ny, nx = 101, 101
W = np.zeros((ny, nx, 2), dtype=float)
W[..., 0] = 2.0

source = np.zeros((ny, nx), dtype=bool)
source[:, 0] = True
target = np.zeros((ny, nx), dtype=bool)
target[:, -1] = True

solver = MixedFMASR2D.from_velocity_field(
    W,
    h=1.0,
    direction="from_source",
    lambda_threshold=0.0,
    stencil_radius=8,
    edge_samples=64,
)
T = solver.solve(source)
path, travel_time, chosen_target = extract_mixed_fm_asr_path(solver, T, source, target)
```

In the Monte Carlo runners, `fp_fm_asr_conic` uses `MixedFMASR2D` with the Ito-corrected advection wind `v_Darcy + div(D)` when `self_velocity=dispersion`. Local anisotropy and ellipse orientation come from the PyPar2 dispersion tensor `D(x)`, while `--fm_asr_conic_dispersion_c` and `--fm_asr_conic_dispersion_tau` set one global speed scale for the whole run.

## FMM Velocity Options

FMM speed preparation is configurable:

```bash
./scripts/run_in_fmm_env.sh python ./scripts/run_fmm.py \
  --path_workdir ./output/run1 \
  --num_mc 10 \
  --field_size 64 \
  --covariance exp \
  --length_scale 0.1 \
  --std 1.0 \
  --fmm_velocity_layout face \
  --fmm_face_output full \
  --fmm_face_mapping to_cell_avg \
  --fmm_zero_policy obstacle \
  --fmm_min_speed 1e-12
```

Options:

- `--fmm_velocity_layout`: `face` or `cell`
- `--fmm_face_output`: `full` or `trimmed` (used for `face`, default `full`)
- `--fmm_face_mapping`: `to_cell_avg` or `direct` (used for `face`)
- `--fmm_zero_policy`: `obstacle`, `clip`, or `error`
- `--fmm_min_speed`: speed floor used by `clip`/`obstacle`

Face contracts:

- `full`: staggered physical faces, `vx (ny, nx+1)`, `vy (ny+1, nx)`
- `trimmed`: per-cell right/top faces, `vx (ny, nx)`, `vy (ny, nx)`

Notes:

- `full` is the default for FMM face layout.
- `full` with `--fmm_face_mapping direct` is not supported.
- `to_cell_avg` on `full` uses symmetric adjacent-face averaging of magnitudes before forming the scalar speed field.
- `trimmed` preserves the legacy equal-shape `QXX/QYY`-style contract used by the earlier FMM speed-prep path.

Additional schema fields now include:

- `fmm_velocity_layout`, `fmm_face_output`, `fmm_face_mapping`, `fmm_solver`, `fmm_backtracking`, `fmm_zero_policy`, `fmm_min_speed`
- `fmm_zero_count`, `fmm_nontraversable_count`
- `pt_solver`, `pt_backend`, `pt_num_particles`, `pt_velocity_location`, `pt_align_with_modflow_velocity`
- `len_fp_fm_asr`, `len_fp_fm_asr_iso`, `travel_time_fm_asr`, `travel_time_fm_asr_iso`
- `len_fp_fm_asr_conic`, `travel_time_fm_asr_conic`
- `endpoint_dy_fp_vs_fm_asr`, `endpoint_dy_fp_vs_fm_asr_iso`, `endpoint_dy_fp_vs_fm_asr_conic`
- `x_end_fp_fm_asr`, `y_end_fp_fm_asr`, `x_end_fp_fm_asr_iso`, `y_end_fp_fm_asr_iso`, `x_end_fp_fm_asr_conic`, `y_end_fp_fm_asr_conic`
- `fm_asr_enabled`, `fm_asr_perp_ratio`, `fm_asr_back_factor`, `fm_asr_min_speed`, `fm_asr_velocity_multiplier`, `fm_asr_max_steps`
- `fm_asr_conic_enabled`, `fm_asr_conic_self_velocity`, `fm_asr_conic_velocity_multiplier`, `fm_asr_conic_lambda_threshold`
- `fm_asr_conic_dispersion_c`, `fm_asr_conic_dispersion_tau`, `fm_asr_conic_dispersion_eigenvalue_floor`
- `fm_asr_conic_stencil_radius`, `fm_asr_conic_edge_samples`, `fm_asr_conic_max_steps`
- `comp_time_fp_fm_asr`, `comp_time_fp_fm_asr_iso`, `comp_time_fp_fm_asr_conic`

## Random Seed Control

`scripts/run_fmm.py` supports deterministic seeding for Monte Carlo runs.

Options:

- `--seed`: base seed (if omitted, behavior remains non-deterministic).
- `--seed_mode`: `strict_mc` (recommended), `global_stream`, or `best_effort`.
- `--variance_seed_policy`: `same`, `offset`, or `explicit`.
- `--variance_seed_offset`: offset multiplier used with `offset`.
- `--variance_seed`: explicit run seed used with `explicit`.
- `--variance_rank`: variance index used with `offset`.

Recommended deterministic mode:

```bash
./scripts/run_in_fmm_env.sh python ./scripts/run_fmm.py \
  --path_workdir ./output/run_seeded \
  --num_mc 50 \
  --field_size 200 \
  --covariance exp \
  --length_scale 0.05 \
  --var 1.0 \
  --seed 12345 \
  --seed_mode strict_mc \
  --variance_seed_policy same
```

Variance sweep behavior:

- Same seeds for all variances:
  - `--seed 12345 --variance_seed_policy same`
- Different deterministic seeds by variance index:
  - `--seed 12345 --variance_seed_policy offset --variance_rank <i>`
- Fully explicit seed per variance run:
  - `--seed 12345 --variance_seed_policy explicit --variance_seed <seed_i>`

## GPU Submission

For GPU Pollock fastest-path sweeps with an exact particle count, use:

```bash
./submit_run4_var_sweep_gpu.sh
```

That script:

- requests `1` GPU per Slurm job
- uses `scripts/run_fmm_gpu_worker.py`
- uses `--solver pollock --backend gpu`
- uses `--num_particles 1000000`
- uses `--cpu_workers 6`

Operational notes:

- Host RAM in the script is set by `--cpus-per-task=10` and `--mem-per-cpu=8GB` in Slurm, which requests about `80GB` total system memory for the job.
- The larger risk for this workflow is GPU memory and runtime, not host RAM.
- Run one pilot job first and inspect `sacct ... MaxRSS`, `sstat`, `nvidia-smi`, and the generated `gpu_profile_*.log` before launching the full sweep.
