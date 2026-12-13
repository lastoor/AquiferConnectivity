# Paired 3D flow and travel-time checks

From `AquiferConnectivity/Algorithm`, use NumPy and SciPy, plus Matplotlib
(3.6 or newer) for figures. Place the 3D-enabled
[FlowSimulation](https://github.com/lastoor/FlowSimulation) checkout beside
`AquiferConnectivity`, or set `FLOWSIM_PATH` to its root. The comparison
imports `simulation.flow3d` from that checkout. It does not run the 2D tools.

```bash
# Small integration test without a plotting dependency.
OPENBLAS_NUM_THREADS=1 python validation3d/compare.py \
    --shape 4 5 8 --refinement 4 --no-plots --output-dir output/validation3d-smoke

# Full reference run, including three PNG and PDF figures.
OPENBLAS_NUM_THREADS=1 python validation3d/compare.py --output-dir output/validation3d
```

A failed check raises an exception. `summary.json` records parameters, flux
checks, solver diagnostics, matched differences, sampling statistics and
fixed-velocity sensitivity. `paired_times.npz` contains the inlet coordinates
and times from each calculation. `dense_times.npz` stores flattened time
arrays and normalized inlet flux weights; reshape each to `shape_zy` in C
order (y varies fastest). All lengths and times are in consistent model units.

## What is checked

1. **Closed-form controls.** For uniform and transverse-layered conductivity,
   head drops linearly from 1 to 0 over length L. Particles travel straight
   along x with time porosity × L² / K. With velocities at transverse cell
   centers, the advection slab should agree on every layer. A steered path
   could switch layers, so only compare the fastest layer to the analytic
   minimum for Randers and Zermelo. For uniform K, check every launch for
   each method, accounting for the additional Zermelo speed.
2. **Heterogeneous transport.** The default seed 123 uses 8 × 10 × 18 unit
   cells (z, y, x), standard deviation of ln K 0.55, correlation length 1.8,
   porosity 0.3, and impermeable side walls. Verify variation along each axis,
   harmonic face fluxes, half-cell head boundaries, local divergence and
   inlet/outlet balance. All x-face velocities must be strictly positive for
   this test. Other seeds or larger contrasts can violate this assumption.
3. **Tracker reference.** Start a Pollock particle at each inlet face center.
   An independent DOP853 integrator solves dy/dx = vy/vx, dz/dx = vz/vx and
   dt/dx = 1/vx. It stops at cell crossings and rebuilds the same face-linear
   velocity locally. Check times and outlet positions against Pollock. This
   tests tracking on a common discrete field, not the true aquifer velocity.
4. **Grid values.** Average each staggered pore velocity component over its
   adjacent transverse faces to construct nodal vectors, replicating edge
   values where necessary. The resulting trilinear field is not generally
   cellwise conservative. Target the entire downstream plane x = L (not one
   fixed outlet point). Evaluate each time map bilinearly at the same inlet
   starts. Compare the zero-control advection slab, a Randers march to the
   outlet (perp_ratio 0.5, back_factor 2), and a downstream Zermelo slab
   (self-speed 0.2 × min vertex vx, 64 directions). The slab rejects
   out-of-bounds departures. The last two objectives allow steering; their
   differences from passive-particle times are **not** tracking errors.
5. **Separate reconstruction from discretization.** Integrate the trilinear
   velocity with DOP853. Compare the advection slab on 1×, 2×, 4×, and 8×
   grids to that reference, resampling the same field and keeping the same
   starts. The reference versus face-linear Pollock instead measures the
   effect of reconstruction. The relative error norms do not add. This is
   not a convergence study of the hydraulic solve. The largest grid contains
   approximately 8³ times the original cell count; keep input grids modest.
6. **Dense sampling.** Subdivide each inlet face into r × r equal-area patches
   (`--refinement`, default 64), then track all patch centers in CPU batches.
   Check the earliest sampled launch independently by DOP853. Weight arrivals
   by local inlet Darcy flux times patch area. For streamtubes spanning the
   box, the flux-weighted mean residence time should approach pore volume
   divided by total discharge. The reported discrepancy includes quadrature
   error. Denser sampling does not refine the flow field or prove a global
   minimum. The grid curves reuse the same weights, not independent particles.

## Reading the figures

- **flow_and_paths_3d**: horizontal and vertical slices use the same ln K
  scale. Arrows show projected flow direction. Polylines connect Pollock
  crossings for the face-center launches, highlighting the earliest of them.
- **paired_travel_times_3d**: maps show time by **inlet** position. Each star
  marks that method's earliest sampled start. The table reports pointwise
  differences, not just the difference between two minima.
- **dense_arrivals_3d**: dense launch times, flux-weighted distributions and
  the separate fixed-field grid check. Only the plotted cumulative curves
  are downsampled; all values enter the statistics.
