"""Dense flux-weighted launches and a fixed-velocity grid sensitivity check."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator


def dense_particles(case, fields, refinement, reference):
    from simulation.flow3d import track_particles

    if refinement < 1:
        raise ValueError("refinement must be positive")
    nz, ny, nx = case["k_field"].shape
    n = nz * ny * refinement**2
    pollock = np.empty(n)
    grid = {name: np.empty(n) for name in fields}
    weights = np.empty(n)
    best = np.inf
    axes = case["z_faces"], case["y_faces"]
    interpolate = {key: RegularGridInterpolator(axes, t[..., 0]) for key, t in fields.items()}
    for start in range(0, n, 32768):
        chunk = slice(start, min(start + 32768, n))
        iz, iy = np.divmod(np.arange(chunk.start, chunk.stop), ny * refinement)
        # Uniform unit cells; launches have equal area, not equal discharge.
        points = np.column_stack((np.zeros(len(iz)), (iy+.5)/refinement, (iz+.5)/refinement))
        tracks = track_particles(case, points)
        if not np.all(tracks["status"] == 0) or not np.isfinite(tracks["travel_time"]).all():
            raise AssertionError("A dense launch failed")
        pollock[chunk] = tracks["travel_time"]
        weights[chunk] = case["qx"][iz//refinement, iy//refinement, 0] / refinement**2
        for key, interp in interpolate.items():
            grid[key][chunk] = interp(points[:, [2, 1]])
        fastest = int(np.argmin(tracks["travel_time"]))
        if tracks["travel_time"][fastest] < best:
            best = float(tracks["travel_time"][fastest])
            launch = points[fastest].copy()
            outlet = tracks["end_xyz"][fastest].copy()
    rk, end = reference(case, launch)
    np.testing.assert_allclose(rk, best, rtol=1e-8)
    np.testing.assert_allclose(end, outlet, rtol=1e-8, atol=1e-9)
    # For streamtubes spanning the saturated box, integral(t dQ) = pore volume.
    benchmark = float(case["porosity"]) * nx * ny * nz / weights.sum()
    weights /= weights.sum()
    times = dict(Pollock=pollock, **grid)
    stats = {}
    for key, t in times.items():
        order = np.argsort(t)
        quantiles = np.interp([.01, .5, .99], np.cumsum(weights[order]), t[order])
        stats[key] = dict(min_time=float(t.min()), flux_mean=float(weights @ t),
                          flux_quantiles_01_50_99=quantiles.tolist())
    summary = dict(n_launches=n, backend="CPU", inlet_shape_zy=[nz*refinement, ny*refinement],
                   pore_volume_over_discharge=float(benchmark), earliest_start=launch.tolist(),
                   earliest_outlet=outlet.tolist(), earliest_reference_relative=float(abs(rk/best - 1)),
                   particle_mean_relative_difference=float(abs(stats["Pollock"]["flux_mean"]/benchmark - 1)),
                   methods=stats)
    return times, weights, summary


def wind_reference(wind, launches, fields, particles):
    """Independently integrate dy/dx, dz/dx and dt/dx in the trilinear vertex field."""
    from fmm_core import solve_conic_slab_3d

    axes = tuple(np.arange(n) for n in wind.shape[:3])
    velocity = RegularGridInterpolator(axes, wind)
    state = np.column_stack((launches[:, 1:], np.zeros(len(launches)))).ravel()

    def rhs(x, flat):
        y, z, _ = flat.reshape(-1, 3).T
        u, v, w = velocity(np.column_stack((z, y, np.full_like(y, x)))).T
        return np.column_stack((v/u, w/u, 1/u)).ravel()

    for x in range(len(axes[2]) - 1):
        sol = solve_ivp(rhs, (x, x+1), state, method="DOP853", rtol=1e-10, atol=1e-11)
        if not sol.success:
            raise RuntimeError(sol.message)
        state = sol.y[:, -1]
    reference = state.reshape(-1, 3)[:, 2]

    def compare(values, ref):
        e = np.abs(values/ref - 1)
        return dict(median=float(np.median(e)), maximum=float(e.max()),
                    relative_l2=float(np.linalg.norm(values-ref)/np.linalg.norm(ref)))

    results = {}
    for factor in (1, 2, 4, 8):
        axes_fine = tuple(np.linspace(a[0], a[-1], (len(a)-1)*factor + 1) for a in axes)
        if factor == 1:
            t = fields["Advection"]
        else:
            # Resample the same trilinear field, not a new Darcy solution.
            fine = velocity(tuple(np.meshgrid(*axes_fine, indexing="ij", sparse=True)))
            t = solve_conic_slab_3d(fine, spacing=(1./factor,)*3, boundary="reject")
        sampled = RegularGridInterpolator(axes_fine[:2], t[..., 0])(launches[:, [2, 1]])
        results[str(factor)] = compare(sampled, reference)
    return reference, dict(vertex_rk_vs_pollock=compare(reference, particles),
                           advection_vs_vertex_rk=results)
