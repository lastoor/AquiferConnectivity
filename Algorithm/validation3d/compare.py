"""Paired 3-D travel-time comparison using the sibling FlowSimulation checkout.

Run from Algorithm/: python validation3d/compare.py --output-dir output/validation3d
Pollock and the independent cellwise RK reference solve the same tracking problem.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ALGORITHM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ALGORITHM / "src"))
sys.path.insert(0, os.environ.get("FLOWSIM_PATH", str(ALGORITHM.parents[1] / "FlowSimulation")))

POROSITY = 0.30
SPACING = (1.0, 1.0, 1.0)
WIND_FRACTION = 0.20


def check_flow(case):
    """Check conservation, boundary conditions and Darcy's law on the native grid."""
    K = case["k_field"]
    h = case["head"]
    phi = float(case["porosity"])
    if K.ndim != 3 or h.shape != K.shape or not np.all(K > 0):
        raise ValueError("Expected a positive, three-dimensional cell conductivity")
    widths = [np.diff(case[f"{a}_faces"]) for a in "xyz"]
    spacing = [float(w[0]) for w in widths]
    n = K.shape[::-1]
    q = [case[f"q{a}"] for a in "xyz"]
    for i, a in enumerate("xyz"):
        np.testing.assert_allclose(widths[i], np.full(n[i], spacing[i]))
        np.testing.assert_allclose(q[i], phi * case[f"v{a}"], rtol=1e-11, atol=1e-13)
        left, right = [slice(None)] * 3, [slice(None)] * 3
        left[2 - i], right[2 - i] = slice(None, -1), slice(1, None)
        k0, k1 = K[tuple(left)], K[tuple(right)]
        harmonic = 2 * k0 * k1 / (k0 + k1)
        interior = -harmonic * np.diff(h, axis=2 - i) / spacing[i]
        np.testing.assert_allclose(
            np.take(q[i], np.arange(1, n[i]), axis=2 - i), interior,
            rtol=1e-10, atol=1e-12,
        )
    # The experiment always prescribes unit head at x=0 and zero at x=L.
    np.testing.assert_allclose(q[0][..., 0], 2 * K[..., 0] * (1 - h[..., 0]) / spacing[0])
    np.testing.assert_allclose(q[0][..., -1], 2 * K[..., -1] * h[..., -1] / spacing[0])
    np.testing.assert_allclose(q[1][:, [0, -1], :], 0, atol=1e-13)
    np.testing.assert_allclose(q[2][[0, -1], ...], 0, atol=1e-13)
    divergence = sum(np.diff(f, axis=2 - i) / spacing[i] for i, f in enumerate(q))
    face_scale = max(np.max(np.abs(f)) / spacing[i] for i, f in enumerate(q))
    area = spacing[1] * spacing[2]
    qi, qo = [float(q[0][..., j].sum() * area) for j in (0, -1)]
    if not np.all(q[0] > 0):
        raise ValueError("This comparison requires strictly downstream x velocities")
    residual = float(np.max(np.abs(divergence)) / face_scale)
    mismatch = abs(qi - qo) / qi
    if not (residual < 1e-9 and mismatch < 1e-9):
        raise AssertionError("Conservation check failed")
    return dict(inlet=qi, outlet=qo, relative_balance=mismatch, relative_divergence=residual)


def rk_reference(case, start):
    """Numerically integrate the same face-linear field, with x as independent variable.

    This intentionally uses neither Pollock's logarithmic exit time nor its
    cell index bookkeeping. Stop at an outward transverse face, otherwise at
    the next x face. Positive vx everywhere is checked before validation.
    """
    x, y, z = map(float, start)
    xf, yf, zf = (case[f"{a}_faces"] for a in "xyz")
    ix, iy, iz = [int(np.searchsorted(f, p, side="right") - 1)
                  for f, p in zip((xf, yf, zf), (x, y, z))]
    state = np.array([y, z, 0.0])
    for _ in range(1 + case["head"].size):
        if ix == len(xf) - 1:
            return state[2], np.array([x, state[0], state[1]])
        if not (0 <= iy < len(yf) - 1 and 0 <= iz < len(zf) - 1):
            raise RuntimeError("Reference path left a no-flow wall")
        lo = np.array([xf[ix], yf[iy], zf[iz]])
        hi = np.array([xf[ix + 1], yf[iy + 1], zf[iz + 1]])
        v0 = np.array([case[f"v{a}"][iz, iy, ix] for a in "xyz"])
        v1 = np.array([case["vx"][iz, iy, ix + 1], case["vy"][iz, iy + 1, ix],
                       case["vz"][iz + 1, iy, ix]])
        gradient = (v1 - v0) / (hi - lo)

        def rhs(abscissa, s):
            u, v, w = v0 + gradient * (np.array([abscissa, s[0], s[1]]) - lo)
            return v / u, w / u, 1 / u

        events, directions = [], []
        for axis in (1, 2):
            for direction, edge, speed in [(-1, lo[axis], v0[axis]), (1, hi[axis], v1[axis])]:
                if direction * speed > 0:
                    def crossing(_, s, i=axis - 1, value=edge):
                        return s[i] - value
                    crossing.direction = direction
                    crossing.terminal = True
                    events.append(crossing)
                    directions.append((axis, direction, edge))

        step = solve_ivp(rhs, (x, hi[0]), state, events=events, method="DOP853",
                         rtol=1e-11, atol=1e-12)
        if not step.success:
            raise RuntimeError(step.message)
        x, state = float(step.t[-1]), step.y[:, -1].copy()
        if step.status == 1:
            axis, direction, edge = directions[next(i for i, t in enumerate(step.t_events) if t.size)]
            state[axis - 1] = edge
            if axis == 1:
                iy += direction
            else:
                iz += direction
        if x == hi[0]:
            ix += 1
    raise RuntimeError("Reference path exhausted the cell budget")


def vertex_wind(case):
    """Average adjacent face samples to vertices; preserve normal boundary values."""
    components = []
    for i, a in enumerate("xyz"):
        v = case[f"v{a}"]
        for axis in range(3):
            if axis != 2 - i:
                pads = [(0, 0)] * 3
                pads[axis] = (1, 1)
                p = np.moveaxis(np.pad(v, pads, mode="edge"), axis, 0)
                v = np.moveaxis(0.5 * (p[1:] + p[:-1]), 0, axis)
        components.append(v)
    return np.stack(components, axis=-1)


def grid_times(wind):
    from fmm_core import FMASR3D, solve_conic_slab_3d

    outlet = np.zeros(wind.shape[:-1], dtype=bool)
    outlet[..., -1] = True
    speed = WIND_FRACTION * float(wind[..., 0].min())
    solver = FMASR3D.from_velocity_field(
        wind, spacing=SPACING, direction="to_source", perp_ratio=0.5,
        back_factor=2.0, isotropic_only=False,
    )
    randers = solver.solve(outlet)
    values = {
        "Advection": solve_conic_slab_3d(wind, spacing=SPACING, self_speed=0.0, boundary="reject"),
        "Randers": randers,
        "Zermelo": solve_conic_slab_3d(wind, spacing=SPACING, self_speed=speed, boundary="reject"),
    }
    for name, t in values.items():
        if t.shape != outlet.shape or not np.isfinite(t).all() or not np.all(t[..., :-1] > 0):
            raise AssertionError(f"{name} returned invalid grid travel times")
        np.testing.assert_allclose(t[..., -1], 0, atol=1e-12)
    return values, speed, dict(radius=int(solver.radius), faces=int(solver.face_count),
                               queue=solver.queue_used, perp_ratio=0.5, back_factor=2.0)


def inlet_samples(t, case):
    """Bilinear evaluation at each recorded inlet launch, not a minimum over vertices."""
    y, z = case["release_xyz"][:, 1:].T
    j, k = (np.searchsorted(case[f"{a}_faces"], p) - 1 for a, p in zip("yz", (y, z)))
    for a, p, idx in zip("yz", (y, z), (j, k)):
        faces = case[f"{a}_faces"]
        np.testing.assert_allclose(p, (faces[idx] + faces[idx + 1]) / 2)
    return (t[k, j, 0] + t[k + 1, j, 0] + t[k, j + 1, 0] + t[k + 1, j + 1, 0]) / 4


def analytic_cases():
    """Uniform head gradient: exact through-time for every stratified streamtube."""
    from simulation.flow3d import solve_flow, track_particles

    nz, ny, nx = 4, 5, 8
    zz, yy = np.indices((nz, ny))
    starts = np.column_stack((np.zeros(nz * ny), yy.ravel() + .5, zz.ravel() + .5))
    checks = {}
    for name, k in (("uniform", np.ones((nz, ny))),
                    ("stratified", 0.65 + 0.12 * zz + 0.07 * yy)):
        case = solve_flow(np.broadcast_to(k[..., None], (nz, ny, nx)).copy(), spacing=SPACING,
                          porosity=POROSITY, head_left=1., head_right=0.)
        flux = check_flow(case)
        particle = track_particles(case, starts)
        np.testing.assert_array_equal(particle["status"], np.zeros(len(starts)))
        target = POROSITY * nx**2 / k
        np.testing.assert_allclose(particle["travel_time"], target.ravel(), rtol=1e-10)
        np.testing.assert_allclose(particle["end_xyz"][:, 1:], starts[:, 1:], atol=1e-10)
        # Here y,z stay at transverse cell centers to represent the analytic
        # shears exactly. No transverse wind is prescribed or needed.
        v = k / (POROSITY * nx)
        wind = np.zeros((nz, ny, nx + 1, 3))
        wind[..., 0] = v[..., None]
        np.testing.assert_allclose(case["vx"], wind[..., 0], rtol=1e-10)
        np.testing.assert_allclose(case["vy"], 0, atol=1e-11)
        np.testing.assert_allclose(case["vz"], 0, atol=1e-11)
        fields, speed, _ = grid_times(wind)
        np.testing.assert_allclose(fields["Advection"][..., 0], target, rtol=1e-10)
        # Paths with extra control can switch streamtubes, so in stratified
        # media only the fastest aligned layer has a common closed-form bound.
        metrics = {}
        for method, t in fields.items():
            exact = nx / (v + (speed if method == "Zermelo" else 0))
            if name == "uniform" or method == "Advection":
                np.testing.assert_allclose(t[..., 0], exact, rtol=1e-9)
            np.testing.assert_allclose(t[..., 0].min(), exact.min(), rtol=1e-9)
            metrics[method] = float(t[..., 0].min())
        checks[name] = dict(flux=flux, analytic_min=float(target.min()),
                            max_particle_error=float(np.max(abs(particle["travel_time"] - target.ravel()))),
                            grid_min=metrics, self_speed=speed)
    return checks


def differences(sample, reference):
    delta = sample - reference
    rel = np.abs(delta) / reference
    return dict(min_time=float(np.min(sample)), median_time=float(np.median(sample)),
                median_abs_relative=float(np.median(rel)),
                p95_abs_relative=float(np.percentile(rel, 95)), max_abs_relative=float(np.max(rel)),
                rmse=float(np.sqrt(np.mean(delta**2))),
                relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(reference)))


def benchmark(shape, seed, std, length):
    from simulation.flow3d import run_case

    case = run_case(shape=shape, spacing=SPACING, seed=seed, std=std,
                    correlation_length=length, porosity=POROSITY, head_left=1., head_right=0.)
    flux = check_flow(case)
    k = case["k_field"]
    if not all(np.any(np.abs(np.diff(k, axis=i)) > 1e-10) for i in range(3)):
        raise AssertionError("Expected conductivity variation along all three axes")
    starts = case["release_xyz"]
    ref = case["travel_time"]
    np.testing.assert_allclose(starts[:, 0], 0)
    if len(ref) != shape[0] * shape[1] or not np.all(np.isfinite(ref) & (ref > 0)):
        raise AssertionError("Expected every inlet center to reach the outlet")
    ode = [rk_reference(case, start) for start in starts]
    rk_time, rk_xyz = map(np.asarray, zip(*ode))
    np.testing.assert_allclose(rk_time, ref, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(rk_xyz, case["outlet_xyz"], rtol=1e-8, atol=1e-9)
    wind = vertex_wind(case)
    values, speed, diagnostics = grid_times(wind)
    samples = {"Pollock": ref, "DOP853": rk_time}
    samples.update({name: inlet_samples(t, case) for name, t in values.items()})
    summary = dict(shape_zyx=list(shape), spacing_xyz=list(SPACING), seed=seed, logk_std_input=std,
                   correlation_length=length, porosity=POROSITY, head_left=1., head_right=0.,
                   actual_std_logk=float(np.std(np.log(k))), n_launches=len(starts),
                   inlet_plane="x=0", outlet_plane="x=L", flux=flux, self_speed=speed,
                   randers=diagnostics, min_vertex_vx=float(wind[..., 0].min()), min_face_vx=float(case["vx"].min()),
                   max_rk_endpoint_distance=float(np.max(np.linalg.norm(rk_xyz-case["outlet_xyz"], axis=1))),
                   methods={name: differences(t, ref) for name, t in samples.items()})
    return case, samples, summary, wind, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output/validation3d"))
    parser.add_argument("--shape", type=int, nargs=3, metavar=("NZ", "NY", "NX"), default=(8, 10, 18))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--std", type=float, default=0.55)
    parser.add_argument("--correlation-length", type=float, default=1.8)
    parser.add_argument("--refinement", type=int, default=64, help="Launch subdivisions along each face axis")
    parser.add_argument("--no-plots", action="store_true", help="Skip Matplotlib, save JSON and arrays")
    args = parser.parse_args()
    analytic = analytic_cases()
    from sampling import dense_particles, wind_reference
    case, samples, hetero, wind, fields = benchmark(
        tuple(args.shape), args.seed, args.std, args.correlation_length,
    )
    vertex_times, resolution = wind_reference(wind, case["release_xyz"], fields, samples["Pollock"])
    dense, weights, dense_summary = dense_particles(case, fields, args.refinement, rk_reference)
    summary = {
        "analytic": analytic,
        "heterogeneous": hetero,
        "dense": dense_summary,
        "fixed_wind": resolution,
        "scope": ("All times are from matched inlet starts to the downstream plane. "
                  "Only DOP853 tracks the identical face-linear field as Pollock; "
                  "Advection uses vertex averaging and a slab discretization. "
                  "Randers and Zermelo are different optimization objectives. "
                  "Their differences from Pollock are not numerical errors."),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, allow_nan=False)
    (args.output_dir / "summary.json").write_text(text + "\n", encoding="utf-8")
    np.savez_compressed(args.output_dir / "paired_times.npz",
                        release_xyz=case["release_xyz"], vertex_reference=vertex_times, **samples)
    np.savez_compressed(args.output_dir / "dense_times.npz",
                        shape_zy=dense_summary["inlet_shape_zy"], flux_weights=weights, **dense)
    if not args.no_plots:
        from figures import draw
        draw(case, samples, summary, dense, weights, args.output_dir)
    print(text)


if __name__ == "__main__":
    main()
