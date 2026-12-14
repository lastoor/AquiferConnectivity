"""Plane-to-plane 3-D Finsler paths from FlowSimulation face velocities.

Run from Algorithm/: python validation3d/finsler_paths.py --directory DATA
Expects flow_SEED.npz, optionally paired with pt_SEED.npz for a same-start
sensitivity check. The particle trajectory never enters the front solve.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

if __package__:
    from .compare import vertex_wind
else:
    from compare import vertex_wind
from fmm_core import FMASR3D, trace_to_outlet


def integrated_action(path, interp, *, perp_ratio=.5, back_factor=2.):
    """Midpoint quadrature of the forward Randers cost in trilinear wind."""
    d = np.diff(path, axis=0)
    w = interp(.5*(path[1:]+path[:-1])[:, ::-1])
    speed = np.linalg.norm(w, axis=1)
    if np.any(speed <= 0.):
        raise ValueError("zero velocity on reconstructed path")
    along = np.einsum("ij,ij->i", d, w)/speed
    perp = d-along[:, None]*(w/speed[:, None])
    a = .5 * (back_factor+1.)
    c = .5 * (back_factor-1.)
    local = (np.hypot(a*along, np.linalg.norm(perp, axis=1)/perp_ratio)-c*along)/speed
    return float(np.sum(local))


def solve(wind, spacing, *, perp_ratio=.5, back_factor=2.):
    mask = np.zeros(wind.shape[:-1], bool)
    mask[..., -1] = True
    solver = FMASR3D(wind, direction="to_source", queue="heap",
                     spacing=spacing, perp_ratio=perp_ratio, back_factor=back_factor)
    T, P = solver.solve_with_policy(mask)
    return T, P, solver.radius, solver.face_count


def matched_lattice(T, spacing, factor=8):
    """Minimum bilinear inlet value on the dense particle midpoint grid."""
    nz, ny = np.array(T.shape[:2])-1
    j = (np.arange(factor*ny)+.5)*spacing[1]/factor
    k = (np.arange(factor*nz)+.5)*spacing[2]/factor
    grid = RegularGridInterpolator((np.arange(nz+1)*spacing[2],
                                    np.arange(ny+1)*spacing[1]), T[..., 0])
    sampled = grid((k[:, None], j[None, :]))
    iz, iy = np.unravel_index(sampled.argmin(), sampled.shape)
    return float(sampled[iz, iy]), np.array([0., j[iy], k[iz]])


def reconstruct(wind, spacing, T, P, requested_start=None, *,
                perp_ratio=.5, back_factor=2.):
    """Keep grid value, geometric length and integrated action distinct."""
    axes = tuple(np.arange(n)*h for n, h in zip(wind.shape[:3], spacing[::-1]))
    interp = RegularGridInterpolator(axes, wind)
    value = RegularGridInterpolator(axes, T)
    z, y = np.unravel_index(T[..., 0].argmin(), T[..., 0].shape)
    starts = {"": np.array([0., y*spacing[1], z*spacing[2]])}
    if requested_start is not None:
        starts["_same_start"] = requested_start
    result = dict(T_inlet=T[..., 0], perp_ratio=perp_ratio, back_factor=back_factor,
                  spacing=spacing, action_label_warning_threshold=.10)
    result["dense_fm_time"], result["dense_start_xyz"] = matched_lattice(T, spacing)
    result["dense_factor"] = 8
    for label, xyz in starts.items():
        path = trace_to_outlet(P, xyz, spacing=spacing)
        fine = trace_to_outlet(P, xyz, spacing=spacing, step=.0625*min(spacing))
        v = value(path[:, ::-1])
        result["path_xyz"+label] = path
        result["fm_time"+label] = float(v[0])
        result["length"+label] = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        metric = dict(perp_ratio=perp_ratio, back_factor=back_factor)
        result["action_time"+label] = integrated_action(path, interp, **metric)
        result["fine_action_time"+label] = integrated_action(fine, interp, **metric)
        gap = result["action_time"+label]/result["fm_time"+label]-1.
        result["relative_action_label_gap"+label] = gap
        result["action_label_warning"+label] = abs(gap) > result["action_label_warning_threshold"]
        result["fine_outlet_change"+label] = np.linalg.norm(path[-1]-fine[-1])
        result["max_value_rise"+label] = max(0., float(np.diff(v).max()))
        result["min_dx"+label] = np.diff(path[:, 0]).min()
    return result


def one(directory, seed, *, perp_ratio=.5, back_factor=2.):
    args = dict(perp_ratio=perp_ratio, back_factor=back_factor)
    with np.load(directory/f"flow_{seed}.npz", allow_pickle=False) as flow:
        if "seed" in flow and int(flow["seed"]) != seed:
            raise ValueError("hydraulic field seed does not match filename")
        spacing = flow["spacing"]
        wind = vertex_wind(flow)
    mark = time.perf_counter()
    T, P, radius, face_count = solve(wind, spacing, **args)
    print(f"seed {seed}: marched R={radius}, {face_count} triangles, "
          f"{time.perf_counter()-mark:.2f} s", flush=True)
    pt_file = directory/f"pt_{seed}.npz"
    start = None
    if pt_file.exists():
        with np.load(pt_file, allow_pickle=False) as particle:
            if "seed" in particle and int(particle["seed"]) != seed:
                raise ValueError("particle seed does not match filename")
            start = particle["fastest_path_xyz"][0]
            if start[0] != 0.:
                raise ValueError("particle launch must be on the inlet plane")
    result = reconstruct(wind, spacing, T, P, start, **args)
    out = directory/f"fm_{seed}.npz"
    temp = directory/f".fm_{seed}.npz"
    np.savez(temp, seed=seed, radius=radius, face_count=face_count, **result)
    temp.replace(out)
    print(f"seed {seed}: FM label {result['fm_time']:.6f}, "
          f"trace action {result['action_time']:.6f}, length {result['length']:.6f}, "
          f"max rise {result['max_value_rise']:.6g}, "
          f"fine outlet change {result['fine_outlet_change']:.6g}", flush=True)
    for label in ("", "_same_start"):
        if result.get("action_label_warning"+label):
            print("  Warning: "
                  f"{label.removeprefix('_') or 'free-start'} trace action differs "
                  f"from the grid label by {result['relative_action_label_gap'+label]:+.1%}.",
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=range(123, 133))
    parser.add_argument("--perp-ratio", type=float, default=.5,
                        help="sideways effective speed divided by pore speed")
    parser.add_argument("--back-factor", type=float, default=2.,
                        help="pore speed divided by upstream effective speed")
    args = parser.parse_args()
    for number in args.seeds:
        one(args.directory, number, perp_ratio=args.perp_ratio,
            back_factor=args.back_factor)
