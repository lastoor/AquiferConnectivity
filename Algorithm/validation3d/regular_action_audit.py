"""Audit fixed-curve actions from regular_benchmark.py, independently of its fit.

Use --pool16 to include both primary and expanded particle searches. Repeated
curves (e.g., the same free-inlet trace in each search) remain separate records,
not independent observations. Bounds refer only to the curve being integrated.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

if __package__:
    from .regular_benchmark import GAUGE, SEEDS, STENCILS, digest, load_flow
else:
    from regular_benchmark import GAUGE, SEEDS, STENCILS, digest, load_flow
from fmm_core.action_3d import path_action_bounds


def midpoint_check(wind, path, max_step=.002):
    """Independent direct interpolation of unit-grid data on short subsegments."""
    delta = np.diff(path, axis=0)
    length = np.linalg.norm(delta, axis=1)
    n = np.ceil(length/max_step).astype(int)
    ids = np.repeat(np.arange(len(n)), n)
    frac = (np.arange(len(ids)) - (np.cumsum(n)-n)[ids] + .5)/n[ids]
    mid = path[ids] + frac[:, None]*delta[ids]
    vel = np.column_stack([map_coordinates(wind[..., j], mid.T[::-1], order=1,
                                            mode="nearest", prefilter=False)
                           for j in range(3)])
    speed = np.linalg.norm(vel, axis=1)
    cosine = np.sum(vel*delta[ids], axis=1) / (speed*length[ids])
    a, b = (GAUGE["back_factor"]+1.)/2., 1./GAUGE["perp_ratio"]
    penalty = np.sqrt(b*b + (a*a-b*b)*cosine**2) - (a-1.)*cosine
    return float(np.sum(penalty*length[ids]/(n[ids]*speed)))


def audit(wind, f, seed, stencil, pooled, checksum):
    if (int(f["seed"]) != seed or str(f["stencil"]) != stencil
            or str(f["flow_sha256"]) != checksum or pooled != ("challenge_time" in f)
            or any(float(f[k]) != v for k, v in GAUGE.items())):
        raise ValueError("Trace and field configuration do not match")
    curves = {"particle": (f["particle_xyz"], float(f["particle_action"]))}
    for inlet, suffix in (("free", ""), ("shared", "_same_start")):
        for kind, prefix in (("raw", ""), ("refined", "refined_")):
            p = f[prefix+"path_xyz"+suffix]
            np.testing.assert_array_equal(p[0], f["path_xyz"+suffix][0])
            if suffix:
                np.testing.assert_array_equal(p[0], f["particle_xyz"][0])
            curves[inlet+"_"+kind] = (p, float(f[prefix+"action_time"+suffix]))
    for name, (p, action) in curves.items():
        np.testing.assert_array_equal(p[[0, -1], 0], [0., 100.])
        lo, hi = path_action_bounds(wind, p, **GAUGE)
        midpoint = midpoint_check(wind, p)
        if not (0. < lo <= action <= hi and (hi-lo)/action < 1.e-6
                and abs(midpoint/action-1.) < 1.e-6):
            raise AssertionError(f"{seed} {stencil} {name}: {lo}, {action}, {hi}, {midpoint}")
        yield dict(seed=seed, stencil=stencil, reference="pooled" if pooled else "primary",
                   curve=name, action=action, lower=lo, upper=hi,
                   width_relative=(hi-lo)/action, midpoint=midpoint,
                   midpoint_relative=midpoint/action-1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="flow_SEED.npz directory")
    parser.add_argument("--out", type=Path, required=True, help="regular_benchmark output root")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--pool16", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--stencils", choices=STENCILS, nargs="+", default=STENCILS)
    args = parser.parse_args()
    rows = []
    for seed in args.seeds:
        path = args.inputs/f"flow_{seed}.npz"
        wind, checksum = load_flow(path, seed), digest(path)
        for stencil in args.stencils:
            for prefix in (("trace", "pooled") if args.pool16 else ("trace",)):
                with np.load(args.out/stencil/f"{prefix}_{seed}.npz", allow_pickle=False) as f:
                    rows.extend(audit(wind, f, seed, stencil, prefix == "pooled", checksum))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} records; largest relative width "
          f"{max(r['width_relative'] for r in rows):.3g}, largest absolute relative "
          f"midpoint discrepancy {max(abs(r['midpoint_relative']) for r in rows):.3g}")
    print("Analytic enclosures of fixed polyline actions only. Float64, no outward rounding.")


if __name__ == "__main__":
    main()
