"""Paired 3-D Randers benchmark on the fixed 10x penalty experiment.

See REGULAR_BENCHMARK.md. Marching takes only hydraulic data as input.
After both marches, measure recorded traces, with and without conditioning
on the sampled particle winner's inlet. All distances are in cell widths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

if __package__:
    from .compare import vertex_wind
else:
    from compare import vertex_wind
from fmm_core import FMASR3D

SEEDS = tuple(range(133, 143))
STENCILS = ("uniform", "adaptive")
GAUGE = dict(back_factor=10., perp_ratio=.1)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def load_flow(path, seed):
    with np.load(path, allow_pickle=False) as f:
        if int(f["seed"]) != seed or f["k_field"].shape != (80, 80, 100):
            raise ValueError("Wrong flow seed or shape")
        np.testing.assert_allclose(f["spacing"], np.ones(3), rtol=0., atol=0.)
        np.testing.assert_allclose(
            [f[k] for k in ("head_left", "head_right", "porosity", "std", "correlation_length")],
            [1., 0., .3, 1.5, 1.8], rtol=0., atol=1e-12)
        k = np.log(f["k_field"])
        np.testing.assert_allclose([k.mean(), k.std()], [0., 1.5], rtol=0., atol=1e-10)
        if not (0. <= f["relative_imbalance"] < 1.e-8 and 0. <= f["max_abs_divergence"] < 1.e-8):
            raise ValueError("Hydraulic conservation tolerances exceeded")
        return vertex_wind(f)


def march(inputs, out, seed, stencil):
    source = inputs / f"flow_{seed}.npz"
    wind = load_flow(source, seed)
    mask = np.zeros(wind.shape[:3], dtype=bool)
    mask[..., -1] = True
    # Omitting the stencil argument also runs unchanged on the v1 uniform solver.
    mode = {} if stencil == "uniform" else dict(stencil=stencil)
    wall, cpu = time.perf_counter(), time.process_time()
    solver = FMASR3D(wind, direction="to_source", queue="heap", **GAUGE, **mode)
    T, P = solver.solve_with_policy(mask)
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    if (T.shape != mask.shape or P.shape != wind.shape or not np.isfinite(T).all()
            or not np.isfinite(P).all() or np.any(T[~mask] <= 0.)
            or np.any(T[mask] != 0.) or np.any(P[mask] != 0.)):
        raise ValueError("Invalid label or policy")
    np.testing.assert_allclose(np.linalg.norm(P[~mask], axis=-1), 1., atol=1.e-10, rtol=0.)
    stats = getattr(solver, "stencil_stats", {})
    if stencil == "uniform":
        stats = dict(mean_faces=solver.face_count, fallback_nodes=0)
    extra = {}
    if getattr(solver, "last_step_length", None) is not None:
        extra["step_length"] = solver.last_step_length
    save(out / stencil / f"policy_{seed}.npz", seed=seed, stencil=stencil, T=T, P=P,
         radius=solver.radius, face_count=solver.face_count, wall_seconds=wall,
         cpu_seconds=cpu, stats=json.dumps(stats, allow_nan=False),
         flow_sha256=digest(source), **GAUGE, **extra)
    print(f"{seed} {stencil}: T_min={T[..., 0].min():.6f}, max R={solver.radius}, "
          f"max faces={solver.face_count}; {wall:.1f} wall, {cpu:.1f} CPU s. {stats}", flush=True)


def validate_policy(policy, seed, stencil, checksum):
    if (int(policy["seed"]) != seed or str(policy["stencil"]) != stencil
            or str(policy["flow_sha256"]) != checksum
            or any(float(policy[k]) != val for k, val in GAUGE.items())):
        raise ValueError("Policy and hydraulic field, gauge or stencil do not match")


def read_particle(path, seed, factors):
    with np.load(path, allow_pickle=False) as pt:
        if int(pt["seed"]) != seed:
            raise ValueError("Wrong particle record")
        particle = pt["fastest_path_xyz"]
        arrival = pt["fastest_path_time"]
        if (particle.ndim != 2 or particle.shape[1] != 3 or len(particle) < 2
                or not np.isfinite(particle).all() or np.any(particle < -1.e-7)
                or np.any(particle > np.array([100., 80., 80.])+1.e-7)):
            raise ValueError("Invalid particle path")
        np.testing.assert_allclose(particle[[0, -1], 0], [0., 100.], atol=1.e-7, rtol=0.)
        if (arrival.shape != (len(particle),) or arrival[0] != 0. or arrival[-1] <= 0.
                or not np.isfinite(arrival).all() or np.any(np.diff(arrival) < 0.)):
            raise ValueError("Invalid particle arrival times")
        np.testing.assert_array_equal(pt["grid_factors"], factors)
        np.testing.assert_array_equal(pt["grid_counts"], (80*np.array(factors))**2)
        if (int(pt["n_basins"]) != 64 or pt["refinement_times"].shape != (6,)
                or float(pt["separation_cells"]) != 5.):
            raise ValueError("Expected 64 local searches with six rounds")
        grid_size = int(pt["grid_counts"].sum())
        launches = int(pt["n_launched"])
        if not (grid_size <= launches <= grid_size + 64*6*24
                and 0 < int(pt["n_arrived"]) <= launches):
            raise ValueError("Invalid particle launch counts")
        if (pt["grid_times"].shape != (len(factors),) or
                not np.isfinite(pt["grid_times"]).all() or
                not np.isfinite(pt["refinement_times"]).all() or
                np.any(np.diff(np.r_[pt["grid_times"].min(), pt["refinement_times"]]) > 1.e-9)):
            raise ValueError("Particle refinement lost the best available launch")
        np.testing.assert_allclose(arrival[-1], pt["refinement_times"][-1], rtol=1.e-8, atol=0.)
        info = {k: pt[k] for k in ("n_launched", "n_arrived", "grid_times", "refinement_times")}
    return particle, arrival, info


def reference(inputs, seed, pool16):
    path = inputs / f"pt_{seed}.npz"
    particle, arrival, info = read_particle(path, seed, [1, 4, 8])
    info.update(particle_sha256=digest(path), winner_search="primary")
    if pool16:
        path = inputs / f"challenge16_{seed}.npz"
        alt, alt_t, other = read_particle(path, seed, [16])
        info.update(challenge_sha256=digest(path), primary_time=arrival[-1],
                    challenge_time=alt_t[-1], challenge_grid_time=other["grid_times"][0],
                    inlet_change=np.linalg.norm(particle[0]-alt[0]))
        for name in ("n_launched", "n_arrived"):
            info[name] = int(info[name]) + int(other[name])
        if alt_t[-1] < arrival[-1]:
            particle, arrival, info["winner_search"] = alt, alt_t, "challenge16"
    return particle, arrival, info


def measure(inputs, out, seed, stencil, pool16=False):
    """Trace from the FM inlet minimum and, separately, the particle winner.

    No particle position beyond the launch point enters either FM trace
    or optimization. The reference action is evaluated after the solve.
    """
    from fmm_core.action_3d import path_action, refine_to_outlet
    if __package__:
        from .ensemble_figures import check_path
        from .finsler_paths import reconstruct
    else:
        from ensemble_figures import check_path
        from finsler_paths import reconstruct

    flow_path = inputs / f"flow_{seed}.npz"
    policy_path = out / stencil / f"policy_{seed}.npz"
    wind = load_flow(flow_path, seed)
    particle, arrival, info = reference(inputs, seed, pool16)
    particle = check_path(particle)
    with np.load(policy_path, allow_pickle=False) as policy:
        validate_policy(policy, seed, stencil, digest(flow_path))
        info.update({k: policy[k] for k in policy.files if k not in ("T", "P", "step_length")})
        T, P = policy["T"], policy["P"]

    measured = reconstruct(wind, np.ones(3), T, P, particle[0], **GAUGE)
    info.update(policy_sha256=digest(policy_path),
                particle_xyz=particle, particle_t=arrival,
                particle_action=path_action(wind, particle, order=16, **GAUGE))
    for suffix in ("", "_same_start"):
        raw = check_path(measured["path_xyz"+suffix])
        if suffix:
            np.testing.assert_array_equal(raw[0], particle[0])
        else:
            np.testing.assert_allclose(measured["fm_time"], T[..., 0].min(), rtol=1.e-12)
        tic = time.perf_counter()
        result = refine_to_outlet(wind, raw, **GAUGE)
        info["refine_seconds"+suffix] = time.perf_counter()-tic
        refined = check_path(result["path_xyz"])
        np.testing.assert_array_equal(refined[0], raw[0])
        raw_cost, cost = result["raw_action_time"], result["action_time"]
        if not 0. < cost <= raw_cost * (1. + 1.e-12):
            raise ValueError("Refinement increased action")
        # Record the old midpoint quadrature as a cross-check. Unless explicitly
        # labelled, all reported actions use cell-split Gauss quadrature instead.
        info["midpoint_action_time"+suffix] = measured["action_time"+suffix]
        measured["action_time"+suffix] = raw_cost
        gap = raw_cost / measured["fm_time"+suffix] - 1.
        measured["relative_action_label_gap"+suffix] = gap
        measured["action_label_warning"+suffix] = abs(gap) > measured["action_label_warning_threshold"]
        for name in ("iterations", "accepted", "status", "initialization",
                     "raw_quadrature_delta", "quadrature_delta"):
            if name in result:
                info["refine_"+name+suffix] = str(result[name]) if name == "status" else result[name]
        info["refined_path_xyz"+suffix] = refined
        info["refined_action_time"+suffix] = cost
        info["refined_relative_action_label_gap"+suffix] = cost / measured["fm_time"+suffix] - 1.
        info["quadrature_check"+suffix] = path_action(wind, refined, order=12, **GAUGE)/cost - 1.
    prefix = "pooled" if pool16 else "trace"
    save(out / stencil / f"{prefix}_{seed}.npz", **measured,
         **{k: v for k, v in info.items() if k not in GAUGE})
    print(f"{seed} {stencil}: passive {arrival[-1]:.3f}, label {measured['fm_time']:.3f}, "
          f"free action {measured['action_time']:.3f} -> {info['refined_action_time']:.3f}, "
          f"shared {measured['action_time_same_start']:.3f} -> "
          f"{info['refined_action_time_same_start']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pool16", action="store_true",
                        help="also compare against the faster of two independent inlet searches")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--stencils", nargs="+", choices=STENCILS, default=STENCILS)
    parser.add_argument("--stage", choices=("march", "measure", "all"), default="all")
    args = parser.parse_args()
    for seed in args.seeds:
        for stencil in args.stencils:
            if args.stage in ("march", "all"):
                march(args.inputs, args.out, seed, stencil)
            if args.stage in ("measure", "all"):
                measure(args.inputs, args.out, seed, stencil)
                if args.pool16:
                    measure(args.inputs, args.out, seed, stencil, pool16=True)


if __name__ == "__main__":
    main()
