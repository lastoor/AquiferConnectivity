"""FM-only inlet search, kept separate from both the primary march and particles.

The search stage reads only hydraulic fields and saved adaptive FM policies.
The report stage compares selected routes with an existing pooled particle
reference. Default: search, finer-knot stability check, report, in this order.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import numpy as np

from fmm_core import trace_to_outlet
from fmm_core.action_3d import path_action_bounds, refine_to_outlet
if __package__:
    from .regular_action_audit import midpoint_check
    from .regular_benchmark import GAUGE, SEEDS, digest, load_flow, save, validate_policy
    from .regular_screen import separated
else:
    from regular_action_audit import midpoint_check
    from regular_benchmark import GAUGE, SEEDS, digest, load_flow, save, validate_policy
    from regular_screen import separated


COUNT = 8
SEPARATION = 5  # unit grid, Euclidean distance in the inlet plane


def search(inputs, run, seed):
    """No particle data, including locations, enter any of these choices."""
    flow = inputs/f"flow_{seed}.npz"
    policy = run/"adaptive"/f"policy_{seed}.npz"
    field_hash = digest(flow)
    wind = load_flow(flow, seed)
    with np.load(policy, allow_pickle=False) as f:
        validate_policy(f, seed, "adaptive", field_hash)
        inlet, P = f["T"][..., 0], f["P"]
    cpu, wall = time.process_time(), time.perf_counter()
    indices = separated(inlet, SEPARATION, COUNT)
    starts = np.column_stack((np.zeros(COUNT), indices[:, ::-1]))
    arrays = dict(seed=seed, flow_sha256=field_hash, policy_sha256=digest(policy),
                  separation=SEPARATION, start_xyz=starts, label=inlet[tuple(indices.T)],
                  **GAUGE)
    records = []
    for rank, xyz in enumerate(starts, start=1):
        raw = trace_to_outlet(P, xyz)
        result = refine_to_outlet(wind, raw, **GAUGE)
        p = result.pop("path_xyz")
        np.testing.assert_array_equal(p[0], xyz)
        np.testing.assert_equal(p[-1, 0], 100.)
        cost = result["action_time"]
        lo, hi = path_action_bounds(wind, p, **GAUGE)
        replay = midpoint_check(wind, p)
        if not (0. < lo <= cost <= hi and (hi-lo)/cost < 1.e-6
                and abs(replay/cost-1.) < 1.e-6):
            raise AssertionError(f"Cost check failed for {seed}, start {rank}")
        records.append(dict(**result, lower=lo, upper=hi, midpoint=replay))
        arrays[f"raw_xyz_{rank}"] = raw
        arrays[f"refined_xyz_{rank}"] = p
    for key in records[0]:
        arrays[key] = np.asarray([r[key] for r in records])
    winner = int(np.argmin(arrays["action_time"]))
    arrays.update(winner_rank=winner+1, cpu_seconds=time.process_time()-cpu,
                  wall_seconds=time.perf_counter()-wall)
    save(run/"multistart"/f"candidates_{seed}.npz", **arrays)
    print(f"seed {seed}: {arrays['action_time'][0]:.5f} -> "
          f"{arrays['action_time'][winner]:.5f} (rank {winner+1} of {COUNT}; "
          f"{arrays['cpu_seconds']:.2f} CPU s)", flush=True)


def stability(inputs, run, seed):
    """Reoptimize the same raw traces on a finer knot grid, without particles."""
    source = inputs/f"flow_{seed}.npz"
    wind = load_flow(source, seed)
    path = run/"multistart"/f"candidates_{seed}.npz"
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    np.testing.assert_equal(data["flow_sha256"], digest(source))
    np.testing.assert_equal(data["seed"], seed)
    costs, statuses = [], []
    for rank in range(1, COUNT+1):
        result = refine_to_outlet(wind, data[f"raw_xyz_{rank}"], step=.0625, **GAUGE)
        np.testing.assert_array_equal(result["path_xyz"][0], data["start_xyz"][rank-1])
        costs.append(result["action_time"])
        statuses.append(result["status"])
    winner = int(np.argmin(costs)) + 1
    save(run/"multistart"/f"halfstep_{seed}.npz", seed=seed, step=.0625,
         candidates_sha256=digest(path), action_time=costs, status=statuses, winner_rank=winner)
    print(f"seed {seed}: rank {data['winner_rank']} -> {winner}; "
          f"minimum {min(data['action_time']):.6f} -> {min(costs):.6f}", flush=True)


def report(run, seeds):
    if __package__:
        from .ensemble_figures import path_metrics
    else:
        from ensemble_figures import path_metrics

    rows, winners, sensitivity = [], [], []
    for seed in seeds:
        d = run/"multistart"
        with np.load(d/f"candidates_{seed}.npz", allow_pickle=False) as f:
            c = dict(f)
        with np.load(run/"adaptive"/f"pooled_{seed}.npz", allow_pickle=False) as f:
            reference = dict(f)
        for key in ("seed", "policy_sha256", "flow_sha256", *GAUGE):
            np.testing.assert_equal(c[key], reference[key])
        np.testing.assert_equal(c["seed"], seed)
        np.testing.assert_equal(c["separation"], SEPARATION)
        labels = reference["T_inlet"]
        indices = separated(labels, SEPARATION, COUNT)
        np.testing.assert_array_equal(c["start_xyz"][:, 1:], indices[:, ::-1])
        np.testing.assert_array_equal(c["label"], labels[tuple(indices.T)])
        np.testing.assert_allclose(c["refined_xyz_1"], reference["refined_path_xyz"],
                                   rtol=0., atol=1.e-8)
        np.testing.assert_allclose(c["action_time"][0], reference["refined_action_time"],
                                   rtol=1.e-10, atol=0.)
        best = int(c["winner_rank"])
        np.testing.assert_equal(best, int(np.argmin(c["action_time"]))+1)
        halfstep = d/f"halfstep_{seed}.npz"
        if halfstep.exists():
            with np.load(halfstep, allow_pickle=False) as f:
                np.testing.assert_equal(f["candidates_sha256"], digest(d/f"candidates_{seed}.npz"))
                for j in range(COUNT):
                    sensitivity.append(dict(seed=seed, rank=j+1, selected=j+1 == best,
                                            halfstep_selected=j+1 == int(f["winner_rank"]),
                                            action=c["action_time"][j],
                                            halfstep_action=f["action_time"][j],
                                            halfstep_status=f["status"][j]))
        for j in range(COUNT):
            cost = float(c["action_time"][j])
            row = dict(seed=seed, rank=j+1, selected=j+1 == best,
                       y=float(c["start_xyz"][j, 1]), z=float(c["start_xyz"][j, 2]),
                       label=float(c["label"][j]), action=cost,
                       raw_action=float(c["raw_action_time"][j]),
                       lower=float(c["lower"][j]), upper=float(c["upper"][j]),
                       midpoint=float(c["midpoint"][j]),
                       initialization=str(c["initialization"][j]),
                       status=str(c["status"][j]), iterations=int(c["iterations"][j]))
            rows.append(row)
            if row["selected"]:
                winners.append(dict(
                    **row, gain_pct=100.*(1.-cost/c["action_time"][0]),
                    first_refined_action=float(c["action_time"][0]),
                    shared_refined_action=float(reference["refined_action_time_same_start"]),
                    particle_time=float(reference["particle_t"][-1]),
                    particle_action=float(reference["particle_action"]),
                    cpu_seconds=float(c["cpu_seconds"]), wall_seconds=float(c["wall_seconds"]),
                    **path_metrics(reference["particle_xyz"], c[f"refined_xyz_{best}"])))
    outputs = [("all_starts", rows), ("best_routes", winners)]
    if sensitivity:
        if len(sensitivity) != len(rows):
            raise ValueError("Incomplete half-step control; run --stage stability for all seeds")
        outputs.append(("halfstep", sensitivity))
    for name, data in outputs:
        with (run/"multistart"/f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    gains = np.asarray([w["gain_pct"] for w in winners])
    print(f"{np.count_nonzero(gains>0.)}/{len(winners)} improved over the refined "
          f"FM-label winner, median reduction {np.median(gains):.3f}%, max {max(gains):.3f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="regular_benchmark output root")
    parser.add_argument("--stage", choices=("search", "stability", "report", "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.stage in ("search", "all"):
        for seed in args.seeds:
            search(args.inputs, args.out, seed)
    if args.stage in ("stability", "all"):
        for seed in args.seeds:
            stability(args.inputs, args.out, seed)
    if args.stage in ("report", "all"):
        report(args.out, args.seeds)


if __name__ == "__main__":
    main()
