"""Can the Finsler inlet map guide a small *passive* launch budget?

From Algorithm/: python validation3d/regular_screen.py --inputs DATA --fm-dir RUN/adaptive
DATA contains flow_SEED.npz and pt_SEED.npz from FlowSimulation; optional
grid8_SEED.npz caches the 8x8 subface arrival times and enables a separate
retrospective rank-only analysis. RUN/adaptive contains
policy_SEED.npz from regular_benchmark.py (or fm_SEED.npz from finsler_paths.py).

The FM shortlist uses only the inlet label map, not a particle time, path,
or launch. All three lists are nested across budgets. Five cells of inlet
separation is a spatial diversity rule, not evidence of disjoint streamtubes.
Regret = best *passive* time in prefix / sampled reference time - 1.
The refined reference includes all 1/4/8 grids and their local searches;
--pool16 also reports the better of that search and a refined 16x challenger.
No sampled reference is a proven continuous minimum.

Outputs: screening.csv (per-field prefix results, regrets as fractions),
screening_launches.csv (ordered starts and passive arrivals), screening.json
(summary), screening_dense.csv (only with the full grid8 caches).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import qmc


FACTOR = 8
SEPARATION = 5
BUDGETS = (1, 4, 16, 64)
SOBOL_SEED = 20261214
SCRAMBLES = 256
METHODS = ("fm", "sobol", "vx")


def midpoint_scores(inlet):
    """Bilinear scores on the exact factor-8 lattice, arrays in (z,y) order."""
    a = np.asarray(inlet, float)
    if a.ndim != 2 or min(a.shape) < 2 or not np.isfinite(a).all():
        raise ValueError("Need finite nodal values on a 2-D inlet")
    for axis in (0, 1):
        i = np.arange((a.shape[axis] - 1) * FACTOR)
        frac = ((i % FACTOR + .5) / FACTOR).reshape((-1, 1) if axis == 0 else (1, -1))
        lo = a.take(i // FACTOR, axis=axis)
        a = lo + frac * (a.take(i // FACTOR + 1, axis=axis) - lo)
    return a


def separated(scores, radius, count=BUDGETS[-1]):
    """Repeatedly take the lowest remaining score; ties in z-major, then y order."""
    a = np.array(scores, dtype=float, copy=True)
    if (a.ndim != 2 or not a.size or not np.isfinite(a).all()
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError("Need finite 2-D scores and a positive exclusion radius")
    width = int(np.ceil(radius))
    result = np.empty((count, 2), dtype=int)
    for i in range(count):
        z, y = np.unravel_index(a.argmin(), a.shape)
        if not np.isfinite(a[z, y]):
            raise ValueError("Inlet too small for requested separated launches")
        result[i] = z, y
        zl, zh = max(0, z-width), min(a.shape[0], z+width+1)
        yl, yh = max(0, y-width), min(a.shape[1], y+width+1)
        dz, dy = np.ogrid[zl-z:zh-z, yl-y:yh-y]
        block = a[zl:zh, yl:yh]
        block[dz**2 + dy**2 < radius**2] = np.inf
    return result


def sobol_indices(shape, n=SCRAMBLES):
    """Primary design and extra scrambles, snapped to subface centers (z,y)."""
    if any(size % 8 for size in shape):
        raise ValueError("Need dimensions divisible by 8 for the dyadic design")
    points = [qmc.Sobol(d=2, scramble=True, seed=SOBOL_SEED+i).random_base2(m=6)
              for i in range(n)]
    return np.floor(np.asarray(points) * shape).astype(int)


def positions(indices, spacing):
    """Factor-8 (z,y) indices to physical (x,y,z) launches at x=0."""
    yz = (indices[:, ::-1] + .5) * (np.asarray(spacing)[1:] / FACTOR)
    return np.column_stack([np.zeros(len(yz)), yz])


def winner_rank(scores, start, spacing):
    """One-based rank before suppression, including deterministic tie handling."""
    start = np.asarray(start, float)
    idx = np.rint(start[:0:-1] * FACTOR / np.asarray(spacing)[:0:-1] - .5).astype(int)
    np.testing.assert_allclose(start, positions(idx[None, :], spacing)[0], rtol=0, atol=1e-10)
    flat = np.ravel_multi_index(idx, scores.shape)
    value = scores.flat[flat]
    rank = 1 + np.count_nonzero(scores < value) + np.count_nonzero(scores.ravel()[:flat] == value)
    return int(rank), tuple(idx)


def load_seed(path, seed, keys=None):
    with np.load(path, allow_pickle=False) as f:
        if int(f["seed"]) != seed:
            raise ValueError(f"Seed mismatch: {path.name}")
        return {k: f[k] for k in (f.files if keys is None else keys)}


def load_inlet(fm_dir, seed, source, spacing):
    path = fm_dir / f"policy_{seed}.npz"
    if not path.exists():
        path = fm_dir / f"fm_{seed}.npz"
        if not path.exists():
            raise FileNotFoundError(f"No policy_{seed}.npz or fm_{seed}.npz in {fm_dir}")
    timing = {}
    with np.load(path, allow_pickle=False) as fm:
        if int(fm["seed"]) != seed:
            raise ValueError("FM seed mismatch")
        if "flow_sha256" in fm:
            h = hashlib.sha256()
            with source.open("rb") as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    h.update(chunk)
            if str(fm["flow_sha256"]) != h.hexdigest():
                raise ValueError("FM policy was not computed on this flow file")
        if "spacing" in fm:
            np.testing.assert_allclose(fm["spacing"], spacing, rtol=0., atol=0.)
        if "wall_seconds" in fm:
            timing["march_wall_s"] = float(fm["wall_seconds"])
        inlet = fm["T_inlet"] if "T_inlet" in fm else fm["T"][..., 0].copy()
    return inlet, timing


def replay(case, xyz):
    from simulation.flow3d import track_particles
    tracks = track_particles(case, xyz)
    t = tracks["travel_time"]
    if np.any(tracks["status"] != 0) or not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError("Not all benchmark launches arrived; no failures may be dropped")
    return t


def dense_diagnostics(seed, grid, scores, vx, refs):
    """Retrospective only: retain contiguous high-ranking patches, no suppression.

    Select 1%, 5%, and 10% of launches before reading their arrival times.
    For the benchmark size all cutoffs also select exactly whole inlet faces
    in the vx control. Recall counts how many of the fastest 1% are retained.
    """
    order = {
        "fm": np.argsort(scores, axis=None, kind="stable"),
        "vx": np.argsort(np.repeat(np.repeat(-vx, FACTOR, axis=0), FACTOR, axis=1),
                         axis=None, kind="stable"),
    }
    fastest = np.argsort(grid, axis=None, kind="stable")[:max(1, grid.size//100)]
    rows = []
    for percent in (1, 5, 10):
        n = max(1, grid.size*percent//100)
        row = dict(seed=seed, percent=percent, count=n)
        for name, ids in order.items():
            mask = np.zeros(grid.size, bool)
            mask[ids[:n]] = True
            row[name+"_includes_winner"] = int(mask[fastest[0]])
            row[name+"_fastest_1pct_recall"] = float(mask[fastest].mean())
            value = float(grid.ravel()[ids[:n]].min())
            row[name+"_time"] = value
            for key, reference in refs.items():
                row[name+"_regret_"+key] = value/reference-1
        rows.append(row)
    return rows


def evaluate(inputs, fm_dir, seed, pool16=False):
    source = inputs / f"flow_{seed}.npz"
    keys = ("spacing", "x_faces", "y_faces", "z_faces", "vx", "vy", "vz")
    case = load_seed(source, seed, keys)
    spacing = case["spacing"]
    for a, h in zip("xyz", spacing):
        faces = case[a + "_faces"]
        np.testing.assert_allclose(faces, np.arange(len(faces))*h, rtol=1e-12, atol=1e-12)
    inlet, timing = load_inlet(fm_dir, seed, source, spacing)
    vx = case["vx"][..., 0]
    if inlet.shape != tuple(np.array(vx.shape) + 1):
        raise ValueError("FM and hydraulic inlet shapes differ")

    # Build all shortlists before reading the passive benchmark. Only the
    # first Sobol scramble is the primary control; the rest quantify variability.
    t0 = time.perf_counter()
    scores = midpoint_scores(inlet)
    fm = separated(scores, FACTOR * SEPARATION)
    timing["fm_select64_wall_s"] = time.perf_counter() - t0
    designs = sobol_indices(scores.shape)
    # Each vx belongs to a whole face. Select the lower of the central pair
    # of subface centers on each axis (offset 3.5/8), not a corner.
    speed = separated(-vx, SEPARATION) * FACTOR + (FACTOR-1)//2
    indices = dict(fm=fm, sobol=designs[0], vx=speed)
    arrivals = {}
    for method, ids in indices.items():
        xyz = positions(ids, spacing)
        t0 = time.perf_counter()
        arrivals[method] = replay(case, xyz)
        timing[method+"_track64_wall_s"] = time.perf_counter() - t0

    pt = load_seed(inputs / f"pt_{seed}.npz", seed)
    matches = np.flatnonzero(pt["grid_factors"] == FACTOR)
    if len(matches) != 1:
        raise ValueError("Need exactly one factor-8 passive reference")
    k = matches[0]
    if pt["grid_counts"][k] != scores.size:
        raise ValueError("Factor-8 grid size mismatch")
    start, refined = pt["grid_winners_xyz"][k], pt["fastest_path_xyz"][0]
    ref, best = float(pt["grid_times"][k]), float(pt["fastest_path_time"][-1])
    if not 0 < best <= ref*(1+5e-9):
        raise ValueError("Inconsistent passive references")
    rank, win_idx = winner_rank(scores, start, spacing)
    refs = dict(grid=ref, refined=best)
    ref_starts, ref_times = [start, refined], [ref, best]
    if pool16:
        challenge = load_seed(inputs / f"challenge16_{seed}.npz", seed)
        np.testing.assert_array_equal(challenge["grid_factors"], [16])
        np.testing.assert_array_equal(challenge["grid_counts"], [scores.size*4])
        ref_starts.append(challenge["fastest_path_xyz"][0])
        ref_times.append(float(challenge["fastest_path_time"][-1]))
        refs["pooled"] = min(best, ref_times[-1])
    check = replay(case, np.vstack(ref_starts))
    np.testing.assert_allclose(check, ref_times, rtol=5e-9, atol=0.)
    max_error = float(np.max(np.abs(check/ref_times - 1)))

    cache = inputs / f"grid8_{seed}.npz"
    dense_rows = []
    if cache.exists():
        g = load_seed(cache, seed, ("y", "z", "travel_time", "status"))
        for axis, n, h in zip("zy", scores.shape, spacing[:0:-1]):
            np.testing.assert_allclose(g[axis], (np.arange(n)+.5)*(h/FACTOR),
                                       rtol=1e-12, atol=1e-12)
        grid = g["travel_time"]
        if (grid.shape != scores.shape or g["status"].shape != scores.shape
                or np.any(g["status"] != 0) or not np.isfinite(grid).all()
                or np.unravel_index(grid.argmin(), grid.shape) != win_idx):
            raise ValueError("Invalid factor-8 grid or inconsistent winner")
        np.testing.assert_allclose(grid.min(), ref, rtol=5e-9, atol=0.)
        for name, ids in indices.items():
            cached = grid[tuple(ids.T)]
            np.testing.assert_allclose(arrivals[name], cached, rtol=5e-9, atol=0.)
            max_error = max(max_error, float(np.max(np.abs(arrivals[name]/cached - 1))))
            arrivals[name] = cached  # exact ties when two designs share a launch
        controls = grid[designs[..., 0], designs[..., 1]]
        dense_rows = dense_diagnostics(seed, grid, scores, vx, refs)
    else:
        controls = replay(case, positions(designs.reshape(-1, 2), spacing)).reshape(designs.shape[:2])
        np.testing.assert_allclose(controls[0], arrivals["sobol"], rtol=5e-9, atol=0.)
    if min(controls.min(), *(t.min() for t in arrivals.values())) < ref*(1-5e-9):
        raise ValueError("A factor-8 launch beat the reported factor-8 minimum")

    launches, rows = [], []
    for method, ids in indices.items():
        for i, ((z, y), xyz, t) in enumerate(zip(ids, positions(ids, spacing), arrivals[method])):
            launches.append(dict(seed=seed, method=method, order=i+1, iy8=y, iz8=z,
                                 y=xyz[1], z=xyz[2], fm_score=scores[z, y], passive_time=t))
    for b in BUDGETS:
        row = dict(seed=seed, budget=b, **{k+"_time": v for k, v in refs.items()},
                   grid_winner_fm_rank=rank, grid_size=scores.size,
                   max_replay_relative_error=max_error, **timing)
        for name, t in arrivals.items():
            value = float(t[:b].min())
            row[name+"_time"] = value
            for key, reference in refs.items():
                row[name+"_regret_"+key] = value/reference - 1
        baseline = controls[:, :b].min(axis=1)
        row["sobol_median_regret_grid"] = float(np.median(baseline)/ref - 1)
        row["sobol_win_fraction"] = float(np.mean(row["fm_time"] < baseline))
        rows.append(row)
    return rows, launches, dense_rows


def summarize(rows, dense_rows=()):
    per_seed = [r for r in rows if r["budget"] == 1]
    refs = ["grid", "refined"]
    if "pooled_time" in per_seed[0]:
        refs.append("pooled")
    summary = dict(factor=FACTOR, separation_cells=SEPARATION, sobol_seed=SOBOL_SEED,
                   scrambles=SCRAMBLES, budgets={}, seeds=[r["seed"] for r in per_seed],
                   regret="best passive time at this budget / sampled reference time - 1",
                   sobol_win_fraction="fraction of Sobol scrambles strictly beaten by FM",
                   timing="Wall seconds. Selection excludes the FM march. Tracking is one batch of 64 per method.")
    for b in BUDGETS:
        fields = [r for r in rows if r["budget"] == b]
        stats = {}
        for method in METHODS:
            for reference in refs:
                key = method+"_regret_"+reference
                x = np.array([r[key] for r in fields])
                stats[key] = dict(median=float(np.median(x)), minimum=float(x.min()),
                                  maximum=float(x.max()), within_5pct=int(np.sum(x <= .05)))
        for name in ("sobol", "vx"):
            stats["fm_beats_"+name] = sum(r["fm_time"] < r[name+"_time"] for r in fields)
        stats["median_sobol_median_regret_grid"] = float(
            np.median([r["sobol_median_regret_grid"] for r in fields]))
        stats["mean_fraction_scrambles_beaten_by_fm"] = float(
            np.mean([r["sobol_win_fraction"] for r in fields]))
        summary["budgets"][b] = stats
    summary["median_grid_winner_fm_rank_fraction"] = float(
        np.median([r["grid_winner_fm_rank"]/r["grid_size"] for r in per_seed]))
    summary["max_replay_relative_error"] = max(r["max_replay_relative_error"] for r in per_seed)
    summary["median_wall_s"] = {k: float(np.median([r[k] for r in per_seed]))
                                for k in per_seed[0] if k.endswith("_wall_s")}
    if dense_rows:
        summary["retrospective_no_separation"] = {}
        for pct in (1, 5, 10):
            fields = [r for r in dense_rows if r["percent"] == pct]
            stats = dict(n_fields=len(fields))
            for name in ("fm", "vx"):
                key = name + "_includes_winner"
                stats[key] = sum(r[key] for r in fields)
                for suffix in ("fastest_1pct_recall", *("regret_"+k for k in refs)):
                    key = name+"_"+suffix
                    stats["median_"+key] = float(np.median([r[key] for r in fields]))
            summary["retrospective_no_separation"][pct] = stats
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--fm-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Defaults to --fm-dir")
    parser.add_argument("--pool16", action="store_true",
                        help="Also report regret against pooled refined factor-8/16 searches")
    parser.add_argument("--seeds", type=int, nargs="+", default=range(133, 143))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique field seeds")
    cached = [(args.inputs / f"grid8_{s}.npz").exists() for s in args.seeds]
    if any(cached) and not all(cached):
        parser.error("Provide grid8 caches for all seeds or none to avoid a partial comparison")
    out = args.out or args.fm_dir
    if not any(cached) and (out / "screening_dense.csv").exists():
        parser.error("No grid8 caches: choose a fresh --out directory to avoid stale dense results")
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, os.environ.get("FLOWSIM_PATH", str(repo.parent / "FlowSimulation")))
    import simulation.flow3d  # exclude import time from the first batch
    rows, launches, dense_rows = [], [], []
    for seed in args.seeds:
        summary, records, diagnostics = evaluate(args.inputs, args.fm_dir, seed, args.pool16)
        rows.extend(summary)
        launches.extend(records)
        dense_rows.extend(diagnostics)
        print(f"{seed}: FM-guided 64-launch regret {summary[-1]['fm_regret_grid']:.2%}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {"screening.csv": rows, "screening_launches.csv": launches}
    if dense_rows:
        outputs["screening_dense.csv"] = dense_rows
    for filename, records in outputs.items():
        with (out / filename).open("w", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    report = summarize(rows, dense_rows)
    (out / "screening.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
