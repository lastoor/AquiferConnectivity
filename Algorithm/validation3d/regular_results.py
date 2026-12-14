"""Per-field comparisons, using recorded polylines rather than their projections."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .ensemble_figures import check_path, path_metrics, STEP
    from .regular_benchmark import GAUGE, SEEDS, STENCILS
else:
    from ensemble_figures import check_path, path_metrics, STEP
    from regular_benchmark import GAUGE, SEEDS, STENCILS


def compare_record(data, seed, stencil, pooled):
    """Return four rows: free/shared inlet, raw/refined curve."""
    if (int(data["seed"]) != seed or str(data["stencil"]) != stencil
            or pooled != ("challenge_time" in data)
            or any(float(data[k]) != v for k, v in GAUGE.items())):
        raise ValueError("Mismatched trace configuration")
    particle = check_path(data["particle_xyz"])
    t = float(data["particle_t"][-1])
    if pooled:
        np.testing.assert_allclose(t, min(data["primary_time"], data["challenge_time"]))
    np.testing.assert_allclose(data["fm_time"], data["T_inlet"].min())
    stats = json.loads(str(data["stats"]))
    rows = []
    for inlet, suffix in (("free", ""), ("shared", "_same_start")):
        raw = check_path(data["path_xyz"+suffix])
        if suffix:
            np.testing.assert_array_equal(raw[0], particle[0])
        else:
            iz, iy = np.unravel_index(data["T_inlet"].argmin(), data["T_inlet"].shape)
            np.testing.assert_array_equal(raw[0], [0., iy, iz])
        label = float(data["fm_time"+suffix])
        raw_action = float(data["action_time"+suffix])
        particle_action = float(data["particle_action"])
        for kind, prefix in (("raw", ""), ("refined", "refined_")):
            f = check_path(data[prefix+"path_xyz"+suffix])
            np.testing.assert_array_equal(f[0], raw[0])
            a = float(data[prefix+"action_time"+suffix])
            if not (np.isfinite([t, a, label, particle_action, raw_action]).all()
                    and min(t, a, label, particle_action) > 0 and a <= raw_action * (1.+1.e-12)):
                raise ValueError("Invalid cost")
            row = dict(seed=seed, stencil=stencil, inlet=inlet, trace=kind,
                       winner_search=str(data["winner_search"]),
                       launched=int(data["n_launched"]), arrived=int(data["n_arrived"]),
                       particle_time=t, particle_action=particle_action, fm_label=label, action=a,
                       gap_pct=100.*(a/label-1.), abs_gap_pct=100.*abs(a/label-1.),
                       reduction_pct=100.*(1.-a/raw_action),
                       delta_same_gauge_pct=100.*(a/particle_action-1.),
                       **path_metrics(particle, f))
            for name, path in (("particle", particle), ("fm", f)):
                for side, pos in (("in", 0), ("out", -1)):
                    for j, axis in enumerate("yz", 1):
                        row[f"{name}_{side}_{axis}"] = float(path[pos, j])
            row.update(radius=int(data["radius"]), max_faces=int(data["face_count"]),
                       mean_faces=float(stats.get("mean_faces", data["face_count"])),
                       fallback_nodes=int(stats.get("fallback_nodes", 0)),
                       march_cpu_s=float(data["cpu_seconds"]), march_wall_s=float(data["wall_seconds"]),
                       refine_wall_s=float(data["refine_seconds"+suffix]) if prefix else 0.,
                       refine_status=str(data["refine_status"+suffix]) if prefix else "",
                       initialization=str(data["refine_initialization"+suffix]) if prefix else "raw",
                       quadrature_delta=float(data["refine_"+("" if prefix else "raw_")+
                                                   "quadrature_delta"+suffix]))
            rows.append(row)
    return rows


def load_results(base, pooled):
    """Pair each old and new solve on the very same saved fields and particles."""
    paths, rows = {}, []
    prefix = "pooled" if pooled else "trace"
    for seed in SEEDS:
        for stencil in STENCILS:
            with np.load(base / stencil / f"{prefix}_{seed}.npz", allow_pickle=False) as file:
                data = dict(file)
            paths[seed, stencil] = data
            rows.extend(compare_record(data, seed, stencil, pooled))
        u, a = (paths[seed, stencil] for stencil in STENCILS)
        for k in ("flow_sha256", "particle_sha256", "particle_xyz", "particle_t", "particle_action"):
            np.testing.assert_array_equal(u[k], a[k])
        if pooled:
            np.testing.assert_array_equal(u["challenge_sha256"], a["challenge_sha256"])
    return paths, rows


def vector(rows, key, inlet="free", stencil="adaptive", trace="raw"):
    subset = {r["seed"]: r[key] for r in rows if (r["inlet"], r["stencil"], r["trace"])
              == (inlet, stencil, trace)}
    return np.array([subset[s] for s in SEEDS])


def write_results(out: Path, paths, rows, pooled):
    out.mkdir(parents=True, exist_ok=True)
    name = "pooled" if pooled else "primary"
    with (out / f"{name}_paths.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "reference": ("Best of 1,4,8 and separate 16, both refined" if pooled else
                      "1,4,8 release factors plus local refinement"),
        "grid_xyz": [100, 80, 80], "seeds": list(SEEDS), "log_K_std": 1.5,
        "correlation_length_cells": 1.8, "porosity": .3, **GAUGE,
        "distance_unit": "cell", "time_unit": "model time",
        "geometry": ("Symmetric Hausdorff on 3D polylines. Resampling error at most "
                     f"{STEP/2:g} cell, not a continuum error estimate. RMS pairs equal "
                     "arclength fractions. Neither assumes monotonic x."),
        "costs": ("Only particle_time is passive travel time. Particle and FM actions "
                  "are integrated in the same trilinear Randers field; gap_pct is "
                  "100*(action/fm_label - 1). Delta_same_gauge_pct is 100*(action/"
                  "particle_action - 1). Refinement leaves the launch and FM label unchanged."),
        "particle_launches": int(vector(rows, "launched").sum()),
        "particle_arrivals": int(vector(rows, "arrived").sum()),
        "march_cpu_speedup_median_paired": float(np.median(
            vector(rows, "march_cpu_s", stencil="uniform")/vector(rows, "march_cpu_s"))),
        "field_statistics": {}, "provenance": {},
    }
    for seed in SEEDS:
        item = paths[seed, "adaptive"]
        hashes = {k: str(v) for k, v in item.items() if k.endswith("sha256") and k != "policy_sha256"}
        for stencil in STENCILS:
            hashes[stencil+"_policy_sha256"] = str(paths[seed, stencil]["policy_sha256"])
        summary["provenance"][str(seed)] = hashes
    for stencil in STENCILS:
        for inlet in ("free", "shared"):
            for trace in ("raw", "refined"):
                stats = {}
                for key, value in rows[0].items():
                    if isinstance(value, str) or key == "seed":
                        continue
                    x = vector(rows, key, inlet, stencil, trace)
                    stats[key] = dict(median=float(np.median(x)), minimum=float(x.min()),
                                      maximum=float(x.max()), mean=float(x.mean()))
                summary["field_statistics"][f"{stencil}_{inlet}_{trace}"] = stats
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary
