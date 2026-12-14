"""Reproduce conic slab comparisons using a pinned AquiferConnectivity checkout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import numba
import numpy as np

from aligned import point_time, solve_aligned
from reference import (PROFILES, bounds, coefficients, exact_volume, grid,
                       hinge_center, integrals, manufactured, payoff)

# Both pinned files have the same conic solver and helpers. The regular
# Cartesian solver elsewhere in the module differs.
PINNED = {'2ce6d1cb6d255493c5553dfe2a5ac5e6a0025452d7acd3f4c9623ba167a71cf8',
          '6d6b75a52eee0b9b484b58c8e8b096f87755cf6e4d2af2dc0ab6ebeaf75c0780'}


def load_solver(algorithm):
    p = Path(algorithm).resolve()
    if p.is_dir():
        p = p/'src'/'fmm_core'/'fm_3d.py'
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha not in PINNED:
        raise ValueError(f"Expected a pinned fm_3d.py, SHA-256 found: {sha}")
    spec = importlib.util.spec_from_file_location("fm3d_production", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, sha


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sampled(fm, g, w, a, h, Q, boundary='periodic'):
    J = w.shape[-1]-1
    shape = g.shape+(J+1,)
    W = np.zeros(shape+(3,))
    W[..., 0] = w
    start = perf_counter()
    T = fm.solve_conic_slab_3d(W, spacing=(1/J, h, h), self_speed=a,
                                n_controls=Q, boundary=boundary, terminal=g)
    return T, perf_counter()-start


def exact_action(g, w, a, h, boundary='periodic'):
    J = w.shape[-1]
    start = perf_counter()
    result = solve_aligned(g, w, a, dx=1/J, h=h, boundary=boundary)
    return result.values, perf_counter()-start, result.cells


def details(name, J, n):
    y, z = grid(n)
    left = np.arange(J+1)/J
    mid = (np.arange(J)+.5)/J
    if name == 'transverse':
        w, a, truth = manufactured(left, y[..., None], z[..., None])
        wmid, amid, _ = manufactured(mid, y[..., None], z[..., None])
        g = truth[..., -1].copy()
    else:
        truth = exact_volume(name, J, n)
        g = payoff(y, z)
        w, a = coefficients(name, left)
        wmid, amid = coefficients(name, mid)
    return g, truth, w, a, wmid, amid


def row(name, method, J, n, Q, truth, T, seconds, cells, frozen=None):
    assert np.isfinite(T).all()
    err = abs(T-truth)
    scale = abs(truth).max()
    if method == 'sphere' or name == 'transverse':
        budget_time, budget_round, bound = '', '', ''
    else:
        budget_time, budget_round = bounds(name, J, n, midpoint=method == 'tri_mid')
        bound = budget_time + budget_round
        assert err.max() <= bound+1e-12
    d = dict(case=name, method=method, J=J, n=n, nodes_updated=J*n*n,
             h=2/n, tau=1/J, Q=Q if method == 'sphere' else '',
             sampled_trials=J*n*n*Q if method == 'sphere' else '',
             visited_cells=cells, solve_s=seconds,
             max_abs=err.max(), max_abs_inlet=err[..., 0].max(),
             rel_max=err.max()/scale, rel_L2=np.sqrt(np.sum(err**2)/np.sum(truth**2)),
             time_budget=budget_time, rounding_budget=budget_round, abs_bound=bound,
             versus_frozen='' if frozen is None else abs(T-frozen).max(),
             frozen_vs_exact='' if frozen is None else abs(frozen-truth).max())
    print(f"{name:12s} {method:9s} J={J:3d} n={n:4d} "
          f"E∞={err.max():.6g}, {100*err.max()/scale:5.2f}%, {seconds:.3f}s", flush=True)
    return d


def paired(fm, levels):
    rows = []
    for name in PROFILES + ('transverse',):
        for J in levels:
            n, Q = 4*J, 4*J+6
            g, truth, w, a, wm, am = details(name, J, n)
            for method in ('sphere', 'tri_left', 'tri_mid'):
                if method == 'sphere':
                    T, sec = sampled(fm, g, w, a, 2/n, Q)
                    cells = ''
                elif method == 'tri_left':
                    T, sec, cells = exact_action(g, w[..., :-1], a[..., :-1], 2/n)
                else:
                    T, sec, cells = exact_action(g, wm, am, 2/n)
                rows.append(row(name, method, J, n, Q, truth, T, sec, cells))
    return rows


def control_sweep(fm, quick):
    """Exact sampled-control oracle at the central active branch."""
    J, h = 8, 1/8
    y, z = np.meshgrid(np.arange(-3*J, J+1)/J, np.arange(-J, J+1)/J)
    g = np.maximum(0., 2+y)
    q = 1+np.arange(J)/J
    w, a = coefficients('hinge', np.arange(J+1)/J)
    phi = 2.+np.mean(np.sqrt(2.)*q - np.hypot(q, 1))
    rows = []
    for Q in (6, 24, 96) if quick else (6, 12, 24, 48, 96, 192, 384, 768, 1536, 3072):
        T, sec = sampled(fm, g, w, a, h, Q, 'reject')
        u = fm._unit_controls(Q)
        u = u[1+np.sqrt(2.)*u[:, 0] > 0]
        exact_sampled = 2 + np.mean(np.min((q[:, None]+u[:, 1])/(np.sqrt(2.)+u[:, 0]), axis=1))
        result = T[J, 3*J, 0]
        assert abs(result-exact_sampled) < 3e-13 and result+1e-13 >= phi
        rows.append(dict(J=J, nz=g.shape[0], ny=g.shape[1], Q=Q, fast_controls=len(u),
                         trials=J*g.size*Q, solve_s=sec, value=result, exact=hinge_center(),
                         frozen=phi, direct_sampled=exact_sampled,
                         control_abs=abs(result-phi), total_abs=abs(result-hinge_center())))
    return rows


def layer_sweep(quick):
    """Central affine branch: spatial interpolation and action error vanish."""
    rows = []
    for J in ((4, 8, 16) if quick else (4, 8, 16, 32, 64, 128)):
        # The optimal action has zero z component; two finite adjacent z
        # steps on either side suffice and keep this one-axis audit small.
        y, z = np.meshgrid(np.arange(-3*J, J+1)/J, np.arange(-2, 3)/J)
        g = np.maximum(0., 2+y)
        for mode in ('left', 'midpoint'):
            x = (np.arange(J)+.5*(mode == 'midpoint'))/J
            w, a = coefficients('hinge', x)
            T, sec, cells = exact_action(g, w, a, 1/J, 'box')
            q = 1+x
            formula = 2.+np.mean(np.sqrt(2.)*q-np.hypot(q, 1))
            result = T[2, 3*J, 0]
            assert abs(result-formula) < 1e-12
            rows.append(dict(J=J, h=1/J, mode=mode, nz=g.shape[0], ny=g.shape[1],
                             visited_cells=cells, solve_s=sec, value=result,
                             exact=hinge_center(), frozen=formula,
                             layer_abs=abs(result-hinge_center()), solve_defect=abs(result-formula)))
    return rows


def spatial_sweep(quick):
    """Only the transverse grid varies: shared continuum-in-space frozen reference."""
    J = 16
    name = 'strong'
    rows = []
    for n in ((16, 32) if quick else (16, 32, 64, 128, 256)):
        g, truth, _, _, wm, am = details(name, J, n)
        frozen = exact_volume(name, J, n, freeze='midpoint')
        T, sec, cells = exact_action(g, wm, am, 2/n)
        rows.append(row(name, 'tri_mid', J, n, 0, truth, T, sec, cells, frozen))
    return rows


def points():
    A, S, _ = integrals('strong', 0.)
    rows = []
    for factor in (0., .5, .99, 1.-1e-8, 1., 1.+1e-8, 1.1):
        r = factor*S
        T = float(point_time(r, A, S, 1.))
        closed = float(point_time(r, A, S, 1., relaxed=True))
        crit = float(point_time(r, .75, S, 0.))
        assert np.isfinite(T) == (factor < 1)
        assert np.isfinite(closed) == (factor <= 1)
        rows.append(dict(distance_fraction=factor, distance=r, strong_strict=T,
                         strong_relaxed=closed, critical=crit))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', type=Path, required=True,
                        help='AquiferConnectivity Algorithm directory or pinned fm_3d.py')
    parser.add_argument('--out', type=Path, default=Path(__file__).parent/'results')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    fm, sha = load_solver(args.algorithm)
    if args.quick and args.out == Path(__file__).parent/'results':
        args.out = args.out.parent/'quick'
    args.out.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    for name in ('strong', 'transverse'):
        g, _, w, a, wm, am = details(name, 2, 8)
        exact_action(g, wm, am, .25)
        sampled(fm, g, w, a, .25, 8)
    warmup = perf_counter()-start
    print(f'Warmup {warmup:.2f} s', flush=True)
    write_csv(args.out/'point.csv', points())
    write_csv(args.out/'layers.csv', layer_sweep(args.quick))
    write_csv(args.out/'paired.csv', paired(fm, (4, 8) if args.quick else (4, 8, 16, 32)))
    write_csv(args.out/'controls.csv', control_sweep(fm, args.quick))
    write_csv(args.out/'spatial.csv', spatial_sweep(args.quick))
    report = dict(python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                  solver_sha256=sha, warmup_s=warmup, elapsed_s=perf_counter()-start, quick=args.quick)
    (args.out/'run.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
