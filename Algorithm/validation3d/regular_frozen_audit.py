"""Validate the first frozen-metric step at paired interior and wall nodes.

Use --inputs for flow_{seed}.npz and --out for the benchmark directory
containing {uniform,adaptive}/policy_{seed}.npz. Only the 10x unit-mesh
outlet benchmark is considered. This compares frozen F at the origin to
quadrature along each method's own straight first displacement at the same
sampled nodes. It does not measure full-path error or particle time.
"""
from pathlib import Path
import argparse
import csv
import json

import numpy as np
from scipy.ndimage import map_coordinates

from fmm_core.fm_3d import _cube
if __package__:
    from .regular_benchmark import digest, load_flow, validate_policy
else:
    from regular_benchmark import digest, load_flow, validate_policy


def uniform_jumps(direction):
    """Recover the length of the accepted barycentric offset from its direction.

    Uniform primitive faces match across every seam. In any containing face V,
    beta V = direction, so beta/sum(beta) is the simplex weight and the
    displacement is direction/sum(beta), including vertex and edge winners.
    """
    inv = np.linalg.inv(_cube(4))
    chunks = []
    for start in range(0, len(direction), 256):
        v = direction[start:start+256]
        beta = v @ inv
        valid = (beta >= -1.e-10).all(axis=2)
        if not valid.any(axis=0).all():
            raise ArithmeticError("uniform fan does not cover a winning direction")
        selected = valid.argmax(axis=0)
        scale = beta.sum(axis=2)
        b = scale[selected, np.arange(len(v))]
        if abs(scale-b[None]).max(where=valid, initial=0.) > 5.e-9:
            raise ArithmeticError("inconsistent offset lengths at a fan seam")
        chunks.append(1./b)
    return np.concatenate(chunks)


def cost(v, w):
    speed = np.linalg.norm(w, axis=-1)
    if not np.isfinite(speed).all() or speed.min() <= 0.:
        raise ValueError("nonpositive or invalid sampled speed")
    direction = w/speed[..., None]
    p = (direction*v).sum(axis=-1)
    cross = np.linalg.norm(v-p[..., None]*direction, axis=-1)
    return (np.hypot(5.5*p, 10.*cross)-4.5*p)/speed


def line_cost(pos, end, wind, order):
    """Piecewise Gauss integral; split all chords at every cell face."""
    offset = end-pos
    length = abs(offset)
    hi = np.array(wind.shape[:3][::-1])-1
    if (end.min() < -2.e-10 or np.max(end-hi) > 2.e-10 or
            length.max() > 4.+2.e-10 or np.any(pos != np.rint(pos))):
        raise ValueError("expected in-domain steps of at most four cells per axis")
    # All origins are integer grid points, so grid crossings occur at k/|d_j|.
    knots = np.zeros((len(pos), 14))
    knots[:, 1:] = 1.
    for k in range(1, 5):
        knots[:, 3*k-2:3*k+1] = k/np.maximum(length, float(k))
    knots.sort(axis=1)
    i, j = np.where(np.diff(knots, axis=1) > 0.)
    t, weights = np.polynomial.legendre.leggauss(order)
    a, b = knots[i,j], knots[i,j+1]
    q = a[:, None] + .5*(1.+t[None])*(b-a)[:, None]
    xyz = pos[i, None] + q[..., None]*offset[i, None]
    coords = xyz[..., ::-1].transpose((2, 0, 1))
    w = np.stack([map_coordinates(wind[..., k], coords, order=1, mode='nearest')
                  for k in range(3)], axis=-1)
    values = cost(offset[i, None], w)
    parts = .5*(b-a)*(values@weights)
    return np.bincount(i, weights=parts, minlength=len(pos))


def audit(seed, inputs, out, samples):
    rng = np.random.default_rng(483100+seed)
    path = inputs / f"flow_{seed}.npz"
    wind = load_flow(path, seed)
    checksum = digest(path)
    shape = tuple(np.array(wind.shape[:3])-[0,0,1])
    flat = rng.choice(np.prod(shape), size=samples, replace=False)
    nodes = np.unravel_index(flat, shape)
    x = np.column_stack(nodes)[:, ::-1]
    results = {}
    for method in ('uniform','adaptive'):
        with np.load(out / method / f"policy_{seed}.npz", allow_pickle=False) as blob:
            validate_policy(blob, seed, method, checksum)
            if int(blob["radius"]) != 4:
                raise ValueError("requires the four-cell benchmark radius")
            P = blob["P"][nodes]
            lengths = blob["step_length"][nodes] if method == "adaptive" else uniform_jumps(P)
            if method == "uniform" and "step_length" in blob:
                np.testing.assert_allclose(lengths, blob["step_length"][nodes], atol=1.e-8)
            if not np.isfinite(lengths).all() or lengths.min() <= 0.:
                raise ValueError("invalid first-step lengths")
        np.testing.assert_allclose(np.linalg.norm(P,axis=1), 1., rtol=0., atol=1.e-13)
        d = P*lengths[:, None]
        base = cost(d, wind[nodes])
        first = line_cost(x, x+d, wind, 12)
        fine = line_cost(x, x+d, wind, 24)
        delta = abs(first/fine-1.)
        n_extra = int((delta>1.e-8).sum())
        for order in (48,96,192,384):
            bad = delta > 1.e-8
            if not bad.any():
                break
            revised = line_cost(x[bad], (x+d)[bad], wind, order)
            delta[bad] = abs(fine[bad]/revised-1.)
            fine[bad] = revised
        if not np.isfinite(delta).all() or delta.max() > 1.e-8:
            raise ArithmeticError("quadrature change exceeded tolerance")
        results[method] = np.column_stack([lengths, base, fine, 100*abs(1.-base/fine), delta])
        print(seed, method, 'medians', np.median(results[method],axis=0), 'higher quad nodes',
              n_extra, 'max rel final quadrature change',delta.max(),flush=True)
    return results


def summarize(seed, results):
    old, new = results['uniform'], results['adaptive']
    row = dict(seed=seed, paired_nonoutlet_nodes=len(old))
    for name, values in results.items():
        row[name+'_jump_median'] = float(np.median(values[:,0]))
        row[name+'_jump_p95'] = float(np.quantile(values[:,0],.95))
        row[name+'_cost_defect_pct_median'] = float(np.median(values[:,3]))
        row[name+'_cost_defect_pct_p95'] = float(np.quantile(values[:,3],.95))
        row[name+'_max_quadrature_change'] = float(values[:,4].max())
    row['fraction_shorter'] = float(np.mean(new[:,0] < old[:,0]-1.e-9))
    row['fraction_cost_defect_lower'] = float(np.mean(new[:,3] < old[:,3]-1.e-9))
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=range(133,143))
    p.add_argument('--samples', type=int, default=4096)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    records = [audit(seed, args.inputs, args.out, args.samples) for seed in args.seeds]
    rows = [summarize(seed, record) for seed, record in zip(args.seeds, records)]
    merged = {name: np.vstack([rec[name] for rec in records]) for name in records[0]}
    rows.append(summarize('pooled', merged))
    with (args.out / 'frozen_audit.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows[-1],indent=2))
