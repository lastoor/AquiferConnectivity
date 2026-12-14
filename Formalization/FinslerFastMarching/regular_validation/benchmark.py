#!/usr/bin/env python3
"""Check regular 3D box escape against independent continuum values.

Uses the two unmodified solver modules from AquiferConnectivity (numerical
PR #1, commit 07a08f525fad5245e09c277c884b5b90b01ec170). No particle or
Darcy calculations, mesh fitting, or learned quantities enter the references.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

HELD = {
    "fm_3d.py": "2ce6d1cb6d255493c5553dfe2a5ac5e6a0025452d7acd3f4c9623ba167a71cf8",
    "march_policy_3d.py": "0b3e21e7a1effab63f3c185665d03b427c37f8acbd8d7abde2f3eae3e2484b97"
}
# (direction e, transverse coefficient b, backward multiplier beta,
#  speed gradient g in s(x) = 1 + gx). These cases are fixed, not selected
#  by their observed errors. The last two use exact half-space geometry.
CASES = {
    'euclidean': ((1, 0, 0), 1, 1, 0),
    'ellipsoid_axis4': ((1, 0, 0), 4, 1, 0),
    'ellipsoid_tilt4': ((2, -3, 5), 4, 1, 0),
    'drift_tilt3': ((2, -3, 5), 2, 3, 0),
    'drift_tilt10': ((2, -3, 5), 5.5, 10, 0),
    'randers_10x': ((2, -3, 5), 10, 10, 0),
    'graded_iso': ((0, -3, 4), 1, 1, 1),
    'graded_tilt4': ((0, -3, 4), 4, 1, 1),
}


def load_solver(src: Path):
    """Import the numerical 3D package directly, not the legacy 2D suite."""
    import importlib.util
    import types
    import numba
    src = src.resolve()
    if (src / 'src' / 'fmm_core').is_dir():
        src = src / 'src' / 'fmm_core'
    digests = {f: hashlib.sha256((src / f).read_bytes()).hexdigest() for f in HELD}
    if digests != HELD:
        raise ValueError("benchmark requires the pinned solver files: " + str(digests))
    # Keep relative imports and Numba's module identity, but importing all
    # fmm_core via __init__.py would pull unrelated 2D optional dependencies.
    pkg = types.ModuleType("regular_validation_solver")
    pkg.__path__ = [str(src)]
    sys.modules[pkg.__name__] = pkg
    fm = importlib.import_module(pkg.__name__ + ".fm_3d")
    return fm, digests, numba.__version__


def metric(name):
    d, b, beta, g = CASES[name]
    e = np.array(d, float)
    return e / np.linalg.norm(e), float(b), float(beta), float(g)


def bounds(b, beta, g):
    """Exact comparison constants for these parameters, on open unit cube."""
    a, c = (beta+1)/2, (beta-1)/2
    assert b >= a >= 1
    # For |v|=1 and t=e.v, sqrt(b^2-(b^2-a^2)t^2)-ct is concave.
    q = b*b - a*a
    t = -1 if q == 0 else max(-1., -c*b/math.sqrt(q*(q+c*c)))
    M = math.sqrt(b*b-q*t*t)-c*t
    return 1/(1+g), M, g*M


def support(e, b, beta, normals):
    """Support of the unit F-ball in each direction (no dual-grid solve)."""
    a, c = (beta+1)/2, (beta-1)/2
    t = normals @ e
    return (c/beta)*t + np.sqrt((a*t/beta)**2 +
              (a*a/(b*b*beta))*(np.sum(normals**2,axis=-1)-t*t))


def exact(e, b, beta, g, xyz):
    """Escape to one of six faces. See README for the analytic derivation."""
    x,y,z = xyz
    if g == 0:
        minus = support(e,b,beta,-np.eye(3))
        plus = support(e,b,beta,np.eye(3))
        return np.minimum.reduce([np.minimum(t/minus[i],(1-t)/plus[i])
                                  for i,t in enumerate(xyz)])
    assert beta == 1 and e[0] == 0
    # X = A x, so F = |dX| / (1+g x). Planes y,z are vertical in this
    # half-space because A e_x = b e_x and A has no x/transverse mixing.
    s, lam = 1+g*x, g/b
    tx = np.minimum(np.log1p(g*x), np.log1p(g)-np.log1p(g*x))/lam
    inv_norm = support(e, b, 1, np.eye(3))
    ty = np.arcsinh(lam*np.minimum(y,1-y)/(s*inv_norm[1])) / lam
    tz = np.arcsinh(lam*np.minimum(z,1-z)/(s*inv_norm[2])) / lam
    return np.minimum(tx,np.minimum(ty,tz))


def solve_collared(fm, name, n, *, collar=True):
    """Use the real compiled heap, explicitly supplying every needed exterior."""
    h = 1/n
    e, b, beta, g = metric(name)
    x = np.arange(1,n)/n
    W = np.broadcast_to((1+g*x)[:,None]*e, (n-1,)*3+(3,))
    args = dict(spacing=(h,)*3, direction="to_source", queue="heap",
                perp_ratio=1/b, back_factor=beta)
    t0 = perf_counter()
    bare = fm.FMASR3D(W, **args)
    r = bare.radius if collar else 1
    wind = np.pad(W, ((r,r),)*3+((0,0),), mode='edge')
    mask = np.pad(np.zeros((n-1,)*3,bool),r,constant_values=True)
    padded = fm.FMASR3D(wind, **args)
    assert bare.radius == padded.radius and bare.face_count == padded.face_count
    assert bare.bucket_width > 0
    t1 = perf_counter()
    field = padded.solve_with_policy(mask)[0]
    t2 = perf_counter()
    assert np.all(field[mask] == 0)
    U = field[r:-r,r:-r,r:-r].copy()
    assert np.all(np.isfinite(U) & (U>0))
    return bare, U, W, args, t1-t0, t2-t1


def sample_defect(fm, solver, U, n, picks):
    """Re-evaluate the FULL Bellman minimum at deterministic test points.

    Independent support code path from Numba heap: vectorized NumPy solves
    for every ray, undirected edge and triangle. This is a numerical check,
    not a rigorous real-arithmetic residual certificate.
    """
    r = solver.radius
    padded = np.pad(U,r)
    loc = np.array(np.unravel_index(picks,U.shape)).T
    a = solver.axis[tuple(loc.T)]
    speed = solver.speed[tuple(loc.T)]
    best = np.full(len(loc),np.inf)
    for group in solver._supports:
        m = group.shape[1]
        # One copy of each support: use only the orientation with minimal
        # flattened first-ray index. Edge pairs and triangles are cyclic.
        if m == 1:
            rays = group
        else:
            code = (group+r) @ np.array([1,2*r+1,(2*r+1)**2])
            rays = group[code[:,0] == np.min(code,axis=1)]
        for j in range(0,len(loc),24):
            pts = loc[j:j+24]
            ind = (pts[:,None,None,:]+r+rays[None,:,:,::-1])
            costs = padded[tuple(np.moveaxis(ind,-1,0))].reshape(-1,m)
            steps = np.tile(rays*solver.spacing,(len(pts),1,1))
            value = fm._support_minimum(steps,costs,np.repeat(a[j:j+24],len(rays),0),
                        np.repeat(speed[j:j+24],len(rays)), solver.parallel,
                        solver.transverse, solver.drift)
            best[j:j+24] = np.minimum(best[j:j+24], value.reshape(len(pts),-1).min(axis=1))
    return float(np.max(np.abs(best-U.ravel()[picks])))


def run(fm, name, n, crosscheck=False):
    e,b,beta,g = metric(name)
    bare,U,W,args,setup,t = solve_collared(fm,name,n)
    z,y,x = np.indices(U.shape,dtype=float)
    xyz = [(v+1)/n for v in (x,y,z)]
    u = exact(e,b,beta,g,xyz)
    diff = U-u
    err = np.abs(diff)
    worst = int(err.argmax())
    rng = np.random.default_rng(17411+n)
    picks = np.unique(np.r_[rng.choice(U.size,min(U.size,96),replace=False),
                            worst, int(U.argmax()), int(u.argmax()), int(U.argmin())])
    defect = sample_defect(fm,bare,U,n,picks)
    assert defect < 1e-10, (name,n,defect)
    if crosscheck:
        ref = fm.FMASR3D(W,**dict(args,queue="bucket"))
        other = ref.solve()
        gap = float(np.max(np.abs(U-other)))
        assert gap < 1e-10, (name,n,gap)
        single = solve_collared(fm,name,n,collar=False)[1]
        mask_change = float(np.max(np.abs(single-U)))
        mask_error = float(np.max(np.abs(single-u)))
    else:
        gap,mask_change,mask_error = '','',''
    m,M,L = bounds(b,beta,g)
    radius = np.linalg.norm(bare._supports[0][:,0,:],axis=1).max()
    delta = float(radius / n)
    # Existing analytic a priori upper bound for a certified complete
    # simplicial stencil with all axial rays on a box; not new bounds.
    A = M*M/2 + L*M*M*.5/m
    B = math.sqrt(3)*M*.5/(2*m)
    estimate = M/n + 2*math.sqrt(A*B*delta)
    return dict(case=name, n=n, interior=U.size, radius=bare.radius,
                faces=bare.face_count, h=1/n, delta=delta, m=m,M=M,L=L,kappa=M/m,
                exact_max=u.max(), label_max=U.max(), linf=err.max(),
                normalized_linf=err.max()/u.max(),
                relative_l2=np.linalg.norm(diff.ravel())/np.linalg.norm(u.ravel()),
                mean_abs=err.mean(), min_diff=diff.min(), max_diff=diff.max(),
                worst_x=xyz[0].ravel()[worst],worst_y=xyz[1].ravel()[worst],
                worst_z=xyz[2].ravel()[worst],
                normalized_apriori=estimate/u.max(), full_support_checks=len(picks),
                max_sampled_bellman_defect=defect,
                numpy_queue=ref.queue_used if crosscheck else '',
                numpy_collar_linf_difference=gap,
                thin_mask_linf_difference=mask_change, thin_mask_linf_error=mask_error,
                setup_seconds=setup, heap_seconds=t)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--algorithm',required=True,type=Path,
                   help='path to AquiferConnectivity/Algorithm at the tested numerical revision')
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--n',type=int,nargs='+',default=[8,16,32,64])
    p.add_argument('--cases',nargs='+',choices=list(CASES),default=list(CASES))
    args = p.parse_args()
    assert all(n>=4 for n in args.n)
    args.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('NUMBA_CACHE_DIR',str((args.out / '.numba').resolve()))
    start = perf_counter()
    fm, hashes, numba_version = load_solver(args.algorithm)
    solve_collared(fm, 'euclidean',4) # JIT warm-up excluded from row timings
    with (args.out/'regular_box.csv').open('w',newline='') as out:
        writer = None
        for name in args.cases:
            for n in args.n:
                row=run(fm,name,n,crosscheck=(n==min(args.n) and n<=12))
                print(f"{name:18s} n={n:3d} R={row['radius']} "
                      f"Linf/scale={row['normalized_linf']:.4%} "
                      f"L2rel={row['relative_l2']:.4%} "
                      f"defect={row['max_sampled_bellman_defect']:.2e} "
                      f"heap={row['heap_seconds']:.3f}s",flush=True)
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=list(row),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
    metadata=dict(python=platform.python_version(),numpy=np.__version__,
            numba=numba_version,solver_sha256=hashes,
            reference_revision='07a08f525fad5245e09c277c884b5b90b01ec170',
            cases=args.cases,n=args.n,elapsed_seconds=perf_counter()-start)
    (args.out/'environment.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__ == '__main__':
    main()
