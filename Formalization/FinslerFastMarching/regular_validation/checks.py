#!/usr/bin/env python3
"""Independent checks of the reference equations and orientation sensitivity."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmark import CASES, exact, load_solver, metric, solve_collared, support


def check_references():
    """Near a tie, skip a derivative only if two step lengths disagree."""
    rng = np.random.default_rng(20261214)
    p = rng.uniform(.002,.998,(4096,3))
    audit = {}
    for name in CASES:
        e,b,beta,g = metric(name)
        def value(xyz):
            return exact(e,b,beta,g,xyz.T)
        def gradient(d):
            return np.column_stack([(value(p+d*u)-value(p-d*u))/(2*d) for u in np.eye(3)])
        v1, v2 = gradient(1e-6), gradient(5e-7)
        smooth = np.abs(v1-v2).max(axis=1) <= 1e-6
        assert smooth.sum() >= .99*len(p)
        speed = 1 + g*p[smooth,0]
        residual = np.abs(support(e,b,beta,-v2[smooth])*speed-1)
        err = float(residual.max())
        assert err < 1e-7, (name,err)
        faces = []
        for k in range(3):
            for s in (0.,1.):
                points = p.copy()
                points[:,k] = s
                faces.append(float(np.abs(value(points)).max()))
        assert max(faces) < 1e-14
        audit[name] = dict(samples=len(p), smooth=int(smooth.sum()),
                           max_eikonal_defect=err, max_boundary_value=max(faces))
    return audit


def orientation_test(fm,n):
    """Sweep a deterministic set of orientations at fixed κ=10."""
    directions = [('axis',[1.,0.,0.]), ('equal',[1.,1.,1.]), ('original',[2.,-3.,5.])]
    for j in range(18):
        z = (j+.5)/18
        a = j*math.pi*(3-math.sqrt(5))
        directions.append((f'hemisphere{j:02d}',
                           [math.sqrt(1-z*z)*math.cos(a),math.sqrt(1-z*z)*math.sin(a),z]))
    z,y,x = np.indices((n-1,)*3,dtype=float)
    xyz = [(t+1)/n for t in (x,y,z)]
    rows = []
    for label,d in directions:
        CASES['test'] = (d,5.5,10,0)
        e,b,beta,g = metric('test')
        solver,U,*_ = solve_collared(fm,'test',n)
        u = exact(e,b,beta,g,xyz)
        alt = exact(-e,b,beta,g,xyz)
        assert np.max(np.abs(u-alt[::-1,::-1,::-1])) < 1e-12
        if label == 'original':
            CASES['mirrored'] = (-e,5.5,10,0)
            _,rev,*_ = solve_collared(fm,'mirrored',n)
            assert np.max(np.abs(U-rev[::-1,::-1,::-1])) < 1e-11
        r = dict(label=label, n=n, ex=e[0],ey=e[1],ez=e[2],kappa=10,
                 faces=solver.face_count, linf=float(np.abs(U-u).max()),
                 normalized_linf=float(np.abs(U-u).max()/u.max()),
                 relative_l2=float(np.linalg.norm(U-u)/np.linalg.norm(u)))
        rows.append(r)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',type=Path,required=True)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--n',type=int,default=32)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('NUMBA_CACHE_DIR', str((args.out/'.numba').resolve()))
    ts = perf_counter()
    test = check_references()
    fm,_,_ = load_solver(args.algorithm)
    rows = orientation_test(fm,args.n)
    with (args.out/'orientations.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(reference_pde_checks=test, orientation_reversal_passed=True,
                   elapsed_seconds=perf_counter()-ts)
    (args.out/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Maximum reference PDE defect',max(r['max_eikonal_defect'] for r in test.values()))
    for profile in (rows,rows[3:]):
        print('Orientation min,median,max',np.percentile([r['normalized_linf'] for r in profile],
                                                         [0,50,100]))
