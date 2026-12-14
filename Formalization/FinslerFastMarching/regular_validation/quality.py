#!/usr/bin/env python3
"""Replay the supplied-grid transverse theorem on the actual numerical fan.

This does not use the automatic K=ceil(4*kappa) or the adaptive theorem.
See BARRIER.md for the direct certificate for either cube-face diagonal.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import math
from pathlib import Path
import numpy as np

from benchmark import load_solver, metric


@lru_cache(maxsize=None)
def certify(fm, K):
    """Check integer geometry, including both possible face diagonals."""
    faces = fm._cube(K)
    assert faces.shape == (48*K*K,3,3)
    tiles = {}
    rays = set()
    for tri in faces:
        unscaled = []
        for pt in tri:
            s = int(np.abs(pt).max())
            assert 1 <= s <= K and K % s == 0 and math.gcd(*pt) == 1
            unscaled.append((K//s)*pt)
            rays.add(tuple(pt))
        pts = np.array(unscaled)
        normal = [i for i in range(3) if abs(pts[0,i]) == K and
                  np.all(pts[:,i] == pts[0,i])]
        assert len(normal) == 1
        d, = normal
        xy = np.delete(pts,d,axis=1)
        box = xy.min(axis=0)
        assert np.all(box >= -K) and np.all(xy.max(axis=0) <= K)
        assert np.all(xy.max(axis=0)-box == 1)
        # Four permissible corners in the cell, exactly three used.
        # Each lives at (squared) distance 1/2 from the cell center.
        corners = {tuple(u) for u in xy-box}
        assert len(corners) == 3
        assert np.all(np.sum((2*(xy-box)-1)**2,axis=1)==2)
        key = (d,pts[0,d],*box)
        tiles.setdefault(key,[]).append(corners)
    assert len(tiles) == 24*K*K
    for pair in tiles.values():
        a,b = pair
        assert len(a | b) == 4
        p,q = a & b
        assert (p[0]-q[0])**2+(p[1]-q[1])**2 == 2
    for axis in np.eye(3,dtype=int):
        assert tuple(axis) in rays and tuple(-axis) in rays
    return np.array(sorted(rays))


def estimate(fm, obs, bar):
    K,n = int(obs["radius"]),int(obs["n"])
    rays = certify(fm,K)
    h = 1/n
    peak = float(obs['exact_max'])
    m,M,L = (float(obs[k]) for k in ('m','M','L'))
    r = .5
    # Quality for the rescaled primitive fan. R need not bound ||z||
    # alone: it must bound the shadow points *along the mean*.
    q,R = h/(2*K),math.sqrt(3)*K*h
    spread = M*math.sqrt((1+2*(L/m)*r)*q*(M/m)*r)
    negative = (L/m)*R*(M*r)+spread
    positive = M*h+M*(1+3*(L/m)*r)*R+spread
    stepcap = ''
    if not L:
        e,b,beta,g = metric(obs['case'])
        assert g == 0
        a,c = (beta+1)/2,(beta-1)/2
        A = b*np.eye(3)+(a-b)*np.outer(e,e)
        stepcap = float(h*np.max(np.linalg.norm(rays@A.T,axis=1)-c*(rays@e)))
        positive = min(positive,stepcap)
    assert -float(obs['min_diff']) <= negative + 2e-11
    assert float(obs['max_diff']) <= positive + 2e-11
    return dict(case=obs['case'],n=n,fan_K=K,q=q,shadow_radius=R,
                homogeneous_step_cap=stepcap,upper_for_u_minus_U=negative,
                upper_for_U_minus_u=positive,
                normalized_transverse=max(negative,positive)/peak,
                normalized_old=obs['normalized_apriori'],
                normalized_soft_min=bar['normalized_barrier'],
                normalized_observed=obs['normalized_linf'])


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',type=Path,required=True)
    parser.add_argument('--csv',type=Path,nargs='+',
                        default=[Path('results/regular_box.csv'),
                                 Path('fine_results/regular_box.csv')])
    parser.add_argument('--barrier',type=Path,default=Path('results/barrier.csv'))
    parser.add_argument('--out',type=Path,default=Path('results/quality.csv'))
    args = parser.parse_args()
    fm,_,_ = load_solver(args.algorithm)
    barriers = {(r['case'],r['n']):r for r in read(args.barrier)}
    rows = [estimate(fm,row,barriers[row['case'],row['n']])
            for path in args.csv for row in read(path)]
    with args.out.open('w',newline='') as out:
        table = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        table.writeheader()
        table.writerows(rows)
    for r in rows:
        if r['n'] >= 64:
            print(f"{r['case']:18s} {r['n']:3d}", *(f"{float(r[k]):.3%}"
                for k in ('normalized_old','normalized_transverse',
                          'normalized_soft_min','normalized_observed')))
