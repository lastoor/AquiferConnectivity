"""Reproduce the constant-gap transform, point reachability and hinge tests."""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import numba
import numpy as np

from aligned import solve_aligned
from ball_transform import solve_ball
from reference import (K, SITES, capped_kernel, coefficients, distances, grid,
                       integrals)


def save(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def geometry(n, periodic):
    if periodic:
        return distances(*grid(n))
    z, y = np.indices((n+1, n+1), dtype=float)*2/n - 1
    return [(np.hypot(y-y0,z-z0), k, fee) for y0,z0,k,fee in SITES]


def multi(name, n, J, periodic, repeats):
    h = 2/n
    A, S, c = integrals(name, np.arange(J+1)/J)
    dt = h if c else 0.
    fields = geometry(n, periodic)
    g = np.minimum.reduce([fee+k*r for r, k, fee in fields])
    boundary = 'periodic' if periodic else 'box'
    kwargs = dict(h=h, axial=A, width=S, gap2=c, dt=dt, boundary=boundary)
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        result = solve_ball(g, **kwargs)
        elapsed.append(perf_counter()-start)
    # No clock, sampled control set or grid solver in the reference.
    maximum, minimum, scale, sq, norm = 0., 0., 0., 0., 0.
    for j in range(J+1):
        exact = np.minimum.reduce([
            fee+capped_kernel(r, k, A[j], S[j], c) for r, k, fee in fields])
        error = result.values[...,j]-exact
        maximum = max(maximum, float(error.max()))
        minimum = min(minimum, float(error.min()))
        scale = max(scale, abs(exact).max())
        sq += np.sum(error**2)
        norm += np.sum(exact**2)
    budget = np.sqrt(2)*K*h+dt
    assert minimum >= -2e-12 and maximum <= budget+2e-12
    print(f"{name:8s} {boundary:8s} {g.shape[0]:3d}² × {J:3d}, "
          f"{100*maximum/scale:5.2f}% max normalized, {np.median(elapsed):.4f}s", flush=True)
    return dict(case=name, boundary=boundary, n=g.shape[0], J=J, output=g.size*(J+1),
                h=h, dt=dt, transforms=result.transforms, transform_nodes=g.size*result.transforms,
                min_excess=minimum, max_abs=maximum, rel_max=maximum/scale, rel_L2=np.sqrt(sq/norm),
                abs_bound=budget, rel_bound=budget/scale, min_s=min(elapsed),
                median_s=np.median(elapsed), max_s=max(elapsed), repeats=repeats)


def discrete_reference(g, A, S, h):
    """O(J n^4) exhaustive strict-cone oracle for a small closed box."""
    z,y = np.indices(g.shape)
    y,z = y.ravel(), z.ravel()
    dist2 = h*h*((y[:,None]-y[None,:])**2+(z[:,None]-z[None,:])**2)
    T = np.empty(g.shape+(S.size,))
    T[...,-1] = g
    for k, s in enumerate(S[:-1]):
        # Deliberately use the non-rationalized independent expression c=1.
        candidate = np.where(dist2 < s*s,
                             g.ravel()[None,:]+s-np.sqrt(np.maximum(0., s*s-dist2)), np.inf)
        T[...,k] = A[k]+candidate.min(axis=1).reshape(g.shape)
    return T


def clock():
    J, n = 8, 32
    h = 2/n
    A,S,c = integrals('strong', np.arange(J+1)/J)
    fields = geometry(n, False)
    g = np.minimum.reduce([fee+k*r for r,k,fee in fields])
    truth = np.stack([np.minimum.reduce([
        fee+capped_kernel(r,k,A[j],S[j],c) for r,k,fee in fields])
        for j in range(J+1)],axis=-1)
    discrete = discrete_reference(g,A,S,h)
    rows = []
    for exp in range(2,11):
        dt = 2.**(-exp)
        start = perf_counter()
        v = solve_ball(g, axial=A, width=S, gap2=c, h=h, dt=dt)
        time = perf_counter()-start
        excess = v.values-discrete
        assert excess.min() >= -2e-12 and excess.max() <= dt+2e-12
        rows.append(dict(n=n+1,J=J,dt=dt,h=h,transforms=v.transforms,solve_s=time,
                         clock_abs=abs(excess).max(), min_excess=excess.min(),
                         space_abs=abs(discrete-truth).max(), total_abs=abs(v.values-truth).max()))
    return rows


def sparse():
    """One terminal node, constant w=√2, a=1. Dyadic spacing resolves grazing."""
    J = 32
    h = 1/64
    S = np.arange(J,-1,-1)*h
    A = S/(1+np.sqrt(2.))
    g = np.full((81,81), np.inf)
    g[40,40] = 0.
    result = solve_ball(g, axial=A, width=S, gap2=1., h=h, dt=h)
    z,y = np.indices(g.shape)
    d2 = (z-40)**2+(y-40)**2
    rows = []
    for k in range(J):
        disc = (J-k)**2-d2
        mask = disc > 0
        t = result.values[...,k]
        assert np.array_equal(np.isfinite(t),mask)
        exact = h*(np.sqrt(2.)*(J-k)-np.sqrt(disc[mask]))
        delta = abs(t[mask]-exact).max()
        assert delta < 1e-13
        rows.append(dict(k=k,progress_remaining=S[k],reachable=mask.sum(),
                         grazing=(disc==0).sum(),outside=(disc<0).sum(),
                         support_disagreements=np.sum(mask!=np.isfinite(t)),max_abs=delta))
    return rows


def hinge_exact(x, y):
    """All branches of W=√2/(1+x), a=1/(1+x), payoff max(0,2+y)."""
    if x == 1.:
        return np.maximum(0.,2+y)
    q = 1+x
    radius = np.arcsinh(2.)-np.arcsinh(q)
    p = np.where(y+2 <= 0,0.,1.)
    inside = (0 < y+2) & (y+2 < radius)
    d = (y+2)[inside]
    lo,hi = np.zeros_like(d),np.ones_like(d)
    for _ in range(48):
        m = (lo+hi)/2
        increasing = m*(np.arcsinh(2./m)-np.arcsinh(q/m)) < d
        lo,hi = np.where(increasing,m,lo),np.where(increasing,hi,m)
    p[inside] = (lo+hi)/2
    def primitive(t):
        return (np.sqrt(2.)*t*t-t*np.hypot(t,p)-p*p*np.arcsinh(t/np.where(p>0,p,1.)))/2
    return p*(2+y)+primitive(2.)-primitive(q)


def hinge_runs():
    rows = []
    for J in (4,8,16,32,64):
        h = 1/J
        y = np.arange(-3*J, J+1)/J
        gp = np.maximum(0.,y+2)
        g = np.broadcast_to(gp,(max(2,J//4+1), y.size)).copy()
        A,S,c = integrals('critical',np.arange(J+1)/J)
        for label in ('critical_edt','strong_triangle_mid'):
            start = perf_counter()
            if label == 'critical_edt':
                T = solve_ball(g,axial=A,width=S,gap2=c,h=h).values
            else:
                w,a = coefficients('hinge',(np.arange(J)+.5)/J)
                T = solve_aligned(g,w,a,dx=1/J,h=h,boundary='box').values
            elapsed = perf_counter()-start
            err,corner,active = 0.,0.,0.
            for k in range(J):
                if label == 'critical_edt':
                    d = np.minimum(S[k],gp)
                    truth = A[k]+d*d/(2*S[k])+gp-d
                else:
                    truth = hinge_exact(k/J,y)
                e = abs(T[...,k]-truth)
                err = max(err,e.max())
                active = max(active,e[:,y>=-1].max())
                corner = max(corner,e[:,(y>=-2) & (y<=-1)].max())
            if label == 'critical_edt':
                assert err <= np.sqrt(2.)*h+1e-12
            rows.append(dict(method=label,J=J,h=h,ny=g.shape[1],nz=g.shape[0],
                             max_abs=err,kink_band_abs=corner,active_abs=active,solve_s=elapsed))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).parent/'ball_results')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    if args.quick and args.out == Path(__file__).parent/'ball_results':
        args.out = args.out.parent/'ball_quick'
    args.out.mkdir(exist_ok=True,parents=True)
    start = perf_counter()
    for c in (0., 1.):
        solve_ball(np.zeros((3,3)),axial=[1.,0.],width=[1.,0.],gap2=c,h=.5,dt=.5)
    solve_aligned(np.zeros((3,3)), np.array([1.]),np.array([1.]),dx=1.,h=.5)
    warmup = perf_counter()-start
    levels = (16,32) if args.quick else (16,32,64,128,256)
    rows = [multi(name,n,n//4,periodic,args.repeats)
            for periodic in (False,True) for name in ('strong','critical') for n in levels]
    save(args.out/'volume.csv', rows)
    save(args.out/'clock.csv', clock())
    save(args.out/'sparse.csv', sparse())
    save(args.out/'hinges.csv', hinge_runs())
    info = dict(python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,
                warmup_s=warmup,elapsed_s=perf_counter()-start,quick=args.quick)
    (args.out/'run.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)


if __name__ == '__main__':
    main()
