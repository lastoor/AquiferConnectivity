#!/usr/bin/env python3
"""Cross-check the pinned 3-D solver on asymmetric, anisotropic graded media."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark import CASES, bounds, load_solver, sample_defect, solve_collared, support
from quality import certify

FAMILIES = {
    # (direction, symmetric transverse cost, upstream multiplier, speed gradient)
    'graded_randers_3x4': ((1,0,0),4.,3.,1.),
    'graded_randers_10x10': ((1,0,0),10.,10.,1.),
}


def time_to_side(d, s, a, b, drift, g):
    """Unrestricted optimal endpoint on the supporting vertical half-plane."""
    lam, eta = g/a, drift/a
    R = lam*b*d/s
    J = 1 + R**2
    asinh = np.arcsinh
    D = R/np.sqrt(1-eta**2)
    logw = .5*np.log1p(R**2) + asinh(eta*D/np.sqrt(J))
    # At the stationary height, acosh(sqrt(J)*cosh(q)) = asinh(D).
    return (asinh(D) - eta*logw)/lam


def branches(b, beta, g, xyz):
    x,y,z = xyz
    s = 1+g*x
    a, c = .5*(beta+1), .5*(beta-1)
    u = [beta*np.log1p(g*x)/g, (np.log1p(g)-np.log1p(g*x))/g]
    u.extend(time_to_side(d,s,a,b,c,g) for d in (y,1-y,z,1-z))
    return np.stack(u)


def reference_checks(b, beta, g, samples=4096):
    rng = np.random.default_rng(491571)
    p = rng.uniform(.002,.998,(samples,3))
    def v(q):
        return branches(b,beta,g,q.T)
    def grad(h):
        return np.stack([(v(p+h*d)-v(p-h*d))/(2*h) for d in np.eye(3)],axis=-1)
    a, c = .5*(beta+1), .5*(beta-1)
    e = np.array([1.,0,0])
    g1,g2 = grad(1e-6),grad(5e-7)
    assert np.max(np.abs(g1-g2)) < 1e-7
    H = (1+g*p[:,0])*support(e,b,beta,-g2)
    defect = float(np.max(np.abs(H-1)))
    assert defect < 1e-8
    boundary = 0.
    for i in range(6):
        q = p.copy()
        q[:,i//2] = i%2
        boundary = max(boundary,float(np.max(np.abs(v(q)[i]))))
        assert np.min(v(q)) >= -1e-13
    assert boundary < 1e-13
    # Separate closed-form optimizer check: stationary height is interior,
    # and its objective matches a golden-section search without derivatives.
    d = rng.uniform(.01,.99,256)
    s = 1+g*rng.uniform(.01,.99,256)
    lam, eta = g/a, c/a
    R = lam*b*d/s
    J = 1+R**2
    lo, hi = np.full_like(R,-12),np.full_like(R,12)
    def cost(q):
        return (np.arccosh(np.sqrt(J)*np.cosh(q))-eta*(q+np.log(J)/2))/lam
    for _ in range(57):
        l,r = (2*lo+hi)/3,(lo+2*hi)/3
        promote = cost(l)>cost(r)
        lo,hi = np.where(promote,l,lo),np.where(promote,hi,r)
    opt = float(np.max(np.abs(cost((lo+hi)/2)-time_to_side(d,s,a,b,c,g))))
    assert opt < 1e-10
    return dict(grid_free_samples=samples, smooth_individual_branches=6,
                absolute_dual_eikonal_defect=defect,
                max_face_value=boundary,height_search_samples=len(d),
                max_height_search_cost_difference=opt)


def run(fm,name,n,check_numpy):
    _,b,beta,g = FAMILIES[name]
    s,U,W,args,tsetup,tmarch = solve_collared(fm,name,n)
    coords = [(j+1)/n for j in np.indices(U.shape,dtype=float)[::-1]]
    u = branches(b,beta,g,coords).min(axis=0)
    diff = U-u
    h=1/n
    nworst = np.abs(diff).argmax()
    rng = np.random.default_rng(17631+n)
    picks = np.unique(np.r_[rng.choice(U.size,min(96,U.size),replace=False),
                            U.argmax(),u.argmax(),nworst])
    defect = sample_defect(fm,s,U,n,picks)
    assert defect < 1e-9
    npgap,queue = '',''
    if check_numpy:
        np_solver = fm.FMASR3D(W,**dict(args,queue='bucket'))
        npgap = float(np.max(np.abs(np_solver.solve()-U)))
        queue=np_solver.queue_used
        assert npgap < 1e-10
    m,M,L = bounds(b,beta,g)
    K = s.radius
    certify(fm,K)
    r = .5
    q,R = h/(2*K),math.sqrt(3)*K*h
    spread = M*math.sqrt((1+2*(L/m)*r)*q*(M/m)*r)
    lower = (L/m)*R*(M*r)+spread
    upper = M*h+M*(1+3*(L/m)*r)*R+spread
    assert -diff.min() <= lower+1e-11 and diff.max() <= upper+1e-11
    return dict(case=name,n=n,h=h,back=beta,side=b,g=g,m=m,M=M,L=L,
                kappa=M/m,fan_K=K,faces=s.face_count,
                interior=U.size,exact_peak=u.max(),label_peak=U.max(),
                max_abs_difference=np.abs(diff).max(),
                normalized_linf=np.abs(diff).max()/u.max(),
                relative_l2=np.linalg.norm(diff)/np.linalg.norm(u),
                min_diff=diff.min(),max_diff=diff.max(),
                normalized_transverse_bound=max(lower,upper)/u.max(),
                checked_bellman_nodes=len(picks),max_sampled_bellman_defect=defect,
                independent_numpy_linf=npgap,numpy_queue=queue,
                setup_seconds=tsetup,marching_seconds=tmarch)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',required=True,type=Path)
    parser.add_argument('--out',type=Path,default=Path('hetero_randers'))
    parser.add_argument('--n',type=int,nargs='+',default=[8,16,32,64])
    parser.add_argument("--cases",nargs="+",choices=tuple(FAMILIES),default=tuple(FAMILIES))
    args=parser.parse_args()
    assert all(n>=4 for n in args.n)
    CASES.update(FAMILIES)
    args.out.mkdir(exist_ok=True,parents=True)
    os.environ.setdefault('NUMBA_CACHE_DIR',str((args.out/'.numba').resolve()))
    ts=perf_counter()
    fm,sha,numba=load_solver(args.algorithm)
    audits={k:reference_checks(*params[1:]) for k,params in FAMILIES.items() if k in args.cases}
    print(json.dumps(audits,indent=2),flush=True)
    solve_collared(fm,'euclidean',4)
    with (args.out/'results.csv').open('w',newline='') as f:
        writer=None
        for k in args.cases:
            for n in args.n:
                row=run(fm,k,n,n==min(args.n) and n<=12)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(f"{k}: n={n}, K={row['fan_K']}, κ={row['kappa']:.3f}, error="
                      f"{row['normalized_linf']:.3%}, L2={row['relative_l2']:.3%}, "
                      f"transverse bound={row['normalized_transverse_bound']:.3%}, "
                      f"Bellman defect={row['max_sampled_bellman_defect']:.3g}",flush=True)
    data=dict(python=platform.python_version(),numpy=np.__version__,numba=numba,
              reference_revision='07a08f525fad5245e09c277c884b5b90b01ec170',
              solver_sha256=sha,cases=args.cases,resolutions=args.n,audit=audits,elapsed_s=perf_counter()-ts)
    (args.out/'checks.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    main()
