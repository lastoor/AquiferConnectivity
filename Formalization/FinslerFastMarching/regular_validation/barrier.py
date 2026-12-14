#!/usr/bin/env python3
"""Numerically evaluate the independent support-plane barrier from BARRIER.md.

The analytic theorem is checked in Lean; the floating inputs are not.
No grid labels enter the analytic absolute bound. The final percentage
normalization uses the exact maximum across the sampled nodes.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from benchmark import load_solver, metric, support


@lru_cache(maxsize=None)
def angles(fm, case, R):
    e,b,beta,_ = metric(case)
    a = (beta+1)/2
    A = b*np.eye(3)+(a-b)*np.outer(e,e)
    # Primitive rays, without physical factor h. Inspect all faces.
    transformed = fm._cube(R) @ A.T
    lengths = np.linalg.norm(transformed, axis=2)
    unit = transformed/lengths[...,None]
    cosine = (unit @ unit.transpose(0,2,1)).min(axis=2)
    if cosine.min() <= 0:
        raise ValueError("no positive transformed face-angle certificate")
    sine = np.sqrt(np.maximum(0,1-cosine**2))
    sigma_over_h = np.max(lengths * (sine + sine**2/cosine))
    ratio_over_h = np.max(lengths/cosine)
    return float(cosine.min()), float(sigma_over_h), float(ratio_over_h)


def bound(fm, row):
    name = row['case']
    R, n = int(row['radius']),int(row['n'])
    h = 1/n
    e,b,beta,g = metric(name)
    cmin, k, ratio = angles(fm, name, R)
    sigma = h*k
    if not g:
        H = support(e,b,beta,np.r_[np.eye(3),-np.eye(3)])
        D = (R-1)*h/H.min()
        rho = 0.
    else:
        assert g*R*h < 1 and beta == 1 and e[0] == 0
        D = b*(R-1)*h/(1-g*R*h)
        rho = (g/b)/math.sqrt(3)*ratio*h/(1-g*R*h)**2
    peak = float(row['exact_max'])
    negative = (sigma*math.log(6)+rho*peak)/(1+rho)
    if rho < 1:
        positive = (D + rho*peak)/(1-rho)
    else:
        # Coarse variable-metric runs can fail the supersolution condition.
        # The unchanged legacy a priori bound can still be used there.
        positive = None
    assert -float(row['min_diff']) <= negative + 2e-11
    if positive is not None:
        assert float(row['max_diff']) <= positive + 2e-11
    est = max(positive,negative) if positive is not None else None
    return dict(case=name, n=n, radius=R, min_cos=cmin, sigma=sigma,
                curvature_fraction=rho, exterior_allowance=D,
                upper_for_u_minus_U=negative,
                upper_for_U_minus_u=positive if positive is not None else '',
                normalized_barrier=est/peak if est is not None else '',
                normalized_apriori=float(row['normalized_apriori']),
                normalized_linf=float(row['normalized_linf']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',type=Path,required=True)
    parser.add_argument('--csv',type=Path,nargs='+',
                        default=[Path('results/regular_box.csv'),
                                 Path('fine_results/regular_box.csv')])
    parser.add_argument('--out',type=Path,default=Path('results/barrier.csv'))
    args = parser.parse_args()
    fm,_,_ = load_solver(args.algorithm)
    rows = []
    for path in args.csv:
        with path.open(newline='') as file:
            rows.extend(bound(fm,r) for r in csv.DictReader(file))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r['n'] >= 64:
            print(r['case'], r['n'],
                  "old {:.3%}, barrier {:.3%}, observed {:.3%}".format(
                      r['normalized_apriori'],r['normalized_barrier'],r['normalized_linf']))
