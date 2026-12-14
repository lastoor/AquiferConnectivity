"""Global downstream point / terminal-cost solver, not a local slab recurrence.

For w(x)^2-a(x)^2=c>=0 constant, give the exact suffix integrals S=∫a,
A=∫1/(w+a) sampled at the requested x slices. A single sweep of growing
shifted-time thresholds handles every strong-wind radius S simultaneously.
The critical branch uses separable quadratic minima with no clock grid.
See BALL_TRANSFORM.md for assumptions, one-sided error and complexity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numba import njit


@dataclass(frozen=True)
class BallResult:
    values: np.ndarray                   # (nz,ny,J+1) including terminal
    terminal_indices: np.ndarray | None   # flat z*ny+y, -1 if unreachable
    transforms: int                     # number of weighted 2D transforms


@njit(cache=True)
def _line(f, scale, wrap, active, onset, out, index):
    """Lower envelope of parabolas with equal curvature; repeated images on a circle."""
    n = f.size
    top = -1
    first, end = (-n, 2*n) if wrap else (0, n)
    for q in range(first, end):
        fq = f[q % n]
        if not math.isfinite(fq):
            continue
        while top >= 0:
            p = active[top]
            s = .5*(q+p) + (fq-f[p % n])/(2*scale*(q-p))
            if s > onset[top]:
                break
            top -= 1
        top += 1
        active[top] = q
        onset[top] = s if top > 0 else -math.inf
    if top < 0:
        for j in range(n):
            out[j], index[j] = math.inf, -1
        return
    k = 0
    for j in range(n):
        while k < top and onset[k+1] < j:
            k += 1
        a = active[k]
        out[j] = f[a % n] + scale*(a-j)**2
        index[j] = a % n


@njit(cache=True)
def _edt2(weights, scale, wrap):
    """min weights[i,j] + scale * squared lattice displacement, plus witness."""
    nz, ny = weights.shape
    active = np.empty(3*max(nz,ny), dtype=np.int64)
    onset = np.empty(active.size)
    tmp = np.empty_like(weights)
    iy = np.empty((nz,ny), dtype=np.int64)
    dist = np.empty_like(weights)
    witness = np.empty((nz,ny), dtype=np.int64)
    for i in range(nz):
        _line(weights[i,:], scale, wrap, active, onset, tmp[i,:], iy[i,:])
    for j in range(ny):
        _line(tmp[:,j], scale, wrap, active, onset, dist[:,j], witness[:,j])
        for i in range(nz):
            k = witness[i,j]
            if k >= 0:
                witness[i,j] = k*ny + iy[k,j]
    return dist, witness


@njit(cache=True)
def _compute(g, A, S, c, h, dt, levels, wrap, keep):
    nz, ny = g.shape
    J = S.size-1
    values = np.full((nz,ny,J+1), math.inf)
    indices = np.full((nz,ny,J+1 if keep else 0), -1, dtype=np.int64)
    values[:,:,J] = g
    if keep:
        for i in range(nz):
            for j in range(ny):
                if math.isfinite(g[i,j]):
                    indices[i,j,J] = i*ny+j
    if c == 0.:
        # Critical: standard squared distance on each layer.
        for k in range(J):
            d, source = _edt2(g, h*h/(2*S[k]), wrap)
            values[:,:,k] = A[k]+d
            if keep:
                indices[:,:,k] = source
        return values, indices

    top = -math.inf
    for t in g.flat:
        if math.isfinite(t):
            top = max(top, t)
    cursor = np.zeros((nz,ny), dtype=np.int64)
    weights = np.empty_like(g)
    for b in range(levels):
        # t[-1]=top-levels*dt is at or below min(g)-S_max/c.
        t = top-(levels-1-b)*dt
        for i in range(nz):
            for j in range(ny):
                weights[i,j] = (c*max(0., g[i,j]-t))**2
        dist, source = _edt2(weights, c*h*h, wrap)
        for i in range(nz):
            for j in range(ny):
                k = cursor[i,j]
                if k == J or dist[i,j] >= S[k]*S[k]:
                    continue
                key = source[i,j]
                u, v = key//ny, key%ny
                iz, iy = abs(i-u), abs(j-v)
                if wrap:
                    iz, iy = min(iz,nz-iz), min(iy,ny-iy)
                r = h*math.sqrt(iz*iz+iy*iy)
                q = math.sqrt(c)*r
                # Strict comparison, not <=. Recheck radial admissibility
                # before evaluating the actual time for this witness.
                while k < J and dist[i,j] < S[k]*S[k] and q < S[k]:
                    root = math.sqrt((S[k]-q)*(S[k]+q))
                    values[i,j,k] = A[k]+g[u,v]+r*r/(S[k]+root)
                    if keep:
                        indices[i,j,k] = key
                    k += 1
                cursor[i,j] = k
    return values, indices


def solve_ball(terminal, *, axial, width, gap2, h, dt=None, boundary='box', policy=False):
    """Solve a constant-gap longitudinal field on a square-pitch transverse grid.

    terminal: (nz,ny) real costs. +inf marks excluded *terminal* nodes;
      every earlier transverse plane is an unobstructed rectangle or torus.
    axial, width: nonincreasing 1D arrays of suffix A and S, strictly
      positive except the last zero. No quadrature is done internally.
    gap2: constant c=w²-a². h: physical y,z grid step. dt: spacing of
      shifted-time thresholds (required for c>0; unused for c=0).
    boundary: 'box' includes the outermost nodes. 'periodic' uses a flat
      torus and no repeated seam. policy: return a witnessing target index.
    Float64, not interval arithmetic. The algebraic bound assumes exact
    comparisons, notably at grazing; see BALL_TRANSFORM.md.
    """
    g = np.ascontiguousarray(terminal, dtype=np.float64)
    if g.ndim != 2 or min(g.shape) < 1 or np.isnan(g).any() or np.isneginf(g).any():
        raise ValueError("terminal must be a nonempty 2D array with no nan or -inf")
    finite = g[np.isfinite(g)]
    if finite.size == 0:
        raise ValueError("at least one finite terminal node is required")
    A, S = (np.asarray(v, dtype=float) for v in (axial, width))
    if A.shape != S.shape or A.ndim != 1 or A.size < 2:
        raise ValueError("need equal nontrivial 1D axial,width arrays")
    if any(not np.isfinite(v).all() or v[-1] != 0. or (v[:-1] <= 0).any()
           or (np.diff(v)>0).any() for v in (A,S)):
        raise ValueError("suffix arrays must be positive nonincreasing, ending at zero")
    h, c = float(h), float(gap2)
    if not 0 < h < math.inf or not 0 <= c < math.inf:
        raise ValueError("require finite h>0 and gap2>=0")
    if boundary not in ('box','periodic'):
        raise ValueError("boundary must be 'box' or 'periodic'")
    if c == 0:
        levels, dt = A.size-1, 0.
    else:
        if dt is None or not 0 < float(dt) < math.inf:
            raise ValueError("dt must be finite and positive for noncritical wind")
        dt = float(dt)
        levels = max(1, math.ceil((np.ptp(finite)+S[0]/c)/dt))
    U, idx = _compute(g, A, S, c, h, dt, levels, boundary == 'periodic', bool(policy))
    if np.isnan(U).any() or (np.isfinite(g).all() and not np.isfinite(U).all()):
        raise ArithmeticError("nonfinite update; check units and floating-point scaling")
    return BallResult(U, idx if policy else None, levels)
