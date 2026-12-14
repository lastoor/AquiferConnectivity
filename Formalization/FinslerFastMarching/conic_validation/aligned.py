"""Three-dimensional downstream Zermelo control, with no angular sampling.

This is a semi-Lagrangian *slab* solver. It is not label-setting fast
marching. See README.md for the geometry, quadrature and error hypotheses.
Physical order x,y,z; arrays z,y,x. Wind is W=(w,0,0), w >= a > 0, where
a is the self-speed. We keep only the strictly admissible fast branch.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numba import njit


@dataclass(frozen=True)
class Slab:
    values: np.ndarray             # (nz,ny,J+1) including terminal data
    displacements: np.ndarray | None   # (nz,ny,J,2) signed physical (dy,dz)
    cells: int                    # visited rectangles, not successful updates


def point_time(distance, base, budget, gap2, *, relaxed=False):
    """Time to an exact downstream point for a longitudinal constant gap² field.

    gap2 = w(x)²-a(x)² is constant; base = ∫dx/(w+a), budget = ∫a dx
    over a *nonnegative* progress interval. The point displacement has
    nonnegative transverse norm distance. Use relaxed=True for the closed
    cone. With zero progress only the coincident target is reachable.
    """
    r, b, s, lam = np.broadcast_arrays(
        *[np.asarray(v, float) for v in (distance, base, budget, gap2)])
    if any(np.any(~np.isfinite(t)) or np.any(t < 0) for t in (r, b, s, lam)):
        raise ValueError("The four arguments must be finite and nonnegative")
    if np.any((s == 0) != (b == 0)):
        raise ValueError("base and budget must vanish together")
    z = r * np.sqrt(lam)
    feasible = (s > 0) & ((z <= s) if relaxed else (z < s))
    root = np.sqrt(np.maximum(0., (s - z) * (s + z)))
    ans = np.full_like(r, np.inf)
    np.divide(r*r, s+root, out=ans, where=feasible)
    return np.where((s == 0) & (r == 0), 0., b+ans)


@njit(inline='always')
def _offer(best, dy, dz, height, A, lam):
    """Apply the rationalized smaller time root, excluding grazing."""
    r2 = dy*dy + dz*dz
    disc = A*A - lam*r2
    if disc > 0.:
        v = height + r2/(A + math.sqrt(disc))
        if v < best[0]:
            return v, dy, dz
    return best


@njit(cache=True)
def _edge(best, y, z, ey, ez, width, v0, v1, A, lam):
    # The line is b+t*e, |e|=1, b perpendicular to e, t in [u,u+width].
    u = y*ey + z*ez
    cross = ez*y - ey*z
    left = A*A - lam*cross*cross
    if left <= 0.:
        return best
    p = (v1-v0)/width
    t = -p*math.sqrt(left/(1. + lam*p*p))
    shift = min(width, max(0., t-u))
    return _offer(best, y + shift*ey, z + shift*ez, v0 + shift*p, A, lam)


@njit(cache=True)
def _cell(best, y, z, h, v00, v10, v01, v11, A, lam):
    """Two triangles sharing the anti-diagonal; exact real minimizers."""
    # Within a triangle f(d)=c+p.d has unconstrained optimizer
    # d* = -A p / sqrt(1+lam |p|²). Otherwise search the edges.
    for upper in range(2):
        if upper == 0:
            py, pz = (v10-v00)/h, (v01-v00)/h
        else:
            py, pz = (v11-v01)/h, (v11-v10)/h
        q = -A / math.sqrt(1. + lam*(py*py + pz*pz))
        dy, dz = q*py, q*pz
        s, t = dy-y, dz-z
        if 0. <= s <= h and 0. <= t <= h:
            if upper == 0 and s+t <= h:
                best = _offer(best, dy, dz, v00 + s*py + t*pz, A, lam)
            if upper == 1 and s+t >= h:
                best = _offer(best, dy, dz, v11 + (s-h)*py + (t-h)*pz, A, lam)
    best = _edge(best, y, z, 1., 0., h, v00, v10, A, lam)
    best = _edge(best, y, z+h, 1., 0., h, v01, v11, A, lam)
    best = _edge(best, y, z, 0., 1., h, v00, v01, A, lam)
    best = _edge(best, y+h, z, 0., 1., h, v10, v11, A, lam)
    e = math.sqrt(.5)
    return _edge(best, y+h, z, -e, e, h*math.sqrt(2.), v10, v01, A, lam)


@njit(cache=True)
def _sweep(terminal, wind, speed, dx, h, periodic, keep, prune):
    nz, ny = terminal.shape
    J = wind.shape[-1]
    U = np.empty((nz, ny, J+1), dtype=np.float64)
    U[:, :, J] = terminal
    D = np.empty((nz, ny, J if keep else 0, 2), dtype=np.float64)
    count = 0
    for k in range(J-1, -1, -1):
        V = U[:, :, k+1]
        # A global spatial Lipschitz bound for the *actual* interpolant,
        # so this remains valid with coefficient samples depending on y,z.
        ly, lz = 0., 0.
        for i in range(nz):
            for j in range(ny):
                if periodic or j+1 < ny:
                    ly = max(ly, abs(V[i, j] - V[i, (j+1) % ny]))
                if periodic or i+1 < nz:
                    lz = max(lz, abs(V[i, j] - V[(i+1) % nz, j]))
        G = math.sqrt(ly*ly + lz*lz)/h
        for i in range(nz):
            for j in range(ny):
                w, a = wind[i, j, k], speed[i, j, k]
                lam, A = (w-a)*(w+a), dx*a
                # Zero displacement is always feasible. Extend the search
                # by one adjacent index and a small guard for roundoff.
                best = (V[i, j], 0., 0.)
                cap = A*G/math.sqrt(1. + lam*G*G)
                reach = min(cap/h + 1e-12, float(nz+ny)) if prune else float(nz+ny)
                m = int(reach)+1
                if periodic:
                    il, ih = -min(m, (nz+1)//2), min(m-1, (nz-1)//2)
                    jl, jh = -min(m, (ny+1)//2), min(m-1, (ny-1)//2)
                else:
                    il, ih = max(-m, -i), min(m-1, nz-2-i)
                    jl, jh = max(-m, -j), min(m-1, ny-2-j)
                for u in range(il, ih+1):
                    zmin = max(u, -1-u)
                    i0, i1 = (i+u) % nz, (i+u+1) % nz
                    for v in range(jl, jh+1):
                        ymin = max(v, -1-v)
                        if ymin*ymin+zmin*zmin > reach*reach:
                            continue
                        j0, j1 = (j+v) % ny, (j+v+1) % ny
                        best = _cell(best, h*v, h*u, h,
                                     V[i0,j0], V[i0,j1], V[i1,j0], V[i1,j1], A, lam)
                        count += 1
                U[i, j, k] = best[0]+dx/(w+a)
                if keep:
                    D[i, j, k, 0], D[i, j, k, 1] = best[1], best[2]
    return U, D, count


def solve_aligned(terminal, wind, speed, *, dx, h, boundary='periodic',
                  policy=False, prune=True):
    """Continuous-action updates for a finite full-plane terminal payoff.

    terminal: a finite (nz, ny) array, with both dimensions >= 2.
    wind, speed: (J,) or broadcastable to (nz, ny, J), sampled once
        per layer at left endpoints or midpoints (not J+1 nodal values).
        At least one array specifies J via its last axis.
    dx, h: positive physical progress step and common transverse spacing.
    boundary: 'periodic' (no repeated seam) or 'box' (straight segments
        must stay inside the closed rectangle; no lateral Dirichlet data).
    policy: return minimizing physical transverse displacements from nodes.
        This is not a continuous ray tracer or a path-convergence guarantee.
    prune: turn off the Lipschitz search cap for small independent checks.

    All input quantities and intermediates are expected to be well-scaled
    in float64; this implementation is not an interval certificate.
    """
    g = np.ascontiguousarray(terminal, dtype=np.float64)
    if g.ndim != 2 or min(g.shape) < 2 or not np.isfinite(g).all():
        raise ValueError("terminal must be a finite array (nz,ny), nz,ny >= 2")
    if boundary not in ('periodic', 'box'):
        raise ValueError("boundary must be 'periodic' or 'box'")
    dx, h = float(dx), float(h)
    if not (0 < dx < np.inf and 0 < h < np.inf):
        raise ValueError("dx,h must be finite and positive")
    w, a = np.broadcast_arrays(np.asarray(wind, float), np.asarray(speed, float))
    if w.ndim < 1 or w.shape[-1] < 1:
        raise ValueError("supply at least one layer")
    shape = g.shape + (w.shape[-1],)
    w, a = np.broadcast_to(w, shape), np.broadcast_to(a, shape)
    if not np.isfinite(w).all() or not np.isfinite(a).all() or (a <= 0).any() or (w < a).any():
        raise ValueError("require finite w >= a > 0")
    U, D, count = _sweep(g, w, a, dx, h, boundary == 'periodic', bool(policy), bool(prune))
    if not np.isfinite(U).all():
        raise ArithmeticError('nonfinite update; check physical units and scaling')
    return Slab(U, D if policy else None, count)
