"""Continuous forward action of 3-D Randers polylines in trilinear wind.

This is a reconstruction diagnostic, not a modification of a marching label.
The optional local optimization uses only the FM trace and the same velocity
field, never a reference trajectory. Coordinates and spacings are (x,y,z);
wind is indexed [z,y,x,component] in physical units.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .fm_3d import _field


def _inputs(wind, path, spacing, perp_ratio, back_factor):
    wind, h = _field(wind, spacing)
    if min(wind.shape[:3]) < 2:
        raise ValueError("need at least two velocity samples per axis")
    if not 0. < perp_ratio <= 1. or not np.isfinite(back_factor) or back_factor < 1.:
        raise ValueError("expected 0 < perp_ratio <= 1 and finite back_factor >= 1")
    upper = (np.array(wind.shape[:3][::-1]) - 1) * h
    path = np.asarray(path, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 3 or len(path) < 1
            or not np.isfinite(path).all() or np.any(path < 0.) or np.any(path > upper)):
        raise ValueError("path must contain finite physical (x,y,z) rows in the grid box")
    keep = np.r_[True, np.any(np.diff(path, axis=0) != 0., axis=1)]
    return wind, path[keep], h, upper


def _split_cells(path, h):
    """Split every segment at each crossed grid plane, including reversals."""
    knots = [np.arange(len(path), dtype=float)]
    for u in (path/h).T:
        p, q = u[:-1], u[1:]
        lo = np.floor(np.minimum(p, q)).astype(int) + 1
        count = np.maximum(np.ceil(np.maximum(p, q)).astype(int) - lo, 0)
        ids = np.repeat(np.arange(len(p)), count)
        grid = lo[ids] + np.arange(len(ids)) - (np.cumsum(count) - count)[ids]
        knots.append(ids + (grid - p[ids])/(q[ids] - p[ids]))
    t = np.unique(np.concatenate(knots))
    i = np.minimum(t.astype(int), len(path)-2)
    alpha = (t-i)[:, None]
    result = (1.-alpha)*path[i] + alpha*path[i+1]
    return result[np.r_[True, np.any(np.diff(result, axis=0) != 0., axis=1)]]


def _pieces(wind, path, h, tightness=3.):
    """Displacement and cubic Bernstein coefficients of wind on each piece.

    A trilinear interpolant restricted to a line within a cell is cubic.
    Bernstein convex hulls give a check for unresolved velocity cancellation
    between quadrature points. Subdivide until the entire hull is within a
    ball of radius 1/3 of the midpoint speed, rather than hiding stagnation
    behind a numerical speed floor.
    """
    p = _split_cells(path, h)
    v = np.diff(p, axis=0)
    axes = tuple(np.arange(n)*step for n, step in zip(wind.shape[:3], h[::-1]))
    sampler = RegularGridInterpolator(axes, wind)
    upper = np.array([axis[-1] for axis in axes])

    def interp(q):
        # Inputs already checked. Convex combinations at the walls can round
        # one ulp outside the box for noninteger physical spacings.
        return sampler(np.clip(q, 0., upper))

    w = interp(p[:, ::-1])
    l = interp(((2.*p[:-1] + p[1:])/3.)[:, ::-1])
    r = interp(((p[:-1] + 2.*p[1:])/3.)[:, ::-1])
    a, d = w[:-1], w[1:]
    b = 3.*l - 1.5*r - (5./6.)*a + d/3.
    c = 3.*r - 1.5*l - (5./6.)*d + a/3.
    ctrl = np.stack((a, b, c, d), axis=1)
    parts = []
    for _ in range(40):
        mid = (ctrl[:, 0] + 3.*(ctrl[:, 1]+ctrl[:, 2]) + ctrl[:, 3])/8.
        speed = np.linalg.norm(mid, axis=1)
        if np.any(speed <= 0.) or not np.isfinite(speed).all():
            raise ValueError("zero or invalid wind along path")
        ok = tightness*np.max(np.linalg.norm(ctrl-mid[:, None], axis=2), axis=1) < speed
        parts.append((v[ok], ctrl[ok]))
        if ok.all():
            return tuple(np.concatenate(arrays) for arrays in zip(*parts))
        a, b, c, d = ctrl[~ok].transpose(1, 0, 2)
        if (np.any((a == 0.).all(axis=1)) or np.any((d == 0.).all(axis=1))
                or not np.isfinite(ctrl).all()):
            raise ValueError("zero or invalid wind along path")
        m = mid[~ok]
        left = np.stack((a, .5*(a+b), .25*(a+2.*b+c), m), axis=1)
        right = np.stack((m, .25*(b+2.*c+d), .5*(c+d), d), axis=1)
        ctrl = np.concatenate((left, right))
        v = np.tile(.5*v[~ok], (2, 1))
    raise ValueError("wind may vanish on path; unresolved after subdivision")


def _action(pieces, ratio, back, order):
    if not isinstance(order, (int, np.integer)) or not 1 <= order <= 64:
        raise ValueError("order must be an integer from 1 to 64")
    v, controls = pieces
    nodes, weights = np.polynomial.legendre.leggauss(order)
    t = .5*(nodes+1.)
    b = np.stack(((1.-t)**3, 3.*(1.-t)**2*t, 3.*(1.-t)*t**2, t**3), axis=1)
    w = np.einsum("qi,nij->nqj", b, controls)
    s = np.linalg.norm(w, axis=2)
    e = w/s[..., None]
    along = np.einsum("nqj,nj->nq", e, v)
    across = np.linalg.norm(v[:, None] - along[..., None]*e, axis=2)
    cost = (np.hypot(.5*(back+1.)*along, across/ratio) - .5*(back-1.)*along)/s
    result = float(np.sum(.5*weights*cost))
    if not np.isfinite(result):
        raise ValueError("nonfinite path action")
    return result


def path_action(wind, path, *, spacing=(1., 1., 1.), perp_ratio=.5, back_factor=2., order=8):
    """Gauss–Legendre integration of F_x(dx) along a supplied physical polyline.

    Split at all grid planes before integrating. A direction exactly aligned
    with wind costs distance/speed, upstream costs back_factor times this,
    and sideways costs 1/perp_ratio times this. No monotonicity of x is
    required. This is neither a grid value nor a passive travel time.
    """
    wind, p, h, _ = _inputs(wind, path, spacing, perp_ratio, back_factor)
    if len(p) == 1:
        return 0.
    return _action(_pieces(wind, p, h), perp_ratio, back_factor, order)


def _resample(path, h, step):
    """Sample in path order, retaining the x turning points of any reversals."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path/h, axis=0), axis=1))]
    q = np.linspace(0., arc[-1], int(np.ceil(arc[-1]/step)) + 1)
    dx = np.diff(path[:, 0])
    if np.any(dx < 0.):
        turns = np.flatnonzero(np.diff(np.sign(dx))) + 1
        q = np.union1d(q, arc[turns])
    p = np.column_stack([np.interp(q, arc, v) for v in path.T])
    p[[0, -1]] = path[[0, -1]]
    return p


def _local(wind, start, h, upper, abc, maxiter):
    from scipy.optimize import minimize
    from ._action_minimize import objective

    p = start.copy()
    bounds = [(0., upper[1]), (0., upper[2])] * (len(p)-1)

    def evaluate(yz):
        p[1:, 1:] = yz.reshape(-1, 2)
        return objective(wind, h, p, *abc)

    fit = minimize(evaluate, p[1:, 1:].ravel(), method="L-BFGS-B", jac=True,
                   bounds=bounds, options=dict(maxiter=maxiter, ftol=1.e-10,
                                               gtol=1.e-6, maxls=30))
    p[1:, 1:] = fit.x.reshape(-1, 2)
    return p, fit


def refine_to_outlet(wind, path, *, spacing=(1., 1., 1.), perp_ratio=.5, back_factor=2.,
                     tube_radius=3, step=.125, maxiter=2000):
    """Optional action-only polishing, separate from the FM label and raw trace.

    Keep the inlet point exactly fixed and the outlet free in its terminal
    plane. At each scale fix x stations sampled along the current polyline and
    optimize y,z in the closed box. A second initialization (tube_radius>0)
    explores discrete transverse offsets around the trace before local
    optimization. Beyond a possible common launch, no particle observations
    enter the fit.
    Accept only a reduction independently re-evaluated by cell-split Gauss
    quadrature. This returns a feasible polyline, not a global optimality
    certificate. The interval of explored basins is deliberately limited.

    Requires Numba and SciPy. 'iterations' counts all optimizer steps, even for
    rejected candidates. 'status' describes the selected iterate only. Neither
    convergence of the local search nor small quadrature discrepancy guarantees
    that the continuum minimizer was found.
    """
    from ._action_minimize import corridor

    wind, p, h, upper = _inputs(wind, path, spacing, perp_ratio, back_factor)
    if len(p) < 2 or p[-1, 0] != upper[0] or np.any(p[:-1, 0] >= upper[0]):
        raise ValueError("expected a path ending at its first hit on the last x-plane")
    if (not isinstance(tube_radius, (int, np.integer)) or not 0 <= tube_radius <= 8
            or not isinstance(maxiter, (int, np.integer)) or maxiter < 1
            or not np.isfinite(step) or step <= 0.):
        raise ValueError("require integer tube_radius in [0,8], positive step and maxiter")
    abc = (.5*(back_factor+1.), 1./perp_ratio, .5*(back_factor-1.))

    def measure(candidate):
        pieces = _pieces(wind, candidate, h)
        coarse = _action(pieces, perp_ratio, back_factor, 8)
        fine = _action(pieces, perp_ratio, back_factor, 16)
        return fine, abs(fine-coarse)

    raw, raw_diff = measure(p)
    best, cost, diff, tag, status = p, raw, raw_diff, "raw", "retained original trace"
    iterations = 0
    seeds = [("trace", p)]
    if tube_radius:
        base = _resample(p, h, 1.)
        offsets = np.arange(-tube_radius, tube_radius+1)
        grid = np.array(np.meshgrid(offsets, offsets)).reshape(2, -1).T
        stations = np.repeat(base[:, None], len(grid)+1, axis=1)
        yz = np.rint(base[:, None, 1:]/h[1:]) + grid
        stations[1:, 1:, 1:] = np.clip(yz[1:]*h[1:], 0., upper[1:])
        seeds.append(("tube", corridor(wind, h, stations, *abc)))

    # Find distinct basins on the coarse grid, then polish the best one.
    for name, seed in seeds + [("polish", None)]:
        trial = _resample(best if seed is None else seed, h,
                          step if seed is None else max(.5, step))
        candidate, fit = _local(wind, trial, h, upper, abc, maxiter)
        iterations += int(fit.nit)
        if not np.isfinite(candidate).all():
            continue
        try:
            value, err = measure(candidate)
        except ValueError:
            continue  # a proposed shortcut can encounter a stagnation point
        if value + err + diff + 1.e-12*cost < cost:
            best, cost, diff, status = candidate, value, err, str(fit.message)
            if seed is not None or tag == "raw":
                tag = name if seed is not None else "trace"
    return dict(path_xyz=best, action_time=cost, raw_action_time=raw,
                iterations=iterations, accepted=tag != "raw", initialization=tag,
                status=status, quadrature_delta=diff, raw_quadrature_delta=raw_diff)


def path_action_bounds(wind, path, *, spacing=(1., 1., 1.), perp_ratio=.5, back_factor=2.):
    """Analytic lower and upper costs of a *fixed polyline*, in exact arithmetic.

    This optional cross-check encloses the integrand between polynomials, then
    integrates those polynomials exactly in the real-arithmetic model. Python
    uses float64 without outward rounding: this is not a machine certificate.
    The upper endpoint for a feasible path bounds the continuum infimum in
    exact arithmetic; the lower endpoint only bounds this particular path.
    Neither bounds discretization error or distance to a particle trajectory.
    """
    wind, p, h, _ = _inputs(wind, path, spacing, perp_ratio, back_factor)
    if len(p) == 1:
        return 0., 0.
    v, controls = _pieces(wind, p, h, tightness=40.)
    # S = w.w, q = v.w, B = b²|v|²S + (a²-b²)q²,
    # F = (sqrt(B) - c q)/S.  On one piece w is cubic, B and S
    # have degree <=6.  Since w is a convex combination of its controls,
    # each quadratic lies between extrema over control *pairs*.
    a, b, c = .5*(back_factor+1.), 1./perp_ratio, .5*(back_factor-1.)
    nodes, weights = np.polynomial.legendre.leggauss(25)
    t = .5*(nodes+1.)
    basis = np.stack(((1.-t)**3, 3.*(1.-t)**2*t, 3.*(1.-t)*t**2, t**3), axis=1)
    lower, upper = 0., 0.
    for i in range(0, len(v), 2048):
        d = v[i:i+2048]
        w = controls[i:i+2048]
        vv = np.sum(d*d, axis=1)[:, None]
        dot = np.einsum("nik,njk->nij", w, w).reshape(len(w), 16)
        proj = np.einsum("nik,nk->ni", w, d)
        gram = b*b*vv*dot + (a*a-b*b)*np.einsum("ni,nj->nij", proj, proj).reshape(dot.shape)
        s0, s1 = dot.min(axis=1, keepdims=True), dot.max(axis=1, keepdims=True)
        b0 = np.maximum(gram.min(axis=1, keepdims=True), min(a, b)**2*vv*s0)
        b1 = gram.max(axis=1, keepdims=True)
        if np.any(s0 <= 0.) or np.any(b0 <= 0.):
            raise ValueError("ill-conditioned wind or degenerate segment in action bounds")
        # Evaluate the polynomial enclosures. S and B each have degree <= 6,
        # the two fourth-order polynomials below have degree <= 24 each.
        # 25 Gauss points integrate their products (degree <= 48) exactly.
        wt = np.einsum("qi,nij->nqj", basis, w)
        S = np.sum(wt*wt, axis=2)
        q = np.einsum("nqj,nj->nq", wt, d)
        B = b*b*vv*S + (a*a-b*b)*q*q
        sm, bm = .5*(s0+s1), .5*(b0+b1)
        x, y = S/sm-1., B/bm-1.
        # 1/S = (1-x)(1+x²)/sm + x⁴/S. The polynomial part is positive.
        inv = (1.-x)*(1.+x*x)/sm
        invlo, invhi = inv+x**4/s1, inv+x**4/s0
        # Cubic Taylor expansion for sqrt(1+y), remainder
        # -(5/128)y⁴ (xi/bm)^(-7/2), xi between B and bm.
        root = np.sqrt(bm)
        num = root*(1.+y*(.5+y*(-.125+y/16.))) - c*q
        rem = (5./128.)*root*y**4
        numlo = num-rem*(bm/b0)**3.5
        numhi = num-rem*(bm/b1)**3.5
        lower += float(np.sum(.5*weights*invlo*numlo))
        upper += float(np.sum(.5*weights*invhi*numhi))
    if not np.isfinite([lower, upper]).all():
        raise ValueError("nonfinite action bounds")
    return max(0., lower), upper
