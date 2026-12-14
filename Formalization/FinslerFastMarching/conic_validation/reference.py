"""Analytic continuum references; independent of the slab implementations."""
from __future__ import annotations
import math
import numpy as np

# Coordinates (y, z), slope and additive delay. The off-grid locations
# deliberately avoid exact grid coincidence in the dyadic test sequence.
SITES = ((.171, -.309, 1.0, 0.0), (-.557, .481, 1.35, .067))
K = max(p[2] for p in SITES)
PROFILES = ('strong', 'critical', 'mixed')


def coefficients(name, x):
    x = np.asarray(x, float)
    if name in ('critical', 'strong', 'hinge'):
        a = 1/(1+x)
        if name == 'hinge':
            return math.sqrt(2.)*a, a
        return np.sqrt(a*a + (name == 'strong')), a
    if name == 'mixed':
        return np.sqrt(1 + np.maximum(0., 2*x-1)**2), np.ones_like(x)
    raise ValueError(name)


def integrals(name, x):
    """(A,S,lambda) for the two constant W²−a² profiles."""
    q = 1+np.asarray(x, float)
    if name == 'critical':
        base, lam = (4.-q*q)/4., 0.
    elif name == 'strong':
        def primitive(t):
            r = np.hypot(1., t)
            return r - np.log1p(r)
        base, lam = primitive(2.)-primitive(q), 1.
    else:
        raise ValueError(name)
    return base, np.log(2/q), lam


def hinge_center(x=0.):
    """For W=√2/(1+x), a=1/(1+x), g=(2+y)₊, start y=0."""
    def primitive(q):
        return (np.sqrt(2.)*q*q-q*np.hypot(q, 1)-np.arcsinh(q))/2.
    return 2. + primitive(2.) - primitive(1.+x)


def grid(n):
    z, y = np.indices((n, n), dtype=float)*2/n - 1
    return y, z


def distances(y, z, sites=SITES):
    return [(np.hypot((y-y0+1)%2-1, (z-z0+1)%2-1), k, fee)
            for y0, z0, k, fee in sites]


def payoff(y, z):
    return np.minimum.reduce([fee+k*r for r, k, fee in distances(y, z)])


def capped_kernel(r, k, base, budget, gap2):
    """Inf-convolution with k times distance, not a point-target time."""
    if budget == 0:
        return k*r
    d = np.minimum(r, budget*k/np.sqrt(1.+gap2*k*k))
    # The clipped optimizer never touches the boundary of a strong cone.
    return base + d*d/(budget+np.sqrt(budget*budget-gap2*d*d)) + k*(r-d)


def _mixed_integral(p, t):
    """Primitive of p²/(1+sqrt(1+t²p²)) in t."""
    return p*np.arcsinh(p*t) - t*p*p/(1+np.hypot(1., p*t))


def mix_c(p, x):
    t0 = max(0., 2*x-1.)
    return max(0., .5-x)*p*p/2 + (_mixed_integral(p, 1.)-_mixed_integral(p, t0))/2


def mix_r(p, x):
    t0 = max(0., 2*x-1.)
    return max(0., .5-x)*p + (np.arcsinh(p)-np.arcsinh(t0*p))/2


def mixed_kernel(r, k, x):
    """Profile with critical upstream half and varying strong downstream half.

    Maximize p*r-C(p) on [0,k]. Only the smooth one-dimensional derivative
    is inverted. A proportional residual is not used as solver feedback.
    """
    if x == 1.:
        return k*r
    p = np.full_like(r, k)
    interior = r < mix_r(k, x)
    d = r[interior]
    lo, hi = np.zeros_like(d), np.full_like(d, k)
    for _ in range(48):
        mid = (hi+lo)/2
        increase = mix_r(mid, x) < d
        lo, hi = np.where(increase, mid, lo), np.where(increase, hi, mid)
    p[interior] = (hi+lo)/2
    return mix_c(1., x)+p*r-mix_c(p, x)


def exact_volume(name, J, n, *, freeze=None):
    """Return the value at all grid points. freeze is only for error isolation."""
    y, z = grid(n)
    terms = distances(y, z)
    truth = np.empty((n, n, J+1))
    if name != 'mixed':
        if freeze is None:
            A, S, lam = integrals(name, np.arange(J+1)/J)
        else:
            if freeze not in ('left', 'midpoint'):
                raise ValueError(freeze)
            w, a = coefficients(name, (np.arange(J) + .5*(freeze == 'midpoint'))/J)
            lam = float(name == 'strong')
            A = np.r_[np.cumsum((1/(w+a))[::-1])[::-1]/J, 0.]
            S = np.r_[np.cumsum(a[::-1])[::-1]/J, 0.]
    elif freeze is not None:
        raise ValueError("Use constant-gap profiles for the frozen reference")
    for i in range(J+1):
        fields = []
        for r, k, fee in terms:
            ans = (mixed_kernel(r, k, i/J) if name == 'mixed'
                   else capped_kernel(r, k, A[i], S[i], lam))
            fields.append(fee+ans)
        truth[..., i] = np.minimum.reduce(fields)
    return truth


def bounds(name, J, n, *, midpoint):
    """Whole-volume absolute bounds for the exact triangle scheme only."""
    if name == 'mixed':
        L, M = (1+K**3)/2, 1+K**4
    elif name in ('critical', 'strong'):
        L, M = (1+K*K)/2, 1.5+K*K
    else:
        raise ValueError(name)
    time_error = M/(24*J*J) if midpoint else L/(2*J)
    rounding = K*(2/n)*math.sqrt(J/2)
    return time_error, rounding


def manufactured(x, y, z):
    """Exact 3D periodic verification case with transverse coefficient changes.

    Select a varying gap f so w*Q + a*sqrt(Q²+|grad phi|²) = 1.
    This gives 1 + min_{|e|=1} (W+a*e).grad U = 0 with an attaining strict
    direction having positive progress; see README.md. Not aquifer data.
    """
    pi, cos, sin = np.pi, np.cos, np.sin
    phi = .30 + .15*sin(pi*y)*cos(pi*z) + .07*cos(2*pi*z)
    py = .15*pi*cos(pi*y)*cos(pi*z)
    pz = -.15*pi*sin(pi*y)*sin(pi*z) - .14*pi*sin(2*pi*z)
    Q = .45+.08*cos(pi*x)
    D = np.sqrt(Q*Q+py*py+pz*pz)
    f = (.4+.15*sin(pi*(y+z)))*np.maximum(0., sin(2*pi*x))**2
    a = (1-f)/(Q+D)
    w = a + f/Q
    value = .45*(1.-x)-.08*sin(pi*x)/pi+phi
    return w, a, value
