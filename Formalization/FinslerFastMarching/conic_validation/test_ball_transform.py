"""Cross-check the independent suffix transform against every terminal node."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from ball_transform import _edt2, solve_ball
from reference import exact_volume, grid, integrals, payoff, K


def pair_squared(shape, wrap):
    z, y = np.indices(shape)
    dz = abs(z.ravel()[:, None] - z.ravel()[None, :])
    dy = abs(y.ravel()[:, None] - y.ravel()[None, :])
    if wrap:
        dz = np.minimum(dz, shape[0]-dz)
        dy = np.minimum(dy, shape[1]-dy)
    return dz**2+dy**2


def brute(g, A, S, c, h, wrap):
    r2 = pair_squared(g.shape, wrap) * h*h
    T = np.full(g.shape+(S.size,), np.inf)
    T[..., -1] = g
    for k, s in enumerate(S[:-1]):
        disc = s*s - c*r2
        costs = (A[k]+g.ravel()[None, :] +
                 np.where(disc > 0., r2/(s+np.sqrt(np.maximum(disc,0.))), np.inf))
        T[..., k] = costs.min(axis=1).reshape(g.shape)
    return T


@pytest.mark.parametrize('wrap', [False, True])
def test_all_pair_transforms(wrap):
    rng = np.random.default_rng(6427)
    for shape in ((1, 9), (7, 1), (4, 7), (9, 13)):
        dist = pair_squared(shape, wrap)
        for spread in (0., .01, 1., 5.):
            for scale in (.002, .4, 18.):
                weights = spread*rng.normal(size=shape)
                weights[rng.random(shape)<.44] = np.inf
                weights[0,0] = 0.
                d, w = _edt2(weights, scale, wrap)
                costs = scale*dist + weights.ravel()[None, :]
                assert_allclose(d.ravel(), costs.min(axis=1), atol=2e-13)
                assert (w>=0).all()
                assert_allclose(d.ravel(), costs[np.arange(d.size), w.ravel()], atol=2e-13)


@pytest.mark.parametrize('wrap', [False, True])
@pytest.mark.parametrize('c', [0., .08, 1., 3.])
def test_sampled_clock_error_and_witness(wrap, c):
    rng = np.random.default_rng(9534)
    shape = (8, 7)
    h = .119
    S = np.array([1.19, .633, .132, .091, .02, .013, 0.])
    A = S/(1+np.sqrt(1+c))
    r2 = h*h*pair_squared(shape, wrap)
    for dt in (.018, .157, 5.):
        for mask in (0., .7):
            g = rng.normal(size=shape)
            g[rng.random(shape)<mask] = np.inf
            g[3,6] = .65
            sol = solve_ball(g, axial=A, width=S, h=h, gap2=c, dt=dt,
                             boundary='periodic' if wrap else 'box', policy=True)
            goal = brute(g, A, S, c, h, wrap)
            assert np.array_equal(np.isfinite(sol.values), np.isfinite(goal))
            finite = np.isfinite(goal)
            excess = sol.values[finite]-goal[finite]
            assert excess.min() >= -2e-13
            assert excess.max() <= (dt if c else 0.) + 2e-13
            assert np.array_equal(sol.terminal_indices>=0, finite)
            for k, s in enumerate(S[:-1]):
                w = sol.terminal_indices[...,k].ravel()
                use = np.flatnonzero(w>=0)
                rr = r2[use,w[use]]
                disc = s*s-c*rr
                assert (disc>0.).all()
                recomputed = A[k]+g.ravel()[w[use]]+rr/(s+np.sqrt(disc))
                assert_allclose(recomputed, sol.values[...,k].ravel()[use],
                                atol=2e-13, rtol=2e-13)


def test_grazing_and_sparse_target():
    g = np.full((13,13), np.inf)
    g[6,6] = 2.
    S = np.array([.5, .25, .125, .0625, 0.])
    A = S/(1+np.sqrt(2.))
    for dt in (2., .01):
        result = solve_ball(g, axial=A, width=S, gap2=1., h=.125, dt=dt)
        truth = brute(g, A, S, 1., .125, False)
        assert_allclose(result.values, truth, atol=3e-15)
        assert np.isinf(result.values[6,10,0])  # exactly tangent, not relaxed
        assert np.isfinite(result.values[6,9,0])
        assert np.sum(np.isfinite(result.values[...,3])) == 1


def test_needle_is_not_missed_by_a_coarse_clock():
    # A true cost arbitrarily close to grazing can enter and leave the
    # full ball between adjacent vertical point probes. Use half-lines.
    S = np.array([np.nextafter(.5, 1.), 0.])
    A = S/(1+np.sqrt(2.))
    g = np.array([[np.inf, .013]])
    result = solve_ball(g, axial=A, width=S, gap2=1., h=.5, dt=1.)
    assert np.isfinite(result.values[0,0,0])
    assert_allclose(result.values[0,0,0], A[0]+.013+.25/(S[0]+np.sqrt(S[0]**2-.25)))


@pytest.mark.parametrize('name', ('strong','critical'))
def test_two_well_continuum_error(name):
    J, n = 6, 31
    g = payoff(*grid(n))
    A, S, c = integrals(name, np.arange(J+1)/J)
    h, dt = 2/n, .03
    sol = solve_ball(g, axial=A, width=S, gap2=c, h=h, dt=dt, boundary='periodic')
    E = sol.values - exact_volume(name, J, n)
    assert E.min() >= -1e-12
    assert E.max() <= np.sqrt(2)*K*h+(dt if c else 0.)


def test_bad_geometry_is_rejected():
    kw = dict(axial=[1.,0.], width=[1.,0.], h=.125, gap2=1., dt=.02)
    g = np.ones((3,5))
    for bad in (dict(gap2=-1.), dict(width=[1,1]), dict(axial=[1.,1.,0.]),
                dict(width=[0.,0.]), dict(dt=0.), dict(boundary='obstacle')):
        with pytest.raises(ValueError):
            solve_ball(g, **(kw|bad))
    with pytest.raises(ValueError):
        solve_ball(g*np.inf, **kw)
