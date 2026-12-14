"""Independent geometry, optimization, and regression checks for aligned.py."""
import math
import os

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize

from aligned import _cell, point_time, solve_aligned
from reference import (PROFILES, bounds, coefficients, exact_volume, grid, hinge_center,
                       integrals, manufactured, mix_c, mix_r, payoff)


def test_strict_grazing_and_critical():
    a, s, _ = integrals('strong', 0.)
    radii = [0., np.nextafter(s, 0.), s, np.nextafter(s, np.inf)]
    strict = point_time(radii, a, s, 1.)
    closed = point_time(radii, a, s, 1., relaxed=True)
    assert np.isfinite(strict).tolist() == [True, True, False, False]
    assert np.isfinite(closed).tolist() == [True, True, True, False]
    assert_allclose([closed[2], strict[0]], [a+s, a], atol=1e-15)
    assert_allclose(point_time(9., .75, s, 0.), .75+81/(2*s))
    assert_allclose(point_time([0., 1.], 0., 0., 0.), [0., np.inf])
    with pytest.raises(ValueError):
        point_time(-1., 1., 1., 1.)


@pytest.mark.parametrize('lam', (0., 1., 3.7))
def test_steering_integral_and_fast_branch(lam):
    # Arbitrary non-monotone speed not used in reference.py.
    def speed(x):
        return 1.3 + .5*math.sin(7*x) + .15*math.cos(10*x)
    def zero_time(x):
        a = speed(x)
        return 1/(math.sqrt(a*a+lam)+a)
    A = quad(zero_time, 0., 1., epsabs=1e-13)[0]
    S = quad(speed, 0., 1., epsabs=1e-13)[0]
    for frac in (.12, .6, .97):
        r = frac*S/math.sqrt(lam) if lam else 3*frac*S
        def integrand(x):
            a = speed(x)
            w = math.sqrt(a*a+lam)
            v = np.array([1., .6*r*a/S, -.8*r*a/S])
            # Independent solve of quadratic c*t²-2wt+1+|slope|²=0.
            t = v@v/(w+math.sqrt(max(0., w*w-lam*(v@v))))
            world = v/t
            u = (world-np.array([w, 0., 0.]))/a
            assert abs(np.linalg.norm(u)-1.) < 3e-13
            assert world@u > 0.
            return t
        elapsed = quad(integrand, 0., 1., epsabs=1e-13)[0]
        assert_allclose(elapsed, point_time(r, A, S, lam), atol=1e-12, rtol=1e-12)


def test_mixed_reference_independent_quadrature():
    for x in (0., .15, .5, .82, 1.):
        for p in (.02, .5, 1.35, 8.):
            s = quad(lambda t: p/math.sqrt(1+(p*max(0., 2*t-1))**2), x, 1.,
                     points=[.5], epsabs=1e-13)[0]
            c = quad(lambda t: p*p/(1+math.sqrt(1+(p*max(0., 2*t-1))**2)), x, 1.,
                     points=[.5], epsabs=1e-13)[0]
            assert_allclose([mix_c(p,x), mix_r(p,x)], [c, s], atol=1e-12, rtol=1e-12)


def _triangle_dual(d, values, a, lam):
    # Fenchel lower bound, maximized independently of the geometric case split.
    # The returned p gives a valid lower bound even without the optimizer flag.
    def obj(r):
        pp = r[:2]@r[:2]
        s = math.sqrt(1+lam*pp)
        return a*pp/(1+s)-r[2], np.r_[a*r[:2]/s, -1.]
    constraints = dict(type='ineq', fun=lambda r: values+d@r[:2]-r[2],
                       jac=lambda r: np.column_stack([d, -np.ones(3)]))
    result = minimize(obj, [0., 0., values.min()], method='SLSQP', jac=True,
                      constraints=constraints, options={'ftol': 1e-13, 'maxiter': 200})
    p = result.x[:2]
    return (values+d@p).min() - a*(p@p)/(1+math.sqrt(1+lam*(p@p)))


def test_cells_against_independent_convex_duals():
    rng = np.random.default_rng(32187)
    for lam in (0., .6, 1.5):
        for _ in range(30):
            a, h = 1.15, .24
            y, z = rng.integers(-2, 2, 2)*h
            heights = rng.normal(0., .3, 4)
            d = np.array([[y,z], [y+h,z], [y,z+h], [y+h,z+h]])
            dual = min(_triangle_dual(d[idx], heights[idx], a, lam)
                       for idx in ([0,1,2], [1,2,3]))
            val, yy, zz = _cell((np.inf, 0., 0.), y, z, h, *heights, a, lam)
            s, t = (yy-y)/h, (zz-z)/h
            assert min(s, t, 1-s, 1-t) >= -1e-13
            weights = ([1-s-t, s, t, 0.] if s+t <= 1. else [0., 1.-t, 1.-s, s+t-1])
            r2 = yy*yy+zz*zz
            primal = heights@weights+r2/(a+math.sqrt(a*a-lam*r2))
            assert abs(primal-val) < 1e-12
            assert -1e-11 < val-dual < 3e-7


def test_cell_intersects_grazing():
    # A vertical edge intersects the cone in its interior but both vertices
    # are outside. Projecting only to feasible mesh vertices would miss it.
    v, y, z = _cell((np.inf,0.,0.), .9,-.5,1., 0.,1.,0.,1., 1.,1.)
    assert_allclose([y,z,v], [.9,0.,1.-math.sqrt(.19)], atol=1e-12)
    assert np.isinf(_cell((np.inf,0.,0.),1.,-.5,1., 0.,1.,0.,1.,1.,1.)[0])


@pytest.mark.parametrize('boundary', ('periodic', 'box'))
def test_pruning_and_monotonicity(boundary):
    rng = np.random.default_rng(125)
    for nz, ny in ((3, 4), (6,5), (7,8)):
        g = .1*rng.normal(size=(nz,ny))
        shape = (nz,ny,4)
        a = rng.uniform(.3, 1.7, shape)
        w = a+np.maximum(0., rng.normal(size=shape))
        opts = dict(dx=.27, h=.13, boundary=boundary)
        S = solve_aligned(g, w, a, policy=True, **opts)
        full = solve_aligned(g, w, a, prune=False, **opts)
        assert S.cells <= full.cells
        assert_allclose(S.values, full.values, atol=1e-13, rtol=1e-13)
        raised = solve_aligned(g+rng.uniform(0., .1, g.shape), w, a, **opts)
        assert np.all(raised.values >= S.values - 1e-13)
        assert np.all(raised.values <= S.values + .1 + 1e-13)
        D = S.displacements
        assert ((w*w-a*a)*np.sum(D*D, axis=-1) < (a*opts['dx'])**2).all()
        if boundary == 'box':
            for coord, size, axis in ((0,ny,1), (1,nz,0)):
                endpoint = np.indices(shape)[axis] + D[..., coord]/opts['h']
                assert endpoint.min() > -1e-12 and endpoint.max() < size-1+1e-12


def test_smooth_manufactured_value_against_ode():
    # Recover gradients numerically; integrate the minimizing physical ray
    # to the downstream section. The reference ignores all sampled grids.
    for y0, z0 in ((.237, -.327), (-.94, .935), (.721, .093)):
        def ode(x, state):
            y, z, _ = state
            w, a, _ = manufactured(x, y, z)
            def u(t, v, r):
                return manufactured(t, v, r)[2]
            e = 1.e-5
            grad = np.array([u(x+e,y,z)-u(x-e,y,z), u(x,y+e,z)-u(x,y-e,z),
                             u(x,y,z+e)-u(x,y,z-e)])/(2*e)
            direction = -grad/np.linalg.norm(grad)
            v = np.array([w,0.,0.])+a*direction
            assert v[0] > 0 and v@direction > 0
            assert abs(1+v@grad) < 2e-8
            return [v[1]/v[0], v[2]/v[0], 1/v[0]]
        sol = solve_ivp(ode, (0.,1.), (y0,z0,0.), rtol=1e-10, atol=1e-12,
                        max_step=.02, method='DOP853')
        assert sol.success
        y, z, t = sol.y[:, -1]
        assert abs(t+manufactured(1., y, z)[2]-manufactured(0., y0, z0)[2]) < 2e-9


@pytest.mark.parametrize('name', PROFILES)
def test_periodic_convergence(name):
    errors = []
    for J in (4, 8):
        n = 4*J
        g = payoff(*grid(n))
        w, a = coefficients(name, np.arange(J)/J)
        T = solve_aligned(g, w, a, dx=1/J, h=2/n).values
        errors.append(abs(T-exact_volume(name, J, n)).max())
        assert errors[-1] <= sum(bounds(name, J, n, midpoint=False))
    assert errors[-1] < .8*errors[0]


def test_invalid_inputs():
    g = np.zeros((3,4))
    with pytest.raises(ValueError):
        solve_aligned(g, [.5], [1.], dx=1., h=1.)
    with pytest.raises(ValueError):
        solve_aligned(g, [1.], [0.], dx=1., h=1.)
    with pytest.raises(ValueError):
        solve_aligned(g, [1.], [1.], dx=0., h=1.)
    with pytest.raises(ValueError):
        solve_aligned(g, [1.], [1.], dx=1., h=1., boundary='edge')
    with pytest.raises(ValueError):
        solve_aligned(g+np.inf, [1.], [1.], dx=1., h=1.)


def test_production_active_branch():
    if not os.getenv('ALG'):
        pytest.skip('Set ALG to the pinned Algorithm directory for this integration test')
    from benchmark import control_sweep, load_solver, layer_sweep
    solver, _ = load_solver(os.environ['ALG'])
    rows = control_sweep(solver, True)
    assert max(abs(r['value']-r['direct_sampled']) for r in rows) < 1e-13
    assert rows[-1]['control_abs'] < rows[0]['control_abs']
    assert rows[-1]['total_abs'] > rows[0]['total_abs']  # cancellation at coarse Q
    data = layer_sweep(True)
    assert_allclose(hinge_center(), 2.311228203166767)
    assert max(r['solve_defect'] for r in data) < 1e-13
