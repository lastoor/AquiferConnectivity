"""Independent checks of forward Randers path cost and optional reconstruction."""
import importlib.util
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator

from fmm_core.action_3d import path_action, path_action_bounds, refine_to_outlet

STRONG = dict(perp_ratio=.1, back_factor=10.)


def reference(wind, p, h, perp_ratio=.5, back_factor=2.):
    """Adaptive integration, directly evaluating trilinear wind (no Bernstein)."""
    axes = [np.arange(n)*s for n, s in zip(wind.shape[:3], h[::-1])]
    grid = RegularGridInterpolator(axes, wind)
    total = 0.
    for a, b in zip(p[:-1], p[1:]):
        v = b-a
        knots = [0., 1.]
        for x, delta, axis in zip(a, v, axes[::-1]):
            if delta != 0.:
                knots.extend(t for t in (axis-x)/delta if 0. < t < 1.)

        def cost(t):
            w = grid((a + t*v)[::-1])[0]
            s = np.linalg.norm(w)
            along = w@v/s
            across = np.linalg.norm(np.cross(v, w))/s
            return (np.hypot((back_factor+1.)*along/2., across/perp_ratio)
                    - (back_factor-1.)*along/2.)/s

        total += quad(cost, 0., 1., points=knots, epsabs=1.e-11, epsrel=1.e-11)[0]
    return total


class ActionTests(unittest.TestCase):
    def test_forward_backward_sideways_and_duplicate(self):
        wind = np.broadcast_to([2., 0., 0.], (2, 4, 6, 3))
        p = np.array([[0., 0., 1.], [5., 0., 1.], [5., 0., 1.],
                      [4., 0., 1.], [4., 3., 1.]])
        self.assertAlmostEqual(path_action(wind, p, **STRONG), (5.+10.+30.)/2.)
        self.assertEqual(path_action(wind, p[:1]), 0.)

    def test_piecewise_linear_speed_logarithm(self):
        speeds = np.array([1., .15, 4., .08, 2.])
        wind = np.zeros((2, 3, len(speeds), 3))
        wind[..., 0] = speeds
        spacing = (.75, 2., .25)
        p = np.array([[0., 1., .125], [3., 1., .125]])
        true = spacing[0]*np.sum(np.diff(np.log(speeds))/np.diff(speeds))
        assert_allclose(path_action(wind, p, spacing=spacing), true, rtol=2.e-12)
        assert_allclose(path_action(wind, p[::-1], spacing=spacing, **STRONG),
                        10.*true, rtol=2.e-12)

    def test_cubic_wind_reversals_physical_spacing(self):
        rng = np.random.default_rng(231)
        wind = rng.normal(size=(5, 6, 7, 3))
        wind[..., 0] = np.abs(wind[..., 0])+.2
        h = np.array([.8, 1.2, .35])
        p = h*np.array([[.1, .25, 3.], [4.1, 4., 3.8], [2.1, 2., 1.], [6., .1, 3.]])
        for metric in (STRONG, dict(perp_ratio=.9, back_factor=4.)):
            expected = reference(wind, p, h, **metric)
            computed = path_action(wind, p, spacing=h, order=16, **metric)
            assert_allclose(computed, expected, rtol=3.e-12)
            lo, hi = path_action_bounds(wind, p, spacing=h, **metric)
            self.assertLess(lo, expected)
            self.assertGreater(hi, expected)

    def test_bounds_on_analytic_field_with_changes_of_direction(self):
        # Vertices span different physical spacings, including a wall point.
        h = np.array([.3, .7, 1.1])
        x = np.arange(10)*h[0]
        wind = np.zeros((4, 6, len(x), 3))
        wind[..., 0] = .7+4.*x
        p = np.array([[0., 5., 3.], [8., 5., 3.], [8., 4., 3.], [1., 4., 3.]])*h
        expected = (np.log((.7+4.*x[8])/.7)/4. + 10.*h[1]/(.7+4.*x[8])
                    + 10.*np.log((.7+4.*x[8])/(.7+4.*x[1]))/4.)
        lo, hi = path_action_bounds(wind, p, spacing=h, **STRONG)
        self.assertLess(lo, expected)
        self.assertGreater(hi, expected)
        self.assertLess((hi-lo)/expected, 1.e-6)
        assert_allclose(path_action(wind, p, spacing=h, **STRONG), expected, rtol=2.e-12)

    def test_invalid_input_and_unsampled_stagnation(self):
        wind = np.zeros((2, 2, 2, 3))
        wind[..., 0] = [-1., 2.]  # zero at x=1/3, not at a Gauss point
        p = np.array([[0., .2, .8], [1., .2, .8]])
        with self.assertRaisesRegex(ValueError, "wind"):
            path_action(wind, p)
        wind[..., 0] = 1.
        for kw in (dict(perp_ratio=0.), dict(back_factor=.9), dict(order=0),
                   dict(spacing=[1., .1, 1.])):
            with self.assertRaises(ValueError):
                path_action(wind, p, **kw)


@unittest.skipIf(importlib.util.find_spec("numba") is None, "optional Numba not installed")
class ReconstructionTests(unittest.TestCase):
    def test_objective_gradient(self):
        from fmm_core._action_minimize import objective
        rng = np.random.default_rng(67)
        wind = np.array([2., .7, .2]) + .35*rng.normal(size=(5, 5, 5, 3))
        h = np.array([.65, .7, .4])
        # Avoid placing a quadrature node precisely on a grid face:
        # trilinear interpolation has one-sided derivatives there.
        p = h*np.array([[0., 1.3, 1.17], [1.1, .9, 2.9],
                        [2.3, 2., 3.], [2.1, 1.5, 2.], [4., 1.3, 2.8]])
        abc = (5.5, 10., 4.5)
        _, jac = objective(wind, h, p, *abc)
        for j in range(len(jac)):
            inc = np.zeros_like(p)
            inc[1+j//2, 1+j%2] = 1.e-6
            plus = objective(wind, h, p+inc, *abc)[0]
            minus = objective(wind, h, p-inc, *abc)[0]
            assert_allclose(jac[j], (plus-minus)/2.e-6, rtol=1.e-7, atol=5.e-8)

    def test_uniform_straight_optimal_and_first_hit(self):
        wind = np.broadcast_to([2., 0., 0.], (5, 5, 9, 3)).copy()
        p = np.array([[0., 1.25, 2.1], [8., 1.25, 2.1]])
        original = p.copy()
        exact = refine_to_outlet(wind, p, **STRONG)
        self.assertFalse(exact['accepted'])
        self.assertAlmostEqual(exact['action_time'], 4.)
        np.testing.assert_array_equal(p, original)
        for invalid in (p[::-1], np.concatenate([p, p])):
            with self.assertRaises(ValueError):
                refine_to_outlet(wind, invalid)

    def test_tube_escapes_flat_local_basin(self):
        # Uniform slow neighborhood of the raw trace: the continuous
        # optimizer alone has no gradient toward the faster distant strip.
        wind = np.zeros((3, 6, 41, 3))
        wind[..., 0] = 1.
        wind[:, 3:, :, 0] = 10.
        raw = np.array([[0., 1., 1.], [40., 1., 1.]])
        local = refine_to_outlet(wind, raw, tube_radius=0, **STRONG)
        self.assertFalse(local["accepted"])
        best = refine_to_outlet(wind, raw, **STRONG)
        self.assertEqual(best["initialization"], "tube")
        self.assertLess(best["action_time"], .5*local["action_time"])
        np.testing.assert_array_equal(raw[0], best["path_xyz"][0])

    def test_oblique_speed_exact_plane_solution(self):
        w = np.array([2., .7, -.2])
        wind = np.broadcast_to(w, (9, 9, 9, 3)).copy()
        p = np.array([[0., 2., 4.], [4., 1., 7.], [8., 2., 4.]])
        result = refine_to_outlet(wind, p, **STRONG)
        self.assertTrue(result['accepted'])
        q = result['path_xyz']
        np.testing.assert_array_equal(q[0], p[0])
        self.assertEqual(q[-1, 0], p[-1, 0])
        self.assertTrue(np.all((q >= 0.) & (q <= 8.)))
        # Unit F ball is a translated ellipsoid; maximize the x velocity.
        s, a, b, c = np.linalg.norm(w), 5.5, 10., 4.5
        u = w[0]/s
        D = a*a-c*c
        vmax = s*c*u/D + s*a*np.sqrt((1.-u*u)/(b*b)+u*u/D)/np.sqrt(D)
        assert_allclose(result['action_time'], 8./vmax, rtol=2.e-7)
        self.assertLess(result['quadrature_delta'], 1.e-10)
        self.assertLess(result['action_time'], result['raw_action_time'])


if __name__ == "__main__":
    unittest.main()
