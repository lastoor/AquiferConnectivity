"""Check every compiled label on small domains and known characteristics."""
import importlib.util
import unittest

import numpy as np
from numpy.testing import assert_allclose

from fmm_core import FMASR3D, trace_to_outlet
from fmm_core.fm_3d import _certificate, _cube


@unittest.skipIf(importlib.util.find_spec("numba") is None, "optional Numba not installed")
class PolicyTests(unittest.TestCase):
    def test_compiled_values_match_original(self):
        rng = np.random.default_rng(9)
        wind = rng.normal(size=(6, 5, 7, 3)) + [1., 0., 0.]
        mask = np.zeros(wind.shape[:-1], bool)
        mask[2, 2, 3] = True
        for iso in (False, True):
            for direction in ("to_source", "from_source"):
                solver = FMASR3D(wind, direction=direction, isotropic_only=iso,
                                 spacing=(1., 1.05, .95), queue="heap")
                T, policy = solver.solve_with_policy(mask)
                assert_allclose(T, solver.solve(mask), atol=1.e-11, rtol=1.e-11)
                assert_allclose(np.linalg.norm(policy, axis=3), ~mask, atol=1.e-13)
        with self.assertRaises(ValueError):
            solver.solve_with_policy(np.zeros_like(mask))

    def test_tenfold_metric_complete_simplex(self):
        rng = np.random.default_rng(43415)
        wind = rng.normal(size=(6, 5, 7, 3)) + [.7, 0., 0.]
        out = np.zeros(wind.shape[:-1], bool)
        out[..., -1] = True
        solver = FMASR3D(wind, direction="to_source",
                         perp_ratio=.1, back_factor=10.)
        self.assertEqual(solver.radius, 4)
        self.assertEqual(solver.face_count, 768)
        T, policy = solver.solve_with_policy(out)
        assert_allclose(T, solver.solve(out), atol=1.e-11, rtol=1.e-11)
        assert_allclose(np.linalg.norm(policy, axis=-1), ~out, atol=1.e-14)

    def test_uniform_flow(self):
        wind = np.broadcast_to([2., 0., 0.], (4, 5, 11, 3))
        mask = np.zeros(wind.shape[:-1], bool)
        mask[..., -1] = True
        spacing = (.5, .5, .5)
        solver = FMASR3D(wind, direction="to_source", spacing=spacing)
        T, policy = solver.solve_with_policy(mask)
        assert_allclose(T[..., 0], 2.5, atol=1.e-12)
        path = trace_to_outlet(policy, (0., .4, .7), spacing=spacing)
        assert_allclose(path[-1], [5., .4, .7], atol=1.e-12)
        assert_allclose(path[:, 1:], np.broadcast_to([.4, .7], path[:, 1:].shape))
        with self.assertRaises(RuntimeError):
            trace_to_outlet(policy, (0., .4, .7), spacing=spacing, max_steps=1)

    def test_oblique_plane_characteristic(self):
        # For F(v)=(sqrt(a²v_parallel²+b²|v_perp|²)-c v_parallel)/s,
        # F(v)<=1 is an ellipsoid with center s*c*e/D, D=a²-c².
        # Maximize x velocity on it. In general this analytic direction
        # is parallel neither to -grad(T) nor to the Darcy velocity.
        w = np.array([2., .6, -.3])
        s = np.linalg.norm(w)
        e = w/s
        a, b, c = 1.5, 2., .5
        D = a*a-c*c
        inv = np.eye(3)/b**2 + (1./D-1./b**2)*np.outer(e, e)
        n = np.array([1., 0., 0.])
        v = s*c/D*e + s*a/np.sqrt(D)*(inv@n)/np.sqrt(n@inv@n)
        shape = (25, 28, 17)
        solver = FMASR3D(np.broadcast_to(w, shape+(3,)), direction="to_source")
        mask = np.zeros(shape, bool)
        mask[..., -1] = True
        T, policy = solver.solve_with_policy(mask)
        start = np.array([0., 4., 12.])
        path = trace_to_outlet(policy, start)
        ref = 16./v[0]
        assert_allclose(policy[12, 4, 0], v/np.linalg.norm(v), atol=1.e-6)
        # Truncation at the target plane limits the final partial stencil.
        self.assertLess(np.linalg.norm(path[-1] - (start+ref*v)), .3)
        self.assertLess(abs(T[12, 4, 0]/ref-1.), .0026)


class TraceTests(unittest.TestCase):
    def test_tenfold_uniform_certificate(self):
        # Cover every face and test multiple (spatially unrestricted) axes
        # and interior directions against the quantitative analytic bound.
        rng = np.random.default_rng(912)
        alpha, beta, drift = 5.5, 10., 4.5
        spacing = np.ones(3)
        faces = _cube(4).astype(float)
        gap = _certificate(faces, spacing, alpha, beta, drift, 1.)
        self.assertGreater(gap, 0.02)
        self.assertLess(_certificate(_cube(3), spacing, alpha, beta, drift, 1.), 0.)
        for repeat in range(40):
            axis = rng.normal(size=(len(faces), 3))
            axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
            weights = rng.dirichlet([.4, .4, .4], len(faces))
            w = np.einsum("ij,ijk->ik", weights, faces)
            d = (alpha**2-beta**2)*np.einsum("ij,ij->i", axis, w)
            mw = beta**2*w + d[:, None]*axis
            grad = mw/np.sqrt(np.einsum("ij,ij->i", mw, w))[:, None] - drift*axis
            np.testing.assert_array_less(.999*gap, np.einsum("ik,ijk->ij", grad, faces))

    def test_invalid_policy_or_origin(self):
        zero = np.zeros((4, 5, 8, 3))
        with self.assertRaises(RuntimeError):
            trace_to_outlet(zero, (0., 1., 2.))
        with self.assertRaises(ValueError):
            trace_to_outlet(zero, (0., 1., 4.))
        with self.assertRaises(ValueError):
            trace_to_outlet(np.ones_like(zero), (0., 1., 2.))
        with self.assertRaises(ValueError):
            trace_to_outlet(zero, (0., 1., 2.), step=0.)


if __name__ == "__main__":
    unittest.main()
