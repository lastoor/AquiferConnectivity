"""Deterministic unit checks; no FlowSimulation installation or GPU required."""
import itertools
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import minimize

from fmm_core import FMASR3D, solve_conic_slab_3d
from fmm_core.fm_3d import _cube, _support_minimum


def uniform(shape=(3, 4, 6), velocity=(2., 0., 0.)):
    return np.broadcast_to(np.array(velocity, float), shape + (3,)).copy()


def mask(shape):
    source = np.zeros(shape, bool)
    source[..., -1] = True
    return source


class StaticTests(unittest.TestCase):
    def test_orientation_and_spacing(self):
        W = uniform()
        source = mask(W.shape[:-1])
        # Moving towards the plane is downstream. Moving away from that same
        # source is upstream and takes twice as long.
        for direction, factor in (("to_source", 1.), ("from_source", 2.)):
            solver = FMASR3D.from_velocity_field(W, spacing=(.5, .5, .5),
                                                 direction=direction)
            T = solver.solve(source)
            expected = np.arange(5, -1, -1) * .5 / 2 * factor
            assert_allclose(T, np.broadcast_to(expected, T.shape), atol=1e-13)
            self.assertEqual(solver.queue_used, "bucket")

    def test_coordinate_covariance(self):
        # Unequal spacing is physical (x,y,z) while array indices are z,y,x.
        W = uniform((4, 3, 3), (0., 0., 1.5))
        source = np.zeros(W.shape[:-1], bool)
        source[0] = True
        T = FMASR3D(W, spacing=(.5, .75, 1.), direction="from_source").solve(source)
        expected = np.arange(4)[:, None, None] / 1.5
        assert_allclose(T, np.broadcast_to(expected, T.shape), atol=1e-13)

    def test_heterogeneous_buckets_match_heap(self):
        W = uniform() + np.random.default_rng(1803).normal(0, .25, (3, 4, 6, 3))
        source = np.zeros(W.shape[:-1], bool)
        source[1, 1, 2] = True
        for iso in (False, True):
            fast = FMASR3D(W, isotropic_only=iso)
            self.assertEqual(fast.queue_used, "bucket")
            heap = FMASR3D(W, isotropic_only=iso, queue="heap")
            assert_allclose(fast.solve(source), heap.solve(source), atol=1e-12, rtol=1e-12)
            self.assertGreater(fast.bucket_width, 0)
        W[0, 0, 0] *= 1e-8
        self.assertEqual(FMASR3D(W).queue_used, "heap")

    def test_isotropic_escape(self):
        W = uniform((3, 3, 3), (0., 1., 0.))
        solver = FMASR3D(W, isotropic_only=True)
        T = solver.solve_escape_time()
        z, y, x = np.indices(T.shape)
        assert_allclose(T, np.minimum.reduce([x+1, y+1, z+1, 3-x, 3-y, 3-z]))

    def test_interior_triangle_is_used(self):
        # Directions (1,0,0), (1,1,0), (1,1,1) on the x=1 face. Choose
        # labels enforcing an interior optimum at their centroid. This
        # distinguishes a triangular update from three edge-only updates.
        vertices = np.array([[1., 0., 0.], [1., 1., 0.], [1., 1., 1.]])
        direction = vertices.mean(axis=0)
        direction /= np.linalg.norm(direction)
        labels = 3. - vertices @ direction
        value = _support_minimum(vertices[None], labels[None], uniform((1, 1, 1),
                                  (1., 0., 0.)).reshape(1, 3), np.ones(1), 1., 1., 0.)
        assert_allclose(value, [3.], atol=1e-13)
        self.assertGreater((np.linalg.norm(vertices, axis=1) + labels).min(), 3.)

    def test_face_oracle_against_independent_constrained_minimum(self):
        rng = np.random.default_rng(2212)
        fan = _cube(2)
        for _ in range(25):
            vertices = fan[rng.integers(len(fan))] * np.array([.7, .9, 1.1])
            labels = rng.uniform(.1, 1., size=3)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            speed = rng.uniform(.7, 2.)
            a, b, drift = 1.5, 2., .5

            def objective(w):
                p = w @ vertices
                cost = np.sqrt(b*b*(p @ p) + (a*a - b*b)*(p @ axis)**2)
                return (cost - drift * (p @ axis)) / speed + w @ labels

            opt = minimize(objective, [1/3]*3, method="SLSQP",
                           constraints={"type": "eq", "fun": lambda w: w.sum() - 1.},
                           bounds=[(0., 1.)]*3, options={"ftol": 1e-13})
            self.assertTrue(opt.success)
            candidates = []
            for n in (1, 2, 3):
                for support in itertools.combinations(range(3), n):
                    idx = list(support)
                    value = _support_minimum(vertices[idx][None], labels[idx][None],
                                             axis[None], np.array([speed]), a, b, drift)
                    candidates.append(value[0])
            self.assertAlmostEqual(min(candidates), opt.fun, places=9)

    def test_validation(self):
        W = uniform()
        with self.assertRaises(ValueError):
            FMASR3D(W, max_radius=1, perp_ratio=.1, back_factor=10.)
        with self.assertRaises(ValueError):
            FMASR3D(W, spacing=(1., 0., 1.))
        with self.assertRaises(ValueError):
            FMASR3D(W).solve(np.zeros(W.shape[:-1]))
        with self.assertRaises(ValueError):
            FMASR3D(np.zeros_like(W))
        self.assertTrue(np.isfinite(FMASR3D(np.zeros_like(W), min_speed=.1)
                                    .solve(mask(W.shape[:-1]))).all())


class SlabTests(unittest.TestCase):
    def test_axial_strong_critical_and_advective(self):
        W = uniform()
        for speed in (0., .25, 2.):
            T = solve_conic_slab_3d(W, spacing=(.5, 1., .75), self_speed=speed)
            expected = np.arange(5, -1, -1) * .5 / (2. + speed)
            assert_allclose(T, np.broadcast_to(expected, T.shape), atol=1e-13)

    def test_oblique_affine_terminal(self):
        W = uniform((11, 13, 5), (2., .6, -.4))
        z, y = np.indices(W.shape[:2])
        g = 1.1*y - .21*z
        T = solve_conic_slab_3d(W, spacing=(.5, .6, .8), terminal=g)
        # Start at y-index 5, z-index 5, traverse 2 units of x in 1 time.
        self.assertAlmostEqual(T[5, 5, 0], 1. + 1.1*6 - .21*4.5, places=12)

    def test_rejection_is_discrete_not_physical(self):
        W = uniform((1, 3, 5), (1., .1, 0.))
        # Actual drift = .4, inside [0,2]; a branch of the interpolation
        # chain reaches the top wall and cannot continue with positive dy.
        self.assertTrue(np.isinf(solve_conic_slab_3d(W)[0, 0, 0]))
        for boundary in ("edge", "periodic"):
            T = solve_conic_slab_3d(W, boundary=boundary)
            assert_allclose(T[..., 0], 4.)

    def test_no_reverse_progress(self):
        W = uniform()
        with self.assertRaises(ValueError):
            solve_conic_slab_3d(W, self_speed=2.1)
        W[0, 0, 0, 0] = -1.
        with self.assertRaises(ValueError):
            solve_conic_slab_3d(W)


if __name__ == "__main__":
    unittest.main()
