"""Check local cone certificates, the sparse hierarchy and the actual policy."""
import importlib.util
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize

from fmm_core import FMASR3D
from fmm_core.fm_3d import _local_failures


STRONG = dict(stencil="adaptive", back_factor=10., perp_ratio=.1)


def outlet(shape):
    source = np.zeros(shape, bool)
    source[..., -1] = True
    return source


class CoverTests(unittest.TestCase):
    def test_nonlocal_pairwise_trap(self):
        # B has diagonal 1 and off-diagonal -1/4. All six off-diagonal
        # axis tests are positive, but the first supporting derivative is
        # negative at the interior direction (1,6,6). A pairwise-only
        # F-acuteness test would incorrectly certify this face.
        a, b, c = np.sqrt(.5), np.sqrt(1.25), -15*np.sqrt(3.)/56
        e = np.ones(3)/np.sqrt(3.)
        B = b*b*np.eye(3) + (a*a-b*b)*np.outer(e, e)
        self.assertGreater((B - c*e).min(), 0.)
        v = np.array([1., 6., 6.])
        self.assertLess((B@v/np.sqrt(v@B@v) - c*e)[0], 0.)
        self.assertTrue(_local_failures(np.eye(3), np.zeros(3), e[None],
                                        a, b, c, .001)[0])

    def test_complete_local_fans_and_causal_gap(self):
        rng = np.random.default_rng(104)
        W = rng.normal(size=(2, 3, 4, 3))
        probes = rng.normal(size=(129, 3))
        for direction in ("to_source", "from_source"):
            solver = FMASR3D(W, direction=direction, **STRONG)
            stats = solver.stencil_stats
            self.assertEqual(stats["fallback_nodes"], 0)
            self.assertLess(stats["mean_faces"], 100.)
            self.assertLess(stats["max_ray_length"], 4.59)
            self.assertGreater(stats["distinct_fans"], 1)
            counts = []
            for node in np.ndindex(W.shape[:3]):
                faces = solver.faces_at(node)
                counts.append(len(faces))
                # Integer mediant subdivision preserves unimodularity.
                assert_allclose(abs(np.linalg.det(faces)), 1., atol=1.e-13)
                # A probe away from seams is in exactly one triangle cone.
                coeff = probes @ np.linalg.inv(faces)
                assert_array_equal((coeff > 0).all(axis=2).sum(axis=0), 1)
                # Independently verify the full transformed angle margin
                # for both signs of the drift and every local face.
                e = solver.axis[node]
                B = 100*np.eye(3) + (5.5**2 - 100)*np.outer(e, e)
                gram = faces @ B @ faces.transpose(0, 2, 1)
                lengths = np.sqrt(gram.diagonal(axis1=1, axis2=2))
                scaled = gram / lengths[:, None, :]
                lower = scaled.min(axis=2) - np.maximum(solver.drift*(faces@e), 0.)
                self.assertGreaterEqual(lower.min()/solver.speed[node], stats["min_gap"])
                for _ in range(4):
                    weights = rng.dirichlet([.25, .5, .75], len(faces))
                    v = np.einsum("ij,ijk->ik", weights, faces)
                    Bv = v @ B
                    grad = Bv/np.sqrt((v*Bv).sum(axis=1))[:, None] - solver.drift*e
                    gap = np.einsum("ik,ijk->ij", grad, faces)/solver.speed[node]
                    self.assertGreaterEqual(gap.min(), stats["min_gap"])
            self.assertEqual(max(counts), solver.face_count)
            self.assertAlmostEqual(np.mean(counts), stats["mean_faces"])

    def test_uniform_fallback_requires_certificate(self):
        W = np.broadcast_to([1., .1, .02], (2, 3, 4, 3))
        with self.assertRaises(ValueError):
            FMASR3D(W, stencil="unknown")
        with self.assertRaisesRegex(ValueError, "cannot certify"):
            FMASR3D(W, max_radius=3, **STRONG)
        # Unequal spacing: the mediant hierarchy exceeds the budget;
        # an orientation-independent 5-cube is still certified.
        opts = dict(back_factor=9., perp_ratio=1./9., spacing=(1., 1., .75),
                    max_radius=5)
        fallback = FMASR3D(W, stencil="adaptive", **opts)
        original = FMASR3D(W, **opts)
        self.assertEqual(fallback.stencil_stats["fallback_nodes"], 24)
        assert_array_equal(fallback.faces_at((0, 0, 0)), original.faces_at((0, 0, 0)))
        target = outlet(W.shape[:-1])
        assert_array_equal(fallback.solve(target), original.solve(target))

    def test_adaptive_dense_buckets_are_really_used(self):
        W = np.random.default_rng(13).normal(size=(4, 6, 5, 3))
        W /= np.linalg.norm(W, axis=3, keepdims=True)
        W *= np.linspace(.75, 1.25, 5)[None, None, :, None]
        opts = dict(stencil="adaptive", isotropic_only=True)
        dense = FMASR3D(W, queue="bucket", **opts)
        heap = FMASR3D(W, queue="heap", **opts)
        self.assertEqual(dense.queue_used, "bucket")
        self.assertEqual(heap.queue_used, "heap")
        self.assertEqual(dense.stencil_stats["distinct_fans"], 1)
        with self.assertRaises(ValueError):
            dense.faces_at((0, 1))
        with self.assertRaises(IndexError):
            dense.faces_at((0, 9, 0))
        target = np.zeros(W.shape[:-1], bool)
        target[1, 3, 2] = True
        assert_allclose(dense.solve(target), heap.solve(target), atol=1.e-12)


@unittest.skipIf(importlib.util.find_spec("numba") is None, "optional Numba not installed")
class AdaptivePolicyTests(unittest.TestCase):
    def test_reference_and_compiled_agree(self):
        rng = np.random.default_rng(924)
        W = rng.normal(size=(4, 5, 6, 3))
        source = np.zeros(W.shape[:-1], bool)
        source[1, 3, 4] = source[3, 0, 2] = True
        for direction in ("to_source", "from_source"):
            solver = FMASR3D(W, direction=direction, **STRONG)
            T, P = solver.solve_with_policy(source)
            assert_allclose(T, solver.solve(source), rtol=2.e-12, atol=2.e-12)
            assert_allclose(np.linalg.norm(P, axis=3), ~source, atol=5.e-14)
            jumps = solver.last_step_length
            assert_array_equal(jumps[source], 0.)
            self.assertGreater(jumps[~source].min(), 0.)
            self.assertLessEqual(jumps.max(), solver.stencil_stats["max_ray_length"])
            other = FMASR3D(-W, direction=("from_source" if direction == "to_source"
                                          else "to_source"), **STRONG)
            assert_allclose(T, other.solve_with_policy(source)[0], atol=2.e-12)

    def test_direct_continuous_bellman_minimum(self):
        # Re-optimize every face at an interior and a truncated-boundary
        # node directly. Neither the march's incidence arrays, acceptance
        # order, nor either analytic face solver enters this check.
        rng = np.random.default_rng(440)
        W = rng.normal(size=(9, 9, 9, 3)) + [1., .2, -.1]
        solver = FMASR3D(W, direction="to_source", **STRONG)
        T, _ = solver.solve_with_policy(outlet(W.shape[:-1]))
        for node in ((4, 4, 4), (0, 3, 0)):
            e, speed = solver.axis[node], solver.speed[node]
            best = np.inf
            for face in solver.faces_at(node):
                ix = node + face[:, ::-1]
                inside = ((ix >= 0) & (ix < T.shape)).all(axis=1)
                if not inside.any():
                    continue
                labels = T[tuple(ix[inside].T)]
                off = face[inside]

                def objective(weights):
                    v = weights @ off
                    p = v@e
                    cost = np.hypot(5.5*p, 10*np.linalg.norm(v-p*e)) - 4.5*p
                    return cost/speed + labels@weights

                n = len(labels)
                if n == 1:
                    best = min(best, objective(np.ones(n)))
                else:
                    opt = minimize(objective, np.full(n, 1./n), method="SLSQP",
                                   constraints={"type": "eq",
                                                "fun": lambda w: w.sum()-1.},
                                   bounds=[(0., 1.)]*n,
                                   options={"ftol": 1.e-11, "maxiter": 150})
                    self.assertTrue(opt.success, opt.message)
                    best = min(best, opt.fun)
            self.assertAlmostEqual(best, T[node], places=8)

    def test_varying_speed_and_direction_manufactured_plane(self):
        # Choose speed so support_{F<=1}(e_x)=1 pointwise. Then T=L-x:
        # no admissible curve advances x faster, and the velocity below
        # realizes the bound. Turn tilt off in a four-cell wall/outlet
        # collar so the optimal cone never needs an exterior neighbor.
        z, y, x = np.indices((14, 15, 16), dtype=float)
        envelope = np.ones_like(x)
        for d in (z, 13-z, y, 14-y, 15-x):
            t = np.clip((d-3.)/3., 0., 1.)
            envelope *= t*t*(3.-2.*t)
        e = np.stack([np.ones_like(x), .65*envelope*np.cos(.7*x),
                      .45*envelope*np.sin(.8*y)], axis=-1)
        e /= np.linalg.norm(e, axis=-1, keepdims=True)
        a, b, c, D = 5.5, 10., 4.5, 10.
        inv_n = np.array([1., 0., 0.])/b**2 + (1./D-1./b**2)*e[..., :1]*e
        v = c/D*e + (a/np.sqrt(D))*inv_n/np.sqrt(inv_n[..., :1])
        W = e/v[..., :1]
        self.assertGreater(np.ptp(np.linalg.norm(W, axis=-1)), .1)
        solver = FMASR3D(W, direction="to_source", **STRONG)
        source = outlet(x.shape)
        T, policy = solver.solve_with_policy(source)
        assert_allclose(T, 15.-x, rtol=0., atol=2.e-12)
        exact = v/np.linalg.norm(v, axis=-1, keepdims=True)
        exact[source] = 0.
        assert_allclose(policy, exact, rtol=0., atol=2.e-8)


if __name__ == "__main__":
    unittest.main()
