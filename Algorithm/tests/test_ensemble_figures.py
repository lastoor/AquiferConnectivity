"""Geometric and constitutive checks for the 3D validation figures."""
import unittest

import numpy as np

try:
    from validation3d.ensemble_figures import Parameters, path_metrics, randers_direction_cost
except ImportError as exc:
    if exc.name != "matplotlib":
        raise
    raise unittest.SkipTest("Matplotlib is optional outside figure generation") from exc


class EnsembleFigureTests(unittest.TestCase):
    def test_hausdorff_for_parallel_routes(self):
        a = np.array([[0., 0., 0.], [0., 0., 0.], [100., 0., 0.]])
        same = path_metrics(a, a)
        self.assertEqual(same["hausdorff_cells"], 0.)
        offset = path_metrics(a, a + [0., 3., 4.])
        for name in ("inlet_cells", "outlet_cells", "hausdorff_cells",
                     "mean_nearest_cells", "equal_arc_rms_cells"):
            self.assertAlmostEqual(offset[name], 5.)

    def test_reversal_does_not_invalidate_spatial_distance(self):
        a = np.column_stack(([0., 40., 30., 100.], np.zeros((4, 2))))
        b = np.column_stack(([0., 100.], np.zeros((2, 2))))
        info = path_metrics(a, b)
        self.assertLessEqual(info["hausdorff_cells"], .0100000001)
        self.assertEqual(info["particle_x_backtrack_cells"], 10.)
        self.assertEqual(info["finsler_x_backtrack_cells"], 0.)

    def test_10x_cost_and_ellipse(self):
        setting = Parameters(1.5, 1.8, .1, 10.)
        d = randers_direction_cost(np.radians([0., 90., 180.]), setting)
        np.testing.assert_allclose(d, [1., 10., 10.], atol=1e-12)
        theta = np.linspace(0., 2*np.pi, 361)
        slowness = randers_direction_cost(theta, setting)
        u, v = np.cos(theta) / slowness, np.sin(theta) / slowness
        np.testing.assert_allclose(10.*(u-.45)**2 + 100.*v**2, 5.5**2/10., atol=1e-12)


if __name__ == "__main__":
    unittest.main()
