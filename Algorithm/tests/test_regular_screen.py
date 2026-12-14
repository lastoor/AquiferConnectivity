"""Selection must not consult the reference trajectory, even on a hostile map."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import pdist

from validation3d import regular_screen as screen


class ScreeningTests(unittest.TestCase):
    def test_midpoints_coordinates_and_rank(self):
        z, y = np.mgrid[:4, :6]
        scores = screen.midpoint_scores(2. + 3*z + 4*y - .2*z*y)
        z, y = (np.mgrid[:24, :40] + .5)/8
        np.testing.assert_allclose(scores, 2. + 3*z + 4*y - .2*z*y)
        spacing = np.array([3., 4., 2.])
        start = screen.positions(np.array([[7, 1]]), spacing)[0]
        np.testing.assert_allclose(start, [0., .75, 1.875])
        rank, idx = screen.winner_rank(np.ones_like(scores), start, spacing)
        self.assertEqual(idx, (7, 1))
        self.assertEqual(rank, 7*40 + 2)
        with self.assertRaises(AssertionError):
            screen.winner_rank(scores, start + [0., .1, 0.], spacing)

    def test_separation_includes_exactly_five(self):
        scores = np.ones((8, 9))
        scores[0, 0] = -3
        scores[3, 3] = -2
        scores[3, 4] = -1
        chosen = screen.separated(scores, 5, count=2)
        np.testing.assert_array_equal(chosen, [[0, 0], [3, 4]])
        self.assertEqual(scores[0, 0], -3)
        with self.assertRaises(ValueError):
            screen.separated(scores, 5, count=20)

    def test_sobol_coverage_at_every_budget(self):
        extent = np.array([640, 480])
        points = screen.sobol_indices(extent, n=3)
        np.testing.assert_array_equal(points[0], screen.sobol_indices(extent, n=1)[0])
        for design in points:
            for n in screen.BUDGETS:
                strata = design[:n] * int(np.sqrt(n)) // extent
                self.assertEqual(len(np.unique(strata, axis=0)), n)

    def test_reference_cannot_choose_shortlist(self):
        # FM predicts increasing time with y,z, but this synthetic passive
        # problem has exactly the opposite ranking.
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            n = 40
            a = np.arange(n+1)
            np.savez(d/"flow_5.npz", seed=5, spacing=np.ones(3), x_faces=[0., 1.],
                     y_faces=a, z_faces=a, vx=np.ones((n, n, 2)), vy=0, vz=0)
            np.savez(d/"fm_5.npz", seed=5, T_inlet=1+a[:, None]+a)
            x = (np.arange(n*8)+.5)/8
            grid = 84-x[:, None]-x
            np.savez(d/"grid8_5.npz", seed=5, y=x, z=x, travel_time=grid,
                     status=np.zeros_like(grid, dtype=int))
            np.savez(d/"pt_5.npz", seed=5, grid_factors=[8], grid_counts=[grid.size],
                     grid_times=[grid.min()], grid_winners_xyz=[[0., x[-1], x[-1]]],
                     fastest_path_xyz=[[0., 39.99, 39.99]], fastest_path_time=[4.02])
            np.savez(d/"challenge16_5.npz", seed=5, grid_factors=[16], grid_counts=[4*grid.size],
                     fastest_path_xyz=[[0., 39.995, 39.995]], fastest_path_time=[4.01])
            with patch.object(screen, "replay", lambda case, xyz: 84-xyz[:, 1]-xyz[:, 2]):
                rows, launches, dense = screen.evaluate(d, d, 5, pool16=True)
            self.assertEqual(rows[0]["grid_winner_fm_rank"], grid.size)
            self.assertEqual(rows[0]["fm_time"], grid[0, 0])
            self.assertAlmostEqual(rows[0]["fm_regret_refined"], grid[0, 0]/4.02-1)
            self.assertAlmostEqual(rows[0]["fm_regret_pooled"], grid[0, 0]/4.01-1)
            self.assertEqual(len(launches), 3*64)
            for method in screen.METHODS:
                self.assertTrue(np.all(np.diff([r[method+"_time"] for r in rows]) <= 0))
                if method != "sobol":
                    yz = [[p["y"], p["z"]] for p in launches if p["method"] == method]
                    self.assertGreaterEqual(pdist(yz).min(), 5.)
            report = screen.summarize(rows, dense)
            self.assertEqual(report["seeds"], [5])
            self.assertEqual(report["retrospective_no_separation"][1]["fm_includes_winner"], 0)
            self.assertEqual(dense[0]["fm_fastest_1pct_recall"], 0)

    def test_rank_only_selects_same_winner(self):
        grid = np.arange(16*16, dtype=float).reshape(16, 16)+1
        rows = screen.dense_diagnostics(1, grid, grid, np.ones((2, 2)), dict(grid=1.))
        for r in rows:
            self.assertEqual(r["fm_includes_winner"], 1)
            self.assertEqual(r["fm_regret_grid"], 0.)
            self.assertEqual(r["fm_fastest_1pct_recall"], 1.)


if __name__ == "__main__":
    unittest.main()
