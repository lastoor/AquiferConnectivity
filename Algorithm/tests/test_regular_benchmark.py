"""Regression tests for hydraulic-only marches and independent inlet references."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from validation3d import regular_benchmark as bench
from validation3d.regular_report import screening_available


class RegularBenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def put_particle(self, challenge, time):
        prefix, factors, y = (("challenge16", [16], 1.) if challenge
                              else ("pt", [1, 4, 8], 5.))
        counts = (80*np.array(factors))**2
        n = counts.sum() + 64*6*24
        bench.save(self.root / f"{prefix}_133.npz", seed=133,
                   fastest_path_xyz=[[0., y, 2.], [100., y, 2.]],
                   fastest_path_time=[0., time], grid_factors=factors, grid_counts=counts,
                   grid_times=np.full(len(factors), time+1), n_basins=64,
                   separation_cells=5., refinement_times=np.linspace(time+.5, time, 6),
                   n_launched=n, n_arrived=n)

    def test_non_nested_searches_keep_fastest_not_densest(self):
        self.put_particle(False, 5.)
        for alt_t, winner_y, origin in ((5.1, 5., "primary"), (5., 5., "primary"),
                                        (4.9, 1., "challenge16")):
            self.put_particle(True, alt_t)
            path, time, info = bench.reference(self.root, 133, True)
            self.assertEqual(info["winner_search"], origin)
            self.assertEqual(info["n_launched"], 2175232)
            self.assertEqual(info["n_arrived"], 2175232)
            self.assertEqual(info["inlet_change"], 4.)
            self.assertEqual(time[-1], min(5., alt_t))
            self.assertEqual(path[0, 1], winner_y)
        path, time, info = bench.reference(self.root, 133, False)
        self.assertEqual(time[-1], 5.)
        self.assertEqual(info["n_launched"], 527616)
        self.assertNotIn("challenge_sha256", info)

    def test_policy_rejects_stale_inputs_and_parameters(self):
        policy = dict(seed=133, stencil="adaptive", flow_sha256="abc", **bench.GAUGE)
        bench.validate_policy(policy, 133, "adaptive", "abc")
        for key, value in (("seed", 134), ("stencil", "uniform"), ("flow_sha256", "def"),
                           ("perp_ratio", .5), ("back_factor", 2.)):
            with self.assertRaises(ValueError):
                bench.validate_policy({**policy, key: value}, 133, "adaptive", "abc")

    def test_constant_wind_outlet_without_particle_files(self):
        flow = self.root / "flow_133.npz"
        wind = np.zeros((5, 6, 8, 3))
        wind[..., 0] = 2.
        bench.save(flow, wind=wind)
        with patch.object(bench, "load_flow", return_value=wind):
            for stencil in bench.STENCILS:
                bench.march(self.root, self.root, 133, stencil)
                path = self.root / stencil / "policy_133.npz"
                with np.load(path, allow_pickle=False) as saved:
                    bench.validate_policy(saved, 133, stencil, bench.digest(flow))
                    expected = np.broadcast_to(np.arange(7, -1, -1)/2., wind.shape[:3])
                    np.testing.assert_allclose(saved["T"], expected, atol=1e-10)
                    np.testing.assert_allclose(saved["P"][..., :-1, 0], 1., atol=1e-10)
                    np.testing.assert_allclose(saved["P"][..., -1, :], 0.)

    def test_partial_optional_controls_do_not_block_main_report(self):
        for mode in bench.STENCILS:
            (self.root / mode).mkdir()
        (self.root/"adaptive"/"screening.csv").write_text("seed,pooled_time\n")
        (self.root/"adaptive"/"screening_dense.csv").write_text("seed,fm_regret_pooled\n")
        self.assertFalse(screening_available(self.root))
        path = self.root/"uniform"/"screening_dense.csv"
        path.write_text("seed,fm_regret_grid\n")
        self.assertFalse(screening_available(self.root))
        path.write_text("seed,fm_regret_pooled\n")
        self.assertTrue(screening_available(self.root))


if __name__ == "__main__":
    unittest.main()
