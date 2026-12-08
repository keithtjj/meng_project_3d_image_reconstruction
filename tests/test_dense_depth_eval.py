import unittest

import numpy as np

from run_nuscenes import BIN_NAMES, depth_metrics, depth_metrics_by_bin, dense_lidar_eval_mask
from segdepth.nusc.segment_depth import segment_lidar_factors


class DenseDepthEvaluationTests(unittest.TestCase):
    def test_mask_matches_projected_pixels_and_applies_limit_and_validity(self):
        u = np.arange(5)
        v = np.zeros(5, dtype=np.int64)
        z = np.array([49.9, 50.0, 50.0001, 20.0, 30.0])
        base = np.array([[10.0, 20.0, 30.0, 40.0, 50.0]])
        aligned = base.copy()
        valid = np.array([[True, True, True, False, True]])

        selected = dense_lidar_eval_mask(z, u, v, base, aligned, valid)

        np.testing.assert_array_equal(selected, [True, True, False, False, True])

    def test_exact_limit_is_included_in_final_depth_bin(self):
        metrics = depth_metrics_by_bin(np.array([50.0]), np.array([50.0]))

        self.assertEqual(metrics[BIN_NAMES[-1]]["n"], 1)

    def test_metrics_use_prediction_and_ground_truth_at_matching_indices(self):
        stats = depth_metrics(np.array([10.0, 25.0]), np.array([10.0, 50.0]))

        self.assertEqual(stats["n"], 2)
        self.assertEqual(stats["abs_rel"], 0.25)
        self.assertEqual(stats["mae_m"], 12.5)

    def test_segment_factor_check_excludes_invalid_metric_pixels(self):
        u = np.arange(6)
        v = np.zeros(6, dtype=np.int64)
        seg_map = np.ones((1, 6), dtype=np.int32)
        depth = np.full((1, 6), 10.0)
        valid = np.array([[True, True, True, True, True, False]])

        factors = segment_lidar_factors(
            seg_map, depth, u, v, np.full(6, 10.0),
            min_points=5, metric_valid=valid)

        self.assertEqual(factors[1][1], 5)


if __name__ == "__main__":
    unittest.main()
