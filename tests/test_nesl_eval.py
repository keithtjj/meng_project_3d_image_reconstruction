import unittest
 
import numpy as np
 
from segdepth.nusc.nesl_eval import (class_map, evaluate_frame, evaluate_maps, frame_class_metrics,
                                     frame_metrics, format_class_tables, format_nesl_table,
                                     mean_over_frames, mean_over_frames_by_class,
                                     rasterise_lidar)
 
 
# Reference: nesl eval_utils formulas and the export scorer loop, written out literally.
def _mae(src, tgt): return np.mean(np.abs(tgt - src))
def _rmse(src, tgt): return np.sqrt(np.mean((tgt - src) ** 2))
def _imae(src, tgt): return np.mean(np.abs(1.0 / tgt - 1.0 / src))
def _irmse(src, tgt): return np.sqrt(np.mean((1.0 / tgt - 1.0 / src) ** 2))
 
 
def reference_scorer(pred_depth, ground_truth, max_d, min_d=0.0, intersect_only=False):
    mask = (ground_truth > 0) & (ground_truth > min_d) & (ground_truth < max_d)
    if intersect_only:
        mask = mask & np.isfinite(pred_depth) & (pred_depth > 0)
        pred_eval = pred_depth
    else:
        pred_eval = np.nan_to_num(pred_depth, nan=max_d, posinf=max_d, neginf=0.0)
    if mask.sum() == 0:
        return None
    pred_mm, gt_mm = 1000.0 * pred_eval[mask], 1000.0 * ground_truth[mask]
    return (_mae(pred_mm, gt_mm), _rmse(pred_mm, gt_mm),
            _imae(0.001 * pred_eval[mask], 0.001 * ground_truth[mask]),
            _irmse(0.001 * pred_eval[mask], 0.001 * ground_truth[mask]))
 
 
def reference_export(depth, lo=1e-3, hi=80.0):
    """export_singh_test.py: np.clip then float32 storage."""
    return np.clip(depth, lo, hi).astype(np.float32)
 
 
class NeslEvalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.gt = np.zeros((40, 60), np.float32)
        idx = rng.choice(self.gt.size, 300, replace=False)
        self.gt.flat[idx] = rng.uniform(1.0, 90.0, 300).astype(np.float32)
        pred = (self.gt * rng.uniform(0.7, 1.3, self.gt.shape)).astype(np.float32)
        pred[rng.random(pred.shape) < 0.05] = np.nan
        pred[rng.random(pred.shape) < 0.03] = np.inf
        pred[rng.random(pred.shape) < 0.03] = 0.0
        self.pred = pred
 
    def test_matches_export_plus_scorer(self):
        for intersect in (False, True):
            got = frame_metrics(self.pred, self.gt, ranges=(50, 70, 80),
                                intersect_only=intersect)
            exported = reference_export(self.pred)
            for max_d in (50, 70, 80):
                ref = reference_scorer(exported, self.gt, max_d, intersect_only=intersect)
                g = got[f"0-{max_d}m"]
                np.testing.assert_allclose(
                    [g["mae_mm"], g["rmse_mm"], g["imae_inv_km"], g["irmse_inv_km"]],
                    ref, rtol=1e-5)
 
    def test_range_bounds_are_exclusive(self):
        gt = np.array([[70.0, 69.99, 0.0]], np.float32)
        pred = np.array([[70.0, 69.99, 5.0]], np.float32)
        out = frame_metrics(pred, gt, ranges=(70, 80))
        self.assertEqual(out["0-70m"]["n_pixels"], 1)
        self.assertEqual(out["0-80m"]["n_pixels"], 2)
 
    def test_nan_becomes_max_depth_per_range(self):
        gt = np.array([[40.0]], np.float32)
        pred = np.array([[np.nan]], np.float32)
        out = frame_metrics(pred, gt, ranges=(50, 70))
        self.assertAlmostEqual(out["0-50m"]["mae_mm"], 10000.0, places=2)
        self.assertAlmostEqual(out["0-70m"]["mae_mm"], 30000.0, places=2)
 
    def test_empty_range_has_no_metrics(self):
        out = frame_metrics(np.ones((2, 2)), np.zeros((2, 2)), ranges=(50,))
        self.assertEqual(out["0-50m"], {"n_gt": 0, "n_pixels": 0})
 
    def test_rasterise_last_write_wins_rounds_and_truncates_to_1_256(self):
        u, v = np.array([3, 3, 1]), np.array([2, 2, 0])
        z = np.array([10.0, 10.999, 5.0])
        gt = rasterise_lidar(u, v, z, (4, 5))
        self.assertEqual(gt[2, 3], np.float32(2815 / 256))      # floor(10.999 * 256) / 256
        self.assertEqual(gt[0, 1], 5.0)
        self.assertEqual(int((gt > 0).sum()), 2)
 
    def test_mean_over_frames_is_per_frame_and_skips_empty_frames(self):
        a = {"dense": {"0-50m": {"n_gt": 1, "n_pixels": 1, "mae_mm": 100.0, "rmse_mm": 100.0,
                                 "imae_inv_km": 1.0, "irmse_inv_km": 1.0}}}
        b = {"dense": {"0-50m": {"n_gt": 9, "n_pixels": 9, "mae_mm": 300.0, "rmse_mm": 300.0,
                                 "imae_inv_km": 3.0, "irmse_inv_km": 3.0}}}
        empty = {"dense": {"0-50m": {"n_gt": 0, "n_pixels": 0}}}
        s = mean_over_frames([a, b, empty])["dense"]["0-50m"]
        self.assertEqual(s["mae_mm"], 200.0)            # not pixel-weighted (would be 280)
        self.assertEqual(s["valid_frames"], 2)
        self.assertEqual(s["total_frames"], 3)
        self.assertEqual(s["mae_m"], 0.2)
        self.assertIn("0-50m", format_nesl_table({"dense": {"0-50m": s}}))
 
    def test_evaluate_frame_uses_unfiltered_lidar_and_fills_invalid_mono(self):
        calls = {}
 
        def project(nusc, sample, cam, occlusion_filter=True):
            calls["occlusion_filter"] = occlusion_filter
            return np.array([0, 1]), np.array([0, 0]), np.array([10.0, 20.0])
 
        settings = {"ranges": [50.0], "min_depth": 0.0, "clip": [1e-3, 80.0],
                    "intersect_only": False}
        dense = np.array([[10.0, 20.0]])
        mono = np.array([[12.0, 30.0]])
        valid = np.array([[True, False]])               # second mono pixel invalid -> 80
        out = evaluate_frame(None, "s", "c", settings, mono, dense, valid=valid,
                             project=project)
        self.assertFalse(calls["occlusion_filter"])
        self.assertEqual(out["n_gt_pixels"], 2)
        self.assertAlmostEqual(out["maps"]["dense"]["0-50m"]["mae_mm"], 0.0)
        self.assertAlmostEqual(out["maps"]["mono"]["0-50m"]["mae_mm"], (2.0 + 60.0) / 2 * 1000, places=2)
        self.assertNotIn("global_align", out["maps"])
 
    def test_class_metrics_partition_the_frame(self):
        seg = np.zeros(self.gt.shape, np.int32)
        seg[:, 30:] = 1
        seg[:5] = 2                                    # id 2 has no label -> unlabelled
        cls, names = class_map(seg, {0: "road", 1: "car"})
        self.assertEqual(names, ["car", "road", "unlabelled"])
        total = frame_metrics(self.pred, self.gt)
        per = frame_class_metrics(self.pred, self.gt, cls, names)
        for key in ("0-50m", "0-70m", "0-80m"):
            self.assertEqual(sum(per[c][key]["n_pixels"] for c in per if key in per[c]),
                             total[key]["n_pixels"])
        # a single class that covers the image reproduces the whole-frame metrics
        one, nm = class_map(np.zeros(self.gt.shape, np.int32), {0: "all"})
        got = frame_class_metrics(self.pred, self.gt, one, nm)["all"]["0-70m"]
        for m in ("mae_mm", "rmse_mm", "imae_inv_km", "irmse_inv_km"):
            self.assertAlmostEqual(got[m], total["0-70m"][m], places=3)
 
    def test_class_metrics_match_reference_scorer_on_masked_pixels(self):
        seg = np.zeros(self.gt.shape, np.int32)
        seg[:, 30:] = 1
        cls, names = class_map(seg, {0: "road", 1: "car"})
        got = frame_class_metrics(self.pred, self.gt, cls, names, ranges=(70,))["car"]["0-70m"]
        gt_car = np.where(seg == 1, self.gt, 0).astype(np.float32)
        ref = reference_scorer(reference_export(self.pred), gt_car, 70)
        np.testing.assert_allclose(
            [got["mae_mm"], got["rmse_mm"], got["imae_inv_km"], got["irmse_inv_km"]],
            ref, rtol=1e-5)
 
    def test_by_class_mean_skips_small_class_frames_and_formats(self):
        def fr(n, mae):
            return {"mono": {"car": {"0-50m": {"n_gt": n, "n_pixels": n, "mae_mm": mae * 2,
                                               "rmse_mm": mae * 2, "imae_inv_km": 2.0,
                                               "irmse_inv_km": 2.0}}},
                    "dense": {"car": {"0-50m": {"n_gt": n, "n_pixels": n, "mae_mm": mae,
                                                "rmse_mm": mae, "imae_inv_km": 1.0,
                                                "irmse_inv_km": 1.0}}}}
        s = mean_over_frames_by_class([fr(100, 100.0), fr(300, 300.0), fr(3, 9999.0)], min_px=10)
        d = s["dense"]["car"]["0-50m"]
        self.assertEqual((d["valid_frames"], d["n_pixels"], d["mae_mm"]), (2, 400, 200.0))
        table = format_class_tables(s, min_total_px=200)
        self.assertIn("car", table)
        self.assertIn("-50%", table)
        self.assertEqual(format_class_tables(s, min_total_px=500), "")
 
    def test_evaluate_frame_returns_by_class_only_when_asked(self):
        def project(nusc, sample, cam, occlusion_filter=True):
            return np.array([0, 1]), np.array([0, 0]), np.array([10.0, 20.0])
        settings = {"ranges": [50.0], "min_depth": 0.0, "clip": [1e-3, 80.0],
                    "intersect_only": False}
        dense = np.array([[10.0, 25.0]])
        seg = np.array([[1, 2]])
        out = evaluate_frame(None, "s", "c", settings, dense, dense, project=project,
                             classes=(seg, {1: "car", 2: "road"}))
        self.assertEqual(out["by_class"]["dense"]["car"]["0-50m"]["mae_mm"], 0.0)
        self.assertEqual(out["by_class"]["dense"]["road"]["0-50m"]["mae_mm"], 5000.0)
        self.assertNotIn("by_class", evaluate_frame(None, "s", "c", settings, dense, dense,
                                                    project=project))
 
 
if __name__ == "__main__":
    unittest.main()
 