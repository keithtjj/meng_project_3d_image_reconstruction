"""
lidar.py
--------
LiDAR projection with the nuScenes devkit, and validation of depth estimates.

Projection uses NuScenesExplorer.map_pointcloud_to_image, which applies the
full chain LiDAR -> ego (LiDAR time) -> global -> ego (camera time) -> camera
and discards points behind the camera, nearer than min_dist or outside the
image. The returned depth is camera-frame Z (along the optical axis), the same
quantity as a depth map.

Points are rounded to the nearest pixel. An optional occlusion filter removes
points that are hidden behind a clearly nearer point within a small window:
the roof-mounted LiDAR sees surfaces the camera cannot, and those points would
otherwise land on foreground objects near their outlines.

Functions:
  * remove_occluded       Drop LiDAR points occluded in the camera view.
  * project_lidar         Devkit projection -> (u, v, z[, info]).
  * inverse_depth_sigma   Robust std of inverse-depth error (1/m).
  * add_lidar_stats       Per-segment LiDAR depth, scale fit, rank correlation,
                          and full error statistics for a metric depth map.
"""

import numpy as np

from ..depth_scale import closeness_to_metric, depth_error_stats, fit_affine_inverse, spearman
from ..utils import erode_mask, min_filter


def remove_occluded(u, v, z, h, w, win=3, rel_tol=0.1):
    """Keep points no more than rel_tol farther than the nearest point within
    `win` pixels. Returns a boolean keep mask."""
    zmin = np.full((h, w), 1e6, dtype=np.float32)
    np.minimum.at(zmin, (v, u), z.astype(np.float32))
    local = min_filter(zmin, win)
    return z <= local[v, u] * (1.0 + rel_tol)


def project_lidar(nusc, sample_token, cam_token, min_dist=1.0,
                  occlusion_filter=True, occl_win=3, occl_rel_tol=0.1,
                  return_info=False):
    """Project the keyframe LIDAR_TOP sweep into a camera image.
    Returns integer pixel coordinates u, v and camera depth z (m)."""
    lidar_token = nusc.get("sample", sample_token)["data"]["LIDAR_TOP"]
    points, depths, im = nusc.explorer.map_pointcloud_to_image(
        lidar_token, cam_token, min_dist=min_dist, render_intensity=False)
    w, h = im.size
    u = np.clip(np.round(points[0]).astype(np.int64), 0, w - 1)
    v = np.clip(np.round(points[1]).astype(np.int64), 0, h - 1)
    z = np.asarray(depths, dtype=np.float32)
    n_raw = int(len(z))

    if occlusion_filter and n_raw:
        keep = remove_occluded(u, v, z, h, w, occl_win, occl_rel_tol)
        u, v, z = u[keep], v[keep], z[keep]

    if not return_info:
        return u, v, z
    info = {"method": "nuscenes-devkit map_pointcloud_to_image",
            "image_size_wh": [int(w), int(h)], "min_dist_m": min_dist,
            "points_projected": n_raw, "points_kept": int(len(z)),
            "occlusion_filter": bool(occlusion_filter),
            "occluded_removed": n_raw - int(len(z))}
    return u, v, z, info


def inverse_depth_sigma(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    ok = np.isfinite(pred) & np.isfinite(gt) & (pred > 0) & (gt > 0)
    if ok.sum() < 10:
        return None
    r = 1.0 / pred[ok] - 1.0 / gt[ok]
    return round(float(1.4826 * np.median(np.abs(r - np.median(r)))), 5)


def add_lidar_stats(results, seg_map, closeness, u, v, z,
                    metric_depth=None, metric_valid=None,
                    erosion_px=3, min_points=5, max_depth=200.0):
    """Adds lidar_points, lidar_median_m, est_depth_m (and metric_err_m) in place."""
    c = closeness[v, u]
    fin = np.isfinite(c)
    a, b = fit_affine_inverse(c[fin], z[fin])

    for r in results:
        mask = seg_map == r["segment_id"]
        core = erode_mask(mask, erosion_px)
        if not core[v, u].any():
            core = mask
        in_seg = core[v, u]
        n = int(in_seg.sum())

        r["lidar_points"] = n
        r["lidar_median_m"] = round(float(np.median(z[in_seg])), 2) if n >= min_points else None
        est = float(closeness_to_metric(r["median_closeness"], a, b, max_depth))
        r["est_depth_m"] = round(est, 2) if np.isfinite(est) else None
        if metric_depth is not None:
            m, l = r.get("metric_median_m"), r["lidar_median_m"]
            r["metric_err_m"] = round(m - l, 2) if m is not None and l is not None else None

    valid = [r for r in results if r["lidar_median_m"] is not None]
    rho = (spearman([r["relative_depth"] for r in valid],
                    [r["lidar_median_m"] for r in valid]) if len(valid) >= 3 else None)

    rel_metric = closeness_to_metric(c, a, b, max_depth)
    report = {
        "lidar_points_in_image": int(len(z)),
        "fit_a": round(a, 6),
        "fit_b": round(b, 6),
        "segments_with_lidar": len(valid),
        "spearman_rho_reldepth_vs_lidar": None if rho is None else round(rho, 3),
        "relative_lidar_scaled_vs_lidar": depth_error_stats(rel_metric, z),
        "sigma_inv_relative": inverse_depth_sigma(rel_metric, z),
    }

    if metric_depth is not None:
        ok = metric_valid[v, u] if metric_valid is not None else np.ones(len(z), bool)
        md = metric_depth[v, u][ok]
        stats = depth_error_stats(md, z[ok])
        report["metric_vs_lidar"] = stats
        report["lidar_points_beyond_metric_range"] = int((~ok).sum())
        if stats:
            report["sigma_inv_metric_scaled"] = inverse_depth_sigma(
                stats["median_scale_gt_over_pred"] * md, z[ok])
        vm = [r for r in valid if r.get("metric_median_m") is not None]
        report["spearman_rho_metric_vs_lidar"] = (
            round(spearman([r["metric_median_m"] for r in vm],
                           [r["lidar_median_m"] for r in vm]), 3) if len(vm) >= 3 else None)
    return report
