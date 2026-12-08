"""
segment_depth.py
----------------
Dense metric depth from radar association, calibrated per segment.

  1. Every associated radar point gives a factor s_i = true / predicted camera
     depth at its matched surface pixel (the factor at which that pixel's slant
     range from the radar equals the measured range).
  2. Each segment with at least seg_min_points points gets the factor
     f_j = median of its points' factors; its pixels get depth f_j * D.
  3. Pixels of segments without radar points (including road, sidewalk and
     unlabelled pixels) get the average of the segment factors (seg_fallback:
     mean | weighted | median) applied to their own predicted depth.

Depth is camera depth (along the optical axis), as predicted by the metric model
and measured by LiDAR. range_map converts it to Euclidean range from the camera.

Contents
  SegmentDepth            Result: depth, factor and source maps, segment table.
  per_point_factors       Assignment, matched pixels and per-point factors.
  segment_dense_depth     Steps 1-3.
  range_map               Camera depth -> Euclidean range.
  segment_lidar_factors   Per-segment LiDAR factor (validation).
  render_segment_depth    Factor map, dense depth, error at LiDAR points.
"""

from dataclasses import dataclass

import numpy as np

from .radar_association import NONE, RANGE_BINS

FALLBACKS = ("mean", "weighted", "median")
SOURCE_NONE, SOURCE_OWN, SOURCE_FALLBACK = 0, 1, 2


@dataclass
class SegmentDepth:
    depth: np.ndarray        # (H, W) metric camera depth (m), NaN where the prediction is invalid
    factor: np.ndarray       # (H, W) factor applied to the predicted depth
    source: np.ndarray       # (H, W) 0 invalid, 1 own radar points, 2 fallback
    factor_of: dict          # segment_id -> factor (segments with their own radar points)
    segments: list           # per-segment details
    fallback_factor: float
    fallback_method: str
    global_factor: float     # median of all used per-point factors (single-scale baseline)
    n_points_used: int
    n_points_dropped: int

    def summary(self):
        valid = int((self.source > SOURCE_NONE).sum())
        own = int((self.source == SOURCE_OWN).sum())
        return {"method": "per-segment radar factor, average factor elsewhere",
                "segments_with_radar": len(self.factor_of),
                "fallback_factor": round(self.fallback_factor, 4),
                "fallback_method": self.fallback_method,
                "pixel_share_own_radar": round(own / valid, 4) if valid else None,
                "n_points_used": self.n_points_used,
                "n_points_dropped": self.n_points_dropped,
                "segments": self.segments,
                "global_factor": round(self.global_factor, 4) }


def per_point_factors(assoc, range_factor=1.0):
    """Indices, columns, matched pixels and factors of associated points.
    range_factor = 1 uses the stored association; larger values re-assign with a
    wider range tolerance (fewer factors truncated towards 1 by the gate)."""
    if range_factor == 1.0:
        A, K = assoc.A, assoc.k_match
    else:
        A, K = assoc.assign_pixels(assoc.assoc_scale, range_factor)
    idx = np.flatnonzero((A != NONE) & (K != NONE))
    cols, k = A[idx], K[idx]
    s = assoc._pair_scales(k, assoc.proj.range_m[idx]) if len(idx) else np.zeros(0)
    return idx, cols, k, s


def ransac_factor(s, tol=0.08, min_inliers=2, min_share=0.5):
    """Largest consistent cluster of per-point factors (exhaustive hypotheses).
    tol: inlier tolerance in log factor (0.08 = about 8 %).
    Returns (factor, inlier mask, inlier share) or (None, None, share)."""
    ls = np.log(np.asarray(s, float))
    if len(ls) == 0:
        return None, None, 0.0
    best = None
    for h in ls:                                      # every point is a hypothesis
        inl = np.abs(ls - h) < tol
        n, spread = int(inl.sum()), float(np.abs(ls[inl] - h).sum())
        if best is None or (n, -spread) > (best[0], -best[1]):
            best = (n, spread, inl)
    n, _, inl = best
    for _ in range(3):                                # refit on inliers, re-test
        f = float(np.median(ls[inl]))
        new = np.abs(ls - f) < tol
        if np.array_equal(new, inl):
            break
        inl = new
    share = float(inl.mean())
    if inl.sum() < min_inliers or share < min_share:
        return None, inl, share
    return float(np.exp(np.median(ls[inl]))), inl, share    

def segment_dense_depth(assoc, metric_depth, metric_valid=None, cfg=None,
                        exclude_labels=("sky",)):
    """Steps 1-3: per-segment factors from radar, average factor elsewhere.

    Pixels belonging to excluded labels are removed from the dense estimate.
    Finite positive metric values beyond the nominal range remain usable.
    """
    c = cfg or assoc.cfg
    if c.seg_fallback not in FALLBACKS:
        raise ValueError(f"unknown seg_fallback {c.seg_fallback!r}")
    seg_map = np.asarray(assoc.seg_map)
    md = np.asarray(metric_depth, dtype=float)
    ok = np.isfinite(md) & (md > 0)

    excluded = {str(label).lower() for label in exclude_labels}
    excluded_ids = {
        int(r["segment_id"]) for r in getattr(assoc, "results", [])
        if str(r.get("label", "")).lower() in excluded
    }
    if excluded_ids:
        ok &= ~np.isin(seg_map, tuple(excluded_ids))
    md = np.where(ok, md, np.nan)

    # Step 1: per-point factors
    idx, cols, k, s = per_point_factors(assoc, c.seg_range_factor)
    good = np.isfinite(s) & (s >= c.seg_factor_min) & (s <= c.seg_factor_max)
    n_dropped = int((~good).sum())
    cols, k, s = cols[good], k[good], s[good]
    global_factor = float(np.median(s)) if len(s) else float(assoc.assoc_scale)


    # Step 2: one factor per segment
    factor_of, segments, vals, wts = {}, [], [], []
    for j in np.unique(cols):
        sel = cols == j
        if sel.sum() < c.seg_min_points:
            continue
        sid = int(assoc.ids[j])
        if sid in excluded_ids or str(assoc.labels[j]).lower() in excluded:
            continue
        sj, dj = s[sel], assoc.px_d[k[sel]]
        if c.seg_estimator == "ransac" and sel.sum() >= c.seg_ransac_min_points:
            fj, inl, share = ransac_factor(sj, c.seg_ransac_tol,
                                           c.seg_ransac_min_inliers, c.seg_ransac_min_share)
            if fj is None:
                continue                              # no consensus: segment uses the fallback
        else:
            fj, inl, share = float(np.median(sj)), np.ones(len(sj), bool), 1.0
        factor_of[sid] = fj
        vals.append(fj)
        wts.append(int(sel.sum()))
        segments.append({
            "segment_id": sid, "label": assoc.labels[j], "n_points": int(sel.sum()),
            "factor": round(fj, 4),
            "factor_iqr": [round(float(np.percentile(sj, 25)), 3),
                           round(float(np.percentile(sj, 75)), 3)],
            "radar_depth_median_m": round(float(np.median(sj * dj)), 2),
            "metric_at_points_median_m": round(float(np.median(dj)), 2),
            "pixels": int((seg_map == sid).sum()),
            "inlier_share": round(share, 3),
            "n_inliers": int(inl.sum())})

    # Step 3: average factor for segments without radar points
    if vals:
        vals, wts = np.array(vals), np.array(wts, dtype=float)
        if c.seg_fallback == "median":
            fb = float(np.median(vals))
        elif c.seg_fallback == "weighted":
            fb = float(np.sum(wts * vals) / np.sum(wts))
        else:
            fb = float(np.mean(vals))
        fb_method = c.seg_fallback
    else:
        fb = float(assoc.assoc_scale)
        fb_method = "association scale (no segment has radar points)"

    size = max(int(seg_map.max()), max(factor_of, default=0), 0) + 1
    lut = np.full(size, np.nan)
    for sid, fj in factor_of.items():
        lut[sid] = fj
    fac = np.where(seg_map >= 0, lut[np.clip(seg_map, 0, size - 1)], np.nan)
    own = np.isfinite(fac)
    fac = np.where(ok, np.where(own, fac, fb), np.nan)
    source = np.where(ok, np.where(own, SOURCE_OWN, SOURCE_FALLBACK), SOURCE_NONE).astype(np.uint8)

    return SegmentDepth(depth=(fac * md).astype(np.float32), factor=fac.astype(np.float32),
                        source=source, factor_of=factor_of, segments=segments,
                        fallback_factor=fb, fallback_method=fb_method, global_factor=global_factor,
                        n_points_used=int(len(s)), n_points_dropped=n_dropped)


def range_map(depth, cam):
    """Euclidean range from the camera centre for a camera-depth map."""
    H, W = depth.shape
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
    rx = ((np.arange(W) - cx) / fx)[None, :]
    ry = ((np.arange(H) - cy) / fy)[:, None]
    return (depth * np.sqrt(1.0 + rx ** 2 + ry ** 2)).astype(np.float32)


def segment_lidar_factors(seg_map, metric_depth, u, v, z, min_points=5, max_depth=80.0,
                          metric_valid=None):
    """segment_id -> (median LiDAR / metric depth, LiDAR point count)."""
    d = metric_depth[v, u]
    ok = np.isfinite(d) & (d > 0) & (z > 0) & (z <= max_depth)
    if metric_valid is not None:
        ok &= np.asarray(metric_valid, dtype=bool)[v, u]
    sid, ratio = seg_map[v[ok], u[ok]], z[ok] / d[ok]
    out = {}
    for s_ in np.unique(sid):
        m = sid == s_
        if s_ >= 0 and m.sum() >= min_points:
            out[int(s_)] = (float(np.median(ratio[m])), int(m.sum()))
    return out


def _error_panel(fig, ax, image, depth, source, u, v, z, name, W, H):
    """Relative error of depth at LiDAR points, with AbsRel overall and by source."""
    e = (depth[v, u] - z) / z
    ax.imshow(image, alpha=0.5)
    im = ax.scatter(u, v, c=e, s=2, cmap="RdBu_r", vmin=-0.3, vmax=0.3, lw=0)
    fig.colorbar(im, ax=ax, fraction=0.03, label="(estimate - LiDAR) / LiDAR")
    fin = np.isfinite(e)
    parts = [f"all {np.mean(np.abs(e[fin])):.3f}"] if fin.any() else []
    src = source[v, u]
    for lab, code in (("own", SOURCE_OWN), ("fallback", SOURCE_FALLBACK)):
        b = (src == code) & fin
        if b.any():
            parts.append(f"{lab} {np.mean(np.abs(e[b])):.3f} (n={int(b.sum())})")
    ax.set_title((f"Error at LiDAR points, {name}: AbsRel " + ", ".join(parts)), wrap=True)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")


def _absrel_bins_panel(ax, base, new, u, v, z, bins=RANGE_BINS):
    """AbsRel of base and new depth by LiDAR depth, on the same points."""
    b_d, n_d = base[v, u], new[v, u]
    ok = np.isfinite(b_d) & np.isfinite(n_d) & (b_d > 0) & (n_d > 0) & (z > 0)
    names, ab, an, cnt = [], [], [], []
    for lo, hi in bins:
        m = ok & (z >= lo) & (z < hi)
        if m.sum() < 10:
            continue
        names.append(f"{lo}-{hi} m")
        ab.append(np.mean(np.abs(b_d[m] - z[m]) / z[m]))
        an.append(np.mean(np.abs(n_d[m] - z[m]) / z[m]))
        cnt.append(int(m.sum()))
    if not names:
        ax.axis("off")
        return
    x = np.arange(len(names))
    ax.bar(x - 0.2, ab, 0.4, color="0.6", label="base Depth Anything")
    ax.bar(x + 0.2, an, 0.4, color="tab:blue", label="radar-calibrated")
    for xi, a_, n_, c_ in zip(x, ab, an, cnt):
        ax.text(xi, max(a_, n_) + 0.005, f"{100 * (n_ - a_) / a_:+.0f}%\nn={c_}",
                ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("AbsRel")
    ax.set_ylim(0, max(max(ab), max(an)) * 1.25)
    ax.legend(fontsize=8)
    tot_b = np.mean(np.abs(b_d[ok] - z[ok]) / z[ok])
    tot_n = np.mean(np.abs(n_d[ok] - z[ok]) / z[ok])
    ax.set_title(f"AbsRel by LiDAR depth: {tot_b:.3f} -> {tot_n:.3f} "
                 f"({100 * (tot_n - tot_b) / tot_b:+.1f}%)")


def render_segment_depth(image, assoc, sd, out_path, lidar_uvz=None, max_depth=80.0,
                         base_depth=None):
    """Segment factors, dense depth and errors at LiDAR points. With base_depth
    (the unscaled Depth Anything metric depth), a second row compares the dense
    depth with it: base depth, both error maps and AbsRel by LiDAR depth."""
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    turbo = matplotlib.colormaps["turbo"].with_extremes(bad="0.25")   # dark grey: no depth
    W, H = assoc.cam.width, assoc.cam.height
    seg_map = assoc.seg_map
    compare = base_depth is not None

    fig = Figure(figsize=(21, 11 if compare else 6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2 if compare else 1, 3)
    top = axes[0] if compare else axes
    ax_fac, ax_mid, ax_new = top if compare else (top[0], None, top[1])
    ax_err_new = axes[1, 1] if compare else top[2]

    # Segment factors (= new / base on valid pixels)
    ax_fac.imshow(image)
    ax_fac.imshow(np.ma.masked_where(sd.source != SOURCE_FALLBACK, np.ones(sd.source.shape)),
                  cmap="Greens", vmin=0, vmax=2, alpha=0.45)
    im = ax_fac.imshow(np.ma.masked_where(sd.source != SOURCE_OWN, sd.factor), cmap="coolwarm",
                       vmin=0.5, vmax=1.5, alpha=0.6)
    fig.colorbar(im, ax=ax_fac, fraction=0.03, label="factor = calibrated / base depth")
    for sg in sd.segments:
        rr, cc = np.nonzero(seg_map == sg["segment_id"])
        if len(rr):
            ax_fac.text(np.median(cc), np.median(rr),
                        f"{sg['label']} {sg['factor']:.2f} ({sg['n_points']})",
                        fontsize=7, color="white", ha="center", clip_on=True,
                        bbox=dict(facecolor="k", alpha=0.5, lw=0, pad=1))
    ax_fac.set_title(f"Segment factors: {len(sd.factor_of)} from radar, "
                     f"green = fallback {sd.fallback_factor:.3f} ({sd.fallback_method})")
    ax_fac.axis("off")

    # Base and calibrated depth
    if compare:
        im = ax_mid.imshow(base_depth, cmap=turbo, vmin=0, vmax=max_depth)
        fig.colorbar(im, ax=ax_mid, fraction=0.03, label="depth (m)")
        ax_mid.set_title("Base Depth Anything (metric, unscaled)")
        ax_mid.axis("off")
    im = ax_new.imshow(sd.depth, cmap=turbo, vmin=0, vmax=max_depth)
    fig.colorbar(im, ax=ax_new, fraction=0.03, label="depth (m)")
    ax_new.set_title("Radar-calibrated dense depth (per-segment factors)")
    ax_new.axis("off")

    # Errors at LiDAR points
    if lidar_uvz is not None:
        u, v, z = lidar_uvz
        _error_panel(fig, ax_err_new, image, sd.depth, sd.source, u, v, z,
                     "radar-calibrated", W, H)
        if compare:
            _error_panel(fig, axes[1, 0], image, base_depth, sd.source, u, v, z,
                         "base", W, H)
            _absrel_bins_panel(axes[1, 2], base_depth, sd.depth, u, v, z, RANGE_BINS)
    else:
        for a in ([axes[1, 0], axes[1, 1], axes[1, 2]] if compare else [ax_err_new]):
            a.text(0.5, 0.5, "no LiDAR: errors not available", ha="center",
                   va="center", transform=a.transAxes)
            a.axis("off")

    fig.savefig(out_path, dpi=110)
    print(f"Saved: {out_path}")
