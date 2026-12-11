"""
depth_compare.py
----------------
Comparison of the radar-calibrated dense depth ("new") with the base Depth
Anything metric depth ("base"), at the same projected LiDAR points.

  error_stats          AbsRel, RMSE, delta<1.25, log bias and spread.
  paired_compare       Base vs new on the same points: differences, win/loss rate.
  compare_frame        Overall, by true depth, by source and by class.
  per_segment          Base vs new AbsRel per segment.
  bootstrap_delta      Frame bootstrap interval of the AbsRel change.
  render_depth_comparison
"""

import numpy as np

from .segment_depth import SOURCE_FALLBACK, SOURCE_OWN

BINS = [(0, 10), (10, 20), (20, 40), (40, 80)]


def _rd(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _valid(*arrs):
    ok = np.ones(len(arrs[0]), dtype=bool)
    for a in arrs:
        ok &= np.isfinite(a) & (a > 0)
    return ok


def error_stats(pred, gt):
    """Errors of pred against gt. log_bias > 0: pred too far (median log ratio)."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    ok = _valid(pred, gt)
    if not ok.any():
        return None
    p, g = pred[ok], gt[ok]
    le = np.log(p / g)
    bias = float(np.median(le))
    return {"n": int(ok.sum()),
            "abs_rel": _rd(np.mean(np.abs(p - g) / g)),
            "mae_m": _rd(np.mean(np.abs(p - g)), 3),
            "rmse_m": _rd(np.sqrt(np.mean((p - g) ** 2)), 3),
            "delta_1_25": _rd(np.mean(np.exp(np.abs(le)) < 1.25)),
            "log_bias": _rd(bias),
            "log_spread": _rd(np.median(np.abs(le - bias)))}


def paired_compare(base, new, gt, tie=1e-3):
    """Base and new depth on the same points. A point is a win if the new relative
    error is lower by more than tie, a loss if higher by more than tie."""
    base, new, gt = (np.asarray(x, float) for x in (base, new, gt))
    ok = _valid(base, new, gt)
    if not ok.any():
        return None
    b, n, g = base[ok], new[ok], gt[ok]
    eb, en = np.abs(b - g) / g, np.abs(n - g) / g
    sb, sn = error_stats(b, g), error_stats(n, g)
    rel = lambda k: _rd((sn[k] - sb[k]) / sb[k]) if sb[k] else None
    return {"n": int(ok.sum()), "base": sb, "new": sn,
            "delta_abs_rel": _rd(sn["abs_rel"] - sb["abs_rel"]),
            "rel_change_abs_rel": rel("abs_rel"),
            "delta_mae_m": _rd(sn["mae_m"] - sb["mae_m"], 3),
            "rel_change_mae": rel("mae_m"),
            "delta_rmse_m": _rd(sn["rmse_m"] - sb["rmse_m"], 3),
            "delta_delta_1_25": _rd(sn["delta_1_25"] - sb["delta_1_25"]),
            "win_rate": _rd(np.mean(en < eb - tie)),
            "loss_rate": _rd(np.mean(en > eb + tie)),
            "median_rel_err_change": _rd(np.median(en - eb))}


def per_segment(base, new, gt, seg_ids, label_of, factor_of, fallback, min_n=20,
                factor_ref=None):
    """Per segment with at least min_n LiDAR points: base and new AbsRel and MAE,
    the applied factor and the LiDAR factor (median LiDAR / factor_ref depth;
    factor_ref defaults to base, use the globally aligned depth if enabled)."""
    ref = base if factor_ref is None else factor_ref
    rows = []
    for sid in np.unique(seg_ids):
        m = (seg_ids == sid) & _valid(base, new, gt, ref)
        if m.sum() < min_n:
            continue
        b, n, g = base[m], new[m], gt[m]
        ab, an = np.mean(np.abs(b - g) / g), np.mean(np.abs(n - g) / g)
        sid = int(sid)
        rows.append({"segment_id": sid, "label": label_of.get(sid, "unlabelled"),
                     "n_lidar": int(m.sum()),
                     "factor": _rd(factor_of.get(sid, fallback)),
                     "factor_source": "radar" if sid in factor_of else "fallback",
                     "lidar_factor": _rd(np.median(g / ref[m])),
                     "base_abs_rel": _rd(ab), "new_abs_rel": _rd(an),
                     "base_mae_m": _rd(np.mean(np.abs(b - g)), 3),
                     "new_mae_m": _rd(np.mean(np.abs(n - g)), 3),
                     "change": _rd(an - ab)})
    return sorted(rows, key=lambda r: r["change"])


def compare_frame(base, new, gt, src=None, label=None, bins=BINS, min_class_n=50):
    """Paired comparison overall and broken down by true depth, source and class."""
    base, new, gt = (np.asarray(x, float) for x in (base, new, gt))
    out = {"overall": paired_compare(base, new, gt), "by_true_depth": {}}
    for lo, hi in bins:
        m = (gt >= lo) & (gt < hi)
        if m.any():
            out["by_true_depth"][f"{lo}-{hi} m"] = paired_compare(base[m], new[m], gt[m])
    if src is not None:
        out["by_source"] = {}
        for name, code in (("own_radar", SOURCE_OWN), ("fallback", SOURCE_FALLBACK)):
            m = src == code
            if m.any():
                out["by_source"][name] = paired_compare(base[m], new[m], gt[m])
    if label is not None:
        label = np.asarray(label, dtype=object)
        out["by_class"] = {}
        for lab in sorted({str(x) for x in label}):
            m = label == lab
            if m.sum() >= min_class_n:
                out["by_class"][lab] = paired_compare(base[m], new[m], gt[m])
    return out


def bootstrap_delta(frames, n_boot=2000, seed=0):
    """frames: list of (base, new, gt) per frame. Resamples whole frames.
    Returns the pooled AbsRel change and its 95 % interval."""
    sb, sn, cnt = [], [], []
    for b, n, g in frames:
        ok = _valid(b, n, g)
        sb.append(np.sum(np.abs(b[ok] - g[ok]) / g[ok]))
        sn.append(np.sum(np.abs(n[ok] - g[ok]) / g[ok]))
        cnt.append(ok.sum())
    sb, sn, cnt = np.array(sb), np.array(sn), np.array(cnt, float)
    keep = cnt > 0
    sb, sn, cnt = sb[keep], sn[keep], cnt[keep]
    if len(cnt) < 2:
        return None
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(cnt), size=(n_boot, len(cnt)))
    d = (sn[pick].sum(1) - sb[pick].sum(1)) / cnt[pick].sum(1)
    return {"frames": int(len(cnt)),
            "delta_abs_rel": _rd((sn.sum() - sb.sum()) / cnt.sum()),
            "ci95": [_rd(np.percentile(d, 2.5)), _rd(np.percentile(d, 97.5))],
            "share_not_better": _rd(np.mean(d >= 0))}
