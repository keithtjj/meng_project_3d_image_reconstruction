"""
nesl_eval.py
------------
Evaluation protocol of Singh et al. (nesl/radar-camera-fusion-depth), identical
to the export pipeline (export_singh_test.py followed by the export scorer), for
use on keyframes inside run_nuscenes.py.
 
Ground truth
  Raw single-sweep LIDAR_TOP, projected with the devkit (min_dist 1 m), NO
  occlusion filter, rounded to the nearest pixel and rasterised into an H x W
  map (the last point written to a pixel wins). Stored like nesl's PNG:
  uint32(z * 256) / 256, i.e. truncated to 1/256 m.
 
Prediction
  Clipped to [clip_min, clip_max] (export_*.py writes np.clip(depth, 1e-3, 80));
  then, as in the scorer, NaN and +inf become max_d and -inf becomes 0.
  With intersect_only, only pixels where the clipped prediction is finite and
  positive are scored (no NaN replacement).
 
Metrics (eval_utils.py), per frame, over pixels with 0 < gt < max_d
  MAE and RMSE in mm, iMAE and iRMSE in 1/km (depth in km).
  Averaged over frames (not pooled over pixels); frames with no valid pixel
  are skipped. Ranges 50, 70 and 80 m by default.
 
Per class
  The same metrics are also computed on the LiDAR pixels of each segment class
  (label of the segment at the pixel, "unlabelled" otherwise), per frame, range
  and map. Class results are averaged over the frames in which the class has at
  least class_min_px valid pixels.
 
Maps scored per frame
  mono          base Depth Anything V2 metric depth (invalid pixels set to the
                clip maximum, like the export fallback)
  global_align  the globally radar-aligned metric depth (only if enabled)
  dense         radar per-segment dense depth
 
Functions:
  * add_nesl_args / nesl_settings   Command-line options and validation.
  * rasterise_lidar                 LiDAR points -> GT depth map (nesl format).
  * frame_metrics / evaluate_maps   Per-frame metrics for one or more maps.
  * class_map / frame_class_metrics Per-class version of the same.
  * evaluate_frame                  Project LiDAR and score the maps of a keyframe.
  * mean_over_frames                Scorer-style summary (mean over frames).
  * mean_over_frames_by_class       Same, per class.
  * format_nesl_table / format_class_tables   Console tables.
"""
 
import numpy as np
 
DEFAULT_RANGES = (50.0, 70.0, 80.0)
DEFAULT_CLIP = (1e-3, 80.0)
METRICS = ("mae_mm", "rmse_mm", "imae_inv_km", "irmse_inv_km")
MAP_LABELS = {"mono": "monocular", "global_align": "global alignment",
              "dense": "radar dense"}
_HEAD = {"mae_mm": "MAE (mm)", "rmse_mm": "RMSE (mm)",
         "imae_inv_km": "iMAE (1/km)", "irmse_inv_km": "iRMSE (1/km)"}
 
 
def range_key(max_d):
    return f"0-{int(max_d)}m"
 
 
# --------------------------------------------------------------------------- #
# Options
# --------------------------------------------------------------------------- #
def add_nesl_args(p):
    g = p.add_argument_group("Singh et al. (nesl) evaluation "
                             "(active with --lidar validate --dense-depth)")
    g.add_argument("--no-nesl-eval", action="store_true",
                   help="skip the nesl-protocol metrics")
    g.add_argument("--nesl-ranges", type=float, nargs="+", default=list(DEFAULT_RANGES),
                   metavar="M", help="maximum evaluation depths in metres "
                                     "(default: 50 70 80)")
    g.add_argument("--nesl-clip", type=float, nargs=2, default=list(DEFAULT_CLIP),
                   metavar=("MIN", "MAX"),
                   help="clip predictions to [MIN, MAX] m, as the export scripts do "
                        "(default: %(default)s); 1.0 100.0 matches nesl's network range")
    g.add_argument("--nesl-no-clip", action="store_true", help="do not clip predictions")
    g.add_argument("--nesl-intersect-only", action="store_true",
                   help="score only pixels with a finite positive prediction")
    g.add_argument("--nesl-class-min-px", type=int, default=10, metavar="N",
                   help="a class counts in a frame only with at least N valid pixels "
                        "(default: %(default)s)")
    g.add_argument("--legacy-eval", action="store_true",
                   help="also run the original pooled dense-depth evaluation "
                        "(occlusion-filtered LiDAR, 50 m); off by default")
    return g
 
 
def nesl_settings(args):
    """Settings dict for the evaluation, or None when it is switched off."""
    if args.no_nesl_eval or not args.dense_depth or args.lidar == "off":
        return None
    ranges = sorted({float(r) for r in args.nesl_ranges})
    if not ranges or ranges[0] <= 0:
        raise ValueError("--nesl-ranges must be positive")
    clip = None if args.nesl_no_clip else [float(x) for x in args.nesl_clip]
    if clip is not None and not 0 < clip[0] < clip[1]:
        raise ValueError("--nesl-clip needs 0 < MIN < MAX")
    return {"ranges": ranges, "min_depth": 0.0, "clip": clip,
            "intersect_only": bool(args.nesl_intersect_only),
            "class_min_px": int(args.nesl_class_min_px),
            "gt": "raw single-sweep LIDAR_TOP, no occlusion filter, rounded, "
                  "last write wins, truncated to 1/256 m"}
 
 
# --------------------------------------------------------------------------- #
# Ground truth and metrics
# --------------------------------------------------------------------------- #
def rasterise_lidar(u, v, z, shape, quantise=True):
    """H x W float32 depth map from projected LiDAR (0 = no measurement)."""
    gt = np.zeros(shape, dtype=np.float64)
    gt[np.asarray(v), np.asarray(u)] = np.asarray(z, dtype=np.float64)   # last write wins
    if quantise:
        gt = np.floor(gt * 256.0) / 256.0         # np.uint32(z * 256) then / 256
    return gt.astype(np.float32)
 
 
def _metrics(p, g):
    """eval_utils.py: MAE/RMSE in mm, iMAE/iRMSE in 1/km (float32, as the scorer)."""
    p, g = np.asarray(p, np.float32), np.asarray(g, np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        src, tgt = np.float32(1000.0) * p, np.float32(1000.0) * g
        isrc, itgt = np.float32(0.001) * p, np.float32(0.001) * g
        inv = np.float32(1.0) / itgt - np.float32(1.0) / isrc
        return {"mae_mm": float(np.mean(np.abs(tgt - src))),
                "rmse_mm": float(np.sqrt(np.mean((tgt - src) ** 2))),
                "imae_inv_km": float(np.mean(np.abs(inv))),
                "irmse_inv_km": float(np.sqrt(np.mean(inv ** 2)))}
 
 
def _range_masks(pred, gt, ranges, min_depth, clip, intersect_only):
    """Yields (range_key, in_range, mask, evaluated_prediction, gt) per range."""
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    if pred.shape != gt.shape:
        raise ValueError(f"prediction {pred.shape} and ground truth {gt.shape} differ in shape")
    if clip is not None:
        pred = np.clip(pred, np.float32(clip[0]), np.float32(clip[1]))
    finite = np.isfinite(pred) & (pred > 0)
    for max_d in ranges:
        in_range = (gt > 0) & (gt > min_depth) & (gt < max_d)
        if intersect_only:
            mask, pe = in_range & finite, pred
        else:
            mask = in_range
            pe = np.nan_to_num(pred, nan=max_d, posinf=max_d, neginf=0.0)
        yield range_key(max_d), in_range, mask, pe, gt
 
 
def frame_metrics(pred, gt, ranges=DEFAULT_RANGES, min_depth=0.0, clip=DEFAULT_CLIP,
                  intersect_only=False):
    """{range_key: {n_gt, n_pixels, mae_mm, ...}} for one frame. Metric keys are
    absent where no pixel is valid."""
    out = {}
    for key, in_range, mask, pe, g in _range_masks(pred, gt, ranges, min_depth, clip,
                                                   intersect_only):
        entry = {"n_gt": int(in_range.sum()), "n_pixels": int(mask.sum())}
        if entry["n_pixels"]:
            entry.update(_metrics(pe[mask], g[mask]))
        out[key] = entry
    return out
 
 
def class_map(seg_map, label_of, unlabelled="unlabelled"):
    """(H x W class index map, class names) from a segment map and {segment_id: label}."""
    seg_map = np.asarray(seg_map)
    names = sorted(set(label_of.values()) | {unlabelled})
    lut = {n: i for i, n in enumerate(names)}
    cls = np.full(seg_map.shape, lut[unlabelled], dtype=np.int16)
    for sid, lab in label_of.items():
        cls[seg_map == sid] = lut[lab]
    return cls, names
 
 
def frame_class_metrics(pred, gt, cls, names, ranges=DEFAULT_RANGES, min_depth=0.0,
                        clip=DEFAULT_CLIP, intersect_only=False):
    """{class: {range_key: entry}} for one frame (same entries as frame_metrics)."""
    cls = np.asarray(cls)
    out = {}
    for key, in_range, mask, pe, g in _range_masks(pred, gt, ranges, min_depth, clip,
                                                   intersect_only):
        if cls.shape != g.shape:
            raise ValueError(f"class map {cls.shape} and ground truth {g.shape} differ in shape")
        c_all, c_ok = cls[in_range], cls[mask]
        p, gg = pe[mask], g[mask]
        for k in np.unique(c_all):
            sel = c_ok == k
            entry = {"n_gt": int((c_all == k).sum()), "n_pixels": int(sel.sum())}
            if entry["n_pixels"]:
                entry.update(_metrics(p[sel], gg[sel]))
            out.setdefault(names[int(k)], {})[key] = entry
    return out
 
 
def evaluate_maps(maps, gt, **kw):
    return {name: frame_metrics(m, gt, **kw) for name, m in maps.items()}
 
 
def _fill_invalid(depth, valid, fill):
    depth = np.asarray(depth, dtype=np.float64)
    ok = np.isfinite(depth) if valid is None else (np.asarray(valid, bool) & np.isfinite(depth))
    return np.where(ok, depth, fill)
 
 
def evaluate_frame(nusc, sample_token, cam_token, settings, mono, dense,
                   valid=None, aligned=None, project=None, classes=None):
    """Score the maps of one keyframe against raw single-sweep LiDAR.
 
    mono, dense, aligned: H x W depth maps in metres. valid: mask of usable
    metric-depth pixels (invalid mono/aligned pixels are set to the clip maximum).
    project: replacement for lidar.project_lidar (testing).
    classes: (segment map, {segment_id: label}) to also return per-class metrics.
    """
    if project is None:
        from .lidar import project_lidar as project
    u, v, z = project(nusc, sample_token, cam_token, occlusion_filter=False)
    dense = np.asarray(dense)
    gt = rasterise_lidar(u, v, z, dense.shape)
 
    clip = settings["clip"]
    fill = clip[1] if clip else max(settings["ranges"])
    maps = {"mono": _fill_invalid(mono, valid, fill)}
    if aligned is not None:
        maps["global_align"] = _fill_invalid(aligned, valid, fill)
    maps["dense"] = dense
 
    kw = dict(ranges=settings["ranges"], min_depth=settings["min_depth"], clip=clip,
              intersect_only=settings["intersect_only"])
    out = {"n_lidar_points": int(len(z)), "n_gt_pixels": int((gt > 0).sum()),
           "maps": evaluate_maps(maps, gt, **kw)}
    if classes is not None:
        cls, names = class_map(*classes)
        out["by_class"] = {name: frame_class_metrics(m, gt, cls, names, **kw)
                           for name, m in maps.items()}
    return out
 
 
# --------------------------------------------------------------------------- #
# Aggregation and printing
# --------------------------------------------------------------------------- #
def mean_over_frames(frames):
    """frames: list of per-frame {map: {range_key: entry}}. Returns
    {map: {range_key: summary}} like the scorer's summary_metrics.json."""
    names = list(dict.fromkeys(n for fr in frames for n in fr))
    out = {}
    for name in names:
        keys = list(dict.fromkeys(k for fr in frames for k in fr.get(name, {})))
        keys.sort(key=lambda k: float(k[2:-1]))
        out[name] = {}
        for k in keys:
            ents = [fr[name][k] for fr in frames
                    if name in fr and k in fr[name] and "mae_mm" in fr[name][k]]
            if not ents:
                continue
            s = {"range": k, "max_depth_m": float(k[2:-1]), "valid_frames": len(ents),
                 "total_frames": sum(1 for fr in frames if name in fr)}
            for m in METRICS:
                s[m] = round(float(np.mean([e[m] for e in ents])), 4)
            s["mae_m"], s["rmse_m"] = round(s["mae_mm"] / 1000.0, 4), round(s["rmse_mm"] / 1000.0, 4)
            out[name][k] = s
    return out
 
 
def format_nesl_table(summary):
    head = (f"    {'map':<18}{'range':<9}{'frames':>7}"
            + "".join(f"{_HEAD[m]:>14}" for m in METRICS))
    lines = [head, "    " + "-" * (len(head) - 4)]
    ranges = sorted({k for per in summary.values() for k in per}, key=lambda k: float(k[2:-1]))
    for k in ranges:
        for name, per in summary.items():
            if k in per:
                s = per[k]
                lines.append(f"    {MAP_LABELS.get(name, name):<18}{k:<9}{s['valid_frames']:>7}"
                             + "".join(f"{s[m]:>14.3f}" for m in METRICS))
    return "\n".join(lines)
 
 
def mean_over_frames_by_class(frames, min_px=1):
    """frames: list of per-frame {map: {class: {range_key: entry}}}. Returns
    {map: {class: {range_key: summary}}}; a class counts in a frame only with
    at least min_px valid pixels there."""
    out = {}
    for fr in frames:
        for name, per_cls in fr.items():
            for lab, per_rng in per_cls.items():
                for key, e in per_rng.items():
                    if "mae_mm" in e and e["n_pixels"] >= min_px:
                        out.setdefault(name, {}).setdefault(lab, {}).setdefault(key, []).append(e)
    res = {}
    for name, per_cls in out.items():
        for lab, per_rng in per_cls.items():
            for key in sorted(per_rng, key=lambda k: float(k[2:-1])):
                ents = per_rng[key]
                s = {"range": key, "max_depth_m": float(key[2:-1]), "valid_frames": len(ents),
                     "n_pixels": int(sum(e["n_pixels"] for e in ents))}
                for m in METRICS:
                    s[m] = round(float(np.mean([e[m] for e in ents])), 4)
                s["mae_m"], s["rmse_m"] = round(s["mae_mm"] / 1000.0, 4), round(s["rmse_mm"] / 1000.0, 4)
                res.setdefault(name, {}).setdefault(lab, {})[key] = s
    return res
 
 
def format_class_tables(by_class, min_total_px=200, base="mono", new="dense"):
    """One table per range: MAE and RMSE of `base` and `new` per class."""
    b, n = by_class.get(base, {}), by_class.get(new, {})
    keys = sorted({k for per in (b, n) for r in per.values() for k in r},
                  key=lambda k: float(k[2:-1]))
    pct = lambda new_, base_: "-" if not base_ else f"{100 * (new_ - base_) / base_:+.0f}%"
    lines = []
    for key in keys:
        rows = [(lab, b[lab][key], n[lab][key]) for lab in b
                if lab in n and key in b[lab] and key in n[lab]
                and n[lab][key]["n_pixels"] >= min_total_px]
        if not rows:
            continue
        rows.sort(key=lambda r: -r[2]["n_pixels"])
        head = (f"    {key:<8}{'class':<16}{'frames':>7}{'pixels':>9}"
                f"{'MAE ' + base:>13}{'MAE ' + new:>13}{'chg':>7}"
                f"{'RMSE ' + base:>14}{'RMSE ' + new:>14}{'chg':>7}   (mm)")
        lines += [head, "    " + "-" * (len(head) - 4)]
        for lab, sb, sn in rows:
            lines.append(f"    {'':<8}{lab:<16}{sn['valid_frames']:>7}{sn['n_pixels']:>9}"
                         f"{sb['mae_mm']:>13.0f}{sn['mae_mm']:>13.0f}{pct(sn['mae_mm'], sb['mae_mm']):>7}"
                         f"{sb['rmse_mm']:>14.0f}{sn['rmse_mm']:>14.0f}{pct(sn['rmse_mm'], sb['rmse_mm']):>7}")
    return "\n".join(lines)
 