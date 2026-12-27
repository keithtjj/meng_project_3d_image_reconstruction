#!/usr/bin/env python3
"""
run_nuscenes.py
---------------
Segmentation and depth estimation on nuScenes camera keyframes (v1.0-mini by
default), with optional LiDAR validation and radar association.

Per keyframe:
  * per-segment depth statistics and a labelled depth image
  * --lidar validate     compare depth estimates with projected LiDAR
  * --global-align M     align the metric depth with projected raw radar depth
                         before the association (RadarCam-Depth GA stage):
                         off | var | const | ls | ransac
  * --radar heuristic    window / depth-consistent radar association
  * --radar cost         cost-matrix association (requires metric depth): radar
                         points are assigned to segments by range and azimuth
                         against the reconstructed surfaces; each assigned point
                         gives a factor (true / predicted depth) at its matched pixel
      --eval-assoc       score the association against annotations (--eval-gt:
                         3D boxes, or nuScenes-lidarseg / panoptic point labels)
      --dense-depth      dense metric depth from per-segment radar factors
                         (average factor for segments without radar), compared
                         with LiDAR, the base Depth Anything depth and (with
                         --global-align) the globally aligned depth
      --dense-depth-classes CLASS,...
                         restrict dense-depth evaluation to these classes
      --assoc-only       image overlay only (no cost curve or factor panels)
A depth-vs-range plot (metric depth against LiDAR depth and against associated
radar depth) is saved per keyframe and pooled over the scene.
With --lidar validate --dense-depth, the base metric map, the (optional) globally
aligned map and the radar dense map are also scored with the protocol of Singh et
al. (nesl/radar-camera-fusion-depth): raw single-sweep LiDAR, per-frame MAE/RMSE
(mm) and iMAE/iRMSE (1/km) at 50, 70 and 80 m, averaged over frames
(segdepth/nusc/nesl_eval.py; saved under dense_depth.nesl_eval in *_meta.json
and nesl_eval in *_aggregate.json), overall and per segment class. The original
pooled evaluation (occlusion-filtered LiDAR, up to 50 m) is off unless --legacy-eval.

Usage:
    python run_nuscenes.py --list-scenes
    python run_nuscenes.py --scene scene-0103 --samples all --depth metric \\
        --lidar validate --radar cost --dense-depth --global-align ransac
    python run_nuscenes.py --scene scene-0103 --samples all --depth metric \\
        --lidar validate --radar cost --eval-assoc --dense-depth
    python run_nuscenes.py --all-scenes --samples 0 --depth metric --lidar validate
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

from segdepth.analysis import compute_segment_depths
from segdepth.cli import add_model_args, apply_overrides, build_pipeline, model_ids, parse_samples
from segdepth.config import EXTENT, RADAR_IGNORE, AssocConfig
from segdepth.nusc.assignment_eval import (annotation_footprints, assignment_status,
                                           evaluate_assignment, summarise_counts)
from segdepth.nusc.depth_compare import bootstrap_delta, compare_frame, per_segment
from segdepth.nusc.global_align import (GA_METHODS, GA_SPACES, alignment_residuals,
                                        fit_global_alignment, radar_samples)
from segdepth.nusc.lidar import add_lidar_stats, project_lidar
from segdepth.nusc.nesl_eval import (add_nesl_args, evaluate_frame as nesl_evaluate_frame,
                                     format_class_tables, format_nesl_table, mean_over_frames,
                                     mean_over_frames_by_class, nesl_settings)
from segdepth.nusc.radar_association import (NONE, RANGE_BINS, CostMatrixAssociator,
                                             ratio_by_range, render_association_figure,
                                             render_association_overlay, render_bev)
from segdepth.nusc.radar_heuristic import add_radar_stats, project_zero_elevation
from segdepth.nusc.range_plots import render_depth_vs_range
from segdepth.nusc.scenes import (CAMERAS, list_scenes, load_camera_frame,
                                  resolve_scene, scene_sample_tokens)
from segdepth.nusc.segment_depth import (SOURCE_FALLBACK, SOURCE_OWN,
                                         per_point_factors, range_map, render_segment_depth,
                                         segment_dense_depth, segment_lidar_factors)
from segdepth.nusc.sensors import CameraModel, load_radar_points
from segdepth.reporting import print_table, save_json, save_results
from segdepth.segment_split import split_segments
from segdepth.visualisation import render_labeled_depth_image

DENSE_EVAL_MAX_DEPTH = 50.0     # LiDAR evaluation limit (m)
BIN_NAMES = [f"{lo}-{hi} m" for lo, hi in RANGE_BINS]

nusc = None
split_method = "depth"  # "off" | "components" | "depth" (split by depth edges)
split_labels = ["building", "pole", "traffic light", "traffic sign"]   # one label per entry


# --------------------------------------------------------------------------- #
# Arguments
# --------------------------------------------------------------------------- #
FIGURE_FUNCTIONS = ("render_association_figure", "render_association_overlay", "render_bev",
                    "render_depth_vs_range", "render_labeled_depth_image", "render_segment_depth")


def disable_figures():
    """--no-figures: every figure renderer becomes a no-op (they are called as statements)."""
    for name in FIGURE_FUNCTIONS:
        globals()[name] = lambda *args, **kwargs: None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)

    g = p.add_argument_group("dataset")
    g.add_argument("--dataroot", default="nscenes", help="(default: %(default)s)")
    g.add_argument("--version", default="v1.0-mini", help="(default: %(default)s)")
    g.add_argument("--list-scenes", action="store_true", help="list scenes and exit")
    g.add_argument("--scene", default=None,
                   help="scene name or index (default: first scene unless --all-scenes)")
    g.add_argument("--all-scenes", action="store_true", help="run on all available scenes")
    g.add_argument("--samples", default="0", metavar="SPEC",
                   help="keyframes: all, 5, 0-9 or 0,4,10-12 (default: %(default)s)")
    g.add_argument("--camera", default="CAM_FRONT", choices=CAMERAS)

    g = p.add_argument_group("sensors")
    g.add_argument("--lidar", choices=("off", "validate"), default="off",
                   help="compare depth estimates with projected LiDAR (default: off)")
    g.add_argument("--radar", choices=("off", "heuristic", "cost", "optimised"), default="off",
                   help="radar association; 'optimised' is an alias of 'cost' (default: off)")
    g.add_argument("--radar-sweeps", type=int, default=3,
                   help="sweeps accumulated per radar (default: %(default)s)")
    g.add_argument("--no-radar-filters", action="store_true",
                   help="keep radar points removed by the devkit's quality filters")

    g = p.add_argument_group("global alignment (before the radar association)")
    g.add_argument("--global-align", choices=GA_METHODS, default="off",
                   help="align metric depth with projected raw radar depth (default: %(default)s)")
    g.add_argument("--ga-space", choices=GA_SPACES, default="depth",
                   help="space of the alignment (default: %(default)s)")
    g.add_argument("--ga-const-scale", type=float, default=None,
                   help="scale for --global-align const")
    g.add_argument("--ga-window", type=int, default=2,
                   help="half-size of the depth window at each radar point (default: %(default)s)")
    g.add_argument("--ga-min-points", type=int, default=5,
                   help="minimum radar samples for a per-frame fit (default: %(default)s)")

    g = p.add_argument_group("analyses (require --radar cost)")
    g.add_argument("--assoc-only", action="store_true",
                   help="implies --radar cost; image overlay only (no cost curve or factor panels)")
    g.add_argument("--eval-assoc", action="store_true",
                   help="score the association against annotations")
    g.add_argument("--eval-gt", choices=("boxes", "lidarseg", "panoptic"), default="boxes",
                   help="ground truth for --eval-assoc (default: %(default)s)")
    g.add_argument("--dense-depth", action="store_true",
                   help="dense metric depth from per-segment radar factors")
    g.add_argument("--dense-depth-classes", metavar="CLASS,...",
                   help="comma-separated classes for dense-depth evaluation (default: all)")
    g.add_argument("--bev-range", type=float, default=60.0,
                   help="forward range of the bird's-eye view in metres (default: %(default)s)")
    g.add_argument("--no-bev-boxes", action="store_true",
                   help="do not draw annotation boxes in the bird's-eye view")
    g.add_argument("--set", action="append", default=[], metavar="assoc.FIELD=VALUE",
                   help="override an AssocConfig field; repeatable")

    add_model_args(p)
    add_nesl_args(p)

    g = p.add_argument_group("analysis")
    g.add_argument("--erosion", type=int, default=2, help="(default: %(default)s)")
    g.add_argument("--min-pixels", type=int, default=50, help="(default: %(default)s)")

    g = p.add_argument_group("output")
    g.add_argument("--out-dir", default="results/nuscenes", help="(default: %(default)s)")
    g.add_argument("--save-arrays", action="store_true",
                   help="save panoptic and depth maps (.npy)")
    g.add_argument("--alpha", type=float, default=0.6, help="(default: %(default)s)")
    g.add_argument("--cmap", default="turbo", help="(default: %(default)s)")
    g.add_argument("--label-min-pixels", type=int, default=500, help="(default: %(default)s)")
    g.add_argument("--no-figures", action="store_true",
                   help="do not render or save any figure (PNG); tables, JSON and --save-arrays "
                        "output are still written")

    args = p.parse_args()
    if args.list_scenes:
        return args

    if args.all_scenes and args.scene is not None:
        p.error("--all-scenes and --scene are mutually exclusive")
    if not args.all_scenes and args.scene is None:
        args.scene = "0"

    if args.radar == "optimised":
        args.radar = "cost"
    if args.assoc_only:
        if args.radar == "heuristic":
            p.error("--assoc-only uses --radar cost")
        args.radar = "cost"

    _, metric = model_ids(args)
    if (args.eval_assoc or args.dense_depth) and args.radar != "cost":
        p.error("--eval-assoc and --dense-depth require --radar cost")
    if args.dense_depth_classes is not None:
        classes = {label.strip().lower() for label in args.dense_depth_classes.split(",")
                   if label.strip()}
        if not classes:
            p.error("--dense-depth-classes must contain at least one class")
        if not args.dense_depth:
            p.error("--dense-depth-classes requires --dense-depth")
        args.dense_depth_classes = classes
    if args.radar == "cost" and metric is None:
        p.error("--radar cost uses metric depth; add --depth metric or --depth both")

    if args.global_align != "off":
        if args.radar == "off":
            p.error("--global-align needs radar points; add --radar cost")
        if metric is None:
            p.error("--global-align uses metric depth; add --depth metric or --depth both")
        if args.global_align == "const" and (args.ga_const_scale is None or args.ga_const_scale <= 0):
            p.error("--global-align const needs a positive --ga-const-scale")

    args.assoc_cfg = AssocConfig()
    try:
        apply_overrides(args.set, {"assoc": args.assoc_cfg})
    except ValueError as e:
        p.error(str(e))
    if args.assoc_only:
        args.assoc_cfg.cost_curve = False
    if args.global_align != "off" and not any(
            s.split("=", 1)[0].strip() == "assoc.scale_init" for s in args.set):
        args.assoc_cfg.scale_init = 1.0            # depth is already aligned with radar
        print("Note: --global-align sets assoc.scale_init=1.0 (override with --set).")
    if args.dense_depth and args.lidar == "off":
        print("Note: --dense-depth without --lidar validate estimates depth but cannot evaluate it.")
    try:
        args.nesl = nesl_settings(args)      # None unless --lidar validate --dense-depth
    except ValueError as e:
        p.error(str(e))
    return args


# --------------------------------------------------------------------------- #
# Per-keyframe state and pooled totals
# --------------------------------------------------------------------------- #
@dataclass
class Frame:
    index: int
    sample_token: str
    cam_token: str
    image: object
    cam: CameraModel
    meta: dict
    stem: str
    out_dir: Path
    pred: dict = None
    results: list = None
    lidar_uvz: tuple = None
    lidar_scale: float = None      # LiDAR / metric depth (after global alignment, if any)
    ga: object = None              # GlobalAlignment


@dataclass
class Totals:
    eval_counts: Counter = field(default_factory=Counter)
    global_factors: list = field(default_factory=list)  # per frame: filtered per-point factors
    lidar_scales: list = field(default_factory=list)    # per frame: LiDAR / metric median scale
    ga: list = field(default_factory=list)              # per frame: global alignment summary
    dense: list = field(default_factory=list)           # per frame, at LiDAR pixels: base, aligned,
                                                        # LiDAR, segment depth, source, label, global
    seg_check: list = field(default_factory=list)       # per segment: factor vs LiDAR factor
    coverage: Counter = field(default_factory=Counter)
    saturation: Counter = field(default_factory=Counter)
    range_lidar: list = field(default_factory=list)
    range_radar: list = field(default_factory=list)
    nesl_class: list = field(default_factory=list)     # per frame: per-class metrics
    nesl: list = field(default_factory=list)           # per frame: Singh et al. protocol metrics


# --------------------------------------------------------------------------- #
# Metrics and printing helpers
# --------------------------------------------------------------------------- #
def depth_metrics(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    ok = np.isfinite(pred) & (pred > 0)
    pred, gt = pred[ok], gt[ok]
    if not len(gt):
        return None
    err = np.abs(pred - gt)
    r = np.maximum(pred / gt, gt / pred)
    return {"n": int(len(gt)), "abs_rel": round(float(np.mean(err / gt)), 4),
            "mae_m": round(float(np.mean(err)), 3),
            "rmse_m": round(float(np.sqrt(np.mean((pred - gt) ** 2))), 3),
            "delta_1_25": round(float(np.mean(r < 1.25)), 4)}


def depth_metrics_by_bin(pred, gt):
    out = {}
    for (lo, hi), name in zip(RANGE_BINS, BIN_NAMES):
        upper = gt <= hi if hi == DENSE_EVAL_MAX_DEPTH else gt < hi
        b = (gt >= lo) & upper
        out[name] = depth_metrics(pred[b], gt[b]) if b.any() else None
    return out


def dense_lidar_eval_mask(z, u, v, base_depth, aligned_depth, metric_valid,
                          max_depth=DENSE_EVAL_MAX_DEPTH):
    """Select in-range LiDAR points with valid base and aligned depth at (u, v)."""
    base = np.asarray(base_depth)[v, u]
    aligned = np.asarray(aligned_depth)[v, u]
    valid = np.asarray(metric_valid, dtype=bool)[v, u]
    return ((z > 0) & (z <= max_depth) & valid
            & np.isfinite(base) & (base > 0)
            & np.isfinite(aligned) & (aligned > 0))


def used_factors(assoc, cfg):
    """Per-point factors as used by segment_dense_depth (same assignment and filter)."""
    s = per_point_factors(assoc, cfg.seg_range_factor)[3]
    return s[np.isfinite(s) & (s >= cfg.seg_factor_min) & (s <= cfg.seg_factor_max)]


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _pct(x):
    return "-" if x is None else f"{100 * x:+.1f}%"


def _bias(x):
    return "-" if x is None else f"{100 * (np.exp(x) - 1):+.1f}%"


def _print_metrics(name, st):
    if st:
        mae = f"MAE {st['mae_m']:.2f} m  " if st.get("mae_m") is not None else ""
        print(f"  {name:<34} AbsRel {st['abs_rel']:.3f}  {mae}RMSE {st['rmse_m']:.2f} m  "
              f"d<1.25 {st['delta_1_25']:.3f}  (n={st['n']})")


def _print_vs_base(cmp, title):
    print(f"  {title}")
    print(f"    {'':<20}{'n':>8}{'base AbsRel':>13}{'new AbsRel':>12}{'change':>9}"
          f"{'base MAE':>10}{'new MAE':>9}{'base bias':>11}{'new bias':>10}{'win':>7}{'loss':>7}")

    def row(name, c):
        if not c:
            return
        b, n = c["base"], c["new"]
        mae = lambda s: "-" if s.get("mae_m") is None else f"{s['mae_m']:.2f}"
        print(f"    {name:<20}{c['n']:>8}{b['abs_rel']:>13.3f}{n['abs_rel']:>12.3f}"
              f"{_pct(c['rel_change_abs_rel']):>9}{mae(b):>10}{mae(n):>9}"
              f"{_bias(b['log_bias']):>11}{_bias(n['log_bias']):>10}"
              f"{100 * c['win_rate']:>6.0f}%{100 * c['loss_rate']:>6.0f}%")

    row("overall", cmp["overall"])
    for group in ("by_true_depth", "by_source", "by_class"):
        for k, c in cmp.get(group, {}).items():
            row(k, c)


def _print_overall(name, o):
    if o:
        print(f"{name}: AbsRel {o['base']['abs_rel']:.3f} -> {o['new']['abs_rel']:.3f} "
              f"({_pct(o['rel_change_abs_rel'])}), MAE {o['base']['mae_m']:.2f} -> "
              f"{o['new']['mae_m']:.2f} m, bias {_bias(o['base']['log_bias'])} -> "
              f"{_bias(o['new']['log_bias'])}, better at {100 * o['win_rate']:.0f}% / worse at "
              f"{100 * o['loss_rate']:.0f}% of LiDAR points")


def _print_assoc(metrics, header):
    n_pos = next(iter(metrics.values()))["n_pos"] if metrics else 0
    print(f"{header} (points with ground truth: {n_pos})")
    for m, s in metrics.items():
        line = (f"  {m:<15} recall {_f(s['recall'])}  precision {_f(s['precision'])}  "
                f"false-object {_f(s['false_object_rate'])}")
        if "recall_thing" in s:
            line += (f"  | thing {_f(s['recall_thing'])}  stuff {_f(s['recall_stuff'])}  "
                     f"label acc {_f(s['label_accuracy'])}  clutter assigned "
                     f"{_f(s['clutter_assigned_rate'])}")
        print(line)


def _print_bin_table(title, table, key, fmt):
    print(f"  {title}")
    print("    " + f"{'':<34}" + "".join(f"{b:>11}" for b in BIN_NAMES))
    for name, by in table.items():
        cells = [fmt.format(by[b][key]) if by.get(b) else "-" for b in BIN_NAMES]
        print(f"    {name:<34}" + "".join(f"{c:>11}" for c in cells))


def _print_ratio_table(title, columns):
    columns = {k: v for k, v in columns.items() if v}
    if not columns:
        return
    print(f"  {title}")
    print("    " + f"{'':<10}" + "".join(f"{k:>22}" for k in columns))
    for b in BIN_NAMES:
        cells = [f"{c[b]['median']:.3f} (n={c[b]['n']})" if b in c else "-"
                 for c in columns.values()]
        print(f"    {b:<10}" + "".join(f"{x:>22}" for x in cells))


def _print_saturation(sat):
    print("  LiDAR points excluded because metric depth is saturated or invalid:")
    print("    " + f"{'':<10}" + "".join(f"{b:>11}" for b in BIN_NAMES))
    cells = ["-" if sat[b]["excluded_frac"] is None else f"{100 * sat[b]['excluded_frac']:.1f}%"
             for b in BIN_NAMES]
    print("    " + f"{'excluded':<10}" + "".join(f"{c:>11}" for c in cells))
    print("    " + f"{'points':<10}" + "".join(f"{sat[b]['lidar_points']:>11}" for b in BIN_NAMES))


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #
def run_global_alignment(args, f, pts, id2label, totals):
    """Align the metric depth with projected raw radar depth (before association).
    Keeps the original in pred['metric_depth_raw']; pred['metric_depth'] becomes
    the aligned depth used by every later step."""
    pred, cfg = f.pred, args.assoc_cfg
    raw = pred["metric_depth"]
    pred["metric_depth_raw"] = raw

    excl_labels = {l.lower() for l in getattr(cfg, "seg_exclude_labels", ("sky",))}
    excl_ids = [s["id"] for s in pred["segments_info"]
                if id2label[s["label_id"]].lower() in excl_labels]
    exclude = np.isin(pred["seg_map"], excl_ids) if excl_ids else None

    D, Z, _ = radar_samples(pts, f.cam, np.where(pred["metric_valid"], raw, np.nan), cfg,
                            window=args.ga_window, exclude=exclude)
    ga = fit_global_alignment(D, Z, args.global_align, args.ga_space,
                              const_scale=args.ga_const_scale, min_points=args.ga_min_points)
    f.ga = ga
    if ga.method != "off":
        aligned = ga.apply(raw).astype(np.float32)
        pred["metric_depth"] = aligned
        pred["metric_valid"] = pred["metric_valid"] & np.isfinite(aligned)

    info = {**ga.to_dict(), **alignment_residuals(ga, D, Z)}
    f.meta["global_alignment"] = info
    totals.ga.append(info)
    unit = "1/m" if ga.space == "inverse" else "m"
    fac = ", ".join(f"{k} m {v}" for k, v in info["factor_at_m"].items())
    res = ""
    if info.get("rel_residual_before") is not None:
        res = (f"; radar residual {100 * info['rel_residual_before']:.1f}% -> "
               f"{_f(None if info.get('rel_residual_after') is None else 100 * info['rel_residual_after'], 1)}%")
    print(f"Global alignment ({args.global_align} -> {ga.method}, {ga.space} space): "
          f"{ga.n_points} radar samples, scale {ga.scale:.3f}, shift {ga.shift:+.3f} {unit}, "
          f"{ga.n_inliers} inliers; factor {fac}{res}" + (f"  [{ga.note}]" if ga.note else ""))


def run_lidar(f):
    pred = f.pred
    u, v, z = project_lidar(nusc, f.sample_token, f.cam_token)
    f.lidar_uvz = (u, v, z)
    lv = add_lidar_stats(f.results, pred["seg_map"], pred["closeness"], u, v, z,
                         metric_depth=pred["metric_depth"], metric_valid=pred["metric_valid"])
    f.meta["lidar_validation"] = lv
    if lv.get("metric_vs_lidar"):
        f.lidar_scale = lv["metric_vs_lidar"]["median_scale_gt_over_pred"]


def run_radar_heuristic(f, pts):
    pred = f.pred
    proj = project_zero_elevation(pts, f.cam)
    if pred["metric_depth"] is not None:
        metric = np.where(pred["metric_valid"], pred["metric_depth"], np.inf)
        source = "metric model" + (" (globally aligned)" if "metric_depth_raw" in pred else " (unscaled)")
    else:
        metric, source = None, "none (window search)"
    rep = add_radar_stats(f.results, pred["seg_map"], proj, f.cam.fy, metric)
    rep["depth_source"] = source
    f.meta["radar"] = rep
    print(f"Radar ({rep['method']}, depth: {source}): {rep['radar_points_assigned']}/"
          f"{rep['radar_points_in_image']} points assigned to {rep['segments_with_radar']} segments")


def collect_range_points(f, assoc, status, totals):
    """LiDAR and associated radar points for the depth-vs-range plot (metric depth
    after global alignment, if enabled)."""
    lidar = None
    if f.lidar_uvz is not None:
        u, v, z = f.lidar_uvz
        md = np.where(f.pred["metric_valid"], f.pred["metric_depth"], np.nan)[v, u]
        ok = np.isfinite(md) & (z > 0) & (z <= DENSE_EVAL_MAX_DEPTH)
        lidar = (z[ok].astype(float), md[ok].astype(float))
        totals.range_lidar.append(lidar)
    idx = np.flatnonzero((assoc.A != NONE) & (assoc.k_match != NONE))
    d = assoc.px_d[assoc.k_match[idx]]
    radar = {"z": assoc.pair_s[idx] * d, "d": d,
             "thing": np.array([assoc.labels[j] in EXTENT for j in assoc.A[idx]], dtype=bool),
             "status": None if status is None else np.asarray(status, dtype=object)[idx]}
    totals.range_radar.append(radar)
    render_depth_vs_range(f.out_dir / f"{f.stem}_depth_vs_range.png", lidar=lidar, radar=radar,
                          corr=None, title=f.stem)


def run_radar_cost(args, f, pts, totals):
    pred, cfg = f.pred, args.assoc_cfg
    print("Radar association (range-azimuth cost matrix, metric depth"
          + (", globally aligned" if f.ga is not None and f.ga.method != "off" else "") + "):")
    try:
        assoc = CostMatrixAssociator(pts, f.cam, pred["seg_map"], pred["metric_depth"],
                                     f.results, cfg, metric_valid=pred["metric_valid"])
        assoc.fit()
    except ValueError as e:
        print(f"Radar association skipped: {e}")
        return

    summary = assoc.summary()
    fac = used_factors(assoc, cfg)
    totals.global_factors.append(fac)
    summary["global_factor"] = round(float(np.median(fac)), 4) if len(fac) else None
    if f.lidar_scale is not None:
        summary["lidar_scale"] = f.lidar_scale
        totals.lidar_scales.append(f.lidar_scale)
        if summary["global_factor"] is not None:
            print(f"  global radar factor {summary['global_factor']:.3f} "
                  f"(n={len(fac)}), LiDAR scale {f.lidar_scale:.3f}")
    f.meta["radar_association"] = summary

    # Per-segment radar factors (needed by the tables and figures below)
    sd = None
    if args.dense_depth:
        sd = segment_dense_depth(assoc, pred["metric_depth"], pred["metric_valid"], exclude_labels=[])
        assoc.annotate_results(factor_of=sd.factor_of, fallback=sd.fallback_factor)
    else:
        assoc.annotate_results()

    status = None
    if args.eval_assoc:
        kw = {} if args.eval_gt == "boxes" else {"gt_source": args.eval_gt}
        ev, gt, obj_cols = evaluate_assignment(nusc, f.sample_token, f.cam_token, assoc,
                                               return_gt=True, **kw)
        summary["evaluation"] = ev
        totals.eval_counts.update(ev["counts"])
        status = assignment_status(assoc.A, gt, obj_cols, assoc.proj.valid)
        summary["evaluation_status"] = dict(Counter(status.tolist()))
        _print_assoc(ev["metrics"], f"Association vs {args.eval_gt}")

    table = assoc.point_table()
    if status is not None:
        for row, st in zip(table, status):
            row["eval_status"] = st
    save_json(table, f.out_dir / f"{f.stem}_radar_points.json")

    assoc_png = f.out_dir / f"{f.stem}_radar_assoc.png"
    if args.assoc_only:
        render_association_overlay(f.image, assoc, assoc_png, status=status)
    else:
        render_association_figure(f.image, assoc, assoc_png, seg_depth=sd,
                                  lidar_scale=f.lidar_scale, status=status)
    boxes = None if args.no_bev_boxes else annotation_footprints(nusc, f.sample_token, f.cam_token)
    render_bev(assoc, f.out_dir / f"{f.stem}_radar_bev.png", lidar_uvz=f.lidar_uvz,
               boxes=boxes, max_range=args.bev_range, seg_depth=sd)
    collect_range_points(f, assoc, status, totals)

    if sd is not None:
        run_dense_depth(args, f, assoc, sd, totals)


def run_dense_depth(args, f, assoc, sd, totals):
    """Report and evaluate the dense depth from per-segment radar factors, and
    compare it with the base Depth Anything depth and the globally aligned depth."""
    pred, cfg = f.pred, args.assoc_cfg
    sm = sd.summary()
    aligned_on = f.ga is not None and f.ga.method != "off"

    for r in f.results:                                   # per-segment table entries
        sid = int(r["segment_id"])
        r["depth_factor"] = round(sd.factor_of.get(sid, sd.fallback_factor), 3)
        r["depth_factor_source"] = "radar" if sid in sd.factor_of else "fallback"

    share = sm["pixel_share_own_radar"]
    print(f"Dense depth: {sm['segments_with_radar']} segments calibrated by their own radar points"
          f" ({'-' if share is None else f'{100 * share:.1f}%'} of valid pixels); fallback factor "
          f"{sd.fallback_factor:.3f} ({sd.fallback_method}) elsewhere; global factor "
          f"{sd.global_factor:.3f}" + (" (relative to the aligned depth)" if aligned_on else ""))
    totals.coverage["own"] += int((sd.source == SOURCE_OWN).sum())
    totals.coverage["fallback"] += int((sd.source == SOURCE_FALLBACK).sum())
    if args.save_arrays:
        np.save(f.out_dir / f"{f.stem}_depth_segment.npy", sd.depth)
        np.save(f.out_dir / f"{f.stem}_range_segment.npy", range_map(sd.depth, f.cam))
        np.save(f.out_dir / f"{f.stem}_depth_source.npy", sd.source)
        if aligned_on:
            np.save(f.out_dir / f"{f.stem}_depth_aligned.npy", pred["metric_depth"])
    f.meta["dense_depth"] = sm

    out_png = f.out_dir / f"{f.stem}_dense_depth.png"
    md = pred.get("metric_depth_raw", pred["metric_depth"]).astype(float)   # base Depth Anything
    ma = pred["metric_depth"].astype(float)                                 # after global alignment
    if f.lidar_uvz is None:
        render_segment_depth(f.image, assoc, sd, out_png, base_depth=md,
                             max_depth=DENSE_EVAL_MAX_DEPTH)
        return

    if not getattr(args, "legacy_eval", False):
        # The original pooled evaluation (occlusion-filtered LiDAR, up to 50 m) is off;
        # only the Singh et al. protocol is run. --legacy-eval brings the original back.
        u, v, z = f.lidar_uvz
        if getattr(args, "nesl", None):
            ne = nesl_evaluate_frame(
                nusc, f.sample_token, f.cam_token, args.nesl,
                mono=md, dense=sd.depth, valid=pred["metric_valid"],
                aligned=ma if aligned_on else None,
                classes=(assoc.seg_map, {int(r["segment_id"]): r["label"] for r in f.results}))
            f.meta["dense_depth"]["nesl_eval"] = ne
            totals.nesl.append(ne["maps"])
            totals.nesl_class.append(ne["by_class"])
            print("Singh et al. protocol (this frame; whole image, raw single-sweep LiDAR):")
            print(format_nesl_table(mean_over_frames([ne["maps"]])))
        visual_ok = dense_lidar_eval_mask(z, u, v, md, ma, pred["metric_valid"])
        render_segment_depth(f.image, assoc, sd, out_png,
                             lidar_uvz=(u[visual_ok], v[visual_ok], z[visual_ok].astype(float)),
                             base_depth=md, max_depth=DENSE_EVAL_MAX_DEPTH)
        return
 
    u, v, z = f.lidar_uvz
    raw, ali = md[v, u], ma[v, u]
    label_of = {int(r["segment_id"]): r["label"] for r in f.results}
    seg_ids_all = assoc.seg_map[v, u]
    labels_all = np.array([label_of.get(int(s_), "unlabelled") for s_ in seg_ids_all],
                          dtype=object)
    class_ok = np.ones(len(z), dtype=bool)
    if args.dense_depth_classes:
        class_ok = np.isin(np.char.lower(labels_all.astype(str)),
                           list(args.dense_depth_classes))

    in_range = (z > 0) & (z <= DENSE_EVAL_MAX_DEPTH)
    metric_valid_at_lidar = pred["metric_valid"][v, u]
    prediction_valid = (
        metric_valid_at_lidar & np.isfinite(raw) & (raw > 0)
        & np.isfinite(ali) & (ali > 0)
    )
    for (lo, hi), name in zip(RANGE_BINS, BIN_NAMES):
        upper = z <= hi if hi == DENSE_EVAL_MAX_DEPTH else z < hi
        b = class_ok & in_range & (z >= lo) & upper
        totals.saturation[f"{name}|total"] += int(b.sum())
        totals.saturation[f"{name}|valid"] += int((b & prediction_valid).sum())

    # Score the same in-range LiDAR points only where both metric maps are valid.
    visual_ok = dense_lidar_eval_mask(
        z, u, v, md, ma, pred["metric_valid"])
    ok = class_ok & visual_ok
    pm, pa, g = raw[ok], ali[ok], z[ok].astype(float)
    dn, src = sd.depth[v, u][ok].astype(float), sd.source[v, u][ok]
    seg_ids, lab = seg_ids_all[ok], labels_all[ok]
    if args.dense_depth_classes and not ok.any():
        print(f"No LiDAR points found for dense-depth classes "
              f"{', '.join(sorted(args.dense_depth_classes))}.")
    totals.dense.append({"pred": pm, "aligned": pa, "aligned_on": aligned_on, "gt": g,
                         "seg": dn, "src": src, "label": lab,
                         "global": sd.global_factor * pa, "lidar_scale": f.lidar_scale})

    maps = {"metric_unscaled": pm}
    if aligned_on:
        maps["radar_global_align"] = pa
    maps.update(radar_segment=dn, radar_global_scale=sd.global_factor * pa)
    if f.lidar_scale is not None:
        maps["oracle_lidar_scale"] = f.lidar_scale * pa
    class_note = (f", classes: {', '.join(sorted(args.dense_depth_classes))}"
                  if args.dense_depth_classes else "")
    print(f"Dense metric depth vs LiDAR (up to {DENSE_EVAL_MAX_DEPTH:.0f} m{class_note}):")
    rep = {}
    for name, m in maps.items():
        rep[name] = depth_metrics(m, g)
        _print_metrics(name, rep[name])
    for key, code in (("own_radar", SOURCE_OWN), ("fallback", SOURCE_FALLBACK)):
        b = src == code
        rep[f"radar_segment_{key}"] = depth_metrics(dn[b], g[b])
        _print_metrics(f"  radar_segment, {key} pixels", rep[f"radar_segment_{key}"])
    f.meta["dense_depth"]["lidar_comparison"] = rep

    if getattr(args, "nesl", None):
        # Singh et al. protocol: whole image, raw single-sweep LiDAR (no occlusion filter),
        # per-frame metrics at 50/70/80 m for the base metric map, the aligned map (if any)
        # and the radar dense map. Independent of --dense-depth-classes.
        ne = nesl_evaluate_frame(nusc, f.sample_token, f.cam_token, args.nesl,
                                 mono=md, dense=sd.depth, valid=pred["metric_valid"],
                                 aligned=ma if aligned_on else None,
                                 classes=(assoc.seg_map, label_of))
        f.meta["dense_depth"]["nesl_eval"] = ne
        totals.nesl.append(ne["maps"])
        totals.nesl_class.append(ne["by_class"])
        print("Singh et al. protocol (this frame; whole image, raw single-sweep LiDAR):")
        print(format_nesl_table(mean_over_frames([ne["maps"]])))

    # Comparisons on the same LiDAR points
    cmp = compare_frame(pm, dn, g, src, lab)
    f.meta["dense_depth"]["vs_base"] = cmp
    if aligned_on:
        _print_overall("Global alignment vs base Depth Anything",
                       compare_frame(pm, pa, g)["overall"])
        cmp_al = compare_frame(pa, dn, g, src, lab)
        f.meta["dense_depth"]["vs_aligned"] = cmp_al
        _print_overall("Radar per-segment vs global alignment", cmp_al["overall"])
    _print_overall("Radar per-segment vs base Depth Anything", cmp["overall"])
    save_json(per_segment(pm, dn, g, seg_ids, label_of, sd.factor_of, sd.fallback_factor,
                          factor_ref=pa),
              f.out_dir / f"{f.stem}_depth_vs_base_segments.json")

    # Validation: each segment's factor against its LiDAR factor (relative to the
    # depth the factors were estimated on, i.e. the aligned depth)
    excl = {l.lower() for l in getattr(cfg, "seg_exclude_labels", ())}
    for sid, (lfac, n) in segment_lidar_factors(
            assoc.seg_map, ma, u, v, z, max_depth=DENSE_EVAL_MAX_DEPTH,
            metric_valid=pred["metric_valid"]).items():
        label = label_of.get(sid, "?")
        if label.lower() in excl:
            continue
        if args.dense_depth_classes and label.lower() not in args.dense_depth_classes:
            continue
        totals.seg_check.append({"source": "radar" if sid in sd.factor_of else "fallback",
                                 "factor": sd.factor_of.get(sid, sd.fallback_factor),
                                 "lidar": lfac, "label": label})

    render_segment_depth(f.image, assoc, sd, out_png,
                         lidar_uvz=(u[visual_ok], v[visual_ok], z[visual_ok].astype(float)),
                         base_depth=md, max_depth=DENSE_EVAL_MAX_DEPTH)


def write_frame(args, f):
    pred = f.pred
    has_metric = pred["metric_depth"] is not None
    print()
    hide = RADAR_IGNORE if args.radar != "off" else ("sky",)
    print_table(f.results, lidar=args.lidar != "off", radar=args.radar != "off",
                metric=has_metric, corrected=args.dense_depth, hide_labels=hide)
    mv = (f.meta.get("lidar_validation") or {}).get("metric_vs_lidar")
    if mv:
        kind = "Aligned metric" if f.ga is not None and f.ga.method != "off" else "Metric"
        print(f"{kind} vs LiDAR: AbsRel {mv['abs_rel']:.3f}, d<1.25 {mv['delta_1.25']:.3f}, "
              f"median scale {mv['median_scale_gt_over_pred']:.3f} (n={mv['n']})")

    save_results(f.results, f.out_dir, f.stem)
    render_labeled_depth_image(
        f.image, pred["seg_map"], f.results, f.out_dir / f"{f.stem}_depth_labeled.png",
        alpha=args.alpha, cmap_name=args.cmap, label_min_pixels=args.label_min_pixels)
    save_json(f.meta, f.out_dir / f"{f.stem}_meta.json")
    if args.save_arrays:
        np.save(f.out_dir / f"{f.stem}_panoptic.npy", pred["seg_map"])
        if pred["raw_depth"] is not None:
            np.save(f.out_dir / f"{f.stem}_depth_raw.npy", pred["raw_depth"])
        if has_metric:
            np.save(f.out_dir / f"{f.stem}_depth_metric.npy",
                    pred.get("metric_depth_raw", pred["metric_depth"]))


def write_aggregate(args, scene, n_frames, totals, out_dir):
    cfg = getattr(args, "assoc_cfg", AssocConfig())
    agg = {"frames": n_frames,
           "settings": {"set": args.set, "lidar": args.lidar,
                        "global_align": getattr(args, "global_align", "off"),
                        "ga_space": getattr(args, "ga_space", "depth"),
                        "dense_depth_classes": (sorted(args.dense_depth_classes)
                                                if args.dense_depth_classes else None),
                        "assoc_only": getattr(args, "assoc_only", False),
                        "eval_gt": getattr(args, "eval_gt", "boxes"),
                        "assoc": {k: (sorted(v) if isinstance(v, frozenset) else v)
                                  for k, v in vars(cfg).items()}}}
    n_base = len(agg)

    # ---- Global alignment (before association) ----
    if totals.ga:
        act = [g for g in totals.ga if g["method"] != "off"]
        gaa = {"method": args.global_align, "space": args.ga_space,
               "frames": len(totals.ga), "frames_aligned": len(act)}
        if act:
            sc = np.array([g["scale"] for g in act], float)
            sh = np.array([g["shift"] for g in act], float)
            gaa.update(scale_median=round(float(np.median(sc)), 4),
                       scale_mean=round(float(np.mean(sc)), 4),      # use for --ga-const-scale
                       shift_median=round(float(np.median(sh)), 5))
            for k in ("rel_residual_before", "rel_residual_after"):
                vals = [g[k] for g in act if g.get(k) is not None]
                if vals:
                    gaa[f"{k}_median"] = round(float(np.median(vals)), 4)
        agg["global_alignment"] = gaa

    # ---- Global factor (single-scale baseline from the per-point factors) ----
    scene_factor = None
    if totals.global_factors:
        allf = np.concatenate(totals.global_factors)
        gf = {"n_points": int(len(allf))}
        if len(allf):
            scene_factor = float(np.median(allf))
            gf["scene_median"] = round(scene_factor, 4)
            gf["iqr"] = [round(float(np.percentile(allf, 25)), 4),
                         round(float(np.percentile(allf, 75)), 4)]
        if totals.lidar_scales:
            gf["lidar_scale_median"] = round(float(np.median(totals.lidar_scales)), 4)
        agg["global_factor"] = gf

    if totals.eval_counts:
        agg["association"] = summarise_counts(totals.eval_counts)

    # ---- Depth vs range ----
    if totals.range_radar:
        lidar = None
        if totals.range_lidar:
            lidar = tuple(np.concatenate([q[i] for q in totals.range_lidar]) for i in range(2))
        radar = {k: np.concatenate([q[k] for q in totals.range_radar]) for k in ("z", "d", "thing")}
        st = [q["status"] for q in totals.range_radar]
        radar["status"] = np.concatenate(st) if all(s is not None for s in st) else None
        render_depth_vs_range(out_dir / f"{scene['name']}_{args.camera}_depth_vs_range.png",
                              lidar=lidar, radar=radar, corr=None,
                              title=f"{scene['name']}: {n_frames} keyframe(s)")
        rng = {"radar_all": ratio_by_range(radar["z"], radar["z"] / radar["d"])}
        if radar["status"] is not None:
            for key in ("correct", "incorrect"):
                sel = radar["status"] == key
                rng[f"radar_{key}"] = ratio_by_range(radar["z"][sel], radar["z"][sel] / radar["d"][sel])
        if lidar is not None:
            rng["lidar"] = ratio_by_range(lidar[0], lidar[0] / lidar[1])
        agg["sensor_over_metric_by_sensor_depth"] = rng

    # ---- Dense depth ----
    if totals.dense:
        def cat(key):
            return np.concatenate([d[key] for d in totals.dense])

        P, A, G, Dn, Src = cat("pred"), cat("aligned"), cat("gt"), cat("seg"), cat("src")
        any_aligned = any(d["aligned_on"] for d in totals.dense)
        maps = {"metric_unscaled": P}
        if any_aligned:
            maps["radar_global_align"] = A
        maps.update({"radar_segment": Dn, "radar_global_scale_frame": cat("global")})
        if scene_factor is not None:
            maps["radar_global_scale_scene"] = scene_factor * A
        if all(d["lidar_scale"] is not None for d in totals.dense):
            maps["oracle_lidar_scale_frame"] = np.concatenate(
                [d["lidar_scale"] * d["aligned"] for d in totals.dense])
        agg["dense_depth"] = {k: depth_metrics(v, G) for k, v in maps.items()}
        agg["dense_depth_by_source"] = {
            name: {"share_of_lidar_points": round(float(b.mean()), 4),
                   **{k: depth_metrics(v[b], G[b]) for k, v in maps.items()}}
            for name, b in (("own_radar", Src == SOURCE_OWN), ("fallback", Src == SOURCE_FALLBACK))}
        agg["dense_depth_by_true_depth"] = {k: depth_metrics_by_bin(v, G) for k, v in maps.items()}

        # Radar-calibrated vs base Depth Anything (same points), with a frame bootstrap
        agg["vs_base"] = compare_frame(P, Dn, G, Src, cat("label"))
        agg["vs_base"]["bootstrap_frames"] = bootstrap_delta(
            [(d["pred"], d["seg"], d["gt"]) for d in totals.dense])
        if any_aligned:
            agg["align_vs_base"] = compare_frame(P, A, G)
            agg["vs_aligned"] = compare_frame(A, Dn, G, Src, cat("label"))
            agg["vs_aligned"]["bootstrap_frames"] = bootstrap_delta(
                [(d["aligned"], d["seg"], d["gt"]) for d in totals.dense])

    if totals.nesl:
        agg["nesl_eval"] = {"settings": args.nesl, "frames": len(totals.nesl),
                            "maps": mean_over_frames(totals.nesl),
                            "by_class": mean_over_frames_by_class(
                                totals.nesl_class, args.nesl["class_min_px"])}

    if totals.coverage:
        t = totals.coverage["own"] + totals.coverage["fallback"]
        agg["pixel_share_own_radar"] = round(totals.coverage["own"] / t, 4) if t else None

    if totals.seg_check:
        chk = {}
        for src in ("radar", "fallback"):
            q = [x for x in totals.seg_check if x["source"] == src]
            if q:
                e = np.array([x["factor"] / x["lidar"] - 1.0 for x in q])
                chk[src] = {"segments": len(q),
                            "median_rel_diff": round(float(np.median(e)), 4),
                            "median_abs_rel_diff": round(float(np.median(np.abs(e))), 4)}
        agg["segment_factor_vs_lidar"] = chk

    if totals.saturation:
        agg["saturation"] = {}
        for name in BIN_NAMES:
            t, v = totals.saturation[f"{name}|total"], totals.saturation[f"{name}|valid"]
            agg["saturation"][name] = {"lidar_points": t,
                                       "excluded_frac": round(1 - v / t, 4) if t else None}

    if len(agg) == n_base:
        return

    # ---- Print ----
    print(f"\nAggregate over {n_frames} keyframe(s) of {scene['name']}:")
    gaa = agg.get("global_alignment")
    if gaa:
        msg = (f"  global alignment ({gaa['method']}, {gaa['space']} space): "
               f"{gaa['frames_aligned']}/{gaa['frames']} frames aligned")
        if gaa.get("frames_aligned"):
            msg += (f", scale median {gaa['scale_median']:.3f} (mean {gaa['scale_mean']:.3f}), "
                    f"shift median {gaa['shift_median']:+.3f}")
            if "rel_residual_before_median" in gaa and "rel_residual_after_median" in gaa:
                msg += (f"; radar residual {100 * gaa['rel_residual_before_median']:.1f}% -> "
                        f"{100 * gaa['rel_residual_after_median']:.1f}%")
        print(msg)
    if "association" in agg:
        _print_assoc(agg["association"], f"Association vs {agg['settings']['eval_gt']}")
    rng = agg.get("sensor_over_metric_by_sensor_depth")
    if rng:
        _print_ratio_table("Sensor depth / metric depth, binned by sensor depth:",
                           {"LiDAR": rng.get("lidar"), "radar all": rng.get("radar_all"),
                            "radar correct": rng.get("radar_correct"),
                            "radar incorrect": rng.get("radar_incorrect")})
    gf = agg.get("global_factor", {})
    if "scene_median" in gf:
        msg = (f"  global radar factor (scene median of {gf['n_points']} per-point factors): "
               f"{gf['scene_median']:.3f}, IQR {gf['iqr'][0]:.3f}-{gf['iqr'][1]:.3f}")
        if "lidar_scale_median" in gf:
            msg += f"; LiDAR scale median {gf['lidar_scale_median']:.3f}"
        print(msg)

    if "dense_depth" in agg:
        share = agg.get("pixel_share_own_radar")
        print(f"  Dense depth vs LiDAR (own radar factor on "
              f"{'-' if share is None else f'{100 * share:.1f}%'} of valid pixels):")
        for m, o in agg["dense_depth"].items():
            _print_metrics(m, o)
        for name, by in agg["dense_depth_by_source"].items():
            print(f"  {name} pixels ({100 * by['share_of_lidar_points']:.1f}% of LiDAR points):")
            for m, o in by.items():
                if m != "share_of_lidar_points":
                    _print_metrics(m, o)
        _print_bin_table("AbsRel by true depth:", agg["dense_depth_by_true_depth"], "abs_rel", "{:.3f}")
        for key, title in (("vs_base", "Radar per-segment vs base Depth Anything"),
                           ("vs_aligned", "Radar per-segment vs global alignment")):
            if key not in agg:
                continue
            _print_vs_base(agg[key], f"{title} (same LiDAR points):")
            bs = agg[key].get("bootstrap_frames")
            if bs:
                print(f"    AbsRel change {bs['delta_abs_rel']:+.4f}, 95% interval over "
                      f"{bs['frames']} frames [{bs['ci95'][0]:+.4f}, {bs['ci95'][1]:+.4f}]; "
                      f"share of resamples not better {100 * bs['share_not_better']:.1f}%")
        if "align_vs_base" in agg:
            _print_overall("  Global alignment vs base Depth Anything",
                           agg["align_vs_base"]["overall"])
    if "nesl_eval" in agg:
        print(f"  Singh et al. protocol (whole image, raw single-sweep LiDAR; mean of per-frame "
              f"metrics over {agg['nesl_eval']['frames']} frames):")
        print(format_nesl_table(agg["nesl_eval"]["maps"]))
        tbl = format_class_tables(agg["nesl_eval"]["by_class"])
        if tbl:
            print("  Per class, monocular vs radar dense (classes with >= 200 valid pixels):")
            print(tbl)
    for src, c in agg.get("segment_factor_vs_lidar", {}).items():
        print(f"  segment factor vs LiDAR factor ({src}, {c['segments']} segments): "
              f"median difference {100 * c['median_rel_diff']:+.1f}%, "
              f"median |difference| {100 * c['median_abs_rel_diff']:.1f}%")
    if "saturation" in agg:
        _print_saturation(agg["saturation"])

    save_json(agg, out_dir / f"{scene['name']}_{args.camera}_aggregate.json")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def process_frame(args, pipeline, scene, tokens, idx, out_dir, totals):
    print(f"\n=== {scene['name']} | keyframe {idx} ===")
    image, cam_token, meta = load_camera_frame(nusc, scene, tokens[idx], args.camera, idx)
    f = Frame(idx, tokens[idx], cam_token, image, CameraModel.from_nusc(nusc, cam_token),
              meta, f"{scene['name']}_{idx:03d}_{args.camera}", out_dir)

    K = f.cam.K
    h_fov = 2 * np.degrees(np.arctan2(f.cam.width / 2, K[0, 0]))
    v_fov = 2 * np.degrees(np.arctan2(f.cam.height / 2, K[1, 1]))
    print(f"Horizontal FOV: {h_fov:.1f} deg, vertical FOV: {v_fov:.1f} deg")

    # 1. Segmentation and depth, optional segment splitting
    f.pred = pipeline(image)
    if split_method != "off":
        n0 = len(f.pred["segments_info"])
        kw = {"edge_thresh": 0.08} if split_method == "depth" else {}
        f.pred["seg_map"], f.pred["segments_info"] = split_segments(
            f.pred, pipeline.id2label, split_method, labels=split_labels,
            bands=False, **kw)
        print(f"Split {', '.join(split_labels)}: {n0} -> "
              f"{len(f.pred['segments_info'])} segments")

    # 2. Radar points and global alignment (before anything uses the metric depth)
    pts = None
    if args.radar != "off":
        pts = load_radar_points(nusc, f.sample_token, cam_token, nsweeps=args.radar_sweeps,
                                use_default_filters=not args.no_radar_filters)
        if args.global_align != "off":
            run_global_alignment(args, f, pts, pipeline.id2label, totals)

    # 3. Segment statistics and LiDAR validation (on the aligned depth, if enabled)
    f.results = compute_segment_depths(
        f.pred["seg_map"], f.pred["segments_info"], pipeline.id2label, f.pred["closeness"],
        erosion_px=args.erosion, min_pixels=args.min_pixels,
        metric_depth=f.pred["metric_depth"], metric_valid=f.pred["metric_valid"],
        stuff_classes=pipeline.stuff_classes)
    if args.lidar != "off":
        run_lidar(f)

    # 4. Radar association and dense depth
    if pts is not None and f.results:
        if args.radar == "heuristic":
            run_radar_heuristic(f, pts)
        else:
            run_radar_cost(args, f, pts, totals)

    write_frame(args, f)
    return {**f.meta, "n_segments": len(f.results),
            "nearest": f.results[0]["label"] if f.results else None}


def main():
    global nusc
    args = parse_args()
    if args.no_figures:
        disable_figures()
        if getattr(args, "assoc_only", False):
            print("Note: --assoc-only only produces the association overlay image, "
                  "which --no-figures turns off.")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    if args.list_scenes:
        list_scenes(nusc)
        return

    if args.eval_assoc and args.eval_gt != "boxes" and not getattr(nusc, args.eval_gt, None):
        raise SystemExit(f"error: nuScenes-{args.eval_gt} not found in {args.dataroot}")

    if args.all_scenes:
        scenes = list(nusc.scene)
        print(f"Running on all {len(scenes)} scenes.")
    else:
        try:
            scenes = [resolve_scene(nusc, args.scene)]
        except ValueError as e:
            raise SystemExit(f"error: {e}")

    pipeline = build_pipeline(args)
    base_out_dir = Path(args.out_dir)
    base_out_dir.mkdir(parents=True, exist_ok=True)

    for scene in scenes:
        print(f"\n{'=' * 60}\nScene: {scene['name']} - {scene['description']}\n{'=' * 60}")
        tokens = scene_sample_tokens(nusc, scene)
        try:
            indices = parse_samples(args.samples, len(tokens))
        except ValueError as e:
            if not args.all_scenes:
                raise SystemExit(f"error: {e}")
            print(f"Skipping {scene['name']}: {e}")
            continue
        if not indices:
            print(f"Skipping {scene['name']}: no keyframes selected.")
            continue

        print(f"Processing {len(indices)} of {len(tokens)} keyframes ({args.camera})"
              + (" - association overlay only" if args.assoc_only else ""))
        out_dir = base_out_dir / scene["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        summary, totals = [], Totals()

        for idx in indices:
            summary.append(process_frame(args, pipeline, scene, tokens, idx, out_dir, totals))

        if len(summary) > 1:
            save_json(summary, out_dir / f"{scene['name']}_{args.camera}_summary.json")
        write_aggregate(args, scene, len(indices), totals, out_dir)


if __name__ == "__main__":
    main()
