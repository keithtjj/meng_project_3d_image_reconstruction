#!/usr/bin/env python3
"""
run_nuscenes.py
---------------
Segmentation and depth estimation on nuScenes camera keyframes (v1.0-mini by
default), with optional LiDAR validation and radar association.

Per keyframe:
  * per-segment depth statistics and a labelled depth image
  * --lidar validate     compare depth estimates with projected LiDAR
  * --radar heuristic    window / depth-consistent radar association
  * --radar optimised    cost-matrix assignment of radar points to segments,
                         cost exp(|Z - s*D|), metric depth scale s optimised
                         (requires --depth metric or --depth both), with
      --eval-assoc       scoring against 3D box annotations
      --dense-depth      whole-image metric depth with the fitted scale,
                         compared with LiDAR when --lidar validate is set
Results are pooled over the selected keyframes into
<scene>_<camera>_aggregate.json.

Usage:
    python run_nuscenes.py --list-scenes
    python run_nuscenes.py --scene scene-0061 --samples 1 --depth metric \\
        --lidar validate --radar optimised --eval-assoc --dense-depth
    python run_nuscenes.py --scene scene-0061 --samples all --depth metric \\
        --radar optimised --eval-assoc --set assoc.tau_rel=0.05
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

from segdepth.analysis import compute_segment_depths
from segdepth.cli import add_model_args, apply_overrides, build_pipeline, model_ids, parse_samples
from segdepth.config import AssocConfig
from segdepth.nusc.assignment_eval import (annotation_footprints, evaluate_assignment,
                                           summarise_counts)
from segdepth.nusc.radar_association import (CostMatrixAssociator, render_association_figure,
                                             render_bev)
from segdepth.nusc.lidar import add_lidar_stats, project_lidar
from segdepth.nusc.radar_heuristic import add_radar_stats, project_zero_elevation
from segdepth.nusc.scenes import (CAMERAS, list_scenes, load_camera_frame,
                                  resolve_scene, scene_sample_tokens)
from segdepth.nusc.sensors import CameraModel, load_radar_points
from segdepth.reporting import print_table, save_json, save_results
from segdepth.visualisation import render_labeled_depth_image

DENSE_EVAL_MAX_DEPTH = 80.0     # metric outdoor model range


# --------------------------------------------------------------------------- #
# Arguments
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)

    g = p.add_argument_group("dataset")
    g.add_argument("--dataroot", default="nscenes", help="(default: %(default)s)")
    g.add_argument("--version", default="v1.0-mini", help="(default: %(default)s)")
    g.add_argument("--list-scenes", action="store_true", help="list scenes and exit")
    g.add_argument("--scene", default="0", help="scene name or index (default: first scene)")
    g.add_argument("--samples", default="0", metavar="SPEC",
                   help="keyframes: all, 5, 0-9 or 0,4,10-12 (default: %(default)s)")
    g.add_argument("--camera", default="CAM_FRONT", choices=CAMERAS)

    g = p.add_argument_group("sensors")
    g.add_argument("--lidar", choices=("off", "validate"), default="off",
                   help="compare depth estimates with projected LiDAR (default: off)")
    g.add_argument("--radar", choices=("off", "heuristic", "optimised"), default="off",
                   help="radar association method (default: off)")
    g.add_argument("--radar-sweeps", type=int, default=3,
                   help="sweeps accumulated per radar (default: %(default)s)")
    g.add_argument("--no-radar-filters", action="store_true",
                   help="keep radar points removed by the devkit's quality filters")

    g = p.add_argument_group("analyses (require --radar optimised)")
    g.add_argument("--eval-assoc", action="store_true",
                   help="score the association against 3D box annotations")
    g.add_argument("--dense-depth", action="store_true",
                   help="whole-image metric depth with the fitted scale")
    g.add_argument("--set", action="append", default=[], metavar="assoc.FIELD=VALUE",
                   help="override an AssocConfig field; repeatable")
    g.add_argument("--bev-range", type=float, default=80.0,
                   help="forward range of the bird's-eye view plot in metres (default: %(default)s)")
    g.add_argument("--no-bev-boxes", action="store_true",
                   help="do not draw annotation boxes in the bird's-eye view")


    add_model_args(p)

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

    args = p.parse_args()
    if args.list_scenes:
        return args

    _, metric = model_ids(args)
    if (args.eval_assoc or args.dense_depth) and args.radar != "optimised":
        p.error("--eval-assoc and --dense-depth require --radar optimised")
    if args.radar == "optimised" and metric is None:
        p.error("--radar optimised uses metric depth; add --depth metric or --depth both")

    args.assoc_cfg = AssocConfig()
    try:
        apply_overrides(args.set, {"assoc": args.assoc_cfg})
    except ValueError as e:
        p.error(str(e))
    if args.dense_depth and args.lidar == "off":
        print("Note: --dense-depth without --lidar validate estimates depth but cannot evaluate it.")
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
    lidar_scale: float = None


@dataclass
class Totals:
    eval_counts: Counter = field(default_factory=Counter)
    depth_sums: Counter = field(default_factory=Counter)
    scales: list = field(default_factory=list)          # (fitted scale, LiDAR scale or None)


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #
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
        source = "metric model (unscaled)"
    else:
        metric, source = None, "none (window search)"
    rep = add_radar_stats(f.results, pred["seg_map"], proj, f.cam.fy, metric)
    rep["depth_source"] = source
    f.meta["radar"] = rep
    print(f"Radar ({rep['method']}, depth: {source}): {rep['radar_points_assigned']}/"
          f"{rep['radar_points_in_image']} points assigned to {rep['segments_with_radar']} segments")


def run_radar_optimised(args, f, pts, totals):
    pred = f.pred
    print("Assigning radar points to segments (cost matrix, metric depth)...")
    try:
        assoc = CostMatrixAssociator(pts, f.cam, pred["seg_map"], pred["metric_depth"],
                                     f.results, args.assoc_cfg,
                                     metric_valid=pred["metric_valid"])
        summary = assoc.fit()
    except ValueError as e:
        print(f"Radar association skipped: {e}")
        return
    if f.lidar_scale is not None:
        summary["lidar_scale"] = f.lidar_scale
        print(f"  LiDAR scale for comparison: {f.lidar_scale:.3f}")
    totals.scales.append((summary["scale"], f.lidar_scale))
    f.meta["radar_association"] = summary
    assoc.annotate_results()

    save_json(assoc.point_table(), f.out_dir / f"{f.stem}_radar_points.json")
    render_association_figure(f.image, assoc, f.out_dir / f"{f.stem}_radar_assoc.png",
                              lidar_scale=f.lidar_scale)
    boxes = None if args.no_bev_boxes else annotation_footprints(nusc, f.sample_token, f.cam_token)
    render_bev(assoc, f.out_dir / f"{f.stem}_radar_bev.png", lidar_uvz=f.lidar_uvz,
               boxes=boxes, max_range=args.bev_range)

    if args.eval_assoc:
        ev = evaluate_assignment(nusc, f.sample_token, f.cam_token, assoc)
        summary["evaluation"] = ev
        totals.eval_counts.update(ev["counts"])
        print(f"Association vs annotations: {ev['metrics']}")

    if args.dense_depth:
        run_dense_depth(args, f, assoc, totals)


def _depth_sums(p, g):
    r = np.maximum(p / g, g / p) if len(g) else np.zeros(0)
    return {"n": int(len(g)), "abs_rel": float(np.sum(np.abs(p - g) / g)),
            "sq": float(np.sum((p - g) ** 2)), "delta": int(np.sum(r < 1.25))}


def _depth_stats(s):
    n = s["n"]
    if not n:
        return None
    return {"n": n, "abs_rel": round(s["abs_rel"] / n, 4),
            "rmse_m": round(float(np.sqrt(s["sq"] / n)), 3),
            "delta_1_25": round(s["delta"] / n, 4)}


def run_dense_depth(args, f, assoc, totals):
    pred = f.pred
    md = np.where(pred["metric_valid"], pred["metric_depth"], np.nan).astype(np.float32)
    maps = {"metric_unscaled": md, "metric_radar_scaled": md * assoc.scale}
    if f.lidar_scale is not None:
        maps["metric_lidar_scaled"] = md * f.lidar_scale          # oracle upper bound
    if args.save_arrays:
        np.save(f.out_dir / f"{f.stem}_depth_radar_scaled.npy", maps["metric_radar_scaled"])
    f.meta["dense_depth"] = {"scale": assoc.scale}
    if f.lidar_uvz is None:
        return

    u, v, z = f.lidar_uvz
    common = np.isfinite(md[v, u]) & (z > 0) & (z <= DENSE_EVAL_MAX_DEPTH)
    rep = {}
    print(f"\nDense metric depth vs LiDAR ({int(common.sum())} points up to "
          f"{DENSE_EVAL_MAX_DEPTH:.0f} m):")
    for name, m in maps.items():
        sums = _depth_sums(m[v, u][common].astype(float), z[common].astype(float))
        for k, val in sums.items():
            totals.depth_sums[f"{name}|{k}"] += val
        rep[name] = st = _depth_stats(sums)
        if st:
            print(f"  {name:<22} AbsRel {st['abs_rel']:.3f}  RMSE {st['rmse_m']:.2f} m  "
                  f"d<1.25 {st['delta_1_25']:.3f}")
    f.meta["dense_depth"]["lidar_comparison"] = rep


def write_frame(args, f):
    pred = f.pred
    has_metric = pred["metric_depth"] is not None
    print()
    print_table(f.results, lidar=args.lidar != "off", radar=args.radar != "off", metric=has_metric)
    lv = f.meta.get("lidar_validation")
    if lv:
        print(f"\nSpearman rho (relative depth vs LiDAR): "
              f"{lv['spearman_rho_reldepth_vs_lidar']} over {lv['segments_with_lidar']} segments")
        if has_metric:
            print(f"Metric depth vs LiDAR: {lv.get('metric_vs_lidar')}")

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
            np.save(f.out_dir / f"{f.stem}_depth_metric.npy", pred["metric_depth"])


def write_aggregate(args, scene, n_frames, totals, out_dir):
    agg = {"frames": n_frames, "settings": {"set": args.set, "lidar": args.lidar}}
    if totals.scales:
        s = np.array([a for a, _ in totals.scales])
        sc = {"per_frame": [round(float(a), 4) for a in s],
              "median": round(float(np.median(s)), 4),
              "iqr": [round(float(np.percentile(s, 25)), 4), round(float(np.percentile(s, 75)), 4)]}
        pairs = np.array([(a, b) for a, b in totals.scales if b is not None])
        if len(pairs):
            sc["lidar_median"] = round(float(np.median(pairs[:, 1])), 4)
            sc["median_abs_diff_vs_lidar"] = round(float(np.median(np.abs(pairs[:, 0] - pairs[:, 1]))), 4)
        agg["scale"] = sc
    if totals.eval_counts:
        agg["association"] = summarise_counts(totals.eval_counts)
    if totals.depth_sums:
        nested = {}
        for key, val in totals.depth_sums.items():
            name, fld = key.split("|")
            nested.setdefault(name, {})[fld] = val
        agg["dense_depth"] = {name: _depth_stats(s) for name, s in nested.items()}
    if len(agg) == 2:
        return

    print(f"\nAggregate over {n_frames} keyframe(s):")
    if "scale" in agg:
        sc = agg["scale"]
        line = f"  fitted scale: median {sc['median']} (IQR {sc['iqr'][0]}-{sc['iqr'][1]})"
        if "lidar_median" in sc:
            line += f"; LiDAR median {sc['lidar_median']}, median |diff| {sc['median_abs_diff_vs_lidar']}"
        print(line)
    for m, s in agg.get("association", {}).items():
        print(f"  {m:<10} recall {s['recall']}  precision {s['precision']}  "
              f"false-object {s['false_object_rate']}  (n_pos {s['n_pos']})")
    for m, o in agg.get("dense_depth", {}).items():
        if o:
            print(f"  {m:<22} AbsRel {o['abs_rel']:.3f}  RMSE {o['rmse_m']:.2f} m  "
                  f"d<1.25 {o['delta_1_25']:.3f}  (n={o['n']})")
    save_json(agg, out_dir / f"{scene['name']}_{args.camera}_aggregate.json")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    global nusc
    args = parse_args()
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    if args.list_scenes:
        list_scenes(nusc)
        return

    try:
        scene = resolve_scene(nusc, args.scene)
        tokens = scene_sample_tokens(nusc, scene)
        indices = parse_samples(args.samples, len(tokens))
    except ValueError as e:
        raise SystemExit(f"error: {e}")

    print(f"Scene: {scene['name']} - {scene['description']}")
    print(f"Processing {len(indices)} of {len(tokens)} keyframes ({args.camera})")

    pipeline = build_pipeline(args)
    out_dir = Path(args.out_dir) / scene["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, totals = [], Totals()

    for idx in indices:
        print(f"\n=== {scene['name']} | keyframe {idx} ===")
        image, cam_token, meta = load_camera_frame(nusc, scene, tokens[idx], args.camera, idx)
        f = Frame(idx, tokens[idx], cam_token, image, CameraModel.from_nusc(nusc, cam_token),
                  meta, f"{scene['name']}_{idx:03d}_{args.camera}", out_dir)

        f.pred = pipeline(image)
        f.results = compute_segment_depths(
            f.pred["seg_map"], f.pred["segments_info"], pipeline.id2label, f.pred["closeness"],
            erosion_px=args.erosion, min_pixels=args.min_pixels,
            metric_depth=f.pred["metric_depth"], metric_valid=f.pred["metric_valid"])

        if args.lidar != "off":
            run_lidar(f)
        if args.radar != "off" and f.results:
            pts = load_radar_points(nusc, f.sample_token, cam_token, nsweeps=args.radar_sweeps,
                                    use_default_filters=not args.no_radar_filters)
            if args.radar == "heuristic":
                run_radar_heuristic(f, pts)
            else:
                run_radar_optimised(args, f, pts, totals)

        write_frame(args, f)
        summary.append({**f.meta, "n_segments": len(f.results),
                        "nearest": f.results[0]["label"] if f.results else None})

    if len(summary) > 1:
        save_json(summary, out_dir / f"{scene['name']}_{args.camera}_summary.json")
    write_aggregate(args, scene, len(indices), totals, out_dir)


if __name__ == "__main__":
    main()
