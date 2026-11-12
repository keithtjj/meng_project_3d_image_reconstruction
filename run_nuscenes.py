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
  * --radar cost         two-stage cost-matrix association (requires metric depth):
                           stage 1  assign radar points to segments with cost
                                    exp(|Z - s*D| / tau) at a fixed scale (default 1)
                           stage 2  depth scale = median Z / D over associated points
      --eval-assoc       score the association against 3D box annotations
      --dense-depth      whole-image metric depth with the stage 2 scale,
                         compared with LiDAR when --lidar validate is set
Results are pooled over the selected keyframes into
<scene>_<camera>_aggregate.json, including a depth scale pooled over the scene
and radar / LiDAR ratios per range bin.

Usage:
    python run_nuscenes.py --list-scenes
    python run_nuscenes.py --scene scene-0061 --samples all --depth metric \\
        --lidar validate --radar cost --eval-assoc --dense-depth
    python run_nuscenes.py --scene scene-0061 --samples all --depth metric \\
        --radar cost --set assoc.scale_source=single --set assoc.scale_gate_factor=2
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
from segdepth.nusc.lidar import add_lidar_stats, project_lidar
from segdepth.nusc.radar_association import (CostMatrixAssociator, curve_minimum,
                                             ratio_by_range, render_association_figure,
                                             render_bev)
from segdepth.nusc.radar_heuristic import add_radar_stats, project_zero_elevation
from segdepth.nusc.scenes import (CAMERAS, list_scenes, load_camera_frame,
                                  resolve_scene, scene_sample_tokens)
from segdepth.nusc.sensors import CameraModel, load_radar_points
from segdepth.reporting import print_table, save_json, save_results
from segdepth.visualisation import render_labeled_depth_image

DENSE_EVAL_MAX_DEPTH = 80.0     # metric outdoor model range

nusc = None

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
    g.add_argument("--radar", choices=("off", "heuristic", "cost", "optimised"), default="off",
                   help="radar association; 'optimised' is an alias of 'cost' (default: off)")
    g.add_argument("--radar-sweeps", type=int, default=3,
                   help="sweeps accumulated per radar (default: %(default)s)")
    g.add_argument("--no-radar-filters", action="store_true",
                   help="keep radar points removed by the devkit's quality filters")

    g = p.add_argument_group("analyses (require --radar cost)")
    g.add_argument("--eval-assoc", action="store_true",
                   help="score the association against 3D box annotations")
    g.add_argument("--dense-depth", action="store_true",
                   help="whole-image metric depth with the stage 2 depth scale")
    g.add_argument("--bev-range", type=float, default=60.0,
                   help="forward range of the bird's-eye view in metres (default: %(default)s)")
    g.add_argument("--no-bev-boxes", action="store_true",
                   help="do not draw annotation boxes in the bird's-eye view")
    g.add_argument("--set", action="append", default=[], metavar="assoc.FIELD=VALUE",
                   help="override an AssocConfig field; repeatable")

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
    if args.radar == "optimised":
        args.radar = "cost"

    _, metric = model_ids(args)
    if (args.eval_assoc or args.dense_depth) and args.radar != "cost":
        p.error("--eval-assoc and --dense-depth require --radar cost")
    if args.radar == "cost" and metric is None:
        p.error("--radar cost uses metric depth; add --depth metric or --depth both")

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
    scales: list = field(default_factory=list)        # (depth scale, assoc scale, LiDAR scale or None)
    radar_pairs: list = field(default_factory=list)   # (radar range, per-pair scale) arrays
    scale_curves: list = field(default_factory=list)  # registration curves on the common grid
    grid_s: object = None
    dense: list = field(default_factory=list)

# --------------------------------------------------------------------------- #
# Depth metrics
# --------------------------------------------------------------------------- #
def depth_metrics(pred, gt):
    if not len(gt):
        return None
    r = np.maximum(pred / gt, gt / pred)
    return {"n": int(len(gt)), "abs_rel": round(float(np.mean(np.abs(pred - gt) / gt)), 4),
            "rmse_m": round(float(np.sqrt(np.mean((pred - gt) ** 2))), 3),
            "delta_1_25": round(float(np.mean(r < 1.25)), 4)}


def _print_metrics(name, st):
    if st:
        print(f"  {name:<28} AbsRel {st['abs_rel']:.3f}  RMSE {st['rmse_m']:.2f} m  "
              f"d<1.25 {st['delta_1_25']:.3f}  (n={st['n']})")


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


def run_radar_cost(args, f, pts, totals):
    pred = f.pred
    print("Radar association (two-stage cost matrix, metric depth):")
    try:
        assoc = CostMatrixAssociator(pts, f.cam, pred["seg_map"], pred["metric_depth"],
                                     f.results, args.assoc_cfg,
                                     metric_valid=pred["metric_valid"])
        assoc.fit()
    except ValueError as e:
        print(f"Radar association skipped: {e}")
        return
    assoc.estimate_depth_scale()
    summary = assoc.summary()
    if f.lidar_scale is not None:
        summary["lidar_scale"] = f.lidar_scale
        print(f"  LiDAR scale for comparison: {f.lidar_scale:.3f}")
    totals.scales.append((assoc.depth_scale, assoc.assoc_scale, f.lidar_scale))
    totals.radar_pairs.append((assoc.scale_Z, assoc.scale_pair_s))
    if assoc.scale_curve is not None:
        totals.scale_curves.append(assoc.scale_curve)
        totals.grid_s = assoc.grid_s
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


def run_dense_depth(args, f, assoc, totals):
    pred = f.pred
    md = np.where(pred["metric_valid"], pred["metric_depth"], np.nan).astype(np.float32)
    s = assoc.depth_scale
    if args.save_arrays:
        np.save(f.out_dir / f"{f.stem}_depth_assoc_scaled.npy", md * s)
    f.meta["dense_depth"] = {"scale": s, "scale_source": assoc.depth_scale_info["source"]}
    if f.lidar_uvz is None:
        return

    u, v, z = f.lidar_uvz
    common = np.isfinite(md[v, u]) & (z > 0) & (z <= DENSE_EVAL_MAX_DEPTH)
    pm, g = md[v, u][common].astype(float), z[common].astype(float)
    totals.dense.append({"pred": pm, "gt": g, "s_frame": s, "s_lidar": f.lidar_scale})

    scales = {"metric_unscaled": 1.0, "metric_assoc_scaled": s}
    if f.lidar_scale is not None:
        scales["metric_lidar_scaled"] = f.lidar_scale            # oracle upper bound
    print(f"\nDense metric depth vs LiDAR (up to {DENSE_EVAL_MAX_DEPTH:.0f} m):")
    rep = {}
    for name, k in scales.items():
        rep[name] = depth_metrics(k * pm, g)
        _print_metrics(name, rep[name])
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
    agg = {"frames": n_frames,
           "settings": {"set": args.set, "lidar": args.lidar,
                        "assoc": {k: (sorted(v) if isinstance(v, frozenset) else v)
                                  for k, v in vars(args.assoc_cfg).items()}
                        if hasattr(args, "assoc_cfg") else None}}
    n_base = len(agg)

    scene_scale = None
    if totals.scales:
        ds = np.array([a for a, _, _ in totals.scales])
        sa = np.array([b for _, b, _ in totals.scales])
        sc = {"per_frame": [round(float(a), 4) for a in ds],
              "median": round(float(np.median(ds)), 4),
              "iqr": [round(float(np.percentile(ds, 25)), 4), round(float(np.percentile(ds, 75)), 4)],
              "assoc_scale_median": round(float(np.median(sa)), 4)}
        lid = np.array([(a, c) for a, _, c in totals.scales if c is not None])
        if len(lid):
            sc["lidar_median"] = round(float(np.median(lid[:, 1])), 4)
            sc["median_abs_diff_vs_lidar"] = round(float(np.median(np.abs(lid[:, 0] - lid[:, 1]))), 4)
        R = np.concatenate([q[0] for q in totals.radar_pairs]) if totals.radar_pairs else np.zeros(0)
        Sp = np.concatenate([q[1] for q in totals.radar_pairs]) if totals.radar_pairs else np.zeros(0)
        if totals.scale_curves:
            # Joint registration over all frames: minimum of the summed curves
            scene_scale = curve_minimum(totals.grid_s, np.sum(totals.scale_curves, axis=0))
            sc["scene_pooled_method"] = "registration (summed curves)"
        elif len(Sp):
            scene_scale = float(np.median(Sp))
            sc["scene_pooled_method"] = "median of pair scales"
        if scene_scale is not None:
            sc["scene_pooled"] = round(scene_scale, 4)
            sc["scene_pooled_points"] = int(len(Sp))
        if len(Sp):
            sc["radar_ratio_by_range"] = ratio_by_range(R, Sp)
        agg["scale"] = sc

    if totals.eval_counts:
        agg["association"] = summarise_counts(totals.eval_counts)

    if totals.dense:
        P = np.concatenate([d["pred"] for d in totals.dense])
        G = np.concatenate([d["gt"] for d in totals.dense])
        Sf = np.concatenate([np.full(len(d["gt"]), d["s_frame"]) for d in totals.dense])
        dd = {"metric_unscaled": depth_metrics(P, G),
              "metric_assoc_scaled_frame": depth_metrics(Sf * P, G)}
        if scene_scale is not None:
            dd["metric_assoc_scaled_scene"] = depth_metrics(scene_scale * P, G)
        if all(d["s_lidar"] is not None for d in totals.dense):
            Sl = np.concatenate([np.full(len(d["gt"]), d["s_lidar"]) for d in totals.dense])
            dd["metric_lidar_scaled"] = depth_metrics(Sl * P, G)
        agg["dense_depth"] = dd
        agg["lidar_ratio_by_range"] = ratio_by_range(G, G / P)

    if len(agg) == n_base:
        return

    print(f"\nAggregate over {n_frames} keyframe(s):")
    if "scale" in agg:
        sc = agg["scale"]
        line = f"  depth scale (per frame): median {sc['median']} (IQR {sc['iqr'][0]}-{sc['iqr'][1]})"
        if "scene_pooled" in sc:
            line += f"; pooled over scene {sc['scene_pooled']} ({sc['scene_pooled_points']} points)"
        if "lidar_median" in sc:
            line += f"; LiDAR median {sc['lidar_median']}"
        print(line)
        if args.assoc_cfg.fit_scale:
            print(f"  association scale (fitted): median {sc['assoc_scale_median']}")
    for m, s in agg.get("association", {}).items():
        print(f"  {m:<15} recall {s['recall']}  precision {s['precision']}  "
              f"false-object {s['false_object_rate']}  (n_pos {s['n_pos']})")
    for m, o in agg.get("dense_depth", {}).items():
        _print_metrics(m, o)
    rr = agg.get("scale", {}).get("radar_ratio_by_range", {})
    lr = agg.get("lidar_ratio_by_range", {})
    if rr or lr:
        print("  ratio by range (true / metric):          radar                 LiDAR")
        for key in dict.fromkeys(list(rr) + list(lr)):
            a = f"{rr[key]['median']:.3f} (n={rr[key]['n']})" if key in rr else "-"
            b = f"{lr[key]['median']:.3f} (n={lr[key]['n']})" if key in lr else "-"
            print(f"    {key:<10} {a:>28}  {b:>22}")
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
                run_radar_cost(args, f, pts, totals)

        write_frame(args, f)
        summary.append({**f.meta, "n_segments": len(f.results),
                        "nearest": f.results[0]["label"] if f.results else None})

    if len(summary) > 1:
        save_json(summary, out_dir / f"{scene['name']}_{args.camera}_summary.json")
    write_aggregate(args, scene, len(indices), totals, out_dir)


if __name__ == "__main__":
    main()
