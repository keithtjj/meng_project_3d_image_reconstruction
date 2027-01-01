#!/usr/bin/env python3
"""
analyse_extremes.py
-------------------
Finds the keyframes where radar association helps the most / hurts the most
relative to monocular depth, reruns the pipeline on them, and writes
everything needed to work out WHEN the method is useful.

Input: per_frame_metrics.csv as written by summarise_results.py (the file
inspect_ui.py loads). It needs `stem` and the columns
    {metric}_mono_{range}   and   {metric}_dense_{range}      (e.g. mae_mm_mono_50m)
Improvement = (mono - dense) / mono in % (--rank-by relative) or mono - dense
(--rank-by absolute). Positive = radar helped.

Per selected frame (rerun with the same settings as export_singh_test.py):
  * composite figure: radar association, segmentation (with radar factors),
    mono depth, radar-dense depth, and signed depth error at LiDAR points
    for both
  * a row of features (radar, segmentation, scene, and LiDAR diagnostics)
  * a JSON with segment factors, radar point table and per-class metrics

Across the two groups:
  * feature_comparison.csv  best vs worst: medians, AUC (Mann-Whitney),
    p-value, and the best single threshold ("stump") for each feature.
    Features that need LiDAR are flagged; only the others can be used to
    decide in advance whether the method is worth running.
  * contact_best.png / contact_worst.png   thumbnails of each group
  * feature_effects.png, improvement_vs_features.png
  * summary.md   everything above in one file to read or upload

Usage:
    python analyse_extremes.py \\
        --dataroot /path/to/nuscenes --version v1.0-mini \\
        --csv results/nuscenes/report/per_frame_metrics.csv \\
        --out-dir results/extremes
    python analyse_extremes.py ... --n 10 --rank-by absolute --range 70m
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from nuscenes.nuscenes import NuScenes  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import stats  # noqa: E402
from tqdm import tqdm  # noqa: E402

from segdepth.analysis import compute_segment_depths  # noqa: E402
from segdepth.cli import add_model_args, apply_overrides, build_pipeline, model_ids  # noqa: E402
from segdepth.config import EXTENT, AssocConfig  # noqa: E402
from segdepth.nusc.assignment_eval import evaluate_assignment  # noqa: E402
from segdepth.nusc.lidar import project_lidar  # noqa: E402
from segdepth.nusc.nesl_eval import evaluate_frame as nesl_evaluate_frame  # noqa: E402
from segdepth.nusc.radar_association import NONE, CostMatrixAssociator  # noqa: E402
from segdepth.nusc.scenes import CAMERAS, load_camera_frame  # noqa: E402
from segdepth.nusc.segment_depth import (SOURCE_OWN, per_point_factors,  # noqa: E402
                                         segment_dense_depth, segment_lidar_factors)
from segdepth.nusc.sensors import CameraModel, load_radar_points  # noqa: E402
from segdepth.segment_split import split_segments  # noqa: E402

SPLIT_LABELS = ["building", "pole", "traffic light", "traffic sign"]   # as in export_singh_test.py
METRICS = ("mae_mm", "rmse_mm", "imae_inv_km", "irmse_inv_km")
KEYWORDS = ("night", "rain", "construction", "intersection", "parked", "pedestrian", "truck",
            "bus", "turn", "stop", "wait", "bicycle", "cyclist", "motorcycle", "narrow",
            "highway", "crosswalk")
# Columns that are not features
ID_COLS = {"group", "rank", "stem", "scene", "frame_idx", "keyframe", "location", "description",
           "sample_token", "tag", "improvement", "rel_gain_pct", "abs_gain"}


# --------------------------------------------------------------------------- #
# Selecting the frames
# --------------------------------------------------------------------------- #
def load_ranking(csv_path, metric, rng, rank_by, min_gt_px, scenes=None):
    """All usable frames of the CSV, sorted from best to worst improvement."""
    df = pd.read_csv(csv_path)
    mono_c, dense_c = f"{metric}_mono_{rng}", f"{metric}_dense_{rng}"
    missing = [c for c in ("stem", mono_c, dense_c) if c not in df.columns]
    if missing:
        raise SystemExit(f"error: {csv_path} lacks {missing}. Regenerate it with "
                         f"summarise_results.py (needs the monocular and dense maps). "
                         f"Columns present: {list(df.columns)[:30]}")
    if scenes and "scene" in df.columns:
        df = df[df["scene"].isin(scenes)]
    gt_c = f"n_gt_{rng}"
    if min_gt_px and gt_c in df.columns:
        df = df[df[gt_c].fillna(0) >= min_gt_px]
    df = df.dropna(subset=[mono_c, dense_c])
    df = df[df[mono_c] > 0].copy()
    df["abs_gain"] = df[mono_c] - df[dense_c]
    df["rel_gain_pct"] = 100.0 * df["abs_gain"] / df[mono_c]
    df["improvement"] = df["rel_gain_pct"] if rank_by == "relative" else df["abs_gain"]
    return df.sort_values("improvement", ascending=False).reset_index(drop=True)


def select_extremes(ranked, n, available_stems):
    """n best and n worst frames whose image exists in nuScenes."""
    ranked = ranked[ranked["stem"].astype(str).isin(available_stems)]
    n = min(n, len(ranked) // 2)
    if n < 1:
        raise SystemExit("error: fewer than 2 usable frames")
    best = ranked.head(n).copy()
    best["group"], best["rank"] = "best", np.arange(1, n + 1)
    worst = ranked.tail(n).iloc[::-1].copy()                 # rank 1 = worst
    worst["group"], worst["rank"] = "worst", np.arange(1, n + 1)
    return pd.concat([best, worst], ignore_index=True)


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def _logstd(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.std(np.log(x))) if len(x) >= 2 else np.nan


def _med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def radar_features(pts, assoc, sd, cfg):
    """Everything known from radar and the association (no LiDAR needed)."""
    f = {"n_radar_raw": len(pts), "assoc_failed": int(assoc is None)}
    if assoc is None:
        return f
    p = assoc.proj
    asg = (assoc.A != NONE) & (assoc.k_match != NONE)
    n_valid = int(p.valid.sum())
    f.update(n_radar_valid=n_valid, n_assigned=int(asg.sum()),
             assign_rate=float(asg.sum()) / max(n_valid, 1),
             n_candidate_segments=int(assoc.n),
             n_segments_assigned=int(len(np.unique(assoc.A[asg]))) if asg.any() else 0)
    if asg.any():
        labs = np.array(assoc.labels)[assoc.A[asg]]
        is_thing = np.array([lab in EXTENT for lab in labs])
        f.update(n_assigned_thing=int(is_thing.sum()),
                 frac_assigned_thing=float(is_thing.mean()),
                 radar_range_median=_med(p.range_m[asg]),
                 radar_range_min=float(np.min(p.range_m[asg])),
                 radar_range_max=float(np.max(p.range_m[asg])),
                 radar_rcs_median=_med(assoc.pts.rcs[asg]))
    summ = assoc.summary()
    f.update(median_abs_range_residual_m=summ["median_abs_range_residual_m"] or np.nan,
             median_abs_azimuth_residual_deg=summ["median_abs_azimuth_residual_deg"] or np.nan,
             n_beyond_range=summ["n_beyond_range"],
             n_unassigned_rejected=summ["n_unassigned_rejected"],
             n_unassigned_no_candidate=summ["n_unassigned_no_candidate"])
    s = per_point_factors(assoc, cfg.seg_range_factor)[3]
    s = s[np.isfinite(s) & (s >= cfg.seg_factor_min) & (s <= cfg.seg_factor_max)]
    if len(s):
        f.update(pair_factor_median=float(np.median(s)), pair_factor_log_std=_logstd(s),
                 pair_factor_abs_log_median=float(np.median(np.abs(np.log(s)))))
    if sd is not None:
        valid_px = int((sd.source > 0).sum())
        fac = np.array(list(sd.factor_of.values()), float)
        f.update(n_segments_with_radar=len(sd.factor_of),
                 own_pixel_share=float((sd.source == SOURCE_OWN).sum()) / max(valid_px, 1),
                 global_factor=sd.global_factor, fallback_factor=sd.fallback_factor,
                 abs_log_global_factor=abs(float(np.log(sd.global_factor))),
                 abs_log_fallback_factor=abs(float(np.log(sd.fallback_factor))),
                 n_points_used=sd.n_points_used, n_points_dropped=sd.n_points_dropped)
        if len(fac) >= 2:
            f.update(segment_factor_log_std=_logstd(fac),
                     segment_factor_log_range=float(np.log(fac.max() / fac.min())))
    return f


def scene_features(nusc, scene, sample_token, camera):
    log = nusc.get("log", scene["log_token"])
    desc = scene["description"]
    low = desc.lower()
    f = {"scene": scene["name"], "location": log["location"], "description": desc,
         **{f"kw_{k}": int(k in low) for k in KEYWORDS}}

    def pose(tok):
        sd = nusc.get("sample_data", nusc.get("sample", tok)["data"][camera])
        return np.array(nusc.get("ego_pose", sd["ego_pose_token"])["translation"]), sd["timestamp"]

    sample = nusc.get("sample", sample_token)
    a_tok, b_tok = sample["prev"] or sample_token, sample["next"] or sample_token
    (pa, ta), (pb, tb) = pose(a_tok), pose(b_tok)
    f["ego_speed_mps"] = float(np.linalg.norm(pb - pa) / max((tb - ta) * 1e-6, 1e-3)) \
        if ta != tb else np.nan
    return f


def segmentation_features(results, shape, md, valid):
    total = float(shape[0] * shape[1])
    f = {"n_segments": len(results),
         "n_things": sum(r["category"] == "thing" for r in results),
         "thing_pixel_frac": sum(r["pixel_count"] for r in results if r["category"] == "thing") / total}
    for r in results:
        key = "frac_" + r["label"].lower().replace(" ", "_")
        f[key] = f.get(key, 0.0) + r["pixel_count"] / total
    ok = valid & np.isfinite(md) & (md > 0)
    f.update(mono_valid_frac=float(valid.mean()),
             mono_depth_median=_med(md[ok]),
             mono_depth_p90=float(np.percentile(md[ok], 90)) if ok.any() else np.nan)
    return f


def lidar_features(md, valid, mono_eval, dense_eval, u, v, z, sd, seg_map, rng_max):
    """Diagnostics that need LiDAR (cannot be used to decide in advance)."""
    d = md[v, u]
    ok = (z > 0) & (z <= rng_max) & valid[v, u] & np.isfinite(d) & (d > 0)
    f = {"diag_n_lidar": int(len(z)), "diag_lidar_far_frac": float((z > 30).mean()) if len(z) else np.nan}
    if ok.sum() < 20:
        return f
    g, dm = z[ok].astype(float), d[ok].astype(float)
    r = g / dm
    scale = float(np.median(r))
    absrel = lambda pred: float(np.mean(np.abs(pred - g) / g))
    f.update(diag_lidar_scale=scale, diag_abs_log_scale=abs(float(np.log(scale))),
             diag_mono_abs_rel=absrel(dm),
             diag_mono_log_spread=float(np.median(np.abs(np.log(r) - np.median(np.log(r))))),
             diag_abs_rel_oracle_scale=absrel(scale * dm),
             diag_abs_rel_dense=absrel(dense_eval[v, u][ok].astype(float)))
    f["diag_oracle_scale_gain"] = f["diag_mono_abs_rel"] - f["diag_abs_rel_oracle_scale"]
    f["diag_dense_minus_oracle"] = f["diag_abs_rel_dense"] - f["diag_abs_rel_oracle_scale"]
    near, far = g < 15, g >= 30
    if near.sum() >= 10 and far.sum() >= 10:
        f["diag_ratio_far_over_near"] = float(np.median(r[far]) / np.median(r[near]))
    if sd is not None:
        f["diag_global_factor_err"] = sd.global_factor / scale - 1
        f["diag_fallback_factor_err"] = sd.fallback_factor / scale - 1
        per_seg = segment_lidar_factors(seg_map, md, u, v, z, min_points=5, max_depth=rng_max,
                                        metric_valid=valid)
        errs = [(sd.factor_of[s_] / lf - 1, n) for s_, (lf, n) in per_seg.items() if s_ in sd.factor_of]
        if errs:
            e, w = np.array(errs).T
            f.update(diag_n_segments_checked=len(e),
                     diag_seg_factor_err_median=float(np.median(e)),
                     diag_seg_factor_abs_err_median=float(np.median(np.abs(e))),
                     diag_seg_factor_abs_err_weighted=float(np.average(np.abs(e), weights=w)))
    return f


# --------------------------------------------------------------------------- #
# Rerunning one frame
# --------------------------------------------------------------------------- #
def build_stem_lookup(nusc, channel):
    lookup = {}
    for sd in nusc.sample_data:
        if sd["channel"] == channel and sd["is_key_frame"]:
            lookup[os.path.splitext(os.path.basename(sd["filename"].replace("\\", "/")))[0]] = sd
    return lookup


def process_frame(nusc, pipeline, args, sd_rec, csv_idx):
    sample_token = sd_rec["sample_token"]
    scene = nusc.get("scene", nusc.get("sample", sample_token)["scene_token"])
    image, cam_token, _ = load_camera_frame(nusc, scene, sample_token, args.camera, csv_idx)
    cam = CameraModel.from_nusc(nusc, cam_token)
    H, W = image.height, image.width

    pred = pipeline(image)
    if args.split_method != "off":
        kw = {"edge_thresh": 0.08} if args.split_method == "depth" else {}
        pred["seg_map"], pred["segments_info"] = split_segments(
            pred, pipeline.id2label, args.split_method, labels=SPLIT_LABELS, bands=False, **kw)
    results = compute_segment_depths(
        pred["seg_map"], pred["segments_info"], pipeline.id2label, pred["closeness"],
        erosion_px=args.erosion, min_pixels=args.min_pixels,
        metric_depth=pred["metric_depth"], metric_valid=pred["metric_valid"],
        stuff_classes=pipeline.stuff_classes)

    channels = ["RADAR_FRONT"] if args.front_radar_only else None
    pts = load_radar_points(nusc, sample_token, cam_token, channels=channels,
                            nsweeps=args.radar_sweeps, use_default_filters=not args.no_radar_filters)
    assoc = sd = None
    fail = ""
    if results:
        try:
            assoc = CostMatrixAssociator(pts, cam, pred["seg_map"], pred["metric_depth"], results,
                                         args.assoc_cfg, metric_valid=pred["metric_valid"])
            assoc.fit(verbose=False)
            sd = segment_dense_depth(assoc, pred["metric_depth"], pred["metric_valid"])
        except ValueError as e:                   # e.g. no valid radar points: export falls back to mono
            assoc = sd = None
            fail = str(e)

    md, valid, mx = pred["metric_depth"], pred["metric_valid"], args.max_depth
    mono_eval = np.clip(np.where(valid, md, mx), 1e-3, mx).astype(np.float32)
    dense = sd.depth if sd is not None else np.where(valid, md, mx)
    dense_eval = np.clip(np.nan_to_num(dense, nan=mx, posinf=mx, neginf=0.0), 1e-3, mx).astype(np.float32)

    settings = {"ranges": args.ranges, "min_depth": 0.0, "clip": [1e-3, mx],
                "intersect_only": False, "class_min_px": 10}
    label_of = {int(r["segment_id"]): r["label"] for r in results}
    ne = nesl_evaluate_frame(nusc, sample_token, cam_token, settings, mono=md, dense=dense,
                             valid=valid, classes=(pred["seg_map"], label_of))
    u, v, z = project_lidar(nusc, sample_token, cam_token, occlusion_filter=False)

    feats = {"sample_token": sample_token, "assoc_fail_reason": fail,
             **scene_features(nusc, scene, sample_token, args.camera),
             **segmentation_features(results, (H, W), md, valid),
             **radar_features(pts, assoc, sd, args.assoc_cfg),
             **lidar_features(md, valid, mono_eval, dense_eval, u, v, z, sd, pred["seg_map"],
                              args.range_m)}
    key = f"0-{int(args.range_m)}m"
    for m in METRICS:
        feats[f"rerun_mono_{m}"] = ne["maps"]["mono"].get(key, {}).get(m, np.nan)
        feats[f"rerun_dense_{m}"] = ne["maps"]["dense"].get(key, {}).get(m, np.nan)
    if assoc is not None:
        try:
            rep = evaluate_assignment(nusc, sample_token, cam_token, assoc)
            m_ = rep["metrics"]["cost_matrix"]
            feats.update(diag_assoc_n_pos=m_["n_pos"],
                         diag_assoc_recall=np.nan if m_["recall"] is None else m_["recall"],
                         diag_assoc_precision=np.nan if m_["precision"] is None else m_["precision"],
                         diag_assoc_false_object_rate=np.nan if m_["false_object_rate"] is None
                         else m_["false_object_rate"])
        except Exception:                          # no annotations (v1.0-test) or other
            pass

    detail = {"segments": sd.segments if sd is not None else [],
              "radar_points": assoc.point_table() if assoc is not None else [],
              "nesl_by_class": ne.get("by_class"), "nesl_maps": ne["maps"]}
    art = {"image": image, "pred": pred, "results": results, "assoc": assoc, "sd": sd,
           "mono_eval": mono_eval, "dense_eval": dense_eval, "lidar": (u, v, z), "ne": ne}
    return feats, detail, art


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def radar_overlay(ax, assoc, small=False):
    """Radar projection (zero elevation) and matched surface pixels on an image axis."""
    if assoc is None:
        return 0, 0
    p = assoc.proj
    asg = (assoc.A != NONE) & (assoc.k_match != NONE)
    inside = (p.u0 >= 0) & (p.v0 >= 0) & p.in_image
    un = inside & ~asg
    ms = 14 if small else 36
    if un.any():
        ax.scatter(p.u0[un], p.v0[un], c="red", marker="x", s=ms, lw=1.0, zorder=4)
    idx = np.flatnonzero(asg)
    if len(idx):
        k = assoc.k_match[idx]
        for i, kk in zip(idx, k):
            if inside[i]:
                ax.plot([p.u0[i], assoc.px_u[kk]], [p.v0[i], assoc.px_v[kk]],
                        color="#00ffcc", lw=0.7, zorder=3)
        ax.scatter(assoc.px_u[k], assoc.px_v[k], c="yellow", edgecolors="k", s=ms, lw=0.4, zorder=5)
    return int(asg.sum()), int(un.sum())


def _err_panel(ax, img, u, v, z, pred, rng_max, title):
    m = (z > 0) & (z <= rng_max)
    e = np.clip((pred[v[m], u[m]] - z[m]) / z[m], -0.5, 0.5)
    ax.imshow(img, alpha=0.4)
    sc = ax.scatter(u[m], v[m], c=e, s=3, cmap="RdBu_r", vmin=-0.5, vmax=0.5, lw=0)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return sc


def render_frame(path, fr, args):
    img = np.asarray(fr["art"]["image"])
    art, row = fr["art"], fr["row"]
    pred, results, assoc, sd = art["pred"], art["results"], art["assoc"], art["sd"]
    u, v, z = art["lidar"]
    mx = args.max_depth

    fig, axes = plt.subplots(2, 3, figsize=(18, 7.8), layout="constrained")
    ax = axes[0, 0]
    ax.imshow(img)
    n_a, n_u = radar_overlay(ax, assoc)
    ax.set_title(f"Radar: {n_a} assigned (yellow, linked to projection), {n_u} unassigned (red x)",
                 fontsize=9)
    ax.axis("off")

    ax = axes[0, 1]
    rng = np.random.default_rng(0)
    col = np.zeros_like(img)
    for r in results:
        col[pred["seg_map"] == r["segment_id"]] = rng.integers(40, 245, 3)
    ax.imshow((0.55 * img + 0.45 * col).astype(np.uint8))
    for r in results:
        if r["pixel_count"] < 2500:
            continue
        own = sd is not None and r["segment_id"] in sd.factor_of
        txt = f"{r['label']} x{sd.factor_of[r['segment_id']]:.2f}" if own else r["label"]
        ax.text(*r["centroid_xy"], txt, fontsize=6.5, color="white", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="#006400" if own else "black", ec="none",
                          alpha=0.65))
    ax.set_title("Segments (green = own radar factor, else fallback)", fontsize=9)
    ax.axis("off")

    for ax, arr, name in ((axes[0, 2], art["mono_eval"], "Monocular depth"),
                          (axes[1, 0], art["dense_eval"], "Radar-dense depth (white = own radar)")):
        im = ax.imshow(np.clip(arr, 0, mx), cmap="turbo_r", vmin=0, vmax=mx)
        if arr is art["dense_eval"] and sd is not None and (sd.source == SOURCE_OWN).any():
            ax.contour((sd.source == SOURCE_OWN).astype(float), levels=[0.5], colors="white",
                       linewidths=0.6)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.colorbar(im, ax=axes[0, 2], fraction=0.035, label="depth (m)")

    rm = args.range_m
    mono_t = (f"Mono error at LiDAR (<{rm:.0f} m): {args.metric} "
              f"{row.get(f'rerun_mono_{args.metric}', np.nan):.0f}")
    dense_t = (f"Dense error at LiDAR (<{rm:.0f} m): {args.metric} "
               f"{row.get(f'rerun_dense_{args.metric}', np.nan):.0f}")
    _err_panel(axes[1, 1], img, u, v, z, art["mono_eval"], rm, mono_t)
    sc = _err_panel(axes[1, 2], img, u, v, z, art["dense_eval"], rm, dense_t)
    fig.colorbar(sc, ax=axes[1, 2], fraction=0.035, label="(pred - LiDAR) / LiDAR")

    unit = "%" if args.rank_by == "relative" else " (abs)"
    fig.suptitle(f"{row['group'].upper()} #{row['rank']}  {row['scene']} k{row['frame_idx']}  "
                 f"CSV improvement {row['improvement']:+.1f}{unit}  |  {row['location']}  |  "
                 f"{row['description'][:90]}", fontsize=11)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def render_contact(path, frames, title, args, cols=4):
    n = len(frames)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.4 * rows), squeeze=False,
                             layout="constrained")
    for ax in axes.ravel():
        ax.axis("off")
    for ax, fr in zip(axes.ravel(), frames):
        row, art = fr["row"], fr["art"]
        img = art["image"]
        ax.imshow(img.resize((480, int(480 * img.height / img.width))),
                  extent=(0, img.width, img.height, 0))
        radar_overlay(ax, art["assoc"], small=True)
        ax.set_xlim(0, img.width)
        ax.set_ylim(img.height, 0)
        unit = "%" if args.rank_by == "relative" else ""
        own = row.get("own_pixel_share", np.nan)
        ax.set_title(f"{row['rank']}. {row['scene']} k{row['frame_idx']}  {row['improvement']:+.0f}{unit}\n"
                     f"assigned {row.get('n_assigned', 0):.0f}/{row.get('n_radar_valid', 0):.0f}, "
                     f"own px {own:.0%}" if np.isfinite(own) else
                     f"{row['rank']}. {row['scene']} k{row['frame_idx']}  {row['improvement']:+.0f}{unit}\n"
                     f"association failed", fontsize=8)
    fig.suptitle(title, fontsize=13)
    fig.savefig(path, dpi=70)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def best_stump(a, b):
    """Threshold on one feature that best separates best (a) from worst (b).
    Returns (threshold, rule, balanced accuracy)."""
    x = np.r_[a, b]
    y = np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)]
    u = np.unique(x)
    best = (np.nan, ">", 0.0)
    for thr in (u[:-1] + u[1:]) / 2:
        for rule, pred in ((">", x > thr), ("<=", x <= thr)):
            bacc = 0.5 * (np.mean(pred[y]) + np.mean(~pred[~y]))
            if bacc > best[2]:
                best = (float(thr), rule, float(bacc))
    return best


def compare_groups(df):
    """One row per feature: best vs worst."""
    best, worst = df[df.group == "best"], df[df.group == "worst"]
    cols = [c for c in df.columns if c not in ID_COLS and not c.startswith(("rerun_", "csv_"))
            and pd.api.types.is_numeric_dtype(df[c])]
    rows = []
    for c in cols:
        a, b = best[c].dropna().astype(float).values, worst[c].dropna().astype(float).values
        if len(a) < 4 or len(b) < 4 or np.ptp(np.r_[a, b]) == 0:
            continue
        U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        thr, rule, bacc = best_stump(a, b)
        rho, rho_p = stats.spearmanr(df[c], df["improvement"], nan_policy="omit")
        rows.append({"feature": c, "needs_lidar": c.startswith("diag_"),
                     "n_best": len(a), "n_worst": len(b),
                     "median_best": np.median(a), "median_worst": np.median(b),
                     "auc_best_higher": U / (len(a) * len(b)), "effect": abs(U / (len(a) * len(b)) - 0.5),
                     "p_value": p, "stump_rule": f"{rule} {thr:.4g}", "stump_bal_acc": bacc,
                     "spearman_vs_improvement": rho, "spearman_p": rho_p})
    out = pd.DataFrame(rows)
    return out.sort_values("effect", ascending=False).reset_index(drop=True) if len(out) else out


def md_table(df, nd=3):
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return "-" if not np.isfinite(x) else f"{x:.{nd}g}" if abs(x) < 1000 else f"{x:.0f}"
        return str(x)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def fig_effects(df, comp, path, k=12):
    top = comp.head(k)
    if top.empty:
        return
    cols = 4
    rows = int(np.ceil(len(top) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), squeeze=False,
                             layout="constrained")
    rng = np.random.default_rng(0)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), top.itertuples()):
        ax.axis("on")
        data = [df[df.group == g][r.feature].dropna().values for g in ("best", "worst")]
        ax.boxplot(data, widths=0.5, showfliers=False)
        for i, (d, c) in enumerate(zip(data, ("tab:blue", "tab:red")), start=1):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=12, color=c, alpha=0.7, zorder=3)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["best", "worst"])
        ax.set_title(f"{r.feature}{' *' if r.needs_lidar else ''}\nAUC {r.auc_best_higher:.2f}, "
                     f"p {r.p_value:.3f}", fontsize=8)
    fig.suptitle("Top features separating best from worst frames (* needs LiDAR)", fontsize=12)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def fig_scatter(df, comp, path, k=6):
    top = comp[~comp.needs_lidar].head(k)
    if top.empty:
        return
    cols = 3
    rows = int(np.ceil(len(top) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.8 * rows), squeeze=False,
                             layout="constrained")
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), top.itertuples()):
        ax.axis("on")
        for g, c in (("best", "tab:blue"), ("worst", "tab:red")):
            d = df[df.group == g]
            ax.scatter(d[r.feature], d["improvement"], s=22, color=c, label=g, edgecolors="k", lw=0.3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel(r.feature)
        ax.set_ylabel("improvement")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Improvement against the strongest radar/scene-only features", fontsize=12)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def write_summary(path, df, comp, args, repro):
    unit = "%" if args.rank_by == "relative" else " (abs)"
    L = [f"# Best vs worst radar improvement ({len(df) // 2} + {len(df) // 2} frames)", "",
         f"Metric {args.metric}, range {args.range}, ranked by {args.rank_by} improvement "
         f"(positive = radar-dense better than monocular). CSV: `{args.csv}`.", ""]
    if repro is not None:
        L += [f"Rerun vs CSV check: mean |difference| of the improvement is {repro:.2f}"
              f"{' percentage points' if args.rank_by == 'relative' else ''}. "
              "Large values mean the rerun settings differ from the run that made the CSV.", ""]
    for g in ("best", "worst"):
        d = df[df.group == g]
        L += [f"## {g.capitalize()} frames", "",
              md_table(d[["rank", "scene", "frame_idx", "improvement", "n_assigned", "n_radar_valid",
                          "own_pixel_share", "location", "description"]
                         ].assign(improvement=lambda x: x["improvement"].round(1)), 3), ""]
    if len(comp):
        show = ["feature", "median_best", "median_worst", "auc_best_higher", "p_value",
                "stump_rule", "stump_bal_acc", "spearman_vs_improvement"]
        L += ["## Features known without LiDAR (usable to decide in advance)", "",
              "AUC > 0.5: higher in best frames. Stump = best single threshold for 'best'.", "",
              md_table(comp[~comp.needs_lidar].head(15)[show]), "",
              "## Diagnostics that need LiDAR (explain why, not usable in advance)", "",
              md_table(comp[comp.needs_lidar].head(10)[show]), ""]
    for col in ("location", "kw_night", "kw_rain"):
        if col in df.columns:
            L += [f"## {col} by group", "", md_table(
                pd.crosstab(df[col], df["group"]).reset_index()), ""]
    L += ["## Caveats", "",
          f"- Small samples ({len(df) // 2} per group): p-values are uncorrected for the "
          "number of features tested, and stumps are fitted on the same frames they are scored on.",
          "- Extreme frames are selected on the outcome, so effect sizes overstate how well a rule "
          "separates typical frames. Check any rule on the remaining frames from the CSV.", ""]
    Path(path).write_text("\n".join(L))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("input")
    g.add_argument("--dataroot", default="nuscenes")
    g.add_argument("--version", default="v1.0-test")
    g.add_argument("--camera", default="CAM_FRONT", choices=CAMERAS)
    g.add_argument("--csv", default="results/nuscenes/report/per_frame_metrics.csv")
    g.add_argument("--scenes", nargs="*", help="only rank frames of these scenes")

    g = p.add_argument_group("selection")
    g.add_argument("--n", type=int, default=20, help="frames per group (default: %(default)s)")
    g.add_argument("--metric", default="mae_mm", choices=METRICS)
    g.add_argument("--range", default="50m", help="evaluation range tag, e.g. 50m (default: %(default)s)")
    g.add_argument("--rank-by", default="relative", choices=("relative", "absolute"))
    g.add_argument("--min-gt-px", type=int, default=500,
                   help="ignore frames with fewer LiDAR pixels in range (default: %(default)s)")

    g = p.add_argument_group("rerun settings (defaults mirror export_singh_test.py)")
    g.add_argument("--radar-sweeps", type=int, default=1)
    g.add_argument("--all-front-radars", dest="front_radar_only", action="store_false")
    g.add_argument("--no-radar-filters", action="store_true")
    g.add_argument("--split-method", default="depth", choices=("off", "components", "depth", "bands"))
    g.add_argument("--max-depth", type=float, default=80.0)
    g.add_argument("--ranges", type=float, nargs="+", default=[50.0, 70.0, 80.0])
    g.add_argument("--erosion", type=int, default=2)
    g.add_argument("--min-pixels", type=int, default=50)
    g.add_argument("--set", action="append", default=[], metavar="assoc.FIELD=VALUE")
    add_model_args(p)

    g = p.add_argument_group("output")
    g.add_argument("--out-dir", default="results/extremes")
    g.add_argument("--save-arrays", action="store_true", help="also save depth and segment maps (.npz)")
    g.add_argument("--no-frame-figures", action="store_true", help="skip the per-frame composites")
    args = p.parse_args()

    args.range_m = float(args.range.rstrip("m"))
    if args.range_m not in args.ranges:
        args.ranges = sorted(args.ranges + [args.range_m])
    if model_ids(args)[1] is None:
        args.depth = "metric"
        if model_ids(args)[1] is None:
            p.error("Cost-matrix radar association requires metric depth (--depth metric).")
    args.assoc_cfg = AssocConfig()
    try:
        apply_overrides(args.set, {"assoc": args.assoc_cfg})
    except ValueError as e:
        p.error(str(e))
    return args


def main():
    args = parse_args()
    out = Path(args.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(exist_ok=True)

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    lookup = build_stem_lookup(nusc, args.camera)
    ranked = load_ranking(args.csv, args.metric, args.range, args.rank_by, args.min_gt_px, args.scenes)
    sel = select_extremes(ranked, args.n, set(lookup))
    print(f"{len(ranked)} usable frames; rerunning {len(sel)} "
          f"({(sel.group == 'best').sum()} best, {(sel.group == 'worst').sum()} worst)")
    pipeline = build_pipeline(args)

    rows, frames = [], []
    for _, r in tqdm(sel.iterrows(), total=len(sel), desc="Frames"):
        csv_idx = int(r["frame_idx"]) if "frame_idx" in r and pd.notna(r.get("frame_idx")) else 0
        feats, detail, art = process_frame(nusc, pipeline, args, lookup[str(r["stem"])], csv_idx)
        row = {"group": r["group"], "rank": int(r["rank"]), "stem": r["stem"], "frame_idx": csv_idx,
               "improvement": float(r["improvement"]), "rel_gain_pct": float(r["rel_gain_pct"]),
               "abs_gain": float(r["abs_gain"]),
               f"csv_{args.metric}_mono": float(r[f"{args.metric}_mono_{args.range}"]),
               f"csv_{args.metric}_dense": float(r[f"{args.metric}_dense_{args.range}"]),
               # monocular error is an outcome-side quantity that needs LiDAR: a diagnostic
               f"diag_mono_{args.metric}": float(r[f"{args.metric}_mono_{args.range}"]), **feats}
        mono, dense = row[f"rerun_mono_{args.metric}"], row[f"rerun_dense_{args.metric}"]
        row["rerun_rel_gain_pct"] = 100 * (mono - dense) / mono if mono else np.nan
        row["rerun_abs_gain"] = mono - dense
        row["tag"] = f"{row['group']}_{row['rank']:02d}_{row['scene']}_k{csv_idx:02d}"
        rows.append(row)
        frames.append({"row": row, "art": art})

        (out / "data" / f"{row['tag']}.json").write_text(
            json.dumps(detail, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        if not args.no_frame_figures:
            render_frame(out / "figures" / f"{row['tag']}.png", frames[-1], args)
        if args.save_arrays:
            np.savez_compressed(out / "data" / f"{row['tag']}.npz", mono=art["mono_eval"],
                                dense=art["dense_eval"], seg_map=art["pred"]["seg_map"])

    df = pd.DataFrame(rows)
    frac_cols = [c for c in df.columns if c.startswith("frac_")]
    df[frac_cols] = df[frac_cols].fillna(0.0)
    df.to_csv(out / "features.csv", index=False)

    gain_col = "rerun_rel_gain_pct" if args.rank_by == "relative" else "rerun_abs_gain"
    repro = float(np.nanmean(np.abs(df[gain_col] - df["improvement"])))
    print(f"Rerun vs CSV improvement: mean |difference| {repro:.2f}")
    if args.rank_by == "relative" and repro > 5:
        print("  WARNING: the rerun does not reproduce the CSV well; check --radar-sweeps, "
              "--max-depth, --split-method and --set against the run that made it.")

    comp = compare_groups(df)
    if len(comp):
        comp.to_csv(out / "feature_comparison.csv", index=False)
        fig_effects(df, comp, out / "feature_effects.png")
        fig_scatter(df, comp, out / "improvement_vs_features.png")
    for g in ("best", "worst"):
        render_contact(out / f"contact_{g}.png", [f for f in frames if f["row"]["group"] == g],
                       f"{g.capitalize()} {args.n} frames: {args.metric} {args.range}, "
                       f"{args.rank_by} improvement", args)
    write_summary(out / "summary.md", df, comp, args, repro)

    print(f"\nWrote {out}/. Upload: summary.md, features.csv, feature_comparison.csv, "
          "contact_best.png, contact_worst.png, feature_effects.png, "
          "improvement_vs_features.png, and any figures/*.png you want examined.")


if __name__ == "__main__":
    main()
