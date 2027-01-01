#!/usr/bin/env python3
"""
export_rcpda_tokens.py
----------------------
Generates dense radar-calibrated metric depth maps (.npy) for a list of
nuScenes sample_tokens (e.g., RC-PDA's test_sample_tokens.txt).

Usage:
    python export_rcpda_tokens.py \
        --dataroot /path/to/nuscenes \
        --version v1.0-mini \
        --token-file /path/to/rc-pda/data/test_sample_tokens.txt \
        --out-dir eval_exports/pred_ours \
        --depth metric \
        --radar-sweeps 5 \
        --radar-segments-only
"""

import argparse
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from tqdm import tqdm

from segdepth.analysis import compute_segment_depths
from segdepth.cli import add_model_args, apply_overrides, build_pipeline, model_ids
from segdepth.config import AssocConfig
from segdepth.nusc.radar_association import CostMatrixAssociator
from segdepth.nusc.scenes import CAMERAS, load_camera_frame
from segdepth.nusc.segment_depth import SOURCE_OWN, segment_dense_depth
from segdepth.nusc.sensors import CameraModel, load_radar_points
from segdepth.segment_split import split_segments


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)

    g = p.add_argument_group("dataset & tokens")
    g.add_argument("--dataroot", default="nscenes", help="Path to nuScenes dataset root")
    g.add_argument("--version", default="v1.0-mini", help="nuScenes version (default: %(default)s)")
    g.add_argument("--token-file", default="test_sample_tokens.txt", help="Path to test_sample_tokens.txt")
    g.add_argument("--camera", default="CAM_FRONT", choices=CAMERAS)

    g = p.add_argument_group("radar & association")
    g.add_argument("--radar-sweeps", type=int, default=5,
                   help="Sweeps accumulated per radar; 5 matches RC-PDA (default: %(default)s)")
    g.add_argument("--front-radar-only", action="store_true", default=True,
                   help="Use only RADAR_FRONT to match RC-PDA (default: True)")
    g.add_argument("--all-front-radars", dest="front_radar_only", action="store_false",
                   help="Use all cameras' default radars instead of RADAR_FRONT only")
    g.add_argument("--no-radar-filters", action="store_true",
                   help="Keep radar points removed by the devkit's quality filters")
    g.add_argument("--set", action="append", default=[], metavar="assoc.FIELD=VALUE",
                   help="Override an AssocConfig field; repeatable")

    add_model_args(p)

    g = p.add_argument_group("segmentation & output")
    g.add_argument("--erosion", type=int, default=2, help="(default: %(default)s)")
    g.add_argument("--min-pixels", type=int, default=50, help="(default: %(default)s)")
    g.add_argument("--split-method", default="depth", choices=("off", "components", "depth", "bands"))
    g.add_argument("--out-dir", default="results/eval_exports/pred_ours", help="(default: %(default)s)")
    g.add_argument("--max-depth", type=float, default=50.0,
                   help="Upper depth clip in meters; 50.0 matches RC-PDA (default: %(default)s)")
    g.add_argument("--radar-segments-only", action="store_true",
                   help="Keep depth only in segments with an accepted radar-derived factor")
    g.add_argument("--overwrite", action="store_true", help="Recompute existing .npy files")

    args = p.parse_args()

    # Default to metric depth if the user didn't specify --depth
    _, metric = model_ids(args)
    if metric is None:
        args.depth = "metric"
        _, metric = model_ids(args)
        if metric is None:
            p.error("Cost-matrix radar association requires metric depth (--depth metric).")

    args.assoc_cfg = AssocConfig()
    try:
        apply_overrides(args.set, {"assoc": args.assoc_cfg})
    except ValueError as e:
        p.error(str(e))

    return args


def main():
    args = parse_args()

    token_path = Path(args.token_file)
    if not token_path.is_file():
        raise SystemExit(f"error: token file not found: {token_path}")

    with open(token_path, "r") as f:
        tokens = [line.strip() for line in f if line.strip()]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading nuScenes ({args.version}) from {args.dataroot}...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    pipeline = build_pipeline(args)

    split_labels = ["building", "pole", "traffic light", "traffic sign"]
    channels = ["RADAR_FRONT"] if args.front_radar_only else None

    n_saved = 0
    n_fallback_unscaled = 0

    for idx, sample_token in enumerate(tqdm(tokens, desc="Exporting metric depth")):
        out_file = out_dir / f"{sample_token}.npy"
        if out_file.exists() and not args.overwrite:
            n_saved += 1
            continue

        sample = nusc.get("sample", sample_token)
        scene = nusc.get("scene", sample["scene_token"])
        image, cam_token, _ = load_camera_frame(nusc, scene, sample_token, args.camera, idx)
        cam = CameraModel.from_nusc(nusc, cam_token)

        # 1. Panoptic segmentation + base metric Depth Anything V2
        pred = pipeline(image)
        if args.split_method != "off":
            kw = {"edge_thresh": 0.08} if args.split_method == "depth" else {}
            pred["seg_map"], pred["segments_info"] = split_segments(
                pred, pipeline.id2label, args.split_method,
                labels=split_labels, bands=False, **kw
            )

        results = compute_segment_depths(
            pred["seg_map"], pred["segments_info"], pipeline.id2label, pred["closeness"],
            erosion_px=args.erosion, min_pixels=args.min_pixels,
            metric_depth=pred["metric_depth"], metric_valid=pred["metric_valid"],
            stuff_classes=pipeline.stuff_classes,
        )

        # 2. Radar loading + cost-matrix association + per-segment depth scaling
        dense_depth = None
        radar_mask = np.zeros(pred["seg_map"].shape, dtype=bool)
        if results:
            pts = load_radar_points(
                nusc, sample_token, cam_token,
                channels=channels,
                nsweeps=args.radar_sweeps,
                use_default_filters=not args.no_radar_filters,
            )
            try:
                assoc = CostMatrixAssociator(
                    pts, cam, pred["seg_map"], pred["metric_depth"],
                    results, args.assoc_cfg, metric_valid=pred["metric_valid"]
                )
                assoc.fit()
                sd = segment_dense_depth(assoc, pred["metric_depth"], pred["metric_valid"])
                dense_depth = sd.depth
                radar_mask = sd.source == SOURCE_OWN
            except ValueError:
                # Occurs if a frame has 0 valid radar associations; fall back to base metric depth
                dense_depth = None

        if dense_depth is None:
            dense_depth = np.where(pred["metric_valid"], pred["metric_depth"], args.max_depth)
            n_fallback_unscaled += 1

        if args.radar_segments_only:
            dense_depth = np.where(radar_mask, dense_depth, np.nan)

        # 3. Clip to [1e-3, max_depth] in meters and save as float32 (H, W)
        dense_depth = np.clip(dense_depth, 1e-3, args.max_depth).astype(np.float32)
        np.save(out_file, dense_depth)
        n_saved += 1

    print(f"\nDone. Saved {n_saved}/{len(tokens)} depth maps to {out_dir}")
    if n_fallback_unscaled:
        print(f"Note: {n_fallback_unscaled} frame(s) had no valid radar associations and used unscaled metric depth.")


if __name__ == "__main__":
    main()