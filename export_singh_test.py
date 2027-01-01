#!/usr/bin/env python3
"""
export_singh_test.py
--------------------
Generates dense radar-calibrated metric depth maps (.npy) for the 150 official
nuScenes test scenes listed in Singh et al.'s `nuscenes_test_image.txt`.

Usage:
    python export_singh_test.py \
        --dataroot /path/to/nuscenes \
        --version v1.0-test \
        --image-list /path/to/radar-camera-fusion-depth/testing/nuscenes/nuscenes_test_image.txt \
        --out-dir eval_exports/pred_singh_test \
        --depth metric
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
import torch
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

    g = p.add_argument_group("dataset & image manifest")
    g.add_argument("--dataroot", default="nuscenes", help="Path to nuScenes dataset root")
    g.add_argument("--version", default="v1.0-test",
                   help="nuScenes version; v1.0-test matches Singh et al. (default: %(default)s)")
    g.add_argument("--image-list", default="testing/nuscenes/nuscenes_test_image.txt",
                   help="Path to Singh et al.'s nuscenes_test_image.txt")
    g.add_argument("--camera", default="CAM_FRONT", choices=CAMERAS)

    g = p.add_argument_group("radar & association")
    g.add_argument("--radar-sweeps", type=int, default=1,
                   help="Sweeps accumulated per radar; 1 matches Singh et al. & RadarCam-Depth (default: %(default)s)")
    g.add_argument("--front-radar-only", action="store_true", default=True,
                   help="Use only RADAR_FRONT (default: True)")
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
    g.add_argument("--out-dir", default="results/eval_exports/pred_singh_test", help="(default: %(default)s)")
    g.add_argument("--max-depth", type=float, default=80.0,
                   help="Upper depth clip in meters; >=80.0 preserves 50m/70m/80m eval cutoffs (default: %(default)s)")
    g.add_argument("--radar-segments-only", action="store_true",
                   help="Keep depth only in segments with an accepted radar-derived factor (fills others with NaN)")
    g.add_argument("--overwrite", action="store_true", help="Recompute existing .npy files")

    g = p.add_argument_group("performance")
    g.add_argument("--io-workers", type=int, default=4, help="Background threads for loading images/radar (default: %(default)s)")
    g.add_argument("--save-workers", type=int, default=2, help="Background threads for saving .npy files (default: %(default)s)")
    g.add_argument("--prefetch", type=int, default=16, help="Max prefetched frames buffered in RAM (default: %(default)s)")
    g.add_argument("--no-fp16", action="store_true", help="Disable CUDA float16 autocast for model inference")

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


def build_filename_lookup(nusc: NuScenes, channel: str) -> dict:
    """Maps CAM_FRONT image basename (e.g., n008-...__CAM_FRONT__1533153857912404.jpg) to sample_data."""
    lookup = {}
    for sd in nusc.sample_data:
        if sd["channel"] == channel and sd["is_key_frame"]:
            fname = os.path.basename(sd["filename"].replace("\\", "/"))
            lookup[fname] = sd
    return lookup


def load_frame_inputs(nusc: NuScenes, sd_rec: dict, idx: int, args, channels):
    """Background I/O worker: loads camera image, calibration, and radar points."""
    sample_token = sd_rec["sample_token"]
    sample = nusc.get("sample", sample_token)
    scene = nusc.get("scene", sample["scene_token"])
    image, cam_token, _ = load_camera_frame(nusc, scene, sample_token, args.camera, idx)
    cam = CameraModel.from_nusc(nusc, cam_token)
    pts = load_radar_points(
        nusc, sample_token, cam_token,
        channels=channels,
        nsweeps=args.radar_sweeps,
        use_default_filters=not args.no_radar_filters,
    )
    return image, cam, pts


def main():
    args = parse_args()

    list_path = Path(args.image_list)
    if not list_path.is_file():
        raise SystemExit(f"error: image list not found: {list_path}")

    with open(list_path, "r") as f:
        image_entries = [line.strip() for line in f if line.strip()]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading nuScenes ({args.version}) from {args.dataroot}...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    fname_to_sd = build_filename_lookup(nusc, args.camera)
    pipeline = build_pipeline(args)

    split_labels = ["building", "pole", "traffic light", "traffic sign"]
    channels = ["RADAR_FRONT"] if args.front_radar_only else None

    # Pre-filter existing outputs so resumes skip immediately without spawning I/O tasks
    work_items = []
    n_saved = 0
    n_missing = 0
    for idx, raw_path in enumerate(image_entries):
        basename = os.path.basename(raw_path.replace("\\", "/"))
        stem = os.path.splitext(basename)[0]
        out_file = out_dir / f"{stem}.npy"

        if out_file.exists() and not args.overwrite:
            n_saved += 1
            continue

        sd_rec = fname_to_sd.get(basename)
        if sd_rec is None:
            n_missing += 1
            continue

        work_items.append((idx, sd_rec, out_file))

    n_fallback_unscaled = 0
    use_amp = torch.cuda.is_available() and not args.no_fp16

    with ThreadPoolExecutor(max_workers=max(1, args.io_workers)) as io_pool, \
         ThreadPoolExecutor(max_workers=max(1, args.save_workers)) as save_pool:

        pending = deque()
        save_futures = []
        work_iter = iter(work_items)

        def enqueue_next():
            item = next(work_iter, None)
            if item is not None:
                idx, sd_rec, out_file = item
                fut = io_pool.submit(load_frame_inputs, nusc, sd_rec, idx, args, channels)
                pending.append((out_file, fut))

        for _ in range(max(1, args.prefetch)):
            enqueue_next()

        pbar = tqdm(total=len(work_items), desc="Exporting metric depth")
        while pending:
            out_file, fut = pending.popleft()
            enqueue_next()

            image, cam, pts = fut.result()

            # 1. Panoptic segmentation + base metric Depth Anything V2 (main GPU thread)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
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

            # 2. Cost-matrix association + per-segment depth scaling
            dense_depth = None
            radar_mask = np.zeros(pred["seg_map"].shape, dtype=bool)
            if results:
                try:
                    assoc = CostMatrixAssociator(
                        pts, cam, pred["seg_map"], pred["metric_depth"],
                        results, args.assoc_cfg, metric_valid=pred["metric_valid"]
                    )
                    assoc.fit(verbose=False)
                    sd = segment_dense_depth(assoc, pred["metric_depth"], pred["metric_valid"])
                    dense_depth = sd.depth
                    radar_mask = sd.source == SOURCE_OWN
                except ValueError:
                    dense_depth = None

            if dense_depth is None:
                dense_depth = np.where(pred["metric_valid"], pred["metric_depth"], args.max_depth)
                n_fallback_unscaled += 1

            if args.radar_segments_only:
                dense_depth = np.where(radar_mask, dense_depth, np.nan)

            # 3. Clip finite depths to [1e-3, max_depth] in meters and offload disk write
            dense_depth = np.clip(dense_depth, 1e-3, args.max_depth).astype(np.float32)
            save_futures.append(save_pool.submit(np.save, out_file, dense_depth))

            # Drain completed save futures periodically so exceptions surface promptly
            if len(save_futures) >= args.prefetch:
                for sf in save_futures:
                    sf.result()
                save_futures.clear()

            n_saved += 1
            pbar.update(1)

        pbar.close()
        for sf in save_futures:
            sf.result()

    print(f"\nDone. Saved {n_saved}/{len(image_entries)} depth maps to {out_dir}")
    if n_missing:
        print(f"Warning: {n_missing} image(s) from {list_path} were not found in {args.version}.")
    if n_fallback_unscaled:
        print(f"Note: {n_fallback_unscaled} frame(s) had no valid radar associations and used unscaled metric depth.")


if __name__ == "__main__":
    main()