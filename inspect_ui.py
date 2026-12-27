#!/usr/bin/env python3
"""
inspect_ui.py
-------------
Interactive web UI to inspect `per_frame_metrics.csv`, rerun the segdepth
estimation pipeline on selected nuScenes keyframes, score with Singh et al.'s
`nesl_eval` protocol (matching `run_nuscenes.py`), and explore 3D point clouds.

Usage:
    python inspect_ui.py \
        --dataroot /path/to/nuscenes \
        --version v1.0-test \
        --csv results/eval_ours_singh_test/per_frame_metrics.csv
"""

import argparse
import os

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from nuscenes.nuscenes import NuScenes

from segdepth.analysis import compute_segment_depths
from segdepth.cli import add_model_args, apply_overrides, build_pipeline, model_ids
from segdepth.config import AssocConfig
from segdepth.nusc.lidar import project_lidar
from segdepth.nusc.nesl_eval import (
    DEFAULT_RANGES,
    MAP_LABELS,
    evaluate_frame as nesl_evaluate_frame,
    mean_over_frames,
    mean_over_frames_by_class,
)
from segdepth.nusc.radar_association import NONE, CostMatrixAssociator
from segdepth.nusc.scenes import CAMERAS, load_camera_frame
from segdepth.nusc.segment_depth import SOURCE_OWN, segment_dense_depth
from segdepth.nusc.sensors import CameraModel, load_radar_points
from segdepth.segment_split import split_segments


# ---------------------------------------------------------------------------
# Helpers: nuScenes Lookup, Radar 3D Extraction & nesl_eval Formatting
# ---------------------------------------------------------------------------

def build_stem_lookup(nusc: NuScenes, channel: str) -> dict:
    """Maps CAM_FRONT filename stem -> sample_data record."""
    lookup = {}
    for sd in nusc.sample_data:
        if sd["channel"] == channel and sd["is_key_frame"]:
            fname = os.path.basename(sd["filename"].replace("\\", "/"))
            stem = os.path.splitext(fname)[0]
            lookup[stem] = sd
    return lookup


def extract_radar_camera_xyz(pts, assoc: CostMatrixAssociator | None, max_depth: float) -> dict:
    """Transforms radar returns into 3D camera coordinates (X_c, Y_c, Z_c)
    and splits them into assigned vs. unassigned sets."""
    n = len(pts.xy)
    if n == 0:
        empty = np.zeros((0, 3), dtype=np.float32)
        return {"assigned": empty, "unassigned": empty}

    xyz_cam = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        T = pts.T_cam[pts.sweep[i]]
        p_rad = np.array([pts.xy[i, 0], pts.xy[i, 1], 0.0], dtype=np.float64)
        xyz_cam[i] = T[:3, :3] @ p_rad + T[:3, 3]

    in_front = np.isfinite(xyz_cam[:, 2]) & (xyz_cam[:, 2] > 0.5) & (xyz_cam[:, 2] <= max_depth)

    if assoc is not None and len(assoc.A) == n:
        is_assigned = in_front & (assoc.A != NONE) & (assoc.k_match != NONE)
        is_unassigned = in_front & ~is_assigned
        return {
            "assigned": xyz_cam[is_assigned],
            "unassigned": xyz_cam[is_unassigned],
        }

    return {
        "assigned": np.zeros((0, 3), dtype=np.float32),
        "unassigned": xyz_cam[in_front],
    }


def format_nesl_dataframes(ne: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Converts `nesl_evaluate_frame` output into overall and per-class DataFrames."""
    summary = mean_over_frames([ne["maps"]])
    overall_rows = []
    ranges = sorted({k for per in summary.values() for k in per}, key=lambda k: float(k[2:-1]))

    for r_key in ranges:
        mono_mae = summary.get("mono", {}).get(r_key, {}).get("mae_mm")
        for map_key, per in summary.items():
            if r_key not in per:
                continue
            s = per[r_key]
            n_px = ne["maps"].get(map_key, {}).get(r_key, {}).get("n_pixels", 0)
            delta_str = "-"
            if map_key != "mono" and mono_mae:
                pct = 100.0 * (s["mae_mm"] - mono_mae) / mono_mae
                delta_str = f"{pct:+.1f}%"

            overall_rows.append({
                "Range": r_key,
                "Map": MAP_LABELS.get(map_key, map_key),
                "Valid Px": int(n_px),
                "MAE (mm)": round(s["mae_mm"], 2),
                "RMSE (mm)": round(s["rmse_mm"], 2),
                "iMAE (1/km)": round(s["imae_inv_km"], 3),
                "iRMSE (1/km)": round(s["irmse_inv_km"], 3),
                "MAE (m)": round(s["mae_m"], 3),
                "RMSE (m)": round(s["rmse_m"], 3),
                "MAE vs Mono": delta_str,
            })

    by_class = mean_over_frames_by_class([ne["by_class"]], min_px=1)
    b_cls = by_class.get("mono", {})
    n_cls = by_class.get("dense", {})
    class_rows = []

    for r_key in ranges:
        for lab in sorted(set(b_cls.keys()) | set(n_cls.keys())):
            sb = b_cls.get(lab, {}).get(r_key)
            sn = n_cls.get(lab, {}).get(r_key)
            if sb is None or sn is None:
                continue
            mae_chg = f"{100.0 * (sn['mae_mm'] - sb['mae_mm']) / sb['mae_mm']:+.1f}%" if sb["mae_mm"] else "-"
            rmse_chg = f"{100.0 * (sn['rmse_mm'] - sb['rmse_mm']) / sb['rmse_mm']:+.1f}%" if sb["rmse_mm"] else "-"
            class_rows.append({
                "Range": r_key,
                "Class": lab,
                "Pixels": int(sn["n_pixels"]),
                "Mono MAE (mm)": round(sb["mae_mm"], 1),
                "Dense MAE (mm)": round(sn["mae_mm"], 1),
                "MAE Change": mae_chg,
                "Mono RMSE (mm)": round(sb["rmse_mm"], 1),
                "Dense RMSE (mm)": round(sn["rmse_mm"], 1),
                "RMSE Change": rmse_chg,
            })

    class_df = pd.DataFrame(class_rows)
    if not class_df.empty:
        class_df = class_df.sort_values(by=["Range", "Pixels"], ascending=[True, False]).reset_index(drop=True)

    return pd.DataFrame(overall_rows), class_df


# ---------------------------------------------------------------------------
# 2D Visualisation Builders
# ---------------------------------------------------------------------------

def plot_segmentation(image_rgb: np.ndarray, seg_map: np.ndarray,
                      segments_info: list, id2label: dict,
                      results: list | None = None) -> plt.Figure:
    """Renders RGB image blended with panoptic segment colors and class labels."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
    rng = np.random.default_rng(42)
    color_mask = np.zeros_like(image_rgb, dtype=np.uint8)
    id_to_res_label = {r["segment_id"]: r["label"] for r in (results or [])}

    for seg in segments_info:
        sid = seg["id"]
        color = rng.integers(40, 245, size=3, dtype=np.uint8)
        color_mask[seg_map == sid] = color

    blended = cv2.addWeighted(image_rgb, 0.55, color_mask, 0.45, 0)
    ax.imshow(blended)

    for seg in segments_info:
        sid = seg["id"]
        ys, xs = np.where(seg_map == sid)
        if ys.size < 400:
            continue

        if "label" in seg:
            lbl = seg["label"]
        elif sid in id_to_res_label:
            lbl = id_to_res_label[sid]
        else:
            cat_id = seg.get("category_id", seg.get("label_id"))
            lbl = id2label.get(cat_id, str(cat_id)) if cat_id is not None else "unknown"

        ax.text(
            float(np.median(xs)), float(np.median(ys)), f"{lbl} ({sid})",
            color="white", fontsize=7, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55)
        )

    ax.set_title(f"1. Panoptic Segmentation ({len(segments_info)} segments)", fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_depth_map(depth: np.ndarray, title: str, max_depth: float = 80.0,
                   radar_mask: np.ndarray | None = None) -> plt.Figure:
    """Renders a metric depth heatmap with consistent color scaling."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
    disp = np.clip(depth, 0.0, max_depth)
    im = ax.imshow(disp, cmap="turbo_r", vmin=0.0, vmax=max_depth)

    if radar_mask is not None and radar_mask.any():
        ax.contour(radar_mask.astype(float), levels=[0.5], colors="white", linewidths=0.7, alpha=0.7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Depth (m)", fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_radar_association(image_rgb: np.ndarray, seg_map: np.ndarray,
                           assoc: CostMatrixAssociator | None) -> plt.Figure:
    """Plots projected radar points, matched surface pixels, and segment links."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
    ax.imshow(image_rgb)

    if assoc is None:
        ax.set_title("3. Radar Association (No valid radar associations)", fontsize=11)
        ax.axis("off")
        fig.tight_layout()
        return fig

    p = assoc.proj
    in_img = p.valid & (p.u0 >= 0) & (p.v0 >= 0)
    assigned = in_img & (assoc.A != NONE) & (assoc.k_match != NONE)
    unassigned = in_img & ~assigned

    used_sids = set(assoc.ids[assoc.A[assigned]].tolist())
    if used_sids:
        overlay = np.zeros_like(image_rgb, dtype=np.uint8)
        for sid in used_sids:
            overlay[seg_map == sid] = (0, 220, 130)
        ax.imshow(overlay, alpha=0.25)

    if unassigned.any():
        ax.scatter(p.u0[unassigned], p.v0[unassigned], c="red", marker="x",
                   s=28, linewidths=1.2, label=f"Unassigned ({unassigned.sum()})")

    if assigned.any():
        idx = np.flatnonzero(assigned)
        k = assoc.k_match[idx]
        u_rad, v_rad = p.u0[idx], p.v0[idx]
        u_px, v_px = assoc.px_u[k], assoc.px_v[k]

        for ur, vr, up, vp in zip(u_rad, v_rad, u_px, v_px):
            ax.plot([ur, up], [vr, vp], color="#00ffcc", linewidth=0.9, alpha=0.8)

        sc = ax.scatter(u_rad, v_rad, c=p.range_m[idx], cmap="cool",
                        edgecolors="black", linewidths=0.6, s=42, zorder=4,
                        label=f"Assigned ({len(idx)})")
        ax.scatter(u_px, v_px, c="yellow", marker="o", s=14, zorder=5, label="Matched pixel")
        cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label("Radar Range (m)", fontsize=9)

    ax.legend(loc="lower right", fontsize=8, framealpha=0.75)
    ax.set_title(
        f"3. Radar Association (scale={assoc.assoc_scale:.3f}, "
        f"{assigned.sum()}/{in_img.sum()} pts matched)",
        fontsize=11,
    )
    ax.axis("off")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3D Point Cloud Back-Projection (Plotly)
# ---------------------------------------------------------------------------
def build_point_cloud_figure(
    image_rgb: np.ndarray,
    cam: CameraModel,
    mono_depth: np.ndarray,
    fused_depth: np.ndarray,
    gt_lidar_uvz: tuple | None,
    radar_3d: dict | None,
    mode: str = "Radar-Adjusted (RGB)",
    stride: int = 4,
    max_depth: float = 80.0,
) -> go.Figure:
    """Back-projects 2D depth maps into 3D camera coordinates (X right, Y forward, Z up)
    and overlays LiDAR and 3D radar returns."""
    H, W = mono_depth.shape
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]

    vv, uu = np.mgrid[0:H:stride, 0:W:stride]
    rgb_sub = image_rgb[0:H:stride, 0:W:stride]

    def backproject(d_map):
        d = d_map[0:H:stride, 0:W:stride]
        ok = np.isfinite(d) & (d > 0.5) & (d <= max_depth)
        u_v, v_v, z_v = uu[ok], vv[ok], d[ok]
        x_v = (u_v - cx) * z_v / fx
        y_v = (v_v - cy) * z_v / fy
        cols = rgb_sub[ok]
        rgb_str = [f"rgb({r},{g},{b})" for r, g, b in cols]
        return x_v, y_v, z_v, rgb_str

    traces = []

    if mode in ("Monocular (RGB)", "Monocular (Depth)", "Side-by-Side Overlay (Mono vs Radar-Adjusted)"):
        xm, ym, zm, cm = backproject(mono_depth)
        is_overlay = mode.startswith("Side-by-Side")
        traces.append(go.Scatter3d(
            x=xm, y=zm, z=-ym,
            mode="markers",
            name="Monocular Depth",
            marker=dict(
                size=1.8,
                color="rgba(255, 90, 90, 0.55)" if is_overlay else (zm if "Depth" in mode else cm),
                colorscale="Turbo_r" if "Depth" in mode else None,
                cmin=0, cmax=max_depth,
            ),
        ))

    if mode in ("Radar-Adjusted (RGB)", "Radar-Adjusted (Depth)", "Side-by-Side Overlay (Mono vs Radar-Adjusted)"):
        xf, yf, zf, cf = backproject(fused_depth)
        is_overlay = mode.startswith("Side-by-Side")
        traces.append(go.Scatter3d(
            x=xf, y=zf, z=-yf,
            mode="markers",
            name="Radar-Adjusted Depth",
            marker=dict(
                size=2.0,
                color="rgba(0, 200, 140, 0.75)" if is_overlay else (zf if "Depth" in mode else cf),
                colorscale="Turbo_r" if "Depth" in mode else None,
                cmin=0, cmax=max_depth,
            ),
        ))

    if gt_lidar_uvz is not None:
        ul, vl, zl = gt_lidar_uvz
        ok_l = (zl > 0.5) & (zl <= max_depth)
        ul, vl, zl = ul[ok_l], vl[ok_l], zl[ok_l]
        xl = (ul - cx) * zl / fx
        yl = (vl - cy) * zl / fy
        traces.append(go.Scatter3d(
            x=xl, y=zl, z=-yl,
            mode="markers",
            name="LiDAR Ground Truth",
            marker=dict(size=2.2, color="darkgoldenrod", opacity=0.8),
        ))

    if radar_3d is not None:
        rad_ass = radar_3d.get("assigned")
        if rad_ass is not None and len(rad_ass) > 0:
            traces.append(go.Scatter3d(
                x=rad_ass[:, 0], y=rad_ass[:, 2], z=-rad_ass[:, 1],
                mode="markers",
                name=f"Radar Assigned ({len(rad_ass)})",
                marker=dict(
                    size=5.5,
                    symbol="diamond",
                    color="#00e5ff",
                    line=dict(color="black", width=1),
                ),
            ))
        rad_un = radar_3d.get("unassigned")
        if rad_un is not None and len(rad_un) > 0:
            traces.append(go.Scatter3d(
                x=rad_un[:, 0], y=rad_un[:, 2], z=-rad_un[:, 1],
                mode="markers",
                name=f"Radar Unassigned ({len(rad_un)})",
                marker=dict(
                    size=4.5,
                    symbol="diamond",
                    color="#ff3b30",
                    opacity=0.85,
                ),
            ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"3D Point Cloud — {mode} (stride={stride}px)",
        height=650,
        margin=dict(l=0, r=0, b=0, t=40),
        legend=dict(x=0.01, y=0.99),
        scene=dict(
            xaxis_title="X Lateral (m)",
            yaxis_title="Z Forward (m)",
            zaxis_title="Y Height (m)",
            aspectmode="data",
            camera=dict(eye=dict(x=0.0, y=-1.3, z=0.5)),
        ),
    )
    return fig

# ---------------------------------------------------------------------------
# Scene Sorting / Filtering
# ---------------------------------------------------------------------------

ALL_SCENES = "All scenes"
UNKNOWN_SCENE = "unknown"
SORT_CSV = "CSV order"
SORT_SCENE_ASC = "Scene (ascending)"
SORT_SCENE_DESC = "Scene (descending)"


def add_scene_column(df: pd.DataFrame, nusc, stem_to_sd: dict) -> pd.DataFrame:
    """Adds a `scene` column by looking up each frame stem in nuScenes. Stems not
    found keep the CSV's own `scene` value if it has one, else 'unknown'."""
    if "stem" not in df.columns:
        return df
    names = []
    old = df["scene"] if "scene" in df.columns else [None] * len(df)
    for stem, previous in zip(df["stem"].astype(str), old):
        sd = stem_to_sd.get(stem)
        if sd is None:
            names.append(UNKNOWN_SCENE if pd.isna(previous) else str(previous))
            continue
        sample = nusc.get("sample", sd["sample_token"])
        names.append(nusc.get("scene", sample["scene_token"])["name"])
    out = df.drop(columns="scene", errors="ignore")
    out.insert(out.columns.get_loc("stem") + 1, "scene", names)
    return out


def view_by_scene(df: pd.DataFrame, stem_to_sd: dict, scene: str, order: str) -> pd.DataFrame:
    """Filtered and sorted copy of `df`. Frames within a scene are in time order."""
    if "scene" not in df.columns:
        return df
    view = df if scene in (None, ALL_SCENES) else df[df["scene"] == scene]
    if order == SORT_CSV:
        return view.reset_index(drop=True)
    times = view["stem"].astype(str).map(lambda s: stem_to_sd.get(s, {}).get("timestamp", 0))
    view = view.assign(_time=times).sort_values(
        ["scene", "_time"], ascending=[order == SORT_SCENE_ASC, True], kind="stable")
    return view.drop(columns="_time").reset_index(drop=True)


def stem_list(df: pd.DataFrame) -> list:
    return df["stem"].astype(str).tolist() if "stem" in df.columns else []


def scene_choices(df: pd.DataFrame) -> list:
    names = sorted(df["scene"].unique()) if "scene" in df.columns else []
    return [ALL_SCENES, *names]


# ---------------------------------------------------------------------------
# Application State & Gradio Callbacks
# ---------------------------------------------------------------------------

class InspectorApp:
    def __init__(self, args):
        self.args = args
        print(f"Loading nuScenes ({args.version}) from {args.dataroot}...")
        self.nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
        self.stem_to_sd = build_stem_lookup(self.nusc, args.camera)
        self.pipeline = build_pipeline(args)
        self.df = add_scene_column(self._load_csv(args.csv), self.nusc, self.stem_to_sd)
        self.view_df = self.df          # rows currently shown in the table
        self.last_run = {}

    @staticmethod
    def _load_csv(csv_path: str | None) -> pd.DataFrame:
        if csv_path and os.path.isfile(csv_path):
            return pd.read_csv(csv_path)
        return pd.DataFrame(columns=["frame_idx", "stem", "mae_mm_50m", "rmse_mm_50m"])

    def on_upload_csv(self, file_obj, order: str):
        if file_obj is None:
            return gr.update(), gr.update(), gr.update()
        self.df = add_scene_column(pd.read_csv(file_obj.name), self.nusc, self.stem_to_sd)
        self.view_df = view_by_scene(self.df, self.stem_to_sd, ALL_SCENES, order)
        stems = stem_list(self.view_df)
        return (
            self.view_df,
            gr.update(choices=stems, value=stems[0] if stems else None),
            gr.update(choices=scene_choices(self.df), value=ALL_SCENES),
        )

    def on_view_change(self, scene: str, order: str, current_stem: str):
        self.view_df = view_by_scene(self.df, self.stem_to_sd, scene, order)
        stems = stem_list(self.view_df)
        # Keep the selected frame if it is still visible
        value = current_stem if current_stem in stems else (stems[0] if stems else None)
        return self.view_df, gr.update(choices=stems, value=value)

    def on_select_row(self, evt: gr.SelectData):
        view = self.view_df
        if evt is None or view.empty or "stem" not in view.columns:
            return gr.update()
        # row_value stays correct if the table was also sorted by a column header
        row = getattr(evt, "row_value", None)
        if row:
            return str(row[view.columns.get_loc("stem")])
        row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        if 0 <= row_idx < len(view):
            return str(view.iloc[row_idx]["stem"])
        return gr.update()

    def run_frame(self, stem: str, split_method: str, erosion_px: int,
                  radar_sweeps: int, front_radar_only: bool, max_depth: float,
                  intersect_only: bool, pc_mode: str, pc_stride: int,
                  show_lidar_gt: bool, show_radar_pc: bool):
        stem = (stem or "").strip()
        if not stem:
            raise gr.Error("Please select or enter a frame stem first.")

        sd_rec = self.stem_to_sd.get(stem)
        if sd_rec is None:
            raise gr.Error(f"Stem '{stem}' not found in nuScenes {self.args.version} ({self.args.camera}).")

        sample_token = sd_rec["sample_token"]
        sample = self.nusc.get("sample", sample_token)
        scene = self.nusc.get("scene", sample["scene_token"])
        idx = 0
        if not self.df.empty and "stem" in self.df.columns:
            matches = self.df.index[self.df["stem"] == stem].tolist()
            if matches:
                idx = int(self.df.loc[matches[0], "frame_idx"]) if "frame_idx" in self.df.columns else matches[0]

        image, cam_token, _ = load_camera_frame(self.nusc, scene, sample_token,
                                                self.args.camera, idx)
        image_rgb = np.asarray(image)
        cam = CameraModel.from_nusc(self.nusc, cam_token)

        # 1. Monocular Depth + Panoptic Segmentation
        pred = self.pipeline(image)
        split_labels = ["building", "pole", "traffic light", "traffic sign"]
        if split_method != "off":
            kw = {"edge_thresh": 0.08} if split_method == "depth" else {}
            pred["seg_map"], pred["segments_info"] = split_segments(
                pred, self.pipeline.id2label, split_method,
                labels=split_labels, bands=False, **kw
            )

        results = compute_segment_depths(
            pred["seg_map"], pred["segments_info"], self.pipeline.id2label, pred["closeness"],
            erosion_px=int(erosion_px), min_pixels=self.args.min_pixels,
            metric_depth=pred["metric_depth"], metric_valid=pred["metric_valid"],
            stuff_classes=self.pipeline.stuff_classes,
        )

        # 2. Radar Loading + Cost-Matrix Association + Dense Adjustment
        channels = ["RADAR_FRONT"] if front_radar_only else None
        pts = load_radar_points(
            self.nusc, sample_token, cam_token,
            channels=channels,
            nsweeps=int(radar_sweeps),
            use_default_filters=not self.args.no_radar_filters,
        )

        assoc = None
        dense_depth = None
        radar_mask = np.zeros(pred["seg_map"].shape, dtype=bool)
        if results:
            try:
                assoc = CostMatrixAssociator(
                    pts, cam, pred["seg_map"], pred["metric_depth"],
                    results, self.args.assoc_cfg, metric_valid=pred["metric_valid"]
                )
                assoc.fit(verbose=False)
                sd = segment_dense_depth(assoc, pred["metric_depth"], pred["metric_valid"])
                dense_depth = sd.depth
                radar_mask = sd.source == SOURCE_OWN
            except ValueError:
                assoc = None

        mono_depth = np.where(pred["metric_valid"], pred["metric_depth"], max_depth)
        if dense_depth is None:
            dense_depth = mono_depth.copy()

        mono_depth = np.clip(mono_depth, 1e-3, max_depth).astype(np.float32)
        dense_depth = np.clip(dense_depth, 1e-3, max_depth).astype(np.float32)

        # 3. Singh et al. (`nesl_eval`) Evaluation matching `run_nuscenes.py`
        nesl_cfg = {
            "ranges": list(DEFAULT_RANGES),
            "min_depth": 0.0,
            "clip": [1e-3, float(max_depth)],
            "intersect_only": bool(intersect_only),
            "class_min_px": 1,
        }
        label_of = {int(r["segment_id"]): r["label"] for r in results}

        try:
            ne = nesl_evaluate_frame(
                self.nusc,
                sample_token,
                cam_token,
                nesl_cfg,
                mono=pred["metric_depth"],
                dense=dense_depth,
                valid=pred["metric_valid"],
                aligned=None,
                classes=(pred["seg_map"], label_of),
            )
            live_metrics_df, class_metrics_df = format_nesl_dataframes(ne)
        except Exception:
            live_metrics_df = pd.DataFrame()
            class_metrics_df = pd.DataFrame()

        # Raw single-sweep LiDAR points (no occlusion filter) for 3D viewer overlay
        gt_uvz = None
        try:
            gt_uvz = project_lidar(self.nusc, sample_token, cam_token, occlusion_filter=False)
        except Exception:
            gt_uvz = None

        csv_row_df = pd.DataFrame()
        if not self.df.empty and "stem" in self.df.columns:
            csv_row_df = self.df[self.df["stem"] == stem]

        # 4. Generate 4 Diagnostic Plots
        fig_seg = plot_segmentation(
            image_rgb, pred["seg_map"], pred["segments_info"],
            self.pipeline.id2label, results=results
        )
        fig_mono = plot_depth_map(mono_depth, "2. Monocular Depth Map (Depth Anything V2)", max_depth=max_depth)
        fig_assoc = plot_radar_association(image_rgb, pred["seg_map"], assoc)
        fig_fused = plot_depth_map(
            dense_depth, "4. Final Radar-Adjusted Depth Map (white = radar-calibrated)",
            max_depth=max_depth, radar_mask=radar_mask
        )

        # Cache arrays for instant 3D viewer toggles
        radar_3d = extract_radar_camera_xyz(pts, assoc, max_depth=max_depth)
        self.last_run = {
            "image_rgb": image_rgb,
            "cam": cam,
            "mono_depth": mono_depth,
            "dense_depth": dense_depth,
            "gt_uvz": gt_uvz,
            "radar_3d": radar_3d,
            "max_depth": max_depth,
        }

        fig_pc = build_point_cloud_figure(
            image_rgb, cam, mono_depth, dense_depth,
            gt_uvz if show_lidar_gt else None,
            radar_3d if show_radar_pc else None,
            mode=pc_mode, stride=int(pc_stride), max_depth=max_depth
        )

        status = (
            f"Scene: **{scene['name']}** | Sample Token: `{sample_token}` | "
            f"Radar-calibrated pixels: **{100.0 * radar_mask.mean():.1f}%**"
        )
        return (
            status, fig_seg, fig_mono, fig_assoc, fig_fused,
            live_metrics_df, class_metrics_df, csv_row_df, fig_pc
        )

    def update_point_cloud_only(self, pc_mode: str, pc_stride: int,
                                show_lidar_gt: bool, show_radar_pc: bool):
        """Re-renders the 3D point cloud immediately from cached depth maps."""
        if not self.last_run:
            return go.Figure()
        lr = self.last_run
        return build_point_cloud_figure(
            lr["image_rgb"], lr["cam"], lr["mono_depth"], lr["dense_depth"],
            lr["gt_uvz"] if show_lidar_gt else None,
            lr["radar_3d"] if show_radar_pc else None,
            mode=pc_mode, stride=int(pc_stride), max_depth=lr["max_depth"]
        )


# ---------------------------------------------------------------------------
# CLI & UI Layout
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataroot", default="nuscenes", help="Path to nuScenes dataset root")
    p.add_argument("--version", default="v1.0-test", help="nuScenes split version (e.g., v1.0-test, v1.0-mini)")
    p.add_argument("--camera", default="CAM_FRONT", choices=CAMERAS)
    p.add_argument("--csv", default="results/eval_ours_singh_test/per_frame_metrics.csv",
                   help="Path to per_frame_metrics.csv")
    p.add_argument("--min-pixels", type=int, default=50)
    p.add_argument("--no-radar-filters", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="assoc.FIELD=VALUE")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    add_model_args(p)

    args = p.parse_args()
    _, metric = model_ids(args)
    if metric is None:
        args.depth = "metric"
        _, metric = model_ids(args)
        if metric is None:
            p.error("Requires metric depth (--depth metric).")

    args.assoc_cfg = AssocConfig()
    apply_overrides(args.set, {"assoc": args.assoc_cfg})
    return args


def build_ui(app: InspectorApp) -> gr.Blocks:
    initial_stems = stem_list(app.df)

    with gr.Blocks(title="SegDepth Frame Inspector", theme=gr.themes.Soft()) as demo:
        gr.Markdown("## nuScenes Radar-Camera Depth Estimation Inspector")

        with gr.Row():
            with gr.Column(scale=2):
                with gr.Row():
                    scene_filter = gr.Dropdown(
                        choices=scene_choices(app.df), value=ALL_SCENES, label="Filter by Scene",
                    )
                    scene_sort = gr.Dropdown(
                        choices=[SORT_CSV, SORT_SCENE_ASC, SORT_SCENE_DESC],
                        value=SORT_CSV, label="Sort",
                    )
                csv_table = gr.Dataframe(
                    value=app.df,
                    label="Per-Frame Evaluation Metrics (click any row to select frame)",
                    interactive=False,
                    max_height=380,
                )
            with gr.Column(scale=1):
                csv_upload = gr.File(
                    label="Load per_frame_metrics.csv",
                    file_types=[".csv"],
                    height=75,
                )
                stem_dropdown = gr.Dropdown(
                    choices=initial_stems,
                    value=initial_stems[0] if initial_stems else None,
                    allow_custom_value=True,
                    label="Selected Frame Stem",
                )
                split_method = gr.Dropdown(
                    choices=["depth", "components", "bands", "off"],
                    value="depth",
                    label="Segment Split Method",
                )
                with gr.Row():
                    erosion_px = gr.Slider(0, 6, value=2, step=1, label="Mask Erosion (px)")
                    radar_sweeps = gr.Slider(1, 5, value=1, step=1, label="Radar Sweeps")
                with gr.Row():
                    front_radar_only = gr.Checkbox(value=True, label="RADAR_FRONT Only")
                    intersect_only = gr.Checkbox(value=False, label="Intersect Only (nesl)")
                    max_depth = gr.Number(value=80.0, label="Max Depth (m)")

                run_btn = gr.Button("Run Estimation on Selected Frame", variant="primary")

        status_md = gr.Markdown("Select a frame and click **Run Estimation on Selected Frame**.")

        with gr.Tabs():
            with gr.Tab("2D Pipeline Outputs"):
                with gr.Row():
                    plot_seg = gr.Plot(label="Panoptic Segmentation")
                    plot_mono = gr.Plot(label="Monocular Depth Map")
                with gr.Row():
                    plot_assoc = gr.Plot(label="Radar Association")
                    plot_fused = gr.Plot(label="Final Radar-Adjusted Depth Map")

            with gr.Tab("Evaluation Results"):
                gr.Markdown("### Singh et al. (`nesl_eval`) Protocol — Whole Image (`monocular` vs. `radar dense`)")
                live_metrics_table = gr.Dataframe(interactive=False)
                gr.Markdown("### Per-Class Breakdown (`monocular` vs. `radar dense`)")
                class_metrics_table = gr.Dataframe(interactive=False, max_height=320)
                gr.Markdown("### Loaded CSV Metrics Row")
                csv_row_table = gr.Dataframe(interactive=False)

            with gr.Tab("3D Point Cloud Viewer"):
                with gr.Row():
                    pc_mode = gr.Dropdown(
                        choices=[
                            "Radar-Adjusted (RGB)",
                            "Radar-Adjusted (Depth)",
                            "Monocular (RGB)",
                            "Monocular (Depth)",
                            "Side-by-Side Overlay (Mono vs Radar-Adjusted)",
                        ],
                        value="Radar-Adjusted (RGB)",
                        label="Point Cloud Depth Source & Coloring",
                    )
                    pc_stride = gr.Slider(2, 10, value=4, step=1, label="Pixel Subsampling Stride")
                    show_lidar_gt = gr.Checkbox(value=True, label="Overlay LiDAR GT (gold)")
                    show_radar_pc = gr.Checkbox(value=True, label="Overlay Radar Points (diamond)")
                pc_plot = gr.Plot(label="Interactive 3D Point Cloud")

        # Event wiring
        csv_upload.change(app.on_upload_csv, inputs=[csv_upload, scene_sort],
                          outputs=[csv_table, stem_dropdown, scene_filter])
        # .input fires only on user changes, not when an upload resets the filter
        for ctrl in (scene_filter, scene_sort):
            ctrl.input(app.on_view_change, inputs=[scene_filter, scene_sort, stem_dropdown],
                       outputs=[csv_table, stem_dropdown])
        csv_table.select(app.on_select_row, outputs=[stem_dropdown])

        run_btn.click(
            app.run_frame,
            inputs=[
                stem_dropdown, split_method, erosion_px, radar_sweeps,
                front_radar_only, max_depth, intersect_only,
                pc_mode, pc_stride, show_lidar_gt, show_radar_pc
            ],
            outputs=[
                status_md, plot_seg, plot_mono, plot_assoc, plot_fused,
                live_metrics_table, class_metrics_table, csv_row_table, pc_plot
            ],
        )

        for ctrl in (pc_mode, pc_stride, show_lidar_gt, show_radar_pc):
            ctrl.change(
                app.update_point_cloud_only,
                inputs=[pc_mode, pc_stride, show_lidar_gt, show_radar_pc],
                outputs=[pc_plot],
            )

    return demo


if __name__ == "__main__":
    cli_args = parse_args()
    inspector = InspectorApp(cli_args)
    ui = build_ui(inspector)
    ui.launch(server_port=cli_args.port, share=cli_args.share)