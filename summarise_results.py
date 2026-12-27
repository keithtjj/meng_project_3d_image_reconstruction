#!/usr/bin/env python3
"""
summarise_results.py
--------------------
Collects the JSON outputs of run_nuscenes.py and writes tables, figures and a
Markdown report, pooled over all keyframes and scenes.
 
Inputs (under --results-dir, one sub-folder per scene):
  {stem}_meta.json                      per keyframe (primary source)
  {scene}_{camera}_summary.json         per scene (fallback if no meta files)
  {stem}_depth_vs_base_segments.json    per keyframe, per segment
  {scene}_{camera}_aggregate.json       per scene (saturation)
 
Pooling is exact for means (AbsRel, MAE, delta, win/loss rates; RMSE via mean
square) and for association counts. Medians (log bias) are per frame only. MAE
is left empty where any contributing frame lacks it (runs before MAE was added).
 
The nesl_* tables use the protocol of Singh et al. instead: the per-frame metrics
stored by run_nuscenes.py (MAE/RMSE in mm, iMAE/iRMSE in 1/km at 50, 70 and 80 m,
raw single-sweep LiDAR) are averaged over frames, as in the nesl scorer.
 
Outputs (in --out, default {results-dir}/report):
  tables   frames, scenes, methods, vs_base_by_depth, vs_base_by_source,
           vs_base_by_class, association, segments, segments_by_label,
           saturation, bootstrap, nesl_methods, nesl_bootstrap, nesl_by_scene,
           nesl_by_class, nesl_frames   (.csv, .md, optionally .tex)
  figures  fig_methods_by_scene, fig_frames, fig_depth_bins, fig_class_change,
           fig_segment_factors, fig_global_factor, fig_association, fig_nesl, fig_nesl_class (.png)
  report.md
  per_frame_metrics.csv   one row per keyframe, for inspect_ui.py
 
Usage:
  python summarise_results.py --results-dir results/nuscenes
  python summarise_results.py --results-dir results/nuscenes --scenes scene-0103 scene-0916 \\
      --formats csv md tex
"""
 
import argparse
import json
import re
from collections import Counter
from pathlib import Path
 
import matplotlib
 
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
 
META_RE = re.compile(r"^(?P<scene>.+)_(?P<idx>\d{3})_(?P<cam>CAM_[A-Z_]+)_meta\.json$")
BINS = ["0-10 m", "10-20 m", "20-30 m", "30-50 m"] 
METHODS = {"metric_unscaled": "Base Depth Anything",
           "radar_global_scale": "Radar global factor",
           "radar_global_affine": "Radar global scale+shift",
           "radar_segment": "Radar per-segment",
           "oracle_lidar_scale": "Oracle LiDAR scale"}
EXTRA = {"radar_segment_own_radar": "Radar per-segment (own-radar pixels)",
         "radar_segment_fallback": "Radar per-segment (fallback pixels)"}
COLORS = {"metric_unscaled": "0.6", "radar_global_scale": "tab:orange",
          "radar_global_affine": "tab:purple", "radar_segment": "tab:blue",
          "oracle_lidar_scale": "tab:green"}
METRIC_NAMES = {"abs_rel": "AbsRel", "mae_m": "MAE (m)"}
 
# Singh et al. (nesl) protocol, as saved by segdepth/nusc/nesl_eval.py
NESL_MAPS = {"mono": "Monocular (DepthPro)",
             "global_align": "Global radar alignment",
             "dense": "Radar dense depth (per-segment)"}
NESL_COLORS = {"mono": "0.6", "global_align": "tab:purple", "dense": "tab:blue"}
NESL_METRICS = {"mae_mm": "MAE (mm)", "rmse_mm": "RMSE (mm)",
                "imae_inv_km": "iMAE (1/km)", "irmse_inv_km": "iRMSE (1/km)"}
NESL_NOTE = ("Singh et al. (nesl) protocol: whole image, raw single-sweep LiDAR without "
             "occlusion filtering, per-frame MAE/RMSE (mm) and iMAE/iRMSE (1/km) for LiDAR "
             "depths below 50, 70 and 80 m, averaged over frames (not pooled over pixels). "
             "Predictions are clipped as in the export scripts; NaN becomes the range limit.")
 
 
# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load(p):
    with open(p) as fh:
        return json.load(fh)
 
 
def _get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or d.get(k) is None:
            return default
        d = d[k]
    return d
 
 
def load_frames(root, camera, scenes=None):
    frames = []
    dirs = [root] if any(root.glob(f"*_{camera}_meta.json")) else \
        sorted(p for p in root.iterdir() if p.is_dir())
    for sdir in dirs:
        metas = sorted(sdir.glob(f"*_{camera}_meta.json"))
        if metas:
            for p in metas:
                m = META_RE.match(p.name)
                if not m or (scenes and m["scene"] not in scenes):
                    continue
                stem = p.name[:-len("_meta.json")]
                seg = sdir / f"{stem}_depth_vs_base_segments.json"
                frames.append({"scene": m["scene"], "idx": int(m["idx"]), "stem": stem,
                               "meta": _load(p), "segments": _load(seg) if seg.exists() else None})
            continue
        if scenes and sdir.name not in scenes:
            continue
        summ = sdir / f"{sdir.name}_{camera}_summary.json"
        if summ.exists():                     # keyframe index = list position (may differ)
            for i, meta in enumerate(_load(summ)):
                frames.append({"scene": sdir.name, "idx": i, "stem": f"{sdir.name}_{i:03d}_{camera}",
                               "meta": meta, "segments": None})
    return frames
 
 
def _frame_get(f, *keys):
    return _get(f["meta"], *keys)
 
 
# --------------------------------------------------------------------------- #
# Pooling
# --------------------------------------------------------------------------- #
def _wmean(items, w, key, square=False):
    """Weighted mean of key over items; None if any item lacks it."""
    vals = [s.get(key) for s in items]
    if any(v is None for v in vals):
        return None
    v = np.array(vals, float)
    return float(np.sqrt(np.sum(w * v ** 2))) if square else float(np.sum(w * v))
 
 
def pool_stats(items):
    """Exact pooling of {n, abs_rel, mae_m, rmse_m, delta_1_25} dicts."""
    items = [s for s in items if s and s.get("n") and s.get("abs_rel") is not None]
    if not items:
        return None
    n = np.array([s["n"] for s in items], float)
    w = n / n.sum()
    return {"n": int(n.sum()), "abs_rel": _wmean(items, w, "abs_rel"),
            "mae_m": _wmean(items, w, "mae_m"),
            "rmse_m": _wmean(items, w, "rmse_m", square=True),
            "delta_1_25": _wmean(items, w, "delta_1_25"), "frames": len(items)}
 
 
def _change_pct(new, base):
    return None if new is None or base in (None, 0) else 100 * (new - base) / base
 
 
def pool_paired(items):
    """Exact pooling of paired base/new comparisons (depth_compare.paired_compare)."""
    items = [c for c in items if c and c.get("n") and c.get("base") and c.get("new")]
    if not items:
        return None
    n = np.array([c["n"] for c in items], float)
    w = n / n.sum()
    b = pool_stats([c["base"] for c in items])
    nw = pool_stats([c["new"] for c in items])
    return {"n": int(n.sum()), "frames": len(items),
            "base_abs_rel": b["abs_rel"], "new_abs_rel": nw["abs_rel"],
            "change_pct": _change_pct(nw["abs_rel"], b["abs_rel"]),
            "base_mae_m": b["mae_m"], "new_mae_m": nw["mae_m"],
            "mae_change_pct": _change_pct(nw["mae_m"], b["mae_m"]),
            "base_rmse_m": b["rmse_m"], "new_rmse_m": nw["rmse_m"],
            "base_delta_1_25": b["delta_1_25"], "new_delta_1_25": nw["delta_1_25"],
            "win_rate": _wmean(items, w, "win_rate"), "loss_rate": _wmean(items, w, "loss_rate")}
 
 
def summarise_counts(counts):
    ratio = lambda a, b: a / b if b else None
    rows = []
    for m in dict.fromkeys(k.split("/", 1)[0] for k in counts):
        c = {k.split("/", 1)[1]: v for k, v in counts.items() if k.startswith(m + "/")}
        row = {"method": m, "n_pos": c.get("n_pos", 0),
               "recall": ratio(c.get("tp", 0), c.get("n_pos", 0)),
               "precision": ratio(c.get("n_obj_correct", 0), c.get("n_obj_assigned", 0)),
               "false_object_rate": ratio(c.get("bg_to_obj", 0), c.get("n_bg", 0)),
               "n_unmatched": c.get("n_unmatched", 0)}
        if "n_pos_thing" in c:
            row.update(recall_thing=ratio(c["tp_thing"], c["n_pos_thing"]),
                       recall_stuff=ratio(c["tp_stuff"], c["n_pos_stuff"]),
                       label_accuracy=ratio(c["label_ok"], c["n_pos_assigned"]),
                       clutter_assigned_rate=ratio(c["bg_assigned"], c["n_bg"]))
        rows.append(row)
    return rows
 
 
def sum_counts(frames):
    tot = Counter()
    for f in frames:
        tot.update(_frame_get(f, "radar_association", "evaluation", "counts") or {})
    return tot
 
 
def bootstrap(frames, unit, metric="abs_rel", n_boot=5000, seed=0):
    """Change (new - base) of a mean metric (abs_rel or mae_m), resampling frames
    or whole scenes. Frames lacking the metric are skipped."""
    acc = {}
    for f in frames:
        o = _frame_get(f, "dense_depth", "vs_base", "overall")
        if not o or not o.get("n"):
            continue
        b, nw = o["base"].get(metric), o["new"].get(metric)
        if b is None or nw is None:
            continue
        key = f["scene"] if unit == "scene" else (f["scene"], f["idx"])
        a = acc.setdefault(key, [0.0, 0.0, 0.0])
        a[0] += o["n"]
        a[1] += b * o["n"]
        a[2] += nw * o["n"]
    if len(acc) < 2:
        return None
    n, sb, sn = np.array(list(acc.values())).T
    pick = np.random.default_rng(seed).integers(0, len(n), (n_boot, len(n)))
    d = (sn[pick].sum(1) - sb[pick].sum(1)) / n[pick].sum(1)
    r = 100 * (sn[pick].sum(1) - sb[pick].sum(1)) / sb[pick].sum(1)
    return {"metric": metric, "unit": unit, "units": len(n),
            "base": sb.sum() / n.sum(), "new": sn.sum() / n.sum(),
            "delta": (sn.sum() - sb.sum()) / n.sum(),
            "ci95_low": np.percentile(d, 2.5), "ci95_high": np.percentile(d, 97.5),
            "change_pct": 100 * (sn.sum() - sb.sum()) / sb.sum(),
            "change_pct_ci95_low": np.percentile(r, 2.5),
            "change_pct_ci95_high": np.percentile(r, 97.5),
            "share_not_better": float(np.mean(d >= 0))}
 
 
# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def _bias_pct(x):
    return None if x is None else 100 * (np.exp(x) - 1)
 
 
def frame_table(frames):
    rows = []
    for f in frames:
        m = f["meta"]
        ra, dd = m.get("radar_association") or {}, m.get("dense_depth") or {}
        lc, ov = dd.get("lidar_comparison") or {}, _get(dd, "vs_base", "overall") or {}
        mv = _get(m, "lidar_validation", "metric_vs_lidar") or {}
        ev = _get(ra, "evaluation", "metrics", "cost_matrix") or {}
        rows.append({
            "scene": f["scene"], "keyframe": f["idx"], "n_lidar": ov.get("n"),
            **{f"abs_rel_{k}": _get(lc, k, "abs_rel") for k in METHODS},
            **{f"mae_{k}": _get(lc, k, "mae_m") for k in METHODS},
            "change_pct": None if ov.get("rel_change_abs_rel") is None
            else 100 * ov["rel_change_abs_rel"],
            "mae_change_pct": None if ov.get("rel_change_mae") is None
            else 100 * ov["rel_change_mae"],
            "win_rate": ov.get("win_rate"), "loss_rate": ov.get("loss_rate"),
            "base_bias_pct": _bias_pct(_get(ov, "base", "log_bias")),
            "new_bias_pct": _bias_pct(_get(ov, "new", "log_bias")),
            "own_pixel_share": dd.get("pixel_share_own_radar"),
            "segments_with_radar": dd.get("segments_with_radar"),
            "fallback_factor": dd.get("fallback_factor"),
            "global_factor": ra.get("global_factor", dd.get("global_factor")),
            "lidar_scale": ra.get("lidar_scale", mv.get("median_scale_gt_over_pred")),
            "radar_assigned": ra.get("n_assigned"), "radar_in_range": ra.get("n_in_range"),
            "assoc_recall": ev.get("recall"), "assoc_precision": ev.get("precision")})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values(["scene", "keyframe"]).reset_index(drop=True)
    return df.dropna(axis=1, how="all")                 # drop methods never computed
 
 
def scene_table(frames):
    groups = {}
    for f in frames:
        groups.setdefault(f["scene"], []).append(f)
    if len(groups) > 1:
        groups["ALL"] = frames
    rows = []
    for scene, fs in groups.items():
        row = {"scene": scene, "keyframes": len(fs)}
        for k in METHODS:
            s = pool_stats([_frame_get(f, "dense_depth", "lidar_comparison", k) for f in fs])
            row[f"abs_rel_{k}"] = s and s["abs_rel"]
            row[f"mae_{k}"] = s and s["mae_m"]
        p = pool_paired([_frame_get(f, "dense_depth", "vs_base", "overall") for f in fs])
        row.update(n_lidar=p and p["n"], change_pct=p and p["change_pct"],
                   mae_change_pct=p and p["mae_change_pct"],
                   win_rate=p and p["win_rate"], loss_rate=p and p["loss_rate"])
        a = {r["method"]: r for r in summarise_counts(sum_counts(fs))}.get("cost_matrix", {})
        row.update(assoc_recall=a.get("recall"), assoc_precision=a.get("precision"))
        rows.append(row)
    return pd.DataFrame(rows).dropna(axis=1, how="all")
 
 
def methods_table(frames):
    rows = []
    for k, name in {**METHODS, **EXTRA}.items():
        s = pool_stats([_frame_get(f, "dense_depth", "lidar_comparison", k) for f in frames])
        if s:
            rows.append({"method": name, "n": s["n"], "abs_rel": s["abs_rel"],
                         "mae_m": s["mae_m"], "rmse_m": s["rmse_m"],
                         "delta_1_25": s["delta_1_25"], "frames": s["frames"]})
    return pd.DataFrame(rows)
 
 
def paired_table(frames, group, label, order=None, min_n=0):
    keys = order or sorted({k for f in frames
                            for k in (_frame_get(f, "dense_depth", "vs_base", group) or {})})
    rows = []
    for k in keys:
        p = pool_paired([_frame_get(f, "dense_depth", "vs_base", group, k) for f in frames])
        if p and p["n"] >= min_n:
            rows.append({label: k, **p})
    df = pd.DataFrame(rows)
    if group == "by_class" and len(df):
        df = df.sort_values("n", ascending=False).reset_index(drop=True)
    return df
 
 
def segment_frame(frames):
    rows = [{"scene": f["scene"], "keyframe": f["idx"], **r}
            for f in frames for r in (f["segments"] or [])]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.dropna(subset=["factor", "lidar_factor"])
    df["factor_err"] = df["factor"] / df["lidar_factor"] - 1
    return df
 
 
def segment_summary(seg, by):
    if seg.empty:
        return pd.DataFrame()
    has_mae = {"base_mae_m", "new_mae_m"} <= set(seg.columns)
    rows = []
    for key, g in seg.groupby(by):
        w = g["n_lidar"].astype(float)
        row = {by: key, "segments": len(g), "lidar_points": int(w.sum()),
               "median_factor_err_pct": 100 * float(np.median(g["factor_err"])),
               "median_abs_factor_err_pct": 100 * float(np.median(np.abs(g["factor_err"]))),
               "base_abs_rel": float(np.average(g["base_abs_rel"], weights=w)),
               "new_abs_rel": float(np.average(g["new_abs_rel"], weights=w))}
        if has_mae and g[["base_mae_m", "new_mae_m"]].notna().all().all():
            row["base_mae_m"] = float(np.average(g["base_mae_m"], weights=w))
            row["new_mae_m"] = float(np.average(g["new_mae_m"], weights=w))
        row["share_improved"] = float((g["change"] < 0).mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("lidar_points", ascending=False).reset_index(drop=True)
 
 
def saturation_table(root, camera, scenes):
    tot, val = Counter(), Counter()
    for p in list(root.glob(f"*_{camera}_aggregate.json")) + list(root.glob(f"*/*_{camera}_aggregate.json")):
        if scenes and not any(p.name.startswith(s + "_") for s in scenes):
            continue
        for b, s in (_load(p).get("saturation") or {}).items():
            t, fr = s.get("lidar_points") or 0, s.get("excluded_frac")
            if t and fr is not None:
                tot[b] += t
                val[b] += t * (1 - fr)
    return pd.DataFrame([{"true_depth": b, "lidar_points": int(tot[b]),
                          "excluded_pct": 100 * (1 - val[b] / tot[b])} for b in BINS if tot[b]])
 
 
# --------------------------------------------------------------------------- #
# Singh et al. protocol (per-frame metrics, mean over frames)
# --------------------------------------------------------------------------- #
def _range_sort(key):
    return float(key[2:-1])                          # "0-50m" -> 50.0
 
 
def nesl_items(frames):
    """(frame, {map: {range: entry}}) for keyframes that carry nesl-protocol metrics."""
    items = []
    for f in frames:
        maps = _frame_get(f, "dense_depth", "nesl_eval", "maps")
        if maps:
            items.append((f, maps))
    return items
 
 
def _nesl_ranges(items):
    return sorted({k for _, maps in items for per in maps.values() for k in per}, key=_range_sort)
 
 
def _nesl_entries(items, name, key):
    return [maps[name][key] for _, maps in items
            if key in maps.get(name, {}) and "mae_mm" in maps[name][key]]
 
 
def nesl_table(frames):
    """Mean over frames of the per-frame metrics, per range and map (the scorer's
    summary), with the change relative to the monocular map."""
    items = nesl_items(frames)
    rows = []
    for key in _nesl_ranges(items):
        mono = None
        for name, label in NESL_MAPS.items():
            ents = _nesl_entries(items, name, key)
            if not ents:
                continue
            row = {"range": key, "method": label, "frames": len(ents)}
            for m in NESL_METRICS:
                row[m] = float(np.mean([e[m] for e in ents]))
            row["mae_m"], row["rmse_m"] = row["mae_mm"] / 1000.0, row["rmse_mm"] / 1000.0
            if name == "mono":
                mono = row
            for m in NESL_METRICS:
                row[f"{m}_vs_mono_pct"] = (None if name == "mono" or mono is None
                                           else _change_pct(row[m], mono[m]))
            rows.append(row)
    return pd.DataFrame(rows)
 
 
def nesl_by_scene(frames):
    groups = {}
    for f, _ in nesl_items(frames):
        groups.setdefault(f["scene"], []).append(f)
    if len(groups) < 2:
        return pd.DataFrame()
    tables = []
    for scene, fs in groups.items():
        t = nesl_table(fs)
        if len(t):
            t.insert(0, "scene", scene)
            tables.append(t)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
 
 
def nesl_frame_table(frames):
    """One row per keyframe, like the scorer's per_frame_metrics.csv (wide)."""
    rows = []
    for f, maps in nesl_items(frames):
        row = {"scene": f["scene"], "keyframe": f["idx"]}
        for name, per in maps.items():
            for key, e in per.items():
                tag = key[2:]                                # "50m"
                row.setdefault(f"n_gt_{tag}", e.get("n_gt"))
                row[f"n_px_{name}_{tag}"] = e.get("n_pixels")
                for m in NESL_METRICS:
                    row[f"{m}_{name}_{tag}"] = e.get(m)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["scene", "keyframe"]).reset_index(drop=True)
 
 
def nesl_bootstrap(frames, unit="frame", n_boot=5000, seed=0, base="mono", new="dense"):
    """Change (new - base) of the mean per-frame metric, resampling frames or scenes.
    Only frames where both maps have the metric are used."""
    items = nesl_items(frames)
    rng = np.random.default_rng(seed)
    rows = []
    for key in _nesl_ranges(items):
        for m, title in NESL_METRICS.items():
            acc = {}
            for f, maps in items:
                eb, en = maps.get(base, {}).get(key), maps.get(new, {}).get(key)
                if not eb or not en or m not in eb or m not in en:
                    continue
                if not (np.isfinite(eb[m]) and np.isfinite(en[m])):
                    continue
                a = acc.setdefault(f["scene"] if unit == "scene" else (f["scene"], f["idx"]),
                                   [0, 0.0, 0.0])
                a[0] += 1
                a[1] += eb[m]
                a[2] += en[m]
            if len(acc) < 2:
                continue
            n, sb, sn = np.array(list(acc.values())).T
            pick = rng.integers(0, len(n), (n_boot, len(n)))
            d = (sn[pick].sum(1) - sb[pick].sum(1)) / n[pick].sum(1)
            r = 100 * (sn[pick].sum(1) - sb[pick].sum(1)) / sb[pick].sum(1)
            rows.append({"comparison": f"{new} vs {base}", "range": key, "metric": title,
                         "unit": unit, "units": len(n), "frames": int(n.sum()),
                         "base": sb.sum() / n.sum(), "new": sn.sum() / n.sum(),
                         "delta": (sn.sum() - sb.sum()) / n.sum(),
                         "ci95_low": np.percentile(d, 2.5), "ci95_high": np.percentile(d, 97.5),
                         "change_pct": 100 * (sn.sum() - sb.sum()) / sb.sum(),
                         "change_pct_ci95_low": np.percentile(r, 2.5),
                         "change_pct_ci95_high": np.percentile(r, 97.5),
                         "share_not_better": float(np.mean(d >= 0))})
    return pd.DataFrame(rows)
 
 
def nesl_class_table(frames, min_total_px=200, min_frame_px=10, base="mono", new="dense"):
    """Monocular vs radar dense depth per segment class and range, in the layout of the
    original by-class table. Frame mean of the per-frame class metrics (nesl protocol);
    a class counts in a frame only with >= min_frame_px valid pixels in both maps and
    must have >= min_total_px pixels in total."""
    pairs = {}
    for f in frames:
        bc = _frame_get(f, "dense_depth", "nesl_eval", "by_class")
        if not bc or base not in bc or new not in bc:
            continue
        for lab, per in bc[new].items():
            for key, en in per.items():
                eb = bc[base].get(lab, {}).get(key)
                if not eb or "mae_mm" not in en or "mae_mm" not in eb:
                    continue
                if min(en["n_pixels"], eb["n_pixels"]) < min_frame_px:
                    continue
                pairs.setdefault((key, lab), []).append((eb, en))
    rows = []
    for (key, lab), ps in pairs.items():
        n = int(sum(en["n_pixels"] for _, en in ps))
        if n < min_total_px:
            continue
        row = {"range": key, "class": lab, "n": n, "frames": len(ps)}
        for m in NESL_METRICS:
            b = float(np.mean([eb[m] for eb, _ in ps]))
            w = float(np.mean([en[m] for _, en in ps]))
            row[f"{base}_{m}"], row[f"{new}_{m}"], row[f"{m}_change_pct"] = b, w, _change_pct(w, b)
        row["frames_improved_pct"] = 100 * float(np.mean([en["mae_mm"] < eb["mae_mm"]
                                                          for eb, en in ps]))
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["_k"] = df["range"].map(_range_sort)
        df = df.sort_values(["_k", "n"], ascending=[True, False]).drop(columns="_k")
        df = df.reset_index(drop=True)
    return df
 
 
def fig_nesl_class(df, metric="mae_mm"):
    if df.empty:
        return None
    ranges = list(dict.fromkeys(df["range"]))
    rows = int(df.groupby("range").size().max())
    fig, axes = plt.subplots(1, len(ranges), figsize=(6.5 * len(ranges), max(3.5, 0.34 * rows + 1.6)),
                             squeeze=False)
    for ax, r in zip(axes[0], ranges):
        d = df[df["range"] == r].sort_values(f"{metric}_change_pct")
        ch = _f(d[f"{metric}_change_pct"])
        ax.barh(d["class"], ch, color=["tab:blue" if c < 0 else "tab:red" for c in ch])
        for y, row in enumerate(d.itertuples()):
            c = getattr(row, f"{metric}_change_pct")
            ax.text(c, y, f" {getattr(row, 'mono_' + metric):.0f}->{getattr(row, 'dense_' + metric):.0f}"
                           f" (n={row.n})", va="center", ha="left" if c >= 0 else "right", fontsize=7)
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel(f"{NESL_METRICS[metric]} change vs monocular (%)")
        ax.set_title(f"Per class, {r}")
    return fig
 
 
def fig_nesl(df):
    if df.empty:
        return None
    ranges = list(dict.fromkeys(df["range"]))
    labels = list(dict.fromkeys(df["method"]))
    color = {NESL_MAPS[k]: c for k, c in NESL_COLORS.items()}
    fig, axes = plt.subplots(1, len(NESL_METRICS), figsize=(4.6 * len(NESL_METRICS), 4.4),
                             squeeze=False)
    x, w = np.arange(len(ranges)), 0.8 / len(labels)
    for ax, (m, title) in zip(axes[0], NESL_METRICS.items()):
        for i, lab in enumerate(labels):
            vals = []
            for r in ranges:
                s = df[(df["range"] == r) & (df["method"] == lab)]
                vals.append(float(s[m].iloc[0]) if len(s) else np.nan)
            ax.bar(x + (i - (len(labels) - 1) / 2) * w, vals, w, label=lab, color=color.get(lab))
        ax.set_xticks(x)
        ax.set_xticklabels(ranges)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    return fig
 
 
# --------------------------------------------------------------------------- #
# inspect_ui.py input
# --------------------------------------------------------------------------- #
def inspector_table(frames):
    """One row per keyframe for inspect_ui.py. `stem` is the camera image's file
    name without extension (how the UI finds the frame), not the results stem."""
    rows, skipped = [], 0
    for f in frames:
        image = _frame_get(f, "image_file")
        if not image:
            skipped += 1
            continue
        rows.append({"frame_idx": f["idx"], "stem": Path(image.replace("\\", "/")).stem,
                     "scene": f["scene"], "keyframe": f["idx"]})
    if skipped:
        print(f"  {skipped} keyframe(s) without image_file left out of per_frame_metrics.csv")
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for extra in (nesl_frame_table(frames), frame_table(frames)):
        if len(extra):
            df = df.merge(extra, on=["scene", "keyframe"], how="left")
    return df.sort_values(["scene", "keyframe"]).reset_index(drop=True)
 
 
# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
def to_markdown(df, nd=3):
    def fmt(x):
        if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
            return "-"
        if isinstance(x, (float, np.floating)):
            return f"{x:.{nd}f}"
        return str(x)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)
 
 
class Report:
    def __init__(self, out, formats):
        self.out, self.formats = out, formats
        self.md = ["# nuScenes results summary", ""]
 
    def text(self, s):
        self.md += [s, ""]
 
    def table(self, name, df, title, nd=3):
        if df is None or len(df) == 0:
            return
        if "csv" in self.formats:
            df.to_csv(self.out / f"{name}.csv", index=False)
        if "md" in self.formats:
            (self.out / f"{name}.md").write_text(to_markdown(df, nd) + "\n")
        if "tex" in self.formats:
            try:
                df.to_latex(self.out / f"{name}.tex", index=False, na_rep="-",
                            float_format=lambda x: f"{x:.{nd}f}")
            except Exception as e:                       # pandas >= 2 needs jinja2
                print(f"  LaTeX for {name} skipped: {e}")
        self.md += [f"## {title}", "", to_markdown(df, nd), ""]
 
    def figure(self, fig, name, title):
        if fig is None:
            return
        fig.savefig(self.out / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        self.md += [f"## {title}", "", f"![{title}]({name}.png)", ""]
        print(f"  saved {name}.png")
 
    def write(self):
        (self.out / "report.md").write_text("\n".join(self.md))
        print("  saved report.md")
 
 
# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _f(s):
    return pd.to_numeric(s, errors="coerce").astype(float)
 
 
def _has(df, col):
    return col in df and _f(df[col]).notna().any()
 
 
def fig_methods_by_scene(scenes):
    rows = [(p, n) for p, n in (("abs_rel", "AbsRel"), ("mae", "MAE (m)"))
            if any(_has(scenes, f"{p}_{k}") for k in METHODS)]
    if scenes.empty or not rows:
        return None
    fig, axes = plt.subplots(len(rows), 1, figsize=(max(8, 0.9 * len(scenes) + 3), 4.2 * len(rows)),
                             squeeze=False)
    x = np.arange(len(scenes))
    for ax, (prefix, name) in zip(axes[:, 0], rows):
        cols = [k for k in METHODS if _has(scenes, f"{prefix}_{k}")]
        w = 0.8 / len(cols)
        for i, k in enumerate(cols):
            ax.bar(x + (i - (len(cols) - 1) / 2) * w, _f(scenes[f"{prefix}_{k}"]), w,
                   label=METHODS[k], color=COLORS[k])
        ax.set_xticks(x)
        ax.set_xticklabels(scenes["scene"], rotation=45, ha="right")
        ax.set_ylabel(f"{name} vs LiDAR")
        ax.set_title(f"Dense depth {name} by scene")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    return fig
 
 
def fig_frames(df):
    if df.empty or not _has(df, "abs_rel_radar_segment"):
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5))
    scenes = sorted(df["scene"].unique())
    cmap = matplotlib.colormaps["tab20"]
    for i, s in enumerate(scenes):
        d = df[df["scene"] == s]
        c = cmap(i % 20)
        a1.scatter(_f(d["abs_rel_metric_unscaled"]), _f(d["abs_rel_radar_segment"]), s=22,
                   color=c, label=s, edgecolors="k", lw=0.3)
        a2.scatter(_f(d["own_pixel_share"]), _f(d["change_pct"]), s=22, color=c,
                   edgecolors="k", lw=0.3)
    lim = np.nanmax(_f(df[["abs_rel_metric_unscaled", "abs_rel_radar_segment"]].stack())) * 1.05
    a1.plot([0, lim], [0, lim], "k--", lw=1)
    a1.set_xlim(0, lim)
    a1.set_ylim(0, lim)
    a1.set_aspect("equal")
    a1.set_xlabel("base Depth Anything AbsRel")
    a1.set_ylabel("radar per-segment AbsRel")
    a1.set_title("Per keyframe (below the diagonal: improved)")
    if len(scenes) <= 20:
        a1.legend(fontsize=7, ncol=2)
    a2.axhline(0, color="k", lw=1)
    a2.set_xlabel("share of valid pixels with own radar factor")
    a2.set_ylabel("AbsRel change vs base (%)")
    a2.set_title("Improvement against radar coverage")
    a2.grid(alpha=0.3)
    return fig
 
 
def _paired_bars(ax, df, key, metric):
    """Base vs new bars of metric (abs_rel or mae_m) with the relative change."""
    b, n = _f(df[f"base_{metric}"]), _f(df[f"new_{metric}"])
    x = np.arange(len(df))
    ax.bar(x - 0.2, b, 0.4, color="0.6", label="base Depth Anything")
    ax.bar(x + 0.2, n, 0.4, color="tab:blue", label="radar per-segment")
    for xi, bv, nv, cnt in zip(x, b, n, df["n"]):
        if np.isfinite(bv) and np.isfinite(nv) and bv:
            ax.text(xi, max(bv, nv) * 1.02, f"{100 * (nv - bv) / bv:+.0f}%\nn={cnt}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(df[key], rotation=0 if len(df) <= 6 else 45,
                       ha="center" if len(df) <= 6 else "right")
    ax.set_ylabel(f"{METRIC_NAMES[metric]} vs LiDAR")
    top = np.nanmax(np.r_[b, n])
    ax.set_ylim(0, top * 1.3 if np.isfinite(top) and top > 0 else 1)
    ax.legend(fontsize=8)
 
 
def fig_depth_bins(bins, source):
    if bins.empty:
        return None
    metrics = [m for m in ("abs_rel", "mae_m") if _has(bins, f"base_{m}")]
    panels = [(bins, "true_depth", "by LiDAR depth")]
    if len(source):
        panels.append((source, "source", "by factor source"))
    fig, axes = plt.subplots(len(metrics), len(panels),
                             figsize=(6.5 * len(panels), 4.3 * len(metrics)), squeeze=False)
    for r, metric in enumerate(metrics):
        for c, (df, key, title) in enumerate(panels):
            _paired_bars(axes[r, c], df, key, metric)
            axes[r, c].set_title(f"{METRIC_NAMES[metric]} {title}")
    return fig
 
 
def fig_class_change(classes):
    if classes.empty:
        return None
    d = classes.sort_values("change_pct")
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(d) + 1.5))
    col = ["tab:blue" if c < 0 else "tab:red" for c in d["change_pct"]]
    ax.barh(d["class"], d["change_pct"], color=col)
    for y, r in enumerate(d.itertuples()):
        mae = "" if r.base_mae_m is None or not np.isfinite(r.base_mae_m) \
            else f", MAE {r.base_mae_m:.2f}->{r.new_mae_m:.2f} m"
        ax.text(r.change_pct, y, f" {r.base_abs_rel:.3f}->{r.new_abs_rel:.3f}{mae} (n={r.n})",
                va="center", ha="left" if r.change_pct >= 0 else "right", fontsize=7)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("AbsRel change vs base (%)")
    ax.set_title("AbsRel change by segment class")
    return fig
 
 
def fig_segment_factors(seg):
    if seg.empty:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5))
    for src, mk, c in (("radar", "o", "tab:blue"), ("fallback", "s", "0.5")):
        d = seg[seg["factor_source"] == src]
        if len(d):
            a1.scatter(d["lidar_factor"], d["factor"], s=np.clip(d["n_lidar"] / 10, 5, 80),
                       marker=mk, color=c, alpha=0.6, edgecolors="k", lw=0.3,
                       label=f"{src} ({len(d)} segments)")
            a2.hist(100 * d["factor_err"].clip(-0.5, 0.5), bins=40, alpha=0.6, color=c, label=src)
    lo, hi = 0.4, 1.6
    xx = np.linspace(lo, hi, 2)
    a1.plot(xx, xx, "k--", lw=1)
    a1.fill_between(xx, 0.9 * xx, 1.1 * xx, color="k", alpha=0.08, label="+/-10%")
    a1.set_xlim(lo, hi)
    a1.set_ylim(lo, hi)
    a1.set_aspect("equal")
    a1.set_xlabel("LiDAR factor (median LiDAR / base depth)")
    a1.set_ylabel("applied factor")
    a1.set_title("Segment factor vs LiDAR factor (size: LiDAR points)")
    a1.legend(fontsize=8)
    a2.axvline(0, color="k", lw=1)
    a2.set_xlabel("factor error (%), clipped to +/-50%")
    a2.set_ylabel("segments")
    a2.set_title("Distribution of segment factor errors")
    a2.legend(fontsize=8)
    return fig
 
 
def fig_global_factor(df):
    if df.empty or not _has(df, "lidar_scale"):
        return None
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(_f(df["lidar_scale"]), _f(df["global_factor"]), s=20, color="tab:orange",
               edgecolors="k", lw=0.3, label="global radar factor")
    if "fallback_factor" in df:
        ax.scatter(_f(df["lidar_scale"]), _f(df["fallback_factor"]), s=20, marker="s",
                   color="0.5", edgecolors="k", lw=0.3, label="fallback factor")
    cols = [c for c in ("lidar_scale", "global_factor", "fallback_factor") if c in df]
    v = _f(pd.concat([df[c] for c in cols])).dropna()
    lo, hi = v.min() - 0.05, v.max() + 0.05
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("LiDAR scale (median LiDAR / base depth)")
    ax.set_ylabel("radar-derived factor")
    ax.set_title("Per keyframe: radar factors vs LiDAR scale")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return fig
 
 
def fig_association(assoc):
    if assoc.empty:
        return None
    keys = [k for k in ("recall", "precision", "false_object_rate", "recall_thing",
                        "recall_stuff", "label_accuracy") if _has(assoc, k)]
    x, w = np.arange(len(assoc)), 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(assoc) + 2), 4.5))
    for i, k in enumerate(keys):
        ax.bar(x + (i - (len(keys) - 1) / 2) * w, _f(assoc[k]), w, label=k)
    ax.set_xticks(x)
    ax.set_xticklabels(assoc["method"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("rate")
    ax.set_title("Association vs ground truth (pooled counts)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return fig
 
 
# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="results/nuscenes")
    p.add_argument("--camera", default="CAM_FRONT")
    p.add_argument("--scenes", nargs="*", help="restrict to these scene names")
    p.add_argument("--out", help="output folder (default: {results-dir}/report)")
    p.add_argument("--formats", nargs="+", default=["csv", "md"], choices=("csv", "md", "tex"))
    p.add_argument("--min-class-n", type=int, default=200,
                   help="minimum LiDAR points for a class row (default: %(default)s)")
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--nesl-class-min-px", type=int, default=10,
                   help="a class counts in a frame (Singh et al. protocol) only with at least "
                        "this many valid pixels (default: %(default)s)")
    a = p.parse_args()
 
    root = Path(a.results_dir)
    out = Path(a.out) if a.out else root / "report"
    out.mkdir(parents=True, exist_ok=True)
    frames = load_frames(root, a.camera, a.scenes)
    if not frames:
        raise SystemExit(f"no *_{a.camera}_meta.json or summary files found under {root}")
    n_scenes = len({f["scene"] for f in frames})
    print(f"Loaded {len(frames)} keyframes from {n_scenes} scene(s); writing to {out}")
 
    rep = Report(out, a.formats)
    rep.text(f"{len(frames)} keyframes, {n_scenes} scene(s), camera {a.camera}. "
             "Means (AbsRel, MAE, delta, win/loss) are pooled exactly over LiDAR points; "
             "bias is per keyframe only. MAE is empty where any frame predates it.")
 
    frames_df = frame_table(frames)
    scenes_df = scene_table(frames)
    methods_df = methods_table(frames)
    bins_df = paired_table(frames, "by_true_depth", "true_depth", order=BINS)
    source_df = paired_table(frames, "by_source", "source", order=["own_radar", "fallback"])
    class_df = paired_table(frames, "by_class", "class", min_n=a.min_class_n)
    assoc_df = pd.DataFrame(summarise_counts(sum_counts(frames)))
    seg = segment_frame(frames)
    seg_src_df = segment_summary(seg, "factor_source")
    seg_lab_df = segment_summary(seg, "label")
    sat_df = saturation_table(root, a.camera, a.scenes)
    boot_df = pd.DataFrame([b for metric in ("abs_rel", "mae_m") for unit in ("frame", "scene")
                            if (b := bootstrap(frames, unit, metric, a.n_boot))])
 
    nesl_df = nesl_table(frames)
    nesl_class_df = nesl_class_table(frames, a.min_class_n, a.nesl_class_min_px)
    if len(nesl_df):
        nesl_boot_df = pd.concat(
            [nesl_bootstrap(frames, unit, a.n_boot) for unit in ("frame", "scene")],
            ignore_index=True)
        rep.text(NESL_NOTE)
        rep.table("nesl_methods", nesl_df,
                  "Singh et al. protocol: mean of per-frame metrics, by range", nd=3)
        rep.table("nesl_bootstrap", nesl_boot_df,
                  "Singh et al. protocol: radar dense vs monocular, bootstrap intervals", nd=3)
        rep.table("nesl_by_scene", nesl_by_scene(frames),
                  "Singh et al. protocol: by scene", nd=3)
        rep.table("nesl_by_class", nesl_class_df,
                  f"Singh et al. protocol: monocular vs radar dense by class "
                  f"(n >= {a.min_class_n} pixels; frames with >= {a.nesl_class_min_px} pixels)", nd=3)
        rep.table("nesl_frames", nesl_frame_table(frames),
                  "Singh et al. protocol: per keyframe", nd=3)
 
    rep.table("methods", methods_df, "Dense depth vs LiDAR, all keyframes")
    rep.table("bootstrap", boot_df, "Change vs base (AbsRel and MAE): bootstrap intervals", nd=4)
    rep.table("scenes", scenes_df, "Per scene")
    rep.table("vs_base_by_depth", bins_df, "Radar per-segment vs base, by LiDAR depth")
    rep.table("vs_base_by_source", source_df, "Radar per-segment vs base, by factor source")
    rep.table("vs_base_by_class", class_df, f"Radar per-segment vs base, by class (n >= {a.min_class_n})")
    rep.table("segments", seg_src_df, "Segment factors vs LiDAR factors, by source")
    rep.table("segments_by_label", seg_lab_df, "Segment factors vs LiDAR factors, by class")
    rep.table("association", assoc_df, "Association vs ground truth (pooled counts)")
    rep.table("saturation", sat_df, "LiDAR points excluded (base depth saturated or invalid)", nd=1)
    rep.table("frames", frames_df, "Per keyframe")
 
    rep.figure(fig_nesl(nesl_df), "fig_nesl", "Singh et al. protocol by range")
    rep.figure(fig_nesl_class(nesl_class_df), "fig_nesl_class", "Singh et al. protocol by class")
    rep.figure(fig_methods_by_scene(scenes_df), "fig_methods_by_scene", "AbsRel and MAE by scene")
    rep.figure(fig_frames(frames_df), "fig_frames", "Per-keyframe comparison")
    rep.figure(fig_depth_bins(bins_df, source_df), "fig_depth_bins",
               "AbsRel and MAE by depth and source")
    rep.figure(fig_class_change(class_df), "fig_class_change", "AbsRel change by class")
    rep.figure(fig_segment_factors(seg), "fig_segment_factors", "Segment factors vs LiDAR")
    rep.figure(fig_global_factor(frames_df), "fig_global_factor", "Radar factors vs LiDAR scale")
    rep.figure(fig_association(assoc_df), "fig_association", "Association")
    rep.write()
 
    # Always CSV, whatever --formats says: this is what inspect_ui.py loads
    ui_df = inspector_table(frames)
    if len(ui_df):
        ui_path = out / "per_frame_metrics.csv"
        ui_df.to_csv(ui_path, index=False)
        print(f"  saved {ui_path} (load with inspect_ui.py --csv)")
 
    # Console summary
    if len(methods_df):
        print("\n" + to_markdown(methods_df))
    if len(bins_df):
        cols = ["true_depth", "n", "base_abs_rel", "new_abs_rel", "change_pct",
                "base_mae_m", "new_mae_m", "mae_change_pct", "win_rate", "loss_rate"]
        print("\n" + to_markdown(bins_df[[c for c in cols if c in bins_df]]))
    if len(nesl_df):
        cols = ["range", "method", "frames", "mae_mm", "rmse_mm", "imae_inv_km", "irmse_inv_km"]
        print("\nSingh et al. protocol (mean of per-frame metrics):\n"
              + to_markdown(nesl_df[cols], 2))
    for b in boot_df.to_dict("records"):
        unit = "m" if b["metric"] == "mae_m" else ""
        print(f"\n{METRIC_NAMES[b['metric']]} change ({b['units']} {b['unit']}s): "
              f"{b['base']:.3f}{unit} -> {b['new']:.3f}{unit}, {b['delta']:+.4f} "
              f"[{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}], {b['change_pct']:+.1f}% "
              f"[{b['change_pct_ci95_low']:+.1f}%, {b['change_pct_ci95_high']:+.1f}%]")
 
 
if __name__ == "__main__":
    main()
 