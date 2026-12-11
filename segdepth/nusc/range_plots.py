"""
range_plots.py
--------------
Metric depth against sensor depth for LiDAR points and associated radar points.

Both sensors are expressed as camera depth (distance along the optical axis), so
both are directly comparable with Depth Anything V2 metric depth:
  LiDAR  projected point depth (nuScenes devkit)
  radar  measured range converted to camera depth along the ray of the matched
         surface pixel: the depth at which that pixel's slant range from the
         radar equals the measured range (s_pair * D)

Panels:
  left   metric depth vs sensor depth: LiDAR density, radar points (filled:
         object classes, hollow: stuff; coloured by evaluation status when
         available) and bin medians
  right  sensor depth / metric depth vs sensor depth (bin medians); this is the
         factor a correction must apply

Function: render_depth_vs_range
"""

import numpy as np

STATUS_STYLE = {"correct": ("tab:green", "radar, correct"),
                "incorrect": ("tab:red", "radar, incorrect"),
                "unverified": ("tab:blue", "radar, unverified")}


def _bin_medians(x, y, edges, min_n):
    xc, ym = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (x >= lo) & (x < hi) & np.isfinite(y)
        if b.sum() >= min_n:
            xc.append(float(np.median(x[b])))
            ym.append(float(np.median(y[b])))
    return np.array(xc), np.array(ym)


def render_depth_vs_range(out_path, lidar=None, radar=None, corr=None, title="",
                          max_depth=80.0, bin_m=5.0):
    """lidar: (sensor depth, metric depth) arrays. radar: dict with z (camera depth),
    d (metric depth at the matched pixel), thing (bool) and status (or None).
    corr: optional DepthCorrection drawn as z = g(D)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 6.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax, ax2 = fig.subplots(1, 2)
    edges = np.arange(0.0, max_depth + bin_m, bin_m)

    if lidar is not None and len(lidar[0]):
        z, d = np.asarray(lidar[0], float), np.asarray(lidar[1], float)
        ax.hexbin(z, d, gridsize=80, extent=(0, max_depth, 0, max_depth), bins="log",
                  cmap="Greys", mincnt=1, linewidths=0)
        xc, ym = _bin_medians(z, d, edges, 20)
        ax.plot(xc, ym, color="k", lw=2, label=f"LiDAR median (n={len(z)})")
        xc, rm = _bin_medians(z, z / d, edges, 20)
        ax2.plot(xc, rm, color="k", lw=2, marker="s", ms=4, label="LiDAR")

    if radar is not None and len(radar["z"]):
        z, d, th = (np.asarray(radar[k]) for k in ("z", "d", "thing"))
        z, d, th = z.astype(float), d.astype(float), th.astype(bool)
        st = radar.get("status")
        groups = [g for g in STATUS_STYLE if st is not None and np.any(st == g)] or [None]
        for g in groups:
            sel = np.ones(len(z), bool) if g is None else (st == g)
            col, lab = STATUS_STYLE[g] if g else ("tab:red", "radar (associated)")
            if np.any(sel & th):
                ax.scatter(z[sel & th], d[sel & th], s=24, c=col, edgecolors="k", lw=0.3,
                           zorder=4, label=f"{lab}, object (n={int(np.sum(sel & th))})")
            if np.any(sel & ~th):
                ax.scatter(z[sel & ~th], d[sel & ~th], s=20, facecolors="none", edgecolors=col,
                           lw=1.0, zorder=4, label=f"{lab}, stuff (n={int(np.sum(sel & ~th))})")
        ratio = z / d
        ref = (st == "correct") if st is not None and np.any(st == "correct") else np.ones(len(z), bool)
        ref_lab = "radar correct" if ref.sum() < len(z) else "radar"
        xc, ym = _bin_medians(z[ref], d[ref], edges, 3)
        ax.plot(xc, ym, color="tab:red", lw=2, label=f"{ref_lab} median")
        xc, rm = _bin_medians(z[ref], ratio[ref], edges, 3)
        ax2.plot(xc, rm, color="tab:red", lw=2, marker="o", ms=4, label=ref_lab)
        if ref.sum() < len(z):
            xc, rm = _bin_medians(z, ratio, edges, 3)
            ax2.plot(xc, rm, color="tab:red", lw=1, ls="--", label="radar all associated")

    if corr is not None:
        dd = np.linspace(0.5, max_depth, 300)
        ax.plot(corr.apply(dd), dd, color="tab:purple", lw=1.5, label="fitted correction")
        ax2.plot(corr.apply(dd), corr.factor(dd), color="tab:purple", lw=1.5, label="fitted correction")

    ax.plot([0, max_depth], [0, max_depth], "k--", lw=1, label="metric = sensor")
    ax.set_xlim(0, max_depth)
    ax.set_ylim(0, max_depth)
    ax.set_aspect("equal")
    ax.set_xlabel("sensor camera depth (m): LiDAR, or radar range along the matched ray")
    ax.set_ylabel("Depth Anything V2 metric depth (m)")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Metric depth against sensor depth")

    ax2.axhline(1.0, color="k", ls="--", lw=1)
    ax2.set_xlim(0, max_depth)
    ax2.set_ylim(0.3, 1.8)
    ax2.set_xlabel("sensor camera depth (m)")
    ax2.set_ylabel("sensor depth / metric depth (bin median)")
    ax2.legend(fontsize=8)
    ax2.set_title("Correction factor the metric depth needs")

    if title:
        fig.suptitle(title)
    fig.savefig(out_path, dpi=120)
    print(f"Saved: {out_path}")
