"""
radar_association.py
--------------------
Radar-to-segment association as an m-to-n assignment problem on a cost matrix,
using Depth Anything V2 metric depth with an optimised global scale factor.

Problem
  m radar points (rows), n candidate image segments (columns). Each radar point
  is assigned to one segment or left unassigned. A segment may receive any
  number of points (mode="many_to_one", default) or at most one
  (mode="one_to_one", Hungarian algorithm, requires SciPy).

Cost of assigning radar point i to segment j
      C_ij(s) = exp( |Z_i - s * D_ij| / tau_i ),   tau_i = tau_abs + tau_rel * Z_i
  Z_i   camera-frame depth of radar point i (zero elevation, Doppler-corrected)
  D_ij  median metric depth of segment j's eroded pixels inside point i's
        search window (the "segment point" the radar point is compared with)
  s     global scale factor applied to the metric depth (optimised)
  With tau_abs = 1 m and tau_rel = 0 the cost is exactly exp(|Z_i - s D_ij|).
  C_ij = inf if segment j has no valid pixels in the window.
  Unassigned cost: exp(null_gate), which caps each point's contribution.

Search window of a radar point
  Columns: zero-elevation projection u0 +/- window_half_px.
  Rows:    projections at elevation -beam and +beam (radar has no elevation).

Optimisation
  For fixed s the optimal assignment is exact (row minimum, or Hungarian).
  Total cost J(s) = sum_i min(min_j C_ij(s), exp(null_gate)).
  1. Global grid search over log-spaced s in [scale_min, scale_max].
  2. Alternation: with the assignment fixed the cost is convex in s, so s is
     found by golden-section search; the assignment is then recomputed. J never
     increases; stops when the assignment no longer changes.
  Costs are handled in log space to avoid overflow.

Contents
  project_radar               Radar points -> image search windows and depths.
  CostMatrixAssociator        Builds D, assigns, optimises s, exports results.
  render_association_figure   Image overlay, J(s) curve, depth agreement plot.
"""

from dataclasses import dataclass

import numpy as np

from ..config import AssocConfig
from ..utils import erode_mask

NONE = -1


# --------------------------------------------------------------------------- #
# Numerical helpers
# --------------------------------------------------------------------------- #
def _logsumexp(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return -np.inf
    mx = float(np.max(x))
    if not np.isfinite(mx):
        return mx
    return mx + float(np.log(np.sum(np.exp(x - mx))))


def _golden(f, lo, hi, tol=1e-7, max_iter=200):
    """Minimise a unimodal (here convex) function on [lo, hi]."""
    g = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(max_iter):
        if b - a < tol:
            break
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def _r(x, nd=2):
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


# --------------------------------------------------------------------------- #
# Radar projection
# --------------------------------------------------------------------------- #
@dataclass
class RadarProjection:
    u0: np.ndarray       # (m,) column of the zero-elevation projection
    v0: np.ndarray       # (m,) row of the zero-elevation projection (-1 if outside)
    v_top: np.ndarray    # (m,) first row of the search window
    v_bot: np.ndarray    # (m,) last row of the search window
    X: np.ndarray        # (m,) camera-frame lateral position at zero elevation (m, right +)
    Z: np.ndarray        # (m,) camera-frame depth at zero elevation (m)
    range_m: np.ndarray  # (m,) Doppler-corrected range (m)
    xy_ego: np.ndarray   # (m, 2) zero-elevation position, ego frame at camera time
    valid: np.ndarray    # (m,) search window lies in the image
    in_image: np.ndarray  # (m,) search window lies in the image (any range)
    in_range: np.ndarray  # (m,) radial range <= max_range and camera depth <= depth_cutoff


def project_radar(pts, cam, cfg):
    """Search windows and camera-frame positions of RadarPoints."""
    m, W, H = len(pts), cam.width, cam.height
    r = np.linalg.norm(pts.xy, axis=1) + pts.v_r * pts.dt          # Doppler correction
    az = np.arctan2(pts.xy[:, 1], pts.xy[:, 0])
    phis = np.deg2rad([0.0, -cfg.beam_half_elev_deg, cfg.beam_half_elev_deg])
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]

    u = np.full((m, 3), np.nan)
    v = np.full((m, 3), np.nan)
    X = np.full((m, 3), np.nan)
    Z = np.full((m, 3), np.nan)
    xy_ego = np.zeros((m, 2))
    for k in np.unique(pts.sweep):
        sel = pts.sweep == k
        Tc, Tg = pts.T_cam[k], pts.T_egocam[k]
        rk, ak = r[sel], az[sel]
        for e, phi in enumerate(phis):
            P = np.stack([rk * np.cos(phi) * np.cos(ak),
                          rk * np.cos(phi) * np.sin(ak),
                          rk * np.sin(phi)], axis=1)                 # radar frame
            Pc = P @ Tc[:3, :3].T + Tc[:3, 3]                        # camera frame
            z = Pc[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u[sel, e] = np.where(z > 0.1, fx * Pc[:, 0] / z + cx, np.nan)
                v[sel, e] = np.where(z > 0.1, fy * Pc[:, 1] / z + cy, np.nan)
            X[sel, e] = Pc[:, 0]
            Z[sel, e] = z
            if e == 0:
                xy_ego[sel] = (P @ Tg[:3, :3].T + Tg[:3, 3])[:, :2]

    Z0, u0f, v0f = Z[:, 0], u[:, 0], v[:, 0]
    v_lo, v_hi = np.fmin.reduce(v, axis=1), np.fmax.reduce(v, axis=1)
    with np.errstate(invalid="ignore"):
        in_image = (np.isfinite(u0f) & np.isfinite(v_lo) & (Z0 > cfg.min_range)
                    & (u0f >= 0) & (u0f < W) & (v_hi >= 0) & (v_lo < H))
        in_range = (r <= cfg.max_range) & (Z0 <= cfg.depth_cutoff)
        valid = in_image & in_range
        v0_in = in_image & np.isfinite(v0f) & (v0f >= 0) & (v0f < H)

    return RadarProjection(
        u0=np.where(in_image, u0f, 0).astype(int),
        v0=np.where(v0_in, v0f, -1).astype(int),
        v_top=np.clip(np.where(in_image, np.floor(v_lo), 0), 0, H - 1).astype(int),
        v_bot=np.clip(np.where(in_image, np.ceil(v_hi), 0), 0, H - 1).astype(int),
        X=X[:, 0], Z=Z0, range_m=r, xy_ego=xy_ego, valid=valid,
        in_image=in_image, in_range=in_range)



# --------------------------------------------------------------------------- #
# Associator
# --------------------------------------------------------------------------- #
class CostMatrixAssociator:
    NONE = NONE

    def __init__(self, pts, cam, seg_map, metric_depth, results, cfg=None, metric_valid=None):
        self.cfg = c = cfg or AssocConfig()
        if c.tau_abs <= 0 and c.tau_rel <= 0:
            raise ValueError("tau_abs or tau_rel must be positive")
        if c.mode not in ("many_to_one", "one_to_one"):
            raise ValueError(f"unknown mode {c.mode!r}")
        if not 0 < c.scale_min < c.scale_max:
            raise ValueError("need 0 < scale_min < scale_max")

        self.pts, self.cam, self.seg_map, self.results = pts, cam, seg_map, results
        depth = np.asarray(metric_depth, dtype=np.float32)
        ok = np.isfinite(depth) & (depth > 0) & (depth < c.depth_cutoff)   # drop saturated pixels
        if metric_valid is not None:
            ok &= metric_valid
        self.depth = np.where(ok, depth, np.nan).astype(np.float32)

        # Candidate segments (columns)
        excluded = {x.lower() for x in c.exclude_classes}
        cand = [r for r in results if r["label"].lower() not in excluded]
        self.ids = np.array([r["segment_id"] for r in cand], dtype=np.int64)
        self.labels = [r["label"].lower() for r in cand]
        self.n = len(self.ids)
        lut = np.full(max(int(seg_map.max()), int(self.ids.max(initial=0))) + 1, NONE)
        lut[self.ids] = np.arange(self.n)
        self.col_map = np.where(seg_map >= 0, lut[np.clip(seg_map, 0, None)], NONE)

        # Segment depth from eroded cores, which removes depth bled across edges
        self.depth_core = np.full(self.depth.shape, np.nan, dtype=np.float32)
        for sid in self.ids:
            mask = seg_map == sid
            core = erode_mask(mask, c.core_erosion_px)
            if core.sum() < c.min_window_pixels:
                core = mask
            self.depth_core[core] = self.depth[core]

        self.proj = project_radar(pts, cam, c)
        self.m = len(pts)
        self.tau = np.maximum(c.tau_abs + c.tau_rel * self.proj.Z, 1e-6)
        self.D, self.V = self._segment_depths()
        self.fitted = False

    # ---------------- segment points ---------------- #
    def _segment_depths(self):
        """D[i, j]: median metric depth of segment j in point i's window (NaN if
        unreachable). V[i, j]: median row of those pixels (for plotting)."""
        c, p = self.cfg, self.proj
        D = np.full((self.m, self.n), np.nan)
        V = np.full((self.m, self.n), np.nan)
        W, w = self.cam.width, c.window_half_px
        for i in np.flatnonzero(p.valid):
            r0, r1 = p.v_top[i], p.v_bot[i] + 1
            c0, c1 = max(0, p.u0[i] - w), min(W, p.u0[i] + w + 1)
            cols = self.col_map[r0:r1, c0:c1].ravel()
            d = self.depth_core[r0:r1, c0:c1].ravel()
            rows = np.repeat(np.arange(r0, r1), c1 - c0)
            ok = (cols >= 0) & np.isfinite(d)
            if not ok.any():
                continue
            cols, d, rows = cols[ok], d[ok], rows[ok]
            order = np.argsort(cols, kind="stable")
            cols, d, rows = cols[order], d[order], rows[order]
            uniq, start, count = np.unique(cols, return_index=True, return_counts=True)
            for j, s0, k in zip(uniq, start, count):
                if k >= c.min_window_pixels:
                    D[i, j] = np.median(d[s0:s0 + k])
                    V[i, j] = np.median(rows[s0:s0 + k])
        return D, V

    # ---------------- cost matrix and assignment ---------------- #
    def log_costs(self, s):
        """log C_ij(s) = |Z_i - s D_ij| / tau_i; inf where j is unreachable."""
        with np.errstate(invalid="ignore"):
            X = np.abs(self.proj.Z[:, None] - s * self.D) / self.tau[:, None]
        return np.where(np.isfinite(X), X, np.inf)

    def cost_matrix(self, s=None):
        """C_ij(s) (inf where unreachable). Defaults to the fitted scale."""
        s = self.scale if s is None else s
        return np.exp(np.minimum(self.log_costs(s), 700.0))

    def assign(self, s):
        """Exact optimal assignment for a fixed scale. Returns (A, log cost per point)."""
        g = self.cfg.null_gate
        A = np.full(self.m, NONE)
        x = np.full(self.m, g, dtype=float)
        if self.m == 0 or self.n == 0:
            return A, x
        X = self.log_costs(s)
        if self.cfg.mode == "one_to_one":
            return self._hungarian(X, g)
        j = np.argmin(X, axis=1)
        best = X[np.arange(self.m), j]
        take = best < g
        A[take], x[take] = j[take], best[take]
        return A, x

    def _hungarian(self, X, g):
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError as e:
            raise ImportError("mode='one_to_one' requires SciPy (pip install scipy)") from e
        m, n = X.shape
        big = float(m + 1)                                   # larger than any total
        C = np.where(X < g, np.exp(np.minimum(X - g, 0.0)), big)   # cost / exp(g)
        dummy = np.full((m, m), big)
        np.fill_diagonal(dummy, 1.0)                         # private "unassigned" column
        rows, cols = linear_sum_assignment(np.hstack([C, dummy]))
        A = np.full(m, NONE)
        x = np.full(m, g, dtype=float)
        seg = cols < n
        A[rows[seg]] = cols[seg]
        x[rows[seg]] = X[rows[seg], cols[seg]]
        return A, x

    # ---------------- optimisation ---------------- #
    def fit(self, verbose=True):
        c = self.cfg
        if not self.proj.valid.any():
            raise ValueError("no radar points project into the image")
        if self.n == 0:
            raise ValueError("no candidate segments")

        self.A_unscaled, _ = self.assign(c.scale_init)
        self.grid_s = np.geomspace(c.scale_min, c.scale_max, c.scale_grid)
        self.grid_logJ = np.array([_logsumexp(self.assign(s)[1]) for s in self.grid_s])

        it, converged, self.scale_grid_best = 0, True, None
        if c.fit_scale:
            s = float(self.grid_s[np.argmin(self.grid_logJ)])
            self.scale_grid_best = s
            A, x = self.assign(s)
            LJ, converged = _logsumexp(x), False
            for it in range(1, c.max_iter + 1):
                sel = A != NONE
                if not sel.any():
                    converged = True
                    break
                z, d, t = self.proj.Z[sel], self.D[sel, A[sel]], self.tau[sel]
                s_new = _golden(lambda q: _logsumexp(np.abs(z - q * d) / t),
                                c.scale_min, c.scale_max)
                A_new, x_new = self.assign(s_new)
                LJ_new = _logsumexp(x_new)
                if LJ_new > LJ + 1e-9:           # numerical safeguard only
                    break
                same = np.array_equal(A_new, A)
                s, A, x, LJ = s_new, A_new, x_new, LJ_new
                if same:
                    converged = True
                    break
        else:
            s = float(c.scale_init)
            A, x = self.assign(s)
            LJ = _logsumexp(x)

        self.scale, self.A, self.logcost_point, self.log_total = s, A, x, LJ
        self.iterations, self.converged = it, converged
        self.margin = self._margins(s)
        self.fitted = True
        out = self.summary()
        if verbose:
            lo, hi = out["scale_interval_5pct"]
            print(f"  scale s = {out['scale']:.3f} (cost within 5% for s in {lo:.3f}-{hi:.3f}); "
                  f"{out['n_assigned']}/{out['n_in_range']} in-range points assigned "
                  f"({out['n_beyond_range']} beyond {out['depth_cutoff_m']} m excluded) to "
                  f"{out['n_segments_used']} segments; median |residual| "
                  f"{out['median_abs_residual_m']} m; {it} refinement iteration(s)")
            if out["scale_at_bound"]:
                print("  WARNING: scale is at a search bound; widen scale_min / scale_max")
        return out

    def _margins(self, s):
        """Second-best minus best log cost per point (unassigned counts as an option).
        In units of tau: a margin of 1 means the runner-up costs e (~2.7) times more."""
        X = self.log_costs(s)
        opts = np.hstack([X, np.full((self.m, 1), self.cfg.null_gate)])
        two = np.sort(opts, axis=1)[:, :2]
        return two[:, 1] - two[:, 0]

    def naive_assignment(self):
        """Segment under the zero-elevation projection pixel (baseline)."""
        p = self.proj
        A = np.full(self.m, NONE)
        ok = p.valid & (p.v0 >= 0)
        A[ok] = self.col_map[p.v0[ok], p.u0[ok]]
        return A

    # ---------------- outputs ---------------- #
    def summary(self):
        if not self.fitted:
            raise RuntimeError("call fit() first")
        c, p, A, s = self.cfg, self.proj, self.A, self.scale
        sel = A != NONE
        res = p.Z[sel] - s * self.D[sel, A[sel]]
        A0 = self.A_unscaled
        sel0 = A0 != NONE
        res0 = p.Z[sel0] - c.scale_init * self.D[sel0, A0[sel0]]
        near = self.grid_logJ <= self.grid_logJ.min() + np.log(1.05)

        def med(x, nd=3):
            return round(float(np.median(x)), nd) if len(x) else None

        return {
            "method": "cost_matrix",
            "mode": c.mode,
            "cost": "exp(|Z - s*D| / (tau_abs + tau_rel*Z))",
            "tau_abs": c.tau_abs, "tau_rel": c.tau_rel, "null_gate": c.null_gate,
            "scale": round(s, 4),
            "scale_fitted": c.fit_scale,
            "scale_init": c.scale_init,
            "scale_grid_best": None if self.scale_grid_best is None else round(self.scale_grid_best, 4),
            "scale_interval_5pct": [round(float(self.grid_s[near].min()), 4),
                                    round(float(self.grid_s[near].max()), 4)],
            "scale_at_bound": bool(s <= c.scale_min * 1.001 or s >= c.scale_max / 1.001),
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
            "total_cost": round(float(np.exp(self.log_total)), 3),
            "n_points": int(self.m),
            "n_in_image": int(p.in_image.sum()),
            "n_beyond_range": int((p.in_image & ~p.in_range).sum()),
            "n_in_range": int(p.valid.sum()),
            "depth_cutoff_m": round(c.depth_cutoff, 2),
            "radar_max_range_m": c.max_range,
            "n_with_candidates": int((p.valid & np.isfinite(self.D).any(axis=1)).sum()),
            "n_assigned": int(sel.sum()),
            "n_unassigned_in_image": int((p.valid & ~sel).sum()),
            "n_unassigned_no_candidate": int(np.sum(self.unassigned_reason() == "no_candidate")),
            "n_unassigned_rejected": int(np.sum(self.unassigned_reason() == "rejected")),
            "n_candidate_segments": int(self.n),
            "n_segments_used": int(len(np.unique(A[sel]))),
            "median_abs_residual_m": med(np.abs(res)),
            "median_rel_residual": med(np.abs(res) / p.Z[sel]),
            "median_margin": med(self.margin[sel]),
            "unscaled": {"n_assigned": int(sel0.sum()),
                         "median_abs_residual_m": med(np.abs(res0))},
        }

    def point_table(self):
        p, A, s = self.proj, self.A, self.scale
        rows = []
        reason = self.unassigned_reason()
        for i in range(self.m):
            j = A[i]
            row = {"point": i, "channel": str(self.pts.channel[i]),
                   "range_m": _r(p.range_m[i]), "camera_depth_m": _r(p.Z[i]),
                   "in_image": bool(p.in_image[i]), "in_range": bool(p.in_range[i]),
                   "n_candidates": int(np.isfinite(self.D[i]).sum()),
                   "v_r_mps": _r(self.pts.v_r[i]), "rcs_dbsm": _r(self.pts.rcs[i], 1)}
            if j != NONE:
                d = s * self.D[i, j]
                row.update(assignment="segment", segment_id=int(self.ids[j]),
                           label=self.labels[j], segment_depth_m=_r(d),
                           residual_m=_r(p.Z[i] - d),
                           cost=_r(np.exp(self.logcost_point[i]), 3),
                           margin=_r(self.margin[i], 3),
                           pixel_uv=[int(p.u0[i]), int(self.V[i, j])])
            else:
                row.update(assignment=reason[i], segment_id=None, label=None)
            rows.append(row)
        return rows

    def annotate_results(self, moving_thresh=0.5):
        """Per-segment radar statistics (in place). Speed is radial only."""
        col_of = {int(sid): j for j, sid in enumerate(self.ids)}
        for r in self.results:
            if r.get("metric_median_m") is not None:
                r["metric_scaled_m"] = round(r["metric_median_m"] * self.scale, 2)
            j = col_of.get(int(r["segment_id"]))
            idx = np.flatnonzero(self.A == j) if j is not None else np.zeros(0, int)
            r["radar_points"] = int(len(idx))
            if len(idx) == 0:
                r.update(radar_median_m=None, radar_seg_depth_m=None, radar_speed_mps=None,
                         radar_rcs_dbsm=None, radar_moving=None)
                continue
            speed = float(np.median(np.abs(self.pts.v_r[idx])))
            r.update(radar_median_m=round(float(np.median(self.proj.Z[idx])), 2),
                     radar_seg_depth_m=round(float(np.median(self.scale * self.D[idx, j])), 2),
                     radar_speed_mps=round(speed, 2),
                     radar_rcs_dbsm=round(float(np.median(self.pts.rcs[idx])), 1),
                     radar_moving=bool(speed > moving_thresh))

    def unassigned_reason(self):
        """Per point: assigned, outside_image, beyond_range, no_candidate or rejected."""
        p = self.proj
        has_cand = np.isfinite(self.D).any(axis=1)
        out = np.full(self.m, "assigned", dtype=object)
        un = self.A == NONE
        out[un & ~p.in_image] = "outside_image"
        out[un & p.in_image & ~p.in_range] = "beyond_range"
        out[un & p.valid & ~has_cand] = "no_candidate"
        out[un & p.valid & has_cand] = "rejected"
        return out




# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def _segment_colours(A):
    import matplotlib
    cmap = matplotlib.colormaps["tab20"]
    used = [int(j) for j in np.unique(A) if j != NONE]
    return used, {j: cmap(k % 20) for k, j in enumerate(used)}


def render_association_figure(image, assoc, out_path, lidar_scale=None, max_depth=80.0):
    """Top: image with search windows (lines), assigned points (circles at the
    segment's median row) and unassigned points (red crosses). Bottom left:
    log total cost against scale. Bottom right: radar depth against scaled
    segment depth for assigned points."""
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    p, A, s = assoc.proj, assoc.A, assoc.scale
    W, H = assoc.cam.width, assoc.cam.height
    used, colour = _segment_colours(A)

    fig = Figure(figsize=(18, 11), layout="constrained")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 1])

    ax = fig.add_subplot(gs[0, :])
    ax.imshow(image)
    from matplotlib.lines import Line2D
    reason = assoc.unassigned_reason()
    for i in np.flatnonzero(p.valid):
        j = A[i]
        v_mid = 0.5 * (p.v_top[i] + p.v_bot[i])
        if reason[i] == "rejected":
            ax.plot(p.u0[i], v_mid, "x", color="red", ms=5, mew=1.2)
        elif reason[i] == "no_candidate":
            ax.plot(p.u0[i], v_mid, "+", color="orange", ms=5, mew=1.2)
        else:
            ax.plot([p.u0[i]] * 2, [p.v_top[i], p.v_bot[i]], color=colour[j], lw=0.6, alpha=0.5)
            ax.plot(p.u0[i], assoc.V[i, j], "o", mfc="none", mec=colour[j], ms=6, mew=1.5)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="none", mfc="none", mec="w", label="assigned (at segment row)"),
        Line2D([], [], marker="x", ls="none", color="red", label="rejected: residual above gate"),
        Line2D([], [], marker="+", ls="none", color="orange", label="no candidate segment"),
        Line2D([], [], marker="D", ls="none", mfc="none", mec="0.6", label=f"beyond {assoc.cfg.depth_cutoff:.0f} m (excluded)"),
    ], loc="lower right", fontsize=8, framealpha=0.6)

    for j in used:
        idx = np.flatnonzero(A == j)
        ax.text(np.median(p.u0[idx]), np.median(assoc.V[idx, j]) - 12,
                f"{assoc.labels[j]} ({assoc.ids[j]}): {len(idx)}", fontsize=7, color="white",
                ha="center", clip_on=True,
                bbox=dict(facecolor=colour[j], alpha=0.7, lw=0, pad=1.5))
    far = reason == "beyond_range"
    ax.plot(p.u0[far], 0.5 * (p.v_top[far] + p.v_bot[far]), "D", ls="none",
            mfc="none", mec="0.6", ms=4, mew=1)

    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    sm = assoc.summary()
    ax.set_title(f"Cost-matrix association: {sm['n_assigned']} assigned, "
                 f"{sm['n_unassigned_in_image']} unassigned, scale s = {s:.3f}")

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(assoc.grid_s, assoc.grid_logJ, color="k", lw=1)
    ax.axvline(s, color="tab:red", label=f"fitted s = {s:.3f}")
    ax.axvline(assoc.cfg.scale_init, color="grey", ls=":", label="unscaled")
    if lidar_scale is not None:
        ax.axvline(lidar_scale, color="tab:green", ls="--", label=f"LiDAR s = {lidar_scale:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("scale factor s")
    ax.set_ylabel("log total cost  log J(s)")
    ax.legend(fontsize=8)
    ax.set_title("Total assignment cost against scale")

    ax = fig.add_subplot(gs[1, 1])
    sel = np.flatnonzero(A != NONE)
    if len(sel):
        d = assoc.D[sel, A[sel]]
        ax.scatter(p.Z[sel], d, s=10, color="lightgrey", label="unscaled D")
        ax.scatter(p.Z[sel], s * d, s=14, c=[colour[j] for j in A[sel]], edgecolors="k",
                   linewidths=0.3, label="s * D")
    ax.plot([0, max_depth], [0, max_depth], "k--", lw=1)
    ax.set_xlim(0, max_depth)
    ax.set_ylim(0, max_depth)
    ax.set_aspect("equal")
    ax.set_xlabel("radar camera depth Z (m)")
    ax.set_ylabel("segment metric depth (m)")
    ax.legend(fontsize=8)
    ax.set_title("Depth agreement of assigned points")

    fig.savefig(out_path, dpi=120)
    print(f"Saved: {out_path}")

def render_bev(assoc, out_path, lidar_uvz=None, boxes=None, max_range=60.0,
               max_seg_pixels=3000, seed=0):
    """Top-down view in the camera frame (X right, Z forward).

    Layers:
      grey dots        LiDAR (if given): reference geometry
      dashed polygons  annotation box footprints (if given)
      coloured haze    pixels of each used segment, back-projected with the
                       scaled metric depth s * d (the segment's BEV footprint)
      filled circle    radar point (zero elevation)
      hollow square    its segment point s * D_ij, on the same image column
      line             residual Z - s*D (lies along the camera ray)
      red x / orange + unassigned: rejected by the gate / no candidate
      small grey dots  radar points outside the image
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Polygon

    p, A, s, cam = assoc.proj, assoc.A, assoc.scale, assoc.cam
    fx, cx, W = cam.K[0, 0], cam.K[0, 2], cam.width
    k_left, k_right = -cx / fx, (W - cx) / fx                # lateral metres per metre depth
    half_w = max(abs(k_left), abs(k_right)) * max_range + 3.0
    used, colour = _segment_colours(A)
    reason = assoc.unassigned_reason()
    rng = np.random.default_rng(seed)

    fig = Figure(figsize=(11, 10), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()

    # Range rings, field of view, camera
    for r in range(10, int(max_range) + 1, 10):
        ax.add_patch(Circle((0, 0), r, fill=False, ls=":", lw=0.5, color="0.7"))
        ax.text(0.5, r, f"{r} m", fontsize=7, color="0.5", va="bottom")
    for k in (k_left, k_right):
        ax.plot([0, k * max_range], [0, max_range], color="0.5", lw=0.8)
    ax.plot(0, 0, marker="^", color="k", ms=9, zorder=7)

    # LiDAR
    if lidar_uvz is not None:
        u, v, z = lidar_uvz
        ok = (z > 0) & (z <= max_range)
        ax.scatter((u[ok] - cx) * z[ok] / fx, z[ok], s=0.3, color="0.55",
                   alpha=0.5, lw=0, zorder=1)

    # Annotation footprints
    for b in boxes or []:
        xz = b["xz"]
        if xz[:, 1].max() < 0 or np.hypot(xz[:, 0], xz[:, 1]).min() > max_range:
            continue
        ax.add_patch(Polygon(xz, closed=True, fill=False, ec="k", ls="--", lw=0.9, zorder=2))
        ax.text(xz[:, 0].mean(), xz[:, 1].max() + 0.6, b["label"], fontsize=6,
                ha="center", clip_on=True, zorder=2)

    # Segment footprints from scaled metric depth
    for j in used:
        rows, cols = np.nonzero((assoc.col_map == j) & np.isfinite(assoc.depth_core))
        if len(rows) > max_seg_pixels:
            keep = rng.choice(len(rows), max_seg_pixels, replace=False)
            rows, cols = rows[keep], cols[keep]
        d = s * assoc.depth_core[rows, cols]
        ax.scatter((cols - cx) * d / fx, d, s=1.5, color=colour[j], alpha=0.15, lw=0, zorder=2)

    # Radar points outside the image
    out = ~p.in_image & np.isfinite(p.X) & np.isfinite(p.Z)
    ax.scatter(p.X[out], p.Z[out], s=5, color="0.75", zorder=3)
    far = reason == "beyond_range"
    ax.scatter(p.X[far], p.Z[far], marker="D", facecolors="none", edgecolors="0.6", s=18, zorder=3)
    if assoc.cfg.depth_cutoff < max_range:
        ax.axhline(assoc.cfg.depth_cutoff, color="0.4", ls="-.", lw=0.8)
        ax.text(-half_w + 1, assoc.cfg.depth_cutoff + 0.5, "metric depth limit", fontsize=7, color="0.4")


    # Unassigned points in the image
    for key, mk, col in (("rejected", "x", "red"), ("no_candidate", "+", "orange")):
        sel = reason == key
        ax.scatter(p.X[sel], p.Z[sel], marker=mk, color=col, s=30, lw=1.3, zorder=5)

    # Assigned points, segment points and residual lines
    idx = np.flatnonzero(A != NONE)
    if len(idx):
        j = A[idx]
        d = s * assoc.D[idx, j]
        xs = (p.u0[idx] - cx) * d / fx
        cols = [colour[int(k)] for k in j]
        segs = np.stack([np.c_[p.X[idx], p.Z[idx]], np.c_[xs, d]], axis=1)
        ax.add_collection(LineCollection(segs, colors=cols, lw=1.0, zorder=4))
        ax.scatter(xs, d, marker="s", facecolors="none", edgecolors=cols, s=22, lw=1.2, zorder=5)
        ax.scatter(p.X[idx], p.Z[idx], marker="o", c=cols, edgecolors="k", lw=0.4, s=28, zorder=6)
        for jj in used:
            k = idx[j == jj]
            ax.text(np.median(p.X[k]), np.median(p.Z[k]) + 1.2,
                    f"{assoc.labels[jj]} ({assoc.ids[jj]}): {len(k)}", fontsize=7,
                    color="white", ha="center", clip_on=True, zorder=8,
                    bbox=dict(facecolor=colour[jj], alpha=0.75, lw=0, pad=1.2))

    handles = [
        Line2D([], [], marker="o", ls="none", mfc="tab:blue", mec="k", label="radar point (assigned)"),
        Line2D([], [], marker="s", ls="none", mfc="none", mec="tab:blue", label="segment point s·D"),
        Line2D([], [], marker="x", ls="none", color="red", label="rejected: residual above gate"),
        Line2D([], [], marker="+", ls="none", color="orange", label="no candidate segment"),
        Line2D([], [], marker=".", ls="none", color="0.75", label="radar outside image"),
        Line2D([], [], marker="D", ls="none", mfc="none", mec="0.6", label="beyond depth limit"),
    ]
    if lidar_uvz is not None:
        handles.append(Line2D([], [], marker=".", ls="none", color="0.55", label="LiDAR"))
    if boxes:
        handles.append(Line2D([], [], color="k", ls="--", label="annotation box"))
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.85)

    sm = assoc.summary()
    ax.set_title(f"Bird's-eye view (camera frame), scale s = {s:.3f}: "
                 f"{sm['n_assigned']} assigned, {sm['n_unassigned_rejected']} rejected, "
                 f"{sm['n_unassigned_no_candidate']} without candidates")
    ax.set_xlim(-half_w, half_w)
    ax.set_ylim(-3, max_range)
    ax.set_aspect("equal")
    ax.set_xlabel("X, lateral (m, right positive)")
    ax.set_ylabel("Z, forward depth (m)")
    ax.grid(alpha=0.2)
    fig.savefig(out_path, dpi=130)
    print(f"Saved: {out_path}")
