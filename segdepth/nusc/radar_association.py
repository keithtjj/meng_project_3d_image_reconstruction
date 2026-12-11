"""
radar_association.py
--------------------
Shape-aware radar-to-segment association using Depth Anything V2 metric depth.
Dense metric depth is produced from this association by segment_depth.py
(per-segment radar factors); this module no longer fits a depth correction.

Geometry
  Each candidate pixel k (eroded segment interior, predicted depth d_k) is
  back-projected and expressed in the frame of the radar sweep of point i:
      P_k = s * a_k - b_i,  a_k = d_k R_i^T K^-1 [u, v, 1]^T,  b_i = R_i^T t_i
  with s the association scale. From P_k: slant range rho_k, azimuth th_k,
  elevation ph_k. Pixels outside the vertical beam (|ph| > beam) are infeasible.

Assignment on a cost matrix (m radar points x n segments + unassigned)
      q_ij = min_k  |r_i - rho_k| / tau_r,i  +  |az_i - th_k| / tau_az
      C_ij = exp(q_ij),  unassigned cost exp(null_gate)
  at a single association scale (scale_init unless fit_scale).
  Modes: many_to_one, one_to_one (Hungarian on segments), pixel_one_to_one
  (Hungarian on pixels; segment derived from the pixel).

Per assigned point i with matched pixel k = k_match[i]:
  pair_s[i] = factor at which the slant range of pixel k equals the radar range
            = true / predicted camera depth at k (used by segment_depth.py).

Contents
  ratio_by_range
  project_radar               Radar points -> search windows and positions.
  CostMatrixAssociator        Association (fit), assign_pixels, tables.
  render_association_overlay  Image overlay.
  render_association_figure   Overlay, cost against scale, factors.
  render_bev                  Bird's-eye view in the camera frame.
"""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from ..config import AssocConfig, EXTENT
from ..utils import erode_mask

NONE = -1
RANGE_BINS = [(0, 10), (10, 20), (20, 30), (30, 50)]
MODES = ("many_to_one", "one_to_one", "pixel_one_to_one")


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


def _golden(f, lo, hi, tol=1e-4, max_iter=100):
    """Minimise a function on [lo, hi], assumed unimodal there."""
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


def _wrap(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _r(x, nd=2):
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


def ratio_by_range(z, ratio, bins=RANGE_BINS, min_n=5):
    """Median of ratio per bin of z."""
    z, ratio = np.asarray(z, float), np.asarray(ratio, float)
    out = {}
    for lo, hi in bins:
        b = (z >= lo) & (z < hi) & np.isfinite(ratio)
        if b.sum() >= min_n:
            out[f"{lo}-{hi} m"] = {"median": round(float(np.median(ratio[b])), 3),
                                   "n": int(b.sum())}
    return out


# --------------------------------------------------------------------------- #
# Radar projection
# --------------------------------------------------------------------------- #
@dataclass
class RadarProjection:
    u0: np.ndarray        # (m,) column of the zero-elevation projection (-1 if outside)
    v0: np.ndarray        # (m,) row of the zero-elevation projection (-1 if outside)
    u_mid: np.ndarray     # (m,) zero-elevation column clipped to the image (drawing)
    u_lo: np.ndarray      # (m,) search window (inclusive, clipped)
    u_hi: np.ndarray
    v_lo: np.ndarray
    v_hi: np.ndarray
    X: np.ndarray         # (m,) camera-frame lateral position at zero elevation (m)
    Z: np.ndarray         # (m,) camera-frame depth at zero elevation (m)
    range_m: np.ndarray   # (m,) Doppler-corrected radial range (m)
    az: np.ndarray        # (m,) azimuth in the radar frame (rad)
    xy_ego: np.ndarray    # (m, 2) zero-elevation position, ego frame at camera time
    in_image: np.ndarray  # (m,) search window overlaps the image
    in_range: np.ndarray  # (m,) in-image point within cfg.max_range
    valid: np.ndarray     # (m,) in_image & in_range: rows of the cost matrix


def project_radar(pts, cam, cfg):
    """Search windows (beam +/- elevation, azimuth +/- gate) and positions."""
    m, W, H = len(pts), cam.width, cam.height
    r = np.linalg.norm(pts.xy, axis=1) + pts.v_r * pts.dt          # Doppler correction
    az = np.arctan2(pts.xy[:, 1], pts.xy[:, 0])
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
    w_az = np.deg2rad(cfg.null_gate * cfg.tau_az_deg)
    beam = np.deg2rad(cfg.beam_half_elev_deg)
    offsets = [(0.0, 0.0)] + [(da, ph) for da in (-w_az, 0.0, w_az)
                              for ph in (-beam, 0.0, beam) if (da, ph) != (0.0, 0.0)]

    u = np.full((m, len(offsets)), np.nan)
    v = np.full((m, len(offsets)), np.nan)
    X0, Z0 = np.full(m, np.nan), np.full(m, np.nan)
    xy_ego = np.zeros((m, 2))
    for k in np.unique(pts.sweep):
        sel = pts.sweep == k
        Tc, Tg = pts.T_cam[k], pts.T_egocam[k]
        rk, ak = r[sel], az[sel]
        for e, (da, ph) in enumerate(offsets):
            P = np.stack([rk * np.cos(ph) * np.cos(ak + da),
                          rk * np.cos(ph) * np.sin(ak + da),
                          rk * np.sin(ph)], axis=1)                  # radar frame
            Pc = P @ Tc[:3, :3].T + Tc[:3, 3]                        # camera frame
            z = Pc[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u[sel, e] = np.where(z > 0.1, fx * Pc[:, 0] / z + cx, np.nan)
                v[sel, e] = np.where(z > 0.1, fy * Pc[:, 1] / z + cy, np.nan)
            if e == 0:
                X0[sel], Z0[sel] = Pc[:, 0], z
                xy_ego[sel] = (P @ Tg[:3, :3].T + Tg[:3, 3])[:, :2]

    mg = cfg.window_margin_px
    with np.errstate(invalid="ignore"):
        u_lo, u_hi = np.fmin.reduce(u, axis=1) - mg, np.fmax.reduce(u, axis=1) + mg
        v_lo, v_hi = np.fmin.reduce(v, axis=1) - mg, np.fmax.reduce(v, axis=1) + mg
        in_image = (np.isfinite(u_lo) & np.isfinite(v_lo) & (Z0 > cfg.min_range)
                    & (u_hi >= 0) & (u_lo <= W - 1) & (v_hi >= 0) & (v_lo <= H - 1))
        in_range = in_image & (r <= cfg.max_range)
        uv0 = (in_image & np.isfinite(u[:, 0]) & np.isfinite(v[:, 0])
               & (u[:, 0] >= 0) & (u[:, 0] < W) & (v[:, 0] >= 0) & (v[:, 0] < H))

    def clip(x, hi, fn):
        return np.clip(fn(np.where(in_image, x, 0)), 0, hi).astype(int)

    return RadarProjection(
        u0=np.where(uv0, u[:, 0], -1).astype(int),
        v0=np.where(uv0, v[:, 0], -1).astype(int),
        u_mid=np.clip(np.where(np.isfinite(u[:, 0]), u[:, 0], 0), 0, W - 1).astype(int),
        u_lo=clip(u_lo, W - 1, np.floor), u_hi=clip(u_hi, W - 1, np.ceil),
        v_lo=clip(v_lo, H - 1, np.floor), v_hi=clip(v_hi, H - 1, np.ceil),
        X=X0, Z=Z0, range_m=r, az=az, xy_ego=xy_ego,
        in_image=in_image, in_range=in_range, valid=in_image & in_range)


# --------------------------------------------------------------------------- #
# Associator
# --------------------------------------------------------------------------- #
class CostMatrixAssociator:
    NONE = NONE

    def __init__(self, pts, cam, seg_map, metric_depth, results, cfg=None, metric_valid=None):
        self.cfg = c = cfg or AssocConfig()
        if c.tau_abs <= 0 and c.tau_rel <= 0:
            raise ValueError("tau_abs or tau_rel must be positive")
        if c.tau_az_deg <= 0:
            raise ValueError("tau_az_deg must be positive")
        if c.mode not in MODES:
            raise ValueError(f"unknown mode {c.mode!r}")
        if not 0 < c.scale_min < c.scale_max:
            raise ValueError("need 0 < scale_min < scale_max")
        if c.pixel_stride < 1:
            raise ValueError("pixel_stride must be >= 1")

        self.pts, self.cam, self.seg_map, self.results = pts, cam, seg_map, results

        # Metric depth: keep finite positive values, including saturated/far
        # model outputs, so radar calibration can cover the full image range.
        depth = np.asarray(metric_depth, dtype=np.float32)
        ok = np.isfinite(depth) & (depth > 0)
        self.depth = np.where(ok, depth, np.nan).astype(np.float32)

        # Candidate segments (columns)
        self.excluded = {x.lower() for x in c.exclude_classes}
        cand = [r for r in results if r["label"].lower() not in self.excluded]
        self.ids = np.array([r["segment_id"] for r in cand], dtype=np.int64)
        self.labels = [r["label"].lower() for r in cand]
        self.n = len(self.ids)
        lut = np.full(max(int(seg_map.max()), int(self.ids.max(initial=0)), 0) + 1, NONE)
        lut[self.ids] = np.arange(self.n)
        self.col_map = np.where(seg_map >= 0, lut[np.clip(seg_map, 0, None)], NONE)

        # Eroded segment interiors + upper-tail depth clipping on foreground objects
        min_core_px = getattr(c, "min_core_pixels", 50)
        max_tail_m = getattr(c, "max_tail_m", 2.0)

        self.depth_core = np.full(self.depth.shape, np.nan, dtype=np.float32)
        for sid, label in zip(self.ids, self.labels):
            mask = seg_map == sid
            if not mask.any():
                continue

            # 1. Erode perimeter; fall back to uneroded mask for thin/small segments
            core = erode_mask(mask, c.core_erosion_px) if c.core_erosion_px > 0 else mask
            if core.sum() < min_core_px:
                core = mask

            # 2. Drop background depth specks bleeding through silhouettes/windows on "thing" classes
            if label in EXTENT:
                vals = self.depth[core & np.isfinite(self.depth)]
                if vals.size >= 10:
                    med = float(np.median(vals))
                    mad = 1.4826 * float(np.median(np.abs(vals - med)))
                    upper_bound = med + max(max_tail_m, 3.0 * mad)
                    core = core & (self.depth <= upper_bound)

            self.depth_core[core] = self.depth[core]

        # Rows: radar points
        self.proj = project_radar(pts, cam, c)
        self.m = len(pts)
        self.tau_r = np.maximum(c.tau_abs + c.tau_rel * np.nan_to_num(self.proj.range_m), 1e-6)
        self.tau_az = np.deg2rad(c.tau_az_deg)
        self.beam = np.deg2rad(c.beam_half_elev_deg)
        self._build_pixels()
        self._cache = OrderedDict()

        # Filled by fit()
        self.fitted = False
        self.assoc_scale = float(c.scale_init)
        self.A_pixel = None                       # pixel per point after the last assign (pixel mode)
        self.k_match = np.full(self.m, NONE)      # matched candidate pixel per point

    # ---------------- candidate pixels ---------------- #
    def _build_pixels(self):
        """Sampled candidate pixels per radar point, grouped by (point, segment)."""
        c, p, pts = self.cfg, self.proj, self.pts
        fx, fy, cx, cy = self.cam.K[0, 0], self.cam.K[1, 1], self.cam.K[0, 2], self.cam.K[1, 2]
        st = c.pixel_stride
        b = np.zeros((self.m, 3))
        parts = []
        for i in np.flatnonzero(p.valid):
            T = pts.T_cam[pts.sweep[i]]
            R, t = T[:3, :3], T[:3, 3]
            b[i] = R.T @ t
            r0, r1, c0, c1 = p.v_lo[i], p.v_hi[i] + 1, p.u_lo[i], p.u_hi[i] + 1
            cols_win = self.col_map[r0:r1:st, c0:c1:st]
            d_win = self.depth_core[r0:r1:st, c0:c1:st]
            rr, cc = np.nonzero((cols_win >= 0) & np.isfinite(d_win))
            if not len(rr):
                continue
            j = cols_win[rr, cc]
            keep = np.bincount(j, minlength=self.n)[j] >= c.min_window_pixels
            if not keep.any():
                continue
            rr, cc, j = rr[keep], cc[keep], j[keep]
            u, v = c0 + cc * st, r0 + rr * st
            d = d_win[rr, cc].astype(float)
            ray = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones(len(u))], axis=1)
            parts.append((np.full(len(u), i), j, u, v, d, (d[:, None] * ray) @ R))

        self.pb = b
        if parts:
            pt, col, u, v, d, a = (np.concatenate(x) for x in zip(*parts))
            order = np.lexsort((col, pt))
            pt, col, u, v, d, a = pt[order], col[order], u[order], v[order], d[order], a[order]
            key = pt * max(self.n, 1) + col
            starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
            p_start = np.flatnonzero(np.r_[True, pt[1:] != pt[:-1]])
        else:
            pt = col = u = v = starts = p_start = np.zeros(0, dtype=int)
            d, a = np.zeros(0), np.zeros((0, 3))
        self.px_pt, self.px_u, self.px_v, self.px_d, self.px_a = pt, u, v, d, a
        self.px_col = col                                        # column index per candidate pixel
        self.px_b = b[pt]
        self.px_r = self.proj.range_m[pt]
        self.px_az = self.proj.az[pt]
        self.px_tau = self.tau_r[pt]
        self.g_start, self.g_pt, self.g_col = starts, pt[starts], col[starts]
        self.g_id = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(pt)]))
        self.p_start = p_start
        self.n_cand = np.bincount(self.g_pt, minlength=self.m)
        self.has_cand = self.n_cand > 0

    # ---------------- costs ---------------- #
    def _q_pixels(self, s, rf):
        """Cost q per candidate pixel at scale s, range tolerance multiplied by rf."""
        a, b = self.px_a, self.px_b
        px = s * a[:, 0] - b[:, 0]
        py = s * a[:, 1] - b[:, 1]
        pz = s * a[:, 2] - b[:, 2]
        hor = np.hypot(px, py)
        rho = np.hypot(hor, pz)
        dth = np.abs(_wrap(np.arctan2(py, px) - self.px_az))
        q = np.abs(rho - self.px_r) / (self.px_tau * rf) + dth / self.tau_az
        q[np.abs(np.arctan2(pz, hor)) > self.beam] = np.inf
        return q

    def _cached(self, key, build):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        val = build()
        self._cache[key] = val
        while len(self._cache) > 8:
            self._cache.popitem(last=False)
        return val

    def _compute(self, s, rf=1.0):
        """Log cost matrix Q (m, n) and closest-pixel index ARG (m, n) at scale s."""
        s, rf = float(s), float(rf)

        def build():
            Q = np.full((self.m, self.n), np.inf)
            ARG = np.full((self.m, self.n), NONE)
            if len(self.g_start):
                q = self._q_pixels(s, rf)
                mins = np.minimum.reduceat(q, self.g_start)
                idx = np.where(q == mins[self.g_id], np.arange(len(q)), len(q))
                arg = np.minimum.reduceat(idx, self.g_start)
                fin = np.isfinite(mins)
                Q[self.g_pt[fin], self.g_col[fin]] = mins[fin]
                ARG[self.g_pt[fin], self.g_col[fin]] = arg[fin]
            return Q, ARG

        return self._cached(("seg", round(s, 9), rf), build)

    def _compute_pixel_costs(self, s, rf=1.0):
        """Log cost matrix Q (m, p) over all candidate pixels at scale s."""
        s, rf = float(s), float(rf)

        def build():
            p = len(self.px_pt)
            Q = np.full((self.m, p), np.inf)
            if p:
                Q[self.px_pt, np.arange(p)] = self._q_pixels(s, rf)  # each pixel belongs to one point
            return Q

        return self._cached(("pixel", round(s, 9), rf), build)

    def _pair_geometry(self, k, idx, s):
        """Range and azimuth residuals of radar points idx against pixels k at scale s."""
        P = s * self.px_a[k] - self.px_b[k]
        rho = np.linalg.norm(P, axis=1)
        dth = _wrap(self.proj.az[idx] - np.arctan2(P[:, 1], P[:, 0]))
        return self.proj.range_m[idx] - rho, dth, rho

    def _pair_scales(self, k, r):
        """Factor at which the slant range of pixel k equals the radar range r
        (= true / predicted camera depth for that pair)."""
        a, b = self.px_a[k], self.px_b[k]
        aa, ab, bb = np.sum(a * a, 1), np.sum(a * b, 1), np.sum(b * b, 1)
        return (ab + np.sqrt(np.maximum(ab ** 2 - aa * (bb - r ** 2), 0.0))) / aa

    # ---------------- cost matrix and assignment ---------------- #
    def log_costs(self, s, range_factor=1.0):
        """log C_ij at scale s; inf where infeasible."""
        return self._compute(s, range_factor)[0]

    def cost_matrix(self, s=None, range_factor=1.0):
        s = self.assoc_scale if s is None else s
        return np.exp(np.minimum(self.log_costs(s, range_factor), 700.0))

    def assign(self, s, gate=None, range_factor=1.0):
        """Exact optimal assignment at scale s. Returns (A_columns, log_cost_per_point).
        In pixel_one_to_one mode the pixel per point is stored in self.A_pixel."""
        g = self.cfg.null_gate if gate is None else float(gate)
        if self.m == 0 or (self.n == 0 and self.cfg.mode != "pixel_one_to_one"):
            self.A_pixel = np.full(self.m, NONE, dtype=int)
            return np.full(self.m, NONE), np.full(self.m, g)

        if self.cfg.mode == "pixel_one_to_one":
            A, self.A_pixel, x = self._hungarian_pixels(self._compute_pixel_costs(s, range_factor), g)
            return A, x
        self.A_pixel = None
        X = self.log_costs(s, range_factor)
        if self.cfg.mode == "one_to_one":
            return self._hungarian(X, g)
        j = np.argmin(X, axis=1)
        best = X[np.arange(self.m), j]
        take = best < g
        A = np.full(self.m, NONE)
        xs = np.full(self.m, g, dtype=float)
        A[take], xs[take] = j[take], best[take]
        return A, xs

    def _matched_pixels(self, A, s, rf=1.0):
        """Matched candidate pixel per point for an assignment just made at (s, rf)."""
        if self.cfg.mode == "pixel_one_to_one":
            return self.A_pixel.copy()
        ARG = self._compute(s, rf)[1]
        return np.where(A != NONE, ARG[np.arange(self.m), np.maximum(A, 0)], NONE)

    def assign_pixels(self, s, range_factor=1.0):
        """(A_columns, matched pixel per point) at (s, range_factor), without
        changing the stored association."""
        saved = self.A_pixel
        A, _ = self.assign(s, range_factor=range_factor)
        K = self._matched_pixels(A, s, range_factor)
        self.A_pixel = saved
        return A, K

    def _hungarian(self, X, g):
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError as e:
            raise ImportError("mode='one_to_one' requires SciPy (pip install scipy)") from e
        m, n = X.shape
        big = float(m + 1)
        C = np.where(X < g, np.exp(np.minimum(X - g, 0.0)), big)   # cost / exp(g)
        dummy = np.full((m, m), big)
        np.fill_diagonal(dummy, 1.0)                               # private "unassigned" column
        rows, cols = linear_sum_assignment(np.hstack([C, dummy]))
        A = np.full(m, NONE)
        x = np.full(m, g, dtype=float)
        seg = cols < n
        A[rows[seg]] = cols[seg]
        x[rows[seg]] = X[rows[seg], cols[seg]]
        return A, x

    def _hungarian_pixels(self, X, g):
        """Hungarian assignment on the pixel cost matrix.
        Returns (A_columns, A_pixels, log_cost_per_point)."""
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError as e:
            raise ImportError("mode='pixel_one_to_one' requires SciPy") from e
        m, p = X.shape
        big = float(m + 1)
        C = np.where(X < g, np.exp(np.minimum(X - g, 0.0)), big)
        dummy = np.full((m, m), big)
        np.fill_diagonal(dummy, 1.0)
        rows, cols = linear_sum_assignment(np.hstack([C, dummy]))
        A_pixel = np.full(m, NONE, dtype=int)
        A_seg = np.full(m, NONE, dtype=int)
        logcost = np.full(m, g, dtype=float)
        hit = cols < p
        A_pixel[rows[hit]] = cols[hit]
        A_seg[rows[hit]] = self.px_col[cols[hit]]
        logcost[rows[hit]] = X[rows[hit], cols[hit]]
        return A_seg, A_pixel, logcost

    def _logJ(self, x):
        return _logsumexp(x[self.proj.valid])

    def _margins(self, s, gate=None, range_factor=1.0):
        """Second-best minus best log cost per point (unassigned counts as an option)."""
        g = self.cfg.null_gate if gate is None else gate
        opts = np.hstack([self.log_costs(s, range_factor), np.full((self.m, 1), g)])
        
        # Check if we have at least 2 options to compare
        if opts.shape[1] < 2:
            # If only 1 option exists (likely only 'unassigned'), margin is undefined or infinite
            # Returning np.inf indicates no valid alternative assignment was available
            return np.full(self.m, np.inf)
            
        two = np.sort(opts, axis=1)[:, :2]
        return two[:, 1] - two[:, 0]

    # ---------------- association ---------------- #
    def fit(self, verbose=True):
        c = self.cfg
        if not self.proj.valid.any():
            raise ValueError("no radar points within the image and range limits")
        if self.n == 0 and c.mode != "pixel_one_to_one":
            raise ValueError("no candidate segments")

        self.A_unscaled, _ = self.assign(c.scale_init)
        self.grid_s = np.geomspace(c.scale_min, c.scale_max, c.scale_grid)
        self.grid_logJ = None
        if c.fit_scale or c.cost_curve:
            self.grid_logJ = np.array([self._logJ(self.assign(s)[1]) for s in self.grid_s])

        self.scale_grid_best = None
        if c.fit_scale:
            k = int(np.argmin(self.grid_logJ))
            self.scale_grid_best = float(self.grid_s[k])
            f = lambda q: self._logJ(self.assign(q)[1])
            s = _golden(f, self.grid_s[max(k - 1, 0)], self.grid_s[min(k + 1, c.scale_grid - 1)])
            if f(s) > self.grid_logJ[k]:
                s = self.scale_grid_best
        else:
            s = float(c.scale_init)

        A, x = self.assign(s)
        self.k_match = self._matched_pixels(A, s)
        self.assoc_scale, self.A, self.logcost_point, self.log_total = s, A, x, self._logJ(x)
        self.margin = self._margins(s)
        self.ARG = self._compute(s)[1].copy()            # kept for compatibility
        if c.mode == "pixel_one_to_one":
            idx = np.flatnonzero(A != NONE)
            self.ARG[idx, A[idx]] = self.k_match[idx]

        self.res_r = np.full(self.m, np.nan)
        self.res_az = np.full(self.m, np.nan)
        self.pair_s = np.full(self.m, np.nan)            # per-point factor (true / predicted depth)
        idx = np.flatnonzero((A != NONE) & (self.k_match != NONE))
        if len(idx):
            k = self.k_match[idx]
            self.res_r[idx], self.res_az[idx], _ = self._pair_geometry(k, idx, s)
            self.pair_s[idx] = self._pair_scales(k, self.proj.range_m[idx])
        self.fitted = True

        out = self.summary()
        if verbose:
            kind = "fitted" if c.fit_scale else "fixed"
            print(f"  association scale {s:.3f} ({kind}); {out['n_assigned']}/"
                  f"{out['n_in_range']} in-range points assigned to {out['n_segments_used']} "
                  f"segments ({out['n_unassigned_rejected']} rejected, "
                  f"{out['n_unassigned_no_candidate']} without candidates, "
                  f"{out['n_beyond_range']} beyond {out['radar_max_range_m']} m radar range); "
                  f"median |dr| "
                  f"{out['median_abs_range_residual_m']} m, |daz| "
                  f"{out['median_abs_azimuth_residual_deg']} deg")
            if out["scale_at_bound"]:
                print("  WARNING: association scale is at a search bound; widen scale_min / scale_max")
        return out

    def run(self, verbose=True):
        self.fit(verbose)
        return self.summary()

    def naive_assignment(self):
        """Segment under the zero-elevation projection pixel (baseline)."""
        p = self.proj
        A = np.full(self.m, NONE)
        ok = p.valid & (p.u0 >= 0) & (p.v0 >= 0)
        A[ok] = self.col_map[p.v0[ok], p.u0[ok]]
        return A

    def unassigned_reason(self):
        """Per point: assigned, outside_image, no_candidate or rejected."""
        p = self.proj
        out = np.full(self.m, "assigned", dtype=object)
        un = self.A == NONE
        out[un & ~p.in_image] = "outside_image"
        out[un & p.in_image & ~p.in_range] = "beyond_range"
        out[un & p.valid & ~self.has_cand] = "no_candidate"
        out[un & p.valid & self.has_cand] = "rejected"
        return out

    # ---------------- outputs ---------------- #
    def summary(self):
        if not self.fitted:
            raise RuntimeError("call fit() first")
        c, p, A, s = self.cfg, self.proj, self.A, self.assoc_scale
        reason = self.unassigned_reason()
        sel = A != NONE

        def med(x, nd=3):
            x = np.asarray(x, float)
            x = x[np.isfinite(x)]
            return round(float(np.median(x)), nd) if len(x) else None

        out = {
            "method": "cost_matrix_range_azimuth",
            "mode": c.mode,
            "cost": "exp(|dr| / (tau_abs + tau_rel*r) + |daz| / tau_az) at the closest surface pixel",
            "tau_abs": c.tau_abs, "tau_rel": c.tau_rel, "tau_az_deg": c.tau_az_deg,
            "null_gate": c.null_gate,
            "gate_range_m_at_10_20_40m": [round(c.null_gate * (c.tau_abs + c.tau_rel * z), 2)
                                          for z in (10, 20, 40)],
            "gate_azimuth_deg": round(c.null_gate * c.tau_az_deg, 3),
            "excluded_classes": sorted(self.excluded),
            "assoc_scale": round(s, 4),
            "assoc_scale_fitted": c.fit_scale,
            "scale_grid_best": None if self.scale_grid_best is None else round(self.scale_grid_best, 4),
            "scale_at_bound": bool(c.fit_scale and (s <= c.scale_min * 1.001
                                                    or s >= c.scale_max / 1.001)),
            "log_total_cost": round(float(self.log_total), 4),
            "n_points": int(self.m),
            "n_in_image": int(p.in_image.sum()),
            "n_beyond_range": int((p.in_image & ~p.in_range).sum()),
            "n_in_range": int(p.valid.sum()),
            "depth_cutoff_m": round(c.depth_cutoff, 2),
            "radar_max_range_m": c.max_range,
            "n_with_candidates": int((p.valid & self.has_cand).sum()),
            "n_candidate_pixels": int(len(self.px_pt)),
            "n_assigned": int(sel.sum()),
            "n_unassigned_rejected": int(np.sum(reason == "rejected")),
            "n_unassigned_no_candidate": int(np.sum(reason == "no_candidate")),
            "n_candidate_segments": int(self.n),
            "n_segments_used": int(len(np.unique(A[sel]))),
            "median_abs_range_residual_m": med(np.abs(self.res_r[sel])),
            "median_abs_azimuth_residual_deg": med(np.rad2deg(np.abs(self.res_az[sel]))),
            "median_margin": med(self.margin[sel]),
            "median_pair_factor": med(self.pair_s[sel]),
        }
        if self.grid_logJ is not None:
            near = self.grid_logJ <= self.grid_logJ.min() + np.log(1.05)
            out["scale_interval_5pct"] = [round(float(self.grid_s[near].min()), 4),
                                          round(float(self.grid_s[near].max()), 4)]
        if c.fit_scale:
            out["unscaled_n_assigned"] = int(np.sum(self.A_unscaled != NONE))
        return out

    def point_table(self):
        p, A = self.proj, self.A
        reason = self.unassigned_reason()
        rows = []
        for i in range(self.m):
            j, k = A[i], self.k_match[i]
            row = {"point": i, "channel": str(self.pts.channel[i]),
                   "range_m": _r(p.range_m[i]), "azimuth_deg": _r(np.rad2deg(p.az[i]), 3),
                   "camera_depth_m": _r(p.Z[i]),
                   "in_image": bool(p.in_image[i]), "in_range": bool(p.in_range[i]),
                   "n_candidates": int(self.n_cand[i]),
                   "v_r_mps": _r(self.pts.v_r[i]), "rcs_dbsm": _r(self.pts.rcs[i], 1)}
            if j == NONE:
                row.update(assignment=reason[i], segment_id=None, label=None)
            elif k == NONE:
                row.update(assignment="segment", segment_id=int(self.ids[j]), label=self.labels[j])
            else:
                row.update(assignment="segment", segment_id=int(self.ids[j]),
                           label=self.labels[j],
                           segment_range_m=_r(p.range_m[i] - self.res_r[i]),
                           segment_depth_pred_m=_r(self.px_d[k]),
                           residual_range_m=_r(self.res_r[i]),
                           residual_azimuth_deg=_r(np.rad2deg(self.res_az[i]), 3),
                           pair_scale=_r(self.pair_s[i], 3),
                           cost=_r(np.exp(min(self.logcost_point[i], 700.0)), 3),
                           margin=_r(self.margin[i], 3),
                           pixel_uv=[int(self.px_u[k]), int(self.px_v[k])])
            rows.append(row)
        return rows

    def annotate_results(self, moving_thresh=0.5, factor_of=None, fallback=None):
        """Per-segment radar statistics (in place). Segment depths are scaled with
        factor_of[segment_id] (per-segment radar factors), else fallback, else the
        association scale. radar_median_m: radar camera depth along the matched
        pixel rays; radar_metric_m: predicted depth at those pixels."""
        factor_of = factor_of or {}
        fb = self.assoc_scale if fallback is None else float(fallback)
        col_of = {int(sid): j for j, sid in enumerate(self.ids)}
        for r in self.results:
            sid = int(r["segment_id"])
            fac = factor_of.get(sid, fb)
            if r.get("metric_median_m") is not None:
                r["metric_scaled_m"] = round(float(r["metric_median_m"]) * fac, 2)
            j = col_of.get(sid)
            idx = np.flatnonzero((self.A == j) & (self.k_match != NONE)) if j is not None \
                else np.zeros(0, dtype=int)
            r["radar_points"] = int(len(idx))
            if not len(idx):
                r.update(radar_median_m=None, radar_metric_m=None, radar_seg_depth_m=None,
                         radar_speed_mps=None, radar_rcs_dbsm=None, radar_moving=None)
                continue
            dk = self.px_d[self.k_match[idx]]
            speed = float(np.median(np.abs(self.pts.v_r[idx])))
            r.update(radar_median_m=round(float(np.median(self.pair_s[idx] * dk)), 2),
                     radar_metric_m=round(float(np.median(dk)), 2),
                     radar_seg_depth_m=round(float(np.median(dk)) * fac, 2),
                     radar_speed_mps=round(speed, 2),
                     radar_rcs_dbsm=round(float(np.median(self.pts.rcs[idx])), 1),
                     radar_moving=bool(speed > moving_thresh))

    def azimuth_arc(self, i, half_width, n=9):
        """Camera-frame (X, Z) points of radar point i's range arc over az +/- half_width."""
        T = self.pts.T_cam[self.pts.sweep[i]]
        th = self.proj.az[i] + np.linspace(-half_width, half_width, n)
        r = self.proj.range_m[i]
        P = np.stack([r * np.cos(th), r * np.sin(th), np.zeros(n)], axis=1) @ T[:3, :3].T + T[:3, 3]
        return P[:, [0, 2]]


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
_PALETTE = [k for k in range(20) if k not in (2, 3, 6, 7)]   # tab20 without oranges and reds


def _segment_colours(*assignments):
    import matplotlib
    cmap = matplotlib.colormaps["tab20"]
    used = sorted({int(j) for A in assignments if A is not None
                   for j in np.unique(A) if j != NONE})
    return used, {j: cmap(_PALETTE[k % len(_PALETTE)]) for k, j in enumerate(used)}


def _column_factors(assoc, seg_depth=None):
    """Depth factor per candidate column and a description."""
    if seg_depth is None:
        return np.full(assoc.n, assoc.assoc_scale), f"association scale {assoc.assoc_scale:.3f}"
    fac = np.array([seg_depth.factor_of.get(int(sid), seg_depth.fallback_factor)
                    for sid in assoc.ids], dtype=float)
    return fac, f"per-segment radar factors (fallback {seg_depth.fallback_factor:.3f})"


def _draw_overlay(ax, assoc, image, colour, status=None):
    """Image with radar beam columns, segment points, azimuth offsets and
    unassigned points. status (optional, per point) marks incorrect assignments."""
    from matplotlib.lines import Line2D

    p, A, K = assoc.proj, assoc.A, assoc.k_match
    W, H = assoc.cam.width, assoc.cam.height
    reason = assoc.unassigned_reason()
    ax.imshow(image)
    for i in np.flatnonzero(p.in_image):
        um, vm = p.u_mid[i], 0.5 * (p.v_lo[i] + p.v_hi[i])
        if reason[i] == "rejected":
            ax.plot(um, vm, "x", color="red", ms=5, mew=1.2)
        elif reason[i] == "no_candidate":
            ax.plot(um, vm, "+", color="orange", ms=5, mew=1.2)
        elif reason[i] == "beyond_range":
            ax.plot(um, vm, "D", mfc="none", mec="0.6", ms=4, mew=1)
        elif A[i] != NONE and K[i] != NONE:
            j, k = A[i], K[i]
            u, v = assoc.px_u[k], assoc.px_v[k]
            ax.plot([um, um], [p.v_lo[i], p.v_hi[i]], color=colour[j], lw=0.5, alpha=0.4)
            ax.plot([um, u], [v, v], color=colour[j], lw=1.0)
            ax.plot(u, v, "o", mfc="none", mec=colour[j], ms=6, mew=1.5)
            if status is not None and status[i] == "incorrect":
                ax.plot(u, v, "s", mfc="none", mec="magenta", ms=12, mew=1.6)
    for j in np.unique(A[A != NONE]):
        idx = np.flatnonzero((A == j) & (K != NONE))
        if not len(idx):
            continue
        k = K[idx]
        ax.text(np.median(assoc.px_u[k]), np.median(assoc.px_v[k]) - 12,
                f"{assoc.labels[j]} ({assoc.ids[j]}): {len(idx)}", fontsize=7, color="white",
                ha="center", clip_on=True,
                bbox=dict(facecolor=colour[int(j)], alpha=0.7, lw=0, pad=1.5))
    handles = [
        Line2D([], [], marker="o", ls="none", mfc="none", mec="w", label="segment point (closest surface pixel)"),
        Line2D([], [], color="w", label="azimuth offset to radar column"),
        Line2D([], [], marker="x", ls="none", color="red", label="rejected: cost above gate"),
        Line2D([], [], marker="+", ls="none", color="orange", label="no candidate segment"),
        Line2D([], [], marker="D", ls="none", mfc="none", mec="0.6",
               label=f"beyond {assoc.cfg.max_range:.0f} m radar range (excluded)"),
    ]
    if status is not None:
        handles.append(Line2D([], [], marker="s", ls="none", mfc="none", mec="magenta",
                              label="incorrect vs annotations"))
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.6)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")


def _assoc_title(sm, s):
    return (f"Association: {sm['n_assigned']}/{sm['n_in_range']} in-range points assigned "
            f"to {sm['n_segments_used']} segments, {sm['n_unassigned_rejected']} rejected, "
            f"{sm['n_unassigned_no_candidate']} without candidates, scale {s:.3f} "
            f"(median |dr| {sm['median_abs_range_residual_m']} m, "
            f"|daz| {sm['median_abs_azimuth_residual_deg']} deg)")


def render_association_overlay(image, assoc, out_path, status=None):
    """Image overlay only."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(16, 9.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    _, colour = _segment_colours(assoc.A)
    _draw_overlay(ax, assoc, image, colour, status)
    ax.set_title(_assoc_title(assoc.summary(), assoc.assoc_scale))
    fig.savefig(out_path, dpi=120)
    print(f"Saved: {out_path}")


def render_association_figure(image, assoc, out_path, seg_depth=None, lidar_scale=None,
                              max_depth=80.0, status=None):
    """Top: image overlay. Bottom: association cost against scale, radar-derived
    against predicted depth, per-point factors by segment (with segment factors
    and fallback if seg_depth is given)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    A, K, s = assoc.A, assoc.k_match, assoc.assoc_scale
    _, colour = _segment_colours(A)

    fig = Figure(figsize=(20, 12), layout="constrained")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.4, 1])

    ax = fig.add_subplot(gs[0, :])
    _draw_overlay(ax, assoc, image, colour, status)
    ax.set_title(_assoc_title(assoc.summary(), s))

    idx = np.flatnonzero((A != NONE) & (K != NONE) & np.isfinite(assoc.pair_s))
    D = assoc.px_d[K[idx]]
    f = assoc.pair_s[idx]
    cols = [colour[int(j)] for j in A[idx]]
    if seg_depth is not None and getattr(seg_depth, "global_factor", None) is not None:
        g_fac = seg_depth.global_factor
    else:
        g_fac = float(np.median(f)) if len(f) else None

    # Association cost against scale
    ax = fig.add_subplot(gs[1, 0])
    if assoc.grid_logJ is not None:
        ax.plot(assoc.grid_s, assoc.grid_logJ, color="k", lw=1)
        ax.set_xscale("log")
        ax.axvline(s, color="tab:red", label=f"association s = {s:.3f}")
        if g_fac is not None:
            ax.axvline(g_fac, color="tab:purple", ls="-.", label=f"median pair factor = {g_fac:.3f}")
        if lidar_scale is not None:
            ax.axvline(lidar_scale, color="tab:green", ls="--", label=f"LiDAR scale = {lidar_scale:.3f}")
        ax.set_xlabel("scale factor s")
        ax.set_ylabel("log J(s)")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "cost curve not computed\n(set cost_curve or fit_scale)",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
    ax.set_title("Association cost against scale")

    # Radar-derived against predicted depth
    ax = fig.add_subplot(gs[1, 1])
    if len(idx):
        ax.scatter(D, f * D, s=16, c=cols, edgecolors="k", lw=0.4, label="assigned pairs")
    dd = np.linspace(0.5, max_depth, 200)
    ax.plot(dd, dd, "k--", lw=1, label="z = D")
    if g_fac is not None:
        ax.plot(dd, g_fac * dd, color="tab:purple", lw=1.4, label=f"global factor {g_fac:.3f}")
    if lidar_scale is not None:
        ax.plot(dd, lidar_scale * dd, color="tab:green", ls="--", lw=1.2,
                label=f"LiDAR scale {lidar_scale:.3f}")
    ax.set_xlim(0, max_depth)
    ax.set_ylim(0, max_depth)
    ax.set_aspect("equal")
    ax.set_xlabel("predicted metric depth D at matched pixel (m)")
    ax.set_ylabel("radar-derived camera depth (m)")
    ax.legend(fontsize=7)
    ax.set_title("Radar against predicted depth")

    # Per-point factors by segment
    ax = fig.add_subplot(gs[1, 2])
    segs = sorted({int(j) for j in A[idx]})
    rng = np.random.default_rng(0)
    for x, j in enumerate(segs):
        fj = f[A[idx] == j]
        ax.scatter(x + rng.uniform(-0.15, 0.15, len(fj)), fj, s=16, color=colour[j],
                   edgecolors="k", lw=0.3)
        sid = int(assoc.ids[j])
        if seg_depth is not None and sid in seg_depth.factor_of:
            ax.plot([x - 0.3, x + 0.3], [seg_depth.factor_of[sid]] * 2, color="k", lw=2)
    ax.set_xticks(range(len(segs)))
    ax.set_xticklabels([f"{assoc.labels[j]} ({assoc.ids[j]})" for j in segs],
                       rotation=60, ha="right", fontsize=7)
    ax.axhline(1.0, color="0.7", lw=0.8)
    if seg_depth is not None:
        ax.axhline(seg_depth.fallback_factor, color="0.4", ls="--",
                   label=f"fallback {seg_depth.fallback_factor:.3f} ({seg_depth.fallback_method})")
        ax.legend(fontsize=8)
    ax.set_ylabel("per-point factor (true / predicted depth)")
    ax.set_title("Per-point factors (bars: segment factors)")

    fig.savefig(out_path, dpi=120)
    print(f"Saved: {out_path}")


def render_bev(assoc, out_path, lidar_uvz=None, boxes=None, max_range=60.0,
               seg_depth=None, max_seg_pixels=3000, seed=0):
    """Top-down view in the camera frame (X right, Z forward).

    Segment surfaces and segment points are scaled with the per-segment radar
    factors if seg_depth is given, otherwise with the association scale. Layers:
    LiDAR (grey), annotation footprints (dashed), segment surfaces (haze), radar
    points (filled circles) with azimuth tolerance arcs, segment points (hollow
    squares) joined to their radar point, unassigned and excluded points.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Polygon

    p, A, K, cam = assoc.proj, assoc.A, assoc.k_match, assoc.cam
    fac_col, s_name = _column_factors(assoc, seg_depth)
    fx, cx, W = cam.K[0, 0], cam.K[0, 2], cam.width
    k_left, k_right = -cx / fx, (W - cx) / fx
    half_w = max(abs(k_left), abs(k_right)) * max_range + 3.0
    used, colour = _segment_colours(np.arange(assoc.n))
    reason = assoc.unassigned_reason()
    rng = np.random.default_rng(seed)

    fig = Figure(figsize=(11, 10), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()

    for r in range(10, int(max_range) + 1, 10):
        ax.add_patch(Circle((0, 0), r, fill=False, ls=":", lw=0.5, color="0.7"))
        ax.text(0.5, r, f"{r} m", fontsize=7, color="0.5", va="bottom")
    for k in (k_left, k_right):
        ax.plot([0, k * max_range], [0, max_range], color="0.5", lw=0.8)
    ax.plot(0, 0, marker="^", color="k", ms=9, zorder=7)
    if assoc.cfg.depth_cutoff < max_range:
        ax.axhline(assoc.cfg.depth_cutoff, color="0.4", ls="-.", lw=0.8)
        ax.text(-half_w + 1, assoc.cfg.depth_cutoff + 0.5, "metric depth limit",
                fontsize=7, color="0.4")

    if lidar_uvz is not None:
        u, v, z = lidar_uvz
        ok = (z > 0) & (z <= max_range)
        ax.scatter((u[ok] - cx) * z[ok] / fx, z[ok], s=0.3, color="0.55",
                   alpha=0.5, lw=0, zorder=1)

    for b in boxes or []:
        xz = b["xz"]
        if xz[:, 1].max() < 0 or np.hypot(xz[:, 0], xz[:, 1]).min() > max_range:
            continue
        ax.add_patch(Polygon(xz, closed=True, fill=False, ec="k", ls="--", lw=0.9, zorder=2))
        ax.text(xz[:, 0].mean(), xz[:, 1].max() + 0.6, b["label"], fontsize=6,
                ha="center", clip_on=True, zorder=2)

    for j in used:
        rows, cols = np.nonzero((assoc.col_map == j) & np.isfinite(assoc.depth_core))
        if len(rows) > max_seg_pixels:
            keep = rng.choice(len(rows), max_seg_pixels, replace=False)
            rows, cols = rows[keep], cols[keep]
        d = fac_col[j] * assoc.depth_core[rows, cols]
        ax.scatter((cols - cx) * d / fx, d, s=1.5, color=colour[j], alpha=0.15, lw=0, zorder=2)

    out = ~p.in_image & np.isfinite(p.X) & np.isfinite(p.Z)
    ax.scatter(p.X[out], p.Z[out], s=5, color="0.75", zorder=3)
    far = reason == "beyond_range"
    ax.scatter(p.X[far], p.Z[far], marker="D", facecolors="none", edgecolors="0.6", s=18, zorder=3)

    arc_idx = np.flatnonzero(p.valid & ((A != NONE) | (reason == "rejected")))
    if len(arc_idx):
        arcs = [assoc.azimuth_arc(i, assoc.tau_az) for i in arc_idx]
        ax.add_collection(LineCollection(arcs, colors="0.35", lw=0.8, alpha=0.6, zorder=3))

    for key, mk, col in (("rejected", "x", "red"), ("no_candidate", "+", "orange")):
        sel = reason == key
        ax.scatter(p.X[sel], p.Z[sel], marker=mk, color=col, s=30, lw=1.3, zorder=5)

    idx = np.flatnonzero((A != NONE) & (K != NONE))
    if len(idx):
        j, k = A[idx], K[idx]
        d = fac_col[j] * assoc.px_d[k]
        xs = (assoc.px_u[k] - cx) * d / fx
        cols = [colour[int(q)] for q in j]
        segs = np.stack([np.c_[p.X[idx], p.Z[idx]], np.c_[xs, d]], axis=1)
        ax.add_collection(LineCollection(segs, colors=cols, lw=1.0, zorder=4))
        ax.scatter(xs, d, marker="s", facecolors="none", edgecolors=cols, s=22, lw=1.2, zorder=5)
        ax.scatter(p.X[idx], p.Z[idx], marker="o", c=cols, edgecolors="k", lw=0.4, s=28, zorder=6)
        for jj in np.unique(j):
            kk = idx[j == jj]
            ax.text(np.median(p.X[kk]), np.median(p.Z[kk]) + 1.2,
                    f"{assoc.labels[jj]} ({assoc.ids[jj]}): {len(kk)}", fontsize=7,
                    color="white", ha="center", clip_on=True, zorder=8,
                    bbox=dict(facecolor=colour[int(jj)], alpha=0.75, lw=0, pad=1.2))

    handles = [
        Line2D([], [], marker="o", ls="none", mfc="tab:blue", mec="k", label="radar point (assigned)"),
        Line2D([], [], color="0.35", label=f"azimuth tolerance ±{assoc.cfg.tau_az_deg}°"),
        Line2D([], [], marker="s", ls="none", mfc="none", mec="tab:blue", label="segment point (closest surface)"),
        Line2D([], [], marker="x", ls="none", color="red", label="rejected: cost above gate"),
        Line2D([], [], marker="+", ls="none", color="orange", label="no candidate segment"),
        Line2D([], [], marker="D", ls="none", mfc="none", mec="0.6", label="beyond depth limit"),
        Line2D([], [], marker=".", ls="none", color="0.75", label="radar outside image"),
    ]
    if lidar_uvz is not None:
        handles.append(Line2D([], [], marker=".", ls="none", color="0.55", label="LiDAR"))
    if boxes:
        handles.append(Line2D([], [], color="k", ls="--", label="annotation box"))
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.85)

    sm = assoc.summary()
    ax.set_title(f"Bird's-eye view (camera frame), surfaces with {s_name}: "
                 f"{sm['n_assigned']} assigned, {sm['n_unassigned_rejected']} rejected")
    ax.set_xlim(-half_w, half_w)
    ax.set_ylim(-3, max_range)
    ax.set_aspect("equal")
    ax.set_xlabel("X, lateral (m, right positive)")
    ax.set_ylabel("Z, forward depth (m)")
    ax.grid(alpha=0.2)
    fig.savefig(out_path, dpi=130)
    print(f"Saved: {out_path}")
