"""
global_align.py
---------------
Global alignment of the predicted metric depth with projected radar depth,
done once per frame before the radar association. Follows the global
alignment (GA) stage of RadarCam-Depth (Li et al., 2024, Sec. III-B):

    d_ga = s_g * d_m + t_g        (in depth or inverse-depth space)

Radar depth: camera depth of each raw radar point projected at zero elevation.
Predicted depth: median of the valid metric depth in a small window around the
projected pixel (sky and other excluded segments removed).

Methods
  off     no alignment
  var     per-frame scale only: s_g = median(z / d), the root of
          sum_i sign(log(s d_i / z_i)) = 0
  const   one fixed scale for all frames (the paper uses the mean per-frame
          scale over the training set)
  ls      per-frame scale and shift by linear least squares
  ransac  ls with RANSAC outlier rejection: samples of 5 points, inlier if
          |d_ga - z| < tol_m (depth space) or |1/d_ga - 1/z| < tol_inv
          (inverse space); the first model with > inlier_ratio inliers is
          taken, else the best after iters iterations; refitted on its inliers

Guards: at least min_points samples, positive scale, effective factor
d_ga / d_m within scale_bounds over check_range. A rejected shift falls back
to the scale-only estimate, a rejected scale to no alignment.
"""

from dataclasses import dataclass

import numpy as np

from .radar_association import project_radar

GA_METHODS = ("off", "var", "const", "ls", "ransac")
GA_SPACES = ("depth", "inverse")


def _r(x, nd):
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


@dataclass(frozen=True)
class GlobalAlignment:
    method: str = "off"
    space: str = "depth"
    scale: float = 1.0
    shift: float = 0.0          # metres (depth space) or 1/m (inverse space)
    n_points: int = 0
    n_inliers: int = 0
    iterations: int = 0
    note: str = ""

    def apply(self, d):
        d = np.asarray(d, dtype=float)
        if self.method == "off":
            return d.copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.space == "inverse":
                inv = self.scale / d + self.shift
                out = np.where(inv > 0, 1.0 / inv, np.nan)
            else:
                out = self.scale * d + self.shift
                out = np.where(out > 0, out, np.nan)
        return np.where(np.isfinite(d) & (d > 0), out, np.nan)

    def factor(self, d):
        d = np.asarray(d, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.apply(d) / d

    def to_dict(self):
        return {"method": self.method, "space": self.space,
                "scale": _r(self.scale, 4),
                "shift": _r(self.shift, 5 if self.space == "inverse" else 3),
                "n_points": self.n_points, "n_inliers": self.n_inliers,
                "iterations": self.iterations, "note": self.note,
                "factor_at_m": {f"{x:g}": _r(self.factor(x), 3) for x in (5, 10, 20, 40)}}


def radar_samples(pts, cam, depth, cfg, window=2, exclude=None, min_depth=1.0):
    """(predicted depth, radar camera depth, point indices) for raw radar points
    projected at zero elevation onto valid, non-excluded depth pixels."""
    p = project_radar(pts, cam, cfg)
    H, W = depth.shape
    dep = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    if exclude is not None:
        dep = np.where(exclude, np.nan, dep)
    ok = p.valid & (p.u0 >= 0) & (p.v0 >= 0) & np.isfinite(p.Z) & (p.Z > min_depth)
    D = np.full(len(p.Z), np.nan)
    for i in np.flatnonzero(ok):
        r0, r1 = max(p.v0[i] - window, 0), min(p.v0[i] + window + 1, H)
        c0, c1 = max(p.u0[i] - window, 0), min(p.u0[i] + window + 1, W)
        patch = dep[r0:r1, c0:c1]
        if np.isfinite(patch).any():
            D[i] = np.nanmedian(patch)
    keep = ok & np.isfinite(D)
    return D[keep], p.Z[keep].astype(float), np.flatnonzero(keep)


def _ls(D, Z, space):
    x, y = (1.0 / D, 1.0 / Z) if space == "inverse" else (D, Z)
    A = np.stack([x, np.ones_like(x)], axis=1)
    (s, t), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(s), float(t)


def _scale_only(D, Z, space):
    return float(np.median(D / Z)) if space == "inverse" else float(np.median(Z / D))


def _inliers(g, D, Z, tol_m, tol_inv):
    a = g.apply(D)
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.abs(1.0 / a - 1.0 / Z) if g.space == "inverse" else np.abs(a - Z)
    return np.isfinite(err) & (err < (tol_inv if g.space == "inverse" else tol_m))


def _ransac(D, Z, space, sample, iters, ratio, tol_m, tol_inv, seed):
    rng = np.random.default_rng(seed)
    k = min(sample, len(D))
    best, it = None, 0
    for it in range(1, iters + 1):
        idx = rng.choice(len(D), k, replace=False)
        s, t = _ls(D[idx], Z[idx], space)
        if s <= 0:
            continue
        inl = _inliers(GlobalAlignment("ransac", space, s, t), D, Z, tol_m, tol_inv)
        if best is None or inl.mean() > best[0]:
            best = (float(inl.mean()), s, t, inl)
        if best[0] >= ratio:
            break
    if best is None:
        return None
    _, s, t, inl = best
    if inl.sum() >= 2:
        s, t = _ls(D[inl], Z[inl], space)
        inl = _inliers(GlobalAlignment("ransac", space, s, t), D, Z, tol_m, tol_inv)
    return s, t, inl, it


def _plausible(g, bounds, check_range):
    if g.scale <= 0:
        return False
    f = g.factor(np.asarray(check_range, dtype=float))
    return bool(np.all(np.isfinite(f)) and np.all(f >= bounds[0]) and np.all(f <= bounds[1]))


def fit_global_alignment(D, Z, method, space="depth", const_scale=None, min_points=5,
                         scale_bounds=(0.3, 3.0), check_range=(2.0, 80.0),
                         sample=5, iters=400, inlier_ratio=0.9, tol_m=6.0, tol_inv=0.015,
                         seed=0):
    """Global scale (and shift) aligning predicted depth D with radar depth Z."""
    if method not in GA_METHODS:
        raise ValueError(f"unknown global alignment method {method!r}")
    if space not in GA_SPACES:
        raise ValueError(f"unknown alignment space {space!r}")
    D, Z = np.asarray(D, dtype=float), np.asarray(Z, dtype=float)
    n = len(D)
    if method == "off":
        return GlobalAlignment(n_points=n)
    if method == "const":
        if const_scale is None:
            raise ValueError("global alignment 'const' needs const_scale")
        return GlobalAlignment("const", space, float(const_scale), 0.0, n, n)
    if n < min_points:
        return GlobalAlignment(n_points=n, note=f"{n} radar samples < {min_points}: not aligned")

    s0, note, it = _scale_only(D, Z, space), "", 0
    inl = np.ones(n, dtype=bool)
    if method == "var":
        s, t = s0, 0.0
    elif method == "ls":
        s, t = _ls(D, Z, space)
    else:
        res = _ransac(D, Z, space, sample, iters, inlier_ratio, tol_m, tol_inv, seed)
        if res is None:
            s, t, note = s0, 0.0, "RANSAC found no positive scale; scale only"
        else:
            s, t, inl, it = res

    g = GlobalAlignment(method, space, s, t, n, int(inl.sum()), it, note)
    if _plausible(g, scale_bounds, check_range):
        return g
    g = GlobalAlignment(method, space, s0, 0.0, n, n, it,
                        "fit implausible (factor outside bounds); scale only")
    if _plausible(g, scale_bounds, check_range):
        return g
    return GlobalAlignment(n_points=n, note=f"scale {s0:.3f} outside bounds: not aligned")


def alignment_residuals(g, D, Z):
    """Median relative residual of the radar samples before and after alignment."""
    if not len(D):
        return {}
    a = g.apply(D)
    ok = np.isfinite(a)
    return {"rel_residual_before": _r(np.median(np.abs(D - Z) / Z), 4),
            "rel_residual_after": _r(np.median(np.abs(a[ok] - Z[ok]) / Z[ok]), 4)
            if ok.any() else None}
