"""
radar_consensus.py
------------------
Scale-free radar-to-segment association by consensus.

No external depth scale and no per-point metric depth comparison. The
assignments are scored by whether the assigned points, taken together, follow
one affine relationship between image closeness and radar inverse depth:

    c ≈ a / Z + b,  a > 0,  with (a, b) profiled out (fitted to the inliers).

    E(A) = min_{a>0,b} sum_i rho_i(A_i; a, b) + sum_j C_j(A) + sum_(i,k) phi_ik(A)

rho_i   -log sum_s pi_s exp(-r_s^2 / 2) over the point's arc samples on its
        segment, r_s the residual from the common line in closeness units;
        unassigned points cost a constant null_cost (MSAC).
        The residual sum of squares of the fitted line equals a sum over all
        pairs of (closeness gap, inverse-range gap), so the term depends only
        on relative relationships.
C_j     extent consistency (geometric, from the parent class).
phi_ik  ordinal consistency (from the parent class).

Optimisation: RANSAC over minimal pairs to find an initial line, then ICM over
assignments alternated with robust refits of (a, b) accepted only if E falls.
Unassigned points are labelled occluded or clutter afterwards using the
fitted line. Yaw corrections are not searched.

Contents:
  * ConsensusConfig       AssocConfig plus consensus settings.
  * ConsensusAssociator   Drop-in replacement for RadarSegmentAssociator.
"""

from dataclasses import dataclass, replace

import numpy as np

from ..config import AssocConfig
from ..depth_scale import fit_affine_inverse
from .radar_association import Params, RadarSegmentAssociator

INFEASIBLE = 1e6


@dataclass
class ConsensusConfig(AssocConfig):
    sigma_c: float = 0.015            # depth-map noise in closeness units
    null_cost: float = 3.0            # kappa: cost of leaving a point unassigned (nats)
    ransac_iters: int = 400
    min_support: int = 5              # inliers needed to refit the line
    min_inv_spread: float = 0.004     # std of 1/Z over inliers (1/m) for a usable slope
    refine_iters: int = 20
    occluded_frac: float = 0.5        # share of arc behind nearer surfaces -> occluded
    fit_yaw: bool = False             # not searched by the consensus optimiser
    fit_depth_scale: bool = False     # the scale is profiled, not refined separately


class ConsensusAssociator(RadarSegmentAssociator):
    def __init__(self, pts, cam, seg_map, closeness, results, cfg=None):
        cfg = cfg or ConsensusConfig()
        super().__init__(pts, cam, seg_map, closeness, results,
                         Params(1.0, 0.0, cfg.sigma_inv_init), cfg)
        g = self.geo0 = self._geometry({})
        self.col = np.where(g["valid"], self.col_map[g["v"], g["u"]], -1)
        self.cs = self.closeness_assoc[g["v"], g["u"]].astype(float)
        self.usable = g["valid"] & (self.col >= 0) & np.isfinite(self.cs)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.inv = np.where(self.usable, 1.0 / g["Z"], np.nan)

        # Representative (x, c) per (point, segment) for RANSAC
        N = len(pts)
        self.rep_x = np.full((N, self.M), np.nan)
        self.rep_c = np.full((N, self.M), np.nan)
        cs0, inv0 = np.nan_to_num(self.cs), np.nan_to_num(self.inv)
        for j in self.cand_idx:
            w = np.where(self.usable & (self.col == j), g["prior"], 0.0)
            ws = w.sum(1)
            ok = ws > 0
            self.rep_c[ok, j] = (w * cs0).sum(1)[ok] / ws[ok]
            self.rep_x[ok, j] = (w * inv0).sum(1)[ok] / ws[ok]

    # ---------------- consensus costs for a given line ---------------- #
    def _costs(self, a, b):
        cfg, g, N = self.cfg, self.geo0, len(self.pts)
        sd = np.sqrt(cfg.sigma_c ** 2 + (a * cfg.sigma_range * np.nan_to_num(self.inv) ** 2) ** 2)
        with np.errstate(invalid="ignore", over="ignore"):
            r = (self.cs - a * self.inv - b) / sd
            lik = np.where(self.usable, g["prior"] * np.exp(-0.5 * r ** 2), 0.0)

        U = np.full((N, self.M + 2), INFEASIBLE)
        best = np.zeros((N, self.M + 2), dtype=int)
        for j in self.cand_idx:
            lj = np.where(self.col == j, lik, 0.0)
            s = lj.sum(1)
            reach = (self.usable & (self.col == j)).any(1)
            U[:, j] = np.where(reach, -np.log(np.maximum(s, 1e-300)), INFEASIBLE)
            best[:, j] = lj.argmax(1)
        U[:, self.CLUTTER] = cfg.null_cost
        U[:, self.OCCLUDED] = cfg.null_cost + 1e-3     # split from clutter after fitting
        return U, best

    def _line_energy(self, a, b):
        U, _ = self._costs(a, b)
        return float(U.min(1).sum())

    # ---------------- initialisation ---------------- #
    def _ransac(self):
        cand = np.argwhere(np.isfinite(self.rep_c))           # (point, segment) pairs
        if len(cand) < 2:
            return None
        best = None
        for _ in range(self.cfg.ransac_iters):
            p, q = cand[self.rng.choice(len(cand), 2, replace=False)]
            if p[0] == q[0]:
                continue
            x1, c1 = self.rep_x[p[0], p[1]], self.rep_c[p[0], p[1]]
            x2, c2 = self.rep_x[q[0], q[1]], self.rep_c[q[0], q[1]]
            if abs(x1 - x2) < 1e-4:
                continue
            a = (c1 - c2) / (x1 - x2)
            if a <= 0:
                continue
            b = c1 - a * x1
            e = self._line_energy(a, b)
            if best is None or e < best[0]:
                best = (e, a, b)
        return best

    def _refit(self, A, best):
        cfg = self.cfg
        sel = np.nonzero(A < self.M)[0]
        if len(sel) < cfg.min_support:
            return None
        s = best[sel, A[sel]]
        c, x = self.cs[sel, s], self.inv[sel, s]
        ok = np.isfinite(c) & np.isfinite(x) & (x > 0)
        if ok.sum() < cfg.min_support or np.std(x[ok]) < cfg.min_inv_spread:
            return None
        a, b = fit_affine_inverse(c[ok], 1.0 / x[ok])
        return (a, b) if a > 0 else None

    # ---------------- main loop ---------------- #
    def optimise(self, verbose=True):
        cfg, geo = self.cfg, self.geo0
        if len(self.pts) == 0 or len(self.cand_idx) == 0:
            raise ValueError("Need at least one radar point and one candidate segment.")
        init = self._ransac()
        if init is None:
            raise ValueError("No positive-slope consensus line found.")
        _, a, b = init
        self.params = Params(a, b, cfg.sigma_inv_init)

        self._build_pairs(geo)
        chyp = RadarSegmentAssociator._unary(self, self.params, geo)[1]["chyp"]
        extra = {"chyp": chyp}

        U, best = self._costs(a, b)
        A = U.argmin(1)
        self.A_init = A.copy()
        self.ordinal_init = self.ordinal_stats(A, chyp)
        E, parts = self.energy(A, U, geo, self.params, extra)
        history = [dict(iter=0, energy=E, a=a, b=b, **parts)]

        stop = "max_iter"
        for it in range(1, cfg.refine_iters + 1):
            E_prev = E
            A, sweeps, moves = self._icm(A, U, geo, chyp)
            E, parts = self.energy(A, U, geo, self.params, extra)

            accepted = False
            fit = self._refit(A, best)
            if fit:
                U2, best2 = self._costs(*fit)
                p2 = replace(self.params, a=fit[0], b=fit[1])
                E2, parts2 = self.energy(A, U2, geo, p2, extra)
                if E2 < E - 1e-9:
                    U, best, self.params, E, parts = U2, best2, p2, E2, parts2
                    accepted = True

            history.append(dict(iter=it, energy=E, a=self.params.a, b=self.params.b,
                                **parts, point_moves=moves, refit=accepted,
                                decrease=E_prev - E))
            if verbose:
                print(f"  iter {it:2d}: E={E:9.2f} (-{E_prev - E:.3f})  moves {moves:3d}  "
                      f"inliers {(A < self.M).sum():3d}  a={self.params.a:.4f} "
                      f"b={self.params.b:.4f}  refit {'yes' if accepted else '-'}")
            if moves == 0 and not accepted:
                stop = "converged"
                break

        # Split unassigned points into occluded / clutter using the fitted line
        ext = RadarSegmentAssociator._unary(self, self.params, geo)[1]
        D, Z = ext["D"], geo["Z"]
        margin = np.maximum(cfg.occlusion_abs, cfg.occlusion_rel * Z)
        occ = geo["valid"] & np.isfinite(D) & (D < Z - margin)
        occ_mass = np.where(occ, geo["prior"], 0.0).sum(1)
        null = A >= self.M
        A = np.where(null, np.where(occ_mass > cfg.occluded_frac, self.OCCLUDED, self.CLUTTER), A)
        U[:, self.OCCLUDED] = np.where(occ_mass > cfg.occluded_frac,
                                       cfg.null_cost - 1e-3, cfg.null_cost + 1e-3)

        inl = np.nonzero(A < self.M)[0]
        x_in = self.inv[inl, best[inl, A[inl]]] if len(inl) else np.zeros(0)
        self.scale_identifiable = bool(len(inl) >= cfg.min_support
                                       and np.nanstd(x_in) >= cfg.min_inv_spread)

        self.stop_reason, self.history = stop, history
        self.A, self.U, self.geo = A, U, geo
        self.extra = dict(ext, best=best, chyp=chyp)
        self.post, self.entropy = self._posteriors(A, U, geo, chyp)
        return self.summary()

    def summary(self):
        s = super().summary()
        s["objective"] = "consensus" + s["objective"][len("depth"):]
        s["scale_identifiable"] = getattr(self, "scale_identifiable", None)
        return s
