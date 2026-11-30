"""
segment_split.py
----------------
Splits fused stuff segments (e.g. building) into separate segments after the
panoptic segmentation, before compute_segment_depths and the radar association.

  split_components   connected components in the image
  split_by_depth     components separated by depth discontinuities, then
                     adjacent parts with similar median depth merged again
  split_depth_bands  optional: cut remaining segments into depth ranges
  split_segments     dispatcher
"""

import numpy as np
from scipy import ndimage


def _new_entry(s, new_id):
    return {**s, "id": int(new_id), "was_fused": False}


def _targets(segments_info, id2label, labels):
    labels = {l.lower() for l in labels}
    return [s for s in segments_info if id2label[s["label_id"]].lower() in labels]


def split_components(seg_map, segments_info, id2label, labels, min_pixels=500):
    """Each connected component of a target segment with at least min_pixels
    pixels becomes its own segment. Smaller pieces keep the original ID."""
    seg, info = seg_map.copy(), list(segments_info)
    next_id = int(seg_map.max()) + 1
    for s in _targets(segments_info, id2label, labels):
        lab, n = ndimage.label(seg_map == s["id"])
        if n <= 1:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        for c in np.argsort(sizes)[::-1][1:]:            # largest keeps the original ID
            if sizes[c] >= min_pixels:
                seg[lab == c + 1] = next_id
                info.append(_new_entry(s, next_id))
                next_id += 1
    return seg, info


def split_by_depth(seg_map, segments_info, id2label, depth, valid, labels,
                   edge_thresh=0.08, min_pixels=500, merge_tol=0.15):
    """Components separated by depth edges (relative depth change per pixel >
    edge_thresh). Edge and small-piece pixels go to the nearest large part.
    Adjacent parts whose median depths differ by less than merge_tol are merged."""
    d = np.where(valid & np.isfinite(depth) & (depth > 0), depth, np.nan)
    L = np.log(np.nan_to_num(d, nan=1.0)).astype(np.float32)
    gy, gx = np.gradient(L)
    edge = (np.hypot(gx, gy) > edge_thresh) | ~np.isfinite(d)

    seg, info = seg_map.copy(), list(segments_info)
    next_id = int(seg_map.max()) + 1
    for s in _targets(segments_info, id2label, labels):
        mask = seg_map == s["id"]
        lab, n = ndimage.label(mask & ~edge)
        if n <= 1:
            continue
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        big = [c for c in range(1, n + 1) if sizes[c] >= min_pixels]
        if len(big) <= 1:
            continue

        # Every pixel of the segment to its nearest large part
        r0, r1 = np.flatnonzero(mask.any(1))[[0, -1]]
        c0, c1 = np.flatnonzero(mask.any(0))[[0, -1]]
        win = (slice(r0, r1 + 1), slice(c0, c1 + 1))
        lw, mw = lab[win], mask[win]
        seeds = np.isin(lw, big)
        _, (ri, ci) = ndimage.distance_transform_edt(~seeds, return_indices=True)
        lw = np.where(mw, lw[ri, ci], 0)

        # Merge adjacent parts with similar median depth (union-find)
        med = {c: np.nanmedian(d[win][lw == c]) for c in big}
        parent = {c: c for c in big}

        def root(c):
            while parent[c] != c:
                c = parent[c]
            return c

        for c in big:
            ring = ndimage.binary_dilation(lw == c) & mw & (lw != c)
            for o in np.unique(lw[ring]):
                if o in med and np.isfinite(med[c]) and np.isfinite(med[o]) \
                        and abs(med[c] - med[o]) / min(med[c], med[o]) < merge_tol:
                    parent[root(o)] = root(c)

        groups = {}
        for c in big:
            groups.setdefault(root(c), []).append(c)
        groups = sorted(groups.values(), key=lambda g: -sum(sizes[c] for c in g))
        sw = seg[win]
        for g in groups[1:]:                             # largest group keeps the ID
            sw[np.isin(lw, g)] = next_id
            info.append(_new_entry(s, next_id))
            next_id += 1
    return seg, info


def split_depth_bands(seg_map, segments_info, id2label, depth, valid, labels,
                      edges=(10.0, 20.0, 40.0), min_pixels=500):
    """Cut target segments into depth ranges. Bands smaller than min_pixels
    stay with the original ID."""
    seg, info = seg_map.copy(), list(segments_info)
    next_id = int(seg_map.max()) + 1
    band = np.digitize(np.where(valid & np.isfinite(depth), depth, np.inf), edges)
    for s in _targets(info, id2label, labels):          # includes parts from earlier splits
        mask = seg == s["id"]
        b = band[mask]
        counts = np.bincount(b, minlength=len(edges) + 2)
        keep = int(np.argmax(counts))
        for k in np.flatnonzero(counts >= min_pixels):
            if k == keep:
                continue
            seg[mask & (band == k)] = next_id
            info.append(_new_entry(s, next_id))
            next_id += 1
    return seg, info


def split_segments(pred, id2label, mode, labels=("building",), bands=False, **kw):
    """mode: off | components | depth. Returns (seg_map, segments_info)."""
    seg, info = pred["seg_map"], pred["segments_info"]
    if mode == "components":
        seg, info = split_components(seg, info, id2label, labels,
                                     kw.get("min_pixels", 500))
    elif mode == "depth":
        if pred["metric_depth"] is None:
            raise ValueError("--split-stuff depth needs metric depth")
        seg, info = split_by_depth(seg, info, id2label, pred["metric_depth"],
                                   pred["metric_valid"], labels, **kw)
    elif mode != "off":
        raise ValueError(f"unknown split mode {mode!r}")
    if bands and pred["metric_depth"] is not None:
        seg, info = split_depth_bands(seg, info, id2label, pred["metric_depth"],
                                      pred["metric_valid"], labels,
                                      min_pixels=kw.get("min_pixels", 500))
    return seg, info
