"""
assignment_eval.py
------------------
Scores a CostMatrixAssociator against nuScenes 3D box annotations.

Ground truth per radar point (zero-elevation position, camera-time ego frame):
  segment column j   inside a box (inflated by pos_margin) whose projected
                     convex hull matches a compatible candidate segment
  GT_UNMATCHED       inside a box, but no compatible segment matched
                     (segmentation miss or no equivalent Cityscapes class)
  GT_BACKGROUND      outside every box inflated by neg_margin
  GT_IGNORE          between pos_margin and neg_margin of a box (ambiguous)
Only cost-matrix rows (in the image and within the range limits) are scored.

Methods scored:
  naive           segment under the zero-elevation projection pixel
  cost_matrix     assignment at the association scale
  unscaled        assignment at scale_init (only when fit_scale is true)
  seg_depth       re-assignment with the range tolerance used by segment_depth.py
                  (only when seg_range_factor != 1)

Functions: point_ground_truth, evaluate_assignment, summarise_counts,
           annotation_footprints
"""

import numpy as np
from nuscenes.utils.geometry_utils import view_points
from PIL import Image, ImageDraw
from pyquaternion import Quaternion

from ..config import EXTENT

GT_BACKGROUND, GT_UNMATCHED, GT_IGNORE = -1, -2, -3

NUSC_TO_CITYSCAPES = {
    "vehicle.car": {"car"},
    "vehicle.truck": {"truck", "car"},
    "vehicle.trailer": {"truck", "car"},
    "vehicle.construction": {"truck", "car"},
    "vehicle.bus": {"bus", "truck"},
    "vehicle.emergency": {"car", "truck"},
    "vehicle.motorcycle": {"motorcycle", "rider"},
    "vehicle.bicycle": {"bicycle", "rider"},
    "human.pedestrian": {"person", "rider"},
    "movable_object.barrier": {"fence", "wall"},
    "static_object.bicycle_rack": {"bicycle", "fence"},
}


def compatible_labels(name):
    best = max((p for p in NUSC_TO_CITYSCAPES if name.startswith(p)), key=len, default="")
    return NUSC_TO_CITYSCAPES.get(best, set())


def _convex_hull(pts):
    pts = sorted(map(tuple, pts))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return lower[:-1] + upper[:-1]


def _hull_mask(corners_cam, K, H, W):
    c = corners_cam[:, corners_cam[2] > 0.5]
    if c.shape[1] < 3:
        return None
    hull = _convex_hull(view_points(c, K, normalize=True)[:2].T)
    if len(hull) < 3:
        return None
    img = Image.new("1", (W, H), 0)
    ImageDraw.Draw(img).polygon([(float(x), float(y)) for x, y in hull], fill=1)
    mask = np.asarray(img, dtype=bool)
    return mask if mask.any() else None


def _in_footprint(xy, box, margin):
    yaw = box.orientation.yaw_pitch_roll[0]
    q = xy - box.center[:2]
    lx = np.cos(yaw) * q[:, 0] + np.sin(yaw) * q[:, 1]
    ly = -np.sin(yaw) * q[:, 0] + np.cos(yaw) * q[:, 1]
    w, l, _ = box.wlh
    return (np.abs(lx) <= l / 2 + margin) & (np.abs(ly) <= w / 2 + margin)


def _sensor_records(nusc, cam_token):
    cam_rec = nusc.get("sample_data", cam_token)
    c_cal = nusc.get("calibrated_sensor", cam_rec["calibrated_sensor_token"])
    c_ego = nusc.get("ego_pose", cam_rec["ego_pose_token"])
    return c_cal, c_ego


def point_ground_truth(nusc, sample_token, cam_token, assoc, pos_margin=1.0,
                       neg_margin=2.5, min_seg_frac=0.5, min_hull_frac=0.3):
    """Returns (gt per point, object columns, box statistics)."""
    c_cal, c_ego = _sensor_records(nusc, cam_token)
    H, W = assoc.seg_map.shape
    xy = assoc.proj.xy_ego
    masks = {j: assoc.seg_map == assoc.ids[j] for j in range(assoc.n)}
    sizes = {j: max(int(m.sum()), 1) for j, m in masks.items()}

    boxes, pairs = [], []
    for ann in nusc.get("sample", sample_token)["anns"]:
        box = nusc.get_box(ann)
        box.translate(-np.array(c_ego["translation"]))
        box.rotate(Quaternion(c_ego["rotation"]).inverse)          # camera-time ego frame
        in_neg = _in_footprint(xy, box, neg_margin)
        if not in_neg.any():
            continue
        k = len(boxes)
        boxes.append(dict(dist=float(np.linalg.norm(box.center[:2])),
                          in_pos=_in_footprint(xy, box, pos_margin), in_neg=in_neg, seg=-1))
        labels = compatible_labels(box.name)
        if not labels:
            continue
        cbox = box.copy()
        cbox.translate(-np.array(c_cal["translation"]))
        cbox.rotate(Quaternion(c_cal["rotation"]).inverse)         # camera frame
        hull = _hull_mask(cbox.corners(), assoc.cam.K, H, W)
        if hull is None:
            continue
        area = int(hull.sum())
        for j in range(assoc.n):
            lab = assoc.labels[j]
            if lab not in labels:
                continue
            inter = int((masks[j] & hull).sum())
            if inter and (inter / sizes[j] >= min_seg_frac if lab in EXTENT
                          else inter / area >= min_hull_frac):
                pairs.append((inter, k, j))

    taken = set()
    for _, k, j in sorted(pairs, reverse=True):          # largest overlap first
        if boxes[k]["seg"] >= 0 or (assoc.labels[j] in EXTENT and j in taken):
            continue
        boxes[k]["seg"] = j
        taken.add(j)

    gt = np.full(len(xy), GT_BACKGROUND)
    for b in boxes:
        gt[b["in_neg"]] = GT_IGNORE
    for b in sorted(boxes, key=lambda b: -b["dist"]):    # nearer boxes win
        gt[b["in_pos"]] = b["seg"] if b["seg"] >= 0 else GT_UNMATCHED

    obj_cols = {j for j in range(assoc.n) if assoc.labels[j] in EXTENT}
    obj_cols |= {b["seg"] for b in boxes if b["seg"] >= 0}
    stats = {"boxes_near_radar": len(boxes),
             "boxes_matched": int(sum(b["seg"] >= 0 for b in boxes))}
    return gt, np.array(sorted(obj_cols), dtype=int), stats


def _counts(A, gt, valid, obj_cols):
    pos = valid & (gt >= 0)
    obj = valid & np.isin(A, obj_cols)
    scored = valid & (gt != GT_IGNORE) & (gt != GT_UNMATCHED)
    return {"n_pos": int(pos.sum()),
            "tp": int(np.sum(A[pos] == gt[pos])),
            "n_obj_assigned": int(np.sum(obj & scored)),
            "n_obj_correct": int(np.sum(obj & pos & (A == gt))),
            "n_bg": int(np.sum(valid & (gt == GT_BACKGROUND))),
            "bg_to_obj": int(np.sum(obj & (gt == GT_BACKGROUND))),
            "n_unmatched": int(np.sum(valid & (gt == GT_UNMATCHED)))}


def evaluate_assignment(nusc, sample_token, cam_token, assoc, return_gt=False, **kwargs):
    """Returns the report, or (report, gt, obj_cols) if return_gt."""
    gt, obj_cols, stats = point_ground_truth(nusc, sample_token, cam_token, assoc, **kwargs)
    methods = {"naive": assoc.naive_assignment(), "cost_matrix": assoc.A}
    if assoc.cfg.fit_scale and getattr(assoc, "A_unscaled", None) is not None:
        methods["unscaled"] = assoc.A_unscaled
    rf = float(getattr(assoc.cfg, "seg_range_factor", 1.0))
    if rf != 1.0:                                   # assignment used for the dense depth
        methods["seg_depth"] = assoc.assign_pixels(assoc.assoc_scale, rf)[0]
    flat = {}
    for name, A in methods.items():
        for key, val in _counts(A, gt, assoc.proj.valid, obj_cols).items():
            flat[f"{name}/{key}"] = val
    report = {**stats, "counts": flat, "metrics": summarise_counts(flat)}
    return (report, gt, obj_cols) if return_gt else report


def assignment_status(A, gt, obj_cols, valid):
    """Per point: correct / incorrect / unverified (assigned), missed (unassigned
    but on a matched object), unassigned, or outside (not a cost-matrix row)."""
    st = np.full(len(A), "outside", dtype=object)
    st[valid] = "unassigned"
    asg = valid & (A >= 0)
    st[asg] = "unverified"
    pos = asg & (gt >= 0)
    st[pos & (A == gt)] = "correct"
    st[pos & (A != gt)] = "incorrect"
    st[asg & (gt == GT_BACKGROUND) & np.isin(A, obj_cols)] = "incorrect"
    st[valid & (A < 0) & (gt >= 0)] = "missed"
    return st


def summarise_counts(counts):
    def ratio(a, b):
        return round(a / b, 3) if b else None

    out = {}
    for m in dict.fromkeys(k.split("/", 1)[0] for k in counts):
        c = {k.split("/", 1)[1]: v for k, v in counts.items() if k.startswith(m + "/")}
        out[m] = {"recall": ratio(c["tp"], c["n_pos"]),
                  "precision": ratio(c["n_obj_correct"], c["n_obj_assigned"]),
                  "false_object_rate": ratio(c["bg_to_obj"], c["n_bg"]),
                  "n_pos": c["n_pos"], "n_unmatched": c["n_unmatched"]}
    return out


def annotation_footprints(nusc, sample_token, cam_token):
    """Ground footprints of annotated boxes in the camera frame, as (4, 2) X-Z arrays."""
    c_cal, c_ego = _sensor_records(nusc, cam_token)
    out = []
    for ann in nusc.get("sample", sample_token)["anns"]:
        box = nusc.get_box(ann)
        box.translate(-np.array(c_ego["translation"]))
        box.rotate(Quaternion(c_ego["rotation"]).inverse)
        box.translate(-np.array(c_cal["translation"]))
        box.rotate(Quaternion(c_cal["rotation"]).inverse)
        bc = box.bottom_corners()                       # (3, 4) in camera frame
        out.append({"label": box.name.split(".")[-1], "xz": bc[[0, 2]].T})
    return out
