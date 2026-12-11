"""
config.py
---------
Central configuration for the segdepth package. Contains values only, no logic.

Contents:
  * Default Hugging Face model IDs (segmentation, relative depth, metric depth)
    and the local model directory.
  * METRIC_SATURATION: fraction of a metric model's max_depth above which its
    output is treated as invalid (sky / beyond range).
  * RADAR_MAX_RANGE, METRIC_MAX_DEPTH: sensor and model range limits.
  * Dataset-specific "stuff" classes, used to fuse stuff regions during
    panoptic post-processing and to label segments as stuff or thing.
  * RADAR_IGNORE: classes that are never candidate segments for radar points.
  * EXTENT: approximate maximum length of 'thing' classes (used by evaluation).
  * AssocConfig: settings for the range-azimuth radar association and the
    depth correction fitted from it.
"""

from dataclasses import dataclass

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
MASK2FORMER_SEG_MODEL_ID = "facebook/mask2former-swin-large-cityscapes-panoptic"
SEG_MODEL_ID = "shi-labs/oneformer_cityscapes_swin_large"
SEG_MODEL_TYPE = "oneformer"
SEG_MODEL_TYPES = ("mask2former", "oneformer")
SEG_MODEL_IDS = {
    "mask2former": MASK2FORMER_SEG_MODEL_ID,
    "oneformer": SEG_MODEL_ID,
}
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"            # relative
# METRIC_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
METRIC_DEPTH_MODEL_ID = "apple/DepthPro-hf"
DEFAULT_MODELS_DIR = "models"
METRIC_SATURATION = 0.98

# --------------------------------------------------------------------------- #
# Sensor and model ranges
# --------------------------------------------------------------------------- #
RADAR_MAX_RANGE = 70.0   # m, Continental ARS 408-21 far-range limit (nuScenes paper: returns up to ~200 m)
METRIC_MAX_DEPTH = 80.0   # m, project cutoff used for metric-depth validity and normalization
                          # Depth Anything V2 outdoor metric models (indoor models: 20 m)

# --------------------------------------------------------------------------- #
# Classes
# --------------------------------------------------------------------------- #
CITYSCAPES_STUFF = frozenset({
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
})
STUFF_CLASSES_BY_SEG_MODEL = {
    "mask2former": CITYSCAPES_STUFF,
    "oneformer": CITYSCAPES_STUFF,
}
RADAR_IGNORE = frozenset({"sky", "road", "terrain", "vegetation"})
EXTENT = {  # approximate maximum length (m) of 'thing' classes
    "car": 5.5, "truck": 12.0, "bus": 14.0, "train": 30.0,
    "motorcycle": 2.5, "bicycle": 2.2, "rider": 2.2, "person": 1.2,
}


# --------------------------------------------------------------------------- #
# Range-azimuth cost-matrix association and depth correction
# --------------------------------------------------------------------------- #
@dataclass
class AssocConfig:
    # Radar beam and candidate pixels
    beam_half_elev_deg: float = 10.0   # vertical beam half-width; pixels outside it are infeasible
    window_margin_px: int = 3          # extra pixels around the projected search window
    pixel_stride: int = 3              # candidate pixels sampled every k rows and columns
    min_range: float = 1.0             # minimum camera depth of a radar point (m)
    # Radar points beyond max_range are excluded from association.
    max_range: float = RADAR_MAX_RANGE
    # Nominal metric-depth validity range; does not gate radar association.
    metric_max_depth: float = METRIC_MAX_DEPTH
    depth_saturation: float = METRIC_SATURATION
    # Candidate segments
    exclude_classes: frozenset = RADAR_IGNORE
    core_erosion_px: int = 2           # eroded segment interiors (avoids depth bleeding at edges)
    min_window_pixels: int = 3         # sampled pixels a segment needs near a radar point
    min_core_pixels: int = 50          # minimum pixels in a segment's eroded interior
    max_tail_m: float = 2.0            # maximum allowed depth for the upper tail of "thing" classes
    # Cost: exp(|dr| / tau_r + |daz| / tau_az) at the closest surface pixel
    #   tau_r = tau_abs + tau_rel * range (m); unassigned cost exp(null_gate)
    tau_abs: float = 1.0
    tau_rel: float = 0.05
    tau_az_deg: float = 1.0
    null_gate: float = 5.0
    mode: str = "pixel_one_to_one"          # many_to_one | pixel_one_to_one (Hungarian, needs SciPy)
    # Stage 1: association scale (fixed by default)
    fit_scale: bool = False            # true: optimise a single scale jointly with the assignment
    scale_init: float = 1.0            # association scale when fit_scale is false
    scale_min: float = 0.3             # scale bounds (stage 1 grid and registration grid)
    scale_max: float = 3.0
    scale_grid: int = 121              # stage 1 J(s) grid
    cost_curve: bool = False            # compute the stage 1 J(s) diagnostic curve

    # Dense depth from per-segment radar factors
    seg_min_points: int = 1            # radar points a segment needs for its own factor
    seg_range_factor: float = 1.0      # range tolerance multiplier of the assignment used
                                       # (1 = stage 1 assignment; larger reduces gate truncation)
    seg_fallback: str = "median"         # mean | weighted | median: factor for segments without radar
    seg_factor_min: float = 0.3        # per-point factors outside this interval are discarded
    seg_factor_max: float = 3.0

    seg_estimator: str = "ransac"      # median | ransac
    seg_ransac_tol: float = 0.08       # inlier tolerance in log factor
    seg_ransac_min_points: int = 3     # below this, the median is used
    seg_ransac_min_inliers: int = 2
    seg_ransac_min_share: float = 0.5  # consensus share needed for an own factor
    seg_exclude_labels: frozenset = frozenset() #{"sky"}


    @property
    def depth_cutoff(self):
        """Legacy nominal metric depth cutoff (m).  Dense estimation includes
        finite positive points beyond this cutoff."""
        return self.metric_max_depth * self.depth_saturation
