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
  * Cityscapes "stuff" classes, used to fuse stuff regions during panoptic
    post-processing and to label segments as stuff or thing.
  * RADAR_IGNORE: classes that are never candidate segments for radar points.
  * EXTENT: approximate maximum length of 'thing' classes (used by evaluation).
  * AssocConfig: settings for the range-azimuth cost-matrix radar association.
"""

from dataclasses import dataclass

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
SEG_MODEL_ID = "facebook/mask2former-swin-large-cityscapes-panoptic"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"            # relative
METRIC_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
DEFAULT_MODELS_DIR = "models"
METRIC_SATURATION = 0.98

# --------------------------------------------------------------------------- #
# Sensor and model ranges
# --------------------------------------------------------------------------- #
RADAR_MAX_RANGE = 250.0   # m, Continental ARS 408-21 far-range limit (nuScenes paper: returns up to ~200 m)
METRIC_MAX_DEPTH = 80.0   # m, Depth Anything V2 outdoor metric models (indoor models: 20 m)

# --------------------------------------------------------------------------- #
# Classes
# --------------------------------------------------------------------------- #
CITYSCAPES_STUFF = frozenset({
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
})
RADAR_IGNORE = frozenset({"sky", "road", "sidewalk", "terrain"})

EXTENT = {  # approximate maximum length (m) of 'thing' classes
    "car": 5.5, "truck": 12.0, "bus": 14.0, "train": 30.0,
    "motorcycle": 2.5, "bicycle": 2.2, "rider": 2.2, "person": 1.2,
}


# --------------------------------------------------------------------------- #
# Range-azimuth cost-matrix association
# --------------------------------------------------------------------------- #
@dataclass
class AssocConfig:
    # Radar beam and candidate pixels
    beam_half_elev_deg: float = 10.0   # vertical beam half-width; pixels outside it are infeasible
    window_margin_px: int = 3          # extra pixels around the projected search window
    pixel_stride: int = 3              # candidate pixels sampled every k rows and columns
    min_range: float = 1.0             # minimum camera depth of a radar point (m)
    # Range limits (points beyond them are removed before the cost matrix)
    max_range: float = RADAR_MAX_RANGE
    metric_max_depth: float = METRIC_MAX_DEPTH
    depth_saturation: float = METRIC_SATURATION
    # Candidate segments
    exclude_classes: frozenset = RADAR_IGNORE
    core_erosion_px: int = 2           # eroded segment interiors (avoids depth bleeding at edges)
    min_window_pixels: int = 3         # sampled pixels a segment needs near a radar point
    # Cost: exp(|dr| / tau_r + |daz| / tau_az) at the closest surface pixel
    #   tau_r = tau_abs + tau_rel * range (m); unassigned cost exp(null_gate)
    tau_abs: float = 1.0
    tau_rel: float = 0.05
    tau_az_deg: float = 0.5
    null_gate: float = 4.0
    mode: str = "many_to_one"          # many_to_one | one_to_one (Hungarian, needs SciPy)
    # Stage 1: association scale (fixed by default)
    fit_scale: bool = False            # true: optimise the scale jointly with the assignment
    scale_init: float = 1.0            # association scale when fit_scale is false
    scale_min: float = 0.3             # scale grid (joint fit, J(s) plot, registration)
    scale_max: float = 3.0
    scale_grid: int = 121
    cost_curve: bool = True            # compute the J(s) diagnostic curve
    # Stage 2: depth scale for the dense metric map
    scale_method: str = "registration" # registration | median_ratio
    scale_source: str = "consistent"   # median_ratio only: consistent | single | assigned
    scale_gate_factor: float = 3.0     # range tolerance multiplied by this in stage 2
    scale_min_points: int = 5
    scale_min_margin: float = 0.0      # drop ambiguous points (margin in cost units)
    scale_min_depth: float = 0.0       # radar range interval used for the scale (m)
    scale_max_depth: float = 1000.0    # (depth_cutoff applies regardless)

    @property
    def depth_cutoff(self):
        """Largest usable depth (m): radar points and metric pixels beyond it are excluded."""
        return self.metric_max_depth * self.depth_saturation
