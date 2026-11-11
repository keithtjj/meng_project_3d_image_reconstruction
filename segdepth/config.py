"""
config.py
---------
Central configuration for the segdepth package. Contains values only, no logic.

Contents:
  * Default Hugging Face model IDs (segmentation, relative depth, metric depth)
    and the local model directory.
  * METRIC_SATURATION: fraction of a metric model's max_depth above which its
    output is treated as invalid (sky / beyond range).
  * Cityscapes "stuff" classes, used to fuse stuff regions during panoptic
    post-processing and to label segments as stuff or thing.
  * RADAR_IGNORE: classes that are never candidate segments for radar points.
  * EXTENT: approximate maximum length of 'thing' classes (used by evaluation).
  * AssocConfig: settings for the cost-matrix radar association.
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
# Sensor ranges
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
# Cost-matrix association settings
# --------------------------------------------------------------------------- #
@dataclass
class AssocConfig:
    # Search window of a radar point in the image
    beam_half_elev_deg: float = 10.0   # rows covered by the beam (check ARS 408 datasheet)
    window_half_px: int = 10            # columns either side of the zero-elevation projection
    min_range: float = 1.0
    max_range: float = RADAR_MAX_RANGE        # radar radial range limit (m)
    metric_max_depth: float = METRIC_MAX_DEPTH
    depth_saturation: float = METRIC_SATURATION

    # Candidate segments and segment depth
    exclude_classes: frozenset = RADAR_IGNORE
    core_erosion_px: int = 2           # segment depth from eroded masks (avoids edge bleeding)
    min_window_pixels: int = 5         # segment needs this many valid pixels in the window
    # Cost: exp(|Z - s*D| / (tau_abs + tau_rel*Z)); defaults give exp(|Z - s*D|)
    tau_abs: float = 1.0
    tau_rel: float = 0.05
    null_gate: float = 3.0             # unassigned cost = exp(null_gate)
    mode: str = "many_to_one"          # many_to_one | one_to_one (Hungarian, needs SciPy)
    # Metric depth scale factor
    fit_scale: bool = True
    scale_init: float = 0.7            # used as the fixed scale when fit_scale is false
    scale_min: float = 0.3
    scale_max: float = 3.0
    scale_grid: int = 241              # log-spaced grid points for the global search
    max_iter: int = 20                 # alternation iterations after the grid search
    @property
    def depth_cutoff(self):
        """Largest usable depth (m): radar camera depth and metric pixels above it are excluded."""
        return self.metric_max_depth * self.depth_saturation

