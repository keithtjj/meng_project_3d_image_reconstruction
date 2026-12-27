"""
radarcam_pipeline.py
--------------------
RadarCamPipeline: PanopticDepthPipeline whose depth map comes from RadarCam-Depth
(MMOCKING/RadarCam-Depth) instead of Depth Pro / Depth Anything.

Segmentation is unchanged (the parent class loads and runs it). Depth is read from
maps precomputed by run_radarcam_nuscenes.py: one <CAM_FRONT image stem>.npy per
keyframe, metres, at the camera resolution, NaN where RadarCam-Depth gives no
estimate. Everything downstream sees a metric depth map as before:

  metric_depth   RadarCam-Depth, metres (NaN outside the band it covers)
  metric_valid   finite, positive and below saturation * max_depth
  closeness      from the metric map, as for any metric-only pipeline
  raw_depth      None (there is no relative model)

Things to keep in mind when using this depth:
  * It already uses the radar points (global alignment, RC-Net, scale map
    learner). The radar association and per-segment radar factors that follow are
    therefore no longer independent of the depth they are checked against.
  * With the released ZJU weights the maps cover only rows 300-675 of a 900-px
    nuScenes frame; segments elsewhere have no valid depth.

Classes and functions:
  * MissingDepth            No precomputed map for a keyframe.
  * PrecomputedDepth        Stand-in for DepthEstimator that reads the maps.
  * RadarCamPipeline        The pipeline; call it as pipeline(image, key=...).
  * add_radarcam_args       Command-line options.
  * radarcam_check_args     Validation (call after parsing; p.error on problems).
  * build_radarcam_pipeline PanopticDepthPipeline replacement built from arguments.
  * radarcam_key            Map name of a keyframe from its frame metadata.
"""

from pathlib import Path

import numpy as np

from . import pipeline as base


class MissingDepth(KeyError):
    """No RadarCam-Depth map exists for this keyframe."""


class PrecomputedDepth:
    """Quacks like DepthEstimator (metric): returns the stored map for the current key."""

    kind = "metric"

    def __init__(self, depth_dir, max_depth):
        self.depth_dir = Path(depth_dir)
        self.max_depth = float(max_depth)
        self.key = None

    def __call__(self, image):
        if self.key is None:
            raise RuntimeError("call the pipeline with key=<image stem>")
        path = self.depth_dir / f"{self.key}.npy"
        if not path.exists():
            raise MissingDepth(f"no RadarCam-Depth map {path.name} in {self.depth_dir}")
        z = np.load(path).astype(np.float32)
        if z.shape != (image.height, image.width):
            raise ValueError(f"{path.name} is {z.shape[1]}x{z.shape[0]} but the image is "
                             f"{image.width}x{image.height}")
        return z


class RadarCamPipeline(base.PanopticDepthPipeline):
    def __init__(self, depth_dir, max_depth=100.0, **kwargs):
        kwargs.pop("depth_model_id", None)
        kwargs.pop("metric_model_id", None)
        # The parent loads segmentation and builds its depth estimator through the
        # module-level DepthEstimator; substitute ours for the duration of __init__.
        original = base.DepthEstimator
        base.DepthEstimator = lambda *a, **k: PrecomputedDepth(depth_dir, max_depth)
        try:
            super().__init__(depth_model_id=None, metric_model_id="radarcam-depth", **kwargs)
        finally:
            base.DepthEstimator = original

    def __call__(self, image, key=None):
        self.metric.key = key
        return super().__call__(image)


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def add_radarcam_args(p):
    g = p.add_argument_group("RadarCam-Depth")
    g.add_argument("--radarcam-depth-dir", default=None, metavar="DIR",
                   help="maps from run_radarcam_nuscenes.py (<image stem>.npy, metres, NaN where "
                        "undefined), e.g. results/radarcam_baseline/export")
    g.add_argument("--radarcam-max-depth", type=float, default=100.0, metavar="M",
                   help="depth range of the maps, used for the saturation test and closeness "
                        "(default: %(default)s)")
    return g


def radarcam_check_args(args, p):
    if args.depth != "metric":
        p.error("depth comes from RadarCam-Depth here; use --depth metric (the default)")
    if not args.radarcam_depth_dir:
        p.error("--radarcam-depth-dir is required (run run_radarcam_nuscenes.py first)")
    d = Path(args.radarcam_depth_dir)
    if not d.is_dir():
        p.error(f"--radarcam-depth-dir {d} is not a directory")
    if not any(d.glob("*.npy")):
        p.error(f"--radarcam-depth-dir {d} contains no .npy depth maps")
    if getattr(args, "global_align", "off") != "off":
        print("Note: the RadarCam-Depth maps already use the radar points; --global-align "
              "aligns them to the same radar again.")


def build_radarcam_pipeline(args):
    from .cli import segmentation_model_id

    pipeline = RadarCamPipeline(
        args.radarcam_depth_dir, max_depth=args.radarcam_max_depth,
        models_dir=args.models_dir, seg_model_id=segmentation_model_id(args),
        seg_model_type=args.seg_model_type, offline=args.offline,
        threshold=args.seg_threshold, fuse_stuff=not args.no_fuse_stuff)
    print(f"Using device: {pipeline.device}; depth: RadarCam-Depth maps from "
          f"{args.radarcam_depth_dir}")
    return pipeline


def radarcam_key(meta):
    """Map name of a keyframe: the stem of its camera image file."""
    return Path(meta["image_file"]).stem