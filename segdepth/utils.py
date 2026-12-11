"""
utils.py
--------
Small helpers shared across the package.

Functions:
  * get_device   Choose CUDA, Apple MPS or CPU.
  * free_memory  Release cached GPU memory.
  * load_image   Open an image file as RGB.
  * erode_mask / dilate_mask
                 Binary morphology implemented with SciPy ndimage filters.
  * normalise    Min-max scale an array to [0, 1].
  * min_filter   Local minimum over a square window.
"""

import numpy as np
import torch
from scipy import ndimage
from PIL import Image


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def free_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


def load_image(path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _pool(mask: np.ndarray, pixels: int, erode: bool) -> np.ndarray:
    if erode:
        out = ndimage.minimum_filter(mask, size=2 * pixels + 1,
                                     mode="constant", cval=1)
    else:
        out = ndimage.maximum_filter(mask, size=2 * pixels + 1,
                                     mode="constant", cval=0)
    return out > 0.5


def erode_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Shrink a binary mask by `pixels`. Removes boundary pixels where depth
    tends to bleed between neighbouring objects."""
    return mask if pixels <= 0 else _pool(mask, pixels, erode=True)


def dilate_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Grow a binary mask by `pixels`."""
    return mask if pixels <= 0 else _pool(mask, pixels, erode=False)


def normalise(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo + 1e-8)


def min_filter(grid: np.ndarray, pixels: int) -> np.ndarray:
    """Minimum over a (2*pixels+1)^2 window. Border padding is ignored."""
    if pixels <= 0:
        return grid
    return ndimage.minimum_filter(grid, size=2 * pixels + 1,
                                  mode="constant", cval=np.inf)
