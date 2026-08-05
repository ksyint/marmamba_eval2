"""Tensor/array conversions used by the runners and the metric layer.

One subtlety governs this module: the upstream protocol writes every
prediction to an 8-bit PNG and then re-reads it with
``cv2.imread(..., IMREAD_COLOR)`` before scoring.  That round trip quantises
the float output and replicates the single grey channel into BGR.  It is
lossy, but it is what produced the published numbers, so it is reproduced
exactly here and the lossless path is offered as an explicit opt-in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np


def to_numpy(tensor) -> np.ndarray:
    """Detach a torch tensor into a numpy array without importing torch eagerly."""
    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def chw_to_hwc(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3 and array.shape[0] in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.ndim == 2:
        array = array[..., None]
    return array


def to_uint8_bgr(array) -> np.ndarray:
    """Match ``torchvision.utils.save_image`` + ``cv2.imread(IMREAD_COLOR)``.

    ``save_image`` clamps to [0, 1] and rounds to 8 bits; ``IMREAD_COLOR``
    then yields an H x W x 3 BGR array.  For grey data the three channels are
    identical, so channel order does not matter, but the quantisation does.

    An input that is already uint8 has been through this once — it came off
    disk, or from another converter — and is passed through untouched.
    Re-running the float branch on it would clip 0..255 into 0..1 and destroy
    the image.
    """
    array = chw_to_hwc(to_numpy(array))
    if array.dtype == np.uint8:
        quantised = array
    else:
        quantised = (np.clip(array.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if quantised.shape[-1] == 1:
        quantised = np.repeat(quantised, 3, axis=-1)
    return quantised


def to_float_gray(array) -> np.ndarray:
    """Single-channel float view in [0, 1], for the lossless metric path.

    uint8 input is rescaled from 0..255 rather than clipped, for the same
    reason as above.
    """
    array = chw_to_hwc(to_numpy(array))
    scale = 255.0 if array.dtype == np.uint8 else 1.0
    array = array.astype(np.float32) / scale
    if array.shape[-1] == 3:
        array = array.mean(axis=-1, keepdims=True)
    return np.clip(array, 0.0, 1.0)[..., 0]


def save_png(array, path: Union[str, Path]) -> Path:
    """Write one image with the same quantisation the metrics assume."""
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), to_uint8_bgr(array))
    return path


def save_gray_colormap(array, path: Union[str, Path]) -> Path:
    """Grey-colormapped PNG, matching the qualitative CLINIC-metal figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(str(path), to_float_gray(array), cmap="gray")
    return path


def to_lpips_tensor(uint8_bgr: np.ndarray):
    """Convert a BGR uint8 image into the [-1, 1] RGB tensor LPIPS expects."""
    import cv2
    import torch

    rgb = cv2.cvtColor(uint8_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)


def hu_window(array, center_offset: float = 0.192, low: float = -175.0, high: float = 275.0):
    """Map linear attenuation to the [-175, 275] HU display window.

    CLINIC-metal is real clinical data with no ground truth, so results are
    judged visually; this is the window the paper's figures use.
    """
    import torch

    if not isinstance(array, torch.Tensor):
        array = torch.as_tensor(np.asarray(array))
    hu = (array - center_offset) * 1000.0 / center_offset
    hu = hu.clamp(low, high)
    return (hu - low) / (high - low)
