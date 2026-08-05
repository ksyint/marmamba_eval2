"""DISTS, the deep metric that complements LPIPS rather than duplicating it.

LPIPS compares deep features position by position, so it treats a texture that
is statistically right but spatially resampled as an error.  DISTS adds a
*texture* term — it matches the global statistics of each feature map as well
as their spatial structure — which is exactly the distinction that matters
when judging a restored CT: whether the parenchyma still has plausible grain,
independent of whether each noise speck landed in the same place.  In the
largest study to date of image quality metrics against radiologist ratings,
DISTS was among the four metrics that stayed reliable across noise, contrast
and artifact criteria on reconstructed medical images, while PSNR and SSIM did
not (Kastryulin et al., Medical Image Analysis, 2023).

It is optional and lazy, following :class:`mareval.metrics.perceptual.LPIPSScorer`:
the backbone is built once per run, only if asked for, so a ``--help`` or a
CPU-only dataset check never downloads a VGG.

Reference
---------
Ding, Ma, Wang & Simoncelli, "Image quality assessment: Unifying structure and
texture similarity", IEEE TPAMI 44(5), 2022.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

__all__ = ["DISTSScorer"]


class DISTSScorer:
    """Lazily-constructed DISTS metric. Lower is better, 0 is identical.

    Backed by ``piq``, which ships the published weights and is already the
    reference implementation used to reproduce the medical IQA benchmark cited
    above.  Grey CT slices are replicated to three channels, the same thing the
    upstream protocol does implicitly by saving PNGs and reading them back with
    ``cv2.IMREAD_COLOR``, so LPIPS and DISTS see identical input.
    """

    def __init__(self, device: Optional[object] = None) -> None:
        self.device = device
        self._fn = None

    @property
    def fn(self):
        if self._fn is None:
            try:
                from piq import DISTS
            except ImportError as exc:
                raise ImportError(
                    "DISTS was requested but the `piq` package is not installed. "
                    "Install it with `pip install piq`, or drop 'DISTS' from "
                    "eval.metrics.perceptual."
                ) from exc
            import torch

            device = self.device
            if device is None:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            log.info("building DISTS on %s", device)
            self._fn = DISTS(reduction="none").to(device)
            self.device = device
        return self._fn

    def score(self, prediction_bgr: np.ndarray, target_bgr: np.ndarray) -> float:
        """Score one pair of uint8 BGR images."""
        import torch

        fn = self.fn
        pred = _to_tensor(prediction_bgr).to(self.device)
        target = _to_tensor(target_bgr).to(self.device)
        with torch.no_grad():
            value = float(fn(pred, target).mean().item())
        del pred, target
        if getattr(self.device, "type", None) == "cuda":
            torch.cuda.empty_cache()
        return value

    def close(self) -> None:
        self._fn = None


def _to_tensor(uint8_bgr: np.ndarray):
    """BGR uint8 to the [0, 1] RGB tensor piq expects."""
    import cv2
    import torch

    rgb = cv2.cvtColor(uint8_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
