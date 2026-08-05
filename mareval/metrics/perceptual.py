"""LPIPS, wrapped so the VGG backbone is built once per run.

Upstream constructs ``lpips.LPIPS(net='vgg')`` at import time, which downloads
and allocates the network even for a ``--help`` invocation, and scores every
image inside the metric loop without a way to turn it off.  Here it is lazy,
optional and reusable.

LPIPS expects three-channel RGB in [-1, 1].  CT slices are single-channel, so
the grey values are replicated across channels — the same thing the upstream
protocol does implicitly by saving PNGs and reading them back with
``cv2.IMREAD_COLOR``.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)


class LPIPSScorer:
    """Lazily-constructed LPIPS metric."""

    def __init__(self, net: str = "vgg", device: Optional[object] = None) -> None:
        self.net = net
        self.device = device
        self._fn = None

    @property
    def fn(self):
        if self._fn is None:
            try:
                import lpips
            except ImportError as exc:
                raise ImportError(
                    "LPIPS was requested but the `lpips` package is not installed. "
                    "Install it with `pip install lpips`, or pass --no-lpips to skip "
                    "the perceptual metric."
                ) from exc
            import torch

            device = self.device
            if device is None:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            log.info("building LPIPS(net=%s) on %s", self.net, device)
            self._fn = lpips.LPIPS(net=self.net).to(device)
            self.device = device
        return self._fn

    def score(self, prediction_bgr: np.ndarray, target_bgr: np.ndarray) -> float:
        """Score one pair of uint8 BGR images."""
        import torch

        from mareval.utils.imaging import to_lpips_tensor

        fn = self.fn
        pred = to_lpips_tensor(prediction_bgr).to(self.device)
        target = to_lpips_tensor(target_bgr).to(self.device)
        with torch.no_grad():
            value = float(fn(pred, target).item())
        del pred, target
        if getattr(self.device, "type", None) == "cuda":
            torch.cuda.empty_cache()
        return value

    def close(self) -> None:
        self._fn = None
