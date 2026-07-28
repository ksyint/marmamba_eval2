"""Device selection and synchronisation helpers.

The upstream evaluation scripts call ``.cuda()`` unconditionally, so they
cannot run on a CPU-only machine even for a smoke check.  Everything here
routes through :func:`resolve_device`, which honours an explicit request,
falls back cleanly, and reports what it picked.
"""

from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger(__name__)


def resolve_device(requested: Optional[str] = None):
    """Return a torch device, falling back to CPU when CUDA is unavailable."""
    import torch

    if requested and requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"device='{requested}' was requested but torch.cuda.is_available() is False. "
                "Check `nvidia-smi` and that the torch build matches your CUDA driver "
                "(see docs/troubleshooting.md)."
            )
        return device

    if torch.cuda.is_available():
        return torch.device("cuda")
    log.warning(
        "no CUDA device found; falling back to CPU. Inference will be slow and the "
        "reported latencies are not comparable with the paper's RTX 3090 numbers."
    )
    return torch.device("cpu")


def synchronize(device) -> None:
    """Block until queued kernels finish.

    CUDA launches are asynchronous, so timing a forward pass without this
    measures how long it took to *enqueue* the work, not to run it.
    """
    import torch

    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize()


def device_summary(device) -> dict:
    import torch

    info = {"device": str(device), "torch": torch.__version__}
    if getattr(device, "type", None) == "cuda":
        index = device.index or 0
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(index),
                "cuda": torch.version.cuda,
                "capability": ".".join(str(c) for c in torch.cuda.get_device_capability(index)),
                "total_memory_gib": round(
                    torch.cuda.get_device_properties(index).total_memory / 1024 ** 3, 2
                ),
            }
        )
    return info


def peak_memory_bytes(device) -> int:
    import torch

    if getattr(device, "type", None) != "cuda":
        return 0
    return int(torch.cuda.max_memory_allocated(device))


def reset_peak_memory(device) -> None:
    import torch

    if getattr(device, "type", None) == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
