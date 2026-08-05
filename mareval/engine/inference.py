"""Forward passes and honest latency measurement.

Upstream, the two SynDeepLesion entry points (``test_metal_image`` and
``test_full_image``) are byte-identical apart from two lines that zero the
metal region.  They are one function here, parameterised by ``test_mode``.

Timing is the other substantive change.  Upstream brackets ``model(input)``
with ``time.time()`` and no synchronisation, and CUDA launches are
asynchronous — so what is measured is how long it took to *enqueue* the
kernels, not to run them.  This module synchronises around every timed
region and runs warm-up iterations first, because the first forward pass on a
GPU also pays for cuDNN autotuning and lazy kernel loading.  Reported
latencies are therefore larger than upstream's and, unlike them, meaningful.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from mareval.utils.device import synchronize

log = logging.getLogger(__name__)


@dataclass
class Prediction:
    sample_id: str
    group: str
    output: Any
    gt: Optional[Any] = None
    mask: Optional[Any] = None
    latency_s: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


def normalize_input(image: np.ndarray, device):
    """``ToTensor`` + ``Normalize(0.5, 0.5)``, i.e. map [0, 1] to [-1, 1].

    ``torchvision.transforms.ToTensor`` does not rescale float arrays — only
    uint8 ones — so the h5 payload, which is already in [0, 1], passes through
    unchanged before normalisation.  Reimplemented directly to make that
    explicit and to avoid a PIL round trip.
    """
    import torch

    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 2:
        array = array[None, ...]
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    tensor = (tensor - 0.5) / 0.5
    return tensor.unsqueeze(0).to(device)


def to_tensor(image: np.ndarray, device):
    """``ToTensor`` alone — the ground truth and masks are not normalised."""
    import torch

    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 2:
        array = array[None, ...]
    return torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(0).to(device)


def warmup(model, device, shape=(1, 1, 416, 416), iterations: int = 3) -> None:
    """Run a few throwaway forward passes so timings exclude one-off costs."""
    if iterations <= 0:
        return
    import torch

    log.info("warm-up: %d iteration(s) at %s", iterations, tuple(shape))
    dummy = torch.zeros(*shape, device=device)
    with torch.no_grad():
        for _ in range(iterations):
            model(dummy)
    synchronize(device)
    del dummy
    if getattr(device, "type", None) == "cuda":
        torch.cuda.empty_cache()


def forward_timed(model, tensor, device):
    """One forward pass, returning ``(output, seconds)`` measured correctly."""
    import torch

    synchronize(device)
    start = time.perf_counter()
    with torch.no_grad():
        output = model(tensor)
    synchronize(device)
    return output, time.perf_counter() - start


def run_syn_deeplesion(
    model,
    dataset,
    device,
    test_mode: str = "no_metal",
    warmup_iterations: int = 3,
    progress: bool = True,
) -> List[Prediction]:
    """Run the model over the SynDeepLesion test set.

    ``test_mode='no_metal'`` zeroes the metal region in both the prediction
    and the ground truth before scoring, which is the paper's default: the
    metal itself is not something the network is asked to restore, so leaving
    it in inflates every metric identically for all methods.
    ``test_mode='has_metal'`` scores the full image.
    """
    if test_mode not in ("no_metal", "has_metal"):
        raise ValueError(f"test_mode must be 'no_metal' or 'has_metal'; got {test_mode!r}")

    if warmup_iterations:
        first = dataset[0]
        height, width = np.asarray(first.input).shape[-2:]
        warmup(model, device, shape=(1, 1, height, width), iterations=warmup_iterations)

    iterator = _progress(dataset, f"inference ({test_mode})", enabled=progress)
    predictions: List[Prediction] = []

    for sample in iterator:
        tensor = normalize_input(sample.input, device)
        output, latency = forward_timed(model, tensor, device)

        gt = to_tensor(sample.gt, device)
        mask = to_tensor(sample.mask, device)

        if test_mode == "no_metal":
            output = output.clone()
            gt = gt.clone()
            output[mask == 1] = 0
            gt[mask == 1] = 0

        predictions.append(
            Prediction(
                sample_id=sample.sample_id,
                group=sample.group,
                output=output.detach().cpu(),
                gt=gt.detach().cpu(),
                mask=mask.detach().cpu(),
                latency_s=latency,
                extra={"case_id": sample.case_id, "mask_index": sample.mask_index},
            )
        )

    return predictions


def run_clinic_metal(
    model,
    dataset,
    device,
    warmup_iterations: int = 3,
    progress: bool = True,
) -> List[Prediction]:
    """Run the model over CLINIC-metal (no ground truth, qualitative only).

    The metal region is zeroed before the forward pass and pasted back from
    the input afterwards, so the network only ever fills in the surrounding
    artifact.
    """
    import torch

    if warmup_iterations:
        first = dataset[0]
        height, width = np.asarray(first.input).shape[-2:]
        warmup(model, device, shape=(1, 1, height, width), iterations=warmup_iterations)

    iterator = _progress(dataset, "inference (clinic)", enabled=progress)
    predictions: List[Prediction] = []

    for sample in iterator:
        tensor = normalize_input(sample.masked_input, device)
        output, latency = forward_timed(model, tensor, device)

        output = output.detach().cpu()
        original = to_tensor(sample.input, torch.device("cpu"))
        mask = to_tensor(sample.mask, torch.device("cpu"))
        composited = output * (1.0 - mask) + original * mask

        predictions.append(
            Prediction(
                sample_id=sample.sample_id,
                group="clinic",
                output=composited,
                gt=None,
                mask=mask,
                latency_s=latency,
                extra={
                    "volume_id": sample.volume_id,
                    "slice_index": sample.slice_index,
                    "input": original,
                },
            )
        )

    return predictions


def latency_summary(predictions: List[Prediction], drop_first: int = 1) -> Dict[str, float]:
    """Mean/std of per-image latency, dropping the first few measurements."""
    values = [p.latency_s for p in predictions][drop_first:]
    if not values:
        return {"mean_s": 0.0, "std_s": 0.0, "count": 0, "fps": 0.0}
    mean = float(np.mean(values))
    return {
        "mean_s": mean,
        "std_s": float(np.std(values)),
        "median_s": float(np.median(values)),
        "min_s": float(np.min(values)),
        "max_s": float(np.max(values)),
        "count": len(values),
        "fps": float(1.0 / mean) if mean > 0 else 0.0,
        "dropped_first": drop_first,
    }


def _progress(iterable, description: str, enabled: bool = True):
    if not enabled:
        return iterable
    try:
        from tqdm import tqdm

        return tqdm(iterable, desc=description, total=len(iterable))
    except ImportError:
        return iterable
