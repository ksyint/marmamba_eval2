"""Parameter count, MACs, latency and peak memory.

Upstream this is three scripts (``test_flop.py``, ``test_mem.py``) each with a
different model hard-coded at the top and an undeclared ``torchmeter``
dependency.  Here it is one function over the registry, with ``thop`` (which
*is* in the upstream requirements) as the MACs backend and a graceful skip if
neither profiler is installed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Sequence

import numpy as np

from mareval.utils.device import (
    device_summary,
    peak_memory_bytes,
    reset_peak_memory,
    synchronize,
)

log = logging.getLogger(__name__)


def count_macs(model, input_shape: Sequence[int], device) -> Optional[Dict[str, float]]:
    """Multiply-accumulate operations for one forward pass.

    ``thop`` counts MACs, not FLOPs. The two differ by a factor of two and are
    frequently conflated in papers; both are reported here so the comparison
    is unambiguous.
    """
    import torch

    try:
        from thop import profile as thop_profile
    except ImportError:
        log.warning("thop is not installed; skipping MACs (pip install thop)")
        return None

    dummy = torch.zeros(*input_shape, device=device)
    try:
        macs, params = thop_profile(model, inputs=(dummy,), verbose=False)
    except Exception as exc:
        log.warning("MACs profiling failed: %s", exc)
        return None
    finally:
        del dummy

    return {
        "macs": float(macs),
        "gmacs": float(macs) / 1e9,
        "gflops_2x": float(macs) * 2 / 1e9,
        "thop_params": float(params),
    }


def measure_latency(model, input_shape: Sequence[int], device, repeats: int = 50,
                    warmup_iterations: int = 10) -> Dict[str, float]:
    """Timed forward passes with synchronisation, after warm-up."""
    import torch

    from mareval.engine.inference import forward_timed, warmup

    warmup(model, device, shape=tuple(input_shape), iterations=warmup_iterations)
    dummy = torch.zeros(*input_shape, device=device)

    timings = []
    for _ in range(max(repeats, 1)):
        _, seconds = forward_timed(model, dummy, device)
        timings.append(seconds)
    del dummy

    mean = float(np.mean(timings))
    return {
        "mean_s": mean,
        "std_s": float(np.std(timings)),
        "median_s": float(np.median(timings)),
        "min_s": float(np.min(timings)),
        "max_s": float(np.max(timings)),
        "fps": float(1.0 / mean) if mean > 0 else 0.0,
        "repeats": len(timings),
    }


def measure_memory(model, input_shape: Sequence[int], device) -> Dict[str, float]:
    """Peak CUDA memory for one forward pass; zeros on CPU."""
    import torch

    if getattr(device, "type", None) != "cuda":
        log.info("memory profiling requires CUDA; reporting zeros on %s", device)
        return {"peak_bytes": 0, "peak_mib": 0.0, "peak_gib": 0.0, "measured": False}

    reset_peak_memory(device)
    before = torch.cuda.memory_allocated(device)
    dummy = torch.zeros(*input_shape, device=device)
    with torch.no_grad():
        model(dummy)
    synchronize(device)
    peak = peak_memory_bytes(device)
    del dummy
    torch.cuda.empty_cache()

    return {
        "peak_bytes": int(peak),
        "peak_mib": round(peak / 1024 ** 2, 2),
        "peak_gib": round(peak / 1024 ** 3, 4),
        "baseline_bytes": int(before),
        "measured": True,
    }


def profile_model(
    model_name: str,
    checkpoint_dir: str = "checkpoints",
    checkpoint: Optional[str] = None,
    input_shape: Sequence[int] = (1, 1, 416, 416),
    device: Optional[Any] = None,
    repeats: int = 50,
    load_weights: bool = True,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Full efficiency report for one backbone.

    ``load_weights=False`` profiles a randomly initialised network, which is
    valid for MACs, latency and memory — none of them depend on the weight
    values — and lets the three backbones without released checkpoints still
    be compared on efficiency.
    """
    from mareval.models.loader import count_parameters, load_model
    from mareval.models.registry import build_model, get_spec
    from mareval.utils.device import resolve_device

    spec = get_spec(model_name)
    device = device if device is not None else resolve_device()

    if load_weights:
        model, info = load_model(
            spec.name, checkpoint_dir=checkpoint_dir, checkpoint=checkpoint,
            device=device, overrides=overrides,
        )
    else:
        model = build_model(spec.name, **(overrides or {})).to(device)
        model.eval()
        info = {
            "model": spec.name,
            "display_name": spec.display_name,
            "checkpoint": None,
            "device": str(device),
            "num_parameters": count_parameters(model),
            "num_parameters_millions": round(count_parameters(model) / 1e6, 4),
        }

    report: Dict[str, Any] = dict(info)
    report["input_shape"] = list(input_shape)
    report["environment"] = device_summary(device)
    report["macs"] = count_macs(model, input_shape, device)
    report["latency"] = measure_latency(model, input_shape, device, repeats=repeats)
    report["memory"] = measure_memory(model, input_shape, device)
    return report


def format_profile_table(reports: Dict[str, Dict[str, Any]]) -> str:
    header = "| Model | Params (M) | GMACs | Latency (ms) | Peak mem (MiB) |"
    divider = "| --- | ---: | ---: | ---: | ---: |"
    lines = [header, divider]
    for name, report in reports.items():
        macs = report.get("macs") or {}
        latency = report.get("latency") or {}
        memory = report.get("memory") or {}
        lines.append(
            "| {} | {:.2f} | {} | {} | {} |".format(
                report.get("display_name", name),
                report.get("num_parameters_millions", float("nan")),
                f"{macs['gmacs']:.2f}" if macs else "-",
                f"{latency['mean_s'] * 1000:.2f} ± {latency['std_s'] * 1000:.2f}"
                if latency else "-",
                f"{memory['peak_mib']:.1f}" if memory.get("measured") else "-",
            )
        )
    return "\n".join(lines)
