"""Per-image records to per-group tables.

The paper reports each metric as mean ± std within a metal-size group, so
that is what :func:`aggregate_by_group` produces, plus an ``All`` row over
every image.  Records are kept individually in ``per_image.csv`` so a group
can be re-cut later without re-running inference.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

# The order columns appear in every table.  Core metrics stay first and
# unchanged so a report from this repository still lines up with the published
# one; the extended families follow in the order they are argued for in
# docs/metrics.md.
CORE_METRICS = ["PSNR", "SSIM", "RMSE"]
PERCEPTUAL_METRICS = ["LPIPS", "DISTS"]
FULLREF_METRICS = ["MS-SSIM", "FSIM", "VIFp", "GMSD", "HaarPSI"]
CT_METRICS = [
    "HU-MAE", "HU-Bias", "ArtifactIndex", "NoiseSDRatio",
    "NPS-fav", "LFErrorFrac", "EPI", "PrattFOM", "SharpnessRatio",
]
SPATIAL_METRICS = [
    "RingMAE", "TissueMAE", "BandMAE-near", "BandMAE-mid", "BandMAE-far",
    "LocalSSIM", "GradRMSE", "GradCosine", "StreakIndex",
]

METRIC_FAMILIES = {
    "core": CORE_METRICS,
    "perceptual": PERCEPTUAL_METRICS,
    "fullref": FULLREF_METRICS,
    "ct": CT_METRICS,
    "spatial": SPATIAL_METRICS,
}

METRIC_ORDER = [
    *CORE_METRICS, *PERCEPTUAL_METRICS, *FULLREF_METRICS, *CT_METRICS, *SPATIAL_METRICS,
]

# Direction of improvement.  Three of these are two-sided quantities that the
# metric layer already folds to |1 - ratio| or |bias| before reporting, so the
# reported column is genuinely "lower is better" while the raw signed value
# survives in per_image.csv under a _raw suffix.
HIGHER_IS_BETTER = {
    "PSNR": True, "SSIM": True, "RMSE": False, "LPIPS": False, "DISTS": False,
    "MS-SSIM": True, "FSIM": True, "VIFp": True, "GMSD": False, "HaarPSI": True,
    "HU-MAE": False, "HU-Bias": False, "ArtifactIndex": False,
    "NoiseSDRatio": False, "NPS-fav": False, "LFErrorFrac": False,
    "EPI": True, "PrattFOM": True, "SharpnessRatio": False,
    "RingMAE": False, "TissueMAE": False,
    "BandMAE-near": False, "BandMAE-mid": False, "BandMAE-far": False,
    "LocalSSIM": True, "GradRMSE": False, "GradCosine": True, "StreakIndex": False,
}

FORMATS = {
    "PSNR": "{:.2f}", "SSIM": "{:.4f}", "RMSE": "{:.2f}",
    "LPIPS": "{:.4f}", "DISTS": "{:.4f}",
    "MS-SSIM": "{:.4f}", "FSIM": "{:.4f}", "VIFp": "{:.4f}",
    "GMSD": "{:.4f}", "HaarPSI": "{:.4f}",
    "HU-MAE": "{:.3f}", "HU-Bias": "{:.3f}", "ArtifactIndex": "{:.3f}",
    "NoiseSDRatio": "{:.4f}", "NPS-fav": "{:.4f}", "LFErrorFrac": "{:.4f}",
    "EPI": "{:.4f}", "PrattFOM": "{:.4f}", "SharpnessRatio": "{:.4f}",
    "RingMAE": "{:.3f}", "TissueMAE": "{:.3f}",
    "BandMAE-near": "{:.3f}", "BandMAE-mid": "{:.3f}", "BandMAE-far": "{:.3f}",
    "LocalSSIM": "{:.4f}", "GradRMSE": "{:.3f}", "GradCosine": "{:.4f}",
    "StreakIndex": "{:.4f}",
}

GROUP_ORDER = ["Large", "Medium", "Small", "Tiny", "All"]


def resolve_metric_names(families) -> list:
    """Expand family names (and bare metric names) into an ordered metric list.

    ``resolve_metric_names(["core", "spatial"])`` gives the core three followed
    by the spatial nine.  ``"all"`` expands to everything.  Unknown names raise
    rather than being silently dropped, because a typo in a config that quietly
    disables a metric family is exactly the kind of thing that turns into a
    wrong table three weeks later.
    """
    if families is None:
        return list(CORE_METRICS)
    if isinstance(families, str):
        families = [families]

    selected = []
    for name in families:
        if name == "all":
            selected.extend(METRIC_ORDER)
        elif name in METRIC_FAMILIES:
            selected.extend(METRIC_FAMILIES[name])
        elif name in HIGHER_IS_BETTER:
            selected.append(name)
        else:
            raise ValueError(
                f"unknown metric or family {name!r}; families are "
                f"{sorted(METRIC_FAMILIES)} plus 'all', or name a metric from "
                f"{sorted(HIGHER_IS_BETTER)}"
            )

    seen, ordered = set(), []
    for name in METRIC_ORDER:
        if name in selected and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _finite(values: Iterable[float]) -> List[float]:
    """Drop non-finite entries.

    A prediction identical to the ground truth gives infinite PSNR; averaging
    that in would poison the whole group, so such images are excluded from
    the statistic and counted separately.
    """
    return [float(v) for v in values if v is not None and np.isfinite(v)]


def summarize_metric(values: Sequence[float]) -> Dict[str, float]:
    finite = _finite(values)
    total = len([v for v in values if v is not None])
    if not finite:
        return {"mean": float("nan"), "std": float("nan"), "count": 0, "dropped": total}
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "median": float(np.median(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "count": len(finite),
        "dropped": total - len(finite),
    }


def aggregate_by_group(
    records: Sequence[dict],
    metrics: Optional[Sequence[str]] = None,
    group_key: str = "group",
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Return ``{group: {metric: {mean, std, ...}}}`` including an ``All`` row."""
    if metrics is None:
        present = {key for record in records for key in record if key in METRIC_ORDER}
        metrics = [name for name in METRIC_ORDER if name in present]

    groups: Dict[str, List[dict]] = {}
    for record in records:
        groups.setdefault(str(record.get(group_key, "All")), []).append(record)
    groups["All"] = list(records)

    ordered = [g for g in GROUP_ORDER if g in groups]
    ordered += [g for g in sorted(groups) if g not in ordered]

    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for group in ordered:
        rows = groups[group]
        out[group] = {
            metric: summarize_metric([row.get(metric) for row in rows]) for metric in metrics
        }
        out[group]["num_images"] = {"count": len(rows)}
    return out


def format_table(aggregate: Dict[str, Dict[str, Dict[str, float]]],
                 metrics: Optional[Sequence[str]] = None) -> str:
    """Render an aggregate as a markdown table of ``mean ± std``."""
    if metrics is None:
        metrics = [
            name for name in METRIC_ORDER
            if any(name in group for group in aggregate.values())
        ]

    header = "| Group | N | " + " | ".join(metrics) + " |"
    divider = "| --- | ---: | " + " | ".join("---:" for _ in metrics) + " |"
    lines = [header, divider]

    for group, values in aggregate.items():
        count = values.get("num_images", {}).get("count", 0)
        cells = []
        for metric in metrics:
            stats = values.get(metric)
            if not stats or not stats.get("count"):
                cells.append("-")
                continue
            fmt = FORMATS.get(metric, "{:.4f}")
            cells.append(f"{fmt.format(stats['mean'])} ± {fmt.format(stats['std'])}")
        lines.append(f"| {group} | {count} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compare_models(summaries: Dict[str, Dict], group: str = "All",
                   metrics: Optional[Sequence[str]] = None) -> str:
    """Side-by-side table of several models for one metal-size group.

    The best value per metric is marked, respecting each metric's direction —
    higher PSNR/SSIM is better, lower RMSE/LPIPS is better.
    """
    if metrics is None:
        metrics = [
            name for name in METRIC_ORDER
            if any(name in summary.get(group, {}) for summary in summaries.values())
        ]

    best: Dict[str, Optional[str]] = {}
    for metric in metrics:
        candidates = {
            model: summary.get(group, {}).get(metric, {}).get("mean")
            for model, summary in summaries.items()
        }
        candidates = {k: v for k, v in candidates.items() if v is not None and np.isfinite(v)}
        if not candidates:
            best[metric] = None
        elif HIGHER_IS_BETTER.get(metric, True):
            best[metric] = max(candidates, key=candidates.get)
        else:
            best[metric] = min(candidates, key=candidates.get)

    arrows = {name: ("↑" if HIGHER_IS_BETTER.get(name, True) else "↓") for name in metrics}
    header = "| Model | " + " | ".join(f"{m} {arrows[m]}" for m in metrics) + " |"
    divider = "| --- | " + " | ".join("---:" for _ in metrics) + " |"
    lines = [f"**{group} metal**", "", header, divider]

    for model, summary in summaries.items():
        cells = []
        for metric in metrics:
            stats = summary.get(group, {}).get(metric)
            if not stats or not stats.get("count"):
                cells.append("-")
                continue
            fmt = FORMATS.get(metric, "{:.4f}")
            text = f"{fmt.format(stats['mean'])} ± {fmt.format(stats['std'])}"
            cells.append(f"**{text}**" if best.get(metric) == model else text)
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
