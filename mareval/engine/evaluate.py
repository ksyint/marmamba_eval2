"""Scoring: predictions in, per-image records and grouped tables out.

The upstream protocol writes every prediction and target to an 8-bit PNG and
then re-reads them with ``cv2.imread(..., IMREAD_COLOR)`` before scoring.
That round trip quantises the float output to 256 levels and replicates the
single grey channel into BGR, after which ``test_y_channel=True`` converts
back to luma.  It is lossy, but it is what produced the published numbers, so
``metric_source='png'`` reproduces it exactly and is the default.

``metric_source='tensor'`` scores the float tensors directly.  Those numbers
are cleaner but systematically different, so they are **not** comparable with
the paper's tables and must not be mixed into a comparison.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from mareval.metrics.image import calculate_psnr, calculate_rmse, calculate_ssim
from mareval.utils.imaging import save_png, to_float_gray, to_uint8_bgr

log = logging.getLogger(__name__)


def _as_metric_pair(prediction, target, metric_source: str):
    """Return the (prediction, target) pair in the representation being scored."""
    if metric_source == "png":
        return to_uint8_bgr(prediction), to_uint8_bgr(target)
    if metric_source == "tensor":
        pred = np.repeat((to_float_gray(prediction) * 255.0)[..., None], 3, axis=-1)
        gt = np.repeat((to_float_gray(target) * 255.0)[..., None], 3, axis=-1)
        return pred, gt
    raise ValueError(f"metric_source must be 'png' or 'tensor'; got {metric_source!r}")


def score_pair(prediction, target, metric_source: str = "png",
               lpips_scorer=None) -> Dict[str, float]:
    """Score one prediction against its ground truth."""
    pred, gt = _as_metric_pair(prediction, target, metric_source)

    y_channel = metric_source == "png"
    record: Dict[str, float] = {
        "PSNR": float(calculate_psnr(pred, gt, test_y_channel=y_channel)),
        "SSIM": float(calculate_ssim(pred, gt, test_y_channel=y_channel)),
        "RMSE": float(calculate_rmse(pred, gt)),
    }

    if lpips_scorer is not None:
        record["LPIPS"] = float(
            lpips_scorer.score(to_uint8_bgr(prediction), to_uint8_bgr(target))
        )
    return record


def evaluate_predictions(
    predictions: Sequence[Any],
    metric_source: str = "png",
    lpips_scorer=None,
    save_dir: Optional[Path] = None,
    progress: bool = True,
) -> List[Dict[str, Any]]:
    """Score every prediction and, optionally, write the images alongside.

    Images are written under ``<save_dir>/<Group>/{output,gt,mask}/`` so the
    layout matches the upstream one and existing inspection scripts keep
    working.
    """
    from mareval.engine.inference import _progress

    records: List[Dict[str, Any]] = []
    iterator = _progress(list(predictions), "scoring", enabled=progress)

    for prediction in iterator:
        if prediction.gt is None:
            raise ValueError(
                f"{prediction.sample_id} has no ground truth; CLINIC-metal is a "
                "qualitative benchmark and cannot be scored. Use "
                "scripts/evaluate_clinic.py, which renders figures instead."
            )

        record: Dict[str, Any] = {
            "sample_id": prediction.sample_id,
            "group": prediction.group,
            "latency_s": prediction.latency_s,
        }
        record.update(prediction.extra.get("meta", {}))
        record.update(score_pair(prediction.output, prediction.gt, metric_source, lpips_scorer))

        if save_dir is not None:
            group_dir = Path(save_dir) / prediction.group
            save_png(prediction.output, group_dir / "output" / f"{prediction.sample_id}.png")
            save_png(prediction.gt, group_dir / "gt" / f"{prediction.sample_id}.png")
            if prediction.mask is not None:
                save_png(prediction.mask, group_dir / "mask" / f"{prediction.sample_id}.png")

        records.append(record)

    return records


def score_saved_directory(
    root: Path,
    metric_source: str = "png",
    lpips_scorer=None,
    groups: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Re-score images already on disk, without re-running the model.

    Useful for adding LPIPS to a finished run, or for scoring output from a
    method that is not in this repository: lay its predictions out as
    ``<root>/<Group>/{output,gt}/<id>.png`` and point this at it.

    Pairing is by filename rather than by sorted position — upstream zips two
    ``sorted(os.listdir(...))`` lists, which pairs correctly only as long as
    both directories contain exactly the same names.
    """
    import cv2

    root = Path(root)
    groups = groups or [p.name for p in sorted(root.iterdir()) if p.is_dir()]
    records: List[Dict[str, Any]] = []

    for group in groups:
        output_dir = root / group / "output"
        gt_dir = root / group / "gt"
        if not output_dir.is_dir() or not gt_dir.is_dir():
            log.warning("skipping %s: expected output/ and gt/ subdirectories", root / group)
            continue

        outputs = {p.name: p for p in sorted(output_dir.glob("*.png"))}
        targets = {p.name: p for p in sorted(gt_dir.glob("*.png"))}

        only_output = sorted(set(outputs) - set(targets))
        only_gt = sorted(set(targets) - set(outputs))
        if only_output or only_gt:
            log.warning(
                "%s: %d prediction(s) without a target, %d target(s) without a prediction "
                "(they are skipped)", group, len(only_output), len(only_gt),
            )

        for name in sorted(set(outputs) & set(targets)):
            pred = cv2.imread(str(outputs[name]), cv2.IMREAD_COLOR)
            gt = cv2.imread(str(targets[name]), cv2.IMREAD_COLOR)
            record = {"sample_id": Path(name).stem, "group": group}
            record.update(score_pair(pred, gt, metric_source, lpips_scorer))
            records.append(record)

    return records
