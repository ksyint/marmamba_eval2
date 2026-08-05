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
               lpips_scorer=None, mask=None, metrics=None,
               hu_transform=None, dists_scorer=None) -> Dict[str, float]:
    """Score one prediction against its ground truth.

    With ``metrics=None`` this returns exactly PSNR, SSIM and RMSE (plus LPIPS
    if a scorer is passed), which is the published protocol and what every
    existing caller expects.  The extended families are opt-in by name — see
    :func:`mareval.metrics.aggregate.resolve_metric_names` — so switching them
    on can add columns but can never move the three that the paper's tables
    are built from.

    ``mask`` is the metal mask, required by the spatial family and used by the
    CT family to exclude the implant from tissue statistics.  Without it the
    spatial metrics return NaN rather than a plausible-looking default.
    """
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

    if metrics is None:
        return record

    from mareval.metrics.aggregate import METRIC_FAMILIES, resolve_metric_names

    requested = resolve_metric_names(metrics)
    wanted = set(requested)

    if "DISTS" in wanted and dists_scorer is not None:
        record["DISTS"] = float(
            dists_scorer.score(to_uint8_bgr(prediction), to_uint8_bgr(target))
        )

    fullref_wanted = [m for m in METRIC_FAMILIES["fullref"] if m in wanted]
    if fullref_wanted:
        from mareval.metrics.fullref import fullref_metrics

        record.update(
            fullref_metrics(pred, gt, test_y_channel=y_channel, metrics=fullref_wanted)
        )

    ct_wanted = [m for m in METRIC_FAMILIES["ct"] if m in wanted]
    spatial_wanted = [m for m in METRIC_FAMILIES["spatial"] if m in wanted]
    if ct_wanted or spatial_wanted:
        from mareval.metrics.fullref import _as_luma

        pred_gray = _as_luma(pred, y_channel)
        gt_gray = _as_luma(gt, y_channel)
        mask_gray = _mask_to_2d(mask, gt_gray.shape)

        if ct_wanted:
            from mareval.metrics.ct import HUTransform, ct_metrics

            record.update(ct_metrics(
                pred_gray, gt_gray,
                transform=hu_transform or HUTransform(),
                metal_mask=mask_gray,
                metrics=ct_wanted,
            ))

        if spatial_wanted:
            from mareval.metrics.spatial import spatial_metrics

            record.update(
                spatial_metrics(pred_gray, gt_gray, mask_gray, metrics=spatial_wanted)
            )

    return record


def _mask_to_2d(mask, shape):
    """Squeeze a mask of any pipeline shape to ``HxW``, or return None.

    Masks arrive as ``1x1xHxW`` torch tensors from the runner, ``HxWx3`` uint8
    from a saved PNG, or already 2-D from a test.  A mask that does not match
    the image is dropped with a warning rather than broadcast, because a
    silently mismatched mask puts the highest-error pixels in the wrong
    distance band and corrupts every spatial metric at once.
    """
    if mask is None:
        return None

    array = np.asarray(to_float_gray(mask) if hasattr(mask, "shape") else mask)
    if array.shape != tuple(shape):
        log.warning(
            "mask shape %s does not match image %s; spatial metrics will be NaN",
            array.shape, tuple(shape),
        )
        return None
    return array > 0


def evaluate_predictions(
    predictions: Sequence[Any],
    metric_source: str = "png",
    lpips_scorer=None,
    save_dir: Optional[Path] = None,
    progress: bool = True,
    metrics=None,
    hu_transform=None,
    dists_scorer=None,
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
        record.update(score_pair(
            prediction.output, prediction.gt, metric_source, lpips_scorer,
            mask=prediction.mask, metrics=metrics,
            hu_transform=hu_transform, dists_scorer=dists_scorer,
        ))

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
    metrics=None,
    hu_transform=None,
    dists_scorer=None,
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

        mask_dir = root / group / "mask"
        masks = {p.name: p for p in sorted(mask_dir.glob("*.png"))} if mask_dir.is_dir() else {}

        for name in sorted(set(outputs) & set(targets)):
            pred = cv2.imread(str(outputs[name]), cv2.IMREAD_COLOR)
            gt = cv2.imread(str(targets[name]), cv2.IMREAD_COLOR)
            mask = None
            if name in masks:
                mask = cv2.imread(str(masks[name]), cv2.IMREAD_GRAYSCALE)
            record = {"sample_id": Path(name).stem, "group": group}
            record.update(score_pair(
                pred, gt, metric_source, lpips_scorer, mask=mask, metrics=metrics,
                hu_transform=hu_transform, dists_scorer=dists_scorer,
            ))
            records.append(record)

    return records
