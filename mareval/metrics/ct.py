"""CT-physics metrics: HU accuracy, noise texture, and edge preservation.

The metrics in :mod:`mareval.metrics.image` and :mod:`mareval.metrics.fullref`
are borrowed from natural-image quality assessment.  They are useful, but they
share a blind spot: **they all reward over-smoothing**.  A restoration that
erases both the artifact and the underlying texture improves PSNR, improves
RMSE, and usually improves SSIM, while producing images radiologists describe
as plastic and, in the low-contrast-detectability studies, actually *reduces*
lesion detectability relative to the noisy input.  That failure has been
measured directly for deep CT denoisers, which beat low-dose input by 2-4 dB
PSNR while scoring worse on a Laguerre-Gauss channelised Hotelling observer.

This module adds the CT-side measurements that catch it:

* **HU accuracy** — mean absolute and *signed* error in Hounsfield units.  A
  method can shift CT numbers by 20 HU everywhere and barely move PSNR, but
  20 HU is the difference between a normal and a fatty liver.  Reporting the
  bias separately from the magnitude is the point: PSNR conflates them.
* **Artifact index** — the excess standard deviation in tissue that should be
  uniform, the standard quantitative endpoint in the MAR literature.
* **Noise SD ratio and noise power spectrum** — whether the residual error is
  low-frequency shading and streak (clinically the worse failure) or
  high-frequency grain, and whether the output's noise magnitude matches the
  target's instead of being flattened.
* **Edge preservation** — Pratt's figure of merit and a high-pass correlation
  index, which fall when structure is lost even as RMSE improves.

Scales
------
Every function takes single-channel arrays **on whatever scale the caller is
already using** (the pipeline feeds 0-255 luma, matching the vendored
PSNR/SSIM).  HU-labelled metrics additionally take an :class:`HUTransform`.
Its default is deliberately the identity, because guessing a dataset's
attenuation scaling silently produces authoritative-looking numbers in the
wrong unit.  Configure it explicitly — see :meth:`HUTransform.from_config` —
and the suffix on the metric name records which unit was used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

__all__ = [
    "HUTransform",
    "body_mask",
    "homogeneous_mask",
    "calculate_hu_error",
    "calculate_artifact_index",
    "calculate_noise_sd_ratio",
    "calculate_nps_profile",
    "calculate_noise_frequency",
    "calculate_edge_preservation",
    "calculate_pratt_fom",
    "calculate_sharpness_ratio",
    "ct_metrics",
    "CT_METRICS",
]

CT_METRICS = (
    "HU-MAE",
    "HU-Bias",
    "ArtifactIndex",
    "NoiseSDRatio",
    "NPS-fav",
    "LFErrorFrac",
    "EPI",
    "PrattFOM",
    "SharpnessRatio",
)


# --------------------------------------------------------------------------
# unit handling
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HUTransform:
    """Affine map from stored pixel values to Hounsfield units.

    ``mode`` is one of:

    ``identity``
        Report in the stored unit.  The default, and the only setting that is
        correct without knowing how the dataset was scaled.  Metric names get
        no unit suffix.

    ``linear``
        ``HU = value * slope + intercept``.  Use when the dataset documents a
        rescale slope/intercept, as DICOM does.

    ``mu_water``
        ``HU = (value * scale / mu_water - 1) * 1000``, the attenuation-domain
        form.  ``mu_water=0.192`` matches the constant this repository already
        uses for CLINIC-metal in :func:`mareval.data.clinic_metal.hu_to_mu`;
        ``scale`` maps the stored range onto linear attenuation.

    The transform is affine, so error metrics only need the gain: an MAE in
    stored units becomes an MAE in HU by multiplying by :attr:`gain`, and the
    intercept cancels.  That is why a mis-set intercept cannot corrupt an
    error metric, but a mis-set slope silently can — hence the explicit
    default of 1.0 and the ``unit`` suffix on every affected metric name.
    """

    mode: str = "identity"
    slope: float = 1.0
    intercept: float = 0.0
    scale: float = 1.0
    mu_water: float = 0.192

    @property
    def gain(self) -> float:
        """Multiplier taking a *difference* in stored units to a difference in HU."""
        if self.mode == "identity":
            return 1.0
        if self.mode == "linear":
            return float(self.slope)
        if self.mode == "mu_water":
            return float(1000.0 * self.scale / self.mu_water)
        raise ValueError(
            f"HUTransform.mode={self.mode!r} must be 'identity', 'linear' or 'mu_water'"
        )

    @property
    def unit(self) -> str:
        return "" if self.mode == "identity" else "HU"

    def label(self, metric: str) -> str:
        """``'HU-MAE'`` becomes ``'HU-MAE [HU]'`` only once a real scale is set."""
        return f"{metric} [{self.unit}]" if self.unit else metric

    def to_hu(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if self.mode == "identity":
            return array
        if self.mode == "linear":
            return array * self.slope + self.intercept
        return (array * self.scale / self.mu_water - 1.0) * 1000.0

    @classmethod
    def from_config(cls, config: Optional[dict]) -> "HUTransform":
        if not config:
            return cls()
        allowed = {"mode", "slope", "intercept", "scale", "mu_water"}
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(f"unknown HUTransform keys: {sorted(unknown)}")
        return cls(**{k: config[k] for k in config})


# --------------------------------------------------------------------------
# region selection
# --------------------------------------------------------------------------


def body_mask(reference: np.ndarray, air_percentile: float = 30.0,
              min_fraction: float = 0.02) -> np.ndarray:
    """Boolean mask of the scanned object, excluding surrounding air.

    A CT slice is mostly air, and air is identical in every method's output.
    Averaging over it drags every metric toward the same uninformative value
    and compresses the differences between methods — which is a large part of
    why the SSIM column in the published table sits at 0.995 for everyone.

    The threshold is taken from the reference so that all methods scored in
    one row share the same region, and it is derived from the reference's own
    intensity histogram rather than a hard-coded value, since this repository
    scores on a 0-255 luma scale whose relation to attenuation depends on how
    the dataset was exported.
    """
    array = np.asarray(reference, dtype=np.float64)
    low, high = float(array.min()), float(array.max())
    if high - low < 1e-9:
        return np.ones(array.shape, dtype=bool)

    threshold = low + (high - low) * (air_percentile / 100.0) * 0.5
    mask = array > threshold

    # keep the largest connected component: table, cables and rim noise are
    # not the patient and should not define the tissue statistics
    labels, count = ndimage.label(mask)
    if count > 1:
        sizes = ndimage.sum(mask, labels, index=range(1, count + 1))
        mask = labels == (int(np.argmax(sizes)) + 1)
    mask = ndimage.binary_fill_holes(mask)

    if mask.mean() < min_fraction:
        return np.ones(array.shape, dtype=bool)
    return mask


def homogeneous_mask(
    reference: np.ndarray,
    within: Optional[np.ndarray] = None,
    window: int = 9,
    percentile: float = 40.0,
) -> np.ndarray:
    """Pixels in flat tissue, where noise and artifact are measurable.

    Artifact index, noise SD ratio and the noise power spectrum all assume a
    region whose true signal is uniform, so that any variation is noise or
    artifact.  Phantom studies get that by construction; on patient anatomy it
    has to be found, and it is found here as the flattest ``percentile`` of
    in-body pixels by local standard deviation *of the reference*.

    Deriving it from the reference, never from a prediction, is what keeps the
    comparison fair: an over-smoothed output would otherwise nominate its own
    flattened regions and score itself favourably.
    """
    array = np.asarray(reference, dtype=np.float64)
    region = body_mask(array) if within is None else np.asarray(within, dtype=bool)

    mean = ndimage.uniform_filter(array, size=window, mode="reflect")
    mean_sq = ndimage.uniform_filter(array ** 2, size=window, mode="reflect")
    local_std = np.sqrt(np.maximum(mean_sq - mean ** 2, 0.0))

    candidates = local_std[region]
    if candidates.size == 0:
        return region
    cutoff = float(np.percentile(candidates, percentile))
    flat = region & (local_std <= cutoff)

    # erode so the window never straddles an edge it was meant to avoid
    flat = ndimage.binary_erosion(flat, structure=np.ones((3, 3)), border_value=0)
    return flat if flat.sum() >= 32 else region


# --------------------------------------------------------------------------
# HU accuracy
# --------------------------------------------------------------------------


def calculate_hu_error(
    prediction: np.ndarray,
    target: np.ndarray,
    transform: Optional[HUTransform] = None,
    region: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Return ``(mean absolute error, signed bias)`` in the transform's unit.

    Both are needed.  A method that renders every soft tissue 15 HU too dense
    has a bias of +15 and can still have a small MAE relative to a method
    whose errors are large but centred; only the first is a systematic CT
    number inaccuracy, and only the second is noise.  PSNR reports neither.
    """
    transform = transform or HUTransform()
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(f"shape mismatch: {prediction.shape} vs {target.shape}")

    difference = (prediction - target) * transform.gain
    if region is not None:
        selected = difference[np.asarray(region, dtype=bool)]
        if selected.size == 0:
            return float("nan"), float("nan")
        difference = selected
    return float(np.mean(np.abs(difference))), float(np.mean(difference))


# --------------------------------------------------------------------------
# noise and artifact
# --------------------------------------------------------------------------


def local_variance(image: np.ndarray, window: int = 9) -> np.ndarray:
    """Per-pixel variance in a ``window``-sized neighbourhood."""
    array = np.asarray(image, dtype=np.float64)
    mean = ndimage.uniform_filter(array, size=window, mode="reflect")
    mean_sq = ndimage.uniform_filter(array ** 2, size=window, mode="reflect")
    return np.maximum(mean_sq - mean ** 2, 0.0)


def _roi_variance(image: np.ndarray, region: np.ndarray, window: int = 9) -> float:
    """Median local variance over ``region`` — a small-ROI noise estimate.

    Taking a single variance over the whole homogeneous mask would be wrong:
    that mask is a union of disjoint flat patches at *different* tissue
    levels, so a global variance is dominated by the differences between
    patches rather than by the noise inside them.  Measuring inside a sliding
    window and taking the median over the mask is the ROI-based estimator the
    CT literature uses, and the median makes it robust to the few windows that
    still straddle a boundary.
    """
    values = local_variance(image, window)[region]
    return float(np.median(values)) if values.size else float("nan")


def calculate_artifact_index(
    prediction: np.ndarray,
    target: np.ndarray,
    region: Optional[np.ndarray] = None,
    transform: Optional[HUTransform] = None,
    window: int = 9,
) -> float:
    """Excess standard deviation in uniform tissue; lower is better, 0 ideal.

    ``AI = sqrt(|sd_prediction^2 - sd_target^2|)`` measured in small ROIs
    whose true signal is uniform — the definition used in the MAR literature,
    where it accompanies SNR, SSIM and PSNR as a quantitative endpoint.  It
    isolates the streak and shading that survive correction, and unlike PSNR
    it is not improved by blurring the anatomy: blurring pushes the prediction
    variance *below* the target's and the absolute value sends AI back up.
    """
    transform = transform or HUTransform()
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    region = homogeneous_mask(target) if region is None else np.asarray(region, dtype=bool)
    if region.sum() < 32:
        return float("nan")

    difference = _roi_variance(prediction, region, window) - _roi_variance(
        target, region, window
    )
    return float(np.sqrt(abs(difference)) * transform.gain)


def calculate_noise_sd_ratio(
    prediction: np.ndarray,
    target: np.ndarray,
    region: Optional[np.ndarray] = None,
    window: int = 9,
) -> float:
    """``sd(prediction) / sd(target)`` in uniform tissue; **1.0 is ideal**.

    The one metric here that is not monotone — both directions are failures,
    and that is the whole point.  Below 1 the method has smoothed away texture
    the target actually has, which is the over-smoothing that PSNR rewards and
    radiologists reject.  Above 1 residual artifact or injected noise remains.

    Measured as a ratio of median local standard deviations, for the reason
    given in :func:`_roi_variance`.

    Because it is two-sided, the aggregator scores ``|1 - ratio|`` under the
    name ``NoiseSDRatio`` so that "lower is better" holds; the raw ratio is
    kept in the per-image CSV where the direction is still visible.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    region = homogeneous_mask(target) if region is None else np.asarray(region, dtype=bool)
    if region.sum() < 32:
        return float("nan")

    variance_target = _roi_variance(target, region, window)
    if not np.isfinite(variance_target) or variance_target < 1e-12:
        return float("nan")
    return float(np.sqrt(_roi_variance(prediction, region, window) / variance_target))


def calculate_nps_profile(
    residual: np.ndarray, region: Optional[np.ndarray] = None, bins: int = 64
) -> Tuple[np.ndarray, np.ndarray]:
    """Radially-averaged noise power spectrum of a residual image.

    Returns ``(frequencies, power)`` with frequencies in cycles/pixel over
    ``(0, 0.5]``.  The residual is mean-subtracted inside ``region``, zeroed
    outside it and apodised with a Hann window before the FFT, so the
    region boundary does not appear as broadband leakage.

    The NPS is what separates two methods with the same RMSE: one leaves
    fine grain, the other leaves broad shading and streaks across the
    abdomen.  The second is worse to read and both score identically on every
    pixel-wise metric.
    """
    residual = np.asarray(residual, dtype=np.float64)
    mask = np.ones(residual.shape, dtype=bool) if region is None else np.asarray(region, bool)

    field = np.zeros_like(residual)
    if mask.sum() == 0:
        return np.zeros(0), np.zeros(0)
    field[mask] = residual[mask] - residual[mask].mean()

    rows, cols = field.shape
    window = np.outer(np.hanning(rows), np.hanning(cols))
    spectrum = np.fft.fftshift(np.fft.fft2(field * window))
    power = (np.abs(spectrum) ** 2) / (rows * cols)

    fy = np.fft.fftshift(np.fft.fftfreq(rows))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(cols))[None, :]
    radius = np.sqrt(fy ** 2 + fx ** 2)

    edges = np.linspace(0.0, 0.5, bins + 1)
    index = np.digitize(radius.ravel(), edges) - 1
    valid = (index >= 0) & (index < bins)

    totals = np.bincount(index[valid], weights=power.ravel()[valid], minlength=bins)
    counts = np.bincount(index[valid], minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        profile = np.where(counts > 0, totals / np.maximum(counts, 1), 0.0)

    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = (counts > 0) & (centres > 0)
    return centres[keep], profile[keep]


def calculate_noise_frequency(
    prediction: np.ndarray,
    target: np.ndarray,
    region: Optional[np.ndarray] = None,
    low_frequency_cutoff: float = 0.15,
) -> Tuple[float, float]:
    """Return ``(mean NPS frequency, low-frequency error fraction)``.

    ``f_av = sum(f * NPS(f)) / sum(NPS(f))`` is the standard noise-texture
    descriptor from the CT dose-optimisation literature.  Applied to the
    *error* image it says what kind of mistake is left: a high ``f_av`` means
    fine grain, a low one means broad shading and streak.

    ``LFErrorFrac`` is the share of error power below ``low_frequency_cutoff``
    cycles/pixel — a direct, single-number read on how much residual streaking
    survives, and the quantity two methods with equal RMSE most often differ
    on.  Lower is better for both purposes.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    region = body_mask(target) if region is None else np.asarray(region, dtype=bool)

    frequencies, power = calculate_nps_profile(prediction - target, region)
    total = float(power.sum())
    if frequencies.size == 0 or total <= 0:
        return float("nan"), float("nan")

    f_av = float((frequencies * power).sum() / total)
    low = float(power[frequencies <= low_frequency_cutoff].sum() / total)
    return f_av, low


# --------------------------------------------------------------------------
# structure preservation
# --------------------------------------------------------------------------


def calculate_edge_preservation(
    prediction: np.ndarray,
    target: np.ndarray,
    region: Optional[np.ndarray] = None,
) -> float:
    """Edge preservation index: correlation of high-pass images. 1 is perfect.

    A Laplacian high-pass keeps only the detail band, and the correlation
    between the two high-pass images asks whether the *same* detail is present
    — not merely whether some detail is.  A blurred output loses correlation
    even where its mean level is right; a sharpened one keeps correlation but
    is caught by :func:`calculate_sharpness_ratio`.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    region = body_mask(target) if region is None else np.asarray(region, dtype=bool)
    if region.sum() < 32:
        return float("nan")

    high_pred = ndimage.laplace(prediction)[region]
    high_gt = ndimage.laplace(target)[region]

    high_pred = high_pred - high_pred.mean()
    high_gt = high_gt - high_gt.mean()
    denominator = float(np.sqrt((high_pred ** 2).sum() * (high_gt ** 2).sum()))
    if denominator < 1e-12:
        return float("nan")
    return float((high_pred * high_gt).sum() / denominator)


def calculate_pratt_fom(
    prediction: np.ndarray,
    target: np.ndarray,
    alpha: float = 1.0 / 9.0,
    edge_percentile: float = 95.0,
) -> float:
    """Pratt's figure of merit on gradient-threshold edge maps. 1 is perfect.

    FOM penalises edges that are *displaced* as well as edges that are missing,
    with the penalty growing with distance.  That distinguishes the two ways a
    MAR method fails near an implant: erasing a bone cortex, and shifting it.
    Both look similar in RMSE; only the second leaves the anatomy plausible but
    wrong, which is the more dangerous of the two.

    Edges are thresholded at ``edge_percentile`` of each image's own gradient
    magnitude, so the comparison is of edge *geometry* rather than of contrast.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    def edges(image: np.ndarray) -> np.ndarray:
        gy, gx = np.gradient(image)
        magnitude = np.sqrt(gx ** 2 + gy ** 2)
        threshold = float(np.percentile(magnitude, edge_percentile))
        return magnitude > max(threshold, 1e-9)

    edge_pred = edges(prediction)
    edge_gt = edges(target)

    n_pred = int(edge_pred.sum())
    n_gt = int(edge_gt.sum())
    if n_pred == 0 or n_gt == 0:
        return float("nan")

    distance = ndimage.distance_transform_edt(~edge_gt)
    d = distance[edge_pred]
    total = float(np.sum(1.0 / (1.0 + alpha * d ** 2)))
    return float(total / max(n_pred, n_gt))


def calculate_sharpness_ratio(
    prediction: np.ndarray,
    target: np.ndarray,
    region: Optional[np.ndarray] = None,
) -> float:
    """``||grad prediction|| / ||grad target||`` in the body. **1.0 is ideal**.

    The most direct over-smoothing detector in this module and the cheapest to
    explain: below 1 the output is softer than the truth, above 1 it is
    crisper than the truth.  Both are errors; a denoiser tuned for PSNR
    reliably lands below 1.

    Two-sided like :func:`calculate_noise_sd_ratio`, and scored the same way:
    ``|1 - ratio|`` under the reported name, raw ratio in the CSV.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    region = body_mask(target) if region is None else np.asarray(region, dtype=bool)
    if region.sum() < 32:
        return float("nan")

    def energy(image: np.ndarray) -> float:
        gy, gx = np.gradient(image)
        return float(np.sqrt(np.mean((gx ** 2 + gy ** 2)[region])))

    reference_energy = energy(target)
    if reference_energy < 1e-9:
        return float("nan")
    return float(energy(prediction) / reference_energy)


# --------------------------------------------------------------------------
# batch entry point
# --------------------------------------------------------------------------


def ct_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    transform: Optional[HUTransform] = None,
    metal_mask: Optional[np.ndarray] = None,
    metrics: Optional[Sequence[str]] = None,
    low_frequency_cutoff: float = 0.15,
) -> Dict[str, float]:
    """Compute this module's metrics for one single-channel pair.

    Regions are derived once from the *target* and shared by every metric, so
    the numbers in one row describe the same pixels.  ``metal_mask`` is removed
    from every region: the implant itself is not something the network is asked
    to restore, and its extreme values would dominate every statistic here.

    Two-sided ratios are folded to ``|1 - ratio|`` under their reported name
    and additionally returned raw with a ``_raw`` suffix, so the aggregate
    tables can rank them while the per-image CSV keeps the direction.
    """
    transform = transform or HUTransform()
    requested = set(metrics) if metrics else set(CT_METRICS)

    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(f"shape mismatch: {prediction.shape} vs {target.shape}")

    inside = body_mask(target)
    if metal_mask is not None:
        metal = np.asarray(metal_mask, dtype=bool)
        if metal.shape == inside.shape:
            inside = inside & ~metal
    flat = homogeneous_mask(target, within=inside)

    out: Dict[str, float] = {}

    if {"HU-MAE", "HU-Bias"} & requested:
        mae, bias = calculate_hu_error(prediction, target, transform, region=inside)
        if "HU-MAE" in requested:
            out[transform.label("HU-MAE")] = mae
        if "HU-Bias" in requested:
            out[transform.label("HU-Bias")] = abs(bias)
            out["HU-Bias_raw"] = bias

    if "ArtifactIndex" in requested:
        out[transform.label("ArtifactIndex")] = calculate_artifact_index(
            prediction, target, region=flat, transform=transform
        )

    if "NoiseSDRatio" in requested:
        ratio = calculate_noise_sd_ratio(prediction, target, region=flat)
        out["NoiseSDRatio"] = abs(ratio - 1.0) if np.isfinite(ratio) else float("nan")
        out["NoiseSDRatio_raw"] = ratio

    if {"NPS-fav", "LFErrorFrac"} & requested:
        f_av, low = calculate_noise_frequency(
            prediction, target, region=inside,
            low_frequency_cutoff=low_frequency_cutoff,
        )
        if "NPS-fav" in requested:
            out["NPS-fav"] = f_av
        if "LFErrorFrac" in requested:
            out["LFErrorFrac"] = low

    if "EPI" in requested:
        out["EPI"] = calculate_edge_preservation(prediction, target, region=inside)

    if "PrattFOM" in requested:
        out["PrattFOM"] = calculate_pratt_fom(prediction, target)

    if "SharpnessRatio" in requested:
        ratio = calculate_sharpness_ratio(prediction, target, region=inside)
        out["SharpnessRatio"] = abs(ratio - 1.0) if np.isfinite(ratio) else float("nan")
        out["SharpnessRatio_raw"] = ratio

    return out
