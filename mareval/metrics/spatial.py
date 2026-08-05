"""Metal-aware spatial metrics: where the error is, not just how large it is.

A metal artifact is not spatially uniform.  It is severe in the centimetre
around the implant, decays outward, and leaves long streaks that cross the
whole field.  A global mean over a 416x416 slice — which is what PSNR, SSIM,
RMSE and LPIPS all are — averages the hard part into 170,000 easy background
pixels, and the hard part is the only part a reader looks at.  That is why the
published MAR table separates the top two methods by 0.0018 SSIM at 0.995: the
number is dominated by pixels no one was ever going to misread.

Every metric here is conditioned on the distance to the metal, so the
statistic is computed where the difficulty actually is.  The set matches the
spatially-resolved endpoints declared in the UNISFM protocol — near-metal ring
MAE, non-metal tissue MAE, gradient RMSE, gradient cosine, local SSIM and
distance-banded MAE — plus a directional streak index.

All functions take single-channel arrays and a binary metal mask.  Distances
are in pixels; at the SynDeepLesion evaluation resolution of 416 the default
bands of 0-10, 10-30 and 30+ px correspond to roughly the immediate rim, the
near field where dark bands sit, and the far field the streaks reach.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from mareval.metrics.image import _ssim

__all__ = [
    "metal_distance",
    "calculate_ring_mae",
    "calculate_tissue_mae",
    "calculate_banded_mae",
    "calculate_local_ssim",
    "calculate_gradient_rmse",
    "calculate_gradient_cosine",
    "calculate_streak_index",
    "spatial_metrics",
    "SPATIAL_METRICS",
    "DEFAULT_BANDS",
]

DEFAULT_BANDS: Tuple[Tuple[float, float], ...] = ((0.0, 10.0), (10.0, 30.0), (30.0, np.inf))

SPATIAL_METRICS = (
    "RingMAE",
    "TissueMAE",
    "BandMAE-near",
    "BandMAE-mid",
    "BandMAE-far",
    "LocalSSIM",
    "GradRMSE",
    "GradCosine",
    "StreakIndex",
)

_BAND_NAMES = ("BandMAE-near", "BandMAE-mid", "BandMAE-far")


def _binary(mask, shape) -> np.ndarray:
    """Coerce a mask to boolean, tolerating the fractional rim left by resizing.

    The dataset stores masks at 512x512 and resizes them to the evaluation
    resolution bilinearly, so boundary pixels arrive fractional.  The scoring
    protocol excludes only ``mask == 1``; here anything above zero counts as
    metal, because for *distance* purposes the soft rim is part of the implant
    and treating it as tissue would put the highest-error pixels in the wrong
    band.
    """
    if mask is None:
        return np.zeros(shape, dtype=bool)
    array = np.asarray(mask)
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3:
        array = array[0] if array.shape[0] in (1, 3) else array[..., 0]
    if array.shape != shape:
        raise ValueError(f"mask shape {array.shape} does not match image {shape}")
    return array > 0


def metal_distance(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance in pixels from every pixel to the nearest metal.

    Zero inside the metal.  If the slice has no metal the distance is infinite
    everywhere, which puts every pixel in the far band and leaves the ring and
    near-band metrics undefined — correct behaviour, and reported as NaN
    rather than silently as a good score.
    """
    metal = np.asarray(mask, dtype=bool)
    if not metal.any():
        return np.full(metal.shape, np.inf)
    return ndimage.distance_transform_edt(~metal)


# --------------------------------------------------------------------------
# mask-conditioned error
# --------------------------------------------------------------------------


def _masked_mae(prediction, target, region) -> float:
    region = np.asarray(region, dtype=bool)
    if region.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(prediction, dtype=np.float64)[region]
                                - np.asarray(target, dtype=np.float64)[region])))


def calculate_ring_mae(
    prediction, target, mask, inner: float = 1.0, outer: float = 15.0
) -> float:
    """MAE in the annulus just outside the implant. Lower is better.

    This is where MAR is hard and where it matters: the dark bands and bright
    rim that make a periprosthetic fracture or loosening unreadable sit within
    about a centimetre of the metal.  Restricting the mean to that annulus
    removes the background dilution entirely, so two methods that differ by
    0.002 global SSIM typically differ by tens of percent here.
    """
    shape = np.asarray(target).shape
    metal = _binary(mask, shape)
    distance = metal_distance(metal)
    return _masked_mae(prediction, target, (distance >= inner) & (distance <= outer))


def calculate_tissue_mae(prediction, target, mask, dilation: int = 2) -> float:
    """MAE over non-metal tissue. Lower is better.

    The complement of the ring: everything the implant is not, with a small
    dilation so the fractional mask rim does not leak extreme attenuation
    values into the tissue statistic.  Air is left in deliberately — it is part
    of the streak's path — but the ring and band metrics are the ones that
    localise; this is the global tissue reference they are compared against.
    """
    shape = np.asarray(target).shape
    metal = _binary(mask, shape)
    if dilation > 0 and metal.any():
        metal = ndimage.binary_dilation(metal, iterations=int(dilation))
    return _masked_mae(prediction, target, ~metal)


def calculate_banded_mae(
    prediction, target, mask, bands: Sequence[Tuple[float, float]] = DEFAULT_BANDS
) -> Tuple[float, ...]:
    """MAE within each distance band from the metal. Lower is better.

    Reported as a profile rather than a single number because the *shape* of
    the decay is the diagnosis.  A method whose error falls steeply with
    distance has localised residual artifact; one whose error is flat has
    smeared the correction across the whole slice, which is what a global
    metric cannot distinguish and what produces the "clean but wrong" outputs
    that read as plausible anatomy.
    """
    shape = np.asarray(target).shape
    metal = _binary(mask, shape)
    distance = metal_distance(metal)

    out = []
    for low, high in bands:
        region = (distance > low) & (distance <= high) & ~metal
        out.append(_masked_mae(prediction, target, region))
    return tuple(out)


def calculate_local_ssim(
    prediction, target, mask, radius: float = 40.0, data_range: float = 255.0
) -> float:
    """SSIM restricted to a neighbourhood of the metal. Higher is better.

    Same estimator as the vendored :func:`mareval.metrics.image.calculate_ssim`
    — an 11-pixel Gaussian window, so the numbers stay on the familiar scale —
    but the SSIM map is averaged only over pixels within ``radius`` of the
    implant instead of over the whole slice.  That is the single change which
    un-saturates SSIM on this benchmark: the global value sits at 0.995 because
    most of the slice is untouched background, while the local value has room
    to move.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    metal = _binary(mask, target.shape)
    if not metal.any():
        return float("nan")

    distance = metal_distance(metal)
    region = (distance <= radius) & ~metal
    if region.sum() < 64:
        return float("nan")

    # _ssim trims 5 px on each side, so crop the region map identically
    scale = 255.0 / data_range
    ssim_map = _ssim_map(prediction * scale, target * scale)
    trimmed = region[5:-5, 5:-5]
    if trimmed.shape != ssim_map.shape or trimmed.sum() == 0:
        return float("nan")
    return float(ssim_map[trimmed].mean())


def _ssim_map(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """The SSIM map that :func:`mareval.metrics.image._ssim` averages away.

    Duplicating the constants rather than importing a private map keeps this
    honest: if the vendored implementation ever changes, this returns a
    different number and the test that pins their agreement fails loudly.
    """
    import cv2

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    return ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )


# --------------------------------------------------------------------------
# gradient fidelity
# --------------------------------------------------------------------------


def _gradients(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(np.asarray(image, dtype=np.float64))
    return gx, gy


def calculate_gradient_rmse(prediction, target, region: Optional[np.ndarray] = None) -> float:
    """RMSE between gradient magnitudes. Lower is better.

    Edge strength rather than edge position.  Sensitive to both blurring, which
    lowers the prediction's gradients, and to residual streak, which adds
    gradients that the target does not have — the two failure modes that
    cancel in a pixel-wise RMSE.
    """
    gx1, gy1 = _gradients(prediction)
    gx2, gy2 = _gradients(target)
    magnitude1 = np.sqrt(gx1 ** 2 + gy1 ** 2)
    magnitude2 = np.sqrt(gx2 ** 2 + gy2 ** 2)

    difference = magnitude1 - magnitude2
    if region is not None:
        region = np.asarray(region, dtype=bool)
        if region.sum() == 0:
            return float("nan")
        difference = difference[region]
    return float(np.sqrt(np.mean(difference ** 2)))


def calculate_gradient_cosine(
    prediction, target, region: Optional[np.ndarray] = None, epsilon: float = 1e-8
) -> float:
    """Mean cosine between gradient *vectors*. Higher is better, 1 perfect.

    Direction, not magnitude, so it is invariant to contrast and measures
    whether edges point the way they should.  A streak crossing a vessel
    rotates the local gradient without necessarily changing its strength;
    this catches that and :func:`calculate_gradient_rmse` does not.

    Weighted by the target's gradient magnitude so that flat regions, where
    direction is undefined and dominated by noise, do not contribute.
    """
    gx1, gy1 = _gradients(prediction)
    gx2, gy2 = _gradients(target)

    dot = gx1 * gx2 + gy1 * gy2
    norm1 = np.sqrt(gx1 ** 2 + gy1 ** 2)
    norm2 = np.sqrt(gx2 ** 2 + gy2 ** 2)
    cosine = dot / (norm1 * norm2 + epsilon)

    weight = norm2.copy()
    if region is not None:
        region = np.asarray(region, dtype=bool)
        weight = np.where(region, weight, 0.0)

    total = float(weight.sum())
    if total < epsilon:
        return float("nan")
    return float((cosine * weight).sum() / total)


# --------------------------------------------------------------------------
# streak
# --------------------------------------------------------------------------


def calculate_streak_index(
    prediction, target, mask, radius: float = 120.0, bins: int = 180
) -> float:
    """Directional anisotropy of the residual error. Lower is better, 0 ideal.

    Metal streaks are *oriented*: they radiate from the implant along the ray
    paths that were corrupted.  Residual noise is not.  So the orientation
    histogram of the error's Fourier power separates the two — concentrated
    means streak survived, flat means what remains is noise.

    The value is the normalised standard deviation of the angular power
    distribution, which is 0 for perfectly isotropic error and grows as power
    concentrates into a few directions.  It is the one metric here that can
    tell a method leaving mild residual streak from one leaving equal-RMSE
    grain, and the streak is the one that mimics anatomy.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    metal = _binary(mask, target.shape)
    if not metal.any():
        return float("nan")

    distance = metal_distance(metal)
    region = (distance <= radius) & ~metal
    if region.sum() < 256:
        return float("nan")

    residual = np.zeros_like(target)
    residual[region] = prediction[region] - target[region]
    residual[region] -= residual[region].mean()
    if not np.any(residual):
        return 0.0

    rows, cols = residual.shape
    window = np.outer(np.hanning(rows), np.hanning(cols))
    power = np.abs(np.fft.fftshift(np.fft.fft2(residual * window))) ** 2

    fy = np.fft.fftshift(np.fft.fftfreq(rows))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(cols))[None, :]
    radius_map = np.sqrt(fy ** 2 + fx ** 2)
    # drop DC and the very lowest frequencies, which carry residual shading
    # rather than streak and would otherwise dominate the histogram
    keep = radius_map > 0.02

    angle = np.mod(np.arctan2(fy + 0.0 * fx, fx + 0.0 * fy), np.pi)
    index = np.clip((angle / np.pi * bins).astype(int), 0, bins - 1)

    histogram = np.bincount(index[keep].ravel(), weights=power[keep].ravel(), minlength=bins)
    total = float(histogram.sum())
    if total <= 0:
        return float("nan")

    density = histogram / total
    uniform = 1.0 / bins
    return float(np.std(density) / uniform)


# --------------------------------------------------------------------------
# batch entry point
# --------------------------------------------------------------------------


def spatial_metrics(
    prediction,
    target,
    mask,
    metrics: Optional[Sequence[str]] = None,
    bands: Sequence[Tuple[float, float]] = DEFAULT_BANDS,
    ring: Tuple[float, float] = (1.0, 15.0),
    local_ssim_radius: float = 40.0,
    data_range: float = 255.0,
) -> Dict[str, float]:
    """Compute this module's metrics for one single-channel pair and mask.

    Without a metal mask every metric here is undefined, so they are all
    returned as NaN rather than as a default that would quietly average into
    the tables.  The aggregator counts NaNs separately, so an evaluation run
    without masks is visible in the output instead of silently wrong.
    """
    requested = set(metrics) if metrics else set(SPATIAL_METRICS)
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(f"shape mismatch: {prediction.shape} vs {target.shape}")

    metal = _binary(mask, target.shape)
    out: Dict[str, float] = {}

    if not metal.any():
        return {name: float("nan") for name in requested}

    distance = metal_distance(metal)
    tissue = ~ndimage.binary_dilation(metal, iterations=2)

    if "RingMAE" in requested:
        out["RingMAE"] = calculate_ring_mae(prediction, target, metal, *ring)
    if "TissueMAE" in requested:
        out["TissueMAE"] = calculate_tissue_mae(prediction, target, metal)

    if set(_BAND_NAMES) & requested:
        values = calculate_banded_mae(prediction, target, metal, bands)
        for name, value in zip(_BAND_NAMES, values):
            if name in requested:
                out[name] = value

    if "LocalSSIM" in requested:
        out["LocalSSIM"] = calculate_local_ssim(
            prediction, target, metal, radius=local_ssim_radius, data_range=data_range
        )

    near = (distance <= local_ssim_radius) & tissue
    if "GradRMSE" in requested:
        out["GradRMSE"] = calculate_gradient_rmse(prediction, target, region=near)
    if "GradCosine" in requested:
        out["GradCosine"] = calculate_gradient_cosine(prediction, target, region=near)
    if "StreakIndex" in requested:
        out["StreakIndex"] = calculate_streak_index(prediction, target, metal)

    return out
