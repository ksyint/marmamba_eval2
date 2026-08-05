"""Full-reference perceptual IQA metrics that do not need torch.

Why these five, and not more.  PSNR and SSIM are the field's defaults, but on
this benchmark SSIM has saturated: the published MAR table separates the top
two methods by 0.0018 SSIM at a level of 0.995, where the metric has almost no
remaining dynamic range and its ranking is dominated by the flat background.
The metrics here were selected because independent studies scored them against
*radiologist* judgements of reconstructed medical images rather than against
natural-image opinion scores:

* **FSIM** and **VIF** ranked highest against expert scores of reconstructed
  MR images (Mason et al., IEEE TMI 2020), and are the pair that recent
  low-dose CT diffusion papers report alongside PSNR/SSIM/RMSE.
* **HaarPSI** and **GMSD** were among the metrics that stayed well correlated
  with radiologist ratings in the largest medical IQA study to date
  (Kastryulin et al., Medical Image Analysis 2023, 14,700 expert ratings),
  where DISTS/HaarPSI/VSI beat PSNR and SSIM on noise, contrast and artifact
  criteria.  GMSD is a *deviation* statistic, so unlike a mean it responds to
  localised damage — the failure mode of a MAR method that is excellent
  everywhere except beside the implant.
* **MS-SSIM** is SSIM evaluated across five scales.  A residual streak is a
  low-frequency structure; single-scale SSIM with an 11-pixel window is close
  to blind to it, which is part of why the single-scale numbers saturate.

Everything is numpy/scipy/cv2, so :mod:`mareval.metrics` still imports on a
machine without torch.  Deep metrics live in :mod:`mareval.metrics.deep`.

Input convention matches :mod:`mareval.metrics.image`: ``HxWx3`` arrays on the
0-255 scale, with ``test_y_channel`` selecting the same BT.601 luma channel
the vendored PSNR/SSIM use, so every metric in a row sees the same pixels.

References
----------
Wang, Simoncelli & Bovik, "Multiscale structural similarity for image quality
assessment", Asilomar 2003.
Zhang, Zhang, Mou & Zhang, "FSIM: A feature similarity index for image quality
assessment", IEEE TIP 20(8), 2011.
Sheikh & Bovik, "Image information and visual quality", IEEE TIP 15(2), 2006.
Xue, Zhang, Mou & Bovik, "Gradient magnitude similarity deviation", IEEE TIP
23(2), 2014.
Reisenhofer, Bosse, Kutyniok & Wiegand, "A Haar wavelet-based perceptual
similarity index for image quality assessment", Signal Processing: Image
Communication 61, 2018.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, signal

from mareval.metrics.image import to_y_channel

__all__ = [
    "calculate_ms_ssim",
    "calculate_fsim",
    "calculate_vif",
    "calculate_gmsd",
    "calculate_haarpsi",
    "fullref_metrics",
    "FULLREF_METRICS",
]

FULLREF_METRICS = ("MS-SSIM", "FSIM", "VIFp", "GMSD", "HaarPSI")

MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


# --------------------------------------------------------------------------
# shared preparation
# --------------------------------------------------------------------------


def _as_luma(img: np.ndarray, test_y_channel: bool = True) -> np.ndarray:
    """Reduce an image to one float64 channel on the 0-255 scale.

    ``test_y_channel`` uses the same BT.601 conversion as the vendored
    PSNR/SSIM so that every metric reported in one row is computed on
    identical pixels.  With it off, a 3-channel input is averaged instead.
    """
    array = np.asarray(img)
    if array.ndim == 2:
        return array.astype(np.float64)
    if array.ndim == 3 and array.shape[2] == 3:
        if test_y_channel:
            return to_y_channel(array.astype(np.float64))[..., 0].astype(np.float64)
        return array.astype(np.float64).mean(axis=2)
    if array.ndim == 3 and array.shape[2] == 1:
        return array[..., 0].astype(np.float64)
    raise ValueError(f"expected HxW, HxWx1 or HxWx3; got shape {array.shape}")


def _pair(img1, img2, test_y_channel: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    a = _as_luma(img1, test_y_channel)
    b = _as_luma(img2, test_y_channel)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return a, b


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    kernel = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    return np.outer(kernel, kernel)


def _filter_valid(image: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Correlate with ``window`` keeping only fully-supported positions.

    'valid' rather than 'same' because a padded border invents statistics
    that the SSIM family then reports as structure.
    """
    return signal.fftconvolve(image, window[::-1, ::-1], mode="valid")


def _downsample_by_two(image: np.ndarray) -> np.ndarray:
    """2x2 average then decimate — the MS-SSIM reference downsampler."""
    filtered = ndimage.uniform_filter(image, size=2, mode="reflect")
    return filtered[::2, ::2]


# --------------------------------------------------------------------------
# MS-SSIM
# --------------------------------------------------------------------------


def _ssim_components(
    img1: np.ndarray, img2: np.ndarray, window: np.ndarray, data_range: float
) -> Tuple[float, float]:
    """Return ``(luminance, contrast*structure)`` means for one scale."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu1 = _filter_valid(img1, window)
    mu2 = _filter_valid(img2, window)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    sigma1_sq = _filter_valid(img1 ** 2, window) - mu1_sq
    sigma2_sq = _filter_valid(img2 ** 2, window) - mu2_sq
    sigma12 = _filter_valid(img1 * img2, window) - mu1_mu2

    luminance = (2 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)
    cs = (2 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    return float(luminance.mean()), float(cs.mean())


def ms_ssim_levels(height: int, width: int, window_size: int = 11,
                   max_levels: int = 5) -> int:
    """How many MS-SSIM scales this image size actually supports.

    Five scales need roughly 176 pixels on the short side.  Rather than
    crashing or silently padding on a smaller crop, the level count is reduced
    and reported, because an MS-SSIM at three scales is not comparable with
    one at five.
    """
    shortest = min(int(height), int(width))
    levels = 0
    while levels < max_levels and shortest >= window_size:
        levels += 1
        shortest //= 2
    return max(levels, 1)


def calculate_ms_ssim(
    img1,
    img2,
    test_y_channel: bool = True,
    data_range: float = 255.0,
    weights: Sequence[float] = MS_SSIM_WEIGHTS,
    levels: Optional[int] = None,
) -> float:
    """Multi-scale SSIM (Wang et al., 2003), higher is better, 1.0 is perfect.

    Single-scale SSIM with an 11-pixel Gaussian window is nearly blind to the
    low-frequency streaks that survive metal-artifact reduction; evaluating
    across five octaves is what makes them visible to the statistic.

    On an image too small for five scales the level count is reduced.  Runs
    with different level counts are not comparable, so the count used is
    exposed by :func:`ms_ssim_levels`.
    """
    a, b = _pair(img1, img2, test_y_channel)
    window = _gaussian_window()

    available = ms_ssim_levels(*a.shape, window_size=window.shape[0])
    n_levels = min(int(levels) if levels else len(weights), available, len(weights))
    used = np.asarray(weights[:n_levels], dtype=np.float64)
    used = used / used.sum()

    cs_values = []
    luminance = 1.0
    for level in range(n_levels):
        luminance, cs = _ssim_components(a, b, window, data_range)
        cs_values.append(max(cs, 1e-12))
        if level < n_levels - 1:
            a, b = _downsample_by_two(a), _downsample_by_two(b)

    cs_array = np.asarray(cs_values, dtype=np.float64)
    score = np.prod(cs_array[:-1] ** used[:-1]) * (max(luminance, 1e-12) ** used[-1])
    return float(score)


# --------------------------------------------------------------------------
# GMSD
# --------------------------------------------------------------------------


_PREWITT_X = np.array([[1.0, 0.0, -1.0]] * 3) / 3.0
_PREWITT_Y = _PREWITT_X.T


def _gradient_magnitude(image: np.ndarray) -> np.ndarray:
    gx = signal.convolve2d(image, _PREWITT_X, mode="same", boundary="symm")
    gy = signal.convolve2d(image, _PREWITT_Y, mode="same", boundary="symm")
    return np.sqrt(gx ** 2 + gy ** 2)


def calculate_gmsd(img1, img2, test_y_channel: bool = True, c: float = 170.0) -> float:
    """Gradient magnitude similarity deviation, **lower is better**, 0 perfect.

    The value is the standard deviation — not the mean — of the local gradient
    similarity map.  That matters here: a MAR method can be excellent across
    the whole abdomen and still fail in the centimetre beside the implant, and
    a mean absorbs that while a deviation reports it.
    """
    a, b = _pair(img1, img2, test_y_channel)

    # reference implementation prefilters with a 2x2 average and decimates
    a_small = _downsample_by_two(a)
    b_small = _downsample_by_two(b)

    g1 = _gradient_magnitude(a_small)
    g2 = _gradient_magnitude(b_small)
    gms = (2 * g1 * g2 + c) / (g1 ** 2 + g2 ** 2 + c)
    return float(np.std(gms))


# --------------------------------------------------------------------------
# HaarPSI
# --------------------------------------------------------------------------


def _haar_filters(scale: int) -> Tuple[np.ndarray, np.ndarray]:
    """Separable 2D Haar wavelet filters at ``scale`` (1-based)."""
    length = 2 ** scale
    horizontal = np.ones((length, length), dtype=np.float64)
    horizontal[:, : length // 2] = -1.0
    horizontal /= length ** 2
    return horizontal, horizontal.T


def _same_convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return signal.convolve2d(image, kernel, mode="same", boundary="symm")


def calculate_haarpsi(
    img1, img2, test_y_channel: bool = True, c: float = 30.0, alpha: float = 4.2
) -> float:
    """Haar wavelet perceptual similarity index, higher is better, 1 perfect.

    One of the few metrics that stayed correlated with radiologist ratings
    when Kastryulin et al. moved the standard IQA suite from natural images to
    reconstructed medical images.  It compares Haar responses at two scales in
    both orientations and weights each pixel by the stronger of the two
    images' third-scale response, so flat background contributes little — the
    opposite of SSIM's behaviour on these mostly-empty CT slices.
    """
    a, b = _pair(img1, img2, test_y_channel)
    if min(a.shape) < 8:
        raise ValueError("HaarPSI needs at least 8 pixels on the short side")

    # the reference implementation halves the resolution first
    a_small = _downsample_by_two(a)
    b_small = _downsample_by_two(b)

    similarity_terms = []
    weight_terms = []

    for orientation in (0, 1):
        # scales 1 and 2 carry the similarity, scale 3 carries the weight
        responses1 = []
        responses2 = []
        for scale in (1, 2, 3):
            kernels = _haar_filters(scale)
            kernel = kernels[orientation]
            responses1.append(_same_convolve(a_small, kernel))
            responses2.append(_same_convolve(b_small, kernel))

        local = np.zeros_like(a_small)
        for scale_index in (0, 1):
            r1 = np.abs(responses1[scale_index])
            r2 = np.abs(responses2[scale_index])
            local += (2 * r1 * r2 + c) / (r1 ** 2 + r2 ** 2 + c)
        similarity_terms.append(local / 2.0)

        weight_terms.append(
            np.maximum(np.abs(responses1[2]), np.abs(responses2[2]))
        )

    similarity = np.stack(similarity_terms, axis=-1)
    weights = np.stack(weight_terms, axis=-1)

    logistic = 1.0 / (1.0 + np.exp(-alpha * similarity))
    numerator = float((logistic * weights).sum())
    denominator = float(weights.sum())
    if denominator <= 0:
        return 1.0

    inner = numerator / denominator
    # invert the logistic and renormalise onto [0, 1]
    inner = min(max(inner, 1e-12), 1.0 - 1e-12)
    score = (np.log(inner / (1.0 - inner)) / alpha) ** 2
    return float(np.clip(score, 0.0, 1.0))


# --------------------------------------------------------------------------
# VIF (pixel domain, multiscale)
# --------------------------------------------------------------------------


def calculate_vif(
    img1, img2, test_y_channel: bool = True, sigma_nsq: float = 2.0,
    scales: int = 4,
) -> float:
    """Pixel-domain visual information fidelity, higher is better, 1 perfect.

    VIF asks how much of the information a viewer could extract from the
    reference survives in the test image.  Because it is a *ratio* of mutual
    informations it does not saturate the way SSIM does near a good
    reconstruction, and it penalises over-smoothing — a denoiser that erases
    texture loses information even when its RMSE improves.

    ``img1`` is the distorted image and ``img2`` the reference, matching the
    argument order of the other metrics in this module.
    """
    distorted, reference = _pair(img1, img2, test_y_channel)

    num = 0.0
    den = 0.0
    for scale in range(1, scales + 1):
        size = 2 ** (scales - scale + 1) + 1
        sigma = size / 5.0
        window = _gaussian_window(size, sigma)

        if scale > 1:
            reference = _filter_valid(reference, window)[::2, ::2]
            distorted = _filter_valid(distorted, window)[::2, ::2]
        if min(reference.shape) <= size:
            # out of resolution: stop rather than pad with invented pixels
            break

        mu1 = _filter_valid(reference, window)
        mu2 = _filter_valid(distorted, window)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

        sigma1_sq = _filter_valid(reference ** 2, window) - mu1_sq
        sigma2_sq = _filter_valid(distorted ** 2, window) - mu2_sq
        sigma12 = _filter_valid(reference * distorted, window) - mu1_mu2

        sigma1_sq = np.maximum(sigma1_sq, 0.0)
        sigma2_sq = np.maximum(sigma2_sq, 0.0)

        g = sigma12 / (sigma1_sq + 1e-10)
        sv_sq = sigma2_sq - g * sigma12

        g = np.where(sigma1_sq < 1e-10, 0.0, g)
        sv_sq = np.where(sigma1_sq < 1e-10, sigma2_sq, sv_sq)
        sigma1_sq = np.where(sigma1_sq < 1e-10, 0.0, sigma1_sq)

        g = np.where(sigma2_sq < 1e-10, 0.0, g)
        sv_sq = np.where(sigma2_sq < 1e-10, 0.0, sv_sq)

        sv_sq = np.where(g < 0, sigma2_sq, sv_sq)
        g = np.maximum(g, 0.0)
        sv_sq = np.maximum(sv_sq, 1e-10)

        num += float(np.sum(np.log10(1.0 + (g ** 2) * sigma1_sq / (sv_sq + sigma_nsq))))
        den += float(np.sum(np.log10(1.0 + sigma1_sq / sigma_nsq)))

    if den == 0.0:
        return 1.0
    return float(num / den)


# --------------------------------------------------------------------------
# FSIM
# --------------------------------------------------------------------------


def _log_gabor_phase_congruency(
    image: np.ndarray,
    n_scale: int = 4,
    n_orientation: int = 4,
    min_wavelength: float = 6.0,
    mult: float = 2.0,
    sigma_on_f: float = 0.55,
    k: float = 2.0,
    cut_off: float = 0.5,
    g: float = 10.0,
    epsilon: float = 1e-4,
) -> np.ndarray:
    """Kovesi phase congruency (PC2), the feature map FSIM is built on.

    Phase congruency marks where Fourier components line up in phase, which is
    where humans see edges and lines.  Unlike a gradient it is invariant to
    contrast, so it does not reward a method merely for making an edge
    steeper — the property that makes FSIM useful for judging whether anatomy
    was *preserved* rather than *sharpened*.
    """
    rows, cols = image.shape
    fft_image = np.fft.fft2(image)

    # normalised frequency grid with DC at the corner
    y_range = (np.arange(rows) - (rows // 2)) / float(rows)
    x_range = (np.arange(cols) - (cols // 2)) / float(cols)
    fx, fy = np.meshgrid(x_range, y_range)
    fx = np.fft.ifftshift(fx)
    fy = np.fft.ifftshift(fy)

    radius = np.sqrt(fx ** 2 + fy ** 2)
    radius[0, 0] = 1.0
    theta = np.arctan2(-fy, fx)
    sin_theta, cos_theta = np.sin(theta), np.cos(theta)

    # low-pass filter that removes the highest-frequency corner artefacts
    low_pass = 1.0 / (1.0 + (radius / 0.45) ** (2 * 15))

    log_gabors = []
    for scale in range(n_scale):
        wavelength = min_wavelength * (mult ** scale)
        f0 = 1.0 / wavelength
        gabor = np.exp(-((np.log(radius / f0)) ** 2) / (2 * np.log(sigma_on_f) ** 2))
        gabor = gabor * low_pass
        gabor[0, 0] = 0.0
        log_gabors.append(gabor)

    total_energy = np.zeros((rows, cols))
    total_amplitude = np.zeros((rows, cols))
    covx2 = np.zeros((rows, cols))
    covy2 = np.zeros((rows, cols))
    covxy = np.zeros((rows, cols))

    for orientation in range(n_orientation):
        angle = orientation * np.pi / n_orientation
        ds = sin_theta * np.cos(angle) - cos_theta * np.sin(angle)
        dc = cos_theta * np.cos(angle) + sin_theta * np.sin(angle)
        d_theta = np.abs(np.arctan2(ds, dc))
        d_theta = np.minimum(d_theta * n_orientation / 2.0, np.pi)
        spread = (np.cos(d_theta) + 1.0) / 2.0

        sum_e = np.zeros((rows, cols))
        sum_o = np.zeros((rows, cols))
        sum_amplitude = np.zeros((rows, cols))
        max_amplitude = np.zeros((rows, cols))
        tau = 0.0

        for scale in range(n_scale):
            response = np.fft.ifft2(fft_image * log_gabors[scale] * spread)
            even, odd = np.real(response), np.imag(response)
            sum_e += even
            sum_o += odd
            amplitude = np.sqrt(even ** 2 + odd ** 2)
            sum_amplitude += amplitude
            if scale == 0:
                tau = np.median(amplitude) / np.sqrt(np.log(4.0))
                max_amplitude = amplitude
            else:
                max_amplitude = np.maximum(max_amplitude, amplitude)

        # Rayleigh noise estimate from the smallest scale, per Kovesi
        inverse_mult = 1.0 / mult
        total_tau = tau * (1 - inverse_mult ** n_scale) / (1 - inverse_mult)
        noise_mean = total_tau * np.sqrt(np.pi / 2.0)
        noise_sigma = total_tau * np.sqrt((4 - np.pi) / 2.0)
        threshold = max(noise_mean + k * noise_sigma, epsilon)

        magnitude = np.sqrt(sum_e ** 2 + sum_o ** 2) + epsilon
        mean_e, mean_o = sum_e / magnitude, sum_o / magnitude

        energy = np.zeros((rows, cols))
        for scale in range(n_scale):
            response = np.fft.ifft2(fft_image * log_gabors[scale] * spread)
            even, odd = np.real(response), np.imag(response)
            energy += even * mean_e + odd * mean_o - np.abs(even * mean_o - odd * mean_e)
        energy = np.maximum(energy - threshold, 0.0)

        width = (sum_amplitude / (max_amplitude + epsilon) - 1.0) / (n_scale - 1)
        weight = 1.0 / (1.0 + np.exp(g * (cut_off - width)))

        pc_orientation = weight * energy / (sum_amplitude + epsilon)

        total_energy += weight * energy
        total_amplitude += sum_amplitude

        covx = pc_orientation * np.cos(angle)
        covy = pc_orientation * np.sin(angle)
        covx2 += covx ** 2
        covy2 += covy ** 2
        covxy += covx * covy

    # principal moment of the orientation covariance = PC2
    covx2 /= (n_orientation / 2.0)
    covy2 /= (n_orientation / 2.0)
    covxy *= 2.0 / n_orientation
    denominator = np.sqrt(covxy ** 2 + (covx2 - covy2) ** 2) + epsilon
    return (covy2 + covx2 + denominator) / 2.0


def calculate_fsim(
    img1, img2, test_y_channel: bool = True, t1: float = 0.85, t2: float = 160.0
) -> float:
    """Feature similarity index (Zhang et al., 2011), higher is better.

    Ranked at the top against radiologist scores of reconstructed medical
    images (Mason et al., TMI 2020), and reported by recent low-dose CT
    diffusion work alongside PSNR/SSIM/RMSE.  It combines phase congruency,
    which is contrast-invariant and so tracks whether a structure is *there*,
    with gradient magnitude, which tracks how sharply it is rendered, and
    weights every pixel by the stronger of the two images' phase congruency.
    """
    a, b = _pair(img1, img2, test_y_channel)

    # the reference implementation decimates large images to ~256 px
    factor = max(1, int(round(min(a.shape) / 256.0)))
    if factor > 1:
        a = ndimage.uniform_filter(a, size=factor, mode="reflect")[::factor, ::factor]
        b = ndimage.uniform_filter(b, size=factor, mode="reflect")[::factor, ::factor]

    pc1 = _log_gabor_phase_congruency(a)
    pc2 = _log_gabor_phase_congruency(b)

    g1 = _scharr_magnitude(a)
    g2 = _scharr_magnitude(b)

    pc_similarity = (2 * pc1 * pc2 + t1) / (pc1 ** 2 + pc2 ** 2 + t1)
    gradient_similarity = (2 * g1 * g2 + t2) / (g1 ** 2 + g2 ** 2 + t2)

    weight = np.maximum(pc1, pc2)
    denominator = float(weight.sum())
    if denominator <= 0:
        return 1.0
    return float((pc_similarity * gradient_similarity * weight).sum() / denominator)


_SCHARR_X = np.array([[3.0, 0.0, -3.0], [10.0, 0.0, -10.0], [3.0, 0.0, -3.0]]) / 16.0
_SCHARR_Y = _SCHARR_X.T


def _scharr_magnitude(image: np.ndarray) -> np.ndarray:
    gx = signal.convolve2d(image, _SCHARR_X, mode="same", boundary="symm")
    gy = signal.convolve2d(image, _SCHARR_Y, mode="same", boundary="symm")
    return np.sqrt(gx ** 2 + gy ** 2)


# --------------------------------------------------------------------------
# batch entry point
# --------------------------------------------------------------------------


def fullref_metrics(
    prediction, target, test_y_channel: bool = True,
    metrics: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Compute the requested subset of this module's metrics for one pair.

    A metric that cannot be evaluated on this image size raises inside its own
    function; it is reported as NaN rather than aborting the run, because a
    32-pixel debug crop should not stop an evaluation, and
    :func:`mareval.metrics.aggregate.summarize_metric` already excludes and
    counts non-finite values.
    """
    requested = list(metrics) if metrics else list(FULLREF_METRICS)
    functions = {
        "MS-SSIM": calculate_ms_ssim,
        "FSIM": calculate_fsim,
        "VIFp": calculate_vif,
        "GMSD": calculate_gmsd,
        "HaarPSI": calculate_haarpsi,
    }

    out: Dict[str, float] = {}
    for name in requested:
        function = functions.get(name)
        if function is None:
            raise KeyError(f"unknown full-reference metric {name!r}; "
                           f"choose from {list(functions)}")
        try:
            out[name] = float(function(prediction, target, test_y_channel=test_y_channel))
        except Exception:  # noqa: BLE001 - reported as NaN, counted by the aggregator
            out[name] = float("nan")
    return out
