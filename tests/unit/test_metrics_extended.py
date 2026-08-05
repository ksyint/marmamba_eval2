"""The extended metric families: full-reference, CT-physics and spatial.

The tests that matter here are not the identity checks — those only prove an
implementation is not obviously broken.  They are the *discrimination* tests:
each new family exists because it separates two failure modes that the core
metrics score identically, so each family has a test that builds exactly such
a pair and asserts the separation.  If a future change makes a metric agree
with PSNR again, it has stopped earning its place and the test says so.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from mareval.engine.evaluate import score_pair
from mareval.metrics.aggregate import (
    HIGHER_IS_BETTER,
    METRIC_FAMILIES,
    METRIC_ORDER,
    resolve_metric_names,
)
from mareval.metrics.ct import (
    HUTransform,
    body_mask,
    calculate_artifact_index,
    calculate_edge_preservation,
    calculate_hu_error,
    calculate_noise_frequency,
    calculate_noise_sd_ratio,
    calculate_sharpness_ratio,
    ct_metrics,
    homogeneous_mask,
)
from mareval.metrics.fullref import (
    calculate_fsim,
    calculate_gmsd,
    calculate_haarpsi,
    calculate_ms_ssim,
    calculate_vif,
    fullref_metrics,
    ms_ssim_levels,
)
from mareval.metrics.image import calculate_psnr
from mareval.metrics.spatial import (
    calculate_banded_mae,
    calculate_gradient_cosine,
    calculate_local_ssim,
    calculate_ring_mae,
    calculate_streak_index,
    metal_distance,
    spatial_metrics,
)

SIZE = 192


# --------------------------------------------------------------------------
# fixtures: a CT-like slice with an implant, and matched degradations
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def phantom():
    """A slice with body, two organs, tissue texture, and a central implant."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    centre = SIZE // 2

    body = (yy - centre) ** 2 + (xx - centre) ** 2 < (centre - 12) ** 2
    image = np.zeros((SIZE, SIZE), dtype=np.float64)
    image[body] = 110.0
    image[(yy - 60) ** 2 + (xx - 120) ** 2 < 22 ** 2] = 180.0
    image[(yy - 130) ** 2 + (xx - 70) ** 2 < 12 ** 2] = 225.0
    image[body] += 3.0 * rng.standard_normal(image.shape)[body]

    mask = (yy - centre) ** 2 + (xx - centre) ** 2 < 10 ** 2
    image[mask] = 250.0
    return image, mask, body


def rgb(array):
    return np.repeat(np.clip(array, 0, 255)[..., None], 3, axis=-1).astype(np.float64)


def matched_degradations(phantom, rmse=4.0):
    """Three residuals with the *same* RMSE and different physical character."""
    image, mask, body = phantom
    rng = np.random.default_rng(4)
    distance = metal_distance(mask)
    angle = np.arctan2(*np.subtract(np.mgrid[0:SIZE, 0:SIZE], SIZE // 2))

    streak = np.cos(9 * angle) * np.exp(-distance / 40.0) * body
    grain = rng.standard_normal(image.shape) * body
    blur = (ndimage.gaussian_filter(image, 2.5) - image) * body

    out = {}
    for name, residual in (("streak", streak), ("grain", grain), ("blur", blur)):
        power = float(np.sqrt(np.mean(residual ** 2)))
        out[name] = np.clip(image + residual * (rmse / max(power, 1e-9)), 0, 255)
    return out


# --------------------------------------------------------------------------
# full-reference
# --------------------------------------------------------------------------


def test_every_fullref_metric_is_perfect_on_an_identical_pair(phantom):
    image = rgb(phantom[0])
    scores = fullref_metrics(image, image)
    for name in ("MS-SSIM", "FSIM", "HaarPSI", "VIFp"):
        assert scores[name] == pytest.approx(1.0, abs=1e-6), name
    assert scores["GMSD"] == pytest.approx(0.0, abs=1e-9)


def test_fullref_metrics_degrade_monotonically_with_noise(phantom):
    image = phantom[0]
    rng = np.random.default_rng(1)
    light = rgb(image + 2.0 * rng.standard_normal(image.shape))
    heavy = rgb(image + 20.0 * rng.standard_normal(image.shape))
    reference = rgb(image)

    for name in ("MS-SSIM", "FSIM", "HaarPSI", "VIFp"):
        assert (
            fullref_metrics(light, reference)[name]
            > fullref_metrics(heavy, reference)[name]
        ), name
    assert calculate_gmsd(light, reference) < calculate_gmsd(heavy, reference)


def test_fsim_sees_blur_that_ms_ssim_almost_ignores(phantom):
    """The reason both are reported rather than one standing in for the other.

    Single-scale structure metrics barely move under a mild blur because the
    low-frequency content they weight most heavily survives it; phase
    congruency does not, because the blur destroys exactly the local phase
    alignment it measures.
    """
    image = phantom[0]
    blurred = rgb(ndimage.gaussian_filter(image, 2.0))
    reference = rgb(image)

    assert calculate_ms_ssim(blurred, reference) > 0.95
    assert calculate_fsim(blurred, reference) < 0.85


def test_ms_ssim_reduces_its_level_count_on_a_small_image():
    assert ms_ssim_levels(416, 416) == 5
    assert ms_ssim_levels(32, 32) < 5
    assert ms_ssim_levels(8, 8) == 1


def test_ms_ssim_still_returns_a_number_on_a_tiny_crop():
    rng = np.random.default_rng(2)
    target = rgb(rng.random((24, 24)) * 255)
    assert 0.0 <= calculate_ms_ssim(target, target) <= 1.0 + 1e-9


def test_vif_penalises_smoothing_more_than_it_penalises_matched_noise(phantom):
    """VIF is an information ratio, so erasing texture costs more than adding it."""
    image = phantom[0]
    reference = rgb(image)
    rng = np.random.default_rng(3)

    blurred = ndimage.gaussian_filter(image, 1.5)
    noisy = image + rng.standard_normal(image.shape) * float(
        np.sqrt(np.mean((blurred - image) ** 2))
    )
    assert calculate_vif(rgb(blurred), reference) < calculate_vif(rgb(noisy), reference)


def test_unknown_fullref_metric_is_rejected(phantom):
    image = rgb(phantom[0])
    with pytest.raises(KeyError, match="unknown full-reference metric"):
        fullref_metrics(image, image, metrics=["NOT-A-METRIC"])


def test_a_metric_that_cannot_be_computed_becomes_nan_not_a_crash():
    """A 4-pixel crop is too small for HaarPSI; the run must not stop."""
    tiny = rgb(np.zeros((4, 4)))
    assert np.isnan(fullref_metrics(tiny, tiny, metrics=["HaarPSI"])["HaarPSI"])


# --------------------------------------------------------------------------
# CT physics
# --------------------------------------------------------------------------


def test_hu_transform_defaults_to_identity_and_carries_no_unit():
    transform = HUTransform()
    assert transform.gain == 1.0
    assert transform.label("HU-MAE") == "HU-MAE"


def test_hu_transform_labels_only_once_a_real_scale_is_set():
    assert HUTransform(mode="linear", slope=2.0).label("HU-MAE") == "HU-MAE [HU]"
    assert HUTransform(mode="mu_water", scale=0.002).gain == pytest.approx(
        1000.0 * 0.002 / 0.192
    )


def test_hu_transform_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="identity"):
        _ = HUTransform(mode="hounsfield").gain


def test_hu_transform_rejects_unknown_config_keys():
    with pytest.raises(ValueError, match="unknown HUTransform keys"):
        HUTransform.from_config({"mode": "linear", "sloop": 2.0})


def test_hu_bias_recovers_a_pure_offset_exactly(phantom):
    image, _, body = phantom
    shifted = image + 12.0 * body
    mae, bias = calculate_hu_error(shifted, image, region=body)
    assert bias == pytest.approx(12.0)
    assert mae == pytest.approx(12.0)


def test_hu_bias_separates_a_systematic_shift_from_symmetric_noise(phantom):
    """PSNR conflates these; the point of reporting the signed bias is that it does not."""
    image, _, body = phantom
    rng = np.random.default_rng(5)

    shifted = image + 12.0 * body
    noisy = image + 12.0 * rng.standard_normal(image.shape) * body

    assert calculate_psnr(rgb(shifted), rgb(image), True) == pytest.approx(
        calculate_psnr(rgb(noisy), rgb(image), True), abs=1.5
    )
    assert abs(calculate_hu_error(shifted, image, region=body)[1]) > 10.0
    assert abs(calculate_hu_error(noisy, image, region=body)[1]) < 1.0


def test_hu_error_scales_with_the_transform_gain(phantom):
    image, _, body = phantom
    shifted = image + 3.0 * body
    plain, _ = calculate_hu_error(shifted, image, region=body)
    scaled, _ = calculate_hu_error(
        shifted, image, HUTransform(mode="linear", slope=4.0), region=body
    )
    assert scaled == pytest.approx(plain * 4.0)


def test_body_mask_excludes_air_and_keeps_one_component(phantom):
    image, _, body = phantom
    mask = body_mask(image)
    assert mask.sum() == pytest.approx(body.sum(), rel=0.1)
    assert ndimage.label(mask)[1] == 1


def test_homogeneous_mask_avoids_organ_boundaries(phantom):
    image, _, body = phantom
    flat = homogeneous_mask(image, within=body)
    edges = np.abs(ndimage.laplace(image))
    assert edges[flat].mean() < edges[body].mean()


def test_noise_sd_ratio_falls_below_one_for_smoothing_and_above_for_noise(phantom):
    image, _, body = phantom
    rng = np.random.default_rng(6)
    flat = homogeneous_mask(image, within=body)

    assert calculate_noise_sd_ratio(ndimage.gaussian_filter(image, 2.0), image, flat) < 0.7
    assert calculate_noise_sd_ratio(
        image + 5.0 * rng.standard_normal(image.shape), image, flat
    ) > 1.3


def test_sharpness_ratio_is_two_sided(phantom):
    image, _, body = phantom
    blurred = ndimage.gaussian_filter(image, 2.0)
    sharpened = image + 1.5 * (image - ndimage.gaussian_filter(image, 2.0))

    assert calculate_sharpness_ratio(blurred, image, body) < 1.0
    assert calculate_sharpness_ratio(sharpened, image, body) > 1.0


def test_artifact_index_is_not_reduced_to_zero_by_blurring(phantom):
    """The absolute value is what stops over-smoothing scoring as artifact-free."""
    image, _, body = phantom
    flat = homogeneous_mask(image, within=body)
    assert calculate_artifact_index(ndimage.gaussian_filter(image, 2.0), image, flat) > 1.0


def test_noise_frequency_separates_shading_from_grain(phantom):
    image, _, body = phantom
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]

    shading = image + 8.0 * np.sin(2 * np.pi * xx / 120.0) * body
    grain = image + 8.0 * rng.standard_normal(image.shape) * body

    f_shading, low_shading = calculate_noise_frequency(shading, image, body)
    f_grain, low_grain = calculate_noise_frequency(grain, image, body)

    assert f_shading < f_grain
    assert low_shading > low_grain


def test_edge_preservation_collapses_under_blur_but_survives_noise(phantom):
    image, _, body = phantom
    rng = np.random.default_rng(8)
    blurred = ndimage.gaussian_filter(image, 2.5)
    noisy = image + float(np.sqrt(np.mean((blurred - image) ** 2))) * rng.standard_normal(
        image.shape
    )
    assert calculate_edge_preservation(blurred, image, body) < calculate_edge_preservation(
        noisy, image, body
    )


def test_ct_metrics_returns_raw_values_for_the_two_sided_ratios(phantom):
    image, mask, _ = phantom
    scores = ct_metrics(ndimage.gaussian_filter(image, 2.0), image, metal_mask=mask)
    assert scores["NoiseSDRatio_raw"] < 1.0
    assert scores["NoiseSDRatio"] == pytest.approx(abs(scores["NoiseSDRatio_raw"] - 1.0))
    assert scores["SharpnessRatio"] == pytest.approx(abs(scores["SharpnessRatio_raw"] - 1.0))


def test_ct_metrics_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        ct_metrics(np.zeros((8, 8)), np.zeros((9, 9)))


# --------------------------------------------------------------------------
# spatial
# --------------------------------------------------------------------------


def test_metal_distance_is_zero_inside_the_implant(phantom):
    _, mask, _ = phantom
    distance = metal_distance(mask)
    assert distance[mask].max() == 0.0
    assert distance[~mask].min() > 0.0


def test_metal_distance_is_infinite_when_there_is_no_metal():
    assert np.isinf(metal_distance(np.zeros((16, 16), dtype=bool))).all()


def test_spatial_metrics_are_all_nan_without_a_mask(phantom):
    image = phantom[0]
    scores = spatial_metrics(image, image, np.zeros(image.shape, dtype=bool))
    assert scores and all(np.isnan(value) for value in scores.values())


def test_ring_mae_localises_error_the_global_mean_dilutes(phantom):
    """A defect confined to the metal rim barely moves a global metric."""
    image, mask, _ = phantom
    distance = metal_distance(mask)
    damaged = image + 30.0 * ((distance > 0) & (distance <= 12))

    assert calculate_ring_mae(damaged, image, mask) > 10.0
    assert np.abs(damaged - image).mean() < 1.5


def test_banded_mae_decays_for_localised_error_and_stays_flat_for_global_error(phantom):
    image, mask, body = phantom
    rng = np.random.default_rng(9)
    distance = metal_distance(mask)

    localised = image + 20.0 * np.exp(-distance / 12.0) * body
    # noise everywhere, not only in the body: the far band reaches outside the
    # patient, and masking the noise there would make the profile look decaying
    # for a reason that has nothing to do with distance from the metal
    uniform = image + 4.0 * rng.standard_normal(image.shape)

    near, mid, far = calculate_banded_mae(localised, image, mask)
    assert near > mid > far

    near, mid, far = calculate_banded_mae(uniform, image, mask)
    assert max(near, mid, far) / max(min(near, mid, far), 1e-9) < 1.5


def test_local_ssim_has_more_headroom_than_global_ssim(phantom):
    """The whole argument for reporting it: global SSIM has saturated here."""
    from mareval.metrics.image import calculate_ssim

    image, mask, body = phantom
    distance = metal_distance(mask)
    damaged = np.clip(image + 25.0 * np.exp(-distance / 15.0) * body, 0, 255)

    global_drop = 1.0 - calculate_ssim(rgb(damaged), rgb(image), True)
    local_drop = 1.0 - calculate_local_ssim(damaged, image, mask)
    assert local_drop > global_drop


def test_gradient_cosine_is_one_for_a_contrast_change_and_falls_for_rotation(phantom):
    """Direction, not magnitude: scaling contrast leaves edge direction intact."""
    image, _, body = phantom
    assert calculate_gradient_cosine(image * 1.3, image, body) == pytest.approx(1.0, abs=1e-6)
    assert calculate_gradient_cosine(np.rot90(image), image, body) < 0.9


def test_streak_index_is_higher_for_oriented_residual_than_for_isotropic_noise(phantom):
    """The metric that tells a surviving streak from equal-power grain."""
    image, mask, _ = phantom
    degraded = matched_degradations(phantom)
    streak = calculate_streak_index(degraded["streak"], image, mask)
    grain = calculate_streak_index(degraded["grain"], image, mask)
    assert streak > grain


def test_equal_rmse_failure_modes_are_separated_by_the_new_families(phantom):
    """The single test this whole addition exists to make pass.

    Three degradations with the same RMSE and PSNR within a fraction of a dB:
    a residual streak, isotropic grain, and over-smoothing. The core metrics
    cannot rank them; the new families must.
    """
    image, mask, _ = phantom
    degraded = matched_degradations(phantom)
    reference = rgb(image)

    psnrs = {
        name: calculate_psnr(rgb(value), reference, True)
        for name, value in degraded.items()
    }
    assert max(psnrs.values()) - min(psnrs.values()) < 1.0, psnrs

    streak_index = {
        name: calculate_streak_index(value, image, mask) for name, value in degraded.items()
    }
    assert max(streak_index, key=streak_index.get) == "streak", streak_index

    sharpness = {
        name: calculate_sharpness_ratio(value, image) for name, value in degraded.items()
    }
    assert sharpness["blur"] < 0.95 < sharpness["grain"]


# --------------------------------------------------------------------------
# wiring
# --------------------------------------------------------------------------


def test_every_declared_metric_has_a_direction_and_a_format():
    from mareval.metrics.aggregate import FORMATS

    for name in METRIC_ORDER:
        assert name in HIGHER_IS_BETTER, name
        assert name in FORMATS, name


def test_metric_families_partition_the_metric_order():
    from itertools import chain

    assert sorted(chain.from_iterable(METRIC_FAMILIES.values())) == sorted(METRIC_ORDER)


def test_resolve_metric_names_expands_families_in_table_order():
    assert resolve_metric_names(["core"]) == ["PSNR", "SSIM", "RMSE"]
    assert resolve_metric_names("all") == METRIC_ORDER
    assert resolve_metric_names(["spatial", "core"])[:3] == ["PSNR", "SSIM", "RMSE"]


def test_resolve_metric_names_accepts_a_bare_metric_name():
    assert resolve_metric_names(["PSNR", "FSIM"]) == ["PSNR", "FSIM"]


def test_resolve_metric_names_deduplicates():
    assert resolve_metric_names(["core", "core", "PSNR"]) == ["PSNR", "SSIM", "RMSE"]


def test_resolve_metric_names_rejects_a_typo():
    with pytest.raises(ValueError, match="unknown metric or family"):
        resolve_metric_names(["spatal"])


def test_default_scoring_is_unchanged_by_this_addition(gray_pair):
    """The published protocol must be reachable and byte-identical."""
    prediction, target = gray_pair
    assert set(score_pair(prediction, target)) == {"PSNR", "SSIM", "RMSE"}


def test_extended_families_only_ever_add_columns(gray_pair):
    prediction, target = gray_pair
    core = score_pair(prediction, target)
    wide = score_pair(prediction, target, metrics=["core", "fullref"])
    for name, value in core.items():
        assert wide[name] == pytest.approx(value)
    assert set(wide) > set(core)


def test_spatial_family_is_nan_when_the_mask_is_omitted(gray_pair):
    prediction, target = gray_pair
    record = score_pair(prediction, target, metrics=["spatial"])
    assert np.isnan(record["RingMAE"])


def test_a_mismatched_mask_is_dropped_rather_than_broadcast(gray_pair, caplog):
    prediction, target = gray_pair
    record = score_pair(
        prediction, target, mask=np.ones((7, 7)), metrics=["spatial"]
    )
    assert np.isnan(record["RingMAE"])


def test_scoring_with_a_mask_produces_finite_spatial_metrics(gray_pair):
    prediction, target = gray_pair
    mask = np.zeros((32, 32), dtype=np.float32)
    mask[13:19, 13:19] = 1.0
    record = score_pair(prediction, target, mask=mask, metrics=["spatial"])
    assert np.isfinite(record["RingMAE"])
    assert np.isfinite(record["TissueMAE"])
