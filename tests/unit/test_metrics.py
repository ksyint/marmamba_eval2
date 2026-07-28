"""Metrics, the two scoring representations, and aggregation."""

from __future__ import annotations

import numpy as np
import pytest

from mareval.engine.evaluate import score_pair, score_saved_directory
from mareval.metrics.aggregate import (
    HIGHER_IS_BETTER,
    aggregate_by_group,
    compare_models,
    format_table,
    summarize_metric,
)
from mareval.metrics.image import calculate_psnr, calculate_rmse, calculate_ssim
from mareval.utils.imaging import save_png, to_float_gray, to_uint8_bgr


def uint8_pair(seed=0, noise=20):
    rng = np.random.default_rng(seed)
    target = (rng.random((32, 32, 3)) * 255).astype(np.uint8)
    prediction = np.clip(
        target.astype(int) + rng.integers(-noise, noise, target.shape), 0, 255
    ).astype(np.uint8)
    return prediction, target


def test_identical_images_are_perfect():
    _, target = uint8_pair()
    assert calculate_psnr(target, target, test_y_channel=True) == float("inf")
    assert calculate_ssim(target, target, test_y_channel=True) == pytest.approx(1.0)
    assert calculate_rmse(target, target) == 0.0


def test_more_noise_lowers_psnr():
    light, target = uint8_pair(noise=5)
    heavy, _ = uint8_pair(noise=60)
    assert calculate_psnr(light, target, test_y_channel=True) > calculate_psnr(
        heavy, target, test_y_channel=True
    )


def test_rmse_is_symmetric_and_matches_the_definition():
    prediction, target = uint8_pair()
    expected = np.sqrt(np.mean((prediction.astype(np.float32) - target) ** 2))
    assert calculate_rmse(prediction, target) == pytest.approx(expected, rel=1e-5)
    assert calculate_rmse(target, prediction) == pytest.approx(expected, rel=1e-5)


def test_rmse_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        calculate_rmse(np.zeros((4, 4)), np.zeros((5, 5)))


def test_rmse_needs_no_torch():
    """It is pure numpy so the metric layer imports on a torch-free machine."""
    import mareval.metrics.image as module

    assert "torch" not in module.__dict__


def test_float_chw_becomes_uint8_bgr(gray_pair):
    prediction, _ = gray_pair
    converted = to_uint8_bgr(prediction)
    assert converted.shape == (32, 32, 3)
    assert converted.dtype == np.uint8


def test_uint8_input_is_passed_through_not_reclipped():
    """Re-running the float branch on a uint8 image would clip 0..255 to 0..1."""
    prediction, _ = uint8_pair()
    assert np.array_equal(to_uint8_bgr(prediction), prediction)


def test_to_float_gray_rescales_uint8():
    array = np.full((4, 4, 3), 255, dtype=np.uint8)
    assert to_float_gray(array).max() == pytest.approx(1.0)


def test_png_round_trip_is_lossless(tmp_path, gray_pair):
    import cv2

    prediction, _ = gray_pair
    path = save_png(prediction, tmp_path / "x.png")
    assert np.array_equal(cv2.imread(str(path), cv2.IMREAD_COLOR), to_uint8_bgr(prediction))


def test_png_and_tensor_sources_both_produce_all_three_metrics(gray_pair):
    prediction, target = gray_pair
    for source in ("png", "tensor"):
        record = score_pair(prediction, target, source)
        assert set(record) == {"PSNR", "SSIM", "RMSE"}


def test_the_two_sources_disagree_slightly(gray_pair):
    """Quantisation and the luma conversion make them non-interchangeable."""
    prediction, target = gray_pair
    png = score_pair(prediction, target, "png")
    tensor = score_pair(prediction, target, "tensor")
    assert png["PSNR"] != pytest.approx(tensor["PSNR"], abs=1e-6)


def test_unknown_metric_source_is_rejected(gray_pair):
    prediction, target = gray_pair
    with pytest.raises(ValueError, match="metric_source"):
        score_pair(prediction, target, "jpeg")


def test_in_memory_scoring_matches_scoring_from_disk(tmp_path, gray_pair):
    """The published protocol scores PNGs; both paths must agree exactly."""
    prediction, target = gray_pair
    for group in ("Large", "Tiny"):
        for index in range(2):
            save_png(prediction, tmp_path / group / "output" / f"{index}.png")
            save_png(target, tmp_path / group / "gt" / f"{index}.png")

    in_memory = score_pair(prediction, target, "png")
    from_disk = score_saved_directory(tmp_path)[0]
    for metric in ("PSNR", "SSIM", "RMSE"):
        assert from_disk[metric] == pytest.approx(in_memory[metric])


def test_rescoring_pairs_by_filename_not_by_position(tmp_path, gray_pair):
    prediction, target = gray_pair
    save_png(prediction, tmp_path / "Large" / "output" / "10.png")
    save_png(prediction, tmp_path / "Large" / "output" / "2.png")
    save_png(target, tmp_path / "Large" / "gt" / "10.png")
    save_png(target, tmp_path / "Large" / "gt" / "2.png")
    records = score_saved_directory(tmp_path)
    assert sorted(r["sample_id"] for r in records) == ["10", "2"]


def test_rescoring_skips_unpaired_files(tmp_path, gray_pair):
    prediction, target = gray_pair
    save_png(prediction, tmp_path / "Large" / "output" / "a.png")
    save_png(prediction, tmp_path / "Large" / "output" / "orphan.png")
    save_png(target, tmp_path / "Large" / "gt" / "a.png")
    assert len(score_saved_directory(tmp_path)) == 1


def records():
    return [
        {"group": "Large", "PSNR": 30.0, "SSIM": 0.90, "RMSE": 8.0},
        {"group": "Large", "PSNR": 32.0, "SSIM": 0.92, "RMSE": 7.0},
        {"group": "Tiny", "PSNR": 40.0, "SSIM": 0.98, "RMSE": 3.0},
    ]


def test_aggregate_reports_mean_and_std_per_group():
    aggregate = aggregate_by_group(records())
    assert aggregate["Large"]["PSNR"]["mean"] == pytest.approx(31.0)
    assert aggregate["Large"]["PSNR"]["std"] == pytest.approx(1.0)
    assert aggregate["Large"]["num_images"]["count"] == 2


def test_aggregate_always_adds_an_all_row():
    aggregate = aggregate_by_group(records())
    assert aggregate["All"]["num_images"]["count"] == 3


def test_groups_come_out_in_paper_order():
    aggregate = aggregate_by_group(records())
    assert list(aggregate) == ["Large", "Tiny", "All"]


def test_infinite_psnr_is_excluded_not_propagated():
    """A prediction identical to the target would otherwise poison the mean."""
    rows = [{"group": "Tiny", "PSNR": 40.0}, {"group": "Tiny", "PSNR": float("inf")}]
    stats = aggregate_by_group(rows)["Tiny"]["PSNR"]
    assert stats["mean"] == pytest.approx(40.0)
    assert stats["dropped"] == 1


def test_summarize_all_non_finite():
    stats = summarize_metric([float("inf"), float("nan")])
    assert stats["count"] == 0 and np.isnan(stats["mean"])


def test_format_table_renders_every_group():
    table = format_table(aggregate_by_group(records()))
    assert "| Large |" in table and "| All |" in table and "PSNR" in table


def test_metric_directions_are_declared():
    assert HIGHER_IS_BETTER["PSNR"] and HIGHER_IS_BETTER["SSIM"]
    assert not HIGHER_IS_BETTER["RMSE"] and not HIGHER_IS_BETTER["LPIPS"]


def test_comparison_marks_the_best_per_metric_direction():
    good = aggregate_by_group([{"group": "All", "PSNR": 35.0, "RMSE": 4.0}])
    bad = aggregate_by_group([{"group": "All", "PSNR": 30.0, "RMSE": 9.0}])
    table = compare_models({"good": good, "bad": bad}, group="All")
    good_row = [line for line in table.splitlines() if line.startswith("| good")][0]
    bad_row = [line for line in table.splitlines() if line.startswith("| bad")][0]
    assert "**" in good_row and "**" not in bad_row


def test_comparison_handles_a_model_missing_a_metric():
    with_lpips = aggregate_by_group([{"group": "All", "PSNR": 30.0, "LPIPS": 0.1}])
    without = aggregate_by_group([{"group": "All", "PSNR": 31.0}])
    table = compare_models({"a": with_lpips, "b": without}, group="All")
    assert "-" in table
