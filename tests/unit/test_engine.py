"""Engine behaviour that does not require a forward pass."""

from __future__ import annotations

import numpy as np
import pytest

from mareval.engine.evaluate import evaluate_predictions
from mareval.engine.inference import Prediction, latency_summary
from mareval.engine.profile import format_profile_table


def prediction(sample_id="a_0", group="Large", latency=0.02, with_gt=True):
    rng = np.random.default_rng(abs(hash(sample_id)) % 2 ** 32)
    gt = rng.random((1, 1, 16, 16)).astype(np.float32)
    output = np.clip(gt + 0.01 * rng.standard_normal(gt.shape), 0, 1).astype(np.float32)
    return Prediction(
        sample_id=sample_id,
        group=group,
        output=output,
        gt=gt if with_gt else None,
        mask=np.zeros_like(gt),
        latency_s=latency,
    )


def test_latency_summary_drops_the_first_measurement():
    """The first image pays for lazy CUDA init even after warm-up."""
    predictions = [prediction(f"a_{i}", latency=lat) for i, lat in enumerate([1.0, 0.1, 0.1])]
    summary = latency_summary(predictions, drop_first=1)
    assert summary["mean_s"] == pytest.approx(0.1)
    assert summary["count"] == 2
    assert summary["dropped_first"] == 1


def test_latency_summary_reports_fps():
    predictions = [prediction(f"a_{i}", latency=0.05) for i in range(3)]
    assert latency_summary(predictions)["fps"] == pytest.approx(20.0)


def test_latency_summary_of_a_single_image_is_empty_after_dropping():
    assert latency_summary([prediction()])["count"] == 0


def test_evaluate_scores_every_prediction():
    predictions = [prediction("a_0", "Large"), prediction("b_1", "Tiny")]
    records = evaluate_predictions(predictions, progress=False)
    assert len(records) == 2
    assert {r["group"] for r in records} == {"Large", "Tiny"}
    assert all({"PSNR", "SSIM", "RMSE"} <= set(r) for r in records)


def test_evaluate_carries_latency_into_the_records():
    records = evaluate_predictions([prediction(latency=0.033)], progress=False)
    assert records[0]["latency_s"] == pytest.approx(0.033)


def test_evaluate_writes_the_upstream_directory_layout(tmp_path):
    evaluate_predictions([prediction("a_0", "Large")], save_dir=tmp_path, progress=False)
    for kind in ("output", "gt", "mask"):
        assert (tmp_path / "Large" / kind / "a_0.png").is_file()


def test_evaluate_skips_saving_when_no_directory_given(tmp_path):
    evaluate_predictions([prediction()], save_dir=None, progress=False)
    assert not list(tmp_path.iterdir())


def test_scoring_without_ground_truth_explains_why():
    with pytest.raises(ValueError, match="CLINIC-metal"):
        evaluate_predictions([prediction(with_gt=False)], progress=False)


def test_lpips_is_only_called_when_a_scorer_is_supplied():
    class Recorder:
        calls = 0

        def score(self, a, b):
            Recorder.calls += 1
            return 0.25

    records = evaluate_predictions([prediction()], lpips_scorer=Recorder(), progress=False)
    assert records[0]["LPIPS"] == pytest.approx(0.25)
    assert Recorder.calls == 1

    plain = evaluate_predictions([prediction()], progress=False)
    assert "LPIPS" not in plain[0]


def test_profile_table_renders_missing_fields_as_dashes():
    table = format_profile_table({
        "marvit": {"display_name": "MARViT", "num_parameters_millions": 1.2,
                   "macs": None, "latency": None, "memory": {"measured": False}},
    })
    assert "MARViT" in table and "-" in table
