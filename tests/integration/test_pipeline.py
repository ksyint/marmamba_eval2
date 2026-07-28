"""End-to-end pipeline with a stand-in model.

The real backbones need torch, so these tests substitute a trivial callable
that returns a perturbed copy of its input.  That still exercises the whole
chain — dataset -> preprocessing -> scoring -> aggregation -> reporting — and
catches the wiring bugs that unit tests on individual pieces miss.

The tests that need a real forward pass are marked ``@pytest.mark.torch`` and
skip automatically when torch is absent.
"""

from __future__ import annotations

import numpy as np
import pytest

from mareval.data.syn_deeplesion import SynDeepLesionDataset
from mareval.engine.evaluate import evaluate_predictions
from mareval.engine.inference import Prediction, latency_summary
from mareval.metrics.aggregate import aggregate_by_group, compare_models, format_table
from mareval.utils.io import dump_csv, dump_json, load_json


def fake_restore(sample, strength=0.5):
    """Pretend to remove artifacts: move the input part-way toward the target."""
    output = sample.input + strength * (sample.gt - sample.input)
    return output[None, None].astype(np.float32)


def build_predictions(dataset, test_mode="no_metal"):
    predictions = []
    for index, sample in enumerate(dataset):
        output = fake_restore(sample)
        gt = sample.gt[None, None].astype(np.float32)
        mask = sample.mask[None, None].astype(np.float32)
        if test_mode == "no_metal":
            output = output.copy()
            gt = gt.copy()
            output[mask == 1] = 0
            gt[mask == 1] = 0
        predictions.append(
            Prediction(
                sample_id=sample.sample_id,
                group=sample.group,
                output=output,
                gt=gt,
                mask=mask,
                latency_s=0.01 + 0.001 * index,
            )
        )
    return predictions


def test_full_pipeline_produces_a_grouped_table(syn_root, tmp_path):
    dataset = SynDeepLesionDataset(syn_root, size=32)
    records = evaluate_predictions(
        build_predictions(dataset), save_dir=tmp_path, progress=False
    )

    assert len(records) == len(dataset) == 30
    aggregate = aggregate_by_group(records)
    assert set(aggregate) >= {"Large", "Medium", "Small", "Tiny", "All"}
    assert aggregate["All"]["num_images"]["count"] == 30

    table = format_table(aggregate)
    for group in ("Large", "Medium", "Small", "Tiny", "All"):
        assert f"| {group} |" in table


def test_images_are_written_for_every_group(syn_root, tmp_path):
    dataset = SynDeepLesionDataset(syn_root, limit=1, size=32)
    evaluate_predictions(build_predictions(dataset), save_dir=tmp_path, progress=False)
    written = sorted(p.name for p in tmp_path.iterdir())
    assert written == ["Large", "Medium", "Small", "Tiny"]
    for group in written:
        assert (tmp_path / group / "output").is_dir()
        assert (tmp_path / group / "gt").is_dir()


def test_a_better_model_scores_better(syn_root):
    """Guards the direction of the whole chain, not just one metric."""
    dataset = SynDeepLesionDataset(syn_root, limit=2, size=32)

    def score(strength):
        predictions = []
        for sample in dataset:
            output = sample.input + strength * (sample.gt - sample.input)
            predictions.append(
                Prediction(
                    sample_id=sample.sample_id,
                    group=sample.group,
                    output=output[None, None].astype(np.float32),
                    gt=sample.gt[None, None].astype(np.float32),
                )
            )
        records = evaluate_predictions(predictions, progress=False)
        return aggregate_by_group(records)["All"]

    weak = score(0.2)
    strong = score(0.95)
    assert strong["PSNR"]["mean"] > weak["PSNR"]["mean"]
    assert strong["SSIM"]["mean"] > weak["SSIM"]["mean"]
    assert strong["RMSE"]["mean"] < weak["RMSE"]["mean"]


def test_no_metal_and_has_metal_disagree(syn_root):
    dataset = SynDeepLesionDataset(syn_root, limit=2, mask_indices=[1], size=32)
    excluded = aggregate_by_group(
        evaluate_predictions(build_predictions(dataset, "no_metal"), progress=False)
    )["All"]
    included = aggregate_by_group(
        evaluate_predictions(build_predictions(dataset, "has_metal"), progress=False)
    )["All"]
    assert excluded["PSNR"]["mean"] != pytest.approx(included["PSNR"]["mean"])


def test_summary_json_round_trips(syn_root, tmp_path):
    dataset = SynDeepLesionDataset(syn_root, limit=1, size=32)
    predictions = build_predictions(dataset)
    records = evaluate_predictions(predictions, progress=False)

    summary = {
        "model": {"display_name": "Fake", "num_parameters_millions": 0.1},
        "dataset": dataset.summary(),
        "latency": latency_summary(predictions),
        "aggregate": aggregate_by_group(records),
    }
    dump_json(summary, tmp_path / "summary.json")
    dump_csv(records, tmp_path / "per_image.csv")

    restored = load_json(tmp_path / "summary.json")
    assert restored["dataset"]["num_images"] == 10
    assert restored["aggregate"]["All"]["num_images"]["count"] == 10
    assert len((tmp_path / "per_image.csv").read_text().strip().splitlines()) == 11


def test_comparison_across_two_runs(syn_root):
    dataset = SynDeepLesionDataset(syn_root, limit=1, size=32)
    summaries = {}
    for label, strength in (("ModelA", 0.9), ("ModelB", 0.3)):
        predictions = []
        for sample in dataset:
            output = sample.input + strength * (sample.gt - sample.input)
            predictions.append(
                Prediction(
                    sample_id=sample.sample_id,
                    group=sample.group,
                    output=output[None, None].astype(np.float32),
                    gt=sample.gt[None, None].astype(np.float32),
                )
            )
        summaries[label] = aggregate_by_group(
            evaluate_predictions(predictions, progress=False)
        )

    table = compare_models(summaries, group="All")
    model_a_row = [line for line in table.splitlines() if line.startswith("| ModelA")][0]
    assert "**" in model_a_row, "the better model should be marked"


@pytest.mark.torch
def test_registry_can_instantiate_every_torch_free_backbone():
    """MARViT / MARformer / MARPVT must build without mamba_ssm."""
    from mareval.models.registry import build_model

    for name in ("marvit", "marformer", "marpvt"):
        model = build_model(name, dim=4, depth=[1, 1, 1, 1, 1])
        assert sum(p.numel() for p in model.parameters()) > 0


@pytest.mark.torch
def test_forward_pass_preserves_spatial_size():
    import torch

    from mareval.models.registry import build_model

    model = build_model("marformer", dim=4, depth=[1, 1, 1, 1], num_heads=[1, 1, 1, 1])
    with torch.no_grad():
        output = model(torch.zeros(1, 1, 64, 64))
    assert output.shape == (1, 1, 64, 64)
