"""Paired statistics: alignment, clustered resampling, FDR and the gate.

The load-bearing tests here are the ones that show the machinery *refusing* a
claim: that a naive interval and a patient-clustered interval disagree when the
design is nested, that a mis-ordered pair of runs cannot be silently compared,
and that a single unfavourable endpoint fails the whole gate.  A statistics
layer that only ever agrees with you is not doing anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from mareval.metrics.stats import (
    align_records,
    benjamini_hochberg,
    bootstrap_ci,
    compare_endpoint,
    compare_endpoints,
    format_hardening_table,
    paired_differences,
    promotion_gate,
    wilcoxon_p,
    win_rate,
)


def make_runs(gain=0.3, patient_spread=0.0, noise=0.15, patients=12, slices=8,
              masks=10, seed=0):
    """Two runs over a nested design, with a per-patient component in the gain."""
    rng = np.random.default_rng(seed)
    method, baseline = [], []
    for patient in range(patients):
        patient_gain = gain + rng.normal(0.0, patient_spread)
        for slice_index in range(slices):
            for mask in range(masks):
                base = 45.0 + rng.normal(0.0, 2.0)
                identity = {
                    "sample_id": f"{patient:02d}{slice_index:02d}_{mask}",
                    "case_id": f"{patient:02d}{slice_index:02d}",
                    "patient": f"{patient:02d}",
                    "group": ["Large", "Medium", "Small", "Tiny"][mask % 4],
                }
                baseline.append({**identity, "PSNR": base, "RMSE": 1.0})
                method.append({
                    **identity,
                    "PSNR": base + patient_gain + rng.normal(0.0, noise),
                    "RMSE": 1.0 - 0.05,
                })
    return method, baseline


# --------------------------------------------------------------------------
# pairing
# --------------------------------------------------------------------------


def test_alignment_matches_by_identifier_not_by_position():
    a = [{"sample_id": "b", "PSNR": 2.0}, {"sample_id": "a", "PSNR": 1.0}]
    b = [{"sample_id": "a", "PSNR": 0.0}, {"sample_id": "b", "PSNR": 0.0}]
    aligned_a, aligned_b, ids = align_records(a, b)
    assert ids == ["a", "b"]
    assert [record["PSNR"] for record in aligned_a] == [1.0, 2.0]


def test_alignment_keeps_only_the_intersection():
    a = [{"sample_id": "a"}, {"sample_id": "b"}]
    b = [{"sample_id": "b"}, {"sample_id": "c"}]
    _, _, ids = align_records(a, b)
    assert ids == ["b"]


def test_differences_are_oriented_so_positive_always_favours_the_method():
    a = [{"sample_id": "x", "PSNR": 41.0, "RMSE": 0.9}]
    b = [{"sample_id": "x", "PSNR": 40.0, "RMSE": 1.0}]
    assert paired_differences(a, b, "PSNR", higher_is_better=True)[0][0] == pytest.approx(1.0)
    assert paired_differences(a, b, "RMSE", higher_is_better=False)[0][0] == pytest.approx(0.1)


def test_non_finite_pairs_are_dropped_not_propagated():
    """An identical prediction gives infinite PSNR and would poison the vector."""
    a = [{"sample_id": "x", "PSNR": float("inf")}, {"sample_id": "y", "PSNR": 41.0}]
    b = [{"sample_id": "x", "PSNR": 40.0}, {"sample_id": "y", "PSNR": 40.0}]
    differences, _ = paired_differences(a, b, "PSNR")
    assert differences.tolist() == [1.0]


def test_a_missing_metric_on_one_side_is_skipped():
    a = [{"sample_id": "x", "PSNR": 41.0}, {"sample_id": "y"}]
    b = [{"sample_id": "x", "PSNR": 40.0}, {"sample_id": "y", "PSNR": 40.0}]
    assert paired_differences(a, b, "PSNR")[0].size == 1


# --------------------------------------------------------------------------
# resampling
# --------------------------------------------------------------------------


def test_bootstrap_recovers_the_mean_and_brackets_it():
    rng = np.random.default_rng(1)
    values = rng.normal(0.5, 1.0, size=500)
    result = bootstrap_ci(values, replicates=2000)
    assert result["mean"] == pytest.approx(values.mean())
    assert result["low"] < result["mean"] < result["high"]


def test_bootstrap_is_reproducible_for_a_fixed_seed():
    values = np.random.default_rng(2).normal(size=200)
    first = bootstrap_ci(values, replicates=500, seed=19)
    second = bootstrap_ci(values, replicates=500, seed=19)
    assert first == second


def test_bootstrap_on_an_empty_vector_is_nan_not_an_exception():
    result = bootstrap_ci([])
    assert result["n"] == 0 and np.isnan(result["mean"])


def test_clustered_bootstrap_rejects_a_mismatched_label_vector():
    with pytest.raises(ValueError, match="clusters has"):
        bootstrap_ci([1.0, 2.0, 3.0], clusters=["a", "b"])


def test_clustering_widens_the_interval_when_the_effect_is_patient_correlated():
    """The reason the protocol resamples patients as well as slices.

    When the *improvement itself* varies between patients, 960 cases carry far
    less information than 960 independent observations. A case-level interval
    understates the standard error; a patient-level one does not.
    """
    method, baseline = make_runs(gain=0.3, patient_spread=0.35, noise=0.05, seed=3)
    result = compare_endpoint(
        method, baseline, "PSNR", cluster_keys=("patient",), replicates=2000
    )
    case = result["levels"]["case"]
    patient = result["levels"]["patient"]
    assert (patient["high"] - patient["low"]) > 3 * (case["high"] - case["low"])


def test_a_patient_correlated_effect_can_fail_at_the_patient_level_only():
    """Exactly the overclaim the two-level analysis exists to catch."""
    method, baseline = make_runs(gain=0.10, patient_spread=0.40, noise=0.05, seed=5)
    result = compare_endpoint(
        method, baseline, "PSNR", cluster_keys=("patient",), replicates=3000
    )
    assert result["levels"]["case"]["low"] > 0
    assert result["levels"]["patient"]["low"] < 0
    assert result["favourable"] is False


def test_clustering_changes_little_when_the_differences_are_independent():
    """Pairing already removes the shared patient effect, so nothing is lost."""
    method, baseline = make_runs(gain=0.3, patient_spread=0.0, noise=0.2, seed=7)
    result = compare_endpoint(
        method, baseline, "PSNR", cluster_keys=("patient",), replicates=2000
    )
    case = result["levels"]["case"]
    patient = result["levels"]["patient"]
    width_ratio = (patient["high"] - patient["low"]) / (case["high"] - case["low"])
    assert 0.5 < width_ratio < 2.0


def test_win_rate_and_mean_answer_different_questions():
    """Many small wins, one large loss: the mean says no, the win rate says yes."""
    values = [0.1] * 9 + [-5.0]
    assert win_rate(values) == pytest.approx(0.9)
    assert np.mean(values) < 0


def test_win_rate_of_an_empty_vector_is_nan():
    assert np.isnan(win_rate([]))


def test_wilcoxon_detects_a_consistent_shift():
    rng = np.random.default_rng(9)
    assert wilcoxon_p(rng.normal(1.0, 0.2, 60)) < 1e-6


def test_wilcoxon_is_nan_when_there_is_too_little_data():
    assert np.isnan(wilcoxon_p([0.1, 0.2]))


# --------------------------------------------------------------------------
# multiplicity
# --------------------------------------------------------------------------


def test_benjamini_hochberg_rejects_only_the_real_effect_among_nulls():
    pvalues = [0.6, 0.4, 0.8, 0.9, 0.55, 0.7, 0.3, 0.44, 0.91, 0.62, 0.77, 0.51, 1e-9]
    result = benjamini_hochberg(pvalues)
    assert result["num_rejected"] == 1
    assert result["rejected"][-1]


def test_benjamini_hochberg_adjusted_values_are_never_below_the_raw_ones():
    pvalues = [0.01, 0.02, 0.03, 0.04, 0.05]
    adjusted = benjamini_hochberg(pvalues)["adjusted"]
    assert np.all(adjusted >= np.array(pvalues) - 1e-12)


def test_benjamini_hochberg_adjusted_values_are_monotone_in_rank():
    pvalues = [0.001, 0.01, 0.02, 0.2, 0.6]
    adjusted = benjamini_hochberg(pvalues)["adjusted"]
    assert np.all(np.diff(adjusted) >= -1e-12)


def test_benjamini_hochberg_tolerates_nan_entries():
    result = benjamini_hochberg([0.001, float("nan"), 0.9])
    assert np.isnan(result["adjusted"][1])
    assert result["num_rejected"] == 1


def test_benjamini_hochberg_on_no_usable_p_values():
    result = benjamini_hochberg([float("nan"), float("nan")])
    assert result["num_rejected"] == 0


# --------------------------------------------------------------------------
# the gate
# --------------------------------------------------------------------------


def test_gate_passes_when_every_endpoint_favours_the_method():
    method, baseline = make_runs(gain=0.4, noise=0.1, seed=11)
    comparison = compare_endpoints(
        method, baseline, metrics=["PSNR", "RMSE"],
        cluster_keys=("case_id", "patient"), replicates=1500,
    )
    assert promotion_gate(comparison)["passed"]


def test_one_unfavourable_endpoint_fails_the_whole_gate():
    """The rule is deliberately harsh; reporting only the winners is a weaker claim."""
    method, baseline = make_runs(gain=0.4, noise=0.1, seed=12)
    for record in method:
        record["RMSE"] = 1.2          # now worse than the baseline's 1.0

    comparison = compare_endpoints(
        method, baseline, metrics=["PSNR", "RMSE"], replicates=1000
    )
    gate = promotion_gate(comparison)
    assert not gate["passed"]
    assert {failure["metric"] for failure in gate["failures"]} == {"RMSE"}


def test_gate_names_the_level_that_blocked_it():
    method, baseline = make_runs(gain=0.10, patient_spread=0.40, noise=0.05, seed=13)
    comparison = compare_endpoints(
        method, baseline, metrics=["PSNR"], cluster_keys=("patient",), replicates=2000
    )
    gate = promotion_gate(comparison)
    assert not gate["passed"]
    assert gate["failures"][0]["level"] == "patient"


def test_an_empty_comparison_does_not_pass_by_default():
    assert not promotion_gate({"endpoints": []})["passed"]


def test_comparison_applies_fdr_across_the_endpoint_family():
    method, baseline = make_runs(gain=0.4, noise=0.1, seed=14)
    comparison = compare_endpoints(method, baseline, metrics=["PSNR", "RMSE"], replicates=500)
    for result in comparison["endpoints"]:
        assert "p_adjusted" in result
        assert "significant_after_fdr" in result


def test_comparison_defaults_to_the_metrics_present_in_both_runs():
    method, baseline = make_runs(gain=0.2, seed=15)
    comparison = compare_endpoints(method, baseline, replicates=200)
    assert {result["metric"] for result in comparison["endpoints"]} == {"PSNR", "RMSE"}


def test_hardening_table_renders_every_endpoint_and_the_verdict():
    method, baseline = make_runs(gain=0.4, noise=0.1, seed=16)
    comparison = compare_endpoints(
        method, baseline, metrics=["PSNR", "RMSE"],
        cluster_keys=("patient",), replicates=500,
    )
    table = format_hardening_table(comparison, "UniSFM", "MARMamba")
    assert "| PSNR |" in table and "| RMSE |" in table
    assert "patient 95% CI" in table
    assert "Promotion gate: PASSED" in table
    assert "positive favours UniSFM" in table


def test_hardening_table_says_so_when_there_is_nothing_to_compare():
    assert "no shared endpoints" in format_hardening_table({"endpoints": []})
