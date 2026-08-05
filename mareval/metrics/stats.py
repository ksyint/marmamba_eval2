"""Paired comparison with clustered resampling, multiplicity control and a gate.

Adding metrics without adding inference makes a paper *easier* to overclaim on,
not harder: thirteen endpoints give thirteen chances for one to come out ahead.
This module supplies the other half — the machinery for saying whether a
difference is real.

Three things it does that a mean +- std table does not.

**Pairing.** Every method is run on the same slices with the same masks, so the
comparison is within-pair.  An unpaired interval on this benchmark is dominated
by between-slice variance, which is enormous (easy abdomen versus a hip full of
hardware) and identical for both methods; pairing removes it and typically
shrinks the interval by an order of magnitude.

**Clustering.** SynDeepLesion is ``200 clean slices x 10 metal masks``, and the
slices come from 12 patients.  Those 2,000 cases are *not* 2,000 independent
observations: ten masks share one anatomy, and many slices share one patient.
Resampling cases independently would understate the standard error by roughly
the square root of the cluster size.  :func:`bootstrap_ci` therefore resamples
whole clusters, and the convention here is to report at both the slice and the
patient level — if a claim survives the patient-level interval, the nesting is
not what produced it.

**Multiplicity.** With thirteen endpoints and a 5% test, the chance that at
least one favours a method by luck alone is about half.
:func:`benjamini_hochberg` controls the false discovery rate across the family,
and :func:`promotion_gate` implements the all-endpoints-must-pass rule, which
is stricter still and is the one worth preregistering.

Nothing here is CT-specific; it operates on the per-image records that
:mod:`mareval.engine.evaluate` already writes.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "align_records",
    "paired_differences",
    "bootstrap_ci",
    "wilcoxon_p",
    "win_rate",
    "benjamini_hochberg",
    "compare_endpoint",
    "compare_endpoints",
    "promotion_gate",
    "format_hardening_table",
]

DEFAULT_REPLICATES = 10_000


# --------------------------------------------------------------------------
# pairing
# --------------------------------------------------------------------------


def align_records(
    records_a: Sequence[dict],
    records_b: Sequence[dict],
    key: str = "sample_id",
) -> Tuple[List[dict], List[dict], List[str]]:
    """Match two runs by ``key`` and return the common subset, in order.

    Pairing by identifier rather than by position, for the same reason
    :func:`mareval.engine.evaluate.score_saved_directory` does: two runs that
    skipped different images produce equal-length lists that are silently
    misaligned, and a misaligned paired test is worse than no test.
    """
    index_a = {str(record[key]): record for record in records_a if key in record}
    index_b = {str(record[key]): record for record in records_b if key in record}
    common = sorted(set(index_a) & set(index_b))
    return [index_a[k] for k in common], [index_b[k] for k in common], common


def paired_differences(
    records_a: Sequence[dict],
    records_b: Sequence[dict],
    metric: str,
    higher_is_better: bool = True,
    key: str = "sample_id",
    cluster_key: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Per-case differences oriented so **positive always favours ``records_a``**.

    Returns ``(differences, cluster_labels)``.  Cases where either run has a
    missing or non-finite value are dropped, which matters because an infinite
    PSNR from a prediction identical to its target would otherwise make the
    whole difference vector non-finite.
    """
    aligned_a, aligned_b, ids = align_records(records_a, records_b, key)

    differences: List[float] = []
    clusters: List[str] = []
    for record_a, record_b, sample_id in zip(aligned_a, aligned_b, ids):
        value_a, value_b = record_a.get(metric), record_b.get(metric)
        if value_a is None or value_b is None:
            continue
        value_a, value_b = float(value_a), float(value_b)
        if not (np.isfinite(value_a) and np.isfinite(value_b)):
            continue
        delta = value_a - value_b if higher_is_better else value_b - value_a
        differences.append(delta)
        if cluster_key:
            clusters.append(str(record_a.get(cluster_key, sample_id)))

    array = np.asarray(differences, dtype=np.float64)
    labels = np.asarray(clusters) if cluster_key else None
    return array, labels


# --------------------------------------------------------------------------
# resampling
# --------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    replicates: int = DEFAULT_REPLICATES,
    confidence: float = 0.95,
    clusters: Optional[Sequence] = None,
    seed: int = 19,
) -> Dict[str, float]:
    """Percentile bootstrap CI of the mean, optionally resampling clusters.

    With ``clusters``, whole clusters are drawn with replacement and all their
    members enter the replicate together.  That is what keeps the interval
    honest on a nested design: ten masks on one slice tell you much less than
    ten independent cases, and resampling cases would hide it.

    The seed is fixed so a reported interval is reproducible; the default
    matches the repository's evaluation seed.
    """
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}

    rng = np.random.default_rng(seed)
    alpha = 1.0 - confidence

    if clusters is None:
        indices = rng.integers(0, array.size, size=(replicates, array.size))
        means = array[indices].mean(axis=1)
        n_units = array.size
    else:
        labels = np.asarray(clusters)
        if labels.size != array.size:
            raise ValueError(
                f"clusters has {labels.size} entries but values has {array.size}"
            )
        unique = np.unique(labels)
        groups = [array[labels == label] for label in unique]
        sizes = np.array([group.size for group in groups])
        sums = np.array([group.sum() for group in groups])

        picks = rng.integers(0, len(groups), size=(replicates, len(groups)))
        # a cluster bootstrap mean is the ratio of resampled sums to resampled
        # counts, since clusters differ in size
        means = sums[picks].sum(axis=1) / np.maximum(sizes[picks].sum(axis=1), 1)
        n_units = len(groups)

    low, high = np.percentile(means, [100 * alpha / 2.0, 100 * (1 - alpha / 2.0)])
    return {
        "mean": float(array.mean()),
        "low": float(low),
        "high": float(high),
        "n": int(array.size),
        "n_units": int(n_units),
        "replicates": int(replicates),
    }


def wilcoxon_p(values: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value against a zero median.

    A distribution-free companion to the bootstrap.  Paired PSNR differences on
    this benchmark are heavily right-skewed — a handful of large-metal cases
    dominate the mean — so a test that depends only on signs and ranks is a
    useful check that a positive mean is not one outlier.
    """
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    nonzero = array[array != 0]
    if nonzero.size < 6:
        return float("nan")
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(nonzero, alternative="two-sided").pvalue)
    except Exception:  # noqa: BLE001
        return float("nan")


def win_rate(values: Sequence[float]) -> float:
    """Fraction of cases where the difference is strictly positive.

    Reported next to the mean because they answer different questions, and on
    this benchmark they can disagree sharply: a method can win a small margin
    on most slices and still lose the mean to a few hard ones, or win the mean
    on the strength of a minority.  The published low-dose row is exactly this
    — 356/524 in PSNR against 522/524 in SSIM — and only the pair of numbers
    tells you the gain is consistency rather than magnitude.
    """
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan")
    return float((array > 0).mean())


# --------------------------------------------------------------------------
# multiplicity
# --------------------------------------------------------------------------


def benjamini_hochberg(pvalues: Sequence[float], alpha: float = 0.05) -> Dict[str, object]:
    """Benjamini-Hochberg step-up FDR control over a family of endpoints.

    Returns the adjusted p-values in the input order plus the rejection mask.
    Thirteen endpoints at a 5% test give roughly a 50% chance that at least one
    favours a method by chance; controlling the false discovery rate is the
    minimum defensible response when the endpoint family is reported as a
    block.
    """
    array = np.asarray(pvalues, dtype=np.float64)
    finite = np.isfinite(array)
    adjusted = np.full(array.shape, np.nan)

    values = array[finite]
    if values.size == 0:
        return {"adjusted": adjusted, "rejected": np.zeros(array.shape, dtype=bool),
                "alpha": alpha, "num_rejected": 0}

    order = np.argsort(values)
    ranked = values[order]
    n = ranked.size
    scaled = ranked * n / np.arange(1, n + 1)
    # step-up: enforce monotonicity from the largest p downward
    monotone = np.minimum.accumulate(scaled[::-1])[::-1]
    monotone = np.clip(monotone, 0.0, 1.0)

    restored = np.empty(n)
    restored[order] = monotone
    adjusted[finite] = restored

    rejected = np.zeros(array.shape, dtype=bool)
    rejected[finite] = restored <= alpha
    return {
        "adjusted": adjusted,
        "rejected": rejected,
        "alpha": float(alpha),
        "num_rejected": int(rejected.sum()),
    }


# --------------------------------------------------------------------------
# endpoint comparison
# --------------------------------------------------------------------------


def compare_endpoint(
    records_a: Sequence[dict],
    records_b: Sequence[dict],
    metric: str,
    higher_is_better: bool = True,
    key: str = "sample_id",
    cluster_keys: Sequence[str] = (),
    replicates: int = DEFAULT_REPLICATES,
    confidence: float = 0.95,
    seed: int = 19,
) -> Dict[str, object]:
    """Full paired comparison of one endpoint, at every requested cluster level.

    ``cluster_keys`` names the record fields to cluster on — for SynDeepLesion
    that is typically ``("case_id",)`` for the clean-slice level and a patient
    field for the patient level.  The unclustered interval is always reported
    as ``case``; a claim that holds at ``case`` but not at ``patient`` is a
    claim about masks, not about patients, and the two are labelled separately
    so that cannot be blurred.
    """
    differences, _ = paired_differences(
        records_a, records_b, metric, higher_is_better, key
    )

    levels: Dict[str, Dict[str, float]] = {
        "case": bootstrap_ci(differences, replicates, confidence, None, seed)
    }
    for cluster_key in cluster_keys:
        values, labels = paired_differences(
            records_a, records_b, metric, higher_is_better, key, cluster_key
        )
        levels[cluster_key] = bootstrap_ci(values, replicates, confidence, labels, seed)

    return {
        "metric": metric,
        "higher_is_better": bool(higher_is_better),
        "n": int(differences.size),
        "mean": float(differences.mean()) if differences.size else float("nan"),
        "win_rate": win_rate(differences),
        "p_wilcoxon": wilcoxon_p(differences),
        "levels": levels,
        "favourable": bool(
            differences.size and all(
                np.isfinite(level["low"]) and level["low"] > 0 for level in levels.values()
            )
        ),
    }


def compare_endpoints(
    records_a: Sequence[dict],
    records_b: Sequence[dict],
    metrics: Optional[Sequence[str]] = None,
    directions: Optional[Dict[str, bool]] = None,
    key: str = "sample_id",
    cluster_keys: Sequence[str] = (),
    replicates: int = DEFAULT_REPLICATES,
    confidence: float = 0.95,
    alpha: float = 0.05,
    seed: int = 19,
) -> Dict[str, object]:
    """Compare a whole endpoint family and apply FDR control across it.

    ``records_a`` is the method under test and ``records_b`` the comparator;
    every difference is oriented so positive favours ``records_a``, regardless
    of whether the underlying metric is better high or low.
    """
    from mareval.metrics.aggregate import HIGHER_IS_BETTER

    directions = {**HIGHER_IS_BETTER, **(directions or {})}
    if metrics is None:
        shared = {k for r in records_a for k in r} & {k for r in records_b for k in r}
        metrics = [m for m in directions if m in shared]

    results = [
        compare_endpoint(
            records_a, records_b, metric,
            higher_is_better=directions.get(metric, True),
            key=key, cluster_keys=cluster_keys,
            replicates=replicates, confidence=confidence, seed=seed,
        )
        for metric in metrics
    ]

    correction = benjamini_hochberg([r["p_wilcoxon"] for r in results], alpha)
    for result, adjusted, rejected in zip(
        results, correction["adjusted"], correction["rejected"]
    ):
        result["p_adjusted"] = float(adjusted)
        result["significant_after_fdr"] = bool(rejected)

    return {
        "endpoints": results,
        "fdr": {"alpha": float(alpha), "num_rejected": correction["num_rejected"]},
        "cluster_levels": ["case", *cluster_keys],
    }


def promotion_gate(comparison: Dict[str, object]) -> Dict[str, object]:
    """The preregistered all-endpoints rule: every one must favour the method.

    Passes only if, for **every** endpoint in the family, the lower bound of
    the confidence interval is positive at **every** cluster level.  That is a
    deliberately harsh rule — one endpoint drifting the wrong way fails the
    whole gate — and that is what makes passing it informative.  It is also
    the only honest way to report thirteen endpoints at once, because
    reporting the subset that came out ahead is a different and much weaker
    claim.

    The returned ``failures`` list names exactly what blocked it, so a failed
    gate is a diagnosis rather than a verdict.
    """
    endpoints = list(comparison.get("endpoints", []))
    failures = []
    for result in endpoints:
        for level, statistics in result["levels"].items():
            low = statistics.get("low")
            if low is None or not np.isfinite(low) or low <= 0:
                failures.append(
                    {"metric": result["metric"], "level": level, "low": low}
                )

    return {
        "passed": bool(endpoints) and not failures,
        "num_endpoints": len(endpoints),
        "num_failures": len(failures),
        "failures": failures,
    }


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------


def format_hardening_table(
    comparison: Dict[str, object],
    name_a: str = "A",
    name_b: str = "B",
    decimals: int = 4,
) -> str:
    """Render a comparison as the paired-hardening table a paper would print."""
    results = list(comparison.get("endpoints", []))
    levels = list(comparison.get("cluster_levels", ["case"]))
    if not results:
        return "_no shared endpoints between the two runs_"

    header = (
        "| Endpoint | n | mean diff | win rate | "
        + " | ".join(f"{level} 95% CI" for level in levels)
        + " | p (BH) | favours |"
    )
    divider = "| --- | ---: | ---: | ---: | " + " | ".join("---:" for _ in levels) + " | ---: | :---: |"
    lines = [
        f"**{name_a} vs {name_b}** — positive favours {name_a}",
        "",
        header,
        divider,
    ]

    fmt = f"{{:.{decimals}f}}"
    for result in results:
        cells = []
        for level in levels:
            statistics = result["levels"].get(level)
            if not statistics or not np.isfinite(statistics.get("low", np.nan)):
                cells.append("-")
                continue
            cells.append(
                f"[{fmt.format(statistics['low'])}, {fmt.format(statistics['high'])}]"
            )

        adjusted = result.get("p_adjusted", float("nan"))
        p_text = "-" if not np.isfinite(adjusted) else f"{adjusted:.2e}"
        mark = "yes" if result.get("favourable") else "no"
        lines.append(
            f"| {result['metric']} | {result['n']} | {fmt.format(result['mean'])} | "
            f"{result['win_rate'] * 100:.1f}% | " + " | ".join(cells)
            + f" | {p_text} | {mark} |"
        )

    gate = promotion_gate(comparison)
    lines += [
        "",
        f"**Promotion gate: {'PASSED' if gate['passed'] else 'FAILED'}** "
        f"({gate['num_endpoints']} endpoints, {gate['num_failures']} failing bound"
        f"{'' if gate['num_failures'] == 1 else 's'})",
    ]
    if not gate["passed"]:
        for failure in gate["failures"][:10]:
            lines.append(f"- {failure['metric']} at {failure['level']}: lower bound {failure['low']}")
    return "\n".join(lines)
