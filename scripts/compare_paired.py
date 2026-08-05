"""Paired statistical comparison of two finished runs — the hardening table.

    python scripts/compare_paired.py results/unisfm results/marmamba
    python scripts/compare_paired.py A B --cluster case_id --cluster patient
    python scripts/compare_paired.py A B --metrics all --replicates 10000

Takes two ``per_image.csv`` files (or run directories containing them), pairs
them by ``sample_id``, and reports for every shared metric: the paired mean
difference, the win rate, a percentile bootstrap confidence interval at each
requested cluster level, a Wilcoxon p-value adjusted for multiplicity across
the endpoint family, and the all-endpoints promotion gate.

Why a separate script rather than a column in the evaluation output: a
confidence interval is a statement about two *specific* runs, and computing it
inside one run's evaluation would invite comparing intervals that were never
paired. Everything here operates on saved per-image records, so it costs no
inference and can be re-run with different cluster levels.

The first argument is the method under test; every difference is oriented so
that a positive number favours it, whether the underlying metric is better
high (PSNR) or low (RMSE).
"""

import argparse
import logging
from pathlib import Path

import _bootstrap  # noqa: F401
from _cli import guard

from mareval.metrics.aggregate import (
    HIGHER_IS_BETTER,
    METRIC_ORDER,
    resolve_metric_names,
)
from mareval.metrics.stats import (
    compare_endpoints,
    format_hardening_table,
    promotion_gate,
)
from mareval.utils.io import dump_json

log = logging.getLogger(__name__)


def load_records(path: Path):
    """Read per-image records from a CSV or a run directory containing one."""
    import csv

    path = Path(path)
    if path.is_dir():
        candidates = [path / "per_image.csv", *sorted(path.glob("*per_image.csv"))]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise SystemExit(
                f"no per_image.csv under {path}. Point this at a run directory "
                "produced by scripts/evaluate_syn.py, or at the CSV itself."
            )
        path = found

    if not path.is_file():
        raise SystemExit(f"{path} does not exist")

    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            record = {}
            for key, value in row.items():
                if value is None or value == "":
                    continue
                try:
                    record[key] = float(value)
                except (TypeError, ValueError):
                    record[key] = value
            records.append(record)

    if not records:
        raise SystemExit(f"{path} holds no rows")
    return records, path


@guard
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("method", help="run directory or per_image.csv under test")
    parser.add_argument("baseline", help="run directory or per_image.csv to compare against")
    parser.add_argument("--name", default=None, help="label for the method (default: dir name)")
    parser.add_argument("--baseline-name", default=None, dest="baseline_name")
    parser.add_argument("--metrics", nargs="*", default=None,
                        help="metric families or names; default is every metric "
                             "present in both runs")
    parser.add_argument("--cluster", action="append", default=None, dest="cluster_keys",
                        help="record field to resample as a cluster; repeatable. "
                             "For SynDeepLesion use --cluster case_id for the "
                             "clean-slice level and --cluster patient for the "
                             "patient level")
    parser.add_argument("--key", default="sample_id", help="pairing field")
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--alpha", type=float, default=0.05, help="FDR level")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--group", default=None,
                        help="restrict to one metal-size group, e.g. --group Large")
    parser.add_argument("--output", default=None,
                        help="write the table and the full result JSON here")
    args = parser.parse_args()

    records_a, path_a = load_records(args.method)
    records_b, path_b = load_records(args.baseline)

    name_a = args.name or Path(args.method).name
    name_b = args.baseline_name or Path(args.baseline).name

    if args.group:
        records_a = [r for r in records_a if str(r.get("group")) == args.group]
        records_b = [r for r in records_b if str(r.get("group")) == args.group]
        if not records_a or not records_b:
            raise SystemExit(f"no rows in group {args.group!r} in one of the runs")

    if args.metrics:
        metrics = resolve_metric_names(args.metrics)
    else:
        shared = {k for r in records_a for k in r} & {k for r in records_b for k in r}
        metrics = [m for m in METRIC_ORDER if m in shared]
    metrics = [m for m in metrics if m in HIGHER_IS_BETTER]

    if not metrics:
        raise SystemExit(
            "the two runs share no known metric columns. Were they produced "
            "with the same --metrics families?"
        )

    cluster_keys = tuple(args.cluster_keys or ())
    available = {k for r in records_a for k in r}
    unknown = [k for k in cluster_keys if k not in available]
    if unknown:
        raise SystemExit(
            f"cluster field(s) {unknown} are not columns of {path_a}. "
            f"Available: {sorted(available - set(metrics))}"
        )

    comparison = compare_endpoints(
        records_a, records_b,
        metrics=metrics,
        key=args.key,
        cluster_keys=cluster_keys,
        replicates=args.replicates,
        confidence=args.confidence,
        alpha=args.alpha,
        seed=args.seed,
    )

    table = format_hardening_table(comparison, name_a, name_b)
    gate = promotion_gate(comparison)

    print()
    print(table)
    print()
    print(f"{name_a}: {path_a}")
    print(f"{name_b}: {path_b}")
    if args.group:
        print(f"group: {args.group}")

    if args.output:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "hardening.md").write_text(table + "\n", encoding="utf-8")
        dump_json(
            {
                "method": {"name": name_a, "source": str(path_a)},
                "baseline": {"name": name_b, "source": str(path_b)},
                "group": args.group,
                "metrics": metrics,
                "cluster_keys": list(cluster_keys),
                "replicates": args.replicates,
                "confidence": args.confidence,
                "seed": args.seed,
                "comparison": comparison,
                "promotion_gate": gate,
            },
            output / "hardening.json",
        )
        print(f"written: {output}")

    raise SystemExit(0 if gate["passed"] else 1)


if __name__ == "__main__":
    main()
