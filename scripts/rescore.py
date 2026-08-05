"""Re-score images that are already on disk, without re-running the model.

    python scripts/rescore.py results/marmamba_no_metal_20260728-101500
    python scripts/rescore.py <run_dir> --lpips
    python scripts/rescore.py <any_dir> --metric-source tensor

Two uses: adding LPIPS to a run that skipped it, and scoring output from a
method that is not in this repository — lay its predictions out as
``<root>/<Group>/{output,gt}/<id>.png`` and point this at it.
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from _cli import guard

from mareval.engine.evaluate import score_saved_directory
from mareval.metrics.aggregate import aggregate_by_group, format_table
from mareval.metrics.perceptual import LPIPSScorer
from mareval.utils.device import resolve_device
from mareval.utils.io import dump_csv, dump_json


@guard
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", help="directory holding <Group>/{output,gt}/*.png")
    parser.add_argument("--metric-source", default="png", choices=["png", "tensor"],
                        dest="metric_source")
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--lpips-net", default="vgg", dest="lpips_net")
    parser.add_argument("--device", default=None)
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--metrics", nargs="*", default=None,
                        help="metric families to compute: core perceptual fullref "
                             "ct spatial all. The spatial family needs the mask "
                             "PNGs that evaluate_syn.py saves alongside the images")
    parser.add_argument("--output-name", default="rescored", dest="output_name")
    args = parser.parse_args()

    root = Path(args.root)
    scorer = LPIPSScorer(args.lpips_net, resolve_device(args.device)) if args.lpips else None

    records = score_saved_directory(
        root, metric_source=args.metric_source, lpips_scorer=scorer,
        groups=args.groups, metrics=args.metrics,
    )
    if not records:
        raise SystemExit(
            f"no scorable image pairs under {root}. Expected "
            "<root>/<Group>/output/*.png and <root>/<Group>/gt/*.png."
        )

    aggregate = aggregate_by_group(records)
    table = format_table(aggregate)

    dump_csv(records, root / f"{args.output_name}_per_image.csv")
    dump_json(
        {"metric_source": args.metric_source, "lpips": bool(scorer),
         "metrics": args.metrics or ["core"], "aggregate": aggregate},
        root / f"{args.output_name}.json",
    )

    print()
    print(table)
    print()
    print(f"{len(records)} image pairs re-scored in {root}")


if __name__ == "__main__":
    main()
