"""Build the comparison table from several finished runs.

    python scripts/compare_models.py results/marmamba_no_metal_* results/marvit_no_metal_*
    python scripts/compare_models.py results/* --group Large --output comparison.md

Reads each run's ``summary.json``, so it is cheap and can be re-run whenever a
model is added.  The best value per metric is marked, respecting the
direction of each metric.
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from _cli import guard

from mareval.metrics.aggregate import GROUP_ORDER, compare_models
from mareval.utils.io import dump_json, load_json


@guard
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="run directories or summary.json paths")
    parser.add_argument("--group", default=None,
                        help="one metal-size group; default prints every group")
    parser.add_argument("--output", default=None, help="write the markdown here")
    args = parser.parse_args()

    summaries = {}
    for entry in args.runs:
        path = Path(entry)
        if path.is_dir():
            path = path / "summary.json"
        if not path.is_file():
            print(f"skipping {entry}: no summary.json")
            continue
        payload = load_json(path)
        label = payload.get("model", {}).get("display_name", path.parent.name)
        mode = payload.get("eval", {}).get("test_mode")
        if mode:
            label = f"{label} ({mode})"
        summaries[label] = payload.get("aggregate", {})

    if not summaries:
        raise SystemExit("no runs with a summary.json were found")

    groups = [args.group] if args.group else [
        g for g in GROUP_ORDER if any(g in s for s in summaries.values())
    ]

    sections = [compare_models(summaries, group=group) for group in groups]
    markdown = "\n\n".join(sections)

    print()
    print(markdown)

    if args.output:
        Path(args.output).write_text(markdown + "\n", encoding="utf-8")
        dump_json(summaries, Path(args.output).with_suffix(".json"))
        print()
        print(f"written: {args.output}")


if __name__ == "__main__":
    main()
