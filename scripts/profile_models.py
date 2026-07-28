"""Efficiency report: parameters, MACs, latency and peak memory.

    python scripts/profile_models.py                      # every model
    python scripts/profile_models.py --models marmamba marvit
    python scripts/profile_models.py --no-weights         # skip checkpoints

MACs, latency and memory do not depend on the weight values, so
``--no-weights`` profiles a randomly initialised network.  That is how the
three backbones without released checkpoints can still be compared on
efficiency.
"""

import argparse
import logging

import _bootstrap  # noqa: F401
from _cli import guard

from mareval.config import load_config
from mareval.engine.profile import format_profile_table, profile_model
from mareval.models.registry import available_models, get_spec
from mareval.utils.device import device_summary, resolve_device
from mareval.utils.io import dump_json, ensure_dir
from mareval.utils.logging import setup_logging
from mareval.version import __version__

log = logging.getLogger(__name__)


@guard
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="*", default=None, help="default: all four")
    parser.add_argument("--config", "-c", default="default")
    parser.add_argument("--checkpoint-dir", default=None, dest="checkpoint_dir")
    parser.add_argument("--device", default=None)
    parser.add_argument("--height", type=int, default=416)
    parser.add_argument("--width", type=int, default=416)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--no-weights", action="store_false", dest="load_weights",
                        help="profile a randomly initialised network")
    parser.add_argument("--output-dir", default="results/profile", dest="output_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    checkpoint_dir = args.checkpoint_dir or cfg.model.checkpoint_dir
    repeats = args.repeats if args.repeats is not None else int(cfg.profile.repeats)
    shape = (1, 1, args.height, args.width)

    output_dir = ensure_dir(args.output_dir)
    setup_logging(output_dir, filename="profile.log")
    device = resolve_device(args.device or cfg.device)

    names = args.models or available_models()
    reports = {}
    for name in names:
        spec = get_spec(name)
        try:
            reports[spec.name] = profile_model(
                spec.name,
                checkpoint_dir=checkpoint_dir,
                input_shape=shape,
                device=device,
                repeats=repeats,
                load_weights=args.load_weights,
            )
        except Exception as exc:
            log.warning("%s: skipped (%s)", spec.display_name, exc)
            reports[spec.name] = {"display_name": spec.display_name, "error": str(exc)}

    table = format_profile_table(
        {k: v for k, v in reports.items() if "error" not in v}
    )
    payload = {
        "_mareval_version": __version__,
        "environment": device_summary(device),
        "input_shape": list(shape),
        "repeats": repeats,
        "weights_loaded": args.load_weights,
        "reports": reports,
    }
    dump_json(payload, output_dir / "profile.json")
    (output_dir / "profile.md").write_text(
        f"# Efficiency ({shape[2]}x{shape[3]}, {repeats} repeats)\n\n{table}\n",
        encoding="utf-8",
    )

    print()
    print(table)
    failed = {k: v["error"] for k, v in reports.items() if "error" in v}
    if failed:
        print()
        for name, error in failed.items():
            print(f"skipped {name}: {error.splitlines()[0]}")
    print()
    print(f"results: {output_dir}")


if __name__ == "__main__":
    main()
