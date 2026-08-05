"""Argument-parser fragments shared by the runners."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional


def add_model_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", "-m", default=None,
                        help="marmamba | marvit | marformer | marpvt")
    parser.add_argument("--checkpoint-dir", default=None, dest="checkpoint_dir",
                        help="directory holding the weights (default: checkpoints/)")
    parser.add_argument("--checkpoint", default=None,
                        help="explicit weights file, overriding auto-discovery")
    parser.add_argument("--no-strict", action="store_false", dest="strict", default=None,
                        help="load weights even if keys do not match the architecture")
    parser.add_argument("--data-parallel", action="store_true", dest="data_parallel",
                        default=None, help="wrap in nn.DataParallel across visible GPUs")
    return parser


def add_common_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", "-c", default="default",
                        help="config name or path under configs/")
    parser.add_argument("--data-root", default=None, dest="data_root")
    parser.add_argument("--output-dir", default=None, dest="output_dir")
    parser.add_argument("--device", default=None, help="cuda | cuda:1 | cpu | auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="evaluate only the first N cases (smoke tests)")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides",
                        metavar="KEY=VALUE",
                        help="dotlist overrides, e.g. eval.test_mode=has_metal")
    parser.add_argument("--dry-run", action="store_true", dest="dry_run",
                        help="resolve and print the config, then exit")
    parser.add_argument("--quiet", action="store_true", help="hide the progress bar")
    return parser


def merge_cli_into_config(cfg, args):
    """CLI flags win over the config file; unset flags leave it untouched."""
    mapping = {
        "model.name": getattr(args, "model", None),
        "model.checkpoint_dir": getattr(args, "checkpoint_dir", None),
        "model.checkpoint": getattr(args, "checkpoint", None),
        "model.strict": getattr(args, "strict", None),
        "model.data_parallel": getattr(args, "data_parallel", None),
        "data.root": getattr(args, "data_root", None),
        "data.limit": getattr(args, "limit", None),
        "device": getattr(args, "device", None),
        "seed": getattr(args, "seed", None),
        "eval.output_dir": getattr(args, "output_dir", None),
    }
    from omegaconf import OmegaConf

    dotlist = [f"{key}={value}" for key, value in mapping.items() if value is not None]
    if dotlist:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(dotlist))
    return cfg


def run_directory(cfg, tag: str, explicit: Optional[str] = None) -> Path:
    """Timestamped output directory, so repeat runs never clobber each other."""
    if explicit:
        return Path(explicit)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(cfg.eval.output_dir) / f"{cfg.model.name}_{tag}_{stamp}"


def guard(main_fn):
    """Turn expected failures into a one-line message instead of a traceback.

    Configuration mistakes, an absent checkpoint and a missing dataset are all
    user-fixable and account for most first-run failures; a stack trace buries
    the sentence that says what to do.  Unexpected exceptions still propagate
    with their traceback intact.
    """
    import functools
    import sys

    @functools.wraps(main_fn)
    def wrapper(*args, **kwargs):
        from mareval.config import ConfigError
        from mareval.models.loader import CheckpointNotFound

        try:
            return main_fn(*args, **kwargs)
        except (ConfigError, CheckpointNotFound, FileNotFoundError) as exc:
            print(f"\nerror: {exc}\n", file=sys.stderr)
            raise SystemExit(2) from None
        except KeyboardInterrupt:
            print("\ninterrupted", file=sys.stderr)
            raise SystemExit(130) from None

    return wrapper
