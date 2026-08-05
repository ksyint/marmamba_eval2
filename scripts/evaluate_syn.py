"""Evaluate a model on the SynDeepLesion test set — the quantitative benchmark.

    python scripts/evaluate_syn.py --model marmamba --data-root /data/SynDeepLesion
    python scripts/evaluate_syn.py -m marvit --set eval.test_mode=has_metal
    python scripts/evaluate_syn.py -m marmamba --limit 5 --set eval.lpips=false

Writes into a timestamped directory under ``results/``:

    summary.json    grouped mean +- std, latency, environment, config
    per_image.csv   one row per (case, metal mask) pair
    report.md       the markdown table
    <Group>/{output,gt,mask}/*.png   the images, when eval.save_images is on

Metal-size groups follow the paper: Large {1,7,6}, Medium {2,0},
Small {9,8,4}, Tiny {3,5}.
"""

import argparse
import logging

import _bootstrap  # noqa: F401
from _cli import (
    add_common_arguments,
    add_model_arguments,
    guard,
    merge_cli_into_config,
    run_directory,
)
from omegaconf import OmegaConf

from mareval.config import load_config, to_dict, validate_config
from mareval.data.syn_deeplesion import SynDeepLesionDataset
from mareval.engine.evaluate import evaluate_predictions
from mareval.engine.inference import latency_summary, run_syn_deeplesion
from mareval.metrics.aggregate import (
    aggregate_by_group,
    format_table,
    resolve_metric_names,
)
from mareval.metrics.ct import HUTransform
from mareval.metrics.perceptual import LPIPSScorer
from mareval.models.loader import load_model
from mareval.utils.device import device_summary, resolve_device
from mareval.utils.io import dump_csv, dump_json, ensure_dir
from mareval.utils.logging import setup_logging
from mareval.utils.seeding import seed_everything
from mareval.version import RESULT_SCHEMA_VERSION, __version__

log = logging.getLogger(__name__)


@guard
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_arguments(parser)
    add_common_arguments(parser)
    parser.add_argument("--test-mode", default=None, dest="test_mode",
                        choices=["no_metal", "has_metal"])
    parser.add_argument("--no-lpips", action="store_true", dest="no_lpips")
    parser.add_argument("--no-save-images", action="store_true", dest="no_save_images")
    parser.add_argument("--groups", nargs="*", default=None,
                        help="restrict to metal-size groups, e.g. --groups Large Tiny")
    parser.add_argument("--metrics", nargs="*", default=None,
                        help="metric families to compute: core perceptual fullref "
                             "ct spatial all (default: core, the published protocol)")
    parser.add_argument("--dists", action="store_true",
                        help="add DISTS (needs `piq`)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    cfg = merge_cli_into_config(cfg, args)
    if args.test_mode:
        cfg.eval.test_mode = args.test_mode
    if args.no_lpips:
        cfg.eval.lpips = False
    if args.no_save_images:
        cfg.eval.save_images = False
    if args.groups:
        cfg.data.groups = list(args.groups)
    if args.metrics:
        cfg.eval.metrics = list(args.metrics)
    if args.dists:
        cfg.eval.dists = True
    cfg.data.name = "syn_deeplesion"

    validate_config(cfg)

    if args.dry_run:
        print(OmegaConf.to_yaml(cfg))
        return

    output_dir = ensure_dir(run_directory(cfg, cfg.eval.test_mode, args.output_dir))
    setup_logging(output_dir)
    seed_everything(int(cfg.seed), bool(cfg.deterministic))

    device = resolve_device(cfg.device)
    log.info("environment: %s", device_summary(device))

    dataset = SynDeepLesionDataset(
        root=cfg.data.root,
        limit=cfg.data.limit,
        mask_indices=cfg.data.mask_indices,
        groups=cfg.data.groups,
        size=int(cfg.data.size),
    )

    model, model_info = load_model(
        cfg.model.name,
        checkpoint_dir=cfg.model.checkpoint_dir,
        checkpoint=cfg.model.checkpoint,
        device=device,
        strict=bool(cfg.model.strict),
        overrides=to_dict(cfg.model.overrides) if cfg.model.overrides else None,
        data_parallel=bool(cfg.model.data_parallel),
    )

    predictions = run_syn_deeplesion(
        model, dataset, device,
        test_mode=cfg.eval.test_mode,
        warmup_iterations=int(cfg.eval.warmup),
        progress=not args.quiet,
    )

    lpips_scorer = LPIPSScorer(cfg.eval.lpips_net, device) if cfg.eval.lpips else None

    metric_names = resolve_metric_names(list(cfg.eval.get("metrics", ["core"])))
    dists_scorer = None
    if cfg.eval.get("dists", False) and "DISTS" in metric_names:
        from mareval.metrics.deep import DISTSScorer

        dists_scorer = DISTSScorer(device)
    hu_transform = HUTransform.from_config(to_dict(cfg.eval.hu) if cfg.eval.get("hu") else None)
    log.info("metrics: %s (HU mode: %s)", ", ".join(metric_names), hu_transform.mode)

    records = evaluate_predictions(
        predictions,
        metric_source=cfg.eval.metric_source,
        lpips_scorer=lpips_scorer,
        save_dir=output_dir if cfg.eval.save_images else None,
        progress=not args.quiet,
        metrics=list(cfg.eval.get("metrics", ["core"])),
        hu_transform=hu_transform,
        dists_scorer=dists_scorer,
    )

    aggregate = aggregate_by_group(records)
    table = format_table(aggregate)

    summary = {
        "_mareval_version": __version__,
        "_schema_version": RESULT_SCHEMA_VERSION,
        "model": model_info,
        "dataset": dataset.summary(),
        "eval": to_dict(cfg.eval),
        "metrics": metric_names,
        "environment": device_summary(device),
        "latency": latency_summary(predictions),
        "aggregate": aggregate,
        "config": to_dict(cfg),
    }

    dump_json(summary, output_dir / "summary.json")
    dump_csv(records, output_dir / "per_image.csv")
    (output_dir / "report.md").write_text(
        f"# {model_info['display_name']} — SynDeepLesion ({cfg.eval.test_mode})\n\n"
        f"{table}\n\n"
        f"- images: {len(records)}\n"
        f"- checkpoint: `{model_info['checkpoint']}`\n"
        f"- parameters: {model_info['num_parameters_millions']:.2f}M\n"
        f"- metric source: `{cfg.eval.metric_source}`\n"
        f"- mean latency: {summary['latency']['mean_s'] * 1000:.2f} ms "
        f"± {summary['latency']['std_s'] * 1000:.2f}\n",
        encoding="utf-8",
    )

    print()
    print(table)
    print()
    print(f"latency: {summary['latency']['mean_s'] * 1000:.2f} ms "
          f"± {summary['latency']['std_s'] * 1000:.2f} per image")
    print(f"results: {output_dir}")


if __name__ == "__main__":
    main()
