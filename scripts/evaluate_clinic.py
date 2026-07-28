"""Render CLINIC-metal results — the qualitative comparison.

    python scripts/evaluate_clinic.py --model marmamba --data-root /data/clinic/test

CLINIC-metal is real clinical CT with no artifact-free ground truth, so no
PSNR/SSIM/RMSE/LPIPS is produced: the deliverable is images.  Four
directories are written under a timestamped run folder:

    input_hu/   the original slice in the [-175, 275] HU display window
    mask/       the metal mask (threshold 2500 HU)
    output/     the model output in linear attenuation
    output_hu/  the model output in the same HU window as input_hu/

The metal region is zeroed before the forward pass and pasted back from the
input afterwards, so the network only ever fills in the surrounding artifact.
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
from mareval.data.clinic_metal import ClinicMetalDataset
from mareval.engine.inference import latency_summary, run_clinic_metal
from mareval.models.loader import load_model
from mareval.utils.device import device_summary, resolve_device
from mareval.utils.imaging import hu_window, save_gray_colormap
from mareval.utils.io import dump_json, ensure_dir
from mareval.utils.logging import setup_logging
from mareval.utils.seeding import seed_everything
from mareval.version import RESULT_SCHEMA_VERSION, __version__

log = logging.getLogger(__name__)


@guard
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_arguments(parser)
    add_common_arguments(parser)
    parser.add_argument("--limit-volumes", type=int, default=None, dest="limit_volumes")
    parser.add_argument("--limit-slices", type=int, default=None, dest="limit_slices",
                        help="cap the slices taken from each volume")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    cfg = merge_cli_into_config(cfg, args)
    cfg.data.name = "clinic_metal"
    cfg.eval.lpips = False
    validate_config(cfg)

    if args.dry_run:
        print(OmegaConf.to_yaml(cfg))
        return

    output_dir = ensure_dir(run_directory(cfg, "clinic", args.output_dir))
    setup_logging(output_dir)
    seed_everything(int(cfg.seed), bool(cfg.deterministic))

    device = resolve_device(cfg.device)
    dataset = ClinicMetalDataset(
        root=cfg.data.root,
        size=int(cfg.data.size),
        limit_volumes=args.limit_volumes,
        limit_slices=args.limit_slices,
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

    predictions = run_clinic_metal(
        model, dataset, device,
        warmup_iterations=int(cfg.eval.warmup),
        progress=not args.quiet,
    )

    if cfg.eval.save_images:
        for prediction in predictions:
            name = f"{prediction.sample_id}.png"
            original = prediction.extra["input"]
            save_gray_colormap(hu_window(original), output_dir / "input_hu" / name)
            save_gray_colormap(prediction.mask, output_dir / "mask" / name)
            save_gray_colormap(prediction.output, output_dir / "output" / name)
            save_gray_colormap(hu_window(prediction.output), output_dir / "output_hu" / name)

    summary = {
        "_mareval_version": __version__,
        "_schema_version": RESULT_SCHEMA_VERSION,
        "model": model_info,
        "dataset": dataset.summary(),
        "environment": device_summary(device),
        "latency": latency_summary(predictions),
        "num_slices": len(predictions),
        "note": "CLINIC-metal has no ground truth; this run is qualitative only.",
        "config": to_dict(cfg),
    }
    dump_json(summary, output_dir / "summary.json")

    print()
    print(f"{model_info['display_name']}: {len(predictions)} slices from "
          f"{dataset.summary()['num_volumes']} volume(s)")
    print(f"latency: {summary['latency']['mean_s'] * 1000:.2f} ms "
          f"± {summary['latency']['std_s'] * 1000:.2f} per slice")
    print(f"images:  {output_dir}")


if __name__ == "__main__":
    main()
