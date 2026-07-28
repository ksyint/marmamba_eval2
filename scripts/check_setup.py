"""One-shot health check: dependencies, GPU, checkpoints, datasets, configs.

    python scripts/check_setup.py
    python scripts/check_setup.py --data-root /data/SynDeepLesion

Run this first. It answers, in a few seconds, the questions that otherwise
surface as a crash forty minutes into an evaluation: is torch seeing the GPU,
is mamba_ssm importable, which model weights are actually present, and is the
dataset laid out the way the loader expects.

Exit code is non-zero only when something *required* is missing. Optional
pieces — mamba_ssm when you are not evaluating MARMamba, lpips when you pass
--no-lpips, a dataset you have not downloaded yet — are reported but do not
fail the check.
"""

import argparse
import importlib
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from mareval.config import CONFIG_ROOT, available_configs, load_config, validate_config
from mareval.models.loader import discover_checkpoints
from mareval.models.registry import get_spec
from mareval.version import __version__

REQUIRED = {
    "numpy": "arrays",
    "cv2": "image IO and the metric pipeline",
    "scipy": "SSIM filtering",
    "PIL": "resizing",
    "h5py": "SynDeepLesion HDF5 files",
    "omegaconf": "configuration",
}

OPTIONAL = {
    "torch": "everything that runs a model",
    "torchvision": "tensor image helpers",
    "timm": "layer utilities used by the backbones",
    "einops": "tensor rearrangement in the backbones",
    "mamba_ssm": "MARMamba only; the other three backbones do not need it",
    "lpips": "the perceptual metric (skip with --no-lpips)",
    "nibabel": "CLINIC-metal NIfTI volumes",
    "matplotlib": "CLINIC-metal figure rendering",
    "thop": "MACs in scripts/profile_models.py",
    "tqdm": "progress bars",
}


def probe(name: str) -> str:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return f"MISSING ({type(exc).__name__})"
    return str(getattr(module, "__version__", "ok"))


def check_torch() -> bool:
    try:
        import torch
    except ImportError:
        print("  torch is not installed — no model can be run (see docs/installation.md)")
        return False

    print(f"  torch {torch.__version__} (CUDA build: {torch.version.cuda})")
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            print(f"  cuda:{index}  {props.name}  "
                  f"{props.total_memory / 1024 ** 3:.1f} GiB  sm_{props.major}{props.minor}")
    else:
        print("  no CUDA device visible — CPU inference works but is very slow, "
              "and MARMamba needs CUDA for its mamba_ssm kernels")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint-dir", default="checkpoints", dest="checkpoint_dir")
    parser.add_argument("--data-root", default=None, dest="data_root")
    parser.add_argument("--clinic-root", default=None, dest="clinic_root")
    parser.add_argument("--deep", action="store_true",
                        help="open every HDF5 file rather than only checking names")
    args = parser.parse_args()

    ok = True
    print(f"mareval {__version__}   (python {sys.version.split()[0]})\n")

    print("required dependencies")
    for name, why in REQUIRED.items():
        status = probe(name)
        ok = ok and not status.startswith("MISSING")
        print(f"  {name:<14} {status:<22} {why}")

    print("\noptional dependencies")
    for name, why in OPTIONAL.items():
        print(f"  {name:<14} {probe(name):<22} {why}")

    print("\ncompute")
    check_torch()

    from mareval.models.loader import resolve_repo_path

    print(f"\ncheckpoints ({resolve_repo_path(args.checkpoint_dir).resolve()})")
    found = discover_checkpoints(args.checkpoint_dir)
    for name, path in found.items():
        spec = get_spec(name)
        marker = "found  " if path else "MISSING"
        extra = "" if path else f"  (expected one of: {', '.join(spec.checkpoint_names[:2])})"
        note = "  [needs mamba_ssm]" if spec.requires_mamba_ssm else ""
        print(f"  {spec.display_name:<12} {marker} {path or ''}{extra}{note}")
    if not any(found.values()):
        ok = False
        print("  no weights at all — nothing can be evaluated. See checkpoints/README.md.")

    print(f"\nconfigs ({CONFIG_ROOT})")
    for name in available_configs():
        try:
            cfg = load_config(name)
            validate_config(cfg, require_data=False)
            print(f"  {name:<32} ok   (model={cfg.model.name})")
        except Exception as exc:
            ok = False
            print(f"  {name:<32} FAILED: {exc}")

    if args.data_root or args.clinic_root:
        from mareval.data.verify import (
            format_report,
            verify_clinic_metal,
            verify_syn_deeplesion,
        )

        print("\ndatasets")
        if args.data_root:
            print(format_report(verify_syn_deeplesion(args.data_root, deep=args.deep)))
        if args.clinic_root:
            print(format_report(verify_clinic_metal(args.clinic_root)))
    else:
        print("\ndatasets\n  (pass --data-root and/or --clinic-root to check them)")

    print("\n" + ("setup looks good" if ok else "something required is missing — see above"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
