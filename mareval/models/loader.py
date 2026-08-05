"""Checkpoint discovery and loading.

Two things about the released weights make naive loading fail, and both are
handled here so that "drop the files in ``checkpoints/`` and run" actually
works.

**The ``module.`` prefix.** Training wrapped the network in
``nn.DataParallel``, so every key in the released state dict is prefixed with
``module.``.  Upstream this is papered over by wrapping the model in
``DataParallel`` at test time too, which forces a CUDA context and breaks on
a CPU-only machine.  :func:`strip_data_parallel_prefix` normalises the keys
instead, so the plain module loads anywhere and multi-GPU stays optional.

**Nested payloads.** Checkpoints in the wild are sometimes the bare state
dict and sometimes a dict with the weights under ``state_dict`` /
``model_state_dict`` / ``net`` / ``model``.  :func:`extract_state_dict`
accepts either.

``torch.load`` is called with ``map_location`` so a GPU-trained checkpoint
loads on CPU, and with ``weights_only=True`` where the installed torch
supports it — the default flipped in torch 2.6 and the flag is the difference
between "loads" and "refuses to unpickle" across versions.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from mareval.models.registry import ModelSpec, get_spec

log = logging.getLogger(__name__)

PathLike = Union[str, Path]

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_repo_path(path: PathLike) -> Path:
    """Interpret a relative path against the CWD, then against the repo root.

    ``checkpoints`` is the documented default, and the runners are often
    invoked from inside ``scripts/`` (which is how the upstream README does
    it).  Without this, that reports "no weights at all" while the files sit
    one directory up.
    """
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    from_root = REPO_ROOT / candidate
    return from_root if from_root.exists() else candidate

STATE_DICT_KEYS = ("state_dict", "model_state_dict", "net", "model", "params", "weights")
CHECKPOINT_SUFFIXES = ("", ".pth", ".pt", ".ckpt", ".pth.tar", ".bin")


class CheckpointNotFound(FileNotFoundError):
    """Raised with the list of names that were searched for."""


def find_checkpoint(model_name: str, checkpoint_dir: PathLike,
                    explicit: Optional[PathLike] = None) -> Path:
    """Locate a model's weights inside ``checkpoint_dir``.

    An explicit ``--checkpoint`` always wins.  Otherwise the registry's list
    of conventional filenames is tried, then a case-insensitive glob, so
    ``MARViT_ckpt``, ``marvit.pth`` and ``MARVIT.pt`` are all accepted.
    """
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise CheckpointNotFound(f"checkpoint {path} does not exist")
        return path

    spec = get_spec(model_name)
    root = resolve_repo_path(checkpoint_dir)
    if not root.exists():
        raise CheckpointNotFound(
            f"checkpoint directory {root} does not exist. Create it and place the "
            f"weights inside (see checkpoints/README.md)."
        )

    for name in spec.checkpoint_names:
        for suffix in CHECKPOINT_SUFFIXES:
            candidate = root / f"{name}{suffix}"
            if candidate.is_file():
                return candidate

    stems = {name.lower() for name in spec.checkpoint_names}
    for candidate in sorted(root.iterdir()):
        if candidate.is_file() and candidate.name.lower() in stems:
            return candidate
    for candidate in sorted(root.iterdir()):
        if candidate.is_file() and spec.name in candidate.name.lower().replace("-", ""):
            return candidate

    present = sorted(p.name for p in root.iterdir() if p.is_file()) or ["(directory is empty)"]
    raise CheckpointNotFound(
        f"no checkpoint for {spec.display_name} in {root}.\n"
        f"  looked for: {', '.join(spec.checkpoint_names)}\n"
        f"  found:      {', '.join(present)}\n"
        f"Rename the file to one of the expected names, or pass "
        f"--checkpoint /path/to/weights. See checkpoints/README.md."
    )


def discover_checkpoints(checkpoint_dir: PathLike) -> Dict[str, Optional[Path]]:
    """Map every registered model to its checkpoint, or ``None`` if absent."""
    from mareval.models.registry import available_models

    found: Dict[str, Optional[Path]] = {}
    for name in available_models():
        try:
            found[name] = find_checkpoint(name, checkpoint_dir)
        except CheckpointNotFound:
            found[name] = None
    return found


def extract_state_dict(payload: Any) -> Dict[str, Any]:
    """Unwrap a state dict from whatever the checkpoint actually contains."""
    if not isinstance(payload, dict):
        raise TypeError(f"unsupported checkpoint payload of type {type(payload).__name__}")
    if any(isinstance(value, dict) for value in payload.values()):
        for key in STATE_DICT_KEYS:
            if key in payload and isinstance(payload[key], dict):
                log.debug("unwrapped state dict from key %r", key)
                return payload[key]
    return payload


def strip_data_parallel_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the ``module.`` prefix that ``nn.DataParallel`` adds.

    Done unconditionally-but-safely: if not every key carries the prefix the
    dict is returned untouched, so a checkpoint saved from a bare module is
    never mangled.
    """
    if not state_dict:
        return state_dict
    if all(key.startswith("module.") for key in state_dict):
        return {key[len("module."):]: value for key, value in state_dict.items()}
    return state_dict


def load_torch_checkpoint(path: PathLike, map_location: str = "cpu") -> Any:
    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except Exception as exc:
        log.warning(
            "weights_only load failed for %s (%s); retrying without it. Only do this "
            "for checkpoints you trust — unpickling runs arbitrary code.", path, exc,
        )
        return torch.load(path, map_location=map_location)


def load_model(
    model_name: str,
    checkpoint_dir: PathLike = "checkpoints",
    checkpoint: Optional[PathLike] = None,
    device: Optional[Any] = None,
    strict: bool = True,
    overrides: Optional[Dict[str, Any]] = None,
    data_parallel: bool = False,
):
    """Build a backbone, load its weights and move it to ``device``.

    Returns ``(model, info)`` where ``info`` records the resolved checkpoint
    path, the parameter count and any key mismatches, so a run's results file
    documents exactly which weights produced it.
    """
    import torch.nn as nn

    from mareval.models.registry import build_model
    from mareval.utils.device import resolve_device

    spec: ModelSpec = get_spec(model_name)
    path = find_checkpoint(spec.name, checkpoint_dir, checkpoint)
    device = device if device is not None else resolve_device()

    model = build_model(spec.name, **(overrides or {}))
    state_dict = strip_data_parallel_prefix(extract_state_dict(load_torch_checkpoint(path)))

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"{spec.display_name}: checkpoint {path} does not match the architecture.\n"
            f"  missing keys ({len(missing)}):    {list(missing)[:6]}{' ...' if len(missing) > 6 else ''}\n"
            f"  unexpected keys ({len(unexpected)}): {list(unexpected)[:6]}"
            f"{' ...' if len(unexpected) > 6 else ''}\n"
            "This almost always means the architecture hyper-parameters differ from the "
            "ones the checkpoint was trained with. Check configs/model/"
            f"{spec.name}.yaml, or pass --no-strict to load anyway."
        )
    if missing or unexpected:
        log.warning(
            "%s loaded non-strictly: %d missing, %d unexpected keys",
            spec.display_name, len(missing), len(unexpected),
        )

    model = model.to(device)
    model.eval()
    if data_parallel:
        import torch

        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        else:
            log.info("data_parallel requested but only one device is visible; skipping")

    info = {
        "model": spec.name,
        "display_name": spec.display_name,
        "checkpoint": str(path),
        "checkpoint_bytes": path.stat().st_size,
        "device": str(device),
        "num_parameters": count_parameters(model),
        "num_parameters_millions": round(count_parameters(model) / 1e6, 4),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "architecture": {**spec.defaults, **(overrides or {})},
    }
    log.info(
        "%s | %s | %.2fM params | %s",
        spec.display_name, path, info["num_parameters_millions"], device,
    )
    return model, info


def count_parameters(model, trainable_only: bool = False) -> int:
    params = model.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return int(sum(p.numel() for p in params))
