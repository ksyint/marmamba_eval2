"""Layered YAML configuration.

A run is described by a config file plus optional dotlist overrides, so an
experiment is reproducible from one command line.  Files compose through
``includes:``, resolved relative to the including file and then to
``configs/``; the including file's own keys win.

    python scripts/evaluate_syn.py --config configs/model/marvit.yaml \\
        --set data.root=/data/SynDeepLesion eval.test_mode=has_metal
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from omegaconf import DictConfig, OmegaConf

CONFIG_ROOT = Path(__file__).resolve().parent.parent / "configs"

PathLike = Union[str, Path]


class ConfigError(ValueError):
    """Raised with every problem found, not just the first."""


def _resolve(path: PathLike, relative_to: Optional[Path] = None) -> Path:
    path = Path(path)
    if path.suffix not in (".yaml", ".yml"):
        path = path.with_suffix(".yaml")
    candidates = []
    if path.is_absolute():
        candidates.append(path)
    else:
        if relative_to:
            candidates.append(relative_to / path)
        candidates.append(CONFIG_ROOT / path)
        candidates.append(Path.cwd() / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"config {path} not found (looked in: {', '.join(str(c) for c in candidates)})"
    )


def _load(path: Path, seen: List[Path]) -> DictConfig:
    if path in seen:
        chain = " -> ".join(p.name for p in seen + [path])
        raise ValueError(f"circular includes: {chain}")
    seen = seen + [path]

    raw = OmegaConf.load(path)
    includes = raw.pop("includes", None) if "includes" in raw else None
    if includes is None:
        return raw

    if isinstance(includes, str):
        includes = [includes]

    merged = OmegaConf.create({})
    for include in includes:
        merged = OmegaConf.merge(merged, _load(_resolve(include, path.parent), seen))
    return OmegaConf.merge(merged, raw)


def load_config(path: PathLike, overrides: Optional[Sequence[str]] = None) -> DictConfig:
    cfg = _load(_resolve(path), [])
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(cfg)
    return cfg


def apply_overrides(cfg: DictConfig, overrides: Dict[str, Any]) -> DictConfig:
    """Return a copy with ``overrides`` applied; the original is untouched."""
    return OmegaConf.merge(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)),
                           OmegaConf.create(overrides))


def to_dict(cfg: DictConfig) -> Dict[str, Any]:
    return OmegaConf.to_container(cfg, resolve=True)


def available_configs(subdir: str = "") -> List[str]:
    root = CONFIG_ROOT / subdir if subdir else CONFIG_ROOT
    return sorted(str(p.relative_to(CONFIG_ROOT)) for p in root.rglob("*.yaml"))


def validate_config(cfg: DictConfig, require_data: bool = True) -> None:
    """Check a config before anything heavy is loaded.

    Every problem is collected and reported together: finding out about a
    typo in ``eval.test_mode`` after the model and LPIPS have been built
    wastes a minute for no reason.
    """
    from mareval.models.registry import ALIASES, REGISTRY

    problems: List[str] = []

    model = cfg.get("model", {})
    name = str(model.get("name", "")).lower().replace("-", "").replace("_", "")
    if not name:
        problems.append("model.name is required")
    elif name not in REGISTRY and name not in ALIASES:
        problems.append(
            f"model.name={model.get('name')!r} is unknown; choose from {sorted(REGISTRY)}"
        )

    evaluation = cfg.get("eval", {})
    mode = evaluation.get("test_mode", "no_metal")
    if mode not in ("no_metal", "has_metal"):
        problems.append(
            f"eval.test_mode={mode!r} must be 'no_metal' (exclude the metal region, the "
            "paper's default) or 'has_metal' (score the full image)"
        )

    source = evaluation.get("metric_source", "png")
    if source not in ("png", "tensor"):
        problems.append(
            f"eval.metric_source={source!r} must be 'png' (reproduces the published "
            "protocol) or 'tensor' (lossless, not comparable with the paper)"
        )

    data = cfg.get("data", {})
    if require_data and not data.get("root"):
        problems.append(
            "data.root is required; pass --data-root or --set data.root=/path/to/dataset"
        )

    size = int(data.get("size", 416) or 416)
    if size % 8 != 0:
        problems.append(
            f"data.size={size} must be a multiple of 8; the networks downsample three "
            "times and pad to a multiple of 8 internally"
        )

    if problems:
        raise ConfigError(
            "invalid configuration:\n" + "\n".join(f"  - {p}" for p in problems)
        )
