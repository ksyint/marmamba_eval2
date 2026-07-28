"""Model registry: name -> constructor, with the architecture hyper-parameters
that the released checkpoints were trained with.

The upstream repository hard-codes ``MambaFormer(in_channels=1)`` in each test
script, so evaluating one of the other three backbones means editing the
script.  Here every backbone is addressable by name, from the CLI or from a
YAML config, and the defaults below are the ones that reproduce the paper.

Changing a default silently breaks checkpoint loading: the shapes stop
matching and ``load_state_dict`` reports a wall of missing keys.  Override
them per model in ``configs/model/*.yaml`` instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

DISPLAY_NAMES = {
    "marmamba": "MARMamba",
    "marvit": "MARViT",
    "marformer": "MARformer",
    "marpvt": "MARPVT",
}

ALIASES = {
    "mamba": "marmamba",
    "mambaformer": "marmamba",
    "vit": "marvit",
    "vitformer": "marvit",
    "former": "marformer",
    "pvt": "marpvt",
    "pvtformer": "marpvt",
}


@dataclass
class ModelSpec:
    name: str
    display_name: str
    module: str
    cls: str
    defaults: Dict[str, Any] = field(default_factory=dict)
    requires_mamba_ssm: bool = False
    checkpoint_names: List[str] = field(default_factory=list)

    def build(self, **overrides):
        import importlib

        params = dict(self.defaults)
        params.update({k: v for k, v in overrides.items() if v is not None})
        module = importlib.import_module(self.module)
        return getattr(module, self.cls)(**params)


REGISTRY: Dict[str, ModelSpec] = {
    "marmamba": ModelSpec(
        name="marmamba",
        display_name="MARMamba",
        module="mareval.models.mamba",
        cls="MambaFormer",
        defaults={"in_channels": 1, "input_size": 256, "depth": [1, 2, 2, 4, 1], "dim": 12},
        requires_mamba_ssm=True,
        checkpoint_names=["MARMamba_ckpt", "marmamba.pth", "MARMamba.pth", "marmamba_ckpt"],
    ),
    "marvit": ModelSpec(
        name="marvit",
        display_name="MARViT",
        module="mareval.models.vit",
        cls="ViTFormer",
        defaults={
            "in_channels": 1,
            "input_size": 256,
            "depth": [1, 2, 2, 4, 1],
            "num_heads": [4, 6, 6, 8],
            "dim": 12,
        },
        checkpoint_names=["MARViT_ckpt", "marvit.pth", "MARViT.pth", "marvit_ckpt"],
    ),
    "marformer": ModelSpec(
        name="marformer",
        display_name="MARformer",
        module="mareval.models.marformer",
        cls="MARformer",
        defaults={"in_channels": 1, "dim": 12, "depth": [1, 2, 2, 4], "num_heads": [4, 6, 6, 8]},
        checkpoint_names=["MARformer_ckpt", "marformer.pth", "MARformer.pth", "marformer_ckpt"],
    ),
    "marpvt": ModelSpec(
        name="marpvt",
        display_name="MARPVT",
        module="mareval.models.pvt",
        cls="PVTFormer",
        defaults={
            "in_channels": 1,
            "input_size": 256,
            "depth": [1, 2, 2, 4, 1],
            "num_heads": [4, 6, 6, 8],
            "sra_size": [7, 7, 7, 7],
            "dim": 12,
        },
        checkpoint_names=["MARPVT_ckpt", "marpvt.pth", "MARPVT.pth", "marpvt_ckpt"],
    ),
}


def canonical_name(name: str) -> str:
    key = str(name).strip().lower().replace("-", "").replace("_", "")
    if key in REGISTRY:
        return key
    if key in ALIASES:
        return ALIASES[key]
    raise KeyError(
        f"unknown model {name!r}; available: {', '.join(sorted(REGISTRY))} "
        f"(aliases: {', '.join(sorted(ALIASES))})"
    )


def get_spec(name: str) -> ModelSpec:
    return REGISTRY[canonical_name(name)]


def available_models() -> List[str]:
    return sorted(REGISTRY)


def build_model(name: str, **overrides):
    """Instantiate a backbone by name, on the CPU, in eval mode."""
    spec = get_spec(name)
    model = spec.build(**overrides)
    model.eval()
    return model
