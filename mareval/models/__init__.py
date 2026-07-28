"""The four MAR backbones, addressable by name.

``mamba.py``, ``vit.py``, ``marformer.py`` and ``pvt.py`` are vendored from
the upstream MARMamba repository with one change: ``mamba_ssm`` is imported
lazily.  Upstream every file imports it at module level even though only
MARMamba uses it (in the other three the Mamba block sits inside a
triple-quoted region), which made the CUDA-only package a hard requirement
for evaluating models that do not need it.
"""

from mareval.models.loader import (
    CheckpointNotFound,
    discover_checkpoints,
    find_checkpoint,
    load_model,
)
from mareval.models.registry import (
    REGISTRY,
    ModelSpec,
    available_models,
    build_model,
    canonical_name,
    get_spec,
)

__all__ = [
    "REGISTRY",
    "ModelSpec",
    "available_models",
    "build_model",
    "canonical_name",
    "get_spec",
    "load_model",
    "find_checkpoint",
    "discover_checkpoints",
    "CheckpointNotFound",
]
