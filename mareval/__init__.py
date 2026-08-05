"""mareval — evaluation-only toolkit for the MARMamba model family.

Four backbones from the paper *Balancing Efficiency and Restoration:
Lightweight Mamba-Based Model for CT Metal Artifact Reduction* — MARMamba,
MARViT, MARformer and MARPVT — behind one interface, so any of them can be
evaluated by name with weights picked up from a checkpoint directory.

Training code is deliberately absent. This repository runs inference, scores
it, and profiles efficiency; nothing here updates a weight.

Symbols are imported lazily so that ``import mareval`` costs nothing and the
dataset, config and metric layers stay usable on a machine without torch.
"""

from __future__ import annotations

from typing import Any

from mareval.version import __version__

_LAZY = {
    "load_config": "mareval.config",
    "validate_config": "mareval.config",
    "available_configs": "mareval.config",
    "available_models": "mareval.models.registry",
    "build_model": "mareval.models.registry",
    "load_model": "mareval.models.loader",
    "find_checkpoint": "mareval.models.loader",
    "discover_checkpoints": "mareval.models.loader",
    "SynDeepLesionDataset": "mareval.data.syn_deeplesion",
    "ClinicMetalDataset": "mareval.data.clinic_metal",
    "verify_syn_deeplesion": "mareval.data.verify",
    "verify_clinic_metal": "mareval.data.verify",
    "run_syn_deeplesion": "mareval.engine.inference",
    "run_clinic_metal": "mareval.engine.inference",
    "evaluate_predictions": "mareval.engine.evaluate",
    "score_saved_directory": "mareval.engine.evaluate",
    "profile_model": "mareval.engine.profile",
    "aggregate_by_group": "mareval.metrics.aggregate",
    "format_table": "mareval.metrics.aggregate",
    "compare_models": "mareval.metrics.aggregate",
}

__all__ = ["__version__", *sorted(_LAZY)]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'mareval' has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
