"""Fixtures for the test suite.

Everything here runs without torch, without a GPU and without the real
datasets: the loaders, the metric pipeline, the config layer and the
checkpoint discovery are exercised against miniature fixtures that share the
real layouts.  Tests that would need torch are marked ``@pytest.mark.torch``
and skipped when it is absent, so the suite is green on a laptop and more
thorough on a workstation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.fixtures import make_clinic_metal, make_syn_deeplesion  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "torch: requires PyTorch")
    config.addinivalue_line("markers", "gpu: requires a CUDA device")


def _has(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


def pytest_collection_modifyitems(config, items):
    skip_torch = pytest.mark.skip(reason="PyTorch is not installed")
    for item in items:
        if "torch" in item.keywords and not _has("torch"):
            item.add_marker(skip_torch)


@pytest.fixture(scope="session")
def syn_root(tmp_path_factory) -> Path:
    return make_syn_deeplesion(tmp_path_factory.mktemp("syn"), num_cases=3, size=32)


@pytest.fixture(scope="session")
def clinic_root(tmp_path_factory) -> Path:
    return make_clinic_metal(tmp_path_factory.mktemp("clinic"), num_volumes=2, slices=3, size=32)


@pytest.fixture
def gray_pair():
    """A (prediction, target) pair of float CHW arrays in [0, 1]."""
    rng = np.random.default_rng(7)
    target = rng.random((1, 1, 32, 32)).astype(np.float32)
    prediction = np.clip(target + 0.02 * rng.standard_normal(target.shape), 0, 1).astype(
        np.float32
    )
    return prediction, target


@pytest.fixture
def checkpoint_dir(tmp_path) -> Path:
    """An empty directory standing in for ``checkpoints/``."""
    path = tmp_path / "checkpoints"
    path.mkdir()
    return path
