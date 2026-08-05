"""Model registry and checkpoint discovery."""

from __future__ import annotations

import pytest

from mareval.models.loader import (
    CheckpointNotFound,
    discover_checkpoints,
    extract_state_dict,
    find_checkpoint,
    resolve_repo_path,
    strip_data_parallel_prefix,
)
from mareval.models.registry import ALIASES, REGISTRY, available_models, canonical_name, get_spec


def test_all_four_paper_models_are_registered():
    assert available_models() == ["marformer", "marmamba", "marpvt", "marvit"]


@pytest.mark.parametrize("alias,expected", sorted(ALIASES.items()))
def test_aliases_resolve(alias, expected):
    assert canonical_name(alias) == expected


@pytest.mark.parametrize("spelling", ["MARMamba", "mar-mamba", "MAR_MAMBA", " marmamba "])
def test_names_are_normalised(spelling):
    assert canonical_name(spelling) == "marmamba"


def test_unknown_model_lists_the_alternatives():
    with pytest.raises(KeyError) as excinfo:
        canonical_name("resnet")
    assert "marmamba" in str(excinfo.value)


def test_only_marmamba_needs_the_cuda_kernels():
    """The other three import mamba_ssm upstream but never call it."""
    needs = {name for name, spec in REGISTRY.items() if spec.requires_mamba_ssm}
    assert needs == {"marmamba"}


def test_every_spec_declares_single_channel_input():
    for spec in REGISTRY.values():
        assert spec.defaults["in_channels"] == 1, spec.name


def test_shipped_checkpoint_is_discovered():
    assert find_checkpoint("marmamba", "checkpoints").name == "MARMamba_ckpt"


def test_discovery_reports_missing_models():
    found = discover_checkpoints("checkpoints")
    assert found["marmamba"] is not None
    assert set(found) == set(available_models())


def test_missing_checkpoint_error_names_what_it_looked_for(checkpoint_dir):
    with pytest.raises(CheckpointNotFound) as excinfo:
        find_checkpoint("marvit", checkpoint_dir)
    message = str(excinfo.value)
    assert "MARViT_ckpt" in message and "--checkpoint" in message


@pytest.mark.parametrize("filename", ["MARViT_ckpt", "marvit.pth", "MARViT.pth", "marvit_ckpt"])
def test_conventional_filenames_are_all_accepted(checkpoint_dir, filename):
    (checkpoint_dir / filename).write_bytes(b"stub")
    assert find_checkpoint("marvit", checkpoint_dir).name == filename


def test_explicit_path_wins(checkpoint_dir, tmp_path):
    explicit = tmp_path / "somewhere_else.pth"
    explicit.write_bytes(b"stub")
    assert find_checkpoint("marvit", checkpoint_dir, explicit) == explicit


def test_explicit_missing_path_is_an_error(checkpoint_dir, tmp_path):
    with pytest.raises(CheckpointNotFound):
        find_checkpoint("marvit", checkpoint_dir, tmp_path / "nope.pth")


def test_relative_dir_falls_back_to_the_repo_root():
    """Runners are often launched from scripts/; the default must still work."""
    assert resolve_repo_path("checkpoints").is_dir()


def test_absolute_paths_are_untouched():
    assert str(resolve_repo_path("/tmp")) == "/tmp"


def test_data_parallel_prefix_is_stripped():
    """The released weights were saved from nn.DataParallel."""
    assert strip_data_parallel_prefix({"module.a": 1, "module.b": 2}) == {"a": 1, "b": 2}


def test_unprefixed_state_dict_is_left_alone():
    assert strip_data_parallel_prefix({"a": 1, "b": 2}) == {"a": 1, "b": 2}


def test_partial_prefix_is_not_mangled():
    mixed = {"module.a": 1, "b": 2}
    assert strip_data_parallel_prefix(mixed) == mixed


def test_empty_state_dict():
    assert strip_data_parallel_prefix({}) == {}


@pytest.mark.parametrize("wrapper", ["state_dict", "model_state_dict", "net", "model"])
def test_nested_payloads_are_unwrapped(wrapper):
    inner = {"conv.weight": {"nested": 1}}
    assert extract_state_dict({wrapper: inner, "epoch": 3}) is inner


def test_flat_payload_is_returned_as_is():
    flat = {"conv.weight": 1}
    assert extract_state_dict(flat) is flat


def test_non_dict_payload_is_rejected():
    with pytest.raises(TypeError):
        extract_state_dict([1, 2, 3])


def test_the_released_checkpoint_really_is_data_parallel():
    """Guards the assumption the loader is built on."""
    import zipfile

    path = "checkpoints/MARMamba_ckpt"
    assert zipfile.is_zipfile(path), "expected a torch.save zip archive"
    with zipfile.ZipFile(path) as archive:
        blob = archive.read(next(n for n in archive.namelist() if n.endswith("data.pkl")))
    assert b"module." in blob
