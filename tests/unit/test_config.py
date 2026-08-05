"""Config composition, overrides and validation."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from mareval.config import (
    CONFIG_ROOT,
    ConfigError,
    apply_overrides,
    available_configs,
    load_config,
    to_dict,
    validate_config,
)


def test_every_shipped_config_loads_and_validates():
    for name in available_configs():
        cfg = load_config(name)
        validate_config(cfg, require_data=False)


def test_default_declares_every_section():
    cfg = load_config("default")
    for section in ("model", "data", "eval", "profile"):
        assert section in cfg


@pytest.mark.parametrize(
    "name,model",
    [("model/marmamba", "marmamba"), ("model/marvit", "marvit"),
     ("model/marformer", "marformer"), ("model/marpvt", "marpvt")],
)
def test_one_config_per_backbone(name, model):
    assert load_config(name).model.name == model


def test_includes_are_overridden_by_the_including_file():
    cfg = load_config("dataset/clinic_metal")
    assert cfg.eval.test_mode == "has_metal"
    assert cfg.seed == 19, "inherited keys must survive"


def test_dotlist_overrides():
    cfg = load_config("default", ["model.name=marpvt", "eval.lpips=false", "data.size=256"])
    assert (cfg.model.name, cfg.eval.lpips, cfg.data.size) == ("marpvt", False, 256)


def test_apply_overrides_leaves_the_original_alone():
    base = load_config("default")
    variant = apply_overrides(base, {"data": {"size": 128}})
    assert variant.data.size == 128
    assert base.data.size == 416


def test_circular_includes_are_detected(tmp_path):
    (tmp_path / "a.yaml").write_text("includes: b\nvalue: 1\n")
    (tmp_path / "b.yaml").write_text("includes: a\nvalue: 2\n")
    with pytest.raises(ValueError, match="circular"):
        load_config(tmp_path / "a.yaml")


def test_missing_config_lists_where_it_looked():
    with pytest.raises(FileNotFoundError, match="looked in"):
        load_config("does/not/exist")


def test_paper_defaults_are_preserved():
    """These decide whether numbers are comparable with the published tables."""
    cfg = load_config("default")
    assert cfg.data.size == 416
    assert cfg.eval.test_mode == "no_metal"
    assert cfg.eval.metric_source == "png"
    assert cfg.seed == 19


def test_validation_collects_every_problem_at_once():
    cfg = load_config("default", ["model.name=nope", "eval.test_mode=sideways"])
    with pytest.raises(ConfigError) as excinfo:
        validate_config(cfg, require_data=False)
    message = str(excinfo.value)
    assert "model.name" in message and "eval.test_mode" in message


@pytest.mark.parametrize("override,fragment", [
    ("model.name=resnet", "model.name"),
    ("eval.test_mode=all", "eval.test_mode"),
    ("eval.metric_source=jpeg", "eval.metric_source"),
    ("data.size=100", "multiple of 8"),
])
def test_validation_rejects_bad_values(override, fragment):
    cfg = load_config("default", [override])
    with pytest.raises(ConfigError, match=fragment):
        validate_config(cfg, require_data=False)


def test_data_root_is_required_when_running():
    with pytest.raises(ConfigError, match="data.root"):
        validate_config(load_config("default"), require_data=True)


def test_to_dict_is_json_ready():
    import json

    json.dumps(to_dict(load_config("default")))


def test_config_root_points_at_the_repo():
    assert (CONFIG_ROOT / "default.yaml").is_file()


def test_yaml_files_parse_standalone():
    for path in sorted(CONFIG_ROOT.rglob("*.yaml")):
        assert OmegaConf.load(path) is not None, path
