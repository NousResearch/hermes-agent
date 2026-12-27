"""``load_config()`` hands out an isolated tree without the cost of a generic deep copy."""
from __future__ import annotations

from hermes_cli import config as config_mod


def test_cached_load_is_isolated_and_skips_the_generic_deepcopy(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "model:\n  default: m\ncustom_providers:\n- name: a\n  models: {x: {context_length: 1}}\n", encoding="utf-8")
    pristine = config_mod.load_config()

    generic = []
    real = config_mod.copy.deepcopy
    monkeypatch.setattr(config_mod.copy, "deepcopy", lambda *a, **k: generic.append(1) or real(*a, **k))
    first = config_mod.load_config()
    assert first == pristine
    first["custom_providers"][0]["models"]["x"]["context_length"] = 2
    first["model"]["default"] = "changed"
    first["custom_providers"].append({})

    assert config_mod.load_config() == pristine
    assert not generic
