"""An explicit empty mapping is a value, not a section of inherited settings."""

import pytest

import hermes_yaml as yaml
from hermes_cli.config import DEFAULT_CONFIG, load_config, migrate_config, save_config


@pytest.mark.parametrize("operation", ["save", "remove_plugin"])
def test_save_keeps_explicit_empty_containers(tmp_path, monkeypatch, operation):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    path.write_text(
        "terminal:\n  docker_env: {}\n  docker_forward_env: []\n"
        "agent: {}\nplugins:\n  enabled: [keep, remove]\n",
        encoding="utf-8",
    )

    if operation == "remove_plugin":
        from hermes_cli.plugins_cmd import _forget_plugin_config

        _forget_plugin_config({"remove"})
    else:
        save_config(load_config())

    raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if operation == "remove_plugin":
        assert raw["plugins"]["enabled"] == ["keep"]
    assert raw.get("agent", {}) == {}  # Don't write out the merged section defaults.
    assert raw["terminal"] == {"docker_env": {}, "docker_forward_env": []}


def test_migration_keeps_explicit_empty_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    # Make v63 rewrite a value so the migration strips defaults between steps.
    path.write_text(
        "_config_version: 61\npaste_collapse_threshold: 5\n"
        "terminal:\n  backend: docker\n  docker_env: {}\n",
        encoding="utf-8",
    )

    migrate_config(interactive=False, quiet=True)

    raw = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    assert raw["_config_version"] == DEFAULT_CONFIG["_config_version"]
    assert raw["paste_collapse_threshold"] == 50
    assert raw["terminal"] == {"backend": "docker", "docker_env": {}}
