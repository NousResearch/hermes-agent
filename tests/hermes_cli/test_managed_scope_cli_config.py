"""Managed scope reaches the classic CLI's config (CLI_CONFIG), which load_cli_config() builds from
load_config() plus a few CLI-only defaults: an administrator-pinned value must win there too,
including over those defaults.
"""
import importlib

import pytest


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    import hermes_cli.config as cfg
    from hermes_cli import managed_scope

    cfg._LOAD_CONFIG_CACHE.clear()
    cfg._RAW_CONFIG_CACHE.clear()
    managed_scope.invalidate_managed_cache()
    return home, managed


def _load_cli_config(home):
    """The classic CLI's loader; it resolves the home from HERMES_HOME (set by ``homes``)."""
    import cli

    return cli.load_cli_config()


def test_cli_config_honors_managed_skin(homes):
    """A managed display.skin must reach CLI_CONFIG (the TUI's source)."""
    home, managed = homes
    (home / "config.yaml").write_text("display:\n  skin: user_skin\n", encoding="utf-8")
    (managed / "config.yaml").write_text("display:\n  skin: charizard\n", encoding="utf-8")
    from hermes_cli import managed_scope

    managed_scope.invalidate_managed_cache()
    cfg = _load_cli_config(home)
    assert (cfg.get("display") or {}).get("skin") == "charizard"


def test_cli_config_managed_leaf_preserves_user_siblings(homes):
    """Managed display.skin must not wipe a user's other display.* prefs."""
    home, managed = homes
    (home / "config.yaml").write_text(
        "display:\n  skin: user_skin\n  show_reasoning: true\n", encoding="utf-8"
    )
    (managed / "config.yaml").write_text("display:\n  skin: charizard\n", encoding="utf-8")
    from hermes_cli import managed_scope

    managed_scope.invalidate_managed_cache()
    cfg = _load_cli_config(home)
    display = cfg.get("display") or {}
    assert display.get("skin") == "charizard"  # managed wins
    assert display.get("show_reasoning") is True  # user sibling preserved




def test_a_managed_model_leaf_keeps_the_users_bare_model_name(homes):
    """``model: my-model`` in the user file and a managed ``model.provider``: every loader keeps the
    user's model as ``model.default`` and takes the managed provider."""
    home, managed = homes
    (home / "config.yaml").write_text("model: my-model\n", encoding="utf-8")
    (managed / "config.yaml").write_text("model:\n  provider: openrouter\n", encoding="utf-8")
    from hermes_cli import managed_scope
    from hermes_cli.config import load_config
    from hermes_cli.config_effective import load_user_config_effective

    managed_scope.invalidate_managed_cache()
    for model in (_load_cli_config(home)["model"], load_config()["model"], load_user_config_effective()["model"]):
        assert model["default"] == "my-model"
        assert model["provider"] == "openrouter"


@pytest.mark.parametrize("user_file", ["", "{section}:\n  {key}: {user_value}\n"])
@pytest.mark.parametrize("yaml_value, value, section, key, user_value", [
    ("false", False, "display", "streaming", "true"),
    ("0", 0, "terminal", "lifetime_seconds", "900"),
    ("null", None, "model", "provider", "openrouter"),
    ("0", 0, "openrouter", "min_coding_score", "0.7"),
])
def test_a_managed_falsy_value_beats_the_cli_default_and_the_user(
        homes, user_file, yaml_value, value, section, key, user_value):
    """A managed ``false``/``0``/``null`` is a value the administrator set, not an unset key."""
    home, managed = homes
    (home / "config.yaml").write_text(user_file.format(section=section, key=key, user_value=user_value), encoding="utf-8")
    (managed / "config.yaml").write_text(f"{section}:\n  {key}: {yaml_value}\n", encoding="utf-8")
    from hermes_cli import managed_scope

    managed_scope.invalidate_managed_cache()
    assert _load_cli_config(home)[section][key] == value
