"""Real-loader discovery: the bundled plugin registers through ``PluginManager``.

The unit tests drive the runtime through a fake context; this file proves the pieces the real
manager owns — manifest discovery, opt-in gating, hook routing, the aux task and the slash
command — resolve from a temp ``HERMES_HOME`` exactly as ``hermes`` itself loads them.
"""

from __future__ import annotations

import pytest

import hermes_yaml as yaml

HOOKS = ("pre_llm_call", "post_llm_call", "on_session_open")


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _load(home, *, enabled: bool):
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["memagent"] if enabled else []}}), encoding="utf-8")
    from hermes_cli import plugins as pmod

    manager = pmod.PluginManager()
    manager.discover_and_load()
    return manager


def test_bundled_plugin_is_discovered_but_stays_off(hermes_home) -> None:
    manager = _load(hermes_home, enabled=False)

    loaded = manager._plugins["memagent"]
    assert loaded.manifest.source == "bundled"
    assert not loaded.enabled
    assert "not enabled" in (loaded.error or "")


def test_enabling_registers_every_hook_the_manifest_declares(hermes_home) -> None:
    manager = _load(hermes_home, enabled=True)
    loaded = manager._plugins["memagent"]

    assert loaded.enabled, loaded.error
    assert set(loaded.manifest.provides_hooks) == set(HOOKS)
    for hook in HOOKS:
        owners = {manager._hook_owners[(hook, id(cb))] for cb in manager._hooks[hook]
                  if (hook, id(cb)) in manager._hook_owners}
        assert "memagent" in owners
    assert loaded.manifest.provides_hooks == list(HOOKS)


def test_auxiliary_task_is_registered_for_the_model_picker(hermes_home) -> None:
    manager = _load(hermes_home, enabled=True)

    entry = manager._aux_tasks["memagent"]
    assert entry["display_name"] == "Memory sub-agent"
    assert entry["defaults"]["timeout"] == 120
    assert entry["defaults"]["provider"] == "auto"


def test_slash_command_is_registered_mid_turn(hermes_home) -> None:
    from hermes_cli.plugins import plugin_command_runs_mid_turn

    manager = _load(hermes_home, enabled=True)

    entry = manager._plugin_commands["memagent"]
    assert entry["plugin"] == "memagent"
    assert entry["busy_policy"] == "dispatch"
    assert plugin_command_runs_mid_turn("memagent") is True
