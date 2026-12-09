import logging
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

from hermes_cli import memory_setup
from hermes_cli.memory_setup import _CANCELLED








def test_cmd_setup_generic_choice_cancel_writes_nothing(tmp_path, monkeypatch):
    class ChoiceProvider:
        def __init__(self):
            self.save_config = MagicMock()

        def get_config_schema(self):
            return [{
                "key": "mode",
                "description": "Mode",
                "default": "one",
                "choices": ["one", "two"],
            }]

    provider = ChoiceProvider()
    selections = iter([0, _CANCELLED])
    save_config = MagicMock()
    install_dependencies = MagicMock()

    monkeypatch.setattr(memory_setup, "_get_available_providers", lambda: [("fake", "local", provider)])
    monkeypatch.setattr(memory_setup, "_curses_select", lambda *args, **kwargs: next(selections))
    monkeypatch.setattr(memory_setup, "_install_dependencies", install_dependencies)
    monkeypatch.setattr(memory_setup, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"memory": {}})
    monkeypatch.setattr("hermes_cli.config.save_config", save_config)

    memory_setup.cmd_setup(SimpleNamespace())

    install_dependencies.assert_called_once_with("fake")
    save_config.assert_not_called()
    provider.save_config.assert_not_called()
    assert not (tmp_path / ".env").exists()


# _write_env_vars's CR/LF-stripping, denylist, and plain-value-roundtrip
# behavior is covered by tests/hermes_cli/test_memory_setup_env_denylist.py,
# which exercises the current save_env_value-routed signature
# (env_writes, hermes_home=None) \u2014 these three tests pinned the prior direct
# Path.write_text(env_path, env_writes) signature/implementation and were
# removed along with it (#60587).


# ---------------------------------------------------------------------------
# provider extras — mode-aware expansion (#70636)
# ---------------------------------------------------------------------------





def test_install_dependencies_prepares_declared_extra_even_if_importable(tmp_path, monkeypatch):
    """PM, not ambient importability, decides whether constraints are current."""
    import hermes_yaml as _yaml

    plugin_dir = tmp_path / "mem0"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text(
        _yaml.safe_dump({"extra": "mem0"}), encoding="utf-8"
    )
    monkeypatch.setattr(
        "plugins.memory.find_provider_dir", lambda name: plugin_dir
    )

    synced = []

    import pm

    monkeypatch.setattr(pm, "available", lambda extra: True)
    monkeypatch.setattr(
        pm, "sync_venv",
        lambda extras=None, explicit=False: synced.append((list(extras or []), explicit)),
    )

    memory_setup._install_dependencies("mem0")

    assert synced == [(["mem0"], True)]


def test_cmd_status_memory_tool_gate_disabled(capsys, monkeypatch):
    """When both memory stores are disabled, Memory status reports memory tool as disabled."""
    _cfg = {"memory": {"memory_enabled": False, "user_profile_enabled": False}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: _cfg)
    # check_memory_requirements() reads the readonly loader, not load_config.
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: _cfg, raising=False
    )
    monkeypatch.setattr(memory_setup, "_get_available_providers", list)

    memory_setup.cmd_status(SimpleNamespace())

    captured = capsys.readouterr().out
    assert re.search(r"Memory tool:\s+disabled", captured)
    assert re.search(r"Memory injection:\s+disabled", captured)
    assert re.search(r"User profile:\s+disabled", captured)


def test_cmd_status_memory_tool_gate_enabled(capsys, monkeypatch):
    """When at least one memory store is enabled, Memory status reports memory tool as enabled."""
    _cfg = {"memory": {"memory_enabled": True, "user_profile_enabled": False}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: _cfg)
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: _cfg, raising=False
    )
    monkeypatch.setattr(memory_setup, "_get_available_providers", list)

    memory_setup.cmd_status(SimpleNamespace())

    captured = capsys.readouterr().out
    assert re.search(r"Memory tool:\s+enabled", captured)
    assert re.search(r"Memory injection:\s+enabled", captured)
    assert re.search(r"User profile:\s+disabled", captured)


def _setup_pressing_enter(tmp_path, monkeypatch, memory_cfg: dict) -> dict:
    """Run ``hermes memory setup`` against a real config.yaml, accepting the picker's cursor.

    While the picker is open another writer saves an unrelated key; the wizard must not
    clobber it with the snapshot it read before the picker.
    """
    from hermes_cli.config import load_config, save_config

    def pick_while_another_writer_saves(title, items, default=0, **kw):
        other = load_config()
        other["display"]["skin"] = "saved-mid-pick"
        save_config(other)
        return default

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cfg = load_config()
    cfg["memory"] = memory_cfg
    save_config(cfg)
    providers = [("first", "local", SimpleNamespace()), ("active", "local", SimpleNamespace())]
    monkeypatch.setattr(memory_setup, "_get_available_providers", lambda: providers)
    monkeypatch.setattr(memory_setup, "_install_dependencies", lambda name: None)
    monkeypatch.setattr(memory_setup, "_curses_select", pick_while_another_writer_saves)

    memory_setup.cmd_setup(SimpleNamespace())
    after = load_config()
    assert after["display"]["skin"] == "saved-mid-pick"
    return after["memory"]


def test_cmd_setup_enter_keeps_the_active_provider(tmp_path, monkeypatch):
    """#57931: the cursor started on "Built-in only", so Enter silently cleared memory.provider."""
    assert _setup_pressing_enter(tmp_path, monkeypatch, {"provider": "active"})["provider"] == "active"


def test_cmd_setup_enter_on_fresh_install_stays_builtin(tmp_path, monkeypatch):
    assert _setup_pressing_enter(tmp_path, monkeypatch, {})["provider"] == ""


def _status_output_with_loader(capsys, monkeypatch, loader) -> str:
    """Run ``cmd_status`` for a configured provider that discovery lists but *loader* cannot deliver."""
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"memory": {"provider": "broken"}})
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"memory": {"provider": "broken"}},
        raising=False,
    )
    monkeypatch.setattr("hermes_cli.tools_config._get_platform_tools", lambda *args, **kwargs: {"memory"})
    monkeypatch.setattr("tools.memory_tool.check_memory_requirements", lambda: True)
    monkeypatch.setattr("plugins.memory.discover_memory_providers", lambda: [("broken", "local", False)])
    monkeypatch.setattr("plugins.memory.load_memory_provider", loader)

    memory_setup.cmd_status(SimpleNamespace())
    return capsys.readouterr().out


def test_cmd_status_distinguishes_installed_provider_load_failure(capsys, monkeypatch):
    output = _status_output_with_loader(capsys, monkeypatch, lambda name: None)

    assert "Plugin:    installed — LOAD FAILED" in output
    assert "Load error: provider returned no instance" in output
    assert "Install the 'broken' memory plugin" not in output


def test_cmd_status_keeps_actionable_loader_diagnostic(capsys, monkeypatch):
    logger = logging.getLogger("plugins.memory")

    def load_broken(name):
        logger.debug("Failed to exec_module %s: Python 3.14 is unsupported", name)
        logger.warning("Memory provider '%s' loaded but no provider instance found", name)

    output = _status_output_with_loader(capsys, monkeypatch, load_broken)

    assert "Load error: Failed to exec_module broken: Python 3.14 is unsupported" in output
    assert "loaded but no provider instance found" not in output


def test_cmd_status_names_a_raised_loader_exception(capsys, monkeypatch):
    def raise_broken(name):
        raise ImportError("No module named 'broken_dep'")

    output = _status_output_with_loader(capsys, monkeypatch, raise_broken)

    assert "Plugin:    installed — LOAD FAILED" in output
    assert "Load error: ImportError: No module named 'broken_dep'" in output
    assert "Install the 'broken' memory plugin" not in output
