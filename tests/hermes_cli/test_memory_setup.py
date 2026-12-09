import re
from pathlib import Path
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


def test_post_setup_hands_off_to_selected_environment_on_restart_required(tmp_path, monkeypatch):
    """When pm.sync_venv commits a new generation (restart_required), post_setup must run inside
    that generation so newly installed SDKs are importable on the first setup run — even when
    cwd contains a same-named plugin folder that would otherwise shadow the SDK."""
    import json
    import sys
    import venv as stdlib_venv
    import pytest
    from pm import paths
    from pm.environments import site_packages

    home = tmp_path / "home"
    plugins_dir = home / "plugins"
    plugin_dir = plugins_dir / "shadowsdk"
    plugin_dir.mkdir(parents=True)
    # Minimal MemoryProvider plugin whose post_setup imports the SDK named `shadowsdk`
    # and writes the resolved module's marker into home/post_setup_result.json.
    (plugin_dir / "plugin.yaml").write_text("name: shadowsdk\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from agent.memory_provider import MemoryProvider\n"
        "\n"
        "class ShadowProvider(MemoryProvider):\n"
        "    @property\n"
        "    def name(self):\n"
        "        return 'shadowsdk'\n"
        "    def is_available(self):\n"
        "        return True\n"
        "    def initialize(self, session_id, **kwargs):\n"
        "        return None\n"
        "    def get_tool_schemas(self):\n"
        "        return []\n"
        "    def post_setup(self, hermes_home, config):\n"
        "        import shadowsdk\n"
        "        Path(hermes_home, 'post_setup_result.json').write_text(\n"
        "            json.dumps({'sdk_origin': shadowsdk.SDK_ORIGIN}), encoding='utf-8'\n"
        "        )\n"
        "\n"
        "def register(ctx):\n"
        "    ctx.register_memory_provider(ShadowProvider())\n",
        encoding="utf-8",
    )

    # Create a real venv representing the newly committed PM generation containing `shadowsdk`.
    new_venv = tmp_path / "new_gen_venv"
    stdlib_venv.EnvBuilder(with_pip=False, symlinks=(sys.platform != "win32")).create(new_venv)
    gen_site = site_packages(new_venv)
    gen_site.mkdir(parents=True, exist_ok=True)
    # Mirror the parent test interpreter's site-packages via a .pth file so repo deps (ruamel etc.) load.
    import sysconfig
    parent_site = sysconfig.get_paths()["purelib"]
    (gen_site / "_test_parent.pth").write_text(parent_site + "\n", encoding="utf-8")
    (gen_site / "shadowsdk.py").write_text("SDK_ORIGIN = 'selected-generation-sdk'\n", encoding="utf-8")

    # Confirm the parent process cannot import shadowsdk from the old environment.
    with pytest.raises(ImportError):
        __import__("shadowsdk")

    # Even with cwd inside ~/.hermes/plugins (where folder `shadowsdk/` sits), isolated handoff
    # must import the SDK from the new generation's site-packages, never the plugin directory.
    monkeypatch.chdir(plugins_dir)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(memory_setup, "get_hermes_home", lambda: home)
    monkeypatch.setattr(memory_setup, "_install_dependencies", lambda name: "restart_required")
    monkeypatch.setattr("pm.environments.selected_venv", lambda root: new_venv)
    monkeypatch.setattr("pm.environments._payload_manifest", lambda root: None)
    monkeypatch.setattr(paths, "repo_root", lambda: Path(memory_setup.__file__).resolve().parents[1])

    in_process_post_setup = MagicMock(side_effect=AssertionError("post_setup must not run in stale parent"))
    fake_provider = SimpleNamespace(post_setup=in_process_post_setup)
    monkeypatch.setattr(memory_setup, "_get_available_providers", lambda: [("shadowsdk", "local", fake_provider)])

    memory_setup.cmd_setup_provider("shadowsdk")

    in_process_post_setup.assert_not_called()
    result_file = home / "post_setup_result.json"
    assert result_file.is_file()
    assert json.loads(result_file.read_text(encoding="utf-8")) == {"sdk_origin": "selected-generation-sdk"}


def test_post_setup_skips_stale_process_when_handoff_unavailable(tmp_path, monkeypatch, capsys):
    """If restart_required cannot hand off to a selected venv, do not run post_setup in the stale
    parent (which would fail on missing newly-installed SDKs); tell the user to re-run setup."""
    post_setup = MagicMock()
    provider = SimpleNamespace(post_setup=post_setup)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(memory_setup, "_get_available_providers", lambda: [("honcho", "local", provider)])
    monkeypatch.setattr(memory_setup, "_curses_select", lambda *args, **kwargs: 0)
    monkeypatch.setattr(memory_setup, "_install_dependencies", lambda name: "restart_required")
    monkeypatch.setattr(memory_setup, "_handoff_post_setup_to_selected_environment", lambda name: False)

    memory_setup.cmd_setup_provider("honcho")
    memory_setup.cmd_setup(SimpleNamespace())

    post_setup.assert_not_called()
    out = capsys.readouterr().out
    assert "hermes memory setup honcho" in out


def test_post_setup_handoff_respects_recursion_guard(monkeypatch):
    """Once already relaunched into the selected environment, never spawn another handoff."""
    monkeypatch.setenv(memory_setup._POST_SETUP_RELAUNCH_ENV, "1")
    assert memory_setup._handoff_post_setup_to_selected_environment("honcho") is False
