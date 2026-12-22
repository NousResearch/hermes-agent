"""Memory factory contracts through strict SDK validation and both loaders (#174826)."""

import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from agent.runtime_scope import bind_profile_scope, bind_state, scope_for_profile
from hermes_cli import plugins
from hermes_cli.plugin_host import is_hosted_object
from hermes_cli.plugin_validate import validate_plugin_dir
from plugins.memory import load_memory_provider
from tests.hermes_cli.plugin_host_support import _home_with_plugins


def _install(tmp_path, monkeypatch, mode, source) -> Path:
    home = _home_with_plugins(tmp_path, monkeypatch, {"notes": source}, isolation=mode)
    folder = home / "plugins" / "notes"
    (folder / "plugin.yaml").write_text(
        "name: notes\nkind: standalone\nversion: 1.0.0\ndescription: Notes\n"
        "requires_env: [NOTES_TOKEN]\noptional_env: [NOTES_OPTION]\n",
        encoding="utf-8",
    )
    report = validate_plugin_dir(folder, require_sdk=True)
    assert report.ok and not report.warnings, report.to_dict()
    return home


@contextmanager
def _load(mode):
    manager = plugins.get_plugin_manager()
    try:
        provider = load_memory_provider("notes")
        assert provider is not None
        assert is_hosted_object(provider) == (mode == "host")
        yield provider
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


_MEMORY = """
from hermes_sdk import Plugin, SecretsReader
from hermes_sdk.memory import MemoryProvider

plugin = Plugin()

@plugin.cli_command("notes-login")
def login(ctx, args):
    ctx.services.secrets.set("NOTES_TOKEN", "fixture")
    return "saved"

class Notes(MemoryProvider):
    name = "notes"

    def __init__(self, secrets: SecretsReader):
        self.secrets = secrets

    def get_tool_schemas(self):
        return []

    def is_available(self):
        return bool(self.secrets.get("NOTES_TOKEN"))

    def initialize(self, session_id, **kwargs):
        assert self.secrets.get("NOTES_TOKEN") == "fixture"
        assert self.secrets.get("NOTES_OPTION") == "enabled"
        assert self.secrets.location().endswith("/.env")
        assert not hasattr(self.secrets, "set")
        try:
            self.secrets.get("UNDECLARED_TOKEN")
        except ValueError:
            return
        raise AssertionError("undeclared secret accepted")

plugin.memory(Notes)
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_memory_reads_only_declared_profile_secrets_after_cli_exit(tmp_path, monkeypatch, mode):
    monkeypatch.delenv("NOTES_TOKEN", raising=False)
    monkeypatch.delenv("NOTES_OPTION", raising=False)
    home = _install(tmp_path, monkeypatch, mode, _MEMORY)
    sibling = shutil.copytree(home, tmp_path / "sibling")
    (home / ".env").write_text("NOTES_OPTION=enabled\nUNDECLARED_TOKEN=private\n", encoding="utf-8")
    login = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "notes-login"],
        capture_output=True, text=True, timeout=60, check=True,
    )
    assert "saved" in login.stdout

    with _load(mode) as provider:
        assert provider.is_available()
        provider.initialize("chat")
        with bind_state(scope_for_profile(home), secrets={}, terminal=False):
            assert not provider.is_available()

    monkeypatch.setenv("NOTES_TOKEN", "launch-only")
    with bind_profile_scope(sibling, hydrate_secrets=False), _load(mode) as other:
        assert not other.is_available()


@pytest.mark.parametrize("mode", ["in_process", "host"])
@pytest.mark.parametrize("factory", ["Notes", "lambda cls=Notes: cls()"])
def test_memory_preserves_zero_argument_factories(tmp_path, monkeypatch, mode, factory):
    source = """
from hermes_sdk import Plugin
from hermes_sdk.memory import MemoryProvider

class Notes(MemoryProvider):
    name = "notes"
    def is_available(self): return True
    def get_tool_schemas(self): return []
    def initialize(self, session_id, **kwargs): pass

group = Plugin()
plugin = Plugin()
"""
    _install(tmp_path, monkeypatch, mode, source + f"group.memory({factory})\nplugin.include(group)\n")
    with _load(mode) as provider:
        assert provider.is_available()
