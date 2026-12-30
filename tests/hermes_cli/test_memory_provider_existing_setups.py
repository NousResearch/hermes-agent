"""Setups people already have keep working: a memory provider that is selected or in ``plugins.enabled``, one per
profile, and an installed one that is chosen later. Each goes through the route, command or agent start a user
takes, with status rows and whole output lines compared."""

from __future__ import annotations

import json
import sys
import zipfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

_PROVIDER = """
from pathlib import Path
from agent.memory_provider import MemoryProvider

class Provider(MemoryProvider):
    name = {name!r}
    def is_available(self): return True
    def initialize(self, session_id, **kw): pass
    def get_tool_schemas(self):
        return [{{"name": "{name}_recall", "description": "recall", "parameters": {{"type": "object", "properties": {{}}}}}}]
    def handle_tool_call(self, *a, **kw): return "{{}}"
    def get_config_schema(self): return [{{"key": "space", "description": "Space"}}]
    def backup_paths(self): return [str(Path.home() / ".{name}store")]

def register(ctx):
    ctx.register_memory_provider(Provider())
"""

_PANEL = """
from plugins.memory.config_schema import ProviderConfigSchema, ProviderField
CONFIG_SCHEMA = ProviderConfigSchema(name={name!r}, label="Panel", fields=(ProviderField(key="space", label="Space"),))
"""

_KINDS = ["user", "project", "package", "module"]


@pytest.fixture
def home(tmp_path, monkeypatch, _isolate_hermes_home) -> Path:
    from hermes_constants import get_hermes_home

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return get_hermes_home()


@pytest.fixture
def client(monkeypatch, home):
    from starlette.testclient import TestClient

    import hermes_state
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_cli.web_server_dashboard import _invalidate_plugins_hub_cache

    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", home / "state.db")
    _invalidate_plugins_hub_cache()
    return TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})


@pytest.fixture
def install(tmp_path, monkeypatch, home):
    """``install(kind, name)`` installs a provider with settings, a sign-in, a tool and files outside the home.
    A pip ``module`` has no folder, so no manifest, settings panel or sign-in."""
    def _install(kind: str = "user", name: str = "notes", *, root: Path | None = None, manifest: bool = True) -> None:
        site = tmp_path / f"site_{name}"
        folder = {"user": (root or home) / "plugins" / name, "project": tmp_path / "work" / ".hermes" / "plugins" / name,
                  "package": site / f"{name}_pkg", "module": site}[kind]
        folder.mkdir(parents=True)
        (tmp_path / f".{name}store").mkdir(exist_ok=True)
        (tmp_path / f".{name}store" / "peer.json").write_text(name, encoding="utf-8")
        init = folder / (f"{name}_mod.py" if kind == "module" else "__init__.py")
        init.write_text(_PROVIDER.format(name=name), encoding="utf-8")
        if kind != "module":
            (folder / "config_schema.py").write_text(_PANEL.format(name=name), encoding="utf-8")
            (folder / "oauth_flow.py").write_text("def get_flow_status(): return {'state': 'idle'}\n", encoding="utf-8")
            if manifest:
                (folder / "plugin.yaml").write_text(json.dumps({"name": name, "description": f"{name} memory"}))
        if kind == "project":
            monkeypatch.chdir(tmp_path / "work")
            monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
        elif kind in ("package", "module"):
            dist = site / f"{name}-1.0.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n", encoding="utf-8")
            target = f"{name}_{'pkg' if kind == 'package' else 'mod'}"
            (dist / "entry_points.txt").write_text(f"[hermes_agent.memory_providers]\n{name} = {target}\n", encoding="utf-8")
            monkeypatch.syspath_prepend(str(site))

    before = set(sys.modules)
    yield _install
    for module in set(sys.modules) - before:
        if module.startswith(("_hermes_user_memory", "notes_", "alpha_")):
            sys.modules.pop(module, None)


def _configure(root: Path, *, selected="", enabled=()) -> None:
    (root / "config.yaml").write_text(
        json.dumps({"plugins": {"enabled": list(enabled)}, "memory": {"provider": selected}}), encoding="utf-8")


def _selected(root: Path) -> str:
    from hermes_cli.config import load_config
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(root))
    try:
        return load_config()["memory"].get("provider") or ""
    finally:
        reset_hermes_home_override(token)


def _agent_memory() -> tuple[list[str], set[str]]:
    """``(external providers, memory tools)`` of an agent started now, with the model stubbed."""
    with (patch("agent.model_metadata.get_model_context_length", return_value=204_800),
          patch("agent.process_bootstrap.OpenAI")):
        from run_agent import AIAgent

        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=False, session_id="sess-memory", platform="cli")
    manager = agent._memory_manager
    return ([p.name for p in manager.providers] if manager else [],
            {name for name in agent.valid_tool_names if name.endswith("_recall")})


def _ready_row(kind: str = "user", name: str = "notes") -> dict:
    return {"name": name, "description": f"{name} memory" if kind in ("user", "project") else "", "available": True,
            "configured": True, "status": "ready",
            "setup": {"pip_dependencies": [], "python_dependencies_declared": False, "external_dependencies": [],
                      "required_env": [], "dependencies_installed": True}}


def _row(client, name: str = "notes", query: str = "") -> dict:
    rows = client.get(f"/api/memory{query}").json()["providers"]
    hub = client.get(f"/api/dashboard/plugins/hub{query}").json()["providers"]["memory_options"]
    assert next(row for row in hub if row["name"] == name) == next(row for row in rows if row["name"] == name)
    row = next(row for row in rows if row["name"] == name)
    setup = _ready_row()["setup"]
    return {**row, "setup": {key: row["setup"][key] for key in setup}}  # a new setup key is not a change to these


def _memory_status(capsys) -> list[str]:
    from hermes_cli import memory_setup

    capsys.readouterr()
    memory_setup.memory_command(SimpleNamespace(memory_command=None))
    out = capsys.readouterr().out
    return [line for line in out.partition("  Provider:")[2].splitlines() if line.strip()]


# ── A provider that is selected, or in plugins.enabled ────────────────────────


@pytest.mark.parametrize("kind", _KINDS)
def test_a_selected_provider_that_is_not_in_plugins_enabled_works_everywhere(client, home, install, capsys, tmp_path, kind):
    """The usual setup: only ``memory.provider`` names it."""
    from hermes_cli.backup import run_backup

    install(kind)
    _configure(home, selected="notes")

    assert _row(client) == _ready_row(kind)
    assert _memory_status(capsys) == [
        "  notes", "  Plugin:    installed ✓", "  Status:    available ✓", "  Installed plugins:", "    • notes  (local) ← active"]
    assert _agent_memory() == (["notes"], {"notes_recall"})
    panel = client.get("/api/memory/providers/notes/config?surface=declared").json()["fields"]
    assert [field["key"] for field in panel] == ([] if kind == "module" else ["space"])
    assert [f["key"] for f in client.get("/api/memory/providers/notes/config").json()["fields"]] == ["space"]
    assert client.get("/api/memory/providers/notes/oauth/status").status_code == (404 if kind == "module" else 200)
    run_backup(Namespace(output=str(tmp_path / "out.zip")))
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        assert "_external/.notesstore/peer.json" in archive.namelist()


@pytest.mark.parametrize("kind", _KINDS)
def test_a_provider_in_plugins_enabled_that_is_not_selected_is_listed_and_stays_unused(client, home, install, capsys, kind):
    install(kind)
    _configure(home, enabled=["notes"])

    assert _row(client) == _ready_row(kind)
    assert _memory_status(capsys)[-1] == "    • notes  (local)"
    assert _agent_memory() == ([], set())
    assert [f["key"] for f in client.get("/api/memory/providers/notes/config").json()["fields"]] == ["space"]


def test_each_profile_keeps_the_provider_it_selected(client, home, install, monkeypatch, capsys):
    """The dashboard serves one profile while it shows another: each row answers for the profile asked about."""
    from hermes_cli import profiles
    from hermes_cli.web_server_profiles import _config_profile_scope

    beta = home / "profiles" / "beta"
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: home / "profiles")
    install("user", "notes")
    install("user", "alpha", root=beta)
    _configure(home, selected="notes")
    _configure(beta, selected="alpha")

    def _check() -> None:
        assert client.get("/api/memory").json()["active"] == "notes"
        assert client.get("/api/memory?profile=beta").json()["active"] == "alpha"
        assert _row(client, "notes") == _ready_row(name="notes")
        assert _row(client, "alpha", "?profile=beta") == _ready_row(name="alpha")

    _check()
    assert client.put("/api/memory/provider?profile=beta", json={"provider": "alpha"}).status_code == 200
    _check()
    assert (_selected(home), _selected(beta)) == ("notes", "alpha")
    assert _agent_memory() == (["notes"], {"notes_recall"})
    with _config_profile_scope("beta"):
        assert _memory_status(capsys)[-1] == "    • alpha  (local) ← active"
        assert _agent_memory() == (["alpha"], {"alpha_recall"})


# ── An installed provider nobody turned on ────────────────────────────────────


def _by_endpoint(client, monkeypatch, name):
    assert client.put("/api/memory/provider", json={"provider": name}).status_code == 200


def _by_dashboard_picker(client, monkeypatch, name):
    assert client.put("/api/dashboard/plugin-providers", json={"memory_provider": name}).status_code == 200


def _by_wizard(client, monkeypatch, name):
    from hermes_cli import memory_setup

    monkeypatch.setattr(memory_setup, "_curses_select", lambda _t, items, **kw: [item[0] for item in items].index(name))
    monkeypatch.setattr(memory_setup, "_prompt", lambda *a, **kw: "")
    memory_setup.memory_command(SimpleNamespace(memory_command="setup", provider=None))


def _by_named_setup(client, monkeypatch, name):
    from hermes_cli import memory_setup

    memory_setup.memory_command(SimpleNamespace(memory_command="setup", provider=name))


def _by_plugins_command(client, monkeypatch, name):
    from hermes_cli import curses_ui, plugins_cmd

    monkeypatch.setattr(curses_ui, "curses_radiolist", lambda *, title, items, selected: next(
        i for i, item in enumerate(items) if item.split(" ")[0] == name))
    configure = next(row[2] for row in plugins_cmd._provider_categories() if row[0] == "Memory Provider")
    assert configure() is True


_CHOOSE = [_by_endpoint, _by_dashboard_picker, _by_wizard, _by_named_setup, _by_plugins_command]


@pytest.mark.parametrize("choose", _CHOOSE)
@pytest.mark.parametrize("kind", _KINDS)
def test_an_installed_provider_is_listed_and_chosen_in_one_step(client, home, install, monkeypatch, capsys, kind, choose):
    install(kind)
    _configure(home)

    assert _row(client)["name"] == "notes"
    assert any(line.startswith("    • notes  (") for line in _memory_status(capsys))
    assert "notes" in client.get("/api/config/schema").json()["fields"]["memory.provider"]["options"]
    choose(client, monkeypatch, "notes")

    assert _selected(home) == "notes"
    assert client.get("/api/memory").json()["active"] == "notes"
    assert _agent_memory() == (["notes"], {"notes_recall"})


@pytest.mark.parametrize("surface", ["", "?surface=declared"])
def test_the_settings_of_an_installed_provider_open_and_save(client, home, install, surface):
    install()
    _configure(home)
    path = f"/api/memory/providers/notes/config{surface}"

    assert [(f["key"], f["value"]) for f in client.get(path).json()["fields"]] == [("space", "")]
    assert client.put(path, json={"values": {"space": "mine"}}).status_code == 200
    assert [(f["key"], f["value"]) for f in client.get(path).json()["fields"]] == [("space", "mine")]
    assert _selected(home) == "notes"


def test_switching_between_two_providers_and_back(client, home, install):
    install("user", "notes")
    install("package", "alpha")
    _configure(home, selected="notes")

    for name in ("alpha", "notes"):
        assert client.put("/api/memory/provider", json={"provider": name}).status_code == 200
        assert client.get("/api/memory").json()["active"] == name
        assert _agent_memory() == ([name], {f"{name}_recall"})
    assert client.put("/api/memory/provider", json={"provider": ""}).status_code == 200
    assert _agent_memory() == ([], set())


@pytest.mark.parametrize("choose", _CHOOSE)
def test_a_provider_without_a_manifest_is_listed_and_chosen(client, home, install, monkeypatch, choose):
    from hermes_cli.web_server_dashboard import _invalidate_plugins_hub_cache

    install(manifest=False)
    _configure(home)

    assert _row(client)["description"] == ""
    choose(client, monkeypatch, "notes")
    assert _selected(home) == "notes"
    _invalidate_plugins_hub_cache()
    assert _row(client) == {**_ready_row(), "description": ""}
