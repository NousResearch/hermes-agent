"""An entry-point plugin's ``module:attr`` is an identifier, never a directory to read (#170767).

On Windows, stat-ing it raises WinError 123. POSIX allows ``:`` in file names, so a directory of
that name in the CWD makes any such read observable there.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from hermes_cli import (
    plugin_oauth,
    plugins_cmd,
    plugins_cmd_catalog,
    plugins_discovery,
    web_server_dashboard,
)
from hermes_cli.plugins_cmd_listing import cmd_list, cmd_show
from hermes_cli.plugins_settings.cli import cmd_config
from hermes_cli.web_routers import dashboard_ui
import tui_gateway.server as tui_server

_TARGET = "demo_plugin:register"
_DECOY = (
    "provides_tools: [decoy_tool]\n"
    "emits: [decoy.event]\n"
    "config_schema:\n"
    "  decoy_setting: {type: string}\n"
    "oauth:\n"
    "  - id: decoy\n"
    "    authorize_url: https://example.com/auth\n"
    "    token_url: https://example.com/token\n"
    "    client_id_env: DECOY_CLIENT_ID\n"
    "    scopes: [read]\n"
    "    hosts: [api.example.com]\n"
)


class _FakeInventory(list):
    def __init__(self, rows):
        super().__init__(rows)
        self.errors = {}


def _hub(capsys):
    try:
        payload = web_server_dashboard._merged_plugins_hub(force_refresh=True)
    finally:
        web_server_dashboard._invalidate_plugins_hub_cache()
    row = next(p for p in payload["plugins"] if p["name"] == "ep-demo")
    assert row["has_dashboard_manifest"] is False
    assert row["can_remove"] is False
    assert row["can_update_git"] is False
    assert row["auth_required"] is False


def _list(capsys):
    cmd_list(SimpleNamespace(json=True, plain=False, enabled=False))
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1
    assert rows[0]["name"] == "ep-demo"
    assert rows[0]["source"] == "entrypoint"


def _show(capsys):
    cmd_show("ep-demo")
    assert "decoy.event" not in capsys.readouterr().out


def _config(capsys):
    cmd_config("ep-demo")
    assert "decoy_setting" not in capsys.readouterr().out


def _oauth(capsys):
    assert plugin_oauth._installed_client("ep-demo", "decoy") is None
    assert plugin_oauth._logout_key("ep-demo", "decoy") is None
    assert plugin_oauth._logout_owned_provider("ep-demo", "decoy") is False


def _rpc_rows(capsys):
    rows = tui_server._plugin_rows()
    assert len(rows) == 1
    assert rows[0]["source"] == "entrypoint"
    assert rows[0]["settings_schema"] == []
    assert rows[0]["catalog_default"] is False


def _rpc_settings(capsys):
    resp = tui_server._plugins_settings(1, {"key": "ep-demo", "values": {"decoy_setting": "x"}})
    assert resp["error"]["code"] == 4021


def _recall(capsys):
    row = ("ep-demo", "1.0", "demo", "entrypoint", _TARGET, "ep-demo")
    plugins_cmd._refuse_recalled_entry(row)
    manifest = plugins_discovery.PluginManifest(name="ep-demo", source="entrypoint", path=_TARGET)
    gate = plugins_discovery.gate_manifest(manifest, disabled=set(), enabled={"ep-demo"})
    assert gate.action == "load"


def _dashboard_catalog(capsys):
    result = asyncio.run(dashboard_ui.get_plugins_catalog(SimpleNamespace()))
    assert isinstance(result, dict)


_SURFACES = [_hub, _list, _show, _config, _oauth, _rpc_rows, _rpc_settings, _recall, _dashboard_catalog]


def _install_spies(monkeypatch):
    """Record directory arguments forwarded to manifest, OAuth key, catalog, and recall helpers."""
    read = []
    real_read = plugins_cmd._read_manifest
    monkeypatch.setattr(plugins_cmd, "_read_manifest", lambda d: read.append(str(d)) or real_read(d))

    key_calls = []
    real_key = plugin_oauth.plugin_key
    monkeypatch.setattr(plugin_oauth, "plugin_key", lambda d: key_calls.append(str(d)) or real_key(d))

    dir_args = []
    real_cat_ann = plugins_cmd_catalog.catalog_annotation
    monkeypatch.setattr(
        plugins_cmd_catalog,
        "catalog_annotation",
        lambda d: (dir_args.append(("catalog_annotation", d)), real_cat_ann(d))[1],
    )
    real_rem_ann = plugins_cmd_catalog.removed_annotation
    monkeypatch.setattr(
        plugins_cmd_catalog,
        "removed_annotation",
        lambda name, d, removed: (dir_args.append(("removed_annotation", d)), real_rem_ann(name, d, removed))[1],
    )
    real_removal = plugins_cmd_catalog.installed_plugin_removal
    monkeypatch.setattr(
        plugins_cmd_catalog,
        "installed_plugin_removal",
        lambda name, d: (dir_args.append(("installed_plugin_removal", d)), real_removal(name, d))[1],
    )
    real_catalog_state = plugins_cmd_catalog.installed_catalog_state

    def _spy_catalog_state(installed):
        for alias, info in installed.items():
            dir_args.append((f"installed_catalog_state:{alias}", info.get("dir")))
        return real_catalog_state(installed)

    monkeypatch.setattr(plugins_cmd_catalog, "installed_catalog_state", _spy_catalog_state)
    monkeypatch.setattr(dashboard_ui, "_require_token", lambda request: None)
    return read, key_calls, dir_args


@pytest.mark.platforms("posix")  # the decoy directory name is illegal on Windows
@pytest.mark.parametrize("surface", _SURFACES)
def test_entrypoint_identifier_is_never_read_as_a_plugin_dir(surface, monkeypatch, tmp_path, capsys):
    decoy_dir = tmp_path / _TARGET
    decoy_dir.mkdir()
    (decoy_dir / "plugin.yaml").write_text(_DECOY, encoding="utf-8")
    (decoy_dir / "dashboard").mkdir()
    (decoy_dir / "dashboard" / "manifest.json").write_text('{"name":"ep-demo"}', encoding="utf-8")
    (decoy_dir / ".git").mkdir()
    monkeypatch.chdir(tmp_path)
    row = ("ep-demo", "1.0", "demo", "entrypoint", _TARGET, "ep-demo")
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: _FakeInventory([row]))
    read, key_calls, dir_args = _install_spies(monkeypatch)

    surface(capsys)

    assert read == []
    assert key_calls == []
    assert [call for call in dir_args if call[1] == _TARGET] == []


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("surface", _SURFACES)
def test_entrypoint_identifier_does_not_raise_winerror_123(surface, monkeypatch, capsys):
    """Native Windows verification: ``demo_plugin:register`` must never hit filesystem probes (#170767)."""
    row = ("ep-demo", "1.0", "demo", "entrypoint", _TARGET, "ep-demo")
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: _FakeInventory([row]))
    _read, key_calls, dir_args = _install_spies(monkeypatch)
    web_server_dashboard._invalidate_plugins_hub_cache()

    surface(capsys)

    assert key_calls == []
    assert [call for call in dir_args if call[1] == _TARGET] == []


@pytest.mark.platforms("any")
def test_recalled_entrypoint_name_is_refused_without_dir_probe(monkeypatch):
    """Name-based recall must still refuse a recalled entry point on enable and load when dir is None (#170767)."""
    row = ("ep-killed", "1.0", "demo", "entrypoint", _TARGET, "ep-killed")
    manifest = plugins_discovery.PluginManifest(name="ep-killed", source="entrypoint", path=_TARGET)
    recalled = [plugins_cmd_catalog.RemovedEntry(name="ep-killed", reason="backdoor")]

    seen_dirs = []
    real_removal = plugins_cmd_catalog.installed_plugin_removal

    def _spy_removal(name, plugin_dir):
        seen_dirs.append(plugin_dir)
        return real_removal(name, plugin_dir)

    monkeypatch.setattr(plugins_cmd_catalog, "installed_plugin_removal", _spy_removal)
    monkeypatch.setattr(plugins_cmd_catalog, "cached_removed_entries", lambda: list(recalled))

    with pytest.raises(plugins_cmd.PluginOperationError, match="backdoor") as exc_info:
        plugins_cmd._refuse_recalled_entry(row)
    assert "project plugin" not in str(exc_info.value)

    gate = plugins_discovery.gate_manifest(manifest, disabled=set(), enabled={"ep-killed"})
    assert gate.action == "placeholder"
    assert "backdoor" in (gate.error or "")
    assert seen_dirs == [None, None]

    # Positive control: clearing the removal cache allows the same entry point to load.
    monkeypatch.setattr(plugins_cmd_catalog, "cached_removed_entries", list)
    assert plugins_discovery.gate_manifest(manifest, disabled=set(), enabled={"ep-killed"}).action == "load"
