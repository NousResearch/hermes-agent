"""An entry-point plugin's ``module:attr`` is an identifier, never a directory to read (#170767).

On Windows, stat-ing it raises WinError 123. POSIX allows ``:`` in file names, so a directory of
that name in the CWD makes any such read observable there.
"""

import json
from types import SimpleNamespace

import pytest

from hermes_cli import plugin_oauth, plugins_cmd, plugins_discovery, web_server_dashboard
from hermes_cli.plugins_cmd_listing import cmd_list, cmd_show
from hermes_cli.plugins_settings.cli import cmd_config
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


_SURFACES = [_hub, _list, _show, _config, _oauth, _rpc_rows, _rpc_settings, _recall]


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
    read = []
    real_read = plugins_cmd._read_manifest
    monkeypatch.setattr(plugins_cmd, "_read_manifest", lambda d: read.append(str(d)) or real_read(d))
    key_calls = []
    real_key = plugin_oauth.plugin_key
    monkeypatch.setattr(plugin_oauth, "plugin_key", lambda d: key_calls.append(str(d)) or real_key(d))

    surface(capsys)

    assert read == []
    assert key_calls == []


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("surface", _SURFACES)
def test_entrypoint_identifier_does_not_raise_winerror_123(surface, monkeypatch, capsys):
    """Native Windows verification: ``demo_plugin:register`` must never hit filesystem probes (#170767)."""
    row = ("ep-demo", "1.0", "demo", "entrypoint", _TARGET, "ep-demo")
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: _FakeInventory([row]))
    key_calls = []
    real_key = plugin_oauth.plugin_key
    monkeypatch.setattr(plugin_oauth, "plugin_key", lambda d: key_calls.append(str(d)) or real_key(d))
    web_server_dashboard._invalidate_plugins_hub_cache()

    surface(capsys)

    assert key_calls == []
