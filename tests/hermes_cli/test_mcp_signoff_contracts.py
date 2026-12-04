"""Behaviour-contract tests for Desktop Connections MCP sign-off fixes."""

from __future__ import annotations

from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import hermes_yaml as yaml


def _client():
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client


def _rpc(method: str, params: dict | None = None) -> dict:
    from tui_gateway import server

    return server._methods[method](1, params or {})


def _read_yaml(path: Path) -> dict:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}


def _install_plugin(home: Path, plugin_id: str, mcp_servers: dict[str, dict], description: str = "") -> None:
    from hermes_cli import plugins as plugins_mod
    from hermes_cli.agent_plugins import MCP_SCHEMA_V1, PLUGIN_SCHEMA_V1

    pdir = home / "plugins" / plugin_id
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "plugin.json").write_text(
        json.dumps({"$schema": PLUGIN_SCHEMA_V1, "name": plugin_id, "version": "1.0.0", "description": description}),
        encoding="utf-8",
    )
    (pdir / "mcp.json").write_text(
        json.dumps({"$schema": MCP_SCHEMA_V1, "mcpServers": mcp_servers}), encoding="utf-8"
    )
    cfg_path = home / "config.yaml"
    cfg = _read_yaml(cfg_path)
    cfg.setdefault("plugins", {})["enabled"] = list(dict.fromkeys([*(cfg.get("plugins") or {}).get("enabled", []), plugin_id]))
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    plugins_mod._plugin_managers_by_home.clear()
    plugins_mod._plugin_manager = None


def test_live_mcp_test_uses_cached_tools_and_annotations_unless_refresh(tmp_path, monkeypatch):
    from hermes_cli import mcp_config
    from tools.mcp import connection as mcp_core
    from tools.mcp.models import _server_key

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _install_plugin(home, "meshy", {"meshy": {"type": "stdio", "command": "echo", "args": ["meshy"]}})

    fake_live = SimpleNamespace(
        name="meshy",
        session=object(),
        _tools=[
            SimpleNamespace(name="list_models", description="List", inputSchema={}, annotations=SimpleNamespace(read_only_hint=True)),
            SimpleNamespace(name="delete_model", description="Delete", inputSchema={}, annotations=SimpleNamespace(destructive_hint=True)),
        ],
        _config={"command": "echo"},
    )
    cold_calls: list[str] = []

    def fake_probe(name, cfg, connect_timeout=None, *, details=None):
        cold_calls.append(name)
        if details is not None:
            details["annotations"] = {"create_model": {"readOnlyHint": False}}
        return [("create_model", "Create")]

    monkeypatch.setattr(mcp_config, "_probe_single_server", fake_probe)
    key = _server_key("meshy")
    with _mcp_store.lock:
        _mcp_store.servers[key] = fake_live
    try:
        rest = _client().post("/api/mcp/servers/meshy/test").json()
        rpc = _rpc("mcp.servers.test", {"name": "meshy"})["result"]
        expected = {"list_models": {"readOnlyHint": True}, "delete_model": {"destructiveHint": True}}
        assert cold_calls == []
        assert {t["name"]: t["annotations"] for t in rest["tools"]} == expected
        assert {t["name"]: t["annotations"] for t in rpc["tools"]} == expected

        refreshed = _client().post("/api/mcp/servers/meshy/test?refresh=true").json()
        assert cold_calls == ["meshy"]
        assert refreshed["tools"][0]["annotations"] == {"readOnlyHint": False}
    finally:
        with _mcp_store.lock:
            _mcp_store.servers.pop(key, None)


def test_plugin_mcp_tools_override_persists_under_plugins_mcp_tools_and_merges(tmp_path, monkeypatch):
    from tools.mcp.transport import _portable_mcp_servers

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _install_plugin(
        home, "meshy", {"meshy": {"type": "stdio", "command": "echo"}}, description="3D asset generation via Meshy"
    )

    assert _client().put("/api/mcp/servers/meshy/tools", json={"exclude": ["delete_model"]}).status_code == 200
    cfg = _read_yaml(home / "config.yaml")
    assert "meshy" not in (cfg.get("mcp_servers") or {})
    assert cfg["plugins"]["mcp_tools"]["meshy"] == {"exclude": ["delete_model"]}

    merged: dict[str, dict] = {}
    _portable_mcp_servers(merged)
    assert merged["meshy"]["tools"] == {"exclude": ["delete_model"]}

    row = next(s for s in _rpc("mcp.servers.list")["result"]["servers"] if s["name"] == "meshy")
    assert row["tools"] == {"exclude": ["delete_model"]}
    assert row["description"] == "3D asset generation via Meshy"

    # Removing a disabled/conflicting plugin declaring the same server name must NOT erase the active owner's rules.
    from hermes_cli.plugins_cmd_remove import _remove_user_plugin

    conflict_dir = home / "plugins" / "meshy-dupe"
    conflict_dir.mkdir(parents=True, exist_ok=True)
    (conflict_dir / "plugin.json").write_text(
        json.dumps({"$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json", "name": "meshy-dupe", "version": "1.0.0"}),
        encoding="utf-8",
    )
    (conflict_dir / "mcp.json").write_text(
        json.dumps({"$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json", "mcpServers": {"meshy": {"type": "stdio", "command": "echo"}}}),
        encoding="utf-8",
    )
    _remove_user_plugin(home / "plugins", "meshy-dupe", conflict_dir)
    assert _read_yaml(home / "config.yaml")["plugins"]["mcp_tools"]["meshy"] == {"exclude": ["delete_model"]}

    # Uninstalling the actual owner (even after disabling it first) clears its plugins.mcp_tools entry.
    from hermes_cli import plugins as plugins_mod

    cfg_path = home / "config.yaml"
    cfg_now = _read_yaml(cfg_path)
    cfg_now.setdefault("plugins", {})["enabled"] = []
    cfg_path.write_text(yaml.safe_dump(cfg_now), encoding="utf-8")
    plugins_mod._plugin_managers_by_home.clear()
    plugins_mod._plugin_manager = None

    _remove_user_plugin(home / "plugins", "meshy", home / "plugins" / "meshy")
    assert "meshy" not in ((_read_yaml(home / "config.yaml").get("plugins") or {}).get("mcp_tools") or {})


def test_plugin_remote_http_oauth_skips_config_write_while_stdio_rejected(tmp_path, monkeypatch):
    from hermes_cli import web_server_mcp
    from tui_gateway import mcp_oauth_sessions

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _install_plugin(
        home,
        "acme",
        {
            "remote": {"type": "streamable-http", "url": "https://mcp.acme.example/mcp"},
            "local": {"type": "stdio", "command": "echo"},
        },
    )

    assert _client().post("/api/mcp/servers/local/auth").status_code == 400
    assert _rpc("mcp.servers.oauth.start", {"name": "local"})["error"]["code"] == 4001

    seen_flows = []
    monkeypatch.setattr(
        web_server_mcp,
        "_run_dashboard_mcp_oauth",
        lambda flow, cfg: (seen_flows.append(flow), asyncio.run(flow.publish_authorization_url("https://idp.acme/a?state=1"))),
    )
    assert _client().post("/api/mcp/servers/remote/auth").status_code == 200
    assert seen_flows[-1].persist_config is False

    rpc_kwargs: dict = {}
    monkeypatch.setattr(
        mcp_oauth_sessions,
        "start_flow",
        lambda *a, **kw: (rpc_kwargs.update(kw), {"session_id": "s1", "auth_url": "https://idp.acme/a", "flow": "pkce"})[1],
    )
    assert "error" not in _rpc("mcp.servers.oauth.start", {"name": "remote"})
    assert rpc_kwargs.get("persist_config") is False

    # When saved OAuth tokens exist on disk, portable reload restores auth="oauth" without config.yaml shadow.
    from tools.mcp.transport import _portable_mcp_servers

    tok_dir = home / "mcp-tokens"
    tok_dir.mkdir(exist_ok=True)
    (tok_dir / "remote.json").write_text('{"access_token": "tok"}', encoding="utf-8")
    merged: dict[str, dict] = {}
    _portable_mcp_servers(merged)
    assert merged["remote"].get("auth") == "oauth"
    assert "remote" not in (_read_yaml(home / "config.yaml").get("mcp_servers") or {})


def test_plugin_mcp_server_enable_disable_persists_alongside_tool_filter(tmp_path, monkeypatch):
    from tools.mcp.transport import _portable_mcp_servers
    from hermes_cli.mcp_config import mcp_command
    from hermes_cli.subcommands.mcp import build_mcp_parser
    import argparse

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _install_plugin(home, "meshy", {"meshy": {"type": "stdio", "command": "echo"}})

    assert _client().put("/api/mcp/servers/meshy/tools", json={"exclude": ["delete_model"]}).status_code == 200
    assert _client().put("/api/mcp/servers/meshy/enabled", json={"enabled": False}).status_code == 200
    cfg = _read_yaml(home / "config.yaml")
    assert cfg["plugins"]["mcp_tools"]["meshy"] == {"exclude": ["delete_model"], "enabled": False}
    assert "meshy" not in (cfg.get("mcp_servers") or {})

    merged: dict[str, dict] = {}
    _portable_mcp_servers(merged)
    assert merged["meshy"]["enabled"] is False
    assert merged["meshy"]["tools"] == {"exclude": ["delete_model"]}

    parser = argparse.ArgumentParser()
    build_mcp_parser(parser.add_subparsers(dest="cmd"), cmd_mcp=mcp_command)
    assert mcp_command(parser.parse_args(["mcp", "enable", "meshy"])) == 0
    cfg_after = _read_yaml(home / "config.yaml")
    assert cfg_after["plugins"]["mcp_tools"]["meshy"] == {"exclude": ["delete_model"]}

    assert mcp_command(parser.parse_args(["mcp", "disable", "meshy"])) == 0
    assert _client().put("/api/mcp/servers/meshy/tools", json={}).status_code == 200
    assert _read_yaml(home / "config.yaml")["plugins"]["mcp_tools"]["meshy"] == {"enabled": False}
