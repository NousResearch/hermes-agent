"""Behaviour-contract tests for Desktop Connections MCP sign-off fixes.

Covers:
1. Live connected MCP tools + ToolAnnotations returned immediately on /test and mcp.servers.test
   (cold probe only when offline or refresh=true).
2. Per-plugin MCP tool filter overrides stored under plugins.entries.<plugin>.mcp_tools.<server>
   without writing into config.yaml mcp_servers, merged by _portable_mcp_servers, and returned by list.
3. Remote HTTP plugin MCP OAuth allowed (saving tokens only, never shadowing config.yaml),
   while stdio plugin MCP OAuth is rejected with 400/4001.
4. Plugin manifest description surfaced on mcp.servers.list and GET /api/mcp/servers.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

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
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _install_portable_plugin(
    hermes_home: Path,
    *,
    plugin_id: str = "meshy",
    description: str = "Generate 3D models via Meshy",
    mcp_servers: dict[str, dict],
) -> None:
    """Create a real Agent Plugins v1 portable directory plugin in the isolated temp HERMES_HOME."""
    import json
    from hermes_cli.agent_plugins import MCP_SCHEMA_V1, PLUGIN_SCHEMA_V1

    plugin_dir = hermes_home / "plugins" / plugin_id
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "plugin.json").write_text(
        json.dumps(
            {
                "$schema": PLUGIN_SCHEMA_V1,
                "name": plugin_id,
                "version": "1.0.0",
                "description": description,
            }
        ),
        encoding="utf-8",
    )
    (plugin_dir / "mcp.json").write_text(
        json.dumps({"$schema": MCP_SCHEMA_V1, "mcpServers": mcp_servers}),
        encoding="utf-8",
    )
    # Enable the user plugin in the isolated profile's config.yaml.
    cfg_path = hermes_home / "config.yaml"
    cfg = _read_yaml(cfg_path)
    enabled = list((cfg.get("plugins") or {}).get("enabled") or [])
    if plugin_id not in enabled:
        enabled.append(plugin_id)
    cfg.setdefault("plugins", {})["enabled"] = enabled
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Reset per-home cached plugin manager so discover_plugins() reads the temp fixture fresh.
    from hermes_cli import plugins as plugins_mod

    plugins_mod._plugin_managers_by_home.clear()
    plugins_mod._plugin_manager = None


def test_live_mcp_test_returns_cached_tools_with_annotations_without_cold_probe(tmp_path, monkeypatch):
    """When a server is live in the active profile, REST /test and RPC mcp.servers.test return
    cached server._tools + annotations without cold-spawning, unless refresh=true is passed."""
    from tools.mcp import client as mcp_core
    from tools.mcp.scope import _server_key
    from hermes_cli import mcp_config

    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _install_portable_plugin(
        home,
        plugin_id="meshy",
        mcp_servers={"meshy": {"type": "stdio", "command": "echo", "args": ["meshy"]}},
    )
    server_name = "meshy"

    fake_tools = [
        SimpleNamespace(
            name="list_models",
            description="List generated 3D models",
            inputSchema={"type": "object", "properties": {}},
            annotations=SimpleNamespace(read_only_hint=True, destructive_hint=False),
        ),
        SimpleNamespace(
            name="delete_model",
            description="Permanently delete a model",
            inputSchema={"type": "object", "properties": {}},
            annotations=SimpleNamespace(read_only_hint=False, destructive_hint=True),
        ),
    ]
    fake_live = SimpleNamespace(
        name=server_name,
        session=object(),
        _tools=fake_tools,
        _config={"command": "echo", "args": ["meshy"]},
    )

    key = _server_key(server_name)
    cold_calls: list[str] = []

    def fake_cold_probe(name, cfg, connect_timeout=None, *, details=None):
        cold_calls.append(name)
        if details is not None:
            details["annotations"] = {"create_model": {"readOnlyHint": False, "destructiveHint": False}}
            details["schema_chars"] = {"create_model": 120}
        return [("create_model", "Create a new 3D model")]

    monkeypatch.setattr(mcp_config, "_probe_single_server", fake_cold_probe)

    with mcp_core._lock:
        mcp_core._servers[key] = fake_live
    try:
        # Default (refresh=false): uses live server._tools, zero cold probes
        rest_resp = _client().post(f"/api/mcp/servers/{server_name}/test")
        assert rest_resp.status_code == 200
        rest_body = rest_resp.json()
        assert rest_body["ok"] is True
        assert cold_calls == []
        by_name = {t["name"]: t for t in rest_body["tools"]}
        assert by_name["list_models"]["annotations"]["readOnlyHint"] is True
        assert by_name["delete_model"]["annotations"]["destructiveHint"] is True

        rpc_resp = _rpc("mcp.servers.test", {"name": server_name})
        assert "error" not in rpc_resp, rpc_resp.get("error")
        rpc_by_name = {t["name"]: t for t in rpc_resp["result"]["tools"]}
        assert rpc_by_name["list_models"]["annotations"]["readOnlyHint"] is True
        assert rpc_by_name["delete_model"]["annotations"]["destructiveHint"] is True
        assert cold_calls == []

        # Explicit refresh=true: runs cold probe and propagates annotations
        refresh_resp = _client().post(f"/api/mcp/servers/{server_name}/test?refresh=true")
        assert refresh_resp.status_code == 200
        assert cold_calls == [server_name]
        assert refresh_resp.json()["tools"][0]["name"] == "create_model"
        assert refresh_resp.json()["tools"][0]["annotations"]["readOnlyHint"] is False

        rpc_refresh = _rpc("mcp.servers.test", {"name": server_name, "refresh": True})
        assert "error" not in rpc_refresh, rpc_refresh.get("error")
        assert len(cold_calls) == 2
        assert rpc_refresh["result"]["tools"][0]["name"] == "create_model"
    finally:
        with mcp_core._lock:
            mcp_core._servers.pop(key, None)


def test_plugin_mcp_tools_override_persists_under_plugins_entries_and_merges(tmp_path, monkeypatch):
    """Saving a tool filter for a plugin MCP stores under plugins.entries.<plugin>.mcp_tools.<server>,
    never pollutes config.yaml mcp_servers, merges into _portable_mcp_servers, and surfaces on list."""
    from tools.mcp.config import _portable_mcp_servers

    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _install_portable_plugin(
        home,
        plugin_id="meshy",
        description="3D asset generation via Meshy",
        mcp_servers={"meshy": {"type": "stdio", "command": "echo", "args": ["meshy"]}},
    )
    server_name = "meshy"

    # Save via RPC
    rpc_resp = _rpc("mcp.servers.set_tools", {"name": server_name, "exclude": ["delete_model"]})
    assert "error" not in rpc_resp, rpc_resp.get("error")
    assert rpc_resp["result"]["ok"] is True
    assert rpc_resp["result"]["tools"] == {"exclude": ["delete_model"]}

    # Persisted under plugins.entries.meshy.mcp_tools, NOT under mcp_servers
    cfg = _read_yaml(home / "config.yaml")
    assert server_name not in (cfg.get("mcp_servers") or {})
    assert cfg["plugins"]["entries"]["meshy"]["mcp_tools"][server_name] == {"exclude": ["delete_model"]}

    # Runtime merge applies the filter to the portable server config
    merged: dict[str, dict] = {}
    _portable_mcp_servers(merged)
    assert merged[server_name]["tools"] == {"exclude": ["delete_model"]}

    # Both RPC list and REST list expose tools filter + plugin description
    rpc_list = _rpc("mcp.servers.list")["result"]["servers"]
    row = next(s for s in rpc_list if s["name"] == server_name)
    assert row["tools"] == {"exclude": ["delete_model"]}
    assert row["description"] == "3D asset generation via Meshy"

    rest_list = _client().get("/api/mcp/servers").json()["servers"]
    rest_row = next(s for s in rest_list if s["name"] == server_name)
    assert rest_row["tools"] == {"exclude": ["delete_model"]}
    assert rest_row["description"] == "3D asset generation via Meshy"

    # Clearing via REST removes the override cleanly
    clear_resp = _client().put(f"/api/mcp/servers/{server_name}/tools", json={"exclude": []})
    assert clear_resp.status_code == 200
    cfg_after = _read_yaml(home / "config.yaml")
    assert server_name not in ((cfg_after.get("plugins") or {}).get("entries", {}).get("meshy", {}).get("mcp_tools") or {})


def test_plugin_remote_http_oauth_allowed_without_config_shadow_while_stdio_rejected(tmp_path, monkeypatch):
    """Remote HTTP plugin MCP servers can start OAuth (with persist_config=False so config.yaml is
    never written), while stdio plugin MCP servers are rejected with 400 / 4001."""
    from hermes_cli import web_server_mcp
    from tui_gateway import mcp_oauth_sessions

    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _install_portable_plugin(
        home,
        plugin_id="acme",
        mcp_servers={
            "remote": {"type": "streamable-http", "url": "https://mcp.acme.example/mcp"},
            "local": {"type": "stdio", "command": "echo", "args": ["acme"]},
        },
    )

    # Stdio plugin server rejected on both REST and RPC
    stdio_rest = _client().post("/api/mcp/servers/local/auth")
    assert stdio_rest.status_code == 400
    stdio_rpc = _rpc("mcp.servers.oauth.start", {"name": "local"})
    assert stdio_rpc["error"]["code"] == 4001

    # Remote HTTP plugin server allowed on REST with persist_config=False
    seen_flows = []

    def fake_rest_worker(flow, cfg):
        seen_flows.append(flow)
        asyncio.run(flow.publish_authorization_url("https://idp.acme.example/authorize?state=s1"))

    monkeypatch.setattr(web_server_mcp, "_run_dashboard_mcp_oauth", fake_rest_worker)
    rest_auth = _client().post("/api/mcp/servers/remote/auth")
    assert rest_auth.status_code == 200
    assert rest_auth.json()["authorization_url"] == "https://idp.acme.example/authorize?state=s1"
    assert seen_flows[-1].persist_config is False

    # Remote HTTP plugin server allowed on RPC with persist_config=False
    rpc_kwargs: dict = {}

    def fake_start_flow(hermes_home, server_name, cfg, **kwargs):
        rpc_kwargs.update(kwargs)
        return {"session_id": "sess-1", "auth_url": "https://idp.acme.example/auth", "flow": "pkce"}

    monkeypatch.setattr(mcp_oauth_sessions, "start_flow", fake_start_flow)
    rpc_auth = _rpc("mcp.servers.oauth.start", {"name": "remote"})
    assert "error" not in rpc_auth, rpc_auth.get("error")
    assert rpc_auth["result"]["auth_url"] == "https://idp.acme.example/auth"
    assert rpc_kwargs.get("persist_config") is False
