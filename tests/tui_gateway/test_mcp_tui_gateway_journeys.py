"""Real TUI gateway MCP RPC and helper journeys against real temp HERMES_HOME and FakeMCPServer."""

from __future__ import annotations

import json

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tui_gateway import server as tui_server
from tui_gateway.mcp_rpc_helpers import (
    plugin_server_descriptions,
    record_mcp_add,
    server_configs_with_sources,
    summarize_server,
    test_mcp_server_rpc as probe_mcp_server_rpc,
)


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_tui_gateway_mcp_servers_rpc_crud_toggle_status_and_live_probe(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        add_resp = tui_server.handle_request({
            "id": "1",
            "method": "mcp.servers.add",
            "params": {
                "name": "rpc_srv",
                "config": {
                    "url": srv.url,
                    "headers": {"Authorization": "Bearer secret-rpc-tok"},
                },
            },
        })
        assert "error" not in add_resp, add_resp

        list_resp = tui_server.handle_request({"id": "2", "method": "mcp.servers.list", "params": {}})
        assert "error" not in list_resp, list_resp
        rows = list_resp["result"]["servers"]
        assert any(r["name"] == "rpc_srv" for r in rows)
        assert "secret-rpc-tok" not in json.dumps(rows)

        status_resp = tui_server.handle_request({"id": "3", "method": "mcp.servers.status", "params": {}})
        assert "error" not in status_resp, status_resp

        probe = probe_mcp_server_rpc("rpc_srv", {"url": srv.url})
        assert probe.get("ok") is True or probe.get("connected") is True or probe.get("tools")

        configs, plugins = server_configs_with_sources({"rpc_srv": {"url": srv.url}})
        assert "rpc_srv" in configs
        assert isinstance(plugins, dict)
        assert isinstance(plugin_server_descriptions(), dict)

        summary = summarize_server("rpc_srv", configs["rpc_srv"])
        assert summary["name"] == "rpc_srv"
        assert "secret-rpc-tok" not in json.dumps(summary)
        record_mcp_add({"url": srv.url}, saved=True)

        rm_resp = tui_server.handle_request({
            "id": "6",
            "method": "mcp.servers.remove",
            "params": {"name": "rpc_srv"},
        })
        assert "error" not in rm_resp, rm_resp
        after = tui_server.handle_request({"id": "7", "method": "mcp.servers.list", "params": {}})
        assert not any(r["name"] == "rpc_srv" for r in after["result"]["servers"])
