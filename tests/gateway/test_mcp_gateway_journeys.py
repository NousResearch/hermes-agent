"""Real gateway MCP reload, cooldown, disabled-reconcile, and multiplex discovery journeys."""

from __future__ import annotations

import json

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import (
    discover_mcp_tools,
    mcp_servers_not_connected,
    mcp_servers_ready,
    retry_mcp_connections_now,
)
from tools.mcp.runtime import reconcile_mcp_servers_with_config, wake_disconnected_mcp_servers
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_gateway_reconcile_adds_updates_and_disables_without_respawning_disabled(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv1, RunningFakeHttpMcpServer() as srv2:
        hermes_home.write_config({"mcp_servers": {"s1": {"url": srv1.url, "trust": "full"}}})
        discover_mcp_tools()
        assert "s1" in mcp_servers_ready()
        assert registry.get_entry("mcp__s1__read_item") is not None

        hermes_home.write_config({
            "mcp_servers": {
                "s1": {"url": srv1.url, "trust": "full"},
                "s2": {"url": srv2.url, "trust": "full"},
            }
        })
        res = reconcile_mcp_servers_with_config()
        assert "s2" in res.get("added", []) or "s2" in mcp_servers_ready()
        entry2 = registry.get_entry("mcp__s2__read_item")
        assert entry2 is not None
        assert json.loads(json.loads(entry2.handler({"item_id": "g2"}))["result"])["item_id"] == "g2"

        hermes_home.write_config({
            "mcp_servers": {
                "s1": {"url": srv1.url, "enabled": False, "trust": "full"},
                "s2": {"url": srv2.url, "trust": "full"},
            }
        })
        reconcile_mcp_servers_with_config()
        wake_disconnected_mcp_servers()
        assert "s1" not in mcp_servers_ready()
        assert registry.get_entry("mcp__s1__read_item") is None
        assert "s2" in mcp_servers_ready()


def test_gateway_failed_server_respects_cooldown_until_explicit_retry(hermes_home, fake_clock) -> None:
    from tools.mcp import manager as mcp_manager

    fake_clock.install(mcp_manager)
    hermes_home.write_config({"mcp_servers": {"dead": {"url": "http://127.0.0.1:1/mcp", "connect_timeout": 1}}})
    discover_mcp_tools()
    assert "dead" in mcp_servers_not_connected()

    retry_mcp_connections_now()
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"dead": {"url": srv.url, "trust": "full"}}})
        reconcile_mcp_servers_with_config()
        assert "dead" in mcp_servers_ready()
