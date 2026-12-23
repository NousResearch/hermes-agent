"""A tool lookup that misses names the session's configured MCP servers that are down (#156262)."""

from __future__ import annotations

import json

import pytest

import model_tools
from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tools.mcp.manager import discover_mcp_tools


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _lookup(tool: str, args: dict, toolsets: list[str]) -> dict:
    return json.loads(model_tools.handle_function_call(tool, args, task_id="t", enabled_toolsets=toolsets))


def test_missed_lookup_names_down_servers_in_the_sessions_toolsets(hermes_home) -> None:
    hermes_home.write_config({"mcp_servers": {
        "live": stdio_server_config(extra={"trust": "full"}),
        "tickets": {"command": "/nonexistent/tickets-mcp"},
        "payroll": {"command": "/nonexistent/payroll-mcp"},
    }})
    discover_mcp_tools()
    toolsets = ["live", "tickets"]

    for tool, args in (("tool_search", {"queries": ["zzyzx reimbursement"]}),
                       ("tool_describe", {"names": ["mcp__tickets__create"]})):
        rows = _lookup(tool, args, toolsets)["unavailable_mcp_servers"]["servers"]
        assert [row["name"] for row in rows] == ["tickets"], tool  # payroll is outside this session
        assert "/nonexistent/tickets-mcp" in rows[0]["reason"]

    found = _lookup("tool_describe", {"names": ["mcp__live__echo"]}, toolsets)
    assert found["tools"] and "unavailable_mcp_servers" not in found
