"""A real stdio MCP tool that keeps reporting progress outlives its idle ``timeout``, up to the 4x
cap; a silent one still times out at ``timeout``. Before, both died at the fixed ``timeout``
even while the server streamed progress (#94723)."""

from __future__ import annotations

import json

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tools.mcp.manager import discover_mcp_tools, mcp_servers_ready
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _slow(seconds: float, progress: bool) -> str:
    raw = registry.get_entry("mcp__local__slow").handler({"seconds": seconds, "progress": progress})
    return raw if isinstance(raw, str) else json.dumps(raw)


def test_progress_extends_the_idle_timeout_up_to_its_cap(hermes_home) -> None:
    hermes_home.write_config({"mcp_servers": {"local": stdio_server_config(extra={"timeout": 1})}})
    discover_mcp_tools()
    assert "local" in mcp_servers_ready()

    assert "finished after 2.5s" in _slow(2.5, progress=True)
    silent = _slow(2.5, progress=False)
    assert "timed out after 1." in silent and "idle timeout: 1.0s" in silent
    capped = _slow(6, progress=True)
    assert "timed out after 4." in capped and "absolute cap: 4.0s" in capped
