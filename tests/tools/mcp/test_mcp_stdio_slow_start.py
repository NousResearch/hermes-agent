"""A slow-starting stdio server must still connect under protocol: auto (#180216)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tools.mcp.manager import discover_mcp_tools, mcp_servers_ready


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_slow_starting_stdio_server_connects_under_auto(hermes_home, tmp_path: Path) -> None:
    hermes_home.write_config({
        "mcp_servers": {
            "slow": stdio_server_config(
                env={"FAKE_MCP_STARTUP_DELAY": "15"},
                extra={"trust": "full", "protocol": "auto", "connect_timeout": 60},
            )
        }
    })

    discover_mcp_tools()
    assert "slow" in mcp_servers_ready()


def test_two_slow_servers_with_different_connect_timeouts_connect_together(hermes_home, tmp_path: Path) -> None:
    """The discover cap is one SDK module-global: two probes at once must not reset each other's cap (#180216)."""
    hermes_home.write_config({
        "mcp_servers": {
            "slow30": stdio_server_config(
                env={"FAKE_MCP_STARTUP_DELAY": "12"},
                extra={"trust": "full", "protocol": "auto", "connect_timeout": 30},
            ),
            "slow60": stdio_server_config(
                env={"FAKE_MCP_STARTUP_DELAY": "20"},
                extra={"trust": "full", "protocol": "auto", "connect_timeout": 60},
            ),
        }
    })

    discover_mcp_tools()
    assert {"slow30", "slow60"} <= set(mcp_servers_ready())

    from mcp.client import session as _sdk_session

    assert _sdk_session.DISCOVER_TIMEOUT_SECONDS == 10.0
