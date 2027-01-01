"""Rejected MCP calls pause only the tools the server rejected, against a real loopback HTTP server (#47851)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from hermes_constants import hermes_home_key
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, call_mcp_tool, reset_mcp_state
from tests.tools.mcp.fixtures.runtime import multiplex_profiles, scoped_home
from tools.mcp.manager import register_mcp_servers
from tools.mcp.models import _CIRCUIT_BREAKER_THRESHOLD, rekey_unscoped_connections

pytest.importorskip("mcp")


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _call(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return call_mcp_tool(name, args)


def _read(name: str, item_id: str) -> str:
    return json.loads(_call(name, {"item_id": item_id})["result"])["item_id"]


def test_http_rejected_tools_pause_alone_while_siblings_answer() -> None:
    """Rejections (isError) still open the breaker (#10447), but only on the tools the server rejected
    (#47851): it answered every call, so its other tools stay the model's way to recover, and a success
    there closes the breaker. Every struck tool stays paused, so two broken tools cannot unblock each
    other; one transport failure in the streak pauses the whole server again."""
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"vault": {"url": srv.url, "trust": "full"}})
        for _ in range(_CIRCUIT_BREAKER_THRESHOLD):
            assert "bad_input" in _call("mcp__vault__app_error")["error"]
        paused = _call("mcp__vault__app_error")["error"]
        assert "'app_error'" in paused and "paused" in paused and "unreachable" not in paused, paused
        assert srv.faults.call_counts["app_error"] == _CIRCUIT_BREAKER_THRESHOLD   # never sent

        assert "bad_input" in _call("mcp__vault__other_app_error")["error"]          # not struck yet: sent
        assert "paused" in _call("mcp__vault__app_error")["error"]
        assert "paused" in _call("mcp__vault__other_app_error")["error"]
        assert _read("mcp__vault__read_item", "a") == "a"                           # the healthy sibling

        assert "bad_input" in _call("mcp__vault__app_error")["error"]               # its success closed it
        srv.faults.fail_next_tool_call_with_status = 500
        assert "error" in _call("mcp__vault__read_item", {"item_id": "b"})
        assert "bad_input" in _call("mcp__vault__app_error")["error"]
        assert "unreachable" in _call("mcp__vault__read_item", {"item_id": "c"})["error"]


def test_http_retried_rejection_strikes_its_own_tool() -> None:
    """A rejection answered by the session-expired retry is recorded against its tool, like a first
    attempt's: the recovery paths pass the tool's name on, so the tool it struck is the one paused.
    The reconnect before the retry clears the count, so the retried strike opens a fresh streak."""
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"vault": {"url": srv.url, "trust": "full"}})
        srv.faults.fail_next_tool_call_with_404 = True
        assert "bad_input" in _call("mcp__vault__app_error")["error"]
        assert srv.faults.call_counts["app_error"] == 1                             # answered by the retry
        for _ in range(_CIRCUIT_BREAKER_THRESHOLD - 1):
            assert "bad_input" in _call("mcp__vault__other_app_error")["error"]
        assert "paused" in _call("mcp__vault__app_error")["error"]
        assert _read("mcp__vault__read_item", "a") == "a"


def test_rekeyed_connection_keeps_its_breaker_scoped(hermes_home) -> None:
    """A process that starts multiplexing moves its connections' state under the launch profile's key
    (``rekey_unscoped_connections``); the paused tools move with the rest of the breaker, or the
    rekeyed open state would pause every tool on the server."""
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"vault": {"url": srv.url, "trust": "full"}})
        for _ in range(_CIRCUIT_BREAKER_THRESHOLD):
            _call("mcp__vault__app_error")
        with multiplex_profiles(), scoped_home(hermes_home.path):
            rekey_unscoped_connections(hermes_home_key(hermes_home.path))
            assert "paused" in _call("mcp__vault__app_error")["error"]
            assert _read("mcp__vault__read_item", "a") == "a"
