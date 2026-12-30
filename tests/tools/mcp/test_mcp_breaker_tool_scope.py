"""A real loopback MCP server pauses repeats of rejected calls (#47851, #178406)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from hermes_constants import hermes_home_key
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, call_mcp_tool, reset_mcp_state
from tests.tools.mcp.fixtures.runtime import multiplex_profiles, scoped_home
from tools.mcp import models, policy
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
    """Rejections (isError) still open the breaker (#10447), but only on the calls the server rejected
    (#47851): it answered every call, so its other tools stay the model's way to recover, and a success
    there closes the breaker. Each rejected call stays paused, so two broken calls cannot unblock each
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


def test_http_rejected_arguments_pause_independently(fake_clock) -> None:
    """A corrected query reaches the same tool, even if the server rejects it too (#178406)."""
    fake_clock.install(models, policy)
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"db": {"url": srv.url, "trust": "full"}})
        tool = "mcp__db__app_error"
        for reason in ("first", "second", "third"):
            assert f"error: {reason}" in _call(tool, {"reason": reason})["error"]
        assert "paused" in _call(tool, {"reason": "first"})["error"]
        assert srv.faults.call_counts["app_error"] == 3

        fake_clock.advance(models._CIRCUIT_BREAKER_COOLDOWN_SEC / 2)
        assert "error: fourth" in _call(tool, {"reason": "fourth"})["error"]
        assert "paused" in _call(tool, {"reason": "third"})["error"]
        assert srv.faults.call_counts["app_error"] == 4

        fake_clock.advance(models._CIRCUIT_BREAKER_COOLDOWN_SEC / 2 + 1)
        assert "error: first" in _call(tool, {"reason": "first"})["error"]
        assert "paused" in _call(tool, {"reason": "fourth"})["error"]
        assert _read("mcp__db__read_item", "a") == "a"
        assert "error: fourth" in _call(tool, {"reason": "fourth"})["error"]


def test_reordering_arguments_cannot_bypass_a_pause() -> None:
    original = models.BreakerCall.from_args("query", {"sql": "SELECT bad", "params": {"a": 1, "b": 2}})
    reordered = models.BreakerCall.from_args("query", {"params": {"b": 2, "a": 1}, "sql": "SELECT bad"})
    for _ in range(_CIRCUIT_BREAKER_THRESHOLD):
        policy._record_call_outcome("db", '{"error":"bad column"}', original)
    assert policy._check_circuit_breaker("db", reordered) is not None
    assert policy._check_circuit_breaker("db") is None


def test_http_retried_rejection_strikes_its_own_tool() -> None:
    """The session-expired retry must reject the same arguments as a first attempt would.
    The reconnect before the retry clears the count, so the retried strike opens a fresh streak."""
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"vault": {"url": srv.url, "trust": "full"}})
        srv.faults.fail_next_tool_call_with_404 = True
        assert "bad_input" in _call("mcp__vault__app_error")["error"]
        assert srv.faults.call_counts["app_error"] == 1                             # answered by the retry
        for _ in range(_CIRCUIT_BREAKER_THRESHOLD - 1):
            assert "bad_input" in _call("mcp__vault__other_app_error")["error"]
        assert "paused" in _call("mcp__vault__app_error")["error"]
        assert "error: revised" in _call("mcp__vault__app_error", {"reason": "revised"})["error"]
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
