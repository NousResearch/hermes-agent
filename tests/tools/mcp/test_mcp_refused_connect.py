"""A tool call that finds an HTTP MCP server restarting is sent once it is back, never reported as lost.

The SDK folds a refused connection into the ``-32000 Connection closed`` it also raises for an answer lost
mid-call, so a write that never left Hermes came back as "outcome UNKNOWN". The transport's own record of
the refused connection tells them apart: only then is a write-capable call sent after the reconnect.
"""

from __future__ import annotations

import json

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, call_mcp_tool, reset_mcp_state
from tools.mcp import handlers
from tools.mcp.manager import register_mcp_servers


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_write_during_a_restart_is_sent_exactly_once_after_it(monkeypatch) -> None:
    first = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"restarting": {"url": first.url, "trust": "full"}})
    first.stop()
    second = []
    wait_for_reconnect = handlers._loop._signal_reconnect_and_wait

    def _server_comes_back(*args, **kwargs):  # the call has already met the closed port
        second.append(RunningFakeHttpMcpServer(port=first.port).start())
        return wait_for_reconnect(*args, **kwargs)

    monkeypatch.setattr(handlers._loop, "_signal_reconnect_and_wait", _server_comes_back)
    try:
        payload = call_mcp_tool("mcp__restarting__write_item", {"item_id": "a"})
        assert json.loads(payload["result"]) == {"written": "a", "calls": 1}
    finally:
        for server in second:
            server.stop()


def test_write_to_a_server_that_stays_down_says_it_was_not_sent(monkeypatch) -> None:
    monkeypatch.setattr(handlers, "_REFUSED_CONNECT_WAIT_SEC", 0.5)
    server = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"gone": {"url": server.url, "trust": "full"}})
    server.stop()
    payload = call_mcp_tool("mcp__gone__write_item", {"item_id": "a"})
    assert "never sent" in payload["error"] and "outcome_uncertain" not in payload
