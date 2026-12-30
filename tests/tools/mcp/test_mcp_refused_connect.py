"""A call to an MCP server that cannot be reached fails at once, says nothing was sent, and is never sent later.

The SDK folds a refused connection into the ``-32000 Connection closed`` it also raises for an answer lost
mid-call, so a write that never left Hermes came back as "outcome UNKNOWN". The transport's own record of the
refused connection tells them apart.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
from types import SimpleNamespace

import pytest

from agent.tool_snapshot import refresh_agent_mcp_tools
from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer, call_mcp_tool, force_park_http_server, get_server_entry, reset_mcp_state,
    stdio_server_config)
from tests.waiting import wait_until
from tools.calls import handle_function_call
from tools.mcp import models
from tools.mcp.manager import register_mcp_servers
from tools.mcp.unsent_calls import RPC_NOT_SENT, never_sent, request_reconnect
from tools.schemas import get_tool_definitions

WRITE = "mcp__shop__write_item"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _call(**args) -> dict:
    return json.loads(handle_function_call(WRITE, {"item_id": "a", **args}))


def _written(answer: dict) -> bool:
    return "written" in str(answer.get("result"))


def test_a_write_to_a_stopped_server_is_not_sent_then_or_later() -> None:
    first = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"shop": {"url": first.url, "trust": "full"}})
    first.stop()
    for _ in range(2):  # the refused call itself, then one that finds no session
        answer = _call()
        assert "not sent" in answer["error"] and "outcome_uncertain" not in answer
    second = RunningFakeHttpMcpServer(port=first.port).start()
    try:
        wait_until(lambda: _written(_call()), timeout=30.0, what="a call to work once the server is back")
        assert second.faults.call_counts["write_item"] == 1
    finally:
        second.stop()


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="kills the server process")
def test_a_call_to_a_crashed_local_server_does_not_wait_for_its_restart(monkeypatch) -> None:
    assert register_mcp_servers({"shop": stdio_server_config(extra={"trust": "full"})})
    pid = int(call_mcp_tool("mcp__shop__pid")["result"])
    server, restart = get_server_entry("shop")[1], asyncio.Event()
    run_stdio = server._run_stdio

    async def held_restart(config):
        await restart.wait()
        return await run_stdio(config)

    monkeypatch.setattr(server, "_run_stdio", held_restart)
    os.kill(pid, signal.SIGKILL)
    wait_until(server._stdio_children_dead, timeout=10.0, what="the server process to be gone")
    answer = call_mcp_tool("mcp__shop__pid")
    assert "had exited" in answer["error"] and "not sent" in answer["error"]
    models.get_runtime_store().loop.call_soon_threadsafe(restart.set)
    wait_until(lambda: str(call_mcp_tool("mcp__shop__pid").get("result")).isdigit(), timeout=30.0,
               what="a call to work once the server has restarted")


def test_a_server_that_is_back_is_not_refused_until_the_breaker_cools_down() -> None:
    first = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"shop": {"url": first.url, "trust": "full"}})
    first.stop()
    for _ in range(models._CIRCUIT_BREAKER_THRESHOLD):
        _call()
    assert "consecutive failures" in _call()["error"]
    with RunningFakeHttpMcpServer(port=first.port):
        wait_until(lambda: _written(_call()), timeout=30.0, what="the reconnect to close the breaker")


def test_an_open_chat_keeps_the_tools_of_a_server_that_is_down() -> None:
    """Dropping them would also change the tools[] the provider has cached for this chat."""
    with RunningFakeHttpMcpServer() as shop, RunningFakeHttpMcpServer() as other:
        assert register_mcp_servers({name: {"url": server.url, "trust": "full"}
                                     for name, server in (("shop", shop), ("other", other))})
        toolsets = ["mcp-shop", "mcp-other"]
        tools = get_tool_definitions(enabled_toolsets=toolsets, quiet_mode=True, skip_tool_search_assembly=True)
        agent = SimpleNamespace(tools=tools, valid_tool_names={t["function"]["name"] for t in tools},
                                enabled_toolsets=toolsets, disabled_toolsets=None)
        assert WRITE in agent.valid_tool_names
        sent = json.dumps(tools)
        force_park_http_server("shop", get_server_entry("shop")[1])
        refresh_agent_mcp_tools(agent, preserve_prefix=True)
        assert json.dumps(agent.tools[:len(tools)]) == sent


def test_a_late_refusal_leaves_the_session_another_call_rebuilt() -> None:
    with RunningFakeHttpMcpServer() as running:
        assert register_mcp_servers({"shop": {"url": running.url, "trust": "full"}})
        server = get_server_entry("shop")[1]
        rebuilt = server.session
        request_reconnect(server, object())
        assert _written(_call()) and server.session is rebuilt


def test_a_call_whose_earlier_request_got_through_is_not_unsent() -> None:
    """A tool that asks for input sends two requests: the first one may already have done something."""
    assert never_sent({1: RPC_NOT_SENT})
    assert not never_sent({1: 200, 2: RPC_NOT_SENT}) and not never_sent({})
