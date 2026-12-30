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
    RunningFakeHttpMcpServer, call_mcp_tool, connect_shared_http_server, force_park_http_server, get_server_entry,
    multiplex_profiles, reset_mcp_state, scoped_home, stdio_server_config)
from tests.waiting import wait_until
from tools.calls import handle_function_call
from tools.mcp import models
from tools.mcp.manager import register_mcp_servers, try_revive_parked_tool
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
    server = get_server_entry("shop")[1]
    attempts = server._connect_failure_seq
    for _ in range(6):  # refused calls look for the server now and then, not once each
        assert "consecutive failures" in _call()["error"]
    assert server._connect_failure_seq <= attempts + 2
    with RunningFakeHttpMcpServer(port=first.port):
        wait_until(lambda: _written(_call()), timeout=30.0, what="the reconnect to close the breaker")


def _chat(*toolsets: str) -> SimpleNamespace:
    tools = get_tool_definitions(enabled_toolsets=list(toolsets), quiet_mode=True, skip_tool_search_assembly=True)
    return SimpleNamespace(tools=tools, valid_tool_names={t["function"]["name"] for t in tools},
                           enabled_toolsets=list(toolsets), disabled_toolsets=None)


def test_an_open_chat_keeps_the_tools_of_a_server_that_is_down() -> None:
    """Dropping them would also change the tools[] the provider has cached for this chat."""
    with RunningFakeHttpMcpServer() as shop, RunningFakeHttpMcpServer() as other:
        assert register_mcp_servers({name: {"url": server.url, "trust": "full"}
                                     for name, server in (("shop", shop), ("other", other))})
        agent = _chat("mcp-shop", "mcp-other")
        assert WRITE in agent.valid_tool_names
        sent = agent.tools
        force_park_http_server("shop", get_server_entry("shop")[1])
        refresh_agent_mcp_tools(agent, preserve_prefix=True)
        assert json.dumps(agent.tools[:len(sent)]) == json.dumps(sent)  # Tool Search adds its bridge at the end


def test_a_chat_keeps_a_shared_servers_tools_when_the_other_profile_woke_it(tmp_path) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as shared, RunningFakeHttpMcpServer() as other:
        config = f"mcp_servers:\n  shared: {{url: '{shared.url}', trust: full}}\n"
        owner, adopter, _scope, _key, server = connect_shared_http_server(
            tmp_path, config, config + f"  other: {{url: '{other.url}', trust: full}}\n", prefix="keep")
        with scoped_home(adopter):
            agent = _chat("mcp-shared", "mcp-other")
        assert "mcp__shared__read_item" in agent.valid_tool_names
        force_park_http_server("shared", server, owner_home=owner)
        with scoped_home(owner):
            assert try_revive_parked_tool("mcp__shared__read_item") is None
        with scoped_home(adopter):
            refresh_agent_mcp_tools(agent, preserve_prefix=True)
        assert "mcp__shared__read_item" in agent.valid_tool_names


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


def test_calls_during_a_short_outage_do_not_park_the_server() -> None:
    """Parked, the server is tried again only minutes later, and chats opened until then have none of its tools."""
    first = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"shop": {"url": first.url, "trust": "full"}})
    server = get_server_entry("shop")[1]
    first.stop()
    for _ in range(models._MAX_RECONNECT_RETRIES + 3):
        failures = server._connect_failure_seq
        assert "not sent" in _call()["error"]
        wait_until(lambda: server._connect_failure_seq > failures, timeout=10.0, what="the attempt this call asked for")
        models._reset_server_error("shop")  # past the breaker, which would space the attempts out
    assert not server._was_parked
    assert WRITE in _chat("mcp-shop").valid_tool_names
    with RunningFakeHttpMcpServer(port=first.port):
        wait_until(lambda: server.session is not None, timeout=30.0, what="the reconnect nobody asked for")


def test_a_server_that_stays_down_is_still_parked() -> None:
    first = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"shop": {"url": first.url, "trust": "full"}})
    server = get_server_entry("shop")[1]
    first.stop()
    _call()
    server._reconnect_retries = models._MAX_RECONNECT_RETRIES
    wait_until(lambda: server._was_parked, timeout=10.0, what="the next scheduled attempt to park it")
