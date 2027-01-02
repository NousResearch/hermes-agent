"""A server that does not answer holds neither a chat's first message nor a tool call, and never moves tools[]."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest

from agent.agent_init import _load_tools
from agent.tool_snapshot import refresh_agent_mcp_tools, restore_agent_tool_prefix, tool_pin_version
from cron.scheduler import _init_cron_mcp_tools
from hermes_cli import mcp_startup
from hermes_constants import get_hermes_home, hermes_home_key
from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer, call_mcp_tool, connect_shared_http_server, get_server_entry, multiplex_profiles, reset_mcp_state,
    scoped_home,
)
from tests.waiting import wait_until
from tools.calls import handle_function_call
from tools.mcp.errors import _make_mcp_body_cap_transport
from tools.mcp.handlers import _register_server_tools, _remove_server_scope
from tools.mcp.manager import discover_mcp_tools, has_saved_tools_only, offer_saved_tools
from tools.mcp.models import _mcp_registry_scope, _resolve_server_key
from tools.mcp.runtime import reconcile_mcp_servers_with_config, shutdown_mcp_servers
from tools.mcp.schema import _cache_path
from tools.mcp.unsent_calls import limit_call_connect
from tools.registry import registry

WRITE, READ, RETIRED = "mcp__shop__write_item", "mcp__shop__read_item", "mcp__shop__retired_item"


@pytest.fixture(autouse=True)
def _clean_mcp(monkeypatch):
    monkeypatch.setattr(mcp_startup, "_ANSWER_LIMIT_S", 0.5)
    monkeypatch.setattr(mcp_startup, "_resolve_discovery_timeout", lambda *_a, **_k: 0.5)
    with reset_mcp_state():
        yield
        mcp_startup.stop_boot_mcp_discovery(hermes_home_key())


def _configure(port: int, **extra) -> None:
    config = {"mcp_servers": {"shop": {"url": f"http://127.0.0.1:{port}/mcp", "trust": "full", **extra}}}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config), encoding="utf-8")


@contextmanager
def _silent(port: int = 0):
    """A port that takes connections and never answers."""
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen(50)
        yield listener.getsockname()[1]


def _saved_by_a_first_run() -> int:
    with RunningFakeHttpMcpServer() as server, reset_mcp_state():
        _configure(server.port)
        assert WRITE in discover_mcp_tools()
        return server.port


def _wait_until_back() -> None:
    wait_until(lambda: "written" in str(call_mcp_tool(WRITE, {"item_id": "a"}).get("result")), timeout=40.0,
               what="a call to work once the server is back")


def _new_chat() -> SimpleNamespace:
    """An agent built while a gateway's first discovery is still running."""
    mcp_startup.queue_boot_mcp_discovery({hermes_home_key(): mcp_startup.BootDiscovery(
        mcp_startup._discover_mcp_tools_without_interactive_oauth)})
    agent = SimpleNamespace(quiet_mode=True, _emit_status=lambda _text: None)
    _load_tools(agent, ["mcp-shop"], None)
    agent.enabled_toolsets = ["mcp-shop"]
    return agent


def test_saved_tools_are_there_at_once_and_stay_byte_for_byte(monkeypatch) -> None:
    port = _saved_by_a_first_run()
    monkeypatch.setattr(mcp_startup, "_ANSWER_LIMIT_S", 60.0)
    with _silent(port):
        began = time.monotonic()
        agent = _new_chat()
        assert time.monotonic() - began < 20.0, "the chat waited for a server whose tools are known"
        sent = json.dumps(agent.tools)
        assert WRITE in sent
        assert "not sent" in call_mcp_tool(WRITE, {"item_id": "a"})["error"]
    with RunningFakeHttpMcpServer(port=port) as server:
        _wait_until_back()
        assert server.faults.call_counts["write_item"] == 1
        refresh_agent_mcp_tools(agent, preserve_prefix=True)
        assert json.dumps(agent.tools) == sent


def test_a_list_that_changed_meanwhile_reaches_new_chats_only() -> None:
    port = _saved_by_a_first_run()
    path = _cache_path()
    listed = json.loads(path.read_text(encoding="utf-8"))
    saved = json.loads(json.dumps(listed))
    for tool in saved["shop"]["tools"]:
        if tool["name"] == "read_item":
            tool["name"] = "retired_item"
    path.write_text(json.dumps(saved), encoding="utf-8")
    with _silent(port):
        agent = _new_chat()
    sent = json.dumps(agent.tools)
    assert RETIRED in sent and READ not in sent
    with RunningFakeHttpMcpServer(port=port):
        _wait_until_back()
        refresh_agent_mcp_tools(agent, preserve_prefix=True)
        assert json.dumps(agent.tools) == sent
        assert "no longer offers" in json.loads(handle_function_call(RETIRED, {"item_id": "a"}))["error"]
        assert [t["name"] for t in json.loads(path.read_text(encoding="utf-8"))["shop"]["tools"]] == [
            t["name"] for t in listed["shop"]["tools"]]
        fresh = json.dumps(_new_chat().tools)
        assert READ in fresh and RETIRED not in fresh
        refresh_agent_mcp_tools(agent)  # what /reload mcp does
        assert json.dumps(agent.tools) == fresh


def test_a_server_that_dropped_its_last_tool_is_not_offered_again() -> None:
    port = _saved_by_a_first_run()
    _configure(port, tools={"resources": False, "prompts": False})
    with RunningFakeHttpMcpServer(port=port), reset_mcp_state():
        assert WRITE in discover_mcp_tools()
        _key, server = get_server_entry("shop")
        server._tools = []
        _register_server_tools("shop", server, server._config)
    with _silent(port):
        assert offer_saved_tools() == [] and not registry.get_tool_names_for_toolset("mcp-shop")


def test_a_profile_sharing_a_connection_has_a_saved_list_of_its_own(tmp_path) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as server:
        cfg = f"mcp_servers:\n  shared:\n    url: {server.url}\n    trust: full\n"
        _owner, adopter, *_ = connect_shared_http_server(tmp_path, cfg, cfg, prefix="saved")
        with scoped_home(adopter):
            assert "shared" in json.loads(_cache_path().read_text(encoding="utf-8"))
            _remove_server_scope(_resolve_server_key("shared", _mcp_registry_scope()), _mcp_registry_scope())  # as after a start
            assert offer_saved_tools() == [] and has_saved_tools_only("shared")
            discover_mcp_tools()  # adopts the other profile's connection again
            assert not has_saved_tools_only("shared")
            assert "written" in str(call_mcp_tool("mcp__shared__write_item", {"item_id": "a"}).get("result"))


def test_a_scheduled_job_starts_on_the_saved_tools(monkeypatch) -> None:
    port = _saved_by_a_first_run()
    monkeypatch.setattr(mcp_startup, "_ANSWER_LIMIT_S", 60.0)
    with _silent(port):
        began = time.monotonic()
        _init_cron_mcp_tools("job")
        assert time.monotonic() - began < 20.0, "the job waited for a server whose tools are known"
        assert WRITE in registry.get_tool_names_for_toolset("mcp-shop")
        (get_hermes_home() / "config.yaml").write_text("{}", encoding="utf-8")


def test_only_a_run_without_a_later_turn_lets_its_call_wait(monkeypatch) -> None:
    monkeypatch.setattr(mcp_startup, "_resolve_discovery_timeout", lambda *_a, single_query=False: 15.0 if single_query else 1.5)
    monkeypatch.setitem(mcp_startup._discovery_began, hermes_home_key(), time.monotonic() - 5.0)
    monkeypatch.setattr("gateway.session_finite.is_finite_turn", lambda: False)
    assert mcp_startup.first_connection_wait() == 1.0
    monkeypatch.setattr("gateway.session_finite.is_finite_turn", lambda: True)
    assert 5.0 < mcp_startup.first_connection_wait() <= 10.0
    monkeypatch.setattr("approval.context._is_cron_approval_context", lambda: True)
    assert mcp_startup.first_connection_wait() == float("inf")


def test_a_chat_started_without_a_new_server_gets_its_tools_on_reload_only() -> None:
    with _silent() as port:
        _configure(port)
        agent = _new_chat()
        assert agent.tools == [] and "shop" in agent._mcp_left_out_notice
        mcp_startup.stop_boot_mcp_discovery(hermes_home_key())
    with RunningFakeHttpMcpServer(port=port), reset_mcp_state():
        assert WRITE in discover_mcp_tools()
        refresh_agent_mcp_tools(agent, preserve_prefix=True)
        assert agent.tools == []
        resumed = SimpleNamespace(quiet_mode=True, _emit_status=lambda _text: None, enabled_toolsets=["mcp-shop"])
        _load_tools(resumed, ["mcp-shop"], None)
        restore_agent_tool_prefix(resumed, {"version": tool_pin_version(), "tools": [], "mcp_left_out": ["shop"]})
        assert resumed.tools == []
        refresh_agent_mcp_tools(agent)
        assert WRITE in json.dumps(agent.tools)


def test_saved_tools_go_with_their_server_and_when_it_answers() -> None:
    port = _saved_by_a_first_run()
    discover_mcp_tools()  # refused: its saved tools stand in
    assert WRITE in registry.get_tool_names_for_toolset("mcp-shop")
    with RunningFakeHttpMcpServer(port=port):
        _wait_until_back()
        _configure(port, tools={"exclude": ["write_item"]})
        reconcile_mcp_servers_with_config()
        names = registry.get_tool_names_for_toolset("mcp-shop")
        assert WRITE not in names and "mcp__shop__read_item" in names
    shutdown_mcp_servers()
    discover_mcp_tools()
    assert registry.get_tool_names_for_toolset("mcp-shop")
    (get_hermes_home() / "config.yaml").write_text("{}", encoding="utf-8")
    shutdown_mcp_servers()  # what /reload mcp does first
    discover_mcp_tools()
    assert not registry.get_tool_names_for_toolset("mcp-shop")


@pytest.mark.parametrize("change", [{"enabled": False}, {"tools": {"exclude": ["write_item"]}},
                                    {"tools": {"resources": False, "prompts": False}}])
def test_saved_tools_bring_back_nothing_the_user_turned_off(change) -> None:
    port = _saved_by_a_first_run()
    _configure(port, **change)
    with _silent(port):
        _new_chat()
        names = registry.get_tool_names_for_toolset("mcp-shop")
    off = ("list_resources", "read_resource", "list_prompts", "get_prompt") if "resources" in change.get("tools", {}) \
        else ("write_item",)
    assert not [name for name in names if name.endswith(off)]


def test_only_a_calls_own_request_gets_the_short_connect_limit() -> None:
    limits = []

    def answer(request: httpx.Request) -> httpx.Response:
        limits.append(request.extensions["timeout"]["connect"])
        return httpx.Response(200)

    async def send(method: str) -> None:
        async with httpx.AsyncClient(transport=_make_mcp_body_cap_transport(httpx, httpx.MockTransport(answer)),
                                     timeout=60.0) as client:
            await client.post("http://mcp.test/", json={"jsonrpc": "2.0", "id": 1, "method": method})

    async def call(config: dict, method: str) -> None:
        limit_call_connect(config)
        await send(method)

    asyncio.run(send("initialize"))
    asyncio.run(call({}, "initialize"))
    asyncio.run(call({"connect_timeout": 60}, "tools/call"))
    assert limits == [60.0, 60.0, 60.0]
    asyncio.run(call({}, "tools/call"))
    assert limits[-1] < 60.0
