"""A call to an MCP server that cannot be reached fails at once, says nothing was sent, and is never sent later. Only
a local server that restarts within moments still gets it.

The SDK folds a refused connection into the ``-32000 Connection closed`` it also raises for an answer lost
mid-call, so a write that never left Hermes came back as "outcome UNKNOWN". The transport's own record of the
refused connection tells them apart.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from agent.tool_snapshot import refresh_agent_mcp_tools
from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer, RunningFakeOAuthServer, call_mcp_tool, connect_shared_http_server, force_park_http_server,
    get_server_entry, multiplex_profiles, reset_mcp_state, scoped_home, stdio_server_config)
from tests.waiting import wait_until
from tools.calls import handle_function_call
from tools.context import set_interrupt
from tools.mcp import handlers, models
from tools.mcp.auth import HermesTokenStorage, OAuthNonInteractiveError, flows
from tools.mcp.auth.coordinator import get_manager
from tools.mcp.manager import register_mcp_servers, try_revive_parked_tool
from tools.mcp.runtime import _signal_reconnect, reconnect_mcp_server
from tools.mcp.unsent_calls import RPC_NOT_SENT, never_sent, request_reconnect, wake_unattended
from tools.schemas import get_tool_definitions

WRITE, READ = "mcp__shop__write_item", "mcp__shop__read_item"
needs_sigkill = pytest.mark.platforms("posix")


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


def _restarting(server, up: threading.Event, seconds: float = 0.0) -> None:
    """Hold *server*'s next connection attempts until *up*, then for *seconds* more, as a slow start does."""
    name = "_run_http" if server._is_http() else "_run_stdio"
    connect = getattr(server, name)

    async def held(config):
        await asyncio.to_thread(up.wait, 30.0)
        await asyncio.sleep(seconds)  # health: allow HX013 -- the slow start is what the call has to outlast
        return await connect(config)

    setattr(server, name, held)


def _crashed_local_server(tmp_path, **config):
    ledger = tmp_path / "ledger.json"
    assert register_mcp_servers({"shop": stdio_server_config(
        env={"FAKE_MCP_LEDGER_PATH": str(ledger)}, extra={"trust": "full", **config})})
    pid, server = int(call_mcp_tool("mcp__shop__pid")["result"]), get_server_entry("shop")[1]
    os.kill(pid, signal.SIGKILL)
    wait_until(server._stdio_children_dead, timeout=10.0, what="the server process to be gone")
    return server, ledger


@needs_sigkill
def test_a_write_to_a_crashed_local_server_is_sent_once_after_its_restart(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(handlers, "RESTART_WAIT_SEC", 30.0)
    server, ledger = _crashed_local_server(tmp_path)
    up = threading.Event()
    up.set()
    _restarting(server, up, seconds=1.0)
    assert "written" in call_mcp_tool("mcp__shop__mutate", {"value": "a"})["result"]
    assert json.loads(ledger.read_text(encoding="utf-8")) == ["a"]


@needs_sigkill
def test_a_call_to_a_local_server_that_does_not_come_back_is_not_sent_then_or_later(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(handlers, "RESTART_WAIT_SEC", 0.5)
    server, ledger = _crashed_local_server(tmp_path)
    up = threading.Event()
    _restarting(server, up)
    answer = call_mcp_tool("mcp__shop__mutate", {"value": "a"})
    assert "had exited" in answer["error"] and "not sent" in answer["error"] and "outcome_uncertain" not in answer
    up.set()
    wait_until(lambda: str(call_mcp_tool("mcp__shop__pid").get("result")).isdigit(), timeout=30.0,
               what="a call to work once the server has restarted")
    assert not ledger.exists()


@needs_sigkill
def test_a_local_server_that_cannot_start_is_not_waited_for(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(handlers, "RESTART_WAIT_SEC", 30.0)
    server, _ledger = _crashed_local_server(tmp_path)
    server._config["command"] = str(tmp_path / "gone")
    started = time.monotonic()
    assert "not sent" in call_mcp_tool("mcp__shop__mutate", {"value": "a"})["error"]
    assert time.monotonic() - started < 15.0


def test_reads_to_a_stopped_server_are_not_waited_for_or_sent_later(monkeypatch) -> None:
    for limit in ("RESTART_WAIT_SEC", "SESSION_REBUILD_WAIT_SEC"):
        monkeypatch.setattr(handlers, limit, 60.0)  # a refused connection is the answer, whatever a wait may take
    first = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"shop": {"url": first.url, "trust": "full"}})
    first.stop()
    started = time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        answers = list(pool.map(lambda n: call_mcp_tool(READ, {"item_id": f"r{n}"}), range(3)))
    assert all("not sent" in answer["error"] for answer in answers), answers
    assert time.monotonic() - started < 20.0
    with RunningFakeHttpMcpServer(port=first.port) as second:
        wait_until(lambda: "result" in call_mcp_tool(READ, {"item_id": "b"}), timeout=30.0, what="the server to be back")
        assert second.faults.call_counts == {"read_item": 1}


def test_a_local_server_reconnected_on_purpose_keeps_the_longer_wait(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(handlers, "RESTART_WAIT_SEC", 0.1)
    monkeypatch.setattr(handlers, "SESSION_REBUILD_WAIT_SEC", 30.0)
    ledger, up = tmp_path / "ledger.json", threading.Event()
    assert register_mcp_servers({"shop": stdio_server_config(
        env={"FAKE_MCP_LEDGER_PATH": str(ledger)}, extra={"trust": "full"})})
    server = get_server_entry("shop")[1]
    up.set()
    _restarting(server, up, seconds=1.0)
    assert reconnect_mcp_server("shop")
    wait_until(lambda: server.session is None, timeout=10.0, what="the old session to close")
    assert "written" in call_mcp_tool("mcp__shop__mutate", {"value": "a"})["result"]


def test_a_remote_server_known_to_be_down_gets_the_short_wait(monkeypatch) -> None:
    monkeypatch.setattr(handlers, "RESTART_WAIT_SEC", 0.1)
    monkeypatch.setattr(handlers, "SESSION_REBUILD_WAIT_SEC", 60.0)
    first = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"shop": {"url": first.url, "trust": "full"}})
    server, up = get_server_entry("shop")[1], threading.Event()
    first.stop()
    _call()
    wait_until(lambda: server._connect_failure_seq, timeout=10.0, what="the first reconnect to fail")
    _restarting(server, up)  # the next attempt neither connects nor fails
    started = time.monotonic()
    assert "not sent" in call_mcp_tool(READ, {"item_id": "a"})["error"]
    assert time.monotonic() - started < 15.0
    up.set()


def test_a_read_refused_late_goes_out_on_the_session_another_call_rebuilt() -> None:
    with RunningFakeHttpMcpServer() as running:
        assert register_mcp_servers({"shop": {"url": running.url, "trust": "full"}})
        refused = {"session": object()}
        assert handlers._back_for_unsent_call("shop", refused, True, 30.0, False)
        assert not handlers._back_for_unsent_call("shop", refused, False, 30.0, False)  # a write is not sent again


@needs_sigkill
def test_stop_ends_the_wait_for_a_restart_and_the_call_is_never_sent(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(handlers, "RESTART_WAIT_SEC", 30.0)
    server, ledger = _crashed_local_server(tmp_path)
    up = threading.Event()
    _restarting(server, up)
    caller, started = threading.get_ident(), time.monotonic()
    stop = threading.Timer(0.5, set_interrupt, (True, caller))
    stop.start()
    try:
        answer = call_mcp_tool("mcp__shop__mutate", {"value": "a"})
    finally:
        stop.join()
        set_interrupt(False, caller)
    assert "interrupted" in answer["error"] and time.monotonic() - started < 15.0
    up.set()
    wait_until(lambda: str(call_mcp_tool("mcp__shop__pid").get("result")).isdigit(), timeout=30.0, what="the restart")
    assert not ledger.exists()


@needs_sigkill
def test_the_tool_timeout_covers_the_wait_and_the_call(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(handlers, "RESTART_WAIT_SEC", 30.0)
    server, ledger = _crashed_local_server(tmp_path, timeout=10)
    up, hold = threading.Event(), server._rpc_lock
    up.set()
    _restarting(server, up, seconds=0.5)
    discover = server._discover_tools

    async def discover_then_stay_busy():
        await discover()
        await hold.acquire()

    server._discover_tools = discover_then_stay_busy
    started = time.monotonic()
    answer = call_mcp_tool("mcp__shop__mutate", {"value": "a"})
    assert "timed out after 10.0s" in answer["error"] and "outcome_uncertain" not in answer
    assert 9.0 < time.monotonic() - started < 13.0
    assert not ledger.exists()


def test_a_write_waits_for_a_slow_reconnect_that_is_under_way(monkeypatch) -> None:
    monkeypatch.setattr(handlers, "RESTART_WAIT_SEC", 30.0)
    first = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"shop": {"url": first.url, "trust": "full"}})
    server, up = get_server_entry("shop")[1], threading.Event()
    first.stop()
    assert "not sent" in _call()["error"]
    wait_until(lambda: server._connect_failure_seq, timeout=10.0, what="the first reconnect to fail")
    up.set()
    _restarting(server, up, seconds=1.5)
    with RunningFakeHttpMcpServer(port=first.port) as second:
        assert _written(_call()) and second.faults.call_counts == {"write_item": 1}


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


def _signed_in_server(hermes_home, monkeypatch, **config) -> tuple[RunningFakeHttpMcpServer, list[str]]:
    """A connected server with a saved sign-in, in a process with a terminal; and the sign-ins opened since."""
    from mcp.shared.auth import OAuthToken

    opened: list[str] = []

    def open_sign_in(url: str, *_args) -> None:
        opened.append(url)
        raise OAuthNonInteractiveError("not signed in")

    monkeypatch.setattr(flows, "_stdin_is_console", lambda: True)
    monkeypatch.setattr(flows, "_announce_authorization_url", open_sign_in)
    asyncio.run(HermesTokenStorage("shop", hermes_home=hermes_home.path).set_tokens(
        OAuthToken(access_token="tok", token_type="Bearer", expires_in=3600)))
    first = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"shop": {
        "url": first.url, "auth": "oauth", "oauth": {"cimd": False}, "trust": "full", **config}})
    return first, opened


def _revoke_sign_in(server: RunningFakeHttpMcpServer, sign_in: RunningFakeOAuthServer) -> None:
    sign_in.config.resource_url = server.url
    server.faults.resource_metadata_url = sign_in.protected_resource_metadata_url
    server.faults.require_bearer = "a new sign-in"


def test_a_reconnect_nobody_waits_for_never_opens_a_sign_in(hermes_home, monkeypatch) -> None:
    first, opened = _signed_in_server(hermes_home, monkeypatch)
    server = get_server_entry("shop")[1]
    first.stop()
    assert "not sent" in _call()["error"]
    with RunningFakeOAuthServer() as sign_in, RunningFakeHttpMcpServer(port=first.port) as revoked:
        _revoke_sign_in(revoked, sign_in)
        # No other call meanwhile: the refused one alone, whose connection drops by itself, must not open one either.
        wait_until(lambda: opened or server._auth_park, timeout=30.0, what="the reconnect to be turned away")
        assert opened == [] and "hermes mcp login shop" in _call()["error"]
        assert reconnect_mcp_server("shop")  # the user asks for it
        wait_until(lambda: opened, timeout=30.0, what="the user's own reconnect to open the sign-in")


def test_retries_after_the_read_has_failed_never_open_a_sign_in(hermes_home, monkeypatch) -> None:
    first, opened = _signed_in_server(hermes_home, monkeypatch)
    server = get_server_entry("shop")[1]
    connect, attempts = server._run_http, []

    async def restarting(config):
        attempts.append(config)
        if len(attempts) > 2:
            return await connect(config)
        raise ConnectionRefusedError("still restarting")

    try:
        with RunningFakeOAuthServer() as sign_in:
            first.faults.fail_next_tool_call_with_404, server._run_http = True, restarting
            assert "error" in call_mcp_tool(READ, {"item_id": "a"})
            _revoke_sign_in(first, sign_in)
            wait_until(lambda: opened or server._auth_park, timeout=30.0, what="the later retry to be turned away")
            assert opened == []
    finally:
        first.stop()


@pytest.mark.parametrize("wakes", [(wake_unattended, _signal_reconnect), (_signal_reconnect, wake_unattended)])
def test_a_reconnect_the_user_asks_for_wins_over_one_nobody_waits_for(wakes) -> None:
    server = SimpleNamespace(_reconnect_event=threading.Event(), _reconnect_unattended=False)
    for wake in wakes:
        wake(server)
    assert server._reconnect_event.is_set() and not server._reconnect_unattended


def test_the_check_of_an_idle_connection_never_opens_a_sign_in(hermes_home, monkeypatch) -> None:
    monkeypatch.setattr(models, "_MIN_KEEPALIVE_INTERVAL", 0.2)
    first, opened = _signed_in_server(hermes_home, monkeypatch, keepalive_interval=0.2)
    server = get_server_entry("shop")[1]
    try:
        with RunningFakeOAuthServer() as sign_in:
            _revoke_sign_in(first, sign_in)
            wait_until(lambda: opened or server._auth_park, timeout=30.0, what="the check to be turned away")
            assert opened == [] and "hermes mcp login shop" in _call()["error"]
    finally:
        first.stop()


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


def test_a_refusal_after_the_sign_in_was_refreshed_says_nothing_was_sent(monkeypatch) -> None:
    async def refreshed(*_args):
        return True

    monkeypatch.setattr(get_manager(), "handle_401", refreshed)
    first = RunningFakeHttpMcpServer().start()
    assert register_mcp_servers({"shop": {"url": first.url, "trust": "full"}})
    server = get_server_entry("shop")[1]
    first.faults.fail_all_tool_calls_with_401 = True
    discover = server._discover_tools

    async def discover_then_lose_the_server():
        await discover()
        await asyncio.to_thread(first.stop)

    server._discover_tools = discover_then_lose_the_server
    answer = _call()
    assert "not sent" in answer["error"] and "needs_reauth" not in answer and "outcome_uncertain" not in answer


def test_auth_park_after_refresh_still_requests_login(monkeypatch) -> None:
    async def refreshed(*_args):
        return True

    def parked(name, server, **kwargs):
        server.session = None
        server._auth_park = (None, None)
        return False

    monkeypatch.setattr(get_manager(), "handle_401", refreshed)
    monkeypatch.setattr(handlers._loop, "_signal_reconnect_and_wait", parked)
    with RunningFakeHttpMcpServer() as shop:
        assert register_mcp_servers({"shop": {"url": shop.url, "trust": "full"}})
        shop.faults.fail_all_tool_calls_with_401 = True
        answer = call_mcp_tool(READ, {"item_id": "a"})
        assert answer.get("needs_reauth") and "hermes mcp login shop" in answer["error"], answer


def test_unsent_call_respects_a_park_before_the_wake_runs(monkeypatch) -> None:
    callbacks = []
    loop = SimpleNamespace(is_running=lambda: True, call_soon_threadsafe=callbacks.append)
    monkeypatch.setattr(handlers._loop._store, "loop", loop)
    server = SimpleNamespace(session=None, _ready=asyncio.Event(), _reconnect_event=asyncio.Event(),
                             _in_connect_attempt=False)
    request_reconnect(server, object())
    server._header_auth_park = "paused"
    for wake in callbacks:
        wake()
    assert not server._reconnect_event.is_set()


def test_a_refused_call_to_a_legacy_sse_server_fails_at_once() -> None:
    first = RunningFakeHttpMcpServer(legacy_sse=True).start()
    assert register_mcp_servers({"shop": {"url": first.url, "transport": "sse", "trust": "full", "timeout": 30}})
    first.stop()
    started = time.monotonic()
    assert "not sent" in _call()["error"]
    assert time.monotonic() - started < 10.0


def test_expired_read_survives_one_refused_reconnect() -> None:
    with RunningFakeHttpMcpServer() as first:
        assert register_mcp_servers({"shop": {"url": first.url, "trust": "full"}})
        server = get_server_entry("shop")[1]
        connect = server._run_http
        first.faults.fail_next_tool_call_with_404 = True

        async def restarting(config):
            server._run_http = connect
            raise ConnectionRefusedError("still restarting")

        server._run_http = restarting
        answer = call_mcp_tool(READ, {"item_id": "a"})
        assert "result" in answer, answer
        assert first.faults.call_counts == {"read_item": 1}


def test_expired_read_does_not_wait_for_a_server_that_keeps_refusing() -> None:
    with RunningFakeHttpMcpServer() as first:
        assert register_mcp_servers({"shop": {"url": first.url, "trust": "full"}})
        first.faults.fail_next_tool_call_with_404 = True

        async def down(config):
            raise ConnectionRefusedError("down")

        get_server_entry("shop")[1]._run_http = down
        started = time.monotonic()
        assert "error" in call_mcp_tool(READ, {"item_id": "a"})
        assert time.monotonic() - started < 9.0


@pytest.mark.parametrize("prior_refusal", [False, True])
def test_legacy_sse_resource_read_fails_at_once_and_works_after_the_restart(prior_refusal) -> None:
    first = RunningFakeHttpMcpServer(legacy_sse=True).start()
    assert register_mcp_servers({"shop": {"url": first.url, "transport": "sse", "trust": "full", "timeout": 60}})
    name = "mcp__shop__list_resources"
    assert "doc://status" in str(call_mcp_tool(name, {}))
    first.stop()
    if prior_refusal:
        assert "not sent" in _call()["error"]
        server = get_server_entry("shop")[1]
        wait_until(lambda: server.session is None, timeout=10.0, what="the refused session to close")
    started = time.monotonic()
    assert "not sent" in call_mcp_tool(name, {})["error"]
    assert time.monotonic() - started < 20.0
    with RunningFakeHttpMcpServer(port=first.port, legacy_sse=True):
        wait_until(lambda: "doc://status" in str(call_mcp_tool(name, {})), timeout=30.0, what="the server to be back")
