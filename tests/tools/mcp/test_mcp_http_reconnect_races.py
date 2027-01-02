"""Streamable HTTP reconnect fencing, backoff wake, and loop-rechecked race tests."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import time
from types import SimpleNamespace

import pytest

from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    call_mcp_tool,
    get_server_entry,
    reset_mcp_state,
)
from tests.waiting import wait_until
from tools.mcp.connection import MCPServerTask, _RetryBudget
from tools.mcp.errors import _is_session_expired_error
from tools.mcp.handlers import _acquire_call_server, _handle_session_expired_and_retry
from tools.mcp.manager import register_mcp_servers, try_revive_parked_tool
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import _signal_reconnect_and_wait, reconnect_mcp_server
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_stale_reconnect_event_and_mid_connect_fence_preserve_fresh_session() -> None:
    async def _exercise_stale_event() -> None:
        srv = MCPServerTask("stale_evt")
        srv._config = {"url": "http://127.0.0.1:1/mcp", "keepalive_interval": 300}
        entered_discover = asyncio.Event()
        release_discover = asyncio.Event()

        async def _discover() -> None:
            entered_discover.set()
            await release_discover.wait()

        srv._discover_tools = _discover  # type: ignore[method-assign]

        async def _negotiate(_session, _timeout):
            return SimpleNamespace(capabilities=None)

        srv._negotiate_session = _negotiate  # type: ignore[method-assign]

        session = SimpleNamespace(name="fresh")
        srv._in_connect_attempt = True
        serve_task = asyncio.ensure_future(srv._serve_session(session, 5.0, "HTTP"))
        await asyncio.wait_for(entered_discover.wait(), timeout=2.0)

        srv._reconnect_event.set()
        release_discover.set()
        await asyncio.wait_for(srv._ready.wait(), timeout=2.0)
        for _ in range(5):
            await asyncio.sleep(0)

        assert not serve_task.done(), "stale _reconnect_event tore down the brand-new session"
        assert srv.session is session
        assert srv._ready.is_set()
        assert not srv._reconnect_event.is_set()
        assert not srv._in_connect_attempt

        srv._shutdown_event.set()
        assert await asyncio.wait_for(serve_task, timeout=2.0) == "shutdown"
        assert srv.session is None
        assert not srv._ready.is_set()

    asyncio.run(_exercise_stale_event())

    srv_group = MCPServerTask("grp")
    srv_group.session = object()
    srv_group._ready.set()
    assert srv_group._reconnect_or_reraise_group(ExceptionGroup("tg", [RuntimeError("boom")])) == "reconnect"
    assert srv_group.session is None
    assert not srv_group._ready.is_set()

    store = get_runtime_store()

    class _SyncLoop:
        def __init__(self, before_cb) -> None:
            self._before_cb = before_cb

        def is_running(self) -> bool:
            return True

        def call_soon_threadsafe(self, fn) -> None:
            self._before_cb()
            fn()

    old_loop = store.loop
    try:
        srv_dial = MCPServerTask("mid_dial")
        srv_dial._in_connect_attempt = True
        fresh_session = object()

        store.loop = _SyncLoop(lambda: None)  # type: ignore[assignment]
        assert not _signal_reconnect_and_wait("mid_dial", srv_dial, op_description="probe", timeout=0.05)
        assert not srv_dial._reconnect_event.is_set()

        srv_sup = MCPServerTask("superseded")
        old_session = object()
        srv_sup.session = old_session
        srv_sup._ready.set()

        def _supersede_before_callback() -> None:
            srv_sup.session = fresh_session
            srv_sup._ready.set()

        store.loop = _SyncLoop(_supersede_before_callback)  # type: ignore[assignment]
        assert _signal_reconnect_and_wait("superseded", srv_sup, op_description="stale", timeout=1.0)
        assert not srv_sup._reconnect_event.is_set()
        assert srv_sup._ready.is_set()
        assert srv_sup.session is fresh_session
    finally:
        store.loop = old_loop


def test_backoff_sleep_wakes_on_reconnect_and_acquire_wakes_backoff() -> None:
    async def _exercise_backoff_wake() -> None:
        srv = MCPServerTask("backoff_wake")
        budget = _RetryBudget(backoff=60.0)
        task = asyncio.ensure_future(srv._backoff_sleep(budget))
        await asyncio.sleep(0)
        srv._reconnect_event.set()
        await asyncio.wait_for(task, timeout=2.0)
        assert budget.backoff == 1.0

        budget_sd = _RetryBudget(backoff=60.0)
        task_sd = asyncio.ensure_future(srv._backoff_sleep(budget_sd))
        await asyncio.sleep(0)
        srv._shutdown_event.set()
        await asyncio.wait_for(task_sd, timeout=2.0)

    asyncio.run(_exercise_backoff_wake())

    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"wake_backoff": {"url": srv.url, "trust": "full"}})
        _, task_obj = get_server_entry("wake_backoff")

        in_backoff = asyncio.Event()
        orig_backoff = task_obj._backoff_sleep

        async def _long_backoff(budget: _RetryBudget) -> None:
            budget.backoff = 30.0
            in_backoff.set()
            await orig_backoff(budget)

        task_obj._backoff_sleep = _long_backoff  # type: ignore[method-assign]
        orig_run_http = task_obj._run_http
        fail_once = {"done": False}

        async def _flaky_run_http(config: dict):
            if not fail_once["done"]:
                fail_once["done"] = True
                raise ConnectionError("simulated transient drop")
            return await orig_run_http(config)

        task_obj._run_http = _flaky_run_http  # type: ignore[method-assign]

        assert reconnect_mcp_server("wake_backoff")
        wait_until(lambda: in_backoff.is_set() and task_obj.session is None, timeout=5.0, what="server entered backoff")

        with ThreadPoolExecutor(max_workers=1) as pool:
            acquired, err = pool.submit(_acquire_call_server, "wake_backoff", 4.0).result(timeout=4.0)
        assert err is None and acquired is task_obj and task_obj.session is not None


def test_write_capable_dead_port_crash_returns_fast_without_replaying() -> None:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"dead_write": {"url": srv.url, "trust": "full"}})
        assert json.loads(call_mcp_tool("mcp__dead_write__read_item", {"item_id": "ok"})["result"])["item_id"] == "ok"
        _, task_obj = get_server_entry("dead_write")

        srv.stop()
        replayed = []
        started = time.monotonic()
        raw = _handle_session_expired_and_retry(
            "dead_write",
            ConnectionError("Connection closed"),
            lambda: replayed.append(True),
            "tools/call write_item",
            call_may_have_side_effects=True,
        )
        elapsed = time.monotonic() - started

        assert raw is not None
        parsed = json.loads(raw)
        assert parsed.get("outcome_uncertain") is True
        assert "not recovered yet" in parsed["error"]
        assert replayed == []
        assert elapsed < 5.0, f"dead-port write-capable crash blocked for {elapsed:.2f}s"
        assert task_obj._connect_failure_seq >= 1
        assert not task_obj._was_parked


def test_proactive_wake_rechecks_session_on_mcp_loop_before_setting_reconnect_event() -> None:
    store = get_runtime_store()
    queued: list = []

    class _DeferredLoop:
        def __init__(self, on_enqueue=None) -> None:
            self._on_enqueue = on_enqueue

        def is_running(self) -> bool:
            return True

        def call_soon_threadsafe(self, fn) -> None:
            queued.append(fn)
            if self._on_enqueue is not None:
                self._on_enqueue()

    srv = MCPServerTask("wake_race")
    fresh_session = object()
    old_loop = store.loop
    with store.lock:
        store.servers["wake_race"] = srv
    try:
        def _finish_reconnect_before_callback() -> None:
            srv.session = fresh_session
            srv._ready.set()

        store.loop = _DeferredLoop(_finish_reconnect_before_callback)  # type: ignore[assignment]
        acquired, err = _acquire_call_server("wake_race", 0.05)
        assert err is None and acquired is srv and srv.session is fresh_session
        assert len(queued) == 1
        queued.pop()()
        assert not srv._reconnect_event.is_set()
        assert srv.session is fresh_session
        assert srv._ready.is_set()

        srv.session = None
        srv._ready.clear()
        srv._in_connect_attempt = False

        def _start_connect_before_callback() -> None:
            srv._in_connect_attempt = True

        store.loop = _DeferredLoop(_start_connect_before_callback)  # type: ignore[assignment]
        acquired, err = _acquire_call_server("wake_race", 0.05)
        assert acquired is None and err is not None
        while queued:
            queued.pop()()
        assert not srv._reconnect_event.is_set()

        srv._in_connect_attempt = False
        store.loop = _DeferredLoop()  # type: ignore[assignment]
        acquired, err = _acquire_call_server("wake_race", 0.05)
        assert acquired is None and err is not None
        assert queued
        queued.pop(0)()
        assert srv._reconnect_event.is_set()
    finally:
        store.loop = old_loop
        with store.lock:
            store.servers.pop("wake_race", None)


def test_try_revive_parked_tool_rechecks_park_and_session_state_on_mcp_loop() -> None:
    store = get_runtime_store()
    old_loop = store.loop

    class _LoopWithPreCallback:
        def __init__(self, before_cb) -> None:
            self._before_cb = before_cb

        def is_running(self) -> bool:
            return True

        def call_soon_threadsafe(self, fn) -> None:
            self._before_cb()
            fn()

    srv = MCPServerTask("revive_race")
    srv._parked_tool_names = {"mcp__revive_race__read_item"}
    srv._park_reason = "from parked state"
    with store.lock:
        store.servers["revive_race"] = srv
    try:
        def _flip_to_auth_park() -> None:
            srv._auth_park = (object(), "stamp")

        store.loop = _LoopWithPreCallback(_flip_to_auth_park)  # type: ignore[assignment]
        err = try_revive_parked_tool("mcp__revive_race__read_item", timeout=0.5)
        assert err is not None and "re-authentication" in err.lower()
        assert not srv._reconnect_event.is_set()

        srv._auth_park = None
        fresh_session = object()
        srv.session = fresh_session
        srv._ready.set()
        registry.register(
            name="mcp__revive_race__read_item",
            toolset="mcp-revive_race",
            schema={"name": "mcp__revive_race__read_item", "description": "t", "parameters": {"type": "object"}},
            handler=lambda args, **kw: "ok",
        )
        try:
            store.loop = _LoopWithPreCallback(lambda: None)  # type: ignore[assignment]
            assert try_revive_parked_tool("mcp__revive_race__read_item", timeout=0.5) is None
            assert not srv._reconnect_event.is_set()
            assert srv.session is fresh_session
            assert srv._ready.is_set()
        finally:
            registry.deregister("mcp__revive_race__read_item")
    finally:
        store.loop = old_loop
        with store.lock:
            store.servers.pop("revive_race", None)


def test_ts_session_gate_400_reconnects_http_only_on_its_exact_error() -> None:
    """A restarted TS-SDK server answers the old session id with HTTP 400 + JSON-RPC -32000
    "Bad Request: No valid session ID provided"; that heals the transport and retries the read. The same
    words in an ordinary -32602 are the tool's answer: no reconnect, no replay, and the stdio classifier
    (which reads a match as a dead child) never sees them as a lost transport."""
    from mcp.shared.exceptions import MCPError

    ordinary = MCPError(-32602, "Invalid params: No valid session ID provided")
    gate = MCPError(-32000, "Bad Request: No valid session ID provided")
    assert not _is_session_expired_error(ordinary) and not _is_session_expired_error(gate)
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"gate": {"url": srv.url, "trust": "full"}})
        assert json.loads(call_mcp_tool("mcp__gate__read_item", {"item_id": "ok"})["result"])["item_id"] == "ok"
        _, task_obj = get_server_entry("gate")
        sessions = [task_obj.session]
        replayed: list[str] = []

        def _replay(tag: str):
            replayed.append(tag)
            return json.dumps({"result": tag})

        assert _handle_session_expired_and_retry("gate", ordinary, lambda: _replay("ordinary"), "tools/call read_item") is None
        assert replayed == [] and task_obj.session is sessions[0]
        raw = _handle_session_expired_and_retry("gate", gate, lambda: _replay("gate"), "tools/call read_item")
        assert raw is not None and json.loads(raw)["result"] == "gate"
        assert replayed == ["gate"] and task_obj.session is not sessions[0]


@pytest.mark.parametrize(("code", "message", "expired"), [
    (-32603, "upload failed: remote storage reported broken pipe", False),  # the tool's own failure text
    (-32000, "upload failed: remote storage reported broken pipe", False),  # servers use the SDK's closure code too
    (-32602, "Invalid params: Invalid or expired session", True),  # #13383: the server dropped our session
    (-32600, "Session terminated", True),  # the SDK's spelling of a 404 on a known session id
    (-32000, "Connection closed", True)])  # the SDK's own closure
def test_answered_http_error_counts_only_when_it_names_the_session(code, message, expired) -> None:
    from mcp.shared.exceptions import MCPError

    assert _is_session_expired_error(MCPError(code, message)) is expired
