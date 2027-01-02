"""Regression tests for concurrent async auxiliary client cache lifecycle (#137365).

Verifies:
1. Evicting an async entry owned by a STILL-RUNNING foreign event loop does not close it,
   preventing ``RuntimeError: Claude client is closed`` on sync-close provider clients
   (such as ``claude-subscription-directsdk-experimental``) and mid-flight closes on
   ``AsyncOpenAI`` clients.
2. Simultaneous cache misses on distinct loops never adopt a foreign loop's client or
   close a running foreign loop's entry.
3. Session-scoped ``HERMES_SKIP_ASYNC_WRAP`` clients (e.g. ``ACPClient`` capturing session
   cwd) are never reused across distinct loops/workspaces (both warm hit and simultaneous miss).
4. Idle (not running) or closed foreign-loop entries are still eagerly closed on eviction (#10200).
"""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import patch

import pytest

import agent.auxiliary_client as ac


class _SyncCloseDirectSDKClient:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, *, cwd: str = ""):
        self.api_key = "external-process"
        self.base_url = "process://claude-subscription-directsdk-experimental"
        self._acp_cwd = cwd
        self._closed = False
        self.close_calls = 0

    def close(self):
        self._closed = True
        self.close_calls += 1

    def register(self):
        if self._closed:
            raise RuntimeError("Claude client is closed")
        return "ok"


class _LoopBoundClient:
    def __init__(self):
        self.api_key = "test"
        self.base_url = "http://localhost:8081/v1"
        self.closed = False
        self.close_calls = 0

    def close(self):
        self.closed = True
        self.close_calls += 1


@pytest.fixture(autouse=True)
def _clean_cache():
    with ac._client_cache_lock:
        saved = dict(ac._client_cache)
        ac._client_cache.clear()
    yield
    with ac._client_cache_lock:
        ac._client_cache.clear()
        ac._client_cache.update(saved)


def _run_on_new_loop(coro_fn, *, close_loop: bool = True, loop_box: list | None = None):
    loop = asyncio.new_event_loop()
    if loop_box is not None:
        loop_box.append(loop)
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro_fn())
    finally:
        asyncio.set_event_loop(None)
        if close_loop:
            loop.close()


async def _wait_event(event: threading.Event, timeout: float = 5.0) -> None:
    await asyncio.wait_for(asyncio.to_thread(event.wait, timeout), timeout=timeout + 1.0)
    assert event.is_set(), "Timed out waiting for peer event"


def test_running_owner_loop_sync_close_client_not_closed_by_concurrent_loop():
    """Concurrent async calls on distinct loops must not close an in-flight sync-close client."""
    created: list[_SyncCloseDirectSDKClient] = []

    def _resolve(provider, model, async_mode, **_kw):
        c = _SyncCloseDirectSDKClient()
        created.append(c)
        return c, model or "claude-sonnet-5-5"

    got: dict[str, _SyncCloseDirectSDKClient] = {}
    errors: list[BaseException] = []
    in_flight = threading.Event()
    peer_done = threading.Event()

    async def worker_a():
        client, _ = ac._get_cached_client(
            "claude-subscription-directsdk-experimental",
            "claude-sonnet-5-5",
            async_mode=True,
            is_vision=True,
        )
        got["a"] = client
        in_flight.set()
        await _wait_event(peer_done)
        client.register()

    async def worker_b():
        client, _ = ac._get_cached_client(
            "claude-subscription-directsdk-experimental",
            "claude-sonnet-5-5",
            async_mode=True,
            is_vision=True,
        )
        got["b"] = client
        client.register()

    def run_a():
        try:
            _run_on_new_loop(worker_a)
        except BaseException as exc:
            errors.append(exc)
        finally:
            in_flight.set()

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=_resolve):
        t_a = threading.Thread(target=run_a)
        t_a.start()
        try:
            assert in_flight.wait(5)
            _run_on_new_loop(worker_b)
        finally:
            peer_done.set()
            t_a.join(5)

    assert not errors, f"Unexpected error in worker_a: {errors}"
    assert len(created) == 2
    assert got["a"] is not got["b"]
    assert got["a"]._closed is False
    assert got["b"]._closed is False

    ac.cleanup_stale_async_clients()
    assert got["b"]._closed is True


def test_loop_bound_async_client_not_closed_while_owner_loop_running():
    """Evicting a loop-bound entry owned by a STILL-RUNNING foreign loop must not close it."""
    created: list[_LoopBoundClient] = []

    def _resolve(provider, model, async_mode, **_kw):
        c = _LoopBoundClient()
        created.append(c)
        return c, model or "test-model"

    got: dict[str, _LoopBoundClient] = {}
    errors: list[BaseException] = []
    in_flight = threading.Event()
    looked_up = threading.Event()

    async def worker_a():
        client, _ = ac._get_cached_client(
            "custom", "m1", async_mode=True, base_url="http://localhost:8081/v1"
        )
        got["a"] = client
        in_flight.set()
        await _wait_event(looked_up)

    async def worker_b():
        client, _ = ac._get_cached_client(
            "custom", "m1", async_mode=True, base_url="http://localhost:8081/v1"
        )
        got["b"] = client

    def run_a():
        try:
            _run_on_new_loop(worker_a)
        except BaseException as exc:
            errors.append(exc)
        finally:
            in_flight.set()

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=_resolve):
        t_a = threading.Thread(target=run_a)
        t_a.start()
        try:
            assert in_flight.wait(5)
            _run_on_new_loop(worker_b)
        finally:
            looked_up.set()
            t_a.join(5)

    assert not errors, f"Unexpected error in worker_a: {errors}"
    assert len(created) == 2
    assert got["a"] is not got["b"]
    assert got["a"].closed is False


def test_loop_bound_async_client_closed_when_owner_loop_idle():
    """Idle (not running) foreign-loop entries must still be eagerly closed on eviction (#10200)."""
    created: list[_LoopBoundClient] = []

    def _resolve(provider, model, async_mode, **_kw):
        c = _LoopBoundClient()
        created.append(c)
        return c, model or "test-model"

    idle_loops: list[asyncio.AbstractEventLoop] = []

    async def worker_a():
        return ac._get_cached_client(
            "custom", "m1", async_mode=True, base_url="http://localhost:8081/v1"
        )[0]

    async def worker_b():
        return ac._get_cached_client(
            "custom", "m1", async_mode=True, base_url="http://localhost:8081/v1"
        )[0]

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=_resolve):
        client_a = _run_on_new_loop(worker_a, close_loop=False, loop_box=idle_loops)
        try:
            assert not idle_loops[0].is_running()
            assert not idle_loops[0].is_closed()
            client_b = _run_on_new_loop(worker_b)
        finally:
            idle_loops[0].close()

    assert client_a is not client_b
    assert client_a.closed is True


def test_concurrent_miss_race_does_not_adopt_foreign_loop_client():
    """When two loops miss simultaneously, the loser must not adopt the winner's foreign-loop client."""
    barrier = threading.Barrier(2, timeout=5)
    created: list[_LoopBoundClient] = []
    created_lock = threading.Lock()

    def _resolve(provider, model, async_mode, **_kw):
        c = _LoopBoundClient()
        with created_lock:
            created.append(c)
        barrier.wait()
        return c, model or "test-model"

    got: dict[str, _LoopBoundClient] = {}
    errors: list[BaseException] = []
    both_acquired = threading.Barrier(2, timeout=5)
    loop1_closed = threading.Event()
    cleanup_checked = threading.Event()

    async def worker_1():
        client, _ = ac._get_cached_client(
            "custom", "m1", async_mode=True, base_url="http://localhost:8081/v1"
        )
        got["1"] = client
        await asyncio.to_thread(both_acquired.wait)

    async def worker_2():
        client, _ = ac._get_cached_client(
            "custom", "m1", async_mode=True, base_url="http://localhost:8081/v1"
        )
        got["2"] = client
        await asyncio.to_thread(both_acquired.wait)
        await _wait_event(cleanup_checked)

    def run_1():
        try:
            _run_on_new_loop(worker_1)
        except BaseException as exc:
            errors.append(exc)
        finally:
            loop1_closed.set()

    def run_2():
        try:
            _run_on_new_loop(worker_2)
        except BaseException as exc:
            errors.append(exc)

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=_resolve):
        t1 = threading.Thread(target=run_1)
        t2 = threading.Thread(target=run_2)
        t1.start()
        t2.start()
        try:
            assert loop1_closed.wait(5)
            ac.cleanup_stale_async_clients()
            client_2_closed_after_l1_cleanup = got["2"].closed
        finally:
            cleanup_checked.set()
            t1.join(5)
            t2.join(5)

    assert not errors, f"Unexpected worker errors: {errors}"
    assert len(created) == 2
    assert got["1"] is not got["2"]
    assert client_2_closed_after_l1_cleanup is False


def test_session_scoped_skip_async_wrap_warm_hit_preserves_session_cwd():
    """Session-scoped HERMES_SKIP_ASYNC_WRAP clients (e.g. ACP) must not be reused across loops/cwds."""
    active_cwd = threading.local()

    def _resolve(provider, model, async_mode, **_kw):
        return _SyncCloseDirectSDKClient(cwd=active_cwd.value), model or "acp-vision"

    async def session(workspace: str):
        active_cwd.value = workspace
        return ac._get_cached_client("copilot-acp", "acp-vision", async_mode=True, is_vision=True)[0]

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=_resolve):
        client_a = _run_on_new_loop(lambda: session("/workspaces/project-a"))
        client_b = _run_on_new_loop(lambda: session("/workspaces/project-b"))

    assert client_a is not client_b
    assert client_a._acp_cwd == "/workspaces/project-a"
    assert client_b._acp_cwd == "/workspaces/project-b"
    assert client_a._closed is True


def test_session_scoped_skip_async_wrap_simultaneous_miss_preserves_session_cwd():
    """Simultaneous misses for session-scoped clients on two loops must keep each session's own cwd."""
    barrier = threading.Barrier(2, timeout=5)
    active_cwd = threading.local()

    def _resolve(provider, model, async_mode, **_kw):
        client = _SyncCloseDirectSDKClient(cwd=active_cwd.value)
        barrier.wait()
        return client, model or "acp-vision"

    got: dict[str, _SyncCloseDirectSDKClient] = {}
    errors: list[BaseException] = []

    def run_session(name: str, workspace: str):
        async def _inner():
            active_cwd.value = workspace
            client, _ = ac._get_cached_client("copilot-acp", "acp-vision", async_mode=True, is_vision=True)
            got[name] = client

        try:
            _run_on_new_loop(_inner)
        except BaseException as exc:
            errors.append(exc)

    with patch("agent.auxiliary_client.resolve_provider_client", side_effect=_resolve):
        t_a = threading.Thread(target=run_session, args=("a", "/workspaces/project-a"))
        t_b = threading.Thread(target=run_session, args=("b", "/workspaces/project-b"))
        t_a.start()
        t_b.start()
        t_a.join(5)
        t_b.join(5)

    assert not errors, f"Unexpected session errors: {errors}"
    assert got["a"] is not got["b"]
    assert got["a"]._acp_cwd == "/workspaces/project-a"
    assert got["b"]._acp_cwd == "/workspaces/project-b"
