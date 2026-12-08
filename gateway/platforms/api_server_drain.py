"""Blocking API-server work counted until its thread returns, so adapter shutdown closes stores after it (#165801).

Cancelling a handler that awaits ``asyncio.to_thread`` does not stop the thread: it can still be inside a
``ResponseStore`` or session-store call when ``APIServerAdapter.disconnect`` runs. Store work handed to a thread goes
through :func:`to_thread`, whose count is taken before submission and released in the thread's own ``finally`` (or,
when the call is abandoned before it starts, by the cancellation itself). :func:`wait_idle` also waits for agent turns
(``api_server_runs.api_worker_live_count``), which are counted the same way.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import logging
import threading
import time
from contextlib import suppress

logger = logging.getLogger("gateway.platforms.api_server")

# Longest ``disconnect`` waits for admitted store work before it hands the store closes to a background
# closer that runs once that work returns.
STORE_CLOSE_WAIT_S = 2.0
_LOCK = threading.Condition()
_LIVE = 0


def _release() -> None:
    global _LIVE
    with _LOCK:
        _LIVE -= 1
        _LOCK.notify_all()


def live_count() -> int:
    """Calls handed to a thread by :func:`to_thread` that have not returned yet."""
    with _LOCK:
        return _LIVE


async def to_thread(fn, /, *args, **kwargs):
    """``asyncio.to_thread`` whose call stays counted until it returns, whatever happens to the awaiting handler."""
    global _LIVE
    call = functools.partial(contextvars.copy_context().run, fn, *args, **kwargs)
    state = {"ran": False, "abandoned": False}  # guarded by _LOCK

    def _counted():
        with _LOCK:
            if state["abandoned"]:  # cancelled before it started: the cancellation released the count
                return None
            state["ran"] = True
        try:
            return call()
        finally:
            _release()

    def _settled(future: asyncio.Future) -> None:
        if not future.cancelled():
            return
        with _LOCK:
            if state["ran"]:
                return  # the thread releases it when the call returns
            state["abandoned"] = True
        _release()

    with _LOCK:
        _LIVE += 1
    try:
        future = asyncio.get_running_loop().run_in_executor(None, _counted)
    except BaseException:
        _release()
        raise
    future.add_done_callback(_settled)
    return await future


def wait_idle(timeout: float | None = None) -> bool:
    """Block until no counted call and no API agent turn is running (or ``timeout``); True when idle."""
    from gateway.platforms.api_server_runs import wait_api_workers_idle
    deadline = None if timeout is None else time.monotonic() + timeout

    def _left():
        return None if deadline is None else max(0.0, deadline - time.monotonic())

    while True:
        with _LOCK:
            if not _LOCK.wait_for(lambda: _LIVE <= 0, _left()):
                return False
        if not wait_api_workers_idle(_left()):
            return False
        with _LOCK:
            if _LIVE <= 0:
                return True


def close_owned_stores(adapter) -> None:
    """Close every store ``adapter`` owns: response stores, the run-idempotency store, cached session stores."""
    from gateway.platforms.api_server_runs import _close_run_idempotency_store
    # getattr: disconnect() tolerates bare __new__ fixtures (pinned in test_api_server_run_idempotency).
    routed = getattr(adapter, "_response_stores", {})
    stores = [s for s in (getattr(adapter, "_response_store", None), *list(routed.values())) if s is not None]
    routed.clear()
    for store in stores:
        try:
            store.close()  # a persistence worker may hold its lock
        except Exception:
            logger.debug("Failed to close response store for %s", adapter.name, exc_info=True)
    _close_run_idempotency_store(adapter)
    adapter._close_cached_session_dbs()


def _close_owned_stores_when_idle(adapter) -> None:
    wait_idle()
    close_owned_stores(adapter)


async def close_stores_after_drain(adapter) -> None:
    """Disconnect tail, once admission has stopped: seal the memory-session registry (bounded wait for evictions
    already draining), then close the owned stores when counted work has returned. Past ``STORE_CLOSE_WAIT_S``, or
    when the disconnect is cancelled, a background closer does it once that work returns."""
    closed = False
    try:
        with suppress(Exception):
            await asyncio.to_thread(adapter._memory_sessions.close_all)
        if await asyncio.to_thread(wait_idle, STORE_CLOSE_WAIT_S):
            await asyncio.to_thread(close_owned_stores, adapter)
            closed = True
    finally:
        if not closed:
            from agent.memory_provider import spawn_context_thread
            logger.info("[%s] API server stores close once in-flight work finishes", adapter.name)
            spawn_context_thread(_close_owned_stores_when_idle, args=(adapter,), name="api-server-store-close").start()
