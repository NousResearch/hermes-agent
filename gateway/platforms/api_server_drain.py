"""Blocking API-server work counted until its thread returns, so adapter shutdown closes stores after it (#165801).

Cancelling a handler that awaits ``asyncio.to_thread`` or ``store.aio`` does not stop the worker thread: it can
still be inside a ``ResponseStore`` or session-store call when ``APIServerAdapter.disconnect`` runs. Each adapter
owns a :class:`DrainGate` counting its off-loop store calls, ``store.aio`` calls, and agent turn workers until the
worker thread actually exits (or, when abandoned before start, when the future settles). A retiring adapter waits
only on its own gate, so a busy replacement adapter never retains an old adapter's stores.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import logging
import threading
import time
from contextlib import suppress
from typing import Any

logger = logging.getLogger("gateway.platforms.api_server")

# Longest ``disconnect`` waits for admitted store work before letting the teardown thread finish in the background.
STORE_CLOSE_WAIT_S = 2.0


class DrainGate:
    """Counted off-loop work gate for one ``APIServerAdapter`` (or process-wide fallback)."""

    def __init__(self) -> None:
        self._lock = threading.Condition()
        self._live = 0
        self._teardown_lock = threading.Lock()
        self._teardown_events: tuple[threading.Event, threading.Event] | None = None

    def acquire(self) -> None:
        with self._lock:
            self._live += 1

    def release(self) -> None:
        with self._lock:
            self._live -= 1
            self._lock.notify_all()

    def live_count(self) -> int:
        with self._lock:
            return self._live

    def wait_idle(self, timeout: float | None = None) -> bool:
        with self._lock:
            return self._lock.wait_for(lambda: self._live <= 0, timeout)

    async def to_thread(self, fn, /, *args, **kwargs):
        """``asyncio.to_thread`` counted on this gate until the worker thread returns."""
        return await _run_counted(self, None, fn, *args, **kwargs)

    async def run_in_executor(self, executor, fn, /, *args, **kwargs):
        """``loop.run_in_executor`` counted on this gate until the worker thread returns."""
        return await _run_counted(self, executor, fn, *args, **kwargs)


_GLOBAL_GATE = DrainGate()
_ADAPTER_GATE_LOCK = threading.Lock()


def drain_gate(adapter: Any) -> DrainGate:
    """``adapter``'s own :class:`DrainGate` (lazily created for bare ``__new__`` test fixtures)."""
    gate = getattr(adapter, "_drain_gate", None)
    if isinstance(gate, DrainGate):
        return gate
    with _ADAPTER_GATE_LOCK:
        gate = getattr(adapter, "_drain_gate", None)
        if not isinstance(gate, DrainGate):
            gate = DrainGate()
            adapter._drain_gate = gate
        return gate


def live_count() -> int:
    """Calls handed to a thread by :func:`to_thread` / ``store.aio`` that have not returned yet."""
    return _GLOBAL_GATE.live_count()


async def _run_counted(gate: DrainGate, executor: Any, fn, /, *args, **kwargs):
    call = functools.partial(contextvars.copy_context().run, fn, *args, **kwargs)
    gates = (gate,) if gate is _GLOBAL_GATE else (gate, _GLOBAL_GATE)
    state_lock = threading.Lock()
    state = {"ran": False, "abandoned": False}

    def _release() -> None:
        for item in gates:
            item.release()

    def _counted():
        with state_lock:
            if state["abandoned"]:  # cancelled/failed before it started: settlement released the count
                return None
            state["ran"] = True
        try:
            return call()
        finally:
            _release()

    def _settled(_future: asyncio.Future) -> None:
        with state_lock:
            if state["ran"] or state["abandoned"]:
                return  # worker owns release, or already released
            state["abandoned"] = True
        _release()

    for item in gates:
        item.acquire()
    try:
        future = asyncio.get_running_loop().run_in_executor(executor, _counted)
    except BaseException:
        with state_lock:
            state["abandoned"] = True
        _release()
        raise
    future.add_done_callback(_settled)
    return await future


async def to_thread(fn, /, *args, **kwargs):
    """``asyncio.to_thread`` whose call stays counted until it returns, whatever happens to the awaiting handler."""
    return await _GLOBAL_GATE.to_thread(fn, *args, **kwargs)


def wait_idle(timeout: float | None = None, *, gate: DrainGate | None = None) -> bool:
    """Block until no counted call (and, when process-wide, no API agent turn) is running; True when idle."""
    if gate is not None:
        return gate.wait_idle(timeout)
    from gateway.platforms.api_server_runs import wait_api_workers_idle
    deadline = None if timeout is None else time.monotonic() + timeout

    def _left():
        return None if deadline is None else max(0.0, deadline - time.monotonic())

    while True:
        if not _GLOBAL_GATE.wait_idle(_left()):
            return False
        if not wait_api_workers_idle(_left()):
            return False
        if _GLOBAL_GATE.live_count() <= 0:
            return True


def _complete_verb(verb, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    result = verb(*args, **kwargs)
    return tuple(result) if inspect.isgenerator(result) else result


class _DrainedAwaitableRepository:
    """Awaitable repository proxy counting ``store.aio.<repo>.<verb>`` on ``gate`` until its worker exits."""

    def __init__(self, repo: Any, gate: DrainGate) -> None:
        self._repo = repo
        self._gate = gate

    def __getattr__(self, name: str) -> Any:
        real = getattr(self._repo, name)
        if name.startswith("_") or not callable(real):
            return real
        from persistence.core.aio import AwaitableRepository
        if isinstance(self._repo, AwaitableRepository):
            verb = getattr(self._repo._repository, name)
            executor = self._repo._executor

            @functools.wraps(verb)
            async def _counted_executor_verb(*args: Any, **kwargs: Any) -> Any:
                return await self._gate.run_in_executor(executor, _complete_verb, verb, args, kwargs)

            return _counted_executor_verb

        @functools.wraps(real)
        async def _counted_async_verb(*args: Any, **kwargs: Any) -> Any:
            self._gate.acquire()
            try:
                return await real(*args, **kwargs)
            finally:
                self._gate.release()

        return _counted_async_verb


class _DrainedAwaitableStore:
    """``store.aio`` proxy binding every repository's awaitable calls to ``gate``."""

    def __init__(self, aio: Any, gate: DrainGate) -> None:
        self._aio = aio
        self._gate = gate

    async def call(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        from persistence.core.aio import AwaitableStore
        if isinstance(self._aio, AwaitableStore):
            return await self._gate.run_in_executor(self._aio._store.executor, _complete_verb, fn, args, kwargs)
        self._gate.acquire()
        try:
            return await self._aio.call(fn, *args, **kwargs)
        finally:
            self._gate.release()

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._aio, name)
        if name.startswith("_"):
            return attr
        return _DrainedAwaitableRepository(attr, self._gate)


class _DrainedStore:
    """Thin store view whose ``.aio`` view counts executor work on ``gate``."""

    def __init__(self, store: Any, gate: DrainGate) -> None:
        self._store = store
        self._gate = gate

    @property
    def aio(self) -> Any:
        return _DrainedAwaitableStore(self._store.aio, self._gate)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


def wrap_store_aio(store: Any, gate: DrainGate) -> Any:
    """Return a view over ``store`` whose ``store.aio`` calls are counted on ``gate`` until their thread exits."""
    if isinstance(store, _DrainedStore) and store._gate is gate:
        return store
    return _DrainedStore(store, gate)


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
            logger.debug("Failed to close response store for %s", getattr(adapter, "name", "api_server"), exc_info=True)
    _close_run_idempotency_store(adapter)
    close_sessions = getattr(adapter, "_close_cached_session_dbs", None)
    if callable(close_sessions):
        close_sessions()


def _run_teardown(adapter, gate: DrainGate, memory_done: threading.Event, stores_done: threading.Event) -> None:
    try:
        memory_sessions = getattr(adapter, "_memory_sessions", None)
        if memory_sessions is not None:
            with suppress(Exception):
                memory_sessions.close_all()
        memory_done.set()
        gate.wait_idle()
        close_owned_stores(adapter)
    finally:
        memory_done.set()
        stores_done.set()


def _start_teardown(adapter, gate: DrainGate) -> tuple[threading.Event, threading.Event]:
    """Start the single cancellation-independent teardown thread for ``adapter`` once."""
    with gate._teardown_lock:
        if gate._teardown_events is not None:
            return gate._teardown_events
        memory_done, stores_done = threading.Event(), threading.Event()
        gate._teardown_events = (memory_done, stores_done)
    from agent.memory_provider import spawn_context_thread
    try:
        spawn_context_thread(
            _run_teardown, args=(adapter, gate, memory_done, stores_done), name="api-server-store-close"
        ).start()
    except BaseException:
        with gate._teardown_lock:
            gate._teardown_events = None
        memory_done.set()
        stores_done.set()
        raise
    return memory_done, stores_done


async def close_stores_after_drain(adapter) -> None:
    """Disconnect tail, once admission has stopped: one cancellation-independent teardown thread seals the
    memory-session registry, waits for ``adapter``'s own counted work to return, and closes ``adapter``'s owned
    stores. Past ``STORE_CLOSE_WAIT_S``, or when ``disconnect`` is cancelled, that thread finishes in the background."""
    gate = drain_gate(adapter)
    memory_done, stores_done = _start_teardown(adapter, gate)
    try:
        await asyncio.to_thread(memory_done.wait)
        if await asyncio.to_thread(gate.wait_idle, STORE_CLOSE_WAIT_S):
            await asyncio.to_thread(stores_done.wait)
    finally:
        if not stores_done.is_set():
            logger.info(
                "[%s] API server stores close once in-flight work finishes", getattr(adapter, "name", "api_server"))
