"""Async-delegation ledger calls from the gateway loop, run on a worker thread (#146507).

Split out of ``gateway/run_notifications.py``. Every ledger op opens ``state.db`` under the module
``_DB_LOCK`` and waits out its 10 s busy timeout, so on the event loop a busy ``state.db`` freezes
every adapter heartbeat. Ops run on a daemon pool that keeps each caller's context, so the profile
scope that picked this ledger's ``state.db`` follows the hop, and an op wedged behind a held SQLite
lock cannot hold process exit open (the ledger already survives a crash mid-op: leases expire).

A submitted op is never abandoned: on a cancel the caller waits for it to land and settles what it
claimed before re-raising, so a cancelled delivery cannot leave a row claimed until its lease ends.
That wait is bounded: an op stuck behind a held SQLite lock (#160366) must not hold a cancelled
caller, and so gateway shutdown, forever. A claim that lands after the bound is deferred when it does.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Callable, Iterable, Optional

from agent.daemon_pool import DaemonThreadPoolExecutor
from gateway.run_shutdown import _log_suppressed

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")

Settle = Callable[[str, str, str], None]

_POOL = DaemonThreadPoolExecutor(max_workers=4, thread_name_prefix="delegation-ledger")


def _submit(fn: Callable[[], Any]) -> asyncio.Future:
    """Run ``fn`` on the ledger pool in the caller's context."""
    return asyncio.wrap_future(_POOL.submit(fn))

# How long a cancelled caller waits for its in-flight ledger op before leaving it to finish alone.
CANCEL_LAND_TIMEOUT_S = 5.0
# How long a watcher tick waits for the orphan sweep or the batch in delivery before draining on.
WATCHER_WAIT_S = 1.0
_NOT_LANDED = object()


async def _landed(future: asyncio.Future) -> Any:
    """The result of a worker op the caller was cancelled out of, once it lands; None if it raised,
    ``_NOT_LANDED`` if it is still running after ``CANCEL_LAND_TIMEOUT_S``."""
    try:
        return await asyncio.wait_for(asyncio.shield(future), CANCEL_LAND_TIMEOUT_S)
    except TimeoutError:
        logger.warning("Ledger op still running %.0fs after its caller was cancelled; not waiting for it",
                       CANCEL_LAND_TIMEOUT_S)
        return _NOT_LANDED
    except asyncio.CancelledError:
        raise
    # health: allow BLE001 -- the cancelled caller only needs to know whether the op claimed a row
    except Exception:
        logger.debug("Ledger op failed after its caller was cancelled", exc_info=True)
        return None


async def settle_claims(settle: Settle, ops: Iterable[tuple[str, str, str]]) -> None:
    """Run ``settle(kind, delegation_id, claim_id)`` for every op in one worker hop."""
    ops = [op for op in ops if op[2]]
    if not ops:
        return
    future = _submit(lambda: [settle(*op) for op in ops])
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        # Settling on the way out of a cancel (a finally after a stuck claim): wait only as long as a
        # cancelled caller would, once; the settle keeps running on the pool if it is stuck behind a lock.
        await _landed(future)
        return
    try:
        await asyncio.shield(future)
    except asyncio.CancelledError:
        await _landed(future)
        raise


async def claim(settle: Settle, fn: Callable[[], Any], delegation_id: str, claim_id: str = "") -> Any:
    """Run one ledger claim off the loop and return its result. Truthy means claimed; the claim id is
    ``claim_id``, else the result itself. A cancel while it runs defers a row it claimed (refunding the
    attempt: nothing was delivered), then re-raises."""
    late = _LateClaim(settle, delegation_id, claim_id)
    future = _submit(lambda: late.landed(fn()))
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        try:
            result = await _landed(future)
        except asyncio.CancelledError:
            result = _NOT_LANDED
        if result is _NOT_LANDED:
            # Stop waiting: the worker defers the claim itself when it lands, on its own thread and in
            # this caller's profile scope, so the defer needs no surviving event loop.
            late.give_up()
        elif result:
            await settle_claims(settle, [("defer", delegation_id, claim_id or str(result))])
        raise


class _LateClaim:
    """Hands a claim that lands after its cancelled caller stopped waiting to the worker that made
    it: whichever of ``landed`` and ``give_up`` runs second defers the row, exactly once."""

    def __init__(self, settle: Settle, delegation_id: str, claim_id: str):
        self._settle, self._delegation_id, self._claim_id = settle, delegation_id, claim_id
        self._lock = threading.Lock()
        self._result: Any = None
        self._landed = self._gave_up = self._deferred = False

    def landed(self, result: Any) -> Any:
        """Called on the worker thread with the claim's result; defers it if the caller gave up."""
        with self._lock:
            self._result, self._landed = result, True
            defer = self._take()
        if defer:
            self._settle("defer", self._delegation_id, self._claim_id or str(result))
        return result

    def give_up(self) -> None:
        """Called on the loop when the cancelled caller stops waiting; defers a claim already landed."""
        with self._lock:
            self._gave_up = True
            defer = self._take()
        if defer:
            from agent.memory_provider import spawn_context_thread  # health: allow PLC0415 -- keep memory_provider off the gateway import path
            spawn_context_thread(self._settle, args=("defer", self._delegation_id, self._claim_id or str(self._result)),
                                 name="ledger-late-defer").start()

    def _take(self) -> bool:
        if self._landed and self._gave_up and self._result and not self._deferred:
            self._deferred = True
            return True
        return False


# Watcher-side delivery, moved here with the off-loop ledger calls they drive.


async def claim_async_delegation_siblings(runner, deliverable) -> Optional[list[tuple[dict, str, str]]]:
    """Claim each sibling row this runner can take, as ``(evt, text, claim_id)``. A ledger error
    (``database is locked``) or a cancel defers the rows already claimed; an error returns None so
    the group retries, where a raise would strand them until their lease ends."""
    from agent.subagents import background as async_delegation
    claimed: list[tuple[dict, str, str]] = []
    complete = False
    try:
        for evt, synth_text in deliverable:
            claim_id = await claim(
                runner._settle_durable_claim,
                lambda evt=evt: async_delegation.claim_event_delivery(evt, f"gateway-batch:{id(runner)}"),
                str(evt.get("delegation_id") or ""),
            )
            # None: another consumer owns this row, so it never enters our text (no double-inject).
            if claim_id is not None:
                claimed.append((evt, synth_text, claim_id))
        complete = True
    # health: allow BLE001 -- ledger boundary: defer the claims already taken and retry the group
    except Exception:
        logger.warning("Could not claim an async-completion sibling; deferring the group", exc_info=True)
    finally:
        if not complete:
            await settle_claims(runner._settle_durable_claim, [
                ("defer", str(evt.get("delegation_id") or ""), claim_id) for evt, _text, claim_id in claimed])
    return claimed if complete else None


async def run_orphan_sweep(runner, monotonic: Callable[[], float]) -> None:
    """One best-effort orphan sweep on its own daemon thread; ``monotonic`` is the watcher's clock,
    so the next sweep's interval is measured on the same clock as the check that schedules it."""
    from agent.daemon_pool import DaemonThreadPoolExecutor
    # A stuck best-effort sweep must not hold asyncio.run() open at shutdown.
    executor = DaemonThreadPoolExecutor(max_workers=1, thread_name_prefix="orphan-sweep")
    try:
        with _log_suppressed(logging.DEBUG, "Orphaned async completion sweep failed: %s"):
            await asyncio.get_running_loop().run_in_executor(executor, runner._sweep_orphaned_completion_ledgers)
    finally:
        executor.shutdown(wait=False)
        runner._orphan_sweep_finished_at = monotonic()  # Leave time to drain before the next sweep.


def start_async_delivery(runner, async_events: list[dict], _pr, monotonic: Callable[[], float]) -> asyncio.Task:
    # Publish before yielding: a ready restart poll must see this batch even before its task starts.
    runner._async_notices_in_delivery = async_events
    task = asyncio.create_task(deliver_async_events(runner, async_events, _pr, monotonic))
    task.add_done_callback(lambda _: async_events.clear())  # also clears a batch cancelled before entry
    return task


async def deliver_async_events(runner, async_events: list[dict], _pr, monotonic: Callable[[], float]) -> None:
    """Group one drained batch of async completions by route and deliver each group; ``monotonic``
    is the watcher's clock, the one the retry backoff was stamped with."""
    groups: dict[tuple[str, ...], list[dict]] = {}
    with _log_suppressed(logging.DEBUG, "Async delegation delivery error: %s"):
        for evt in async_events:
            runner._enrich_async_delegation_routing(evt)
            groups.setdefault(runner._event_route_key(evt, runner._ASYNC_GROUP_KEY_FIELDS), []).append(evt)
        await deliver_async_delegation_groups(runner, groups, _pr, monotonic)


async def deliver_async_delegation_groups(runner, groups: dict, _pr, monotonic: Callable[[], float]) -> None:
    """Deliver each route group as one turn; a refused or failed group goes back on the queue."""
    from agent.subagents.background import is_interim_delegation_event
    sweep = getattr(runner, "_orphan_sweep_task", None)
    for group in groups.values():
        # Requeue durable groups without spending a retry while the sweep may hold the ledger lock.
        wait_for_sweep = sweep is not None and not sweep.done() and any(
            evt.get("delegation_id") and not is_interim_delegation_event(evt) for evt in group
        )
        if wait_for_sweep or any(evt.get("_watch_next_retry_at", 0) > monotonic() for evt in group):
            for evt in group:
                _pr.completion_queue.put(evt)
            continue
        try:
            delivered = await runner._deliver_async_delegation_group(group)
            if delivered is False:
                runner._back_off_refused_completions(group)
                for evt in group:
                    _pr.completion_queue.put(evt)
        except Exception as e:
            for evt in group:
                _pr.completion_queue.put(evt)
            logger.error("Async delegation injection error: %s", e, exc_info=True)
