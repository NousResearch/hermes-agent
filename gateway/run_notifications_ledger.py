"""Async-delegation ledger calls from the gateway loop, run on a worker thread (#146507).

Split out of ``gateway/run_notifications.py``. Every ledger op opens ``state.db`` under the module
``_DB_LOCK`` and waits out the store's busy timeout and write retries, so on the event loop a busy
``state.db`` freezes every adapter heartbeat. Ops run on a daemon pool that keeps each caller's context, so the profile
scope that picked this ledger's ``state.db`` follows the hop, and an op wedged behind a held SQLite
lock (#160366) cannot hold process exit open (the ledger already survives a crash mid-op: leases
expire).

While the process runs, a cancelled caller never leaves a row claimed (a claim still stuck at exit
expires with its lease). A claim hands its cleanup to the worker that makes it:
whenever the claim lands, a cancelled caller's row is deferred (refunding the attempt: nothing was
delivered). A settle on the way out of a cancel is waited for at most ``CANCEL_LAND_TIMEOUT_S`` and
then finishes on the pool. Shutdown counts every op still on the pool through :func:`quiesce` and
keeps ``state.db`` open while one runs.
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

# Durable async-delegation claim transitions: kind -> (agent.subagents.background function, failure log).
_DURABLE_CLAIM_OPS = {
    "drop": ("drop_completion_delivery", "Could not drop durable completion claim"),
    "release": ("release_completion_delivery", "Could not release durable completion claim"),
    "defer": ("defer_completion_delivery", "Could not defer unadmitted completion claim"),
    "complete": ("complete_completion_delivery", "Could not acknowledge durable completion claim"),
}


def settle_one(_ad: Any, kind: str, delegation_id: str, claim_id: str) -> None:
    fn_name, fail_msg = _DURABLE_CLAIM_OPS["drop" if kind == "drop_boundary" else kind]
    try:
        if kind in {"drop", "drop_boundary"}:
            _ad.drop_completion_delivery(delegation_id, claim_id,
                                         reason="user_boundary" if kind == "drop_boundary" else "owner_lost")
        else:
            getattr(_ad, fn_name)(delegation_id, claim_id)
    except Exception:
        logger.log(logging.WARNING if kind == "complete" else logging.DEBUG, fail_msg, exc_info=True)


Settle = Callable[[str, str, str], None]

_POOL = DaemonThreadPoolExecutor(max_workers=4, thread_name_prefix="delegation-ledger")
# One thread for the best-effort orphan sweep, which runs one at a time.
_SWEEP_POOL = DaemonThreadPoolExecutor(max_workers=1, thread_name_prefix="orphan-sweep")
_inflight = 0
_inflight_changed = threading.Condition()

# How long a cancelled caller waits for its in-flight settle before leaving it to finish alone.
CANCEL_LAND_TIMEOUT_S = 5.0
# How long a watcher tick waits for the orphan sweep or the batch in delivery before draining on.
WATCHER_WAIT_S = 1.0


def _op_done(_future: Any = None) -> None:
    global _inflight
    with _inflight_changed:
        _inflight -= 1
        _inflight_changed.notify_all()


def _submit_op(fn: Callable[[], Any], pool: DaemonThreadPoolExecutor = _POOL):
    """Run ``fn`` on a ledger pool in the caller's context; the concurrent future. :func:`quiesce`
    counts it from submission until the future is done, which includes a cancel before it ran."""
    global _inflight
    with _inflight_changed:
        _inflight += 1
    try:
        future = pool.submit(fn)
    except BaseException:
        _op_done()
        raise
    future.add_done_callback(_op_done)
    return future


def _submit(fn: Callable[[], Any]) -> asyncio.Future:
    return asyncio.wrap_future(_submit_op(fn))


def quiesce(timeout: float) -> int:
    """Wait up to ``timeout`` seconds for every submitted ledger op (claims, settles, late defers,
    the orphan sweep) to return; the number still running. Shutdown calls this before it closes
    ``state.db``: these ops write through the profile's shared store writer."""
    with _inflight_changed:
        _inflight_changed.wait_for(lambda: _inflight == 0, timeout=max(0.0, timeout))
        return _inflight


async def _landed(future: asyncio.Future) -> None:
    """Wait for a settle the caller was cancelled out of, for at most ``CANCEL_LAND_TIMEOUT_S``."""
    try:
        await asyncio.wait_for(asyncio.shield(future), CANCEL_LAND_TIMEOUT_S)
    except TimeoutError:
        logger.warning("Ledger settle still running %.0fs after its caller was cancelled; not waiting for it",
                       CANCEL_LAND_TIMEOUT_S)
    except asyncio.CancelledError:
        raise
    # health: allow BLE001 -- the cancelled caller is already unwinding; the failure is logged at DEBUG
    except Exception:
        logger.debug("Ledger settle failed after its caller was cancelled", exc_info=True)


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


async def claim(settle: Settle, fn: Callable[[], Optional[str]], delegation_id: str) -> Optional[str]:
    """Run one ledger claim off the loop: ``fn`` returns the claim id it holds, or None. A cancel while
    it runs re-raises at once and leaves the claim to its worker, which defers it when it lands."""
    late = _LateClaim(settle, delegation_id)
    future = _submit(lambda: late.landed(fn()))
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        late.give_up()
        raise


class _LateClaim:
    """Hands a claim whose caller was cancelled to the worker that makes it: whichever of ``landed``
    and ``give_up`` runs second defers the row, exactly once, in the caller's profile scope."""

    def __init__(self, settle: Settle, delegation_id: str):
        self._settle, self._delegation_id = settle, delegation_id
        self._lock = threading.Lock()
        self._claim_id: Optional[str] = None
        self._landed = self._gave_up = self._deferred = False

    def landed(self, claim_id: Optional[str]) -> Optional[str]:
        """Called on the worker thread with the claim's result; defers it if the caller gave up."""
        with self._lock:
            self._claim_id, self._landed = claim_id, True
            defer = self._take()
        if defer:
            self._settle("defer", self._delegation_id, claim_id or "")
        return claim_id

    def give_up(self) -> None:
        """Called on the loop when the caller is cancelled; defers a claim that already landed."""
        with self._lock:
            self._gave_up = True
            defer = self._take()
        if defer:
            _submit_op(lambda: self._settle("defer", self._delegation_id, self._claim_id or ""))

    def _take(self) -> bool:
        if self._landed and self._gave_up and self._claim_id and not self._deferred:
            self._deferred = True
            return True
        return False


# Watcher-side delivery, moved here with the off-loop ledger calls they drive.


async def claim_async_delegation_siblings(runner, deliverable) -> Optional[list[tuple[dict, str, str]]]:
    """Claim each sibling row this runner can take, as ``(evt, text, claim_id)``. A ledger error
    (``database is locked``) or a cancel defers the rows already claimed; an error returns None so
    the group retries."""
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
    """One best-effort orphan sweep on the sweep pool's daemon thread (a stuck sweep must not hold
    ``asyncio.run()`` open at shutdown); ``monotonic`` is the watcher's clock, so the next sweep's
    interval is measured on the same clock as the check that schedules it."""
    try:
        await asyncio.wrap_future(_submit_op(runner._sweep_orphaned_completion_ledgers, _SWEEP_POOL))
    finally:
        runner._orphan_sweep_finished_at = monotonic()  # Leave time to drain before the next sweep.


def start_async_delivery(runner, async_events: list[dict], _pr, monotonic: Callable[[], float]) -> asyncio.Task:
    """Deliver a batch drained with ``awaiting.take_ready`` on a new task; its holds end when the task does."""
    # Publish before yielding: a ready restart poll must see this batch even before its task starts.
    runner._async_notices_in_delivery = async_events
    batch = list(async_events)
    task = asyncio.create_task(deliver_async_events(runner, async_events, _pr, monotonic))

    def finished(_task: asyncio.Task) -> None:  # also runs for a batch cancelled before entry
        from agent.completion_notices.awaiting import release
        async_events.clear()
        release(batch)
    task.add_done_callback(finished)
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
