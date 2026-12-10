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
import contextvars
import logging
import threading
from typing import Any, Callable, Iterable

from agent.daemon_pool import DaemonThreadPoolExecutor

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")

Settle = Callable[[str, str, str], None]

_POOL = DaemonThreadPoolExecutor(max_workers=4, thread_name_prefix="delegation-ledger")


def _submit(fn: Callable[[], Any]) -> asyncio.Future:
    """Run ``fn`` on the ledger pool in the caller's context."""
    return asyncio.wrap_future(_POOL.submit(fn))

# How long a cancelled caller waits for its in-flight ledger op before leaving it to finish alone.
CANCEL_LAND_TIMEOUT_S = 5.0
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
    try:
        if task is not None and task.cancelling():
            # Settling on the way out of a cancel (a finally after a stuck claim): wait only as long as a
            # cancelled caller would; the settle keeps running on the pool if it is stuck behind a lock.
            await _landed(future)
        else:
            await asyncio.shield(future)
    except asyncio.CancelledError:
        await _landed(future)
        raise


async def claim(settle: Settle, fn: Callable[[], Any], delegation_id: str, claim_id: str = "") -> Any:
    """Run one ledger claim off the loop and return its result. Truthy means claimed; the claim id is
    ``claim_id``, else the result itself. A cancel while it runs defers a row it claimed (refunding the
    attempt: nothing was delivered), then re-raises."""
    future = _submit(fn)
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        # The callback is registered before any further await, so a second cancel during the wait below
        # cannot skip it. It defers a claim only once this caller has stopped waiting; a claim that lands
        # while the caller still waits is settled here instead. ctx is the profile scope that picked this
        # ledger, so the defer reaches the same state.db.
        ctx, state = contextvars.copy_context(), {"gave_up": False, "deferred": False}

        def defer_once(_f=None):
            if state["gave_up"] and future.done() and not state["deferred"]:
                state["deferred"] = True
                _defer_late_claim(ctx, settle, future, delegation_id, claim_id)

        future.add_done_callback(defer_once)
        try:
            result = await _landed(future)
        except asyncio.CancelledError:
            result = _NOT_LANDED
        if result is _NOT_LANDED:
            state["gave_up"] = True
            defer_once()  # covers a claim that landed after the wait ended but before the flag was set
        elif result:
            await settle_claims(settle, [("defer", delegation_id, claim_id or str(result))])
        raise


def _defer_late_claim(ctx: contextvars.Context, settle: Settle, future: asyncio.Future, delegation_id: str,
                      claim_id: str) -> None:
    """Defer a claim that landed after its cancelled caller stopped waiting, off the loop and in the
    caller's context, so the defer reaches the same profile's ledger as the claim."""
    if future.cancelled() or future.exception() is not None or not (result := future.result()):
        return
    threading.Thread(target=ctx.run, args=(settle, "defer", delegation_id, claim_id or str(result)),
                     name="ledger-late-defer", daemon=True).start()
