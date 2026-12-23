"""Retry the restart-safe worker's adoption CAS through transient SQLite writer contention.

A batch-fire tick queues several ``synchronous=FULL`` commits on ``cron/executions.db``; a
worker whose adoption ``UPDATE`` waited past the ledger's busy timeout raised
``database is locked``, exited before acknowledging, and the occurrence was lost (#135487).

The fenced CAS in ``cron.executions.adopt_claimed_execution`` stays the only authority, so a
retry can never double-adopt: a row another process recovered or adopted meanwhile no longer
matches and returns ``None``, which is never retried. The budget is measured from this
worker's first attempt, not from the gateway's acknowledgement window: once that window
closes the gateway keeps waiting on the worker process and accepts its terminal row
(``scheduler._wait_for_external_cron_worker``), so a late adoption still runs the occurrence,
while giving up at the window boundary would throw it away. A retry that exhausts after the
window still reports as a dispatch failure: ``raise_if_never_adopted`` reads the ledger row.
"""

from __future__ import annotations

import logging
import random
import sqlite3
import time

logger = logging.getLogger("cron.scheduler")

# Longest jittered pause between attempts; each attempt itself also waits out the ledger's
# busy timeout (``cron.executions.LEDGER_BUSY_TIMEOUT_MS``) before raising, so the retry mostly
# covers contention SQLite reports without consulting its busy handler.
_MAX_BACKOFF_SECONDS = 2.0
_CONTENTION_CODES = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _is_contention(exc: sqlite3.OperationalError) -> bool:
    return (getattr(exc, "sqlite_errorcode", 0) & 0xFF) in _CONTENTION_CODES


def adopt_with_retry(execution_id: str):
    """``adopt_claimed_execution`` that retries SQLITE_BUSY/LOCKED for one handoff grace.

    Any other ``OperationalError`` (missing schema, I/O, corruption) surfaces at once. The
    last contention error is re-raised unchanged when the budget runs out, so the worker's
    startup diagnostic still names it.
    """
    # Late imports, following cron's convention for names a long-lived daemon may outlive.
    from cron.executions import HANDOFF_ADOPTION_GRACE_SECONDS, adopt_claimed_execution

    budget_ends = time.monotonic() + HANDOFF_ADOPTION_GRACE_SECONDS
    attempt = 0
    while True:
        try:
            return adopt_claimed_execution(execution_id)
        except sqlite3.OperationalError as exc:
            if not _is_contention(exc):
                raise
            # Equal jitter, so workers spawned on one tick that collided once do not retry
            # in lockstep and collide again.
            step = min(0.25 * (2 ** attempt), _MAX_BACKOFF_SECONDS)
            pause = random.uniform(step / 2, step)
            if time.monotonic() + pause >= budget_ends:
                raise
            if attempt == 0:
                logger.warning(
                    "Cron external worker: adopting execution %s hit SQLite contention (%s); "
                    "retrying for up to %.0fs", execution_id, exc, HANDOFF_ADOPTION_GRACE_SECONDS)
            attempt += 1
            time.sleep(pause)


class WorkerNeverAdoptedError(RuntimeError):
    """The worker exited while the durable row still held the gateway's pending handoff."""


def raise_if_never_adopted(record, returncode, stderr_tail: str) -> None:
    """Hand a dead worker's failure back to the dispatcher when it never adopted the row.

    Retrying adoption can outlast the gateway's acknowledgement window, so elapsed time
    cannot tell a run that never started from one whose owner died mid-run. The ledger can:
    adoption is the single ``claimed`` -> ``running`` CAS, and an exited process can no longer
    win it. A row still ``claimed`` with its handoff pending ran nothing, is still owned by
    the gateway, and must leave through the dispatch-failure lane that notifies the owner.
    """
    if record and record.get("status") == "claimed" and record.get("handoff_pending"):
        raise WorkerNeverAdoptedError(
            f"cron external worker exited before ownership acknowledgement "
            f"(exit {returncode}){stderr_tail}")
