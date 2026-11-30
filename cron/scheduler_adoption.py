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
while giving up at the window boundary would throw it away.
"""

from __future__ import annotations

import logging
import random
import sqlite3
import time

logger = logging.getLogger("cron.scheduler")

# Longest jittered pause between attempts; each attempt itself also waits out the ledger's
# busy timeout (``hermes_cli.sqlite_util.open_db``'s 5000 ms) before raising.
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
