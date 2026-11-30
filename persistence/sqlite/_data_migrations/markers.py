"""Outcome markers for the best-effort DATA backfills in ``_run_data_migrations``.

``_run_data_migrations`` stamps ``schema_version`` at the end whether or not each best-effort
backfill ran, so a ``current_version < N`` gate alone runs a backfill exactly once. When a
sibling process held the write lock at that instant (schema init runs on a 1s-timeout
connection), the backfill was swallowed and the version moved on: the one-time data was lost
for the life of the database. Each backfill therefore records its outcome in ``state_meta``:

- ``done``    -- settled; from here the version gate alone decides.
- ``skipped`` -- lock contention only; RETRIED on the next open even though the version moved on.
- absent      -- no record (any store predating these markers); the version gate rules, so a
  store that migrated cleanly long ago is not re-run.

If the marker write itself contends, the lock error propagates and
``StoreHolder._connect_and_init_with_lock_patience`` retries the whole open before the stamp.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Callable, Optional

from storage_errors import is_sqlite_lock_error

# Pre-split logger identity so log filtering/capture is unchanged.
logger = logging.getLogger("hermes_state")

DATA_MIGRATION_V16_DELEGATE_TAGGING = "data_migration_v16_delegate_tagging"
DATA_MIGRATION_V18_GATEWAY_METADATA = "data_migration_v18_gateway_metadata"
DATA_MIGRATION_V20_USAGE_SEED = "data_migration_v20_usage_seed"
DATA_MIGRATION_V25_PROMPT_DEDUPE = "data_migration_v25_prompt_dedupe"
DATA_MIGRATION_V33_SUBAGENT_RETAG = "data_migration_v33_subagent_retag"

_STATUS_DONE = "done"
_STATUS_SKIPPED = "skipped"
_MARKER_UPSERT_SQL = (
    "INSERT INTO state_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value"
)


def data_migration_owed(cursor: sqlite3.Cursor, key: str, current_version: int, version: int) -> bool:
    """True when the backfill behind *key* (introduced at schema *version*) still has work to do."""
    row = cursor.execute("SELECT value FROM state_meta WHERE key = ? LIMIT 1", (key,)).fetchone()
    status = None if row is None else row[0]
    if status == _STATUS_DONE:
        return False
    if status == _STATUS_SKIPPED:
        return True
    return current_version < version


def settle_data_migration(cursor: sqlite3.Cursor, key: str, deferred: Optional[BaseException]) -> None:
    """Record how a backfill ended: *deferred* is the error that stopped it, None when it completed.

    Contention is ``skipped`` so the next open retries it. Anything else is ``done``: a capability
    this SQLite build lacks (no JSON1 ``json_set``) can never succeed here, and retrying it on
    every open would buy nothing.
    """
    status = _STATUS_DONE
    if deferred is not None:
        if is_sqlite_lock_error(deferred):
            status = _STATUS_SKIPPED
            logger.warning(
                "Data migration %s deferred after contention (%s): a sibling process held the state.db "
                "write lock, so it is NOT marked complete and retries on the next open.", key, deferred,
            )
        else:
            logger.debug("Data migration %s skipped on this runtime: %s", key, deferred)
    cursor.execute(_MARKER_UPSERT_SQL, (key, status))


def _attempt(backfill: Callable[[], object], swallow: tuple[type[BaseException], ...]) -> Optional[BaseException]:
    try:
        result = backfill()
    except swallow as exc:
        return exc
    return result if isinstance(result, BaseException) else None


def run_best_effort_backfill(
    cursor: sqlite3.Cursor, key: str, current_version: int, version: int,
    backfill: Callable[[], object], *,
    swallow: tuple[type[BaseException], ...] = (sqlite3.OperationalError,),
) -> None:
    """Run *backfill* when it is owed and record its outcome. *backfill* may return the error that
    paused it part-way (a resumable loop) instead of raising; any other return value means it
    completed. A raised *swallow* error is recorded the same way; anything else propagates.

    A contended attempt is retried once right after its ``skipped`` marker lands: that write just
    waited out the sibling's lock, so the data usually lands in this open rather than the next."""
    if not data_migration_owed(cursor, key, current_version, version):
        return
    for _ in range(2):
        deferred = _attempt(backfill, swallow)
        settle_data_migration(cursor, key, deferred)
        if deferred is None or not is_sqlite_lock_error(deferred):
            return


__all__ = [
    "DATA_MIGRATION_V16_DELEGATE_TAGGING",
    "DATA_MIGRATION_V18_GATEWAY_METADATA",
    "DATA_MIGRATION_V20_USAGE_SEED",
    "DATA_MIGRATION_V25_PROMPT_DEDUPE",
    "DATA_MIGRATION_V33_SUBAGENT_RETAG",
    "data_migration_owed",
    "run_best_effort_backfill",
    "settle_data_migration",
]
