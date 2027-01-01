"""The process's usage buffer.

``usage.queue_usage`` enqueues a row here instead of writing; its ``INSERT INTO usage`` rides in the next state.db write
transaction that flushes the buffer, or in its own transaction when a reader needs exact totals. The buffer is two-phase:
``flush_in_txn`` writes the rows inside the caller's open transaction and claims them, and only ``ack_committed`` (called
by the holder after that transaction's COMMIT) drops them; ``abort`` (the holder, after a rollback) returns them to the
queue in their original order, so a failed transaction loses nothing and a retry writes each row exactly once. A row the
schema refuses is logged and dropped alone: the rest of its batch and the caller's own writes go through.

Flushes run under the holder's state.db writer lock, which also covers the ack or abort, so at most one batch is claimed
at a time. A flush takes every row enqueued before it (for its session filter): an enqueue that returned before a flush
began is in that flush (the barrier).
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass
from operator import length_hint
from typing import Any, Callable, Mapping, Optional

from . import sql_registry

__all__ = ["USAGE_COLUMNS", "BatchToken", "UsageBuffer"]

logger = logging.getLogger("hermes_state")

#: The ``usage`` columns a buffered row may set; any other key is refused at enqueue.
USAGE_COLUMNS: tuple[str, ...] = (
    "session_id", "turn_id", "entry", "at", "model", "billing_provider", "billing_base_url", "billing_mode",
    "task", "api_calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
    "estimated_cost_usd", "actual_cost_usd", "cost_status", "cost_source", "pricing_version",
)
_DEFAULTS: dict[str, Any] = {
    "turn_id": None, "entry": "call", "model": None, "billing_provider": None,
    "billing_base_url": None, "billing_mode": None, "task": "", "api_calls": 1, "input_tokens": 0, "output_tokens": 0,
    "cache_read_tokens": 0, "cache_write_tokens": 0, "reasoning_tokens": 0, "estimated_cost_usd": None,
    "actual_cost_usd": None, "cost_status": None, "cost_source": None, "pricing_version": None,
}

# A buffered row can outlive its session or turn (deleted meanwhile): the row of a gone session is dropped and a gone
# turn is named as NULL, so a flush never fails the transaction it rides in on a foreign key.
_INSERT = sql_registry.declare(
    "usage.buffer.flush", "hot write",
    f"""INSERT INTO usage({', '.join(USAGE_COLUMNS)})
    SELECT :session_id, (SELECT id FROM turns WHERE id = :turn_id),
           :entry, :at, :model, :billing_provider, :billing_base_url, :billing_mode, :task, :api_calls, :input_tokens,
           :output_tokens, :cache_read_tokens, :cache_write_tokens, :reasoning_tokens, :estimated_cost_usd,
           :actual_cost_usd, :cost_status, :cost_source, :pricing_version
    WHERE EXISTS (SELECT 1 FROM sessions WHERE id = :session_id)""",
)

# Hot-path main-loop delta for an existing session with no explicit route: inherits the session's current model and
# billing route in the same single executemany statement; the provider and base URL come from one backward walk to
# the newest route-bearing row (``b``), taken only when either is not given.
_INSERT_INHERIT = sql_registry.declare(
    "usage.buffer.flush_inherit", "hot write",
    f"""INSERT INTO usage({', '.join(USAGE_COLUMNS)})
    SELECT :session_id, (SELECT id FROM turns WHERE id = :turn_id),
           :entry, :at,
           COALESCE(
               NULLIF(:model, ''),
               (SELECT p.model FROM messages m INDEXED BY messages_edits
                CROSS JOIN prefixes p ON p.sha256 = m.prefix_sha256
                WHERE m.session_id = :session_id AND m.kind != 'message' AND m.kind = 'prefix'
                ORDER BY m.seq DESC LIMIT 1)),
           COALESCE(NULLIF(:billing_provider, ''), b.billing_provider),
           COALESCE(NULLIF(:billing_base_url, ''), b.billing_base_url),
           COALESCE(
               NULLIF(:billing_mode, ''),
               (SELECT u.billing_mode FROM usage u INDEXED BY usage_session
                WHERE u.session_id = :session_id AND u.entry IN ('route', 'call') AND u.task = ''
                  AND u.billing_mode IS NOT NULL AND (u.entry = 'route' OR u.billing_mode != '')
                ORDER BY u.id DESC LIMIT 1)),
           :task, :api_calls, :input_tokens, :output_tokens, :cache_read_tokens, :cache_write_tokens,
           :reasoning_tokens, :estimated_cost_usd, :actual_cost_usd, :cost_status, :cost_source, :pricing_version
    FROM (SELECT NULL) LEFT JOIN usage b ON b.id = CASE
        WHEN NULLIF(:billing_provider, '') IS NULL OR NULLIF(:billing_base_url, '') IS NULL THEN (
            SELECT u.id FROM usage u INDEXED BY usage_session
            WHERE u.session_id = :session_id
              AND (u.entry = 'route' OR (u.entry = 'call' AND u.task = '' AND u.billing_provider IS NOT NULL))
            ORDER BY u.id DESC LIMIT 1) END
    WHERE EXISTS (SELECT 1 FROM sessions WHERE id = :session_id)""",
    reason="one constant row per buffered delta (the FROM subquery), its route row by rowid after one backward walk of "
           "the session's usage_session range stopped by LIMIT 1; its model from the session's newest prefix entry, a "
           "backward seek of messages_edits",
    expect="SEARCH b USING INTEGER PRIMARY KEY (rowid=?)",
)

_IS_RETIRED = sql_registry.declare(
    "usage.buffer.retired", "hot read",
    "SELECT EXISTS (SELECT 1 FROM receipts INDEXED BY p1_receipts_key "
    "WHERE key = 'retired_session:' || ?1 AND kind = 'retired_session')",
)


@dataclass(frozen=True, slots=True)
class BatchToken:
    """A batch of buffered rows: ``ids`` in enqueue order, ``rows`` the rows themselves. ``claimed`` is True for a
    flushed batch awaiting its ack or abort, False for a peek."""

    ids: tuple[int, ...]
    rows: tuple[Mapping[str, Any], ...]
    session_id: Optional[str]
    claimed: bool

    def __bool__(self) -> bool:
        return bool(self.ids)

    def __len__(self) -> int:
        return len(self.ids)


def _drop_refused(row: Mapping[str, Any], exc: sqlite3.IntegrityError) -> None:
    logger.warning("dropping a queued usage row the store refused (session=%s): %s", row["session_id"], exc)


def _insert_rows(conn: Any, sql: str, chunk: tuple[Mapping[str, Any], ...]) -> int:
    """Insert ``chunk`` with one ``executemany``, resumed after each row the schema refuses: SQLite undoes that row
    alone and keeps the ones before it. Returns how many rows the last run wrote."""
    rows = iter(chunk)
    while True:
        try:
            return conn.executemany(sql, rows).rowcount
        except sqlite3.IntegrityError as exc:
            _drop_refused(chunk[-1 - length_hint(rows)], exc)        # the last row taken from the iterator


def _apply_row(conn: Any, row: Mapping[str, Any], apply: Callable[[Any, Mapping[str, Any]], None]) -> None:
    """``apply(conn, row)``; the statements of a row the schema refuses are undone together."""
    conn.execute("SAVEPOINT usage_row")
    try:
        apply(conn, row)
    except sqlite3.IntegrityError as exc:
        conn.execute("ROLLBACK TO usage_row")
        _drop_refused(row, exc)
    conn.execute("RELEASE usage_row")


class UsageBuffer:
    """Thread-safe two-phase buffer of ``usage`` rows (see the module docstring)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next = 0
        self._rows: dict[int, dict[str, Any]] = {}   # insertion order is enqueue order
        self._modes: dict[int, tuple[bool, Optional[Callable[[Any, Mapping[str, Any]], None]]]] = {}
        self._claimed: set[int] = set()

    def enqueue(self, row: Mapping[str, Any], *, inherit: bool = False,
                apply: Optional[Callable[[Any, Mapping[str, Any]], None]] = None) -> None:
        """Queue one usage row; ``session_id`` and ``at`` are required, every other column defaults as the table does.
        ``inherit=True`` resolves missing main-loop route fields from the session in the batch INSERT; ``apply`` runs
        ``apply(conn, row)`` inside the flush transaction in enqueue order."""
        unknown = set(row) - set(USAGE_COLUMNS)
        if unknown:
            raise ValueError(f"unknown usage columns: {sorted(unknown)}")
        if not row.get("session_id") or row.get("at") is None:
            raise ValueError("a usage row needs session_id and at")
        full = {**_DEFAULTS, **row}
        with self._lock:
            self._next += 1
            self._rows[self._next] = full
            if inherit or apply is not None:
                self._modes[self._next] = (inherit, apply)

    def _select(self, session_id: Optional[str], through: Optional[int] = None) -> list[int]:
        return [i for i, r in self._rows.items()
                if i not in self._claimed and (session_id is None or r["session_id"] == session_id)
                and (through is None or i <= through)]

    def last_id(self) -> int:
        """The position of the newest row ever enqueued (0 before the first): rows at or below it were enqueued before
        this call returned."""
        with self._lock:
            return self._next

    def pending(self, session_id: Optional[str] = None, *, through: Optional[int] = None) -> int:
        """How many unclaimed rows are queued (for ``session_id`` only when given; at or below ``through`` when given)."""
        with self._lock:
            return len(self._select(session_id, through))

    def _claimed_count(self, session_id: Optional[str], through: Optional[int]) -> int:
        return sum(1 for i in self._claimed if (session_id is None or self._rows[i]["session_id"] == session_id)
                   and (through is None or i <= through))

    def in_flight(self, session_id: Optional[str] = None, *, through: Optional[int] = None) -> int:
        """How many rows a flush claimed whose transaction has not committed or rolled back yet (same filters)."""
        with self._lock:
            return self._claimed_count(session_id, through)

    def outstanding(self, session_id: Optional[str] = None, *, through: Optional[int] = None) -> tuple[int, int]:
        """``(pending, in_flight)`` read in one snapshot (same filters), so a batch moving between the two states is
        counted exactly once."""
        with self._lock:
            return len(self._select(session_id, through)), self._claimed_count(session_id, through)

    def __len__(self) -> int:
        return self.pending()

    def peek_batch(self, session_id: Optional[str] = None) -> BatchToken:
        """The rows a flush would write now, claiming nothing."""
        with self._lock:
            ids = self._select(session_id)
            return BatchToken(tuple(ids), tuple(dict(self._rows[i]) for i in ids), session_id, False)

    def flush_in_txn(self, conn: Any, *, session_id: Optional[str] = None) -> BatchToken:
        """Write every unclaimed row (of ``session_id`` when given) on ``conn``, which must be inside an open write
        transaction, and claim them until the holder acks or aborts the token. An empty buffer writes nothing."""
        if not conn.in_transaction:
            raise RuntimeError("flush_in_txn needs an open write transaction")
        with self._lock:
            ids = self._select(session_id)
            self._claimed.update(ids)
            rows = tuple(dict(self._rows[i]) for i in ids)
            modes = tuple(self._modes.get(i, (False, None)) for i in ids)
        token = BatchToken(tuple(ids), rows, session_id, True)
        if not ids:
            return token
        try:
            self._write_batch(conn, rows, modes)
        except BaseException:
            self.abort(token)
            raise
        return token

    @staticmethod
    def _write_batch(conn: Any, rows: tuple[Mapping[str, Any], ...],
                     modes: tuple[tuple[bool, Optional[Callable[[Any, Mapping[str, Any]], None]]], ...]) -> None:
        i, n = 0, len(rows)
        while i < n:
            inherit, apply = modes[i]
            if apply is not None:
                _apply_row(conn, rows[i], apply)
                i += 1
                continue
            j = i + 1
            while j < n and modes[j][1] is None and modes[j][0] is inherit:
                j += 1
            chunk = rows[i:j]
            written = _insert_rows(conn, _INSERT_INHERIT if inherit else _INSERT, chunk)
            if inherit and written < len(chunk):
                for sid in dict.fromkeys(r["session_id"] for r in chunk):
                    if conn.execute(_IS_RETIRED, (sid,)).fetchone()[0]:
                        logger.warning("dropping queued usage delta for retired session %s", sid)
            i = j

    def ack_committed(self, token: BatchToken) -> None:
        """Drop a flushed batch: its transaction committed. Only the holder calls this, after COMMIT."""
        if not token.claimed:
            raise ValueError("ack of a batch that was never flushed")
        with self._lock:
            for i in token.ids:
                self._claimed.discard(i)
                self._rows.pop(i, None)
                self._modes.pop(i, None)

    def abort(self, token: BatchToken) -> None:
        """Return a flushed batch to the queue: its transaction rolled back. Order is kept (rows keep their ids)."""
        if not token.claimed:
            return
        with self._lock:
            for i in token.ids:
                self._claimed.discard(i)
