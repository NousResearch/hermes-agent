"""The per-profile change queue: one row per changed item a watcher saw, plus each watcher's cursor.

Both tables live in the profile's ``cron/executions.db`` (the file the watchers' own run ledger and
incidents already use), so one transaction commits a tick's items AND its new cursor: a crash or a
failed insert leaves the old cursor in place and the next tick reads the same changes again, and the
``(account, item_id)`` key makes that re-read a no-op instead of a duplicate.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Iterator, Mapping, Optional, Sequence

from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now

__all__ = [
    "Change", "ChangeSource", "ChangeState", "QueuedChange",
    "commit_tick", "drain_changes", "list_changes", "read_cursor",
]

_lock = threading.RLock()


class ChangeSource(str, Enum):
    push = "push"
    pull = "pull"


class ChangeState(str, Enum):
    new = "new"
    drained = "drained"


@dataclass(frozen=True)
class Change:
    """One changed item as a watcher extracted it: ids and a few short fields, never a body."""

    app: str
    item_id: str
    kind: str
    summary: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class QueuedChange:
    account: str
    app: str
    item_id: str
    kind: str
    summary: Mapping[str, str]
    received_at: str
    source: ChangeSource
    state: ChangeState

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> QueuedChange:
        return cls(account=row["account"], app=row["app"], item_id=row["item_id"], kind=row["kind"],
                   summary=json.loads(row["summary"] or "{}"), received_at=row["received_at"],
                   source=ChangeSource(row["source"]), state=ChangeState(row["state"]))


def _db_path() -> Path:
    # Same file as cron.executions / cron.incidents (their test override included).
    from cron import executions

    return Path(executions.EXECUTIONS_FILE or (get_hermes_home().resolve() / "cron" / "executions.db"))


def _initialize_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS awareness_changes (
             account     TEXT NOT NULL,
             app         TEXT NOT NULL,
             item_id     TEXT NOT NULL,
             kind        TEXT NOT NULL,
             summary     TEXT NOT NULL DEFAULT '{}',
             received_at TEXT NOT NULL,
             source      TEXT NOT NULL,
             state       TEXT NOT NULL DEFAULT 'new',
             PRIMARY KEY (account, item_id)
           )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_awareness_changes_state ON awareness_changes(state)")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS awareness_cursors (
             account    TEXT PRIMARY KEY,
             cursor     TEXT NOT NULL,
             updated_at TEXT NOT NULL
           )""")


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    from cron.jobs import _ensure_cron_dir
    from hermes_cli.sqlite_util import open_db, transaction

    path = _db_path()
    _ensure_cron_dir(path.parent)
    conn = open_db(path, db_label="cron/executions.db", synchronous_full=True, initialize=_initialize_schema)
    with _lock, transaction(conn, immediate=True) as tx:
        yield tx


def read_cursor(account: str) -> Optional[str]:
    with _transaction() as conn:
        row = conn.execute("SELECT cursor FROM awareness_cursors WHERE account=?", (account,)).fetchone()
    return row["cursor"] if row is not None else None


def commit_tick(account: str, changes: Sequence[Change], cursor: Optional[str], *,
                source: ChangeSource = ChangeSource.pull) -> int:
    """Insert ``changes`` and then store ``cursor``, in ONE transaction; returns how many were new.

    An item already queued for this account is skipped (idempotent on ``(account, item_id)``). The
    cursor is written only after every insert succeeded; ``None`` leaves the stored cursor alone."""
    now = _hermes_now().isoformat()
    added = 0
    with _transaction() as conn:
        for change in changes:
            cur = conn.execute(
                """INSERT OR IGNORE INTO awareness_changes
                   (account, app, item_id, kind, summary, received_at, source, state)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'new')""",
                (account, change.app, change.item_id, change.kind,
                 json.dumps(dict(change.summary), ensure_ascii=False), now, source.value))
            added += cur.rowcount or 0
        if cursor is not None:
            conn.execute(
                """INSERT INTO awareness_cursors (account, cursor, updated_at) VALUES (?, ?, ?)
                   ON CONFLICT(account) DO UPDATE SET cursor=excluded.cursor, updated_at=excluded.updated_at""",
                (account, cursor, now))
    return added


def list_changes(state: Optional[ChangeState] = ChangeState.new, *, limit: int = 100) -> list[QueuedChange]:
    """Oldest first; ``state=None`` lists every row."""
    where, params = ("", ()) if state is None else (" WHERE state=?", (state.value,))
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT * FROM awareness_changes" + where + " ORDER BY received_at, rowid LIMIT ?",
            (*params, int(limit))).fetchall()
    return [QueuedChange.from_row(row) for row in rows]


def drain_changes(*, limit: int = 100) -> list[QueuedChange]:
    """Take the oldest ``new`` changes and mark them ``drained`` atomically: the seam the triage
    step consumes. Two drains never return the same row."""
    with _transaction() as conn:
        rows = conn.execute(
            "SELECT * FROM awareness_changes WHERE state='new' ORDER BY received_at, rowid LIMIT ?",
            (int(limit),)).fetchall()
        conn.executemany("UPDATE awareness_changes SET state='drained' WHERE account=? AND item_id=?",
                         [(row["account"], row["item_id"]) for row in rows])
    return [replace(QueuedChange.from_row(row), state=ChangeState.drained) for row in rows]

