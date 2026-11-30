"""Shared seeding, row reads and write-tracing for ``gateway_routing`` tests.

Lifted out of the private near-copies the convoy/GC unit tests carried: the
``_TracingHolder`` instrument from ``test_routing_replace_diff.py`` and the
``_seed`` / ``_rows`` / ``_entry`` / ``_sessions`` copies across the routing
tests. Direct seeding stays the only way to place a row with a chosen
``updated_at`` — what the GC age-gate and the diff-replace churn proofs key on
— or one the save-time fence would refuse, so the verb lives once, here.

Every helper takes the storage-interface handle; seeding and reads run on a
second connection to the same file, exactly as another process would, so no
repository verb can shade the row state under test.
"""

from __future__ import annotations

import json
import sqlite3

from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence_assembly import store_location


def entry_json(session_id: str, **extra) -> str:
    return json.dumps({"session_id": session_id, **extra})


def conn(store) -> sqlite3.Connection:
    location = store_location(store.scope)
    assert location is not None  # the opened handle created the file
    out = sqlite3.connect(location)
    out.execute("PRAGMA busy_timeout = 5000")
    return out


def seed(store, values) -> None:
    """Direct ``INSERT`` seed: the only way to place a row with a chosen ``updated_at``,
    or one the save-time fence would refuse."""
    with conn(store) as db:
        db.executemany("INSERT INTO gateway_routing VALUES (?, ?, ?, ?)", values)


def read_rows(store) -> list[tuple]:
    """Every routing row as ``(scope, session_key, entry_json, updated_at)``, in that order."""
    with conn(store) as db:
        return [tuple(row) for row in db.execute(
            "SELECT scope, session_key, entry_json, updated_at FROM gateway_routing "
            "ORDER BY scope, session_key")]


def sessions(store, *ids: str) -> None:
    for sid in ids:
        store.sessions.create(NewSession(session_id=SessionId(sid), source="local"))


class TracingHolder:
    """Wraps the store holder's ``_execute_write`` so every verb's statements and their row
    counts are recorded — the churn instrument the convoy incident demands (no table-clearing
    DELETE, inserts only for changed rows)."""

    def __init__(self, store) -> None:
        self._holder = store.routing._store.holder()
        self.statements: list[tuple[str, int]] = []
        self._real = self._holder._execute_write

    def __enter__(self):
        holder = self._holder
        recorder = self._record

        def _traced(fn, **kwargs):
            def _wrapped(conn):
                return fn(_Conn(conn, recorder))
            return self._real(_wrapped, **kwargs)
        holder._execute_write = _traced
        return self

    def __exit__(self, *exc):
        self._holder._execute_write = self._real
        return False

    def _record(self, sql, rows):
        self.statements.append((" ".join(sql.split()), rows))


class _Conn:
    """Statement recorder over the write connection: ``execute`` passes one statement through,
    ``executemany`` records its parameter-row count (the churn measure)."""

    def __init__(self, conn, record) -> None:
        self._conn = conn
        self._record = record

    def execute(self, sql, params=()):
        self._record(sql, 1)
        return self._conn.execute(sql, params)

    def executemany(self, sql, seq):
        rows = list(seq)  # generators must not be spent by the recorder
        self._record(sql, len(rows))
        return self._conn.executemany(sql, rows)

    def __getattr__(self, name):
        return getattr(self._conn, name)
