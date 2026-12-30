"""An ended session runs no turn, whichever end path closed it (main 6e15c2a9328's ``sessions_turn_clock_end``): v2
clears ``session_runtime.turn_started_at`` on every end write by the trigger ``sessions_turn_clock_end``.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from persistence import SessionId
from persistence.authority import runtime as rt
from tests.persistence_sqlite_v2.test_runtime_v2 import begin, local, mutate, raw
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # noqa: F401  (the fixture)

T0 = 1_790_000_000.0


def _clocked(store, sid: str) -> None:
    """A stored running clock on an open row, as a migrated store or a worker's heartbeat leaves it."""
    store.sessions.touch_activity(SessionId(sid), T0 + 1)
    raw(store, "UPDATE session_runtime SET turn_started_at = ? WHERE session_id = ?", (T0, sid))
    assert store.sessions.get(SessionId(sid)).turn_started_at == T0


def test_a_runtime_reset_stops_the_clock_of_the_session_it_ends(store):
    # REVIEW-R1 F1: the runtime's reset ends the parent through its own end statement.
    epoch = begin(store)
    sid = local(store)
    _clocked(store, sid)
    mutate(store, epoch, sid, rt.Reset())
    row = store.sessions.get(SessionId(sid))
    assert (row.end_reason, row.turn_started_at) == ("session_reset", None)


def test_an_end_write_leaves_other_sessions_and_open_rows_their_clocks(store):
    epoch = begin(store)
    ended, other = local(store), local(store, "create-2")
    _clocked(store, ended)
    _clocked(store, other)
    raw(store, "UPDATE sessions SET title = 'renamed' WHERE id = ?", (ended,))     # not an end: the clock stays
    assert store.sessions.get(SessionId(ended)).turn_started_at == T0
    mutate(store, epoch, ended, rt.Reset())
    assert store.sessions.get(SessionId(other)).turn_started_at == T0


def test_the_migrated_store_holds_the_trigger(migrated_state):
    with closing(sqlite3.connect(migrated_state)) as conn:
        [(body,)] = conn.execute("SELECT sql FROM sqlite_schema WHERE type = 'trigger' AND name = 'sessions_turn_clock_end'")
    assert "AFTER UPDATE OF ended_at ON sessions" in body and "SET turn_started_at = NULL" in body


@pytest.fixture
def migrated_state(tmp_path):
    from tests.persistence_sqlite_v2.migrate.conftest import legacy_home, stage

    return stage(legacy_home(tmp_path))[1].staged("state.db")
