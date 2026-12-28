"""The SQLite subagent records (``resumable_subagents``): the table is created on every writable
open, and the records of a profile whose store was removed, which no write or read creates again."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from hermes_constants import get_hermes_home, profile_tombstone_path
from persistence import CorruptStoreError
from persistence.authority.subagents import SubagentState, SubagentWrite
from persistence.sqlite import SQLiteBackend
from tests.contracts._scopes import profile_scope
from tests.contracts.authority.test_delegation_ledger_contract import complete, dispatch
from tests.persistence_sqlite.conftest import store_for


def _columns(conn: sqlite3.Connection) -> list[tuple]:
    return [tuple(row) for row in conn.execute("PRAGMA table_info('resumable_subagents')")]


def test_a_removed_profiles_records_are_never_created_again():
    removed = profile_scope("removed")
    home = get_hermes_home() / "profiles" / removed.name
    tomb = profile_tombstone_path(home)
    tomb.parent.mkdir(parents=True, exist_ok=True)
    tomb.write_text("deleted")
    backend = SQLiteBackend({removed.hermes_home_key: home / "state.db"})
    try:
        coord = backend.open(removed).coordination
        record = SubagentWrite(state=SubagentState.RUNNING, pinned=True, stop_cause=None, owner_pid=1,
                               owner_started_at=1, document={"goal": "g"}, expires_at=None)
        # A late write answers as a write that did nothing; the reads answer no row; none creates the profile.
        assert coord.put_subagent(subagent_id="sa", write=record, expected=None) is False
        assert coord.checkpoint_subagent(subagent_id="sa", cwd="/w", repo_baselines={}) is False
        assert coord.mark_subagents_gateway_shutdown(owner_pid=1) == 0
        assert coord.supersede_subagents_for_session(note="n", session_key="sk") == 0
        assert coord.get_subagent(subagent_id="sa") is None
        assert coord.list_pinned_subagents(max_resumable=5) == ()
        assert coord.has_owed_subagents() is False
        assert not home.exists()
    finally:
        backend.close()


def test_a_store_without_the_table_gains_it_on_open(backend, scope_a):
    backend.open(scope_a).ready()
    path = store_for(scope_a)
    backend.close()
    with sqlite3.connect(path) as conn:
        columns = _columns(conn)
        conn.execute("DROP TABLE resumable_subagents")
    reopened = SQLiteBackend({scope_a.hermes_home_key: path})
    try:
        reopened.open(scope_a).ready()
        with sqlite3.connect(path) as conn:
            assert columns and _columns(conn) == columns
    finally:
        reopened.close()


@pytest.mark.parametrize("column", ["task_json", "result_json"])
def test_a_malformed_delegation_route_is_store_corruption(backend, scope_a, column):
    """The scheduler reads the route to report a child: it must see a store error, not a JSON one (#177884)."""
    coord = backend.open(scope_a).coordination
    unit = dispatch(coord, "unit")
    complete(coord, unit)
    assert coord.get_delegation_route(delegation_id=unit).result == {"status": "completed"}
    with closing(sqlite3.connect(store_for(scope_a))) as conn, conn:
        conn.execute(f"UPDATE async_delegations SET {column}='{{bad' WHERE delegation_id=?", (str(unit),))

    with pytest.raises(CorruptStoreError, match=column):
        coord.get_delegation_route(delegation_id=unit)
