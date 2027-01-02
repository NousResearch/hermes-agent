"""The SQLite subagent records (``resumable_subagents``): the table is created on every writable
open, and the records of a profile whose store was removed, which no write or read creates again."""

from __future__ import annotations

import sqlite3

import pytest

from hermes_constants import get_hermes_home, profile_tombstone_path
from persistence import CorruptStoreError
from persistence.authority.subagents import SubagentState, SubagentWrite
from persistence.sqlite import SQLiteBackend
from tests.contracts._scopes import profile_scope
from tests.persistence_sqlite.conftest import store_for


def _columns(conn: sqlite3.Connection) -> list[tuple]:
    return [tuple(row) for row in conn.execute("PRAGMA table_info('resumable_subagents')")]


@pytest.mark.parametrize("read", ["get", "inflight", "pinned"])
def test_malformed_subagent_record_raises_corrupt_store(backend, scope_a, read):
    coord = backend.open(scope_a).coordination
    record = SubagentWrite(state=SubagentState.RUNNING, pinned=True, stop_cause=None, owner_pid=1,
                           owner_started_at=1, document={"goal": "g"}, expires_at=None)
    assert coord.put_subagent(subagent_id="sa", write=record, expected=None)
    with sqlite3.connect(store_for(scope_a)) as conn:
        conn.execute("UPDATE resumable_subagents SET record_json=? WHERE subagent_id='sa'", ("{bad",))

    with pytest.raises(CorruptStoreError):
        if read == "get":
            coord.get_subagent(subagent_id="sa")
        elif read == "inflight":
            coord.list_inflight_subagents()
        else:
            coord.list_pinned_subagents(max_resumable=5)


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
