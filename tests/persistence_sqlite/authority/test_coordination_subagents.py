"""The SQLite subagent records (``resumable_subagents``): the table is created on every writable
open, and the records of a profile whose store was removed, which no write or read creates again."""

from __future__ import annotations

import sqlite3

from hermes_constants import get_hermes_home, profile_tombstone_path
from persistence.authority.subagents import SubagentState, SubagentWrite
from persistence.sqlite import SQLiteBackend, _holder
from persistence_assembly import open_persistence_reader
from tests.contracts._scopes import profile_scope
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


def test_an_owed_probe_opens_no_store_holder(backend, scope_a, monkeypatch):
    backend.open(scope_a).ready()
    opened = []
    init = _holder.StoreHolder.__init__
    monkeypatch.setattr(_holder.StoreHolder, "__init__", lambda self, *a, **k: (opened.append(1), init(self, *a, **k))[1])
    lazy = SQLiteBackend({scope_a.hermes_home_key: store_for(scope_a)})
    try:
        with open_persistence_reader(store_for(scope_a)) as reader:
            assert reader.coordination.has_owed_subagents() is False
        assert lazy.open(scope_a).coordination.has_owed_subagents() is False
    finally:
        lazy.close()
    assert not opened
