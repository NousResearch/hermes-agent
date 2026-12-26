"""A store written before ``turn_started_at`` existed: a writer adds the columns once, a reader answers ``None``."""

from __future__ import annotations

import sqlite3
from contextlib import closing

from persistence.conversation.sessions import SessionQuery, SessionWindow
from persistence_assembly import open_persistence, open_persistence_reader, open_store_admin, profile_scope
from tests.fixtures.storage_holder import omit_session_list_revision
from tests.fixtures.storage_seed import seed_admission, seed_messages, seed_session
from tests.persistence_sqlite.conftest import profile_home

_COLUMNS = (("sessions", "turn_started_at"), ("session_admissions", "started_at"))


def _previous_release_store():
    home = profile_home("old")
    with open_persistence(profile_scope(home=home), eager=True) as store:
        seed_session(store, "s", "cli")
        seed_messages(store, "s", {"role": "user", "content": "hi"})
        seed_admission(store, "s", "r", "started")
    with closing(sqlite3.connect(home / "state.db")) as conn:
        omit_session_list_revision(conn)
        conn.execute("DROP TRIGGER IF EXISTS sessions_turn_clock_end")
        for table, column in _COLUMNS:
            if column in _columns(conn, table):
                conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        conn.commit()
    return home


def _columns(conn, table):
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def test_a_reader_of_the_old_store_answers_none_and_changes_nothing():
    path = _previous_release_store() / "state.db"
    assert open_store_admin(path).schema_drift_reason() is None
    with open_persistence_reader(path, check_drift=True) as reader:
        reader.ready()
        assert reader.sessions.get("s").turn_started_at is None
        for compact in (False, True):
            page = reader.sessions.list_sessions(SessionQuery(), SessionWindow(limit=5), compact_rows=compact)
            assert [entry.session.turn_started_at for entry in page] == [None]
        [ref] = reader.sessions.live_listing_facts(["s"]).pending["s"]
        assert (ref.status, ref.started_at) == ("started", None)
        assert reader.admissions.get(admission_id=ref.admission_id).started_at is None
    with closing(sqlite3.connect(path)) as conn:
        assert not any(column in _columns(conn, table) for table, column in _COLUMNS)


def test_a_writer_adds_the_columns_once_and_then_times_turns():
    home = _previous_release_store()
    for _ in range(2):  # idempotent
        with open_persistence(profile_scope(home=home), eager=True) as store:
            # The turn started before the upgrade has no known start: unknown, not a made-up one.
            assert store.sessions.get("s").turn_started_at is None
    with closing(sqlite3.connect(home / "state.db")) as conn:
        assert all(_columns(conn, table).count(column) == 1 for table, column in _COLUMNS)
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.touch_activity("s", 200.0, turn_started_at=100.0)
        assert store.sessions.get("s").turn_started_at == 100.0
        store.sessions.end("s", "done")
        assert store.sessions.get("s").turn_started_at is None
