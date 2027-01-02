"""A store written before ``turn_started_at`` and ``last_completed_at`` existed: a writer adds the columns
once (and derives the reply clock, also once), a read-only reader answers ``None``."""

from __future__ import annotations

import sqlite3
from contextlib import closing

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionQuery, SessionWindow
from persistence.sqlite._schema import LAST_COMPLETED_BACKFILL_KEY
from persistence_assembly import open_persistence, open_persistence_reader, open_store_admin, profile_scope
from tests.fixtures.storage_holder import omit_session_list_revision
from tests.fixtures.storage_seed import seed_admission, seed_messages, seed_session
from tests.persistence_sqlite.conftest import profile_home

_COLUMNS = (("sessions", "turn_started_at"), ("sessions", "last_completed_at"),
            ("session_admissions", "started_at"))


def _previous_release_store(rotated=False):
    home = profile_home("old")
    with open_persistence(profile_scope(home=home), eager=True) as store:
        seed_session(store, "s", "cli")
        seed_messages(store, "s", {"role": "user", "content": "hi"},
                      {"role": "assistant", "content": "done", "finish_reason": "stop"})
        seed_admission(store, "s", "r", "started")
        if rotated:
            store.lineage.publish_compression_child(
                SessionId("s"), NewSession(session_id=SessionId("tip"), source="cli", parent_session_id=SessionId("s")),
                [NewMessage(role="user", content="summary")], require_compression_lease=False)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        omit_session_list_revision(conn)
        conn.execute("DROP TRIGGER IF EXISTS sessions_turn_clock_end")
        # A store from the previous release never recorded the reply clock's backfill either.
        conn.execute("DELETE FROM state_meta WHERE key = ?", (LAST_COMPLETED_BACKFILL_KEY,))
        for table, column in _COLUMNS:
            if column in _columns(conn, table):
                conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        conn.commit()
    return home


def _columns(conn, table):
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def _reply_stamp(home):
    with closing(sqlite3.connect(home / "state.db")) as conn:
        return conn.execute("SELECT timestamp FROM messages WHERE role = 'assistant'").fetchone()[0]


def test_a_reader_of_the_old_store_answers_none_and_changes_nothing():
    path = _previous_release_store() / "state.db"
    assert open_store_admin(path).schema_drift_reason() is None
    with open_persistence_reader(path, check_drift=True) as reader:
        reader.ready()
        assert reader.sessions.get("s").turn_started_at is None
        for compact in (False, True):
            page = reader.sessions.list_sessions(SessionQuery(), SessionWindow(limit=5), compact_rows=compact)
            assert [entry.session.turn_started_at for entry in page] == [None]
            # No reply recency, and no compression-chain walk to guess one.
            assert [entry.as_list_row()["last_completed_at"] for entry in page] == [None]
        [ref] = reader.sessions.live_listing_facts(["s"]).pending["s"]
        assert (ref.status, ref.started_at) == ("started", None)
        assert reader.admissions.get(admission_id=ref.admission_id).started_at is None
    with closing(sqlite3.connect(path)) as conn:
        assert not any(column in _columns(conn, table) for table, column in _COLUMNS)


def test_a_reader_of_the_old_store_lists_and_exports_a_rotated_conversation():
    with open_persistence_reader(_previous_release_store(rotated=True) / "state.db", check_drift=True) as reader:
        for compact in (False, True):
            [entry] = reader.sessions.list_sessions(SessionQuery(), SessionWindow(limit=5), compact_rows=compact)
            assert (entry.session.session_id, entry.session.turn_started_at) == ("tip", None)
        assert [e.session.turn_started_at for e in reader.maintenance.export_session_lineage("s").segments] == [None, None]
        assert [e.session.turn_started_at for e in reader.maintenance.export_all()] == [None, None]


def test_the_compact_columns_name_each_column_once_and_null_only_a_missing_one():
    from persistence.sqlite.conversation._store import portability
    from tests.fixtures.storage_holder import raw_holder

    home = _previous_release_store()
    with open_persistence_reader(home / "state.db", check_drift=True) as reader:
        old = portability._listing_session_cols(raw_holder(reader), compact=True).split(", ")
    with open_persistence(profile_scope(home=home), eager=True) as store:
        current = portability._listing_session_cols(raw_holder(store), compact=True).split(", ")
    assert portability._session_compact_col_names == tuple(col.removeprefix("s.") for col in current)
    missing = {"s.turn_started_at", "s.last_completed_at"}
    assert old == [col.replace("s.", "NULL AS ", 1) if col in missing else col for col in current]


def test_a_writer_adds_the_columns_once_and_then_times_turns():
    home = _previous_release_store()
    reply_at = _reply_stamp(home)
    for _ in range(2):  # idempotent
        with open_persistence(profile_scope(home=home), eager=True) as store:
            # The turn started before the upgrade has no known start: unknown, not a made-up one.
            assert store.sessions.get("s").turn_started_at is None
            # v36 derived the reply clock of the rows written before the column existed, exactly once.
            assert store.sessions.summary("s").as_list_row()["last_completed_at"] == reply_at
    with closing(sqlite3.connect(home / "state.db")) as conn:
        assert all(_columns(conn, table).count(column) == 1 for table, column in _COLUMNS)
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.touch_activity("s", 200.0, turn_started_at=100.0)
        assert store.sessions.get("s").turn_started_at == 100.0
        store.sessions.end("s", "done")
        assert store.sessions.get("s").turn_started_at is None
