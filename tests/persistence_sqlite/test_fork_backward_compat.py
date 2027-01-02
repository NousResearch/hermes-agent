"""A store the previous release could have written (same schema version, no ``label``/``branch_summary`` columns)
opens read-only without drift, upgrades in place on a writable open, and keeps every projection unchanged.
Every path sits under the test's HERMES_HOME; never ``~/.hermes``."""

from contextlib import closing
from dataclasses import asdict
import sqlite3

from persistence import SessionId
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession, SessionOrder, SessionQuery, SessionWindow
from persistence.sqlite._schema_ddl import SCHEMA_VERSION
from persistence_assembly import open_persistence, open_persistence_reader, open_store_admin, profile_scope
from tests.persistence_sqlite.conftest import profile_home

PARENT, CHILD = SessionId("compat-parent"), SessionId("compat-child")


def _columns(path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return [row[1] for row in conn.execute("PRAGMA table_info(sessions)")]


def _scalar(path, sql, params=()):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(sql, params).fetchone()[0]


def _record_projection(record) -> dict:
    """The record as the previous release's dump carried it: the two Decision 4 keys are popped (a KeyError proves
    the read verb exposes them)."""
    data = asdict(record)
    for key in ("label", "branch_summary"):
        data.pop(key)
    return data


def _projections(store) -> dict:
    """Session list rows, session records and transcripts of both sessions: everything a reader can see."""
    entries = store.sessions.list_sessions(
        SessionQuery(order=SessionOrder.LAST_ACTIVE, include_children=True),
        SessionWindow(limit=20, offset=0), compact_rows=True)
    return {
        "list": [entry.as_list_row() for entry in entries],
        "records": {str(sid): _record_projection(store.sessions.get(sid)) for sid in (PARENT, CHILD)},
        "rows": {str(sid): [asdict(row) for row in store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))]
                 for sid in (PARENT, CHILD)},
    }


def test_previous_release_store_reads_without_drift_and_upgrades_in_place():
    home = profile_home("fork-compat")
    path = home / "state.db"
    with open_persistence(profile_scope(home=home), eager=True) as store:
        store.sessions.create(NewSession(session_id=PARENT, source="cli", model="m", system_prompt="p"))
        for n in (1, 2):
            store.messages.append_batch(PARENT, [
                NewMessage(role="user", content=f"prompt {n}", timestamp=float(n)),
                NewMessage(role="assistant", content=f"reply {n}", timestamp=float(n) + 0.5)])
        boundary = store.messages.read_transcript(PARENT, TranscriptRead(view=TranscriptView.ACTIVE))[1].id
        store.sessions.fork_from_turn(PARENT, child_session_id=CHILD, through_row_id=boundary, title="the fork")
        dump = _projections(store)
    assert [(r["role"], r["content"], r["timestamp"]) for r in dump["rows"][str(CHILD)]] == [
        (r["role"], r["content"], r["timestamp"]) for r in dump["rows"][str(PARENT)][:2]]  # fresh child ids, same payload

    # The store the previous release could have written: same schema version, no such columns.
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("ALTER TABLE sessions DROP COLUMN branch_summary")
        conn.execute("ALTER TABLE sessions DROP COLUMN label")
        conn.commit()
    assert "label" not in _columns(path) and "branch_summary" not in _columns(path)

    # (a) Read-only: no drift, a reader opens and sees the same projections, and a reader never migrates.
    assert open_store_admin(path).schema_drift_reason() is None
    with open_persistence_reader(path, check_drift=True) as reader:
        reader.ready()
        assert _projections(reader) == dump
    assert "label" not in _columns(path) and "branch_summary" not in _columns(path)

    # (b) Read-write: the writable open adds the two columns last with NULL on every old row; nothing else moves.
    with open_persistence(profile_scope(home=home), eager=True) as store:
        assert _columns(path)[-2:] == ["label", "branch_summary"]
        assert _scalar(path, "SELECT COUNT(*) FROM sessions") == 2
        assert _scalar(path, "SELECT COUNT(*) FROM sessions WHERE label IS NOT NULL OR branch_summary IS NOT NULL") == 0
        assert _scalar(path, "SELECT version FROM schema_version") == SCHEMA_VERSION
        assert _projections(store) == dump

    # (c) A label written below the verbs is a plain column value: it survives a reopen, and no verb reads it yet.
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE sessions SET label=? WHERE id=?", ("alpha", str(CHILD)))
        conn.commit()
    with open_persistence(profile_scope(home=home), eager=True) as store:
        assert _scalar(path, "SELECT label FROM sessions WHERE id=?", (str(CHILD),)) == "alpha"
        assert _projections(store) == dump
        # The record read verb answers the column: the written label on the child, the summary NULL.
        assert store.sessions.get(CHILD).label == "alpha" and store.sessions.get(CHILD).branch_summary is None
