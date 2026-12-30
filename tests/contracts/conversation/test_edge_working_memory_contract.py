"""Contract cases for ``SessionRepository.update_edge_working_memory`` and ``get_edge_working_memory``."""

from __future__ import annotations

import sqlite3

from persistence import SessionId
from persistence.conversation.sessions import (
    COMPACT_EXCLUDED_COLUMNS,
    NewSession,
    SessionQuery,
    SessionWindow,
)


def test_edge_working_memory_round_trip_clear_and_missing(backend, scope_a, scope_b):
    store_a = backend.open(scope_a)
    sid = SessionId("ewm-1")
    store_a.sessions.create(NewSession(session_id=sid, source="cli"))

    assert store_a.sessions.get_edge_working_memory(sid) is None
    assert store_a.sessions.get(sid).edge_working_memory is None

    payload = "### CRIT\n- **Goal:** Ship fix  \r\n- **Facts:** Ro\u0301me\n"
    store_a.sessions.update_edge_working_memory(sid, payload)
    assert store_a.sessions.get_edge_working_memory(sid) == payload
    assert store_a.sessions.get(sid).edge_working_memory == payload

    # Profile isolation: scope_b does not see scope_a's scratchpad.
    store_b = backend.open(scope_b)
    assert store_b.sessions.get_edge_working_memory(sid) is None

    # Compact listing rows exclude the large scratchpad column in both projection and record.
    [compact] = store_a.sessions.list_sessions(SessionQuery(), SessionWindow(limit=5), compact_rows=True)
    assert "edge_working_memory" in COMPACT_EXCLUDED_COLUMNS
    assert "edge_working_memory" not in compact.as_list_row()
    assert compact.session.edge_working_memory is None
    assert store_a.sessions.get_edge_working_memory(SessionId("")) is None
    store_a.sessions.update_edge_working_memory(SessionId(""), "ignored")

    # Empty string and None both behave cleanly; unknown session is a no-op.
    store_a.sessions.update_edge_working_memory(sid, "")
    assert store_a.sessions.get_edge_working_memory(sid) == ""
    store_a.sessions.update_edge_working_memory(sid, None)
    assert store_a.sessions.get_edge_working_memory(sid) is None

    ghost = SessionId("ewm-missing")
    store_a.sessions.update_edge_working_memory(ghost, "ignored")
    assert store_a.sessions.get_edge_working_memory(ghost) is None
    assert store_a.sessions.get(ghost) is None


def test_edge_working_memory_pre_upgrade_sqlite_reader_and_writer(tmp_path):
    """A read-only open on a store lacking ``edge_working_memory`` returns ``None`` without migrating;
    a subsequent read-write open reconciles the column and supports round-trip writes."""
    from persistence_assembly import open_persistence, open_persistence_reader, profile_scope

    scope = profile_scope(home=tmp_path)
    sid = SessionId("ewm-legacy")
    writer = open_persistence(scope)
    writer.sessions.create(NewSession(session_id=sid, source="cli"))
    writer.close()

    # Drop the column directly to simulate a pre-upgrade store from the previous release.
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("ALTER TABLE sessions DROP COLUMN edge_working_memory")
        conn.commit()
    finally:
        conn.close()

    with open_persistence_reader(tmp_path, patience_s=2.0, check_drift=True) as reader:
        assert reader.sessions.get_edge_working_memory(sid) is None
        assert reader.sessions.get_edge_working_memory(SessionId("")) is None
        assert reader.sessions.get(sid) is not None
        listed = reader.sessions.list_sessions(SessionQuery(), SessionWindow(limit=5), compact_rows=True)
        assert [e.session.session_id for e in listed] == [sid]
        assert listed[0].session.edge_working_memory is None
        exported = reader.maintenance.export_session(sid)
        assert exported is not None
        assert exported.session.edge_working_memory is None

    reopened = open_persistence(scope)
    try:
        assert reopened.sessions.get_edge_working_memory(sid) is None
        reopened.sessions.update_edge_working_memory(sid, "### CRIT\n- **Goal:** Upgraded\n")
        assert reopened.sessions.get_edge_working_memory(sid) == "### CRIT\n- **Goal:** Upgraded\n"
    finally:
        reopened.close()
