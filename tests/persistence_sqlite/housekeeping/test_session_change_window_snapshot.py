"""``session_change_window`` on SQLite reads its revision, window, change-log span and outside rows in one snapshot."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing

import pytest

from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence.sqlite.housekeeping import maintenance as sqlite_maintenance
from persistence_assembly import open_persistence, profile_scope


@pytest.mark.requires_wal
def test_a_commit_between_the_reads_is_not_seen(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        now = time.time()
        for offset, sid in enumerate(("old1", "old2", "new1", "new2")):
            store.sessions.create(NewSession(session_id=SessionId(sid), source="cli"))
            store.sessions.touch_activity(SessionId(sid), now + offset, description="busy", provenance="agent")
        maintenance = store.maintenance
        base = maintenance.session_change_window(max_rows=2, max_outside=64)
        store.sessions.set_title(SessionId("old1"), "renamed before the read")
        before = maintenance.session_change_window(max_rows=2, since_revision=base.revision, max_outside=64)

        real_revision = sqlite_maintenance._journal_revision

        def revision_then_commit(conn):
            revision = real_revision(conn)
            if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                pytest.skip("Committing during an active read requires WAL")
            with closing(sqlite3.connect(tmp_path / "state.db")) as other:
                other.execute("UPDATE sessions SET title = 'late new' WHERE id = 'new2'")
                other.execute("UPDATE sessions SET title = 'late old' WHERE id = 'old2'")
                other.commit()
            return revision

        monkeypatch.setattr(sqlite_maintenance, "_journal_revision", revision_then_commit)
        during = maintenance.session_change_window(max_rows=2, since_revision=base.revision, max_outside=64)
        monkeypatch.undo()
        after = maintenance.session_change_window(max_rows=2, since_revision=base.revision, max_outside=64)

    # The read that straddled the commit answers exactly as the read before it: same revision, same window
    # fingerprints, same change-log span and outside rows.
    assert during.revision == before.revision
    assert during.rows == before.rows
    assert during.touched == before.touched == frozenset({"old1"})
    assert during.outside == before.outside
    # The next read sees the commit everywhere at once.
    assert after.revision == before.revision + 2
    assert after.rows["new2"] != before.rows["new2"]
    assert after.touched == frozenset({"old1", "old2", "new2"})
    assert sorted(after.outside) == ["old1", "old2"]
