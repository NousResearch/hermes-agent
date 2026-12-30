"""Session deltas read only the rows the change journal names.

The watcher used to fingerprint every session row of a store whenever its list revision moved, on
every broadcast (a 7-8k-row store costs 180-260 ms of CPU per profile per change). A store that keeps
the change journal can answer with the journaled rows alone.
These tests pin that the delta stays exact across a chain of partial reads and that a store which
cannot answer partially still gets a full answer.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from persistence.housekeeping.maintenance import SESSIONS_LIST_REVISION_TRIGGERS
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tui_gateway import server
from tui_gateway.change_notice_log import ChangeNoticeLog, ProfileSessionSig, diff_profile_sessions


class _Profile:
    """One real-schema store, small enough to fit the window, plus the watcher's last-broadcast baseline."""

    def __init__(self, home: Path, total: int = 20) -> None:
        self.db = home / "state.db"
        with open_persistence(profile_scope(home=home), eager=True):
            pass
        with closing(sqlite3.connect(self.db)) as conn:
            conn.executemany(
                "INSERT INTO sessions(id, source, title, message_count, cwd, started_at, last_activity_at) "
                "VALUES (?, 'cli', ?, 1, '/repo', ?, ?)",
                ((f"s{i}", f"Chat {i}", float(i), float(i)) for i in range(total)),
            )
            conn.commit()
        self.log = ChangeNoticeLog()
        self.state = self._sig()
        server._seed_sessions_fingerprints({"default": self.state})

    def _sig(self) -> ProfileSessionSig:
        return ProfileSessionSig(
            db_path=self.db, db_identity=server._db_identity(self.db), sig=server._session_rows_sig(self.db, None)[0],
        )

    def write(self, *statements: str) -> None:
        with closing(sqlite3.connect(self.db)) as conn:
            for sql in statements:
                conn.execute(sql)
            conn.commit()

    def notice(self) -> dict | None:
        after = self._sig()
        payload = diff_profile_sessions("default", self.state, after, self.log)
        self.state = after
        return payload


def test_a_single_row_write_is_named_without_a_full_table_read(tmp_path):
    profile = _Profile(tmp_path)
    profile.write("UPDATE sessions SET title = 'Renamed' WHERE id = 's3'")

    assert profile.notice() == {
        "profile": "default", "seq": 1, "full_refresh": False, "tree_changed": False, "session_ids": ["s3"],
    }


def test_the_baseline_carries_forward_across_partial_reads(tmp_path):
    profile = _Profile(tmp_path)
    profile.write("UPDATE sessions SET title = 'Renamed' WHERE id = 's3'")
    assert profile.notice()["session_ids"] == ["s3"]

    # A row the earlier diff never read is still compared against its own baseline entry.
    profile.write("UPDATE sessions SET archived = 1 WHERE id = 's7'")
    assert profile.notice() == {
        "profile": "default", "seq": 2, "full_refresh": False, "tree_changed": True, "session_ids": ["s7"],
    }
    profile.write("DELETE FROM sessions WHERE id = 's5'")
    assert profile.notice() == {
        "profile": "default", "seq": 3, "full_refresh": False, "tree_changed": True, "deleted_ids": ["s5"],
    }
    assert len(profile.state.fingerprints) == 19  # every row but the deleted s5
    assert "s5" not in profile.state.fingerprints and "s3" in profile.state.fingerprints


def test_a_younger_row_is_not_a_creator_when_it_was_only_touched(tmp_path):
    profile = _Profile(tmp_path)
    profile.write("UPDATE sessions SET title = 'Renamed' WHERE id = 's3'")
    profile.notice()
    profile.write("UPDATE sessions SET message_count = message_count + 1 WHERE id = 's0'")
    payload = profile.notice()

    assert payload == {
        "profile": "default", "seq": 2, "full_refresh": False, "tree_changed": False, "session_ids": ["s0"],
    }


def test_a_heartbeat_only_write_produces_no_notice(tmp_path):
    profile = _Profile(tmp_path)
    profile.write("UPDATE sessions SET last_activity_at = 1e9, last_activity_description = 'busy' WHERE id = 's3'")

    assert profile.notice() is None


def test_a_chat_created_and_deleted_between_notices_is_never_named(tmp_path):
    profile = _Profile(tmp_path)
    profile.write("INSERT INTO sessions(id, source, started_at) VALUES ('brief', 'cli', 1)", "DELETE FROM sessions WHERE id = 'brief'")

    assert profile.notice() is None


def test_a_forced_full_refresh_is_sent_once_and_then_deltas_resume(tmp_path):
    """A moved schema cookie (a restore, a trigger replacement) forces one full refresh, which must leave a baseline."""
    profile = _Profile(tmp_path)
    profile.write("CREATE TABLE moves_the_cookie(x)", "UPDATE sessions SET title = 'Renamed' WHERE id = 's3'")
    assert profile.notice() == {"profile": "default", "seq": 1, "full_refresh": True, "tree_changed": True}

    profile.write("UPDATE sessions SET title = 'Again' WHERE id = 's3'")
    assert profile.notice() == {
        "profile": "default", "seq": 2, "full_refresh": False, "tree_changed": False, "session_ids": ["s3"],
    }


def test_a_rename_the_journal_missed_is_not_hidden_by_a_journal_only_read(tmp_path):
    """A trigger replaced between its DROP and its CREATE leaves the revision unbumped and unjournaled.

    A signature probe landing in that gap answers with the projection digest, so the new side has no
    revision cookie while the window read sees the triggers back and the revision still ties the
    baseline's: the journal names no rows for that span, and a journal-only answer would report nothing.
    """
    profile = _Profile(tmp_path)
    with closing(sqlite3.connect(profile.db)) as conn:
        ddl = [
            sql for (sql,) in conn.execute(
                f"SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name IN "
                f"({', '.join('?' * len(SESSIONS_LIST_REVISION_TRIGGERS))})", SESSIONS_LIST_REVISION_TRIGGERS,
            )
        ]
        for trigger in SESSIONS_LIST_REVISION_TRIGGERS:
            conn.execute(f"DROP TRIGGER {trigger}")
        conn.execute("UPDATE sessions SET title = 'Renamed' WHERE id = 's3'")
        conn.commit()
        for statement in ddl:
            conn.execute(statement)
        conn.commit()
    after = profile._sig()
    with open_persistence_reader(profile.db) as store:
        after.sig = store.maintenance.session_projection_digest(busy_timeout_s=0.05)

    assert diff_profile_sessions("default", profile.state, after, profile.log) == {
        "profile": "default", "seq": 1, "full_refresh": False, "tree_changed": False, "session_ids": ["s3"],
    }
