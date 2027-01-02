"""Change deltas on profiles larger than the tracked window stay exact.

A store over ``MAX_TRACKED_ROWS`` only fingerprints its most recently active rows, so a write to an
older row is invisible to the window diff. These tests pin that such writes are never acknowledged
silently, whether they land alone, coalesced with a recent update, or at the window boundary, while
ordinary activity on recent chats keeps producing targeted (non-full) deltas that read only the written rows.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

import persistence.sqlite.housekeeping.maintenance as sqlite_maintenance
from persistence.housekeeping.maintenance import session_fingerprints
from persistence_assembly import open_persistence, profile_scope
from tui_gateway import server
from tui_gateway.change_notice_log import MAX_TRACKED_ROWS, ChangeNoticeLog, ProfileSessionSig, diff_profile_sessions


class _Profile:
    """One real-schema store plus the watcher's last-broadcast baseline for it."""

    def __init__(self, home: Path, total: int) -> None:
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


@pytest.fixture()
def large(tmp_path):
    return _Profile(tmp_path, MAX_TRACKED_ROWS + 500)


def _hot(profile: _Profile, n: int) -> str:
    return f"UPDATE sessions SET message_count = message_count + 1, last_activity_at = 1e9 + {n} WHERE id = 's{MAX_TRACKED_ROWS + 499}'"


def test_old_edits_coalesced_with_a_recent_update_are_named(large):
    hot = f"s{MAX_TRACKED_ROWS + 499}"
    large.write(_hot(large, 0))
    assert large.notice()["session_ids"] == [hot]

    large.write(
        "UPDATE sessions SET title = 'renamed' WHERE id = 's1'",
        "UPDATE sessions SET archived = 1 WHERE id = 's2'",
        "DELETE FROM sessions WHERE id = 's3'",
        "UPDATE sessions SET cwd = '/elsewhere' WHERE id = 's4'",
        _hot(large, 1),
    )
    payload = large.notice()

    assert payload == {
        "profile": "default", "seq": 2, "full_refresh": False, "tree_changed": True,
        "session_ids": sorted(["s1", "s2", "s4", hot]), "deleted_ids": ["s3"],
    }


def test_isolated_old_delete_and_edit_are_exact_deltas(large):
    large.write("UPDATE sessions SET title = 'renamed' WHERE id = 's1'")
    assert large.notice() == {
        "profile": "default", "seq": 1, "full_refresh": False, "tree_changed": True, "session_ids": ["s1"],
    }
    large.write("DELETE FROM sessions WHERE id = 's2'")
    assert large.notice() == {
        "profile": "default", "seq": 2, "full_refresh": False, "tree_changed": True, "deleted_ids": ["s2"],
    }


def test_new_chat_pushing_a_row_out_of_the_window_is_not_a_deletion(large):
    large.write(
        "INSERT INTO sessions(id, source, title, message_count, cwd, started_at, last_activity_at) "
        "VALUES ('new', 'cli', 'New', 1, '/repo', 2e9, 2e9)"
    )
    assert large.notice() == {
        "profile": "default", "seq": 1, "full_refresh": False, "tree_changed": True, "session_ids": ["new"],
    }


def test_delete_inside_the_window_names_the_deleted_row_not_the_backfill(large):
    victim = f"s{MAX_TRACKED_ROWS + 100}"
    large.write(f"DELETE FROM sessions WHERE id = '{victim}'")
    payload = large.notice()
    assert payload["full_refresh"] is False
    assert payload["deleted_ids"] == [victim]
    assert victim not in payload.get("session_ids", [])


def test_leaving_overflow_at_the_threshold_forces_a_full_refresh(tmp_path):
    profile = _Profile(tmp_path, MAX_TRACKED_ROWS + 1)
    profile.write("DELETE FROM sessions WHERE id = 's0'")  # the one row outside the window
    assert profile.notice() == {"profile": "default", "seq": 1, "full_refresh": True, "tree_changed": True}
    # Mixed: entering overflow again while a tracked row is deleted.
    profile.write(
        "INSERT INTO sessions(id, source, started_at) VALUES ('a', 'cli', 1), ('b', 'cli', 2)",
        "DELETE FROM sessions WHERE id = 's5'",
    )
    assert profile.notice() == {"profile": "default", "seq": 2, "full_refresh": True, "tree_changed": True}


def test_journal_gap_falls_back_to_full_refresh(large):
    large.write("UPDATE sessions SET title = 'renamed' WHERE id = 's1'", _hot(large, 0))
    large.write("DELETE FROM sessions_change_journal")  # e.g. pruned past, or an older build's trigger
    payload = large.notice()
    assert payload is not None and payload["full_refresh"] is True


def test_missing_revision_trigger_falls_back_to_full_refresh_until_reinstalled(large, tmp_path):
    # An interrupted trigger replacement or an older build leaves the store unjournaled: deletes no longer bump.
    large.write("DROP TRIGGER sessions_list_revision_delete")
    large.write("DELETE FROM sessions WHERE id = 's2'")
    full = {"profile": "default", "full_refresh": True, "tree_changed": True}
    assert large.notice() == {**full, "seq": 1}
    large.write("DELETE FROM sessions WHERE id = 's3'", _hot(large, 0))
    assert large.notice() == {**full, "seq": 2}
    with open_persistence(profile_scope(home=tmp_path), eager=True):  # a writable open reinstalls the trigger
        pass
    large.write("DELETE FROM sessions WHERE id = 's4'")
    assert large.notice() == {**full, "seq": 3}
    large.write(_hot(large, 1))
    assert large.notice()["full_refresh"] is False


def test_a_large_profile_reads_only_the_written_rows(large, monkeypatch):
    read: list[int] = []

    def counted(*args, **kwargs):
        rows = session_fingerprints(*args, **kwargs)
        read.append(len(rows))
        return rows

    monkeypatch.setattr(sqlite_maintenance, "session_fingerprints", counted)
    large.write("UPDATE sessions SET title = 'renamed' WHERE id = 's1'", _hot(large, 0))
    assert large.notice()["session_ids"] == ["s1", f"s{MAX_TRACKED_ROWS + 499}"]
    # The old row is remembered, so a second rename is known not to move it in the project tree.
    large.write("UPDATE sessions SET title = 'again' WHERE id = 's1'")
    assert large.notice() == {
        "profile": "default", "seq": 2, "full_refresh": False, "tree_changed": False, "session_ids": ["s1"],
    }
    assert sum(read) == 3


def test_hot_appends_on_a_large_profile_never_full_refresh(large):
    payloads = []
    for n in range(60):
        large.write(_hot(large, n))
        payloads.append(large.notice())
    assert sum(1 for p in payloads if p is None or p["full_refresh"]) == 0
    assert {tuple(p["session_ids"]) for p in payloads} == {(f"s{MAX_TRACKED_ROWS + 499}",)}
