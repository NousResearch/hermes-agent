"""Characterization of the ``sessions.changed`` notices ``change_notice_log`` builds from a profile store.

Every case drives the watcher's own path on a store Hermes created (``open_persistence``): the per-poll
signature, ``seed_session_baseline`` at watcher start, then ``diff_profile_sessions`` per poll, and pins
the exact notice dicts. The cases cover the ordinary edits, a store larger than the tracked window, the
journal and trigger fallbacks, ties in the activity order, and stores that cannot be read.
"""

from __future__ import annotations

import shutil
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from persistence_assembly import open_persistence, profile_scope
from tui_gateway import server
from tui_gateway.change_notice_log import (
    MAX_DELTA_SESSION_IDS,
    MAX_TRACKED_ROWS,
    ChangeNoticeLog,
    ProfileSessionSig,
    diff_profile_sessions,
    read_session_fingerprints,
    seed_session_baseline,
)

LARGE = MAX_TRACKED_ROWS + 500
FULL = {"profile": "default", "full_refresh": True, "tree_changed": True}
_INSERT = (
    "INSERT INTO sessions(id, source, title, message_count, cwd, started_at, last_activity_at) "
    "VALUES (?, 'cli', ?, 1, '/repo', ?, ?)"
)


def _new_store(home: Path, rows) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    with open_persistence(profile_scope(home=home), eager=True):
        pass
    db = home / "state.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executemany(_INSERT, rows)
        conn.commit()
    return db


@pytest.fixture(scope="module")
def large_template(tmp_path_factory) -> Path:
    """A real store holding ``LARGE`` rows, built once and copied per test."""
    home = tmp_path_factory.mktemp("large-template")
    return _new_store(home, ((f"s{i}", f"Chat {i}", float(i), float(i)) for i in range(LARGE)))


class _Watcher:
    """One profile store plus the watcher's last-broadcast baseline for it."""

    def __init__(self, db: Path) -> None:
        self.db = db
        self.log = ChangeNoticeLog()
        self.state = self.sig()
        seed_session_baseline(self.state)

    def sig(self) -> ProfileSessionSig:
        return ProfileSessionSig(
            db_path=self.db, db_identity=server._db_identity(self.db), sig=server._session_rows_sig(self.db, None)[0],
        )

    def write(self, *statements: str) -> None:
        with closing(sqlite3.connect(self.db)) as conn:
            for sql in statements:
                conn.execute(sql)
            conn.commit()

    def poll(self) -> dict | None:
        return self.diff(self.sig())

    def diff(self, after: ProfileSessionSig) -> dict | None:
        payload = diff_profile_sessions("default", self.state, after, self.log)
        self.state = after
        return payload


@pytest.fixture()
def small(tmp_path) -> _Watcher:
    return _Watcher(_new_store(tmp_path / "home", ((f"s{i}", f"Chat {i}", float(i), float(i)) for i in range(3))))


@pytest.fixture()
def large(tmp_path, large_template) -> _Watcher:
    home = tmp_path / "home"
    home.mkdir()
    shutil.copy(large_template, home / "state.db")
    return _Watcher(home / "state.db")


# ── ordinary edits ──────────────────────────────────────────────────────────────────────────


def test_append_names_the_new_row(small):
    small.write("INSERT INTO sessions(id, source, title, started_at, last_activity_at) VALUES ('n1', 'cli', 'New', 10, 10)")
    assert small.poll() == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": True, "session_ids": ["n1"]}


def test_rename_is_a_content_only_change(small):
    small.write("UPDATE sessions SET title = 'Renamed' WHERE id = 's1'")
    assert small.poll() == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": False, "session_ids": ["s1"]}


def test_archive_moves_the_tree(small):
    small.write("UPDATE sessions SET archived = 1 WHERE id = 's1'")
    assert small.poll() == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": True, "session_ids": ["s1"]}


def test_delete_names_the_deleted_row(small):
    small.write("DELETE FROM sessions WHERE id = 's2'")
    assert small.poll() == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": True, "deleted_ids": ["s2"]}


def test_cwd_move_moves_the_tree(small):
    small.write("UPDATE sessions SET cwd = '/elsewhere' WHERE id = 's0'")
    assert small.poll() == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": True, "session_ids": ["s0"]}


def test_activity_only_write_is_no_notice(small):
    small.write("UPDATE sessions SET last_activity_at = 99 WHERE id = 's0'")
    assert small.poll() is None


def test_write_landing_between_signature_and_diff_is_named_once(small):
    after = small.sig()  # the poll reads the signature ...
    small.write("UPDATE sessions SET title = 'Late' WHERE id = 's2'")  # ... a write commits before its diff reads rows
    assert small.diff(after) == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": False, "session_ids": ["s2"]}
    assert small.poll() is None  # the next poll's signature moved, but the late row is already in the baseline


def test_two_writes_between_polls_coalesce(small):
    small.write("UPDATE sessions SET title = 'A' WHERE id = 's0'")
    small.write("UPDATE sessions SET pinned = 1 WHERE id = 's2'")
    assert small.poll() == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": False, "session_ids": ["s0", "s2"]}


def test_compression_rotation_is_a_full_refresh(small):
    small.write(
        "UPDATE sessions SET end_reason = 'compression', ended_at = 5 WHERE id = 's1'",
        "INSERT INTO sessions(id, source, parent_session_id, started_at, last_activity_at) VALUES ('s1b', 'cli', 's1', 6, 6)",
    )
    assert small.poll() == {**FULL, "seq": 1}


def test_a_row_ending_in_compression_alone_is_a_full_refresh(small):
    small.write("UPDATE sessions SET end_reason = 'compression', ended_at = 5 WHERE id = 's1'")
    assert small.poll() == {**FULL, "seq": 1}


def test_a_new_child_row_alone_is_a_full_refresh(small):
    small.write("INSERT INTO sessions(id, source, parent_session_id, started_at, last_activity_at) VALUES ('s1b', 'cli', 's1', 6, 6)")
    assert small.poll() == {**FULL, "seq": 1}



def test_new_subagent_child_row_stays_delta_and_does_not_move_project_tree(small):
    small.write(
        "INSERT INTO sessions(id, source, parent_session_id, started_at, last_activity_at) "
        "VALUES ('sub1', 'subagent', 's1', 6, 6)"
    )
    assert small.poll() == {
        "profile": "default", "seq": 1, "full_refresh": False, "tree_changed": False, "session_ids": ["sub1"],
    }
    small.write("DELETE FROM sessions WHERE id = 'sub1'")
    assert small.poll() == {
        "profile": "default", "seq": 2, "full_refresh": False, "tree_changed": False, "deleted_ids": ["sub1"],
    }


def test_top_level_tool_and_branched_tool_do_not_move_project_tree(small):
    small.write(
        "INSERT INTO sessions(id, source, started_at, last_activity_at) "
        "VALUES ('toolroot', 'tool', 7, 7)"
    )
    assert small.poll() == {
        "profile": "default", "seq": 1, "full_refresh": False, "tree_changed": False, "session_ids": ["toolroot"],
    }
    small.write(
        "INSERT INTO sessions(id, source, parent_session_id, model_config, started_at, last_activity_at) "
        "VALUES ('toolbranch', 'tool', 'toolroot', '{\"_branched_from\":\"toolroot\"}', 8, 8)"
    )
    assert small.poll() == {
        "profile": "default", "seq": 2, "full_refresh": False, "tree_changed": False, "session_ids": ["toolbranch"],
    }

def test_activity_ties_are_broken_by_newest_start(tmp_path):
    # Every row shares one activity stamp; start times are shuffled against insertion order.
    starts = (3, 9, 1, 7, 5, 0, 8, 2, 6, 4)
    rows = [(f"t{i}", f"Chat {i}", float(start), 5.0) for i, start in enumerate(starts)]
    db = _new_store(tmp_path / "home", rows)
    assert sorted(read_session_fingerprints(db, max_rows=3)) == ["t1", "t3", "t6"]
    # The query states the tie-break itself, not only the activity index's column order.
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("DROP INDEX idx_sessions_effective_activity")
        conn.commit()
    assert sorted(read_session_fingerprints(db, max_rows=3)) == ["t1", "t3", "t6"]


def test_bulk_change_over_the_delta_cap_is_a_full_refresh(tmp_path):
    rows = ((f"s{i}", f"Chat {i}", float(i), float(i)) for i in range(MAX_DELTA_SESSION_IDS + 1))
    watcher = _Watcher(_new_store(tmp_path / "home", rows))
    watcher.write("UPDATE sessions SET title = title || '!'")
    assert watcher.poll() == {**FULL, "seq": 1}


# ── a store larger than the tracked window ──────────────────────────────────────────────────


def test_old_row_change_on_a_large_store_is_named(large):
    large.write("UPDATE sessions SET title = 'Renamed' WHERE id = 's1'")
    # A row outside the window is not in the baseline, so any change to it reads as a tree move.
    assert large.poll() == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": True, "session_ids": ["s1"]}
    large.write("UPDATE sessions SET cwd = '/moved' WHERE id = 's2'", "DELETE FROM sessions WHERE id = 's3'")
    assert large.poll() == {
        "profile": "default", "seq": 2, "full_refresh": False, "tree_changed": True, "session_ids": ["s2"], "deleted_ids": ["s3"],
    }


def test_recent_row_change_on_a_large_store_is_named(large):
    hot = f"s{LARGE - 1}"
    large.write(f"UPDATE sessions SET message_count = 2, last_activity_at = 1e9 WHERE id = '{hot}'")
    assert large.poll() == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": False, "session_ids": [hot]}


def test_old_rows_changed_past_the_delta_cap_are_a_full_refresh(large):
    large.write(f"UPDATE sessions SET title = title || '!' WHERE started_at < {MAX_DELTA_SESSION_IDS + 1}")
    assert large.poll() == {**FULL, "seq": 1}


def test_missing_revision_trigger_is_a_full_refresh(large):
    large.write("DROP TRIGGER sessions_list_revision_update")
    large.write("UPDATE sessions SET title = 'Renamed' WHERE id = 's1'")
    assert large.poll() == {**FULL, "seq": 1}
    large.write("UPDATE sessions SET title = 'Again' WHERE id = 's1'")
    assert large.poll() == {**FULL, "seq": 2}


def test_pruned_journal_is_a_full_refresh(large):
    large.write("UPDATE sessions SET title = 'Renamed' WHERE id = 's1'")
    large.write("DELETE FROM sessions_change_journal")
    assert large.poll() == {**FULL, "seq": 1}


def test_crossing_the_window_both_ways_is_a_full_refresh(tmp_path):
    rows = ((f"s{i}", f"Chat {i}", float(i), float(i)) for i in range(MAX_TRACKED_ROWS))
    watcher = _Watcher(_new_store(tmp_path / "home", rows))
    watcher.write("INSERT INTO sessions(id, source, started_at, last_activity_at) VALUES ('over', 'cli', 1e9, 1e9)")
    assert watcher.poll() == {**FULL, "seq": 1}
    watcher.write("UPDATE sessions SET title = 'inside' WHERE id = 'over'")
    assert watcher.poll() == {"profile": "default", "seq": 2, "full_refresh": False, "tree_changed": False, "session_ids": ["over"]}
    watcher.write("DELETE FROM sessions WHERE id = 'over'")
    assert watcher.poll() == {**FULL, "seq": 3}


def test_tied_activity_orders_by_start_and_stays_exact(tmp_path):
    # Every row shares one activity stamp; pairs of rows also share started_at, so the window edge splits a tie.
    rows = ((f"t{i}", f"Chat {i}", float((i + 1) // 2), 5.0) for i in range(LARGE))
    watcher = _Watcher(_new_store(tmp_path / "home", rows))
    assert watcher.state.truncated is True
    assert len(watcher.state.fingerprints) == MAX_TRACKED_ROWS
    edge = watcher.state.fingerprints.keys() & {"t499", "t500"}
    assert len(edge) == 1  # t499 and t500 share started_at 250 and the window ends between them
    watcher.write("UPDATE sessions SET title = 'edge a' WHERE id = 't499'", "UPDATE sessions SET title = 'edge b' WHERE id = 't500'")
    assert watcher.poll() == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": True, "session_ids": ["t499", "t500"]}
    watcher.write("UPDATE sessions SET title = 'old' WHERE id = 't3'", f"UPDATE sessions SET title = 'new' WHERE id = 't{LARGE - 1}'")
    assert watcher.poll() == {
        "profile": "default", "seq": 2, "full_refresh": False, "tree_changed": True, "session_ids": [f"t{LARGE - 1}", "t3"],
    }


def test_legacy_store_without_activity_columns_cannot_window(tmp_path):
    db = tmp_path / "state.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, title TEXT, started_at REAL)")
        conn.executemany("INSERT INTO sessions VALUES (?, 'cli', ?, ?)", ((f"s{i}", f"Chat {i}", float(i)) for i in range(MAX_TRACKED_ROWS + 1)))
        conn.commit()
    assert read_session_fingerprints(db) is None
    small = tmp_path / "small" / "state.db"
    small.parent.mkdir()
    shutil.copy(db, small)
    with closing(sqlite3.connect(small)) as conn:
        conn.execute("DELETE FROM sessions WHERE id != 's0'")
        conn.commit()
    assert list(read_session_fingerprints(small)) == ["s0"]


# ── stores that cannot be read ──────────────────────────────────────────────────────────────


def test_missing_file_reads_as_no_rows(tmp_path):
    assert read_session_fingerprints(tmp_path / "state.db") == {}
    assert read_session_fingerprints(None) == {}


def test_store_without_a_sessions_table_reads_as_unknown(tmp_path):
    db = tmp_path / "state.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.commit()
    assert read_session_fingerprints(db) is None


def test_unreadable_store_reads_as_unknown_and_refreshes_fully(small):
    small.db.write_bytes(b"not a database" * 512)
    for suffix in ("-wal", "-shm"):
        small.db.with_name(small.db.name + suffix).unlink(missing_ok=True)
    assert read_session_fingerprints(small.db) is None
    after = ProfileSessionSig(db_path=small.db, db_identity=small.state.db_identity, sig=small.state.sig)
    assert small.diff(after) == {**FULL, "seq": 1}
    assert after.fingerprints is None
    seeded = ProfileSessionSig(db_path=small.db, db_identity=None, sig=("x",))
    seed_session_baseline(seeded)
    assert (seeded.fingerprints, seeded.revision, seeded.truncated) == (None, None, False)


def test_locked_store_reads_as_unknown_within_the_busy_budget(small):
    ready, release = threading.Event(), threading.Event()

    def hold() -> None:
        with closing(sqlite3.connect(small.db)) as conn:
            conn.execute("PRAGMA locking_mode = EXCLUSIVE")
            conn.execute("BEGIN EXCLUSIVE")
            ready.set()
            release.wait(10)
            conn.rollback()

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert ready.wait(5)
        started = time.monotonic()
        assert read_session_fingerprints(small.db) is None
        elapsed = time.monotonic() - started
    finally:
        release.set()
        holder.join()
    assert elapsed < 2.0
    assert sorted(read_session_fingerprints(small.db)) == ["s0", "s1", "s2"]


def test_seed_of_an_absent_store_is_an_empty_baseline(tmp_path):
    sig = ProfileSessionSig(db_path=tmp_path / "state.db", db_identity=None, sig=None)
    seed_session_baseline(sig)
    assert (sig.fingerprints, sig.revision, sig.truncated) == ({}, None, False)
