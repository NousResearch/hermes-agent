"""In-process state.db readers register with the tracked-connection registry.

``has_live_connection()`` / ``offline_file_access()`` decide when raw byte I/O on a live database
is safe: closing any raw descriptor cancels every POSIX lock the process holds on the file. A
reader opened with a bare ``sqlite3.connect`` is a live holder those checks cannot see, so each
of these sites must open through ``connect_tracked``.
"""

import sqlite3
from pathlib import Path

import pytest

import hermes_cli.sqlite_safe_read as safe_read
from persistence.sqlite.admin import SQLiteStoreAdmin
from persistence.sqlite.admin._backup import _query_ro_sqlite, _restore_db_pages
from persistence.sqlite.services import probe_state_db, probe_state_db_cached


@pytest.fixture
def state_db(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    db = home / "state.db"
    with sqlite3.connect(db) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, content TEXT, api_content TEXT, "
                     "role TEXT, tool_calls TEXT, tool_call_id TEXT, tool_name TEXT, timestamp REAL)")
        conn.execute("INSERT INTO sessions VALUES ('s1')")
        conn.execute("INSERT INTO messages (content, api_content) VALUES ('hello', NULL)")
    conn.close()
    return db


@pytest.fixture
def tracked(monkeypatch):
    """Keys registered as live while the code under test ran."""
    seen: list[str] = []
    real = safe_read._track_key

    def _spy(key, delta=1):
        if delta > 0:
            seen.append(key)
        return real(key, delta)

    monkeypatch.setattr(safe_read, "_track_key", _spy)
    return seen


def _key(path: Path) -> str:
    return str(path.resolve())


def test_readiness_probe_is_tracked(state_db, tracked):
    assert probe_state_db(state_db).status == "ok"
    assert _key(state_db) in tracked


def test_readiness_probe_opens_every_time(state_db, tracked):
    assert probe_state_db(state_db).status == "ok"
    opens = tracked.count(_key(state_db))
    assert probe_state_db(state_db).status == "ok"
    assert tracked.count(_key(state_db)) > opens


def test_dashboard_probe_caches_healthy_result_until_db_changes(state_db, tracked):
    assert probe_state_db_cached(state_db).status == "ok"
    assert probe_state_db_cached(state_db).status == "ok"  # first read-only open creates the WAL file
    opens = tracked.count(_key(state_db))
    assert probe_state_db_cached(state_db).status == "ok"
    assert tracked.count(_key(state_db)) == opens
    with sqlite3.connect(state_db) as conn:
        conn.execute("CREATE TABLE probe_change (id INTEGER)")
    assert probe_state_db_cached(state_db).status == "ok"
    assert tracked.count(_key(state_db)) > opens


def test_dashboard_probe_cache_expires(state_db, tracked, monkeypatch):
    from persistence.sqlite import services

    assert probe_state_db_cached(state_db).status == "ok"
    assert probe_state_db_cached(state_db).status == "ok"
    opens = tracked.count(_key(state_db))
    monkeypatch.setattr(services, "_PROBE_OK_TTL", 0.0)
    assert probe_state_db_cached(state_db).status == "ok"
    assert tracked.count(_key(state_db)) > opens


def test_dashboard_probe_retries_failures(state_db, tracked, monkeypatch):
    from persistence.sqlite import services

    services._PROBE_OK_CACHE.pop(state_db, None)
    real_connect = safe_read.connect_tracked
    calls = []

    def _flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(safe_read, "connect_tracked", _flaky)
    assert probe_state_db_cached(state_db).status == "degraded"
    assert probe_state_db_cached(state_db).status == "ok"
    assert len(calls) == 2


def test_dashboard_probe_cache_invalidates_on_wal_mtime_change(state_db, tracked):
    import os

    assert probe_state_db_cached(state_db).status == "ok"
    assert probe_state_db_cached(state_db).status == "ok"
    opens = tracked.count(_key(state_db))
    wal = Path(str(state_db) + "-wal")
    assert wal.exists()
    os.utime(wal, (1, 1))
    assert probe_state_db_cached(state_db).status == "ok"
    assert tracked.count(_key(state_db)) > opens


def test_readiness_probe_opens_the_tracked_file_with_reserved_home_characters(
    state_db, tmp_path, monkeypatch, tracked,
):
    """URI parsing must not redirect a tracked readiness open to a different file."""
    home = tmp_path / "profile # with spaces"  # no "?": Windows rejects it in a file name
    state_db.parent.rename(home)
    db_path = home / "state.db"
    opened_paths: list[str] = []
    real_connect = safe_read.connect_tracked

    def _observe_open(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        row = conn.execute("PRAGMA database_list").fetchone()
        opened_paths.append(_key(Path(row[2])))
        return conn

    monkeypatch.setattr(safe_read, "connect_tracked", _observe_open)
    assert probe_state_db(db_path).status == "ok"
    assert opened_paths == [_key(db_path)]
    assert _key(db_path) in tracked


def test_integrity_check_and_journal_mode_are_tracked(state_db, tracked):
    admin = SQLiteStoreAdmin(state_db)
    assert admin.integrity_check() == "ok"
    assert admin.journal_mode() == "wal"
    assert tracked.count(_key(state_db)) >= 2


def test_spillover_reference_scan_is_tracked(state_db, tracked):
    from tools.results import referenced_spillover_names
    spill_dir = state_db.parent / "a" / "b"
    spill_dir.mkdir(parents=True)
    referenced_spillover_names(spill_dir)
    assert _key(state_db) in tracked


def test_doctor_session_count_and_damage_check_are_tracked(state_db, tracked):
    admin = SQLiteStoreAdmin(state_db)
    assert admin.session_row_count() == 1
    admin.has_structural_damage()
    assert tracked.count(_key(state_db)) >= 2


def test_shared_metrics_first_session_read_is_tracked(state_db, tracked):
    import hermes_cli.observability.shared_metrics_snapshot as snap
    with sqlite3.connect(state_db) as conn:
        conn.execute("ALTER TABLE sessions ADD COLUMN started_at REAL")
        conn.execute("UPDATE sessions SET started_at = 1.0")
    conn.close()
    snap._first_session_at.pop(str(state_db.parent), None)
    assert snap._first_session_started_at(state_db.parent) == 1.0
    assert _key(state_db) in tracked


def test_worktree_liveness_reads_are_tracked(state_db, tracked, tmp_path):
    """Cron's worktree sweep runs these inside the gateway process, not only from the CLI."""
    from hermes_cli.worktree_ops import _retained_tree_is_live, _tree_still_served
    tree = tmp_path / "tree"
    tree.mkdir()
    _retained_tree_is_live(str(state_db), str(tree))
    _tree_still_served(str(state_db), str(tree))
    assert tracked.count(_key(state_db)) >= 2


def test_backup_integrity_query_is_tracked(state_db, tracked):
    value, exc = _query_ro_sqlite(state_db, lambda c: c.execute("SELECT count(*) FROM sessions").fetchone()[0])
    assert (value, exc) == (1, None)
    assert _key(state_db) in tracked


def test_approvals_suggest_scan_is_tracked(state_db, tracked):
    from hermes_cli.approvals_suggest import scan_approval_history
    scan_approval_history(state_db, days=0)
    assert _key(state_db) in tracked


def test_restore_destination_connection_is_tracked(state_db, tracked, tmp_path):
    snapshot = tmp_path / "snapshot.db"
    with sqlite3.connect(snapshot) as conn:
        conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
    conn.close()
    assert _restore_db_pages(snapshot, state_db)
    assert _key(state_db) in tracked


def test_set_journal_mode_switch_connection_is_tracked(state_db, tracked):
    assert SQLiteStoreAdmin(state_db, read_only=False).set_journal_mode("delete", force=True) == ("wal", "delete")
    assert _key(state_db) in tracked
