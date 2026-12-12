from __future__ import annotations

import contextlib
import sqlite3
import time

from tui_gateway import change_watcher, server


def _seed_store(path):
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            title TEXT,
            last_activity_at REAL,
            message_count INTEGER,
            archived INTEGER DEFAULT 0,
            pinned INTEGER DEFAULT 0
        );
        CREATE TABLE gateway_heartbeats (
            backend_id TEXT PRIMARY KEY,
            last_heartbeat REAL
        );
        INSERT INTO sessions(id, title, last_activity_at, message_count)
        VALUES ('session-1', 'Original', 100, 1);
        INSERT INTO gateway_heartbeats(backend_id, last_heartbeat)
        VALUES ('backend-1', 100);
        """
    )
    conn.commit()
    conn.close()


def test_sessions_signature_ignores_gateway_heartbeat_only_writes(tmp_path, monkeypatch):
    db_path = tmp_path / "state.db"
    _seed_store(db_path)
    monkeypatch.setattr(server, "_watcher_home", lambda: tmp_path)
    monkeypatch.setattr(server, "_served_profile_homes", [])

    before = server._sessions_sig()
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE gateway_heartbeats SET last_heartbeat = 200")
    conn.commit()
    conn.close()

    assert server._sessions_sig() == before


def test_sessions_signature_changes_for_session_metadata_updates(tmp_path, monkeypatch):
    db_path = tmp_path / "state.db"
    _seed_store(db_path)
    monkeypatch.setattr(server, "_watcher_home", lambda: tmp_path)
    monkeypatch.setattr(server, "_served_profile_homes", [])

    before = server._sessions_sig()
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE sessions SET title = 'Renamed' WHERE id = 'session-1'")
    conn.commit()
    conn.close()

    assert server._sessions_sig() != before


def test_sessions_signature_sees_a_commit_inside_the_same_mtime_tick(tmp_path, monkeypatch):
    """Filesystem timestamps tick coarsely (~4 ms; whole seconds on some filesystems), and SQLite
    commits in place: a commit in the tick of the previous read leaves the DB/WAL mtime unchanged."""
    db_path = tmp_path / "state.db"
    _seed_store(db_path)
    monkeypatch.setattr(server, "_watcher_home", lambda: tmp_path)
    monkeypatch.setattr(server, "_served_profile_homes", [])
    frozen_mtime = time.time_ns()
    monkeypatch.setattr(server, "_newest_mtime_ns", lambda _paths: frozen_mtime)

    before = server._sessions_sig()
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE sessions SET title = 'Renamed' WHERE id = 'session-1'")
    conn.commit()
    conn.close()

    assert server._sessions_sig() != before


# ── the epoch fast path vs the digest fallback ───────────────────────────────
# The raw stores above carry no bump triggers, so they keep exercising the digest
# fallback. The reader seam below pins which probe the watcher trusts when.

class _FakeMaintenance:
    def __init__(self, epoch, digest):
        self._epoch, self._digest = epoch, digest

    def session_projection_epoch(self, *, busy_timeout_s=0.05):
        return self._epoch

    def session_projection_digest(self, *, busy_timeout_s=0.05):
        if self._digest is None:
            return None
        return (("id", "title"), self._digest)


def _fake_reader(monkeypatch, maintenance):
    import persistence_assembly

    class _Persistence:
        def __init__(self, maintenance):
            self.maintenance = maintenance

    @contextlib.contextmanager
    def _reader(path, **kwargs):
        yield _Persistence(maintenance)

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", _reader)


def test_session_rows_sig_prefers_the_projection_epoch(tmp_path, monkeypatch):
    _fake_reader(monkeypatch, _FakeMaintenance("17", b"never read"))
    sig, is_fallback = change_watcher._session_rows_sig(tmp_path / "state.db", 1)
    assert sig == (change_watcher._SESSION_PROJECTION_EPOCH, "17") and not is_fallback


def test_session_rows_sig_falls_back_to_the_digest(tmp_path, monkeypatch):
    _fake_reader(monkeypatch, _FakeMaintenance(None, b"digestbytes"))
    sig, is_fallback = change_watcher._session_rows_sig(tmp_path / "state.db", 1)
    assert sig == (("id", "title"), b"digestbytes") and not is_fallback


def test_session_rows_sig_falls_back_to_mtime_without_either(tmp_path, monkeypatch):
    _fake_reader(monkeypatch, _FakeMaintenance(None, None))
    sig, is_fallback = change_watcher._session_rows_sig(tmp_path / "state.db", 77)
    assert sig == (change_watcher._MTIME_FALLBACK, 77) and is_fallback
