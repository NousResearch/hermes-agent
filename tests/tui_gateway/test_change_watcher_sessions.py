from __future__ import annotations

import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from hermes_cli.sqlite_safe_read import has_live_connection
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import count_reader_opens, raw_holder
from tests.fixtures.storage_seed import seed_session
from tui_gateway import server
from tui_gateway.change_notice_log import read_session_fingerprints
from tui_gateway.change_watcher import _session_rows_sig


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


def test_current_store_notifies_on_committed_list_changes_without_scanning_history(tmp_path, monkeypatch):
    from persistence.sqlite.housekeeping.maintenance import SQLiteSessionMaintenance

    def count_digest(self, **kwargs):
        digests.append(True)
        return original_digest(self, **kwargs)

    original_digest = SQLiteSessionMaintenance.session_projection_digest
    digests = []
    monkeypatch.setattr(SQLiteSessionMaintenance, "session_projection_digest", count_digest)
    monkeypatch.setattr(server, "_watcher_home", lambda: tmp_path)
    monkeypatch.setattr(server, "_served_profile_homes", [])
    with open_persistence(profile_scope(home=tmp_path), eager=True):
        before = server._sessions_sig()
        with closing(sqlite3.connect(tmp_path / "state.db")) as writer:
            writer.execute("INSERT INTO sessions (id, source, started_at) VALUES ('session-1', 'cli', 1)")
            writer.rollback()
            assert server._sessions_sig() == before
            writer.execute("INSERT INTO sessions (id, source, started_at) VALUES ('session-1', 'cli', 1)")
            writer.commit()
            added = server._sessions_sig()
            assert added != before
            writer.execute("UPDATE sessions SET last_activity_at = 200 WHERE id = 'session-1'")
            writer.commit()
            assert server._sessions_sig() == added
            writer.execute("UPDATE sessions SET title = 'Renamed' WHERE id = 'session-1'")
            writer.commit()
            renamed = server._sessions_sig()
            assert renamed != added
            writer.execute("DELETE FROM sessions WHERE id = 'session-1'")
            writer.commit()
            assert server._sessions_sig() != renamed
    assert not digests, 'watcher scanned the full session projection on a current schema'


def test_sessions_signature_sees_a_commit_in_a_linked_store_while_its_writer_stays_open(tmp_path, monkeypatch):
    """SQLite keeps the WAL beside the real file, not beside the link a profile's state.db may be."""
    real = tmp_path / "elsewhere" / "chats.db"
    home = tmp_path / "home"
    real.parent.mkdir()
    home.mkdir()
    _seed_store(real)
    (home / "state.db").symlink_to(real)
    monkeypatch.setattr(server, "_watcher_home", lambda: home)
    monkeypatch.setattr(server, "_served_profile_homes", [])

    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("UPDATE sessions SET title = 'First' WHERE id = 'session-1'")
        then = time.time() - 60  # outside the window in which every pass reads the store again
        for file in (real, real.with_name("chats.db-wal")):
            os.utime(file, (then, then))
        before = server._sessions_sig()
        assert server._sessions_sig() == before
        writer.execute("UPDATE sessions SET title = 'Second' WHERE id = 'session-1'")
        assert server._sessions_sig() != before


@pytest.mark.requires_wal
def test_session_watch_borrows_an_idle_reader_and_releases_it_with_the_owner(tmp_path, monkeypatch):
    """Both the signature and the delta read can use one warm reader, even across threads."""
    path = tmp_path / "state.db"
    opens = count_reader_opens(monkeypatch)
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        seed_session(store, "chat", "cli", title="Before")
        assert store.sessions.get_title("chat") == "Before"
        with ThreadPoolExecutor(1) as worker:
            before, _ = worker.submit(_session_rows_sig, path, None).result(timeout=10)
            previous = worker.submit(read_session_fingerprints, path).result(timeout=10)
            store.sessions.set_title("chat", "After")
            after, _ = worker.submit(_session_rows_sig, path, None).result(timeout=10)
            current = worker.submit(read_session_fingerprints, path).result(timeout=10)
        assert before != after
        assert previous and current and previous["chat"] != current["chat"]
        assert opens == []

    # The watcher neither owns the store nor keeps a private connection between polls.
    assert not has_live_connection(path)
    assert _session_rows_sig(path, None)[0] == after
    assert opens == [path]


@pytest.mark.requires_wal
def test_session_watch_leaves_the_last_reader_for_foreground_work(tmp_path, monkeypatch):
    """When the other slots are busy even a warm pool needs the ordinary independent read."""
    path = tmp_path / "state.db"
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        seed_session(store, "chat", "cli", title="Chat")
        holder = raw_holder(store)
        capacity = holder._read_pool.maxsize
        ready = threading.Barrier(capacity, timeout=10)
        release = threading.Event()

        def busy_reader():
            with holder._read_ctx(pooled_only=True) as conn:
                assert conn is not None
                ready.wait()
                assert release.wait(15)

        with ThreadPoolExecutor(capacity - 1) as workers:
            pending = [workers.submit(busy_reader) for _ in range(capacity - 1)]
            try:
                ready.wait()
                assert store.sessions.get_title("chat") == "Chat"
                opens = count_reader_opens(monkeypatch)
                assert _session_rows_sig(path, None)[0][0] == "revision"
                assert opens == [path]
            finally:
                release.set()
            for reader in pending:
                reader.result()
