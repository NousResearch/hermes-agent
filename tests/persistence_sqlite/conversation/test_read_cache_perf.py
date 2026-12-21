"""Regression tests for StoreHolder generation-token read caching and methods_projects memoization (#173946)."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import portability, sessions
from tui_gateway import methods_projects


def _seed_session(holder: StoreHolder, sid: str, cwd: str, started_at: float) -> None:
    def _write(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO sessions (id, source, cwd, started_at, message_count, title) VALUES (?, 'local', ?, ?, 1, ?)",
            (sid, cwd, started_at, f"Title {sid}"),
        )
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
            (sid, f"hello from {sid}", started_at + 1.0),
        )

    holder._execute_write(_write)


def test_distinct_session_cwds_and_list_sessions_rich_cache_and_invalidation(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    holder = StoreHolder(db_path)
    try:
        now = time.time() - 100.0
        _seed_session(holder, "s1", "/tmp/proj-a", now)

        # Warm cache
        cwds1 = portability.distinct_session_cwds(holder)
        assert cwds1 == [{"cwd": "/tmp/proj-a", "sessions": 1, "last_active": now}]

        # Mutating returned dict must not corrupt cache
        cwds1[0]["cwd"] = "/mutated"
        cwds2 = portability.distinct_session_cwds(holder)
        assert cwds2[0]["cwd"] == "/tmp/proj-a"

        # Repeated list_sessions_rich returns same rows; mutating returned dict must not corrupt cache
        listed1 = sessions.list_sessions_rich(holder, limit=10, order_by_last_active=True)
        assert [r["id"] for r in listed1] == ["s1"]
        listed1[0]["title"] = "MUTATED"
        listed2 = sessions.list_sessions_rich(holder, limit=10, order_by_last_active=True)
        assert listed2[0]["title"] == "Title s1"

        # In-process write invalidates immediately
        _seed_session(holder, "s2", "/tmp/proj-b", now + 10.0)
        cwds3 = portability.distinct_session_cwds(holder)
        assert {r["cwd"] for r in cwds3} == {"/tmp/proj-a", "/tmp/proj-b"}
        listed3 = sessions.list_sessions_rich(holder, limit=10, order_by_last_active=True)
        assert [r["id"] for r in listed3] == ["s2", "s1"]

        # External-connection commit invalidates immediately via PRAGMA data_version
        ext = sqlite3.connect(db_path)
        try:
            ext.execute(
                "INSERT INTO sessions (id, source, cwd, started_at, message_count, title) VALUES (?, 'local', ?, ?, 1, ?)",
                ("s3", "/tmp/proj-c", now + 20.0, "Title s3"),
            )
            ext.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                ("s3", "hello from s3", now + 21.0),
            )
            ext.commit()
        finally:
            ext.close()

        cwds4 = portability.distinct_session_cwds(holder)
        assert {r["cwd"] for r in cwds4} == {"/tmp/proj-a", "/tmp/proj-b", "/tmp/proj-c"}
        listed4 = sessions.list_sessions_rich(holder, limit=10, order_by_last_active=True)
        assert [r["id"] for r in listed4] == ["s3", "s2", "s1"]
    finally:
        holder.close()


def test_non_workspace_dirs_respects_monkeypatched_home(tmp_path: Path, monkeypatch) -> None:
    home_a = tmp_path / "home_a"
    home_b = tmp_path / "home_b"
    home_a.mkdir()
    home_b.mkdir()
    methods_projects._non_workspace_dirs_for_home.cache_clear()

    monkeypatch.setenv("HOME", str(home_a))
    nw_a = methods_projects._non_workspace_dirs()
    assert os.path.normcase(os.path.realpath(str(home_a))) in nw_a
    assert os.path.normcase(os.path.realpath(str(home_b))) not in nw_a

    monkeypatch.setenv("HOME", str(home_b))
    nw_b = methods_projects._non_workspace_dirs()
    assert os.path.normcase(os.path.realpath(str(home_b))) in nw_b
