"""GET /api/sessions/{session_id} returns projected list facets (unread, last_active, preview).

Regression for PR #164611 review finding: single-row delta refreshes read
``GET /api/sessions/{session_id}`` and need ``unread``, ``last_active``, and ``preview``
matching the list projection so new replies flip a read chat back to unread.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import subprocess
import time
from pathlib import Path

from hermes_cli.web_routers import sessions as sessions_router
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionId
from persistence_assembly import open_persistence, profile_scope


def test_get_session_detail_returns_unread_last_active_and_preview(tmp_path: Path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    store = open_persistence(profile_scope(home=home))
    try:
        sid = store.sessions.create(NewSession(session_id=SessionId("chat-unread-1"), source="desktop", model="test-model"))
        store.sessions.set_title(sid, "Previously Read Chat")
        t1 = time.time() - 60.0
        store.messages.append(sid, NewMessage(role="user", content="First question here", timestamp=t1))
        store.messages.append(sid, NewMessage(role="assistant", content="First answer", timestamp=t1 + 1.0))
        # Mark read after the first exchange.
        store.sessions.set_read(sid, True)
    finally:
        store.close()

    detail_read = asyncio.run(sessions_router.get_session_detail("chat-unread-1"))
    assert detail_read["unread"] is False
    assert detail_read["preview"] == "First question here"
    assert isinstance(detail_read["last_active"], float) and detail_read["last_active"] > 0

    # A new reply lands after the last_read_at watermark from another process/turn.
    store = open_persistence(profile_scope(home=home))
    try:
        t2 = time.time() + 10.0
        store.messages.append(SessionId("chat-unread-1"), NewMessage(role="assistant", content="Fresh reply", timestamp=t2))
    finally:
        store.close()

    detail_unread = asyncio.run(sessions_router.get_session_detail("chat-unread-1"))
    assert detail_unread["unread"] is True
    assert detail_unread["last_active"] >= t2 - 0.01
    assert detail_unread["preview"] == "First question here"


def test_get_session_detail_resolves_linked_worktree_common_repo_root(tmp_path: Path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    main_repo = tmp_path / "main-repo"
    main_repo.mkdir()
    subprocess.run(["git", "init", str(main_repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(main_repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(main_repo), "config", "user.name", "Test"], check=True)
    (main_repo / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(main_repo), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(main_repo), "commit", "-m", "init"], check=True, capture_output=True)

    linked_wt = tmp_path / "linked-wt"
    subprocess.run(
        ["git", "-C", str(main_repo), "worktree", "add", str(linked_wt), "-b", "wt-branch"],
        check=True,
        capture_output=True,
    )
    loose_dir = tmp_path / "loose-dir"
    loose_dir.mkdir()
    deleted_dir = tmp_path / "deleted-wt"

    store = open_persistence(profile_scope(home=home))
    try:
        store.sessions.create(
            NewSession(
                session_id=SessionId("chat-wt-null-root"),
                source="acp",
                model="test-model",
                cwd=str(linked_wt),
                git_repo_root=None,
            )
        )
        store.sessions.create(
            NewSession(
                session_id=SessionId("chat-wt-stale-root"),
                source="acp",
                model="test-model",
                cwd=str(linked_wt),
                git_repo_root=str(linked_wt),
            )
        )
        store.sessions.create(
            NewSession(
                session_id=SessionId("chat-loose"),
                source="desktop",
                model="test-model",
                cwd=str(loose_dir),
                git_repo_root=None,
            )
        )
        store.sessions.create(
            NewSession(
                session_id=SessionId("chat-deleted-wt"),
                source="acp",
                model="test-model",
                cwd=str(deleted_dir),
                git_repo_root="/persisted/main-repo",
            )
        )
    finally:
        store.close()

    expected_main = str(main_repo.resolve()).replace("\\", "/")

    wt_null = asyncio.run(sessions_router.get_session_detail("chat-wt-null-root"))
    assert wt_null["git_repo_root"] == expected_main

    wt_stale = asyncio.run(sessions_router.get_session_detail("chat-wt-stale-root"))
    assert wt_stale["git_repo_root"] == expected_main

    loose = asyncio.run(sessions_router.get_session_detail("chat-loose"))
    assert loose["git_repo_root"] is None

    deleted = asyncio.run(sessions_router.get_session_detail("chat-deleted-wt"))
    assert deleted["git_repo_root"] == "/persisted/main-repo"


def test_get_session_detail_handles_open_recovered_chat_with_untrusted_timestamps(tmp_path: Path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    store = open_persistence(profile_scope(home=home))
    try:
        store.sessions.create(
            NewSession(session_id=SessionId("chat-recovered-untrusted"), source="desktop", model="test-model")
        )
    finally:
        store.close()

    conn = sqlite3.connect(str(home / "state.db"))
    try:
        conn.execute(
            "UPDATE sessions SET started_at = -1.0, last_activity_at = NULL, ended_at = NULL WHERE id = ?",
            ("chat-recovered-untrusted",),
        )
        conn.commit()
    finally:
        conn.close()

    detail = asyncio.run(sessions_router.get_session_detail("chat-recovered-untrusted"))
    assert detail["id"] == "chat-recovered-untrusted"
    assert detail["last_active"] is None
    assert detail["is_active"] is False


def test_get_session_detail_tells_a_compaction_from_a_branch(tmp_path: Path, monkeypatch):
    """Both rows point at a parent; only the kind says which one continues the same chat."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    store = open_persistence(profile_scope(home=home))
    try:
        root = store.sessions.create(NewSession(session_id=SessionId("root"), source="desktop", model="m"))
        store.sessions.end(root, "compression")
        store.sessions.create(
            NewSession(session_id=SessionId("tip"), source="desktop", model="m", parent_session_id=root))
        store.sessions.create(NewSession(
            session_id=SessionId("branch"), source="desktop", model="m", parent_session_id=root,
            model_config={"_branched_from": "root"}))
    finally:
        store.close()

    kinds = {sid: asyncio.run(sessions_router.get_session_detail(sid)).get("continuation_kind")
             for sid in ("root", "tip", "branch")}
    assert kinds == {"root": None, "tip": "compression", "branch": None}


def test_get_session_detail_reports_live_is_running_distinct_from_is_active(tmp_path: Path, monkeypatch):
    """GET /api/sessions/{id} reports truthful live is_running (active turn lease) vs 300s is_active (#175950)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    sid = SessionId("chat-cli-lease-1")
    holder = f"canonical:{os.getpid()}:test"
    store = open_persistence(profile_scope(home=home))
    try:
        store.sessions.create(NewSession(session_id=sid, source="cli", model="test-model"))
        store.messages.append(sid, NewMessage(role="user", content="hello", timestamp=time.time()))
    finally:
        store.close()

    idle = asyncio.run(sessions_router.get_session_detail("chat-cli-lease-1"))
    assert idle["is_active"] is True
    assert idle["is_running"] is False

    store = open_persistence(profile_scope(home=home))
    try:
        store.coordination.try_acquire_turn_lease(session_id=sid, holder=holder, ttl_seconds=300.0)
    finally:
        store.close()

    running = asyncio.run(sessions_router.get_session_detail("chat-cli-lease-1"))
    assert running["is_active"] is True
    assert running["is_running"] is True

    store = open_persistence(profile_scope(home=home))
    try:
        store.coordination.release_turn_lease(session_id=sid, holder=holder)
    finally:
        store.close()

    finished = asyncio.run(sessions_router.get_session_detail("chat-cli-lease-1"))
    assert finished["is_active"] is True
    assert finished["is_running"] is False
