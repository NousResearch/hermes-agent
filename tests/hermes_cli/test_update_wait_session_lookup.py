"""Session id and title enrichment of update active-work units, read from each profile's store.

Every case seeds a real store through the persistence interface and observes ``collect_update_active_work()``;
the control socket is stubbed so the gateway answers with the unit under test.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli.web_routers import update_wait
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope

KEY = "agent:main:telegram:dm"


def _seed(home: Path, *rows: tuple[str, str | None, str | None, float | None]) -> None:
    """Create ``home``'s store with ``(id, title, session_key, last_activity_at)`` rows."""
    home.mkdir(parents=True, exist_ok=True)
    with open_persistence(profile_scope(home=home), eager=True) as store:
        for session_id, title, session_key, activity in rows:
            store.sessions.create(NewSession(session_id=SessionId(session_id), source="telegram", session_key=session_key))
            if title is not None:
                store.sessions.set_title(SessionId(session_id), title)
            if activity is not None:
                store.sessions.touch_activity(SessionId(session_id), at=activity)


def _collect(monkeypatch: pytest.MonkeyPatch, home: Path, unit: dict) -> dict:
    monkeypatch.setattr(update_wait, "_candidate_gateway_homes", lambda: [home])
    monkeypatch.setattr(
        "gateway.control_socket.query_gateway_control",
        lambda _home, _verb, timeout=1.5: {"pid": 4242, "active_work": [dict(unit, pid=4242)]},
    )
    items = update_wait.collect_update_active_work()
    assert len(items) == 1
    return items[0]


def _identity(item: dict) -> tuple:
    return item["session_id"], item["title"]


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "hermes"


def test_unit_with_a_stored_session_id_reads_its_title(monkeypatch, home):
    _seed(home, ("sess-1", "Release notes", None, None))
    assert _identity(_collect(monkeypatch, home, {"kind": "chat", "session": "sess-1"})) == ("sess-1", "Release notes")


def test_unit_with_a_route_reads_the_most_recently_active_session_on_that_key(monkeypatch, home):
    now = time.time()
    _seed(
        home,
        ("tg-old", "Older thread", KEY, now + 50),
        ("tg-new", "Newer thread", KEY, None),
        ("tg-other", "Other chat", "agent:main:telegram:group", now + 100),
    )
    # tg-new started later, but tg-old's activity stamp is newer, so the route resolves to tg-old.
    item = _collect(monkeypatch, home, {"kind": "chat", "session": KEY})
    assert _identity(item) == ("tg-old", "Older thread")
    assert item["session_key"] == KEY


def test_id_lookup_wins_over_the_route_even_when_the_row_has_no_title(monkeypatch, home):
    now = time.time()
    _seed(home, ("parent-1", None, None, None), ("tg-1", "Keyed thread", KEY, now + 10))
    unit = {"kind": "chat", "route": KEY, "parent_session_id": "parent-1"}
    assert _identity(_collect(monkeypatch, home, unit)) == ("parent-1", None)


def test_unknown_id_falls_back_to_the_route(monkeypatch, home):
    _seed(home, ("tg-1", "Keyed thread", KEY, None))
    unit = {"kind": "chat", "route": KEY, "parent_session_id": "gone"}
    assert _identity(_collect(monkeypatch, home, unit)) == ("tg-1", "Keyed thread")


def test_neither_id_nor_route_matches(monkeypatch, home):
    _seed(home, ("tg-1", "Keyed thread", KEY, None))
    unit = {"kind": "chat", "route": "agent:main:telegram:group", "parent_session_id": "gone"}
    assert _identity(_collect(monkeypatch, home, unit)) == ("gone", None)


def test_untitled_and_whitespace_titles_read_as_none(monkeypatch, home):
    _seed(home, ("sess-1", None, None, None), ("sess-2", None, None, None))
    conn = sqlite3.connect(home / "state.db")
    conn.execute("UPDATE sessions SET title = ? WHERE id = ?", ("   ", "sess-2"))
    conn.commit()
    conn.close()
    assert _identity(_collect(monkeypatch, home, {"kind": "chat", "session": "sess-1"})) == ("sess-1", None)
    assert _identity(_collect(monkeypatch, home, {"kind": "chat", "session": "sess-2"})) == ("sess-2", None)


def test_blob_title_reads_as_its_text_form(monkeypatch, home):
    _seed(home, ("sess-1", None, None, None))
    conn = sqlite3.connect(home / "state.db")
    conn.execute("UPDATE sessions SET title = ? WHERE id = ?", (b"Legacy title", "sess-1"))
    conn.commit()
    conn.close()
    item = _collect(monkeypatch, home, {"kind": "chat", "session": "sess-1"})
    # QUIRK: SQLite lets a TEXT column hold a BLOB; the payload carries str() of it, never bytes.
    assert _identity(item) == ("sess-1", "b'Legacy title'")
    json.dumps(item)


def test_blob_session_id_on_a_route_reads_as_its_text_form(monkeypatch, home):
    _seed(home, ("tg-1", "Keyed thread", KEY, None))
    conn = sqlite3.connect(home / "state.db")
    conn.execute("UPDATE sessions SET id = ? WHERE id = ?", (b"tg-1", "tg-1"))
    conn.commit()
    conn.close()
    item = _collect(monkeypatch, home, {"kind": "chat", "session": KEY})
    # QUIRK: as for titles, a BLOB id reaches the payload as str() of it.
    assert _identity(item) == ("b'tg-1'", "Keyed thread")
    json.dumps(item)


def test_delegation_unit_reads_the_session_id_but_keeps_its_goal_title(monkeypatch, home):
    _seed(home, ("tg-1", "Keyed thread", KEY, None))
    unit = {"kind": "delegation", "route": KEY, "goal": "Summarize logs", "delegation_id": "d1"}
    assert _identity(_collect(monkeypatch, home, unit)) == ("tg-1", "Summarize logs")


def test_missing_store_keeps_the_unit_id(monkeypatch, home):
    home.mkdir(parents=True)
    assert _identity(_collect(monkeypatch, home, {"kind": "chat", "session": "sess-1"})) == ("sess-1", None)
    assert not (home / "state.db").exists()


def test_empty_store_file_keeps_the_unit_id(monkeypatch, home):
    home.mkdir(parents=True)
    (home / "state.db").write_bytes(b"")
    assert _identity(_collect(monkeypatch, home, {"kind": "chat", "session": "sess-1"})) == ("sess-1", None)


def test_store_without_a_sessions_table_keeps_the_unit_id(monkeypatch, home):
    home.mkdir(parents=True)
    conn = sqlite3.connect(home / "state.db")
    conn.execute("CREATE TABLE unrelated (x INTEGER)")
    conn.commit()
    conn.close()
    unit = {"kind": "chat", "route": KEY, "parent_session_id": "sess-1"}
    assert _identity(_collect(monkeypatch, home, unit)) == ("sess-1", None)


def test_unreadable_store_keeps_the_unit_id(monkeypatch, home):
    home.mkdir(parents=True)
    (home / "state.db").write_bytes(b"not a sqlite database" * 512)
    assert _identity(_collect(monkeypatch, home, {"kind": "chat", "session": "sess-1"})) == ("sess-1", None)


def test_unreadable_store_leaves_the_process_store_error_alone(monkeypatch, home):
    import storage_user_copy

    home.mkdir(parents=True)
    (home / "state.db").write_bytes(b"not a sqlite database" * 512)
    prior = storage_user_copy.get_last_init_error()
    storage_user_copy.set_last_init_error("served profile's own failure")
    try:
        _collect(monkeypatch, home, {"kind": "chat", "session": "sess-1"})
        assert storage_user_copy.get_last_init_error() == "served profile's own failure"
    finally:
        storage_user_copy.set_last_init_error(prior)


def test_profile_naming_an_unknown_store_provider_keeps_the_unit_id(monkeypatch, home):
    _seed(home, ("sess-1", "Release notes", None, None))
    (home / "config.yaml").write_text("persistence:\n  provider: no-such-provider\n")
    assert _identity(_collect(monkeypatch, home, {"kind": "chat", "session": "sess-1"})) == ("sess-1", None)


def test_route_only_delegation_under_an_unknown_store_provider_reports_no_session_id(monkeypatch, home):
    _seed(home, ("tg-1", "Keyed thread", KEY, None))
    (home / "config.yaml").write_text("persistence:\n  provider: no-such-provider\n")
    unit = {"kind": "delegation", "route": KEY, "goal": "Summarize logs", "delegation_id": "d1"}
    assert _identity(_collect(monkeypatch, home, unit)) == (None, "Summarize logs")


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads files regardless of mode")
def test_store_without_read_permission_keeps_the_unit_id(monkeypatch, home):
    _seed(home, ("sess-1", "Release notes", None, None))
    db = home / "state.db"
    db.chmod(0)
    try:
        assert _identity(_collect(monkeypatch, home, {"kind": "chat", "session": "sess-1"})) == ("sess-1", None)
    finally:
        db.chmod(0o600)


def test_locked_store_keeps_the_unit_id_within_the_wait_budget(monkeypatch, home):
    _seed(home, ("sess-1", "Release notes", None, None))
    holder = sqlite3.connect(home / "state.db", timeout=0)
    try:
        holder.execute("PRAGMA locking_mode=EXCLUSIVE")
        holder.execute("BEGIN EXCLUSIVE")
        started = time.monotonic()
        item = _collect(monkeypatch, home, {"kind": "chat", "session": "sess-1"})
        elapsed = time.monotonic() - started
    finally:
        holder.rollback()
        holder.close()
    assert _identity(item) == ("sess-1", None)
    assert elapsed < 5.0
