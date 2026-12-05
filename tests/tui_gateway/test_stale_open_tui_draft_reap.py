"""Tests for the recurring reap of abandoned OPEN, untitled ``tui`` draft rows.

A TUI tab that crashed, was closed while its process died, or was simply abandoned leaves its
row open and untitled forever: the row weighs on every live-session iteration and stays in the
session listing, and no client will ever resume it. The startup orphan sweep closes such rows,
but it runs ONCE per process, so a long-lived gateway never collects the drafts abandoned after
its startup (``tui_gateway/session_reaper.py::_reap_stale_open_tui_drafts``).

The row is CLOSED (``startup_orphan_reap``, a recoverable reason) and AUTO-ARCHIVED, never
deleted: the id stays resumable, and a later resume reopens the row and drops the auto-archive
provenance, so the conversation returns to the listing with its transcript.

Every test here runs against the REAL store (SQLite), not a mock: the bug is a SQL predicate
and a write, so a mocked call would pass against the very defect it is meant to catch.
"""

from __future__ import annotations

import time

from persistence.conversation.sessions import RECOVERABLE_END_REASONS
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_admission, seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tui_gateway import server

IDLE_S = 6 * 3600
STALE = IDLE_S * 4  # comfortably past the TTL


def _seed_empty_tui(db, session_id, *, age_s=STALE, title=None, pinned=False, source="tui"):
    """An OPEN, untitled, message-less ``tui`` row aged ``age_s`` seconds: the abandoned-draft shape."""
    seed_session(db, session_id, source)
    if title is not None:
        db.sessions.set_title(session_id, title)
    if pinned:
        db.sessions.set_pinned(session_id, True)
    started = time.time() - age_s
    raw_holder(db)._execute_write(
        lambda conn: conn.execute(
            "UPDATE sessions SET started_at = ? WHERE id = ?", (started, session_id)))
    return session_id


class TestReapStaleOpenTuiDrafts:
    def test_closes_and_hides_the_abandoned_draft(self, monkeypatch, tmp_path):
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "ghost-draft")
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        reaped = server._reap_stale_open_tui_drafts()

        assert reaped == ["ghost-draft"]
        row = session_row(db, "ghost-draft")
        # CLOSED with a recoverable reason, so a later resume can revive the row.
        assert row["ended_at"] is not None
        assert row["end_reason"] == "startup_orphan_reap"
        assert "startup_orphan_reap" in RECOVERABLE_END_REASONS
        # AUTO-ARCHIVED, so it leaves the session listing.
        assert row["archived"]
        assert row["auto_archived"]

    def test_row_is_not_deleted_and_stays_resumable(self, monkeypatch, tmp_path):
        """The id must survive: a deleted id is retired and cannot be recreated."""
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "resumable-draft")
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        assert server._reap_stale_open_tui_drafts() == ["resumable-draft"]
        # The row is still there (not deleted).
        assert session_row(db, "resumable-draft") is not None
        # A resume reopens it and restores its visibility.
        db.sessions.reopen("resumable-draft")
        revived = session_row(db, "resumable-draft")
        assert revived["ended_at"] is None
        assert revived["end_reason"] is None
        assert not revived["archived"]

    def test_spares_a_live_in_memory_tab(self, monkeypatch, tmp_path):
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "live-tab")
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {"live-tab": {"session_key": "live-tab"}})

        assert server._reap_stale_open_tui_drafts() == []
        assert session_row(db, "live-tab")["ended_at"] is None

    def test_spares_a_titled_or_non_empty_row(self, monkeypatch, tmp_path):
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "titled-draft", title="a real conversation")
        _seed_empty_tui(db, "chatty-draft")
        seed_messages(db, "chatty-draft", {"role": "user", "content": "hello"})
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        assert server._reap_stale_open_tui_drafts() == []
        for sid in ("titled-draft", "chatty-draft"):
            assert session_row(db, sid)["ended_at"] is None

    def test_spares_a_fresh_draft(self, monkeypatch, tmp_path):
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "fresh-draft", age_s=60)
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        assert server._reap_stale_open_tui_drafts() == []
        assert session_row(db, "fresh-draft")["ended_at"] is None

    def test_spares_a_pinned_row(self, monkeypatch, tmp_path):
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "pinned-draft", pinned=True)
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        assert server._reap_stale_open_tui_drafts() == []
        assert session_row(db, "pinned-draft")["ended_at"] is None

    def test_spares_a_row_a_live_backend_owns(self, monkeypatch, tmp_path):
        """A live backend that started BEFORE the row could still own it.

        Ownership is inferred from the heartbeat: a backend owns a row only if it was
        alive before the row started (within the grace), so the backend here started
        before the draft did and its heartbeat is fresh.
        """
        db = storage_handle(tmp_path)
        now = time.time()
        _seed_empty_tui(db, "owned-draft", age_s=2 * IDLE_S)
        db.maintenance.register_backend_heartbeat(
            backend_id="backend-1", pid=1234, started_at=now - 3 * IDLE_S,
            last_heartbeat=now)
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        assert server._reap_stale_open_tui_drafts() == []
        assert session_row(db, "owned-draft")["ended_at"] is None

    def test_dead_backend_does_not_protect_a_row(self, monkeypatch, tmp_path):
        """The negative control for the heartbeat spare: a backend whose heartbeat
        has expired is dead, so its row is fair game.
        """
        db = storage_handle(tmp_path)
        now = time.time()
        _seed_empty_tui(db, "dead-owner-draft", age_s=2 * IDLE_S)
        db.maintenance.register_backend_heartbeat(
            backend_id="backend-dead", pid=1234, started_at=now - 3 * IDLE_S,
            last_heartbeat=now - 4 * IDLE_S)
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        assert server._reap_stale_open_tui_drafts() == ["dead-owner-draft"]

    def test_spares_a_row_whose_ledger_holds_work(self, monkeypatch, tmp_path):
        """A queued admission means the row is about to be worked on, not abandoned."""
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "admitted-draft")
        seed_admission(db, "admitted-draft", "req-1", status="queued")
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        assert server._reap_stale_open_tui_drafts() == []
        assert session_row(db, "admitted-draft")["ended_at"] is None

    def test_second_run_finds_nothing(self, monkeypatch, tmp_path):
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "ghost-draft")
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        assert server._reap_stale_open_tui_drafts() == ["ghost-draft"]
        assert server._reap_stale_open_tui_drafts() == []

    def test_zero_ttl_skips_the_reap(self, monkeypatch, tmp_path):
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "ghost-draft")
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", 0.0)
        monkeypatch.setattr(server, "_sessions", {})

        assert server._reap_stale_open_tui_drafts() == []
        assert session_row(db, "ghost-draft")["ended_at"] is None


class TestReapedRowLeavesTheListing:
    def test_reaped_row_is_absent_from_the_session_listing(self, monkeypatch, tmp_path):
        """Close alone does NOT hide a row: the default list filter has no ``ended_at`` guard,
        so the reap must archive the row for it to leave the listing."""
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "ghost-draft")
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        before = _listed_ids(db)
        assert "ghost-draft" in before

        assert server._reap_stale_open_tui_drafts() == ["ghost-draft"]

        assert "ghost-draft" not in _listed_ids(db)

    def test_resumed_row_returns_to_the_listing(self, monkeypatch, tmp_path):
        db = storage_handle(tmp_path)
        _seed_empty_tui(db, "ghost-draft")
        monkeypatch.setattr(server, "_get_db", lambda: db)
        monkeypatch.setattr(server, "_SESSION_TTL_S", float(IDLE_S))
        monkeypatch.setattr(server, "_sessions", {})

        assert server._reap_stale_open_tui_drafts() == ["ghost-draft"]
        assert "ghost-draft" not in _listed_ids(db)

        db.sessions.reopen("ghost-draft")
        assert "ghost-draft" in _listed_ids(db)


def _listed_ids(db) -> set[str]:
    """The ids the session listing shows (archived rows excluded, as the listing excludes them)."""
    from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
    entries = db.sessions.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE),
                                        SessionWindow(limit=500))
    return {str(entry.session.session_id) for entry in entries}
