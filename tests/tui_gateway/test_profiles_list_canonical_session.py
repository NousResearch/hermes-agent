"""Tests: profiles.list ``canonical_session`` registry summaries.

Why: a bot's canonical forever-chat has exactly ONE identity — the session
titled "Bot Chat" on that bot's profile (core UNIQUE(title) makes it a
registry of at most one row). The desktop BOTS roster previews it and clicks
open it, so the gateway resolves the registry row server-side on every
``profiles.list`` and reports it per profile as ``canonical_session``. No
client ever passes a session pointer: the previous ``preferred_session_ids``
pin-verification contract is REMOVED (pointers dangle; names cannot).

Contract under test:
- Every profile row (with include_sessions on) carries ``canonical_session``:
  a summary dict when a "Bot Chat" row exists, ``None`` when it does not
  (no row, denied internal source, deliberately archived; a row archived by
  a recoverable accident — ws_orphan_reap/agent_close — is resurrected,
  #92687).
- Summary keys: ``id`` (the durable registry row), ``resolved_id`` (live
  compression tip; equal to ``id`` when uncompressed), ``root_title``,
  ``title``, ``preview`` (newest user/assistant text at the tip),
  ``started_at``, ``last_active``, ``message_count``.
- Hidden rows resolve (canonical chats are always hidden).
- ``last_session`` behaviour is unchanged in every case.
- ``include_sessions: false`` skips resolution entirely.
- Resolution reads each profile's OWN state.db (strict per-profile scoping).
"""

from __future__ import annotations

import json

import pytest

from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY

import tui_gateway.server as srv
from persistence.conversation.messages import ConversationRequest, TranscriptView
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation, session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Temp HERMES_HOME with the default profile plus one named profile."""
    h = tmp_path / ".hermes"
    (h / "profiles" / "ops").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(h))
    return h


def _db(profile_dir):
    from persistence_assembly import open_persistence, profile_scope

    return open_persistence(profile_scope(home=profile_dir))


def _add_session(db, sid, *, source="cli", title="", ts, text, hidden=False,
                 parent=None, end_reason=None, archived=False):
    """Create one session with a single user message at an exact timestamp."""
    seed_session(db, sid, source, parent_session_id=parent)
    seed_messages(db, sid, {"role": "user", "content": text, "timestamp": ts})

    def stamp(conn):
        conn.execute("UPDATE sessions SET title = ? WHERE id = ?", (title, sid))
        if end_reason:
            # Mark ended AFTER appending: the DB (correctly) refuses writes
            # to a compression-closed session.
            conn.execute(
                "UPDATE sessions SET ended_at = ?, end_reason = ? WHERE id = ?",
                (ts + 1, end_reason, sid),
            )
        if archived:
            conn.execute(
                "UPDATE sessions SET archived = 1 WHERE id = ?", (sid,))

    raw_holder(db)._execute_write(stamp)
    if hidden:
        db.sessions.set_hidden(sid, True)


def _profiles(params):
    envelope = srv._methods["profiles.list"](1, params)
    return envelope["result"]["profiles"]


def _row(profiles, name):
    return next(p for p in profiles if p["name"] == name)


def _resume(params, monkeypatch):
    """Cold resume far enough to read the remapped stored id, no agent build."""
    monkeypatch.setattr(srv, "_schedule_resume_hydration", lambda *a, **k: None)
    monkeypatch.setattr(srv, "_schedule_session_cap_enforcement", lambda *a, **k: None)
    monkeypatch.setattr(srv, "_enable_gateway_prompts", lambda: None)
    known = set(srv._sessions)
    try:
        return srv._methods["session.resume"](1, {
            **params,
            "defer_history": True,
            "omit_messages": True,
        })
    finally:
        for sid in [s for s in srv._sessions if s not in known]:
            srv._sessions.pop(sid, None)


# ---------------------------------------------------------------------------
# canonical_session resolution
# ---------------------------------------------------------------------------



def test_canonical_session_reports_shared_read_state(home):
    """The roster's canonical_session carries the tip's read watermark so every
    device paints the same Bot Chat dot (read elsewhere clears it; a reply that
    landed while closed lights it)."""
    db = _db(home)
    _add_session(db, "forever1", title="Bot Chat", ts=1000, text="forever chat content")

    canonical = _row(_profiles({}), "default")["canonical_session"]
    # Never tracked: legacy rule says read, and there is no watermark yet.
    assert canonical["unread"] is False
    assert canonical["last_read_at"] is None

    db.sessions.set_read("forever1", False)
    canonical = _row(_profiles({}), "default")["canonical_session"]
    assert canonical["unread"] is True

    db.sessions.set_read("forever1", True)
    read_at = db.sessions.get("forever1").last_read_at
    # A heartbeat after the read moves recency, not the read state.
    db.sessions.touch_activity("forever1", read_at + 60, provenance="agent.compression")
    canonical = _row(_profiles({}), "default")["canonical_session"]
    assert canonical["unread"] is False
    assert canonical["last_read_at"] == read_at

    seed_messages(db, "forever1", {"role": "assistant", "content": "reply", "timestamp": read_at + 30})
    assert _row(_profiles({}), "default")["canonical_session"]["unread"] is True
    db.close()


def test_canonical_session_is_the_bot_chat_row_not_latest(home):
    db = _db(home)
    _add_session(db, "forever1", title="Bot Chat", ts=1000, text="forever chat content")
    _add_session(db, "other1", title="Scratch", ts=2000, text="scratch pad content")
    db.close()

    row = _row(_profiles({}), "default")

    canonical = row["canonical_session"]
    assert canonical["id"] == "forever1"
    assert canonical["resolved_id"] == "forever1"
    assert canonical["root_title"] == "Bot Chat"
    assert canonical["title"] == "Bot Chat"
    assert "forever chat content" in canonical["preview"]
    # last_session keeps its own contract: the most recently active session.
    assert row["last_session"]["id"] == "other1"


def test_canonical_session_resolves_hidden_row(home):
    db = _db(home)
    _add_session(db, "hiddenchat", title="Bot Chat", ts=1000,
                 text="hidden bot chat content", hidden=True)
    _add_session(db, "visible1", title="Visible", ts=2000, text="visible content")
    db.close()

    row = _row(_profiles({}), "default")

    # Canonical chats are always hidden — the registry lookup must see them.
    assert row["canonical_session"] is not None
    assert row["canonical_session"]["id"] == "hiddenchat"
    assert "hidden bot chat content" in row["canonical_session"]["preview"]
    # …while the generic latest-session listing still excludes hidden rows.
    assert row["last_session"]["id"] == "visible1"


def test_canonical_session_none_when_no_bot_chat_row(home):
    db = _db(home)
    _add_session(db, "real1", title="Real", ts=1000, text="real content")
    db.close()

    row = _row(_profiles({}), "default")

    assert row["canonical_session"] is None
    assert row["last_session"]["id"] == "real1"


def test_canonical_session_denied_internal_source_returns_none(home):
    db = _db(home)
    _add_session(db, "toolrun", source="tool", title="Bot Chat", ts=1000, text="tool output")
    _add_session(db, "human1", title="Human", ts=2000, text="human content")
    db.close()

    row = _row(_profiles({}), "default")

    # Internal sources (tool sub-agent runs, kanban workers) are not
    # conversations — a registry row minted by one resolves as absent.
    assert row["canonical_session"] is None


def test_canonical_session_resolves_compression_tip(home):
    db = _db(home)
    _add_session(db, "root1", title="Bot Chat", ts=1000,
                 text="pre-compression content", end_reason="compression")
    _add_session(db, "tip1", title="Bot Chat (continued)", ts=3000,
                 text="post-compression content", parent="root1")
    _add_session(db, "other1", title="Other", ts=4000, text="other content")
    db.close()

    row = _row(_profiles({}), "default")

    canonical = row["canonical_session"]
    # The registry row keeps its durable identity; the summary comes from the
    # live tip.
    assert canonical["id"] == "root1"
    assert canonical["resolved_id"] == "tip1"
    assert canonical["root_title"] == "Bot Chat"
    assert canonical["title"] == "Bot Chat (continued)"
    assert "post-compression content" in canonical["preview"]


def test_canonical_session_names_the_ids_an_older_version_split_off(home):
    """Older compactions moved the title to a new session: a tab opened before still names the first (#172337)."""
    db = _db(home)
    _add_session(db, "first", title=None, ts=1000, text="Please plan the garden", end_reason="compression")
    _add_session(db, "second", title=None, ts=2000, text="more", parent="first", end_reason="compression")
    _add_session(db, "live", title="Bot Chat", ts=3000, text="Now the greenhouse", parent="second")
    db.close()

    canonical = _row(_profiles({}), "default")["canonical_session"]
    assert (canonical["id"], canonical["resolved_id"]) == ("live", "live")
    assert canonical["earlier_ids"] == ["first", "second"]


def test_canonical_session_ignores_unmarked_normal_child(home):
    db = _db(home)
    _add_session(db, "root1", title="Bot Chat", ts=1000,
                 text="canonical bot content")
    _add_session(db, "normal1", title="Friendly greeting", ts=3000,
                 text="ordinary chat content", parent="root1")
    db.close()

    canonical = _row(_profiles({}), "default")["canonical_session"]

    assert canonical["id"] == "root1"
    assert canonical["resolved_id"] == "root1"
    assert canonical["title"] == "Bot Chat"
    assert "canonical bot content" in canonical["preview"]


# ---------------------------------------------------------------------------
# live_message_count: the count the roster's history wait can trust
# ---------------------------------------------------------------------------


def _fold_all_rows(db, sid):
    """Fold every row of one session the way an orphaned compaction mark does."""
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET active = 0, _compressed_summary = 1 WHERE session_id = ?", (sid,)))


def test_canonical_session_live_count_zero_when_all_rows_folded(home):
    db = _db(home)
    _add_session(db, "foldedchat", title="Bot Chat", ts=1000,
                 text="folded away", hidden=True)
    _fold_all_rows(db, "foldedchat")
    db.close()

    canonical = _row(_profiles({}), "default")["canonical_session"]

    # The denormalized total still advertises history no reader can serve...
    assert canonical["message_count"] > 0
    # ...while the paintable count says the open must not wait for a transcript.
    assert canonical["live_message_count"] == 0


def test_canonical_session_live_count_skips_model_only_rows_like_the_reader(home):
    """Micro-compaction's model-only rows never paint, so they must not make the open wait."""
    db = _db(home)
    _add_session(db, "modelonly", title="Bot Chat", ts=1000, text="for the model", hidden=True)
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET display_metadata = ? WHERE session_id = ?",
        (json.dumps({MODEL_ONLY_DISPLAY_METADATA_KEY: True}), "modelonly")))
    painted = conversation(db, "modelonly", ConversationRequest(view=TranscriptView.DISPLAY))
    db.close()

    canonical = _row(_profiles({}), "default")["canonical_session"]

    assert canonical["live_message_count"] == len(painted) == 0


def test_canonical_session_live_count_counts_paintable_rows(home):
    db = _db(home)
    _add_session(db, "livechat", title="Bot Chat", ts=1000,
                 text="still painted", hidden=True)
    db.close()

    canonical = _row(_profiles({}), "default")["canonical_session"]

    assert canonical["message_count"] == 1
    assert canonical["live_message_count"] == 1


def test_session_list_title_lookup_reports_live_count(home, monkeypatch):
    # The click path's exact-title lookup carries the same field.
    db = _db(home)
    _add_session(db, "folded2", title="Bot Chat", ts=1000,
                 text="click target", hidden=True)
    _fold_all_rows(db, "folded2")
    monkeypatch.setattr(srv, "_get_db", lambda: db)

    envelope = srv._methods["session.list"](1, {"title": "Bot Chat"})
    sessions = envelope["result"]["sessions"]

    assert len(sessions) == 1
    assert sessions[0]["message_count"] > 0
    assert sessions[0]["live_message_count"] == 0
    db.close()


def test_profiles_list_last_session_reports_live_count(home):
    db = _db(home)
    _add_session(db, "visible", title="Scratch", ts=1000, text="ordinary content")
    _fold_all_rows(db, "visible")
    db.close()

    row = _row(_profiles({}), "default")

    assert row["last_session"]["id"] == "visible"
    assert row["last_session"]["message_count"] > 0
    assert row["last_session"]["live_message_count"] == 0


# ---------------------------------------------------------------------------
# Recoverable-archive resurrection (#92687)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reason", ["ws_orphan_reap", "agent_close"])
def test_canonical_session_archived_by_recoverable_reason_is_resurrected(home, reason):
    # The ws-orphan reaper (and older agent cleanup) archives by ACCIDENT —
    # the canonical forever-chat must come back with the SAME id, un-archived.
    db = _db(home)
    _add_session(db, "reaped1", title="Bot Chat", ts=1000,
                 text="surviving forever chat", hidden=True,
                 end_reason=reason, archived=True)
    db.close()

    row = _row(_profiles({}), "default")

    canonical = row["canonical_session"]
    assert canonical is not None
    assert canonical["id"] == "reaped1"
    assert "surviving forever chat" in canonical["preview"]

    # Idempotence: a second listing resolves the same row again (the stale
    # end stamp was cleared, nothing re-hides or re-resurrects in a loop).
    again = _row(_profiles({}), "default")["canonical_session"]
    assert again is not None and again["id"] == "reaped1"

    # The archive flag was durably cleared, not just masked for this call —
    # and the accidental end stamp went with it.
    db = _db(home)
    try:
        fresh = session_row(db, "reaped1")
        assert not fresh["archived"]
        assert fresh["end_reason"] is None
    finally:
        db.close()


def test_resurrection_unarchives_the_whole_compression_lineage(home):
    # unarchive_recoverable_session promises lineage-wide un-archive via
    # set_session_archived: a compressed canonical chat (root + tip both
    # archived by the reaper) must fully resurrect, resolved to the tip.
    db = _db(home)
    _add_session(db, "root1", title="Bot Chat", ts=1000,
                 text="pre-compression", hidden=True,
                 end_reason="compression", archived=True)
    _add_session(db, "tip1", ts=2000, text="post-compression content",
                 parent="root1", end_reason="ws_orphan_reap", archived=True)
    db.close()

    row = _row(_profiles({}), "default")
    canonical = row["canonical_session"]
    assert canonical is not None
    assert canonical["id"] == "root1"
    assert canonical["resolved_id"] == "tip1"

    db = _db(home)
    try:
        assert not session_row(db, "root1")["archived"]
        assert not session_row(db, "tip1")["archived"]
    finally:
        db.close()


def test_canonical_session_deliberately_archived_stays_archived(home):
    # No recoverable end_reason ⇒ the user retired it on purpose: absent.
    db = _db(home)
    _add_session(db, "retired1", title="Bot Chat", ts=1000,
                 text="deliberately retired", hidden=True, archived=True)
    db.close()

    row = _row(_profiles({}), "default")
    assert row["canonical_session"] is None

    db = _db(home)
    try:
        assert session_row(db, "retired1")["archived"]
    finally:
        db.close()


def test_canonical_session_archived_with_explicit_boundary_stays_archived(home):
    # Explicit boundary reasons (session_reset) are not recoverable either.
    db = _db(home)
    _add_session(db, "reset1", title="Bot Chat", ts=1000,
                 text="reset boundary", hidden=True,
                 end_reason="session_reset", archived=True)
    db.close()

    row = _row(_profiles({}), "default")
    assert row["canonical_session"] is None


def test_non_canonical_archived_session_untouched_by_resurrection(home):
    # Ordinary sessions keep today's behavior exactly: an archived
    # non-canonical row stays archived even with a recoverable reason.
    db = _db(home)
    _add_session(db, "plain1", title="Scratch", ts=1000, text="scratch",
                 end_reason="ws_orphan_reap", archived=True)
    _add_session(db, "chat1", title="Bot Chat", ts=2000, text="forever")
    db.close()

    row = _row(_profiles({}), "default")
    assert row["canonical_session"]["id"] == "chat1"

    db = _db(home)
    try:
        assert session_row(db, "plain1")["archived"]
    finally:
        db.close()


def test_session_list_title_lookup_resurrects_recoverable_bot_chat(home, monkeypatch):
    # The exact-title registry lookup (session.list title=) — the desktop's
    # click-open path — must also resurrect instead of returning no rows.
    db = _db(home)
    _add_session(db, "reaped2", title="Bot Chat", ts=1000,
                 text="click target", hidden=True,
                 end_reason="ws_orphan_reap", archived=True)
    monkeypatch.setattr(srv, "_get_db", lambda: db)

    envelope = srv._methods["session.list"](1, {"title": "Bot Chat"})
    sessions = envelope["result"]["sessions"]
    assert len(sessions) == 1
    assert sessions[0]["id"] == "reaped2"

    # The archive flag was durably cleared.
    assert not session_row(db, "reaped2")["archived"]
    db.close()


def test_session_list_title_lookup_keeps_deliberate_archive_hidden(home, monkeypatch):
    db = _db(home)
    _add_session(db, "retired2", title="Bot Chat", ts=1000,
                 text="retired", hidden=True, archived=True)
    monkeypatch.setattr(srv, "_get_db", lambda: db)

    envelope = srv._methods["session.list"](1, {"title": "Bot Chat"})
    assert envelope["result"]["sessions"] == []
    assert session_row(db, "retired2")["archived"]
    db.close()


def test_session_list_title_lookup_ignores_unmarked_normal_child(home, monkeypatch):
    db = _db(home)
    _add_session(db, "root2", title="Bot Chat", ts=1000,
                 text="canonical click target", hidden=True)
    _add_session(db, "normal2", title="Friendly greeting", ts=3000,
                 text="ordinary click target", parent="root2")
    monkeypatch.setattr(srv, "_get_db", lambda: db)

    envelope = srv._methods["session.list"](1, {"title": "Bot Chat"})
    sessions = envelope["result"]["sessions"]

    assert len(sessions) == 1
    assert sessions[0]["id"] == "root2"
    assert sessions[0]["resolved_id"] == "root2"
    db.close()


def test_session_list_title_lookup_resolves_compression_tip(home, monkeypatch):
    db = _db(home)
    _add_session(db, "root3", title="Bot Chat", ts=1000,
                 text="pre-compression click target", hidden=True,
                 end_reason="compression")
    _add_session(db, "tip3", title="Bot Chat (continued)", ts=3000,
                 text="post-compression click target", parent="root3")
    monkeypatch.setattr(srv, "_get_db", lambda: db)

    envelope = srv._methods["session.list"](1, {"title": "Bot Chat"})
    sessions = envelope["result"]["sessions"]

    assert len(sessions) == 1
    assert sessions[0]["id"] == "root3"
    assert sessions[0]["resolved_id"] == "tip3"
    db.close()


def test_canonical_session_resurrects_despite_unmarked_normal_child(home):
    # Recoverability is judged at the compression tip, not the legacy resume
    # walker. An unmarked side chat must not hide a reaped Bot Chat.
    db = _db(home)
    _add_session(db, "reaped3", title="Bot Chat", ts=1000,
                 text="surviving forever chat", hidden=True,
                 end_reason="ws_orphan_reap", archived=True)
    _add_session(db, "normal3", title="Friendly greeting", ts=3000,
                 text="ordinary chat content", parent="reaped3")
    db.close()

    canonical = _row(_profiles({}), "default")["canonical_session"]
    assert canonical is not None
    assert canonical["id"] == "reaped3"
    assert canonical["resolved_id"] == "reaped3"

    db = _db(home)
    try:
        assert not session_row(db, "reaped3")["archived"]
    finally:
        db.close()


def test_session_resume_bot_chat_ignores_unmarked_normal_child(home, monkeypatch):
    db = _db(home)
    _add_session(db, "root4", title="Bot Chat", ts=1000,
                 text="canonical resume target", hidden=True)
    _add_session(db, "normal4", title="Friendly greeting", ts=3000,
                 text="ordinary resume target", parent="root4")
    monkeypatch.setattr(srv, "_get_db", lambda: db)

    envelope = _resume({"session_id": "root4"}, monkeypatch)
    assert "error" not in envelope, envelope
    assert envelope["result"]["resumed"] == "root4"
    assert envelope["result"]["session_key"] == "root4"
    db.close()


def test_session_resume_bot_chat_resolves_compression_tip(home, monkeypatch):
    db = _db(home)
    _add_session(db, "root5", title="Bot Chat", ts=1000,
                 text="pre-compression resume target", hidden=True,
                 end_reason="compression")
    _add_session(db, "tip5", title="Bot Chat (continued)", ts=3000,
                 text="post-compression resume target", parent="root5")
    monkeypatch.setattr(srv, "_get_db", lambda: db)

    envelope = _resume({"session_id": "root5"}, monkeypatch)
    assert "error" not in envelope, envelope
    assert envelope["result"]["resumed"] == "tip5"
    assert envelope["result"]["session_key"] == "tip5"
    db.close()


def test_session_resume_ordinary_chat_still_follows_unmarked_child(home, monkeypatch):
    db = _db(home)
    _add_session(db, "plain-root", title="Scratch", ts=1000, text="parent chat")
    _add_session(db, "plain-child", title="Follow-up", ts=3000,
                 text="child chat", parent="plain-root")
    monkeypatch.setattr(srv, "_get_db", lambda: db)

    envelope = _resume({"session_id": "plain-root"}, monkeypatch)
    assert "error" not in envelope, envelope
    assert envelope["result"]["resumed"] == "plain-child"
    db.close()


def test_deliberate_archive_after_resurrection_stays_archived(home):
    # Resurrection must clear the accidental end stamp: if ws_orphan_reap
    # survived on the row, a LATER deliberate archive (which writes no
    # end_reason) would auto-resurrect on the next lookup — permanently
    # overriding user intent.
    db = _db(home)
    _add_session(db, "cycle1", title="Bot Chat", ts=1000,
                 text="reaped then retired", hidden=True,
                 end_reason="ws_orphan_reap", archived=True)
    db.close()

    # First lookup resurrects (accidental archive).
    row = _row(_profiles({}), "default")
    assert row["canonical_session"] is not None

    # User now deliberately archives the resurrected row.
    db = _db(home)
    assert session_row(db, "cycle1")["end_reason"] is None  # stamp cleared
    db.sessions.set_archived("cycle1", True)
    db.close()

    # Second lookup must respect the deliberate archive.
    row = _row(_profiles({}), "default")
    assert row["canonical_session"] is None


# ---------------------------------------------------------------------------
# Contract guards
# ---------------------------------------------------------------------------


def test_include_sessions_false_skips_canonical(home):
    db = _db(home)
    _add_session(db, "s1", title="Bot Chat", ts=1000, text="content")
    db.close()

    row = _row(_profiles({"include_sessions": False}), "default")
    assert "last_session" not in row
    assert "canonical_session" not in row


def test_canonical_session_scoped_per_profile_db(home):
    # A "Bot Chat" row in BOTH profiles' state.db files, different content —
    # each roster row must summarize its own profile's database.
    default_db = _db(home)
    _add_session(default_db, "chat-default", title="Bot Chat", ts=1000,
                 text="default profile content")
    default_db.close()

    ops_db = _db(home / "profiles" / "ops")
    _add_session(ops_db, "chat-ops", title="Bot Chat", ts=1000,
                 text="ops profile content")
    ops_db.close()

    rows = _profiles({})
    assert "default profile content" in _row(rows, "default")["canonical_session"]["preview"]
    assert "ops profile content" in _row(rows, "ops")["canonical_session"]["preview"]


def test_profiles_list_opens_session_db_read_only(home, monkeypatch):
    """Roster inspection must not take a writable store handle (20s lock patience)."""
    import persistence_assembly

    db = _db(home)
    _add_session(db, "bot", title="Bot Chat", ts=1000, text="hello")
    db.close()

    seen = []
    real_reader, real_writer = persistence_assembly.open_persistence_reader, persistence_assembly.open_persistence

    def reader(target):
        seen.append("reader")
        return real_reader(target)

    def writer(*args, **kwargs):
        seen.append("writer")
        return real_writer(*args, **kwargs)

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", reader)
    monkeypatch.setattr(persistence_assembly, "open_persistence", writer)

    row = _row(_profiles({}), "default")
    assert row["canonical_session"]["preview"]
    assert seen, "profiles.list should open the profile state.db"
    assert all(kind == "reader" for kind in seen)


def test_profiles_list_does_not_wait_out_write_lock(home):
    """A live writer on state.db must not stall the whole roster RPC."""
    import sqlite3
    import time

    db = _db(home)
    _add_session(db, "bot", title="Bot Chat", ts=1000, text="hello from bot")
    db.close()

    holder = sqlite3.connect(str(home / "state.db"), isolation_level=None, timeout=0)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = time.monotonic()
        rows = _profiles({})
        elapsed = time.monotonic() - started
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    assert elapsed < 3.0, elapsed
    row = _row(rows, "default")
    assert row["name"] == "default"
    canonical = row["canonical_session"]
    assert canonical is not None, "WAL readers must still resolve Bot Chat under a live writer"
    assert "hello from bot" in canonical["preview"]


def test_roster_shows_steering_text_across_hidden_and_notice_rows(home):
    from agent.prompt_builder import steer_user_row

    db = _db(home)
    try:
        _add_session(db, "bot", title="Bot Chat", ts=1000, text="Earlier turn")
        seed_messages(db, "bot", steer_user_row("Focus on\n the delivery plan."))
        seed_messages(db, "bot", *[
            {"role": "user", "content": "Background task finished", "display_kind": "process_complete"}
            for _ in range(35)
        ])
        seed_messages(db, "bot",
                      {"role": "assistant", "content": "internal", "display_kind": "hidden"},
                      {"role": "user", "content": "model only", "display_metadata": {MODEL_ONLY_DISPLAY_METADATA_KEY: True}})
    finally:
        db.close()
    row = _row(_profiles({}), "default")
    for key in ("canonical_session", "last_session"):
        assert row[key]["preview"] == "Focus on the delivery plan."


def test_roster_does_not_fall_back_to_raw_notice_when_no_dialogue(home):
    db = _db(home)
    try:
        seed_session(db, "quiet", "cli")
        seed_messages(db, "quiet", {"role": "user", "content": "Background task finished",
                                    "display_kind": "process_complete"})
    finally:
        db.close()
    assert _row(_profiles({}), "default")["last_session"]["preview"] == ""


def test_roster_truncates_after_projecting_steering_text(home):
    from agent.prompt_builder import steer_user_row

    db = _db(home)
    try:
        _add_session(db, "bot", title="Bot Chat", ts=1000, text="Earlier turn")
        seed_messages(db, "bot", steer_user_row("x" * 81))
    finally:
        db.close()
    assert _row(_profiles({}), "default")["canonical_session"]["preview"] == "x" * 80 + "..."
