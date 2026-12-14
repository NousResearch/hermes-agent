"""A quote reply's ``display_metadata.reply_to`` is durable from accept (HADESK-838).

The idle submit writes it with the user row; a busy submit carries it onto the queue
envelope, its durable accept row and the drained turn. A fresh reader must see the
quote target after a reload.
"""
import types

from persistence.conversation.messages import ConversationRequest, TranscriptRead
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages
from tui_gateway import server

REPLY = {"author": "assistant", "excerpt": "the earlier answer", "message_id": "assistant-3", "row_id": 12}


def _desktop_session(monkeypatch, db):
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda _sid: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda: None)
    monkeypatch.setattr(server, "_register_session_cwd", lambda _session: None)
    resp = server.handle_request({"id": "c", "method": "session.create", "params": {"cols": 96, "source": "desktop"}})
    assert "result" in resp, resp
    return resp["result"]["session_id"], resp["result"]["stored_session_id"]


def _no_turn(monkeypatch):
    """Keep prompt.submit's turn thread from running: the accept-time row is the subject."""
    class NoopThread:
        def __init__(self, target=None, **kwargs):
            self.target = target

        def start(self):
            pass

    monkeypatch.setattr(server.threading, "Thread", NoopThread)
    monkeypatch.setattr(server, "_start_agent_build", lambda *args: None)
    monkeypatch.setattr(server, "_restart_completed_failed_agent_build", lambda *args: False)


def _submit(rid, sid, text, **extra):
    return server.handle_request({"id": rid, "method": "prompt.submit", "params": {
        "session_id": sid, "text": text, **extra}})


def test_prompt_submit_persists_reply_to_for_a_fresh_reader(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    _no_turn(monkeypatch)
    try:
        resp = _submit("p1", sid, "why?", reply_to=REPLY)
        assert "result" in resp, resp
        assert resp["result"]["status"] == "streaming"
    finally:
        server._sessions.pop(sid, None)
        db.close()

    # A NEW reader, as a Desktop reload or another process opens the profile.
    reader = open_persistence(profile_scope(home=tmp_path))
    try:
        rows = [row for row in transcript_rows(reader, key, TranscriptRead()) if row["role"] == "user"]
        assert len(rows) == 1
        assert rows[0]["content"] == "why?"
        assert rows[0]["display_metadata"]["reply_to"] == REPLY
    finally:
        reader.close()


def test_busy_submit_carries_reply_to_through_accept_and_drain(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    session = server._sessions[sid]
    server._ensure_session_db_row(session)
    seed_messages(db, key, {"role": "user", "content": "prompt A"})
    with session["history_lock"]:
        session["running"] = True
        server._start_inflight_turn(session, "prompt A")
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda _session: False)

    # A redirect-capable agent must still queue a quote reply: a correction carries no display metadata.
    class RedirectingAgent:
        _supports_active_turn_redirect = True

        def redirect(self, _text):
            return True

    session["agent"] = RedirectingAgent()
    try:
        resp = _submit("p2", sid, "why?", reply_to=REPLY)
        assert resp["result"]["status"] == "queued"
        # The accept-time row is durable and carries the quote target beside the queue marker.
        accepted = [row for row in transcript_rows(db, key, TranscriptRead()) if row["content"] == "why?"]
        assert len(accepted) == 1
        assert accepted[0]["display_metadata"]["reply_to"] == REPLY
        from persistence.conversation.messages import QUEUED_PROMPT_METADATA_KEY
        assert accepted[0]["display_metadata"][QUEUED_PROMPT_METADATA_KEY] is True
        assert session["queued_prompt"]["_queued_display_metadata"] == {"reply_to": REPLY}

        captured = {}

        def _run_prompt_submit(_rid, _sid, _session, text, **kwargs):
            captured["text"] = text
            captured.update(kwargs)

        monkeypatch.setattr(server, "_run_prompt_submit", _run_prompt_submit)
        with session["history_lock"]:
            session["running"] = False
            server._clear_inflight_turn(session)
        assert server._drain_queued_prompt("p3", sid, session) is True
        assert captured["text"] == "why?"
        assert captured["display_metadata"] == {"reply_to": REPLY}
        # The dispatched row (the only active user row for that text) keeps the quote target too.
        active = [row for row in transcript_rows(db, key, TranscriptRead()) if row["content"] == "why?"]
        assert len(active) == 1
        assert active[0]["display_metadata"]["reply_to"] == REPLY
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_absorb_turn_result_backfills_metadata_without_a_display_kind(monkeypatch):
    """A normal turn (no display_kind) still stamps reply metadata onto the persisted row and result."""
    from tui_gateway import prompt_turn

    calls = {}

    class Messages:
        def set_latest_matching_message_display_kind(self, session_id, **kwargs):
            calls["session_id"] = session_id
            calls.update(kwargs)
            return True

    agent = types.SimpleNamespace(session_id="s1", persistence=types.SimpleNamespace(messages=Messages()))
    result = {"messages": [{"role": "user", "content": "why?"}]}
    st = types.SimpleNamespace(result=result, agent=agent, history=[], history_version=0)
    monkeypatch.setattr(prompt_turn, "_commit_turn_history", lambda *args: None, raising=False)
    monkeypatch.setattr(prompt_turn, "_sync_session_key_after_compress", lambda *args, **kwargs: None, raising=False)
    prompt_turn._absorb_turn_result(
        "ui-1", {"session_key": "s1"}, st, "why?", None, {"reply_to": REPLY})
    assert calls["display_kind"] is None
    assert calls["display_metadata"] == {"reply_to": REPLY}
    assert result["messages"][0]["display_metadata"] == {"reply_to": REPLY}
    assert "display_kind" not in result["messages"][0]


def test_queued_reply_merge_into_an_ordinary_envelope_keeps_the_quote_separate():
    session = {"history_lock": __import__("threading").RLock(), "queued_prompt": None}
    first = server._enqueue_prompt(session, "plain follow-up", None)
    quoted = server._enqueue_prompt(session, "quoted follow-up", None, display_metadata={"reply_to": REPLY})
    assert first is not quoted
    assert session["queued_prompt"] is first
    assert session["queued_prompts"] == [quoted]
    assert quoted["_queued_display_metadata"] == {"reply_to": REPLY}


def test_a_quoted_same_text_survives_the_inflight_duplicate_filters():
    """Replying "why?" to another message while "why?" runs is a different message, never a self-copy."""
    import threading

    session = {"history_lock": threading.RLock(), "queued_prompt": None}
    with session["history_lock"]:
        server._start_inflight_turn(session, "why?")
        quoted = server._enqueue_prompt(session, "why?", None, display_metadata={"reply_to": REPLY})
        assert quoted is not None
        assert session["queued_prompt"] is quoted
        # The running-prompt scrub leaves the quoted envelope alone.
        server._drop_queued_duplicates_of_inflight_user(session)
        assert session["queued_prompt"] is quoted
        # A plain self-copy is still dropped: text equality alone remains a duplicate.
        assert server._enqueue_prompt(session, "why?", None) is None
        session["queued_prompts"] = [{"text": "why?", "transport": None}]
        server._drop_queued_duplicates_of_inflight_user(session)
        assert session.get("queued_prompts") in (None, [])



def test_replace_queued_row_keeps_reply_metadata(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    session = server._sessions[sid]
    server._ensure_session_db_row(session)
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda _session: False)
    with session["history_lock"]:
        session["running"] = True
        server._start_inflight_turn(session, "prompt A")
    try:
        server._handle_busy_submit(
            "r1", sid, session, "why?", "ws-1", queued=True, display_metadata={"reply_to": REPLY})
        queued = session["queued_prompt"]
        with session["history_lock"]:
            fresh = server._replace_queued_user_row_for_turn(session, queued, is_dispatching=True)
        assert fresh is not None
        rows = [row for row in transcript_rows(db, key, TranscriptRead()) if row["content"] == "why?"]
        assert len(rows) == 1  # the accept row was deactivated, its replacement carries the metadata
        assert rows[0]["display_metadata"]["reply_to"] == REPLY
    finally:
        server._sessions.pop(sid, None)
        db.close()
