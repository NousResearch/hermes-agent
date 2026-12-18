"""A quote reply's ``display_metadata.reply_to`` is durable from accept (HADESK-838).

The idle submit writes it with the user row; a busy submit carries it onto the queue
envelope, its durable accept row and the drained turn. A fresh reader must see the
quote target after a reload.
"""
import types

from persistence.conversation.messages import (
    QUEUED_PROMPT_METADATA_KEY, ConversationRequest, TranscriptRead,
)
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation, message_reactions, transcript_rows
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


def _absorb(monkeypatch, session, st, text, display_kind, display_metadata):
    """Run the turn-end absorb the way the turn thread does (server-bound globals), minus history writes."""
    monkeypatch.setattr(server, "_commit_turn_history", lambda *args: None, raising=False)
    monkeypatch.setattr(server, "_sync_session_key_after_compress", lambda *args, **kwargs: None, raising=False)
    server._absorb_turn_result("ui-1", session, st, text, display_kind, display_metadata)


def test_absorb_turn_result_merges_metadata_onto_the_turn_row(monkeypatch):
    """A normal turn (no display_kind) merges reply metadata into the row it owns, never by text."""
    calls = {}

    class Messages:
        def resolve_active_row_id(self, session_id, message_id):
            calls["resolved"] = (session_id, message_id)
            return message_id

        def merge_message_display_metadata(self, session_id, message_id, *, display_kind, display_metadata):
            calls["merge"] = (session_id, message_id, display_kind, display_metadata)
            return True

        def set_latest_matching_message_display_kind(self, *_args, **_kwargs):
            raise AssertionError("an owned row is addressed by id, never by content")

    agent = types.SimpleNamespace(session_id="s1", persistence=types.SimpleNamespace(messages=Messages()))
    result = {"messages": [{"role": "user", "content": "why?", "display_metadata": {"reactions": ["kept"]}}]}
    st = types.SimpleNamespace(result=result, agent=agent, history=[], history_version=0,
                               submit_row={"_row_id": 7, "_submit_row_session_id": "s-parent"})
    _absorb(monkeypatch, {"session_key": "s1"}, st, "why?", None, {"reply_to": REPLY})
    # The row was written under the session its submit recorded, not the (possibly rotated) live one.
    assert calls["resolved"] == ("s-parent", 7)
    assert calls["merge"] == ("s-parent", 7, None, {"reply_to": REPLY})
    assert result["messages"][0]["display_metadata"] == {"reactions": ["kept"], "reply_to": REPLY}
    assert "display_kind" not in result["messages"][0]


def test_absorb_turn_result_never_restamps_an_unowned_ordinary_quote_by_text(monkeypatch):
    """No row of its own (a failed submit write) → an ordinary quote writes nothing: the newest
    same-text row may belong to a prompt still waiting in the queue."""
    class Messages:
        def merge_message_display_metadata(self, *_args, **_kwargs):
            raise AssertionError("no owned row to merge into")

        def set_latest_matching_message_display_kind(self, *_args, **_kwargs):
            raise AssertionError("an ordinary quote must not be matched by text")

    agent = types.SimpleNamespace(session_id="s1", persistence=types.SimpleNamespace(messages=Messages()))
    st = types.SimpleNamespace(result={"messages": []}, agent=agent, history=[], history_version=0)
    _absorb(monkeypatch, {"session_key": "s1"}, st, "why?", None, {"reply_to": REPLY})


def test_completing_a_quoted_turn_leaves_a_queued_same_text_prompt_alone(monkeypatch, tmp_path):
    """Turn A completes while turn B — the SAME text, another quote — waits in the queue.

    The completion write addresses A's own row, so B keeps its own ``reply_to`` and its
    ``_queued_prompt`` marker (a restart still retires a prompt that never ran).
    """
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    session = server._sessions[sid]
    server._ensure_session_db_row(session)
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda _session: False)
    second_quote = {**REPLY, "excerpt": "a different earlier answer", "row_id": 13}
    try:
        # Turn A: quoted idle submit — its row is durable before the agent runs.
        server._persist_submit_user_row(session, "why?", None, display_metadata={"reply_to": REPLY})
        staged = session.pop("_submit_user_row")
        assert staged["content"] == "why?"
        with session["history_lock"]:
            session["running"] = True
            server._start_inflight_turn(session, "why?")
        # Turn B: same text, a different quote, typed while A runs → queued, durable at accept.
        accepted = server._handle_busy_submit(
            "b1", sid, session, "why?", "ws-1", display_metadata={"reply_to": second_quote})
        assert accepted["result"]["status"] == "queued", accepted

        agent = types.SimpleNamespace(session_id=key, persistence=db)
        st = types.SimpleNamespace(result={"messages": []}, agent=agent, history=[], history_version=0,
                                   submit_row=staged)
        _absorb(monkeypatch, session, st, "why?", None, {"reply_to": REPLY})

        rows = [row for row in transcript_rows(db, key, TranscriptRead()) if row["content"] == "why?"]
        assert len(rows) == 2, rows
        finished, queued = rows  # transcript order: A's row, then B's accept row
        assert finished["display_metadata"]["reply_to"] == REPLY
        assert QUEUED_PROMPT_METADATA_KEY not in finished["display_metadata"]
        assert queued["display_metadata"]["reply_to"] == second_quote
        assert queued["display_metadata"][QUEUED_PROMPT_METADATA_KEY] is True
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_completing_a_quoted_turn_keeps_a_reaction_added_mid_turn(monkeypatch, tmp_path):
    """A reaction stored while the quoted answer streams survives the completion stamp."""
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    session = server._sessions[sid]
    server._ensure_session_db_row(session)
    try:
        server._persist_submit_user_row(session, "why?", None, display_metadata={"reply_to": REPLY})
        staged = session.pop("_submit_user_row")
        assert db.messages.set_reaction(key, staged["_row_id"], "\U0001f44d", author="user")

        agent = types.SimpleNamespace(session_id=key, persistence=db)
        st = types.SimpleNamespace(result={"messages": []}, agent=agent, history=[], history_version=0,
                                   submit_row=staged)
        _absorb(monkeypatch, session, st, "why?", None, {"reply_to": REPLY})

        rows = [row for row in transcript_rows(db, key, TranscriptRead()) if row["content"] == "why?"]
        assert len(rows) == 1
        assert rows[0]["display_metadata"]["reply_to"] == REPLY
        assert [(r.emoji, r.author) for r in message_reactions(db, key, staged["_row_id"])] == [
            ("\U0001f44d", "user")]
    finally:
        server._sessions.pop(sid, None)
        db.close()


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


def _queued_quotes(monkeypatch, tmp_path, *submissions):
    """A running turn with *submissions* (text, reply_to) queued behind it, ready to drain."""
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    session = server._sessions[sid]
    server._ensure_session_db_row(session)
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda _session: False)
    with session["history_lock"]:
        session["running"] = True
        server._start_inflight_turn(session, "prompt A")
    for index, (text, reply) in enumerate(submissions):
        accepted = server._handle_busy_submit(
            f"q{index}", sid, session, text, "ws-1",
            **({} if reply is None else {"display_metadata": {"reply_to": reply}}))
        assert accepted["result"]["status"] == "queued", accepted
    return db, sid, key, session


def _drain(monkeypatch, sid, session, dispatched):
    def _capture(_rid, _sid, _session, text, **kwargs):
        dispatched.append({"text": text, **kwargs})
        return True

    monkeypatch.setattr(server, "_run_prompt_submit", _capture)
    with session["history_lock"]:
        session["running"] = False
        server._clear_inflight_turn(session)
    return server._drain_queued_prompt("drain", sid, session)


def test_two_queued_quotes_drain_one_per_turn_with_their_own_targets(monkeypatch, tmp_path):
    """``[quoted(R1), quoted(R2)]``: one drained turn would carry only the head's reply_to."""
    second = {**REPLY, "excerpt": "a different earlier answer", "row_id": 13}
    db, sid, key, session = _queued_quotes(
        monkeypatch, tmp_path, ("first?", REPLY), ("second?", second))
    dispatched = []
    try:
        assert _drain(monkeypatch, sid, session, dispatched) is True
        assert [(entry["text"], entry.get("display_metadata")) for entry in dispatched] == [
            ("first?", {"reply_to": REPLY})]

        assert _drain(monkeypatch, sid, session, dispatched) is True
        assert [(entry["text"], entry.get("display_metadata")) for entry in dispatched] == [
            ("first?", {"reply_to": REPLY}), ("second?", {"reply_to": second})]
        # Both durable user rows kept their own target.
        targets = {row["content"]: (row.get("display_metadata") or {}).get("reply_to")
                   for row in transcript_rows(db, key, TranscriptRead())
                   if row["content"] in ("first?", "second?")}
        assert targets == {"first?": REPLY, "second?": second}
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_a_plain_head_drains_alone_and_leaves_the_quote_for_the_next_turn(monkeypatch, tmp_path):
    """``[plain, quoted(R1)]``: merging would drop the quote target from the dispatch."""
    db, sid, _key, session = _queued_quotes(monkeypatch, tmp_path, ("plain follow-up", None),
                                           ("why?", REPLY))
    dispatched = []
    try:
        assert _drain(monkeypatch, sid, session, dispatched) is True
        assert [(entry["text"], entry.get("display_metadata")) for entry in dispatched] == [
            ("plain follow-up", None)]

        assert _drain(monkeypatch, sid, session, dispatched) is True
        assert [(entry["text"], entry.get("display_metadata")) for entry in dispatched] == [
            ("plain follow-up", None), ("why?", {"reply_to": REPLY})]
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_a_note_riding_a_single_quote_keeps_the_target_on_the_rewritten_row(monkeypatch, tmp_path):
    """A notification note rewrites the drain's text; the replacement row must still be quoted."""
    db, sid, key, session = _queued_quotes(monkeypatch, tmp_path, ("why?", REPLY))
    dispatched = []
    monkeypatch.setattr(server, "_notif_take_for_turn", lambda _sid, _session: ("background done", None))
    try:
        assert _drain(monkeypatch, sid, session, dispatched) is True
        assert "background done" in dispatched[0]["text"]
        assert dispatched[0]["display_metadata"] == {"reply_to": REPLY}
        quoted = [row for row in transcript_rows(db, key, TranscriptRead())
                  if (row.get("display_metadata") or {}).get("reply_to") == REPLY]
        assert len(quoted) == 1, quoted
        assert "[Internal notification, not user input]" in quoted[0]["content"]
    finally:
        server._sessions.pop(sid, None)
        db.close()
