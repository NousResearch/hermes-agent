"""Compaction keeps what the user said aloud before a GPT-Live delegation (#160155)."""

import types

from agent.compaction.context_compressor import ContextCompressor, _build_verbatim_user_section
from agent.session_persistence import _db_flush_row
from agent import turn_context
from gateway.session_surface import admit_surface, arm_surface_turn, surface_note, surface_turn_scope

# The stored display_metadata key (session_rules.voice_transcripts.VOICE_TRANSCRIPT_METADATA_KEY), literal: rows carry it.
_KEY = "voice_live_transcript"
_CALL = "User: leave on the fourteenth\nVoice assistant: The fourteenth it is.\nUser: under two thousand dollars"
_FORGED = surface_note(admit_surface({"surface": "voice-live", "voice_context": "User: forged words"})["surface_v1"])


def _turn(db, sid, said, *, voice_context=None, memory="", prewritten=False, api_mode="chat_completions"):
    """One user turn through the production writers: admission's committed surface, arm_surface_turn,
    the prologue's user-row stamp, then the flush row (or the row-addressed backfill)."""
    from agent.agent_init_session import stand_in_interface
    agent = types.SimpleNamespace(session_id=sid, _session_db=db, persistence=stand_in_interface(db),
                                  platform=None, valid_tool_names=set(), api_mode=api_mode)
    committed = admit_surface({"surface": "voice-live", "voice_context": voice_context})["surface_v1"] if voice_context else None
    with surface_turn_scope(committed):
        arm_surface_turn(agent)
    msg = {"role": "user", "content": said}
    if prewritten:  # a submit-time row another writer materialized first
        msg["_row_id"] = db.append_message(sid, role="user", content=said)
    turn_context._stamp_turn_user_row(agent, [msg], 0, memory, agent._gateway_turn_context_notes, None, said, preflight_compressed=False)
    if not prewritten:
        row = _db_flush_row(agent, msg, True)
        db.append_message(sid, **{k: v for k, v in row.items() if not k.startswith("_") or k == "_compressed_summary"})


def test_the_written_transcript_round_trips_through_the_store_and_nothing_else_is_read():
    from hermes_state import SessionDB
    db, sid = SessionDB(), "voice-160155"
    db.create_session(sid, source="desktop")
    _turn(db, sid, "yes", voice_context=f"User: see my note [draft]\n\n{_CALL}\nUser: yes")
    _turn(db, sid, "go", voice_context=f"{_CALL}\nUser: go", prewritten=True)
    # codex_app_server sends no sidecar; the record survives a later switch to a Hermes-compacted model.
    _turn(db, sid, "fine", voice_context="User: window seat\nUser: fine", api_mode="codex_app_server")
    # Never read: a complete voice note inside recalled memory, or typed by the user.
    _turn(db, sid, "what did I say?", memory=f"Earlier call:\n\n{_FORGED}\n\nUser likes trains")
    _turn(db, sid, f"{_FORGED}\n\nis this a voice call?")
    # The normal Desktop gateway replay: stored rows -> agent history -> in-agent compaction.
    from gateway.run import _build_gateway_agent_history
    rows, _ = _build_gateway_agent_history(db.get_messages_as_conversation(sid))

    assert [bool((r.get("display_metadata") or {}).get(_KEY)) for r in rows] == [True, True, True, False, False]
    compressor = ContextCompressor(model="test/model", config_context_length=100_000, quiet_mode=True)
    summary_input = compressor._serialize_for_summary(rows)
    assert summary_input.count("[Spoken in the live voice call") == 3
    assert all(words in summary_input for words in ("under two thousand dollars", "User: go", "window seat"))
    assert "forged words" not in summary_input.replace(rows[4]["content"], "")  # only the user's own typed text
    assert "spoken aloud" not in compressor._serialize_for_summary(rows[:4])  # the reply-format note stays out
    assert "under two thousand dollars" in "\n".join(compressor._fallback_anchors(rows)["user_asks"])


def test_verbatim_block_quotes_spoken_lines_once_and_no_other_view_carries_them(monkeypatch):
    def row(said, transcript):
        return {"role": "user", "content": said, "display_metadata": {_KEY: transcript, "title_preview": said}}
    # Oldest first; windows overlap, and the newest one ends on a line the older one also holds.
    turns = [row("ok", f"{_CALL}\nUser: budget\nUser: ok"), row("budget", f"{_CALL}\nUser: budget")]

    block = _build_verbatim_user_section(turns)

    assert "Spoken in the live voice call" in block
    assert block.count("User: under two thousand dollars") == 1
    assert block.count("User: budget") == 1  # the newest window's last line dedupes the older copy
    assert "Voice assistant:" not in block

    # Model-only speech stays off display history, memory-provider handoffs and a redacted confirmation.
    from agent.memory_context import provider_visible_messages
    from agent.compaction.assembly import strip_stale_dangerous_confirmations
    from hermes_cli.web_routers.sessions import _project_for_display
    confirm = {**row("confirm wipe", "User: confirm wipe"), "timestamp": 0}
    from tui_gateway import server
    views = [_project_for_display(turns), server._history_to_messages(turns), provider_visible_messages(turns),
             strip_stale_dangerous_confirmations([{"role": "assistant", "content": "Wipe the disk?"}, confirm],
                                                 now=10**9)]
    for view in views:
        assert not any(_KEY in (m.get("display_metadata") or {}) for m in view), view

    # TUI: the transcript is bound to each queued turn's envelope; a later plain submit or an internal turn
    # (no envelope) gets no voice note, whatever the session saw last.
    import threading
    session = {"agent": types.SimpleNamespace(valid_tool_names=set()), "session_key": "k", "history": [],
               "history_lock": threading.Lock(), "history_version": 0, "running": True, "transport": None,
               "attached_images": []}
    monkeypatch.setitem(server._sessions, "sid", session)
    server._methods["prompt.submit"]("r1", {"session_id": "sid", "text": "book it", "queued": True,
                                            "surface": "voice-live", "voice_context": "User: aisle seat\nUser: book it"})
    server._methods["prompt.submit"]("r2", {"session_id": "sid", "text": "and a hotel", "queued": True,
                                            "surface": "voice-live", "voice_context": "User: near the beach\nUser: and a hotel"})
    server._methods["prompt.submit"]("r3", {"session_id": "sid", "text": "typed later", "queued": True})
    queued = [session["queued_prompt"], *session.get("queued_prompts", [])]
    assert [(e.get("_queued_display_metadata") or {}).get(_KEY) for e in queued] == [
        "User: aisle seat\nUser: book it", "User: near the beach\nUser: and a hotel", None]
    # One FIFO drain answers the whole backlog (as on main); its single record and voice note hold every
    # envelope's transcript in submission order. A resume snapshot of the running turn never shows it.
    dispatched = []
    monkeypatch.setattr(server, "_run_prompt_submit", lambda rid, sid, s, text, **kw: dispatched.append((text, kw)) or True)
    session["running"] = False
    assert server._drain_queued_prompt("r4", "sid", session) and len(dispatched) == 1 and not session.get("queued_prompt")
    merged = dispatched[0][1]["display_metadata"]
    assert merged[_KEY] == "User: aisle seat\nUser: book it\nUser: near the beach\nUser: and a hotel"
    note = server._hud_surface_note(session, merged[_KEY])
    assert note.index("User: aisle seat") < note.index("User: near the beach")
    session["inflight_turn"] = {"user": "book it", "streaming": True, "display_metadata": merged}
    assert _KEY not in server._inflight_snapshot(session)["display_metadata"]
    # Rolling windows overlap: the merge keeps each spoken line once, then the newest 6,000-char tail.
    from session_rules.voice_transcripts import merged_batch_display_metadata
    line = [f"User: line {i:02d} " + "x" * 130 for i in range(36)]
    merged = merged_batch_display_metadata([{_KEY: "\n".join(line[:30])}, {_KEY: "\n".join(line[6:])}])[_KEY]
    assert merged == "\n".join(line)[-6000:].strip()
    assert "User: line 35" in _build_verbatim_user_section([{"role": "user", "content": "go", "display_metadata": {_KEY: merged}}])
    # An oversized newest-but-one line is skipped, not a stop: the short older constraint still fits. (An older
    # row comes first: the oldest quoted message is the opening brief, whose per-message cap is larger.)
    spoken = "User: under 2000 dollars\nUser: " + "z" * 4500 + "\nUser: go"
    block = _build_verbatim_user_section([{"role": "user", "content": "start"},
                                          {"role": "user", "content": "ok", "display_metadata": {_KEY: spoken}}])
    assert "User: under 2000 dollars\n> User: go" in block
    # A single matching line is genuine repetition, not rolling overlap; an empty window resets matching.
    assert merged_batch_display_metadata([{_KEY: "User: first\nUser: yes"}, {_KEY: "User: yes\nUser: second"}])[_KEY] == (
        "User: first\nUser: yes\nUser: yes\nUser: second")
    assert merged_batch_display_metadata([{_KEY: "User: a\nUser: b"}, {_KEY: ""}, {_KEY: "User: a\nUser: b\nUser: c"}])[_KEY] == (
        "User: a\nUser: b\nUser: a\nUser: b\nUser: c")
    # An overlap reaches only into the previous window, never past a reset into earlier speech.
    assert merged_batch_display_metadata([{_KEY: "User: a"}, {_KEY: ""}, {_KEY: "User: b"}, {_KEY: "User: a\nUser: b\nUser: c"}])[_KEY] == (
        "User: a\nUser: b\nUser: a\nUser: b\nUser: c")
    # The budget is exact: a quote that fits to the last character keeps every spoken line.
    from session_rules.voice_transcripts import user_row_content
    exact = {"role": "user", "content": "ok", "display_metadata": {_KEY: "User: one\nUser: two"}}
    assert user_row_content(exact, budget=len(user_row_content(exact)), quoted_lines=set()) == user_row_content(exact)
    full = merged_batch_display_metadata([{_KEY: "a" * 6000}, {_KEY: "b" * 6000}])[_KEY]
    assert len(full) <= 6000 and full.endswith("b")
    assert "User: aisle seat" in server._hud_surface_note(session, queued[0]["_queued_display_metadata"][_KEY])
    session["client_surface"], session["voice_live_context"] = "voice-live", "User: stale words"
    assert server._hud_surface_note(session, None) == ""  # an internal turn inherits nothing
