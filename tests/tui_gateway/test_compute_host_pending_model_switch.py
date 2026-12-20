"""Regression tests for #79509: a model switch on a compute-host (turn-isolation)
session must cross the process boundary and be applied by the CHILD's live agent.

On an isolated session the live agent lives in the compute-host child; the serving
process sees ``session["agent"] is None``. Before the fix, ``config.set model``:

- busy: stashed ``pending_model_switch`` for a turn thread whose
  ``_apply_pending_model_switch`` pops it and returns early server-side, so the
  pick was silently dropped;
- idle: built a SECOND agent inside the serving process and switched that copy,
  while every actual turn ran in the child on the old model.

The fix carries the stash in the turn frame (copied, not popped), the child adopts
it, its turn thread applies it, and ``_on_compute_host_turn_done`` clears the
server-side stash only after a successful isolated turn.
"""

from __future__ import annotations

import threading
import time

from tui_gateway import server


def _session(**extra):
    base = dict(
        agent=None, agent_ready=threading.Event(), session_key="s1-key", history=[],
        history_version=0, history_lock=threading.Lock(), running=False,
        attached_images=[], image_counter=0, cols=80, slash_worker=None,
        show_reasoning=False, tool_progress_mode="all", inflight_turn=None,
        created_at=time.time(), last_active=time.time())
    base.update(extra)
    return base


def test_config_set_model_defers_on_compute_host_session(monkeypatch):
    """Idle isolated session: config.set model must stash, not direct-apply."""
    session = _session(_compute_host_active=True)
    server._sessions["sid-cfgset"] = session
    build_calls = []
    monkeypatch.setattr(server, "_start_agent_build", lambda *a, **k: build_calls.append(a))
    try:
        resp = server.handle_request(
            {"id": "1", "method": "config.set",
             "params": {"session_id": "sid-cfgset", "key": "model", "value": "anthropic/claude-sonnet-4.6"}})
        assert resp["result"].get("deferred") is True
        assert session["pending_model_switch"]["raw"] == "anthropic/claude-sonnet-4.6"
        # The broken path built a second agent inside the server process.
        assert build_calls == []
    finally:
        server._sessions.pop("sid-cfgset", None)


def test_compute_host_turn_frame_carries_pending_switch():
    session = _session(pending_model_switch={"raw": "anthropic/claude-sonnet-4.6",
                                             "display_model": "anthropic/claude-sonnet-4.6"})
    frame = server._compute_host_turn_frame("r1", "sid", session, "hello")
    assert frame["pending_model_switch"]["raw"] == "anthropic/claude-sonnet-4.6"
    # Copied, not popped — the fail-open in-process path may still need it.
    assert session["pending_model_switch"]["raw"] == "anthropic/claude-sonnet-4.6"


def test_compute_host_turn_done_clears_pending_switch_on_success(monkeypatch):
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    session = _session(running=True, pending_model_switch={"raw": "anthropic/claude-sonnet-4.6"})
    server._sessions["sid-done"] = session
    try:
        server._on_compute_host_turn_done(
            "r1", "sid-done", session, {"type": "turn.end", "session_info_emitted": True})
        assert "pending_model_switch" not in session
        # An errored turn must KEEP the stash for the fail-open path.
        session["pending_model_switch"] = {"raw": "anthropic/claude-sonnet-4.6"}
        session["running"] = True
        server._on_compute_host_turn_done(
            "r1", "sid-done", session,
            {"type": "turn.error", "message": "boom", "session_info_emitted": True})
        assert session["pending_model_switch"]["raw"] == "anthropic/claude-sonnet-4.6"
    finally:
        server._sessions.pop("sid-done", None)


class _FakeSupervisor:
    def __init__(self):
        self.frames: list[dict] = []
        self.callbacks: list = []

    def submit_turn(self, frame, on_complete=None):
        self.frames.append(frame)
        self.callbacks.append(on_complete)


def test_compute_host_mid_turn_switch_after_frame_mint_survives_turn_end_and_emits_settled_info(monkeypatch):
    sup = _FakeSupervisor()
    emitted: list[tuple] = []
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda *_a, **_k: sup)
    monkeypatch.setattr(server, "_load_dashboard_process_isolation_config", lambda: {"turn_isolation": True})
    monkeypatch.setattr(server, "_emit", lambda *a, **_k: emitted.append(a))
    monkeypatch.setattr(server, "_pending_switch_selection_warning", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_drain_queued_prompt", lambda *_a, **_k: None)
    session = _session(running=True, _compute_host_active=True)
    server._sessions["sid-post-mint"] = session
    try:
        # Turn 1 dispatched with no pending switch.
        res1 = server._submit_prompt_to_compute_host("r1", "sid-post-mint", session, "turn 1")
        assert res1["result"]["status"] == "streaming"
        assert sup.frames[0]["pending_model_switch"] is None

        # User picks a new model + reasoning effort after Turn 1's frame was minted.
        resp = server.handle_request({
            "id": "cfg-1",
            "method": "config.set",
            "params": {
                "session_id": "sid-post-mint",
                "key": "model",
                "value": "anthropic/claude-opus-4-6 --provider anthropic --session --reasoning xhigh",
            },
        })
        assert resp["result"]["deferred"] is True
        pending_after_pick = session["pending_model_switch"]
        emitted.clear()

        # Turn 1 ends with the child's pre-switch session_info already emitted.
        sup.callbacks[0]({
            "type": "turn.end",
            "session_info": {"model": "openai/gpt-5.2", "provider": "openai"},
            "session_info_emitted": True,
        })
        assert session["pending_model_switch"] is pending_after_pick
        assert pending_after_pick["display_model"] == "anthropic/claude-opus-4-6"
        assert pending_after_pick["display_provider"] == "anthropic"
        assert pending_after_pick["display_reasoning_effort"] == "xhigh"
        assert session["running"] is False

        info_events = [a[2] for a in emitted if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-post-mint"]
        assert info_events, "surviving mid-turn switch must re-emit settled session.info"
        assert info_events[-1]["running"] is False
        assert info_events[-1]["model"] == "anthropic/claude-opus-4-6"
        assert info_events[-1]["provider"] == "anthropic"
        assert info_events[-1]["reasoning_effort"] == "xhigh"

        # Turn 2 carries the surviving switch; completing Turn 2 clears it without redundant session.info.
        session["running"] = True
        emitted.clear()
        res2 = server._submit_prompt_to_compute_host("r2", "sid-post-mint", session, "turn 2")
        assert res2["result"]["status"] == "streaming"
        assert sup.frames[1]["pending_model_switch"] is pending_after_pick

        sup.callbacks[1]({
            "type": "turn.end",
            "session_info": {"model": "anthropic/claude-opus-4-6", "provider": "anthropic"},
            "session_info_emitted": True,
        })
        assert "pending_model_switch" not in session
        assert [a for a in emitted if a[0] == "session.info"] == []
    finally:
        server._sessions.pop("sid-post-mint", None)


def test_compute_host_mid_turn_replacement_and_reasoning_sync_survive_turn_end(tmp_path, monkeypatch):
    sup = _FakeSupervisor()
    emitted: list[tuple] = []
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    (tmp_path / "config.yaml").write_text("agent:\n  reasoning_effort: low\n", encoding="utf-8")
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda *_a, **_k: sup)
    monkeypatch.setattr(server, "_load_dashboard_process_isolation_config", lambda: {"turn_isolation": True})
    monkeypatch.setattr(server, "_emit", lambda *a, **_k: emitted.append(a))
    monkeypatch.setattr(server, "_pending_switch_selection_warning", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_drain_queued_prompt", lambda *_a, **_k: None)

    # Subcase A: mid-turn model switch replaces S1 with S2 after Turn 1 frame minting.
    s1 = {
        "raw": "openai/gpt-5.2 --provider openai --session --reasoning low",
        "confirm_expensive_model": False,
        "display_model": "openai/gpt-5.2",
        "display_provider": "openai",
        "display_reasoning_effort": "low",
    }
    session_a = _session(running=True, _compute_host_active=True, pending_model_switch=s1)
    server._sessions["sid-replace"] = session_a
    try:
        server._submit_prompt_to_compute_host("r-a", "sid-replace", session_a, "turn a")
        assert sup.frames[0]["pending_model_switch"] is s1
        resp = server.handle_request({
            "id": "cfg-a",
            "method": "config.set",
            "params": {
                "session_id": "sid-replace",
                "key": "model",
                "value": "anthropic/claude-sonnet-4.6 --provider anthropic --session --reasoning high",
            },
        })
        assert resp["result"]["deferred"] is True
        s2 = session_a["pending_model_switch"]
        assert s2 is not s1
        emitted.clear()

        sup.callbacks[0]({
            "type": "turn.end",
            "session_info": {"model": "openai/gpt-5.2", "provider": "openai"},
            "session_info_emitted": True,
        })
        assert session_a["pending_model_switch"] is s2
        info_events = [a[2] for a in emitted if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-replace"]
        assert info_events and info_events[-1]["model"] == "anthropic/claude-sonnet-4.6"
        assert info_events[-1]["provider"] == "anthropic"
        assert info_events[-1]["reasoning_effort"] == "high"
    finally:
        server._sessions.pop("sid-replace", None)

    # Subcase B: mid-turn reasoning change clones pending_model_switch instead of mutating sent frame.
    sup_b = _FakeSupervisor()
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda *_a, **_k: sup_b)
    s1_b = {
        "raw": "anthropic/claude-opus-4-6 --provider anthropic --session --reasoning low",
        "confirm_expensive_model": False,
        "display_model": "anthropic/claude-opus-4-6",
        "display_provider": "anthropic",
        "display_reasoning_effort": "low",
    }
    session_b = _session(running=True, _compute_host_active=True, pending_model_switch=s1_b)
    server._sessions["sid-reasoning"] = session_b
    try:
        server._submit_prompt_to_compute_host("r-b", "sid-reasoning", session_b, "turn b")
        sent_frame_switch = sup_b.frames[0]["pending_model_switch"]
        assert sent_frame_switch is s1_b

        resp = server.handle_request({
            "id": "cfg-b",
            "method": "config.set",
            "params": {"session_id": "sid-reasoning", "key": "reasoning", "value": "xhigh"},
        })
        assert resp["result"]["value"] == "xhigh"
        # Original frame dict stays untouched; session gets a fresh dict.
        assert sent_frame_switch["display_reasoning_effort"] == "low"
        assert "--reasoning low" in sent_frame_switch["raw"]
        updated = session_b["pending_model_switch"]
        assert updated is not sent_frame_switch
        assert updated["display_reasoning_effort"] == "xhigh"
        assert "--reasoning xhigh" in updated["raw"]

        emitted.clear()
        sup_b.callbacks[0]({
            "type": "turn.end",
            "session_info": {"model": "anthropic/claude-opus-4-6", "provider": "anthropic"},
            "session_info_emitted": True,
        })
        assert session_b["pending_model_switch"] is updated
        info_events = [a[2] for a in emitted if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-reasoning"]
        assert info_events and info_events[-1]["reasoning_effort"] == "xhigh"
    finally:
        server._sessions.pop("sid-reasoning", None)


def test_compute_host_queue_rejected_preserves_sent_switch(monkeypatch):
    monkeypatch.setattr(server, "_emit", lambda *a, **_k: None)
    monkeypatch.setattr(server, "_drain_queued_prompt", lambda *_a, **_k: None)
    sent = {"raw": "anthropic/claude-sonnet-4.6", "display_model": "anthropic/claude-sonnet-4.6"}
    session = _session(running=True, pending_model_switch=sent)
    server._sessions["sid-qrej"] = session
    try:
        server._on_compute_host_turn_done(
            "r1",
            "sid-qrej",
            session,
            {"type": "turn.end", "queue_rejected": True, "session_info_emitted": True},
            sent_switch=sent,
        )
        assert session["pending_model_switch"] is sent
    finally:
        server._sessions.pop("sid-qrej", None)
