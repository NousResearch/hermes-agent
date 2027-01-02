"""A turn must never run against a session record whose agent is ``None``.

The deferred agent build can finish WITHOUT attaching an agent: when the record is replaced or
closed while the build runs, ``_build`` leaves early while its ``finally`` still sets
``agent_ready``.  Such a prompt used to reach the turn body, which dereferenced
``session["agent"]`` twice (``_invoke_agent`` and the turn's ``finally``) — the turn thread died
with ``running`` still True, the prompt vanished and the session stayed "busy" (#111531).
"""

from __future__ import annotations

import threading
import types

from tui_gateway import server
from tui_gateway.user_messages import AGENT_BUILD_ABANDONED


class _InlineThread:
    """Run the turn synchronously so tests observe its final state."""

    def __init__(self, target=None, daemon=None, args=(), kwargs=None, name=None):
        self._target, self._args, self._kwargs = target, args, kwargs or {}

    def start(self):
        if self._target is not None:
            self._target(*self._args, **self._kwargs)

    def is_alive(self):
        return False

    def join(self, timeout=None):
        return None


def _session(agent, **extra):
    return {
        "agent": agent, "agent_error": None, "session_key": "gw-session-key", "history": [],
        "history_lock": threading.RLock(), "history_version": 0, "running": True, "attached_images": [],
        "image_counter": 0, "cols": 80, "slash_worker": None, "show_reasoning": False,
        "tool_progress_mode": "all", "inflight_turn": None, **extra}


def _turn_env(monkeypatch, tmp_path) -> list:
    emitted: list[tuple] = []
    monkeypatch.setattr(server.threading, "Thread", _InlineThread)
    monkeypatch.setattr(server, "_emit", lambda event_type, sid, payload=None: emitted.append((event_type, sid, payload)))
    monkeypatch.setattr(server, "_wire_callbacks", lambda sid: None)
    monkeypatch.setattr(server, "_sync_agent_model_with_config", lambda sid, session: None)
    monkeypatch.setattr(server, "_session_cwd", lambda session: str(tmp_path))
    monkeypatch.setattr(server, "_register_session_cwd", lambda session: None)
    monkeypatch.setattr(server, "_tts_stream_begin", lambda: None)
    monkeypatch.setattr(server, "_sync_session_key_after_compress", lambda *a, **k: None)
    monkeypatch.setattr(server, "_get_usage", lambda agent: {})
    return emitted


def test_turn_without_agent_is_refused_with_retryable_frame(monkeypatch, tmp_path):
    """The recorded build reason reaches the client as a retryable runtime frame; ``running`` is released."""
    emitted = _turn_env(monkeypatch, tmp_path)
    session = _session(None, agent_error=AGENT_BUILD_ABANDONED)

    assert server._run_prompt_submit("rid", "ui-sid", session, "继续") is False

    frames = [p for (t, _sid, p) in emitted if t == "message.complete"]
    assert len(frames) == 1
    assert frames[0]["status"] == "error" and frames[0]["recoverable"] is True
    assert frames[0]["error"] == AGENT_BUILD_ABANDONED
    assert frames[0]["error_surface"] == {"layer": "runtime", "code": "agent_init_failed", "retryable": True}
    assert session["running"] is False
    assert session["inflight_turn"]["status"] == "error"  # retained for session.resume

    # Control: a built agent still runs the turn to completion and clears the interim closure.
    agent = types.SimpleNamespace(
        session_id="agent-sid-1", run_conversation=lambda *a, **k: {"final_response": "done"},
        clear_interrupt=lambda: None)
    emitted.clear()
    server._run_prompt_submit("rid", "ui-sid", _session(agent), "go")
    assert [p["status"] for (t, _sid, p) in emitted if t == "message.complete"] == ["complete"]
    assert agent.interim_assistant_callback is None


def test_replaced_record_build_records_reason_and_leaves_agent_unset(monkeypatch, tmp_path):
    """A build whose record was swapped mid-flight sets ``agent_ready`` AND records why nothing attached."""
    monkeypatch.setattr(server.threading, "Thread", _InlineThread)
    monkeypatch.setattr(server, "_await_resume_history", lambda sid, current: False)

    sid = "replaced-record"
    session = _session(None, agent_ready=threading.Event(), cwd=str(tmp_path), profile_home=None)
    server._sessions[sid] = session
    try:
        server._start_agent_build(sid, session)
    finally:
        server._sessions.pop(sid, None)

    assert session["agent"] is None
    assert session["agent_ready"].is_set()
    assert session["agent_error"] == AGENT_BUILD_ABANDONED


def test_build_finishing_after_close_records_reason_and_closes_orphan(monkeypatch, tmp_path):
    """A build that finishes after ``session.close`` popped its record closes the late agent and
    records why nothing attached, exactly like the replaced-before-attach exit (#49852)."""
    from tui_gateway import entry

    monkeypatch.setattr(server.threading, "Thread", _InlineThread)
    monkeypatch.setattr(entry, "ensure_mcp_discovery_started", lambda: None)
    closed: list[str] = []
    sid = "closed-mid-build"

    def _make_agent_then_close(_sid, _key, **_kwargs):
        with server._sessions_lock:  # session.close lands while the agent is being constructed
            server._sessions.pop(sid, None)
        return types.SimpleNamespace(close=lambda: closed.append("closed"))

    monkeypatch.setattr(server, "_make_agent", _make_agent_then_close)
    session = _session(None, agent_ready=threading.Event(), cwd=str(tmp_path), profile_home=None)
    server._sessions[sid] = session
    try:
        server._start_agent_build(sid, session)
    finally:
        server._sessions.pop(sid, None)

    assert closed == ["closed"]
    assert session["agent"] is None
    assert session["agent_ready"].is_set()
    assert session["agent_error"] == AGENT_BUILD_ABANDONED


def test_build_failing_with_nous_auth_error_surfaces_oauth_auth_on_turn(monkeypatch, tmp_path):
    """When standalone tui_gateway fails agent init because Nous is signed out, both the init error
    (validated through the real _emit / ErrorPayload wire contract) and a subsequent turn refusal
    carry the OAuth auth surface instead of generic agent_init_failed."""
    from hermes_cli.auth import AuthError
    from tui_gateway import entry

    monkeypatch.setattr(server.threading, "Thread", _InlineThread)
    monkeypatch.setattr(server, "_wire_callbacks", lambda sid: None)
    monkeypatch.setattr(server, "_sync_agent_model_with_config", lambda sid, session: None)
    monkeypatch.setattr(server, "_session_cwd", lambda session: str(tmp_path))
    monkeypatch.setattr(server, "_register_session_cwd", lambda session: None)
    monkeypatch.setattr(server, "_tts_stream_begin", lambda: None)
    monkeypatch.setattr(server, "_sync_session_key_after_compress", lambda *a, **k: None)
    monkeypatch.setattr(server, "_get_usage", lambda agent: {})
    monkeypatch.setattr(entry, "ensure_mcp_discovery_started", lambda: None)
    emitted: list[tuple] = []

    def _capture_frame(frame: dict) -> bool:
        if frame.get("method") == "event":
            params = frame.get("params") or {}
            emitted.append((params.get("type"), params.get("session_id"), params.get("payload")))
        return True

    monkeypatch.setattr(server, "write_json", _capture_frame)

    def _raise_nous_signed_out(_sid, _key, **_kwargs):
        raise AuthError("Hermes is not logged into Nous Portal.", provider="nous",
                        code="nous_auth_missing", relogin_required=True)

    monkeypatch.setattr(server, "_make_agent", _raise_nous_signed_out)
    sid = "nous-signed-out-init"
    session = _session(None, agent_ready=threading.Event(), cwd=str(tmp_path), profile_home=None)
    server._sessions[sid] = session
    try:
        server._start_agent_build(sid, session)
        init_errors = [p for (t, _s, p) in emitted if t == "error"]
        assert len(init_errors) == 1
        assert init_errors[0]["error_surface"]["layer"] == "auth"
        assert init_errors[0]["error_surface"]["provider"] == "nous"
        assert init_errors[0]["error_surface"]["auth_kind"] == "oauth"

        emitted.clear()
        session["running"] = True
        assert server._run_prompt_submit("rid", sid, session, "hi") is False
        frames = [p for (t, _s, p) in emitted if t == "message.complete"]
        assert len(frames) == 1
        assert frames[0]["error_surface"]["layer"] == "auth"
        assert frames[0]["error_surface"]["provider"] == "nous"
        assert frames[0]["error_surface"]["auth_kind"] == "oauth"
    finally:
        server._sessions.pop(sid, None)


def test_agent_error_surface_clears_on_rebuild_and_non_auth_failure(monkeypatch, tmp_path):
    """A stale OAuth error_surface from an earlier failed build must be cleared on restart and
    replaced with None when a subsequent build fails for a non-auth reason."""
    from hermes_cli.auth import AuthError
    from tui_gateway import entry

    emitted = _turn_env(monkeypatch, tmp_path)
    monkeypatch.setattr(entry, "ensure_mcp_discovery_started", lambda: None)

    failures = iter([
        AuthError("Hermes is not logged into Nous Portal.", provider="nous",
                  code="nous_auth_missing", relogin_required=True),
        RuntimeError("unexpected startup boom"),
    ])

    def _make_agent(_sid, _key, **_kwargs):
        raise next(failures)

    monkeypatch.setattr(server, "_make_agent", _make_agent)
    sid = "rebuild-clears-surface"
    first_ready = threading.Event()
    session = _session(None, agent_ready=first_ready, cwd=str(tmp_path), profile_home=None)
    server._sessions[sid] = session
    try:
        server._start_agent_build(sid, session)
        assert session.get("agent_error_surface", {}).get("provider") == "nous"

        # Restart after fixing/switching model: second build fails with a non-auth error.
        assert server._restart_completed_failed_agent_build(sid, session, first_ready) is True
        assert session.get("agent_error_surface") is None

        emitted.clear()
        session["running"] = True
        assert server._run_prompt_submit("rid", sid, session, "hi") is False
        frames = [p for (t, _s, p) in emitted if t == "message.complete"]
        assert len(frames) == 1
        assert frames[0]["error_surface"] == {"layer": "runtime", "code": "agent_init_failed", "retryable": True}
    finally:
        server._sessions.pop(sid, None)


def test_only_a_typed_prompt_marks_its_turn_as_a_persons(monkeypatch, tmp_path):
    """The mark that lets a Claude plan limit end a turn (agent/claude_plan_wait.py): a goal round chained
    onto a typed prompt runs on the same agent and must not keep it."""
    _turn_env(monkeypatch, tmp_path)
    seen = []
    agent = types.SimpleNamespace(session_id="agent-sid-1", clear_interrupt=lambda: None)
    agent.run_conversation = lambda message, **k: seen.append((message, agent._typed_turn_pending)) or {"final_response": "ok"}
    ready = threading.Event()
    ready.set()
    server._run_after_agent_ready("rid", "ui-sid", _session(agent, agent_ready=ready), "write a poem", None, None, None)
    server._dispatch_followup_turn("rid", "ui-sid", _session(agent), "[Continuing toward your goal]", "goal continuation")
    assert seen == [("write a poem", True), ("[Continuing toward your goal]", False)]
