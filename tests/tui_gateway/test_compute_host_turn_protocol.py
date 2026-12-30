"""Turn-protocol coverage for the compute host's REAL (non-seeded) frame path.

``turn.start`` → ``turn.started`` → streamed ``rpc`` event frames (``message.delta``) →
``turn.end`` carrying the session's ``history_version`` / ``message_count`` — the loop at
``ComputeHost._run_real_turn``. The Phase-0 ``session.seed`` / SpikeAgent surface is gone
(no production sender), so this drives the path the dashboard supervisor actually uses:
a ``server._sessions`` entry whose agent runs on the turn worker.
"""

from __future__ import annotations

import io
import json
import threading
import time
import types

import pytest

from tui_gateway import server
from tui_gateway.compute_host import ComputeHost


def _frames(out: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]


def _wait(out: io.StringIO, predicate, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for frame in _frames(out):
            if predicate(frame):
                return frame
        time.sleep(0.01)
    raise AssertionError(f"timed out; saw={_frames(out)}")


@pytest.fixture()
def turn_env(monkeypatch, tmp_path):
    """Neutralize the turn pipeline's environment-heavy side paths (same set as the
    prompt.submit tests) so the frame protocol is what's under test. Threads stay REAL:
    ``_run_real_turn`` joins ``session["_run_thread"]`` itself before emitting ``turn.end``."""
    monkeypatch.setattr(server, "_wire_callbacks", lambda sid: None)
    monkeypatch.setattr(server, "_sync_agent_model_with_config", lambda sid, session: None)
    monkeypatch.setattr(server, "_session_cwd", lambda session: str(tmp_path))
    monkeypatch.setattr(server, "_register_session_cwd", lambda session: None)
    monkeypatch.setattr(server, "_tts_stream_begin", lambda: None)
    monkeypatch.setattr(server, "_sync_session_key_after_compress", lambda *a, **k: None)
    monkeypatch.setattr(server, "_get_usage", lambda agent: {})


def _agent(deltas: list[str], *, delay_s: float = 0.0, interrupt: threading.Event | None = None):
    def run_conversation(prompt, *, conversation_history=None, stream_callback=None, **_kw):
        chunks = []
        for chunk in deltas:
            if interrupt is not None and interrupt.is_set():
                break
            chunks.append(chunk)
            if stream_callback is not None:
                stream_callback(chunk)
            if delay_s:
                time.sleep(delay_s)
        final = "".join(chunks)
        messages = [*(conversation_history or []), {"role": "user", "content": prompt},
                    {"role": "assistant", "content": final}]
        return {"final_response": final, "messages": messages}

    return types.SimpleNamespace(
        session_id="s1-key", run_conversation=run_conversation, clear_interrupt=lambda: None,
        hard_interrupt=lambda *a, **k: interrupt is not None and interrupt.set())


def _session(agent) -> dict:
    return {
        "agent": agent, "session_key": "s1-key", "history": [], "history_lock": threading.Lock(),
        "history_version": 0, "running": False, "attached_images": [], "image_counter": 0,
        "cols": 80, "slash_worker": None, "show_reasoning": False, "tool_progress_mode": "all",
        "inflight_turn": None, "active_session_lease": object(),
    }


def test_turn_start_streams_deltas_then_turn_end_with_history_identity(turn_env):
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    sid = "s1"
    server._sessions[sid] = _session(_agent(["a ", "b ", "c "]))
    try:
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "turn", "prompt": "hello"})
        end = _wait(out, lambda f: f["type"] == "turn.end")
    finally:
        server._sessions.pop(sid, None)
        host.close()

    frames = _frames(out)
    kinds = [f["type"] for f in frames]
    assert kinds[0] == "turn.started"
    assert kinds[-1] == "turn.end"
    started = frames[0]
    assert started["sid"] == sid and started["request_id"] == "turn" and "started_ns" in started

    # Streamed output rides the host transport as ``rpc`` frames tagged with the sid, each an
    # ``event`` JSON-RPC notification the parent forwards to the client verbatim.
    deltas = [f for f in frames if f["type"] == "rpc"
              and f["message"]["method"] == "event" and f["message"]["params"]["type"] == "message.delta"]
    assert [d["message"]["params"]["payload"]["text"] for d in deltas] == ["a ", "b ", "c "]
    assert {d["sid"] for d in deltas} == {sid}
    assert any(f["type"] == "rpc" and f["message"]["params"]["type"] == "message.complete" for f in frames)

    # turn.end carries the transcript identity the parent uses to reconcile its mirror.
    assert end["sid"] == sid and end["request_id"] == "turn"
    assert end["session_key"] == "s1-key"
    assert end["history_version"] == 1
    assert end["message_count"] == 2
    assert end["interrupted"] is False
    assert end["session_info_emitted"] is True and isinstance(end["session_info"], dict)
    assert "ended_ns" in end


def test_turn_start_without_sid_is_a_turn_error(turn_env):
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    try:
        host.handle_frame({"type": "turn.start", "request_id": "nosid", "prompt": "x"})
        err = _wait(out, lambda f: f["type"] == "turn.error")
    finally:
        host.close()
    assert err["request_id"] == "nosid" and err["message"] == "sid required"


def test_second_turn_start_while_running_is_session_busy(turn_env):
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    sid = "s1"
    session = _session(_agent(["x"]))
    session["running"] = True
    server._sessions[sid] = session
    try:
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "t2", "prompt": "hi"})
        err = _wait(out, lambda f: f["type"] == "turn.error")
    finally:
        server._sessions.pop(sid, None)
        host.close()
    assert err["request_id"] == "t2" and err["message"] == "session busy"


@pytest.mark.parametrize("staged", [False, True])
def test_isolated_queue_retries_rejected_batch_on_rotated_generation(turn_env, monkeypatch, staged):
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    child = _session(_agent(["ok"]))
    child["_queued_prompt_generation"] = 1
    monkeypatch.setitem(server._sessions, "sid", child)
    parent = _session(None)
    parent["queued_prompt"] = {"text": "next"}
    if staged:
        parent.update(attached_images=["photo.png"], attached_media=["voice.mp4"])
    else:
        parent["queued_prompt"]["image_paths"] = ["photo.png"]
    sent = []
    supervisor = types.SimpleNamespace(submit_turn=lambda frame, on_complete: sent.append((frame, on_complete)))
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda cfg: supervisor)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda session: True)
    monkeypatch.setattr(server, "_compute_host_session_info", lambda session: {})
    monkeypatch.setattr(server, "_emit", lambda *a: None)
    try:
        assert server._drain_queued_prompt("q", "sid", parent)
        frame, complete = sent[0]
        host._run_real_turn(frame)
        complete(_frames(out)[-1])
        assert len(sent) == 2
        retry = sent[1][0]
        assert retry["queued_prompt_generation"] == 1
        assert retry["text"] == "next"
        if staged:
            # A queued text-only prompt never consumes media staged for the user's next message:
            # the first frame and the generation-retry frame carry no attachments, and the staged
            # files are still waiting on the session.
            assert frame["attached_images"] == [] and frame["attached_media"] == []
            assert retry["attached_images"] == [] and retry["attached_media"] == []
            assert parent["attached_images"] == ["photo.png"]
            assert parent["attached_media"] == ["voice.mp4"]
        else:
            assert retry["attached_images"] == ["photo.png"] and retry["attached_media"] == []
            assert not parent["attached_images"] and not parent.get("attached_media")
        parent["_turn_cancel_requested"] = True
        sent[1][1]({"type": "turn.end", "queue_generation": 2, "queue_rejected": True, "interrupted": True})
        assert len(sent) == 2 and not parent.get("queued_prompt")
    finally:
        host.close()


def test_failed_dispatch_restores_staged_media_before_later_pastes(turn_env, monkeypatch):
    session = _session(None)
    session.update(attached_images=["first.png"], attached_media=["first.mp4"])

    def submit_turn(frame, *, on_complete):
        session["attached_images"].append("later.png")
        on_complete({"type": "turn.error", "reason": "send_failed"})
        raise BrokenPipeError("host gone")

    supervisor = types.SimpleNamespace(submit_turn=submit_turn)
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda cfg: supervisor)
    response = server._submit_prompt_to_compute_host("r", "sid", session, "hello")
    assert response["error"]["code"] == 5019
    assert session["attached_images"] == ["first.png", "later.png"]
    assert session["attached_media"] == ["first.mp4"]


def test_close_waiting_for_one_turn_leaves_a_worker_for_other_sessions(monkeypatch):
    out = io.StringIO()
    host = ComputeHost(stdout=out, max_workers=2, heartbeat_secs=0)
    started, release, healthy = threading.Event(), threading.Event(), threading.Event()
    closed = []

    def run(frame, claim):
        if frame["sid"] == "slow":
            started.set()
            release.wait(15)
        else:
            healthy.set()

    monkeypatch.setattr(host, "_run_real_turn", run)
    monkeypatch.setattr(server, "_close_session_by_id", lambda sid, **kw: closed.append(sid) or True)
    try:
        host.handle_frame({"type": "turn.start", "sid": "slow"})
        assert started.wait(5)
        host.handle_frame({"type": "session.close", "sid": "slow", "request_id": "close"})
        host.handle_frame({"type": "turn.start", "sid": "healthy"})
        progressed = healthy.wait(5)
        closed_early = bool(closed)
        release.set()
        ack = _wait(out, lambda f: f.get("request_id") == "close", timeout=5)
        assert progressed and not closed_early
        assert ack["type"] == "control.ack" and closed == ["slow"]
    finally:
        release.set()
        host.close()


def test_close_before_isolated_dispatch_refuses_submit_without_inline_fallback(turn_env, monkeypatch):
    events = []
    session = _session(None)
    session["active_session_lease"] = types.SimpleNamespace(
        enabled=True, session_id="s1-key", lease_id="lease", release=lambda: events.append("release"))
    monkeypatch.setitem(server._sessions, "sid", session)
    build_frame = server._compute_host_turn_frame

    def close_before_dispatch(*args, **kwargs):
        frame = build_frame(*args, **kwargs)
        assert server._close_session_by_id("sid")
        return frame

    supervisor = types.SimpleNamespace(submit_turn=lambda *a, **kw: events.append("submit"))
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *a: True)
    monkeypatch.setattr(server, "_compute_host_turn_frame", close_before_dispatch)
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda cfg: supervisor)
    monkeypatch.setattr(server, "_persist_session_row_for_submit", lambda *a: pytest.fail("ran inline"))
    response = server._methods["prompt.submit"]("p", {"session_id": "sid", "text": "hi"})
    assert events == ["release"]
    assert response["error"]["code"] == 4001
    assert not session["running"] and not session.get("_compute_host_turn_id")


def test_close_retires_only_the_requested_child_runtime(turn_env, monkeypatch):
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    closed = []
    session = _session(_agent([]))
    session["agent"].close = lambda: closed.append("sid")
    session["_notif_stop"] = threading.Event()
    monkeypatch.setitem(server._sessions, "sid", session)
    monkeypatch.setitem(server._sessions, "other", _session(_agent([])))
    try:
        host.handle_frame({"type": "session.close", "sid": "sid", "request_id": "close"})
        ack = _wait(out, lambda f: f.get("request_id") == "close")
        assert ack["type"] == "control.ack"
        assert "sid" not in server._sessions and "other" in server._sessions
        assert session["_notif_stop"].is_set() and closed == ["sid"]
    finally:
        host.close()


def test_parent_close_releases_existing_host_without_starting_one(turn_env, monkeypatch):
    retired = []
    def close_session(sid, *, timeout):
        retired.append(sid)
        return {"type": "control.ack"}

    supervisor = types.SimpleNamespace(is_running=lambda: True, close_session=close_session)
    monkeypatch.setattr(server, "_compute_host_supervisor", supervisor)
    for sid, active in (("isolated", True), ("lazy", False)):
        session = _session(None)
        session.update(_compute_host_active=active, active_session_lease=None)
        monkeypatch.setitem(server._sessions, sid, session)
        assert server._close_session_by_id(sid)
    assert retired == ["isolated"]


def test_stale_queued_prompt_generation_ends_turn_as_interrupted(turn_env):
    """A queued prompt whose generation was bumped by an interrupt must not run."""
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    sid = "s1"
    session = _session(_agent(["x"]))
    session["_queued_prompt_generation"] = 3
    server._sessions[sid] = session
    try:
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "q", "prompt": "hi",
                           "queued_prompt_generation": 2})
        end = _wait(out, lambda f: f["type"] == "turn.end")
    finally:
        server._sessions.pop(sid, None)
        host.close()
    assert end["interrupted"] is True and end["request_id"] == "q"
    assert not any(f["type"] == "turn.started" for f in _frames(out))


def test_interrupt_frame_acks_and_marks_turn_interrupted(turn_env):
    """The turn runs on the host worker while ``interrupt`` arrives on the control path."""
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    sid = "s1"
    stop = threading.Event()
    server._sessions[sid] = _session(_agent([f"{i:03d} " for i in range(200)], delay_s=0.01, interrupt=stop))
    try:
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "turn", "prompt": "go"})
        _wait(out, lambda f: f["type"] == "rpc" and f["message"]["params"]["type"] == "message.delta")
        host.handle_frame({"type": "interrupt", "sid": sid, "request_id": "stop"})
        ack = _wait(out, lambda f: f["type"] == "interrupt.ack")
        end = _wait(out, lambda f: f["type"] == "turn.end")
    finally:
        stop.set()
        server._sessions.pop(sid, None)
        host.close()

    assert ack["applied"] is True and ack["request_id"] == "stop" and "applied_ns" in ack
    assert end["interrupted"] is True
    deltas = sum(1 for f in _frames(out) if f["type"] == "rpc" and f["message"]["params"]["type"] == "message.delta")
    assert 0 < deltas < 200


def test_unknown_frame_type_is_an_error():
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    try:
        host.handle_frame({"type": "bogus", "request_id": "b"})
    finally:
        host.close()
    assert _frames(out) == [{"type": "error", "request_id": "b", "message": "unknown frame type: bogus",
                             "host_ns": _frames(out)[0]["host_ns"]}]


@pytest.mark.parametrize("kind", ["legacy", "hard-only", "dynamic-getattr"])
def test_compute_host_interrupt_uses_explicit_stop_compatibility(monkeypatch, kind):
    """Ported from the seeded-session version: the ``interrupt`` frame reaches the live
    agent through ``server._interrupt_session_turn`` → ``request_hard_interrupt``, which must
    prefer a real ``hard_interrupt`` but never trust one fabricated by ``__getattr__``."""
    calls = []

    class _Legacy:
        def interrupt(self):
            calls.append("legacy")

    class _HardOnly:
        def hard_interrupt(self):
            calls.append("hard")

    class _Dynamic:
        def interrupt(self):
            calls.append("legacy")

        def __getattr__(self, name):
            if name == "hard_interrupt":
                return lambda: calls.append("fabricated-hard")
            raise AttributeError(name)

    agent = {"legacy": _Legacy(), "hard-only": _HardOnly(), "dynamic-getattr": _Dynamic()}[kind]
    # The child never routes back to a supervisor (HERMES_COMPUTE_HOST_CHILD=1 in production).
    monkeypatch.setenv("HERMES_COMPUTE_HOST_CHILD", "1")
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    sid = "s1"
    session = _session(agent)
    session["running"] = True
    server._sessions[sid] = session
    try:
        host._handle_interrupt({"sid": sid, "request_id": "stop"})
    finally:
        server._sessions.pop(sid, None)
        host.close()

    assert calls == ["hard" if kind == "hard-only" else "legacy"]
    ack = _frames(out)[-1]
    assert ack["type"] == "interrupt.ack" and ack["applied"] is True
    assert session["_turn_cancel_requested"] is True


def test_host_builds_the_session_agent_with_the_frame_login(monkeypatch):
    """The host process has no record for a first turn, and its pipe names no login, so the agent is built
    from the login the frame carries and the new record keeps it for later rebuilds."""
    host = ComputeHost(stdout=io.StringIO(), heartbeat_secs=0)
    captured = {}

    def fake_make_agent(sid, key, **kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(session_id=key)

    def fake_init_session(sid, key, agent, history, **kwargs):
        monkeypatch.setitem(server._sessions, sid, {"agent": agent, "session_key": key})

    monkeypatch.setattr(server, "_make_agent", fake_make_agent)
    monkeypatch.setattr(server, "_transfer_db_to_agent", lambda agent, db: False)
    monkeypatch.setattr(server, "_init_session", fake_init_session)
    server._sessions.pop("s-login", None)

    session = host._build_server_session(
        server, {"sid": "s-login", "session_key": "login-key", "history": [], "auth_user_id": "basic:alice"},
        "s-login")

    assert captured["auth_user_id"] == "basic:alice"
    assert session["auth_user_id"] == "basic:alice"
    assert server._session_auth_user_id(session) == "basic:alice"


def test_isolated_stop_after_frame_before_dispatch_cancels_without_submitting(turn_env, monkeypatch):
    """andrexibiza P2: a Stop after the turn frame is built but before dispatch commits wins.

    The admission is released locally and the fake supervisor never sees submit_turn.
    """
    sid = "iso-stop-frame"
    session = _session(None)
    monkeypatch.setitem(server._sessions, sid, session)
    calls = []

    class _Supervisor:
        def submit_turn(self, frame, *, on_complete=None):
            calls.append(("submit", frame["request_id"]))
            return frame["request_id"]

        def interrupt(self, sid_, *, request_id=None):
            calls.append(("interrupt", sid_, request_id))

    fake = _Supervisor()
    real_build = server._compute_host_turn_frame
    stop_result = {}

    def build_then_stop(*args, **kwargs):
        frame = real_build(*args, **kwargs)
        stop_result["response"] = server._methods["session.interrupt"]("stop-frame", {"session_id": sid})
        return frame

    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *a: True)
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda cfg=None: fake)
    monkeypatch.setattr(server, "_compute_host_turn_frame", build_then_stop)
    monkeypatch.setattr(server, "_persist_session_row_for_submit", lambda *a: pytest.fail("ran inline"))
    try:
        response = server._methods["prompt.submit"]("p", {"session_id": sid, "text": "hi"})
        assert stop_result["response"]["result"]["status"] == "interrupted"
        assert calls == []  # Stop won before dispatch: no submission and no child interrupt
        assert response["result"]["status"] == "cancelled"
        assert session["running"] is False
        assert session.get("inflight_turn") is None
        assert not session.get("_compute_host_turn_id")
        assert "_turn_claim" not in session and "_turn_token" not in session
    finally:
        server._sessions.pop(sid, None)


def test_isolated_stop_after_dispatch_token_orders_interrupt_after_submission(turn_env, monkeypatch):
    """andrexibiza P2: a Stop after the dispatch token is installed is ordered after the
    supervisor submission, so the child observes turn.start and then the interrupt."""
    sid = "iso-stop-token"
    session = _session(None)
    monkeypatch.setitem(server._sessions, sid, session)
    events = []

    class _Supervisor:
        def submit_turn(self, frame, *, on_complete=None):
            events.append(("submit", frame["request_id"]))
            return frame["request_id"]

        def interrupt(self, sid_, *, request_id=None):
            events.append(("interrupt", sid_, request_id))

    fake = _Supervisor()
    stop_result = {}

    def supervisor_after_stop(cfg=None):
        # Runs after _submit_prompt_to_compute_host installed the dispatch token and before
        # supervisor.submit_turn sees the frame.
        if "response" not in stop_result:
            stop_result["response"] = server._methods["session.interrupt"]("stop-token", {"session_id": sid})
        return fake

    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *a: True)
    monkeypatch.setattr(server, "_get_compute_host_supervisor", supervisor_after_stop)
    monkeypatch.setattr(server, "_persist_session_row_for_submit", lambda *a: pytest.fail("ran inline"))
    try:
        response = server._methods["prompt.submit"]("p", {"session_id": sid, "text": "hi"})
        assert stop_result["response"]["result"] == {"status": "interrupted", "turn_isolation": True}
        assert [kind for kind, *_ in events] == ["submit", "interrupt"]
        assert events[0][1] == session["_compute_host_turn_id"]
        assert events[1] == ("interrupt", sid, "interrupt-stop-token")
        assert response["result"] == {"status": "streaming", "turn_isolation": True}
        assert session["running"] is True
        assert session["inflight_turn"]["user"] == "hi"
        assert session.get("_compute_host_dispatch_pending") is None
        assert session.get("_compute_host_pending_interrupt") is None
    finally:
        server._sessions.pop(sid, None)
