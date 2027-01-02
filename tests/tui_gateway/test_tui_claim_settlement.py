"""A TUI turn that ends before its body runs is settled by its own claim, and only its own.

The claim (``session["_turn_claim"]``) owns what its turn took when it claimed: the staged attachments, the
one-shot model / MoA restore pending then, the hosted-room slot and receipt, the crash auto-continue inputs
and the /loop tick. A Stop answered before the body runs settles exactly those, BEFORE ``running`` is
released and before a prompt queued after the Stop is drained; anything staged for the next prompt after
the claim survives. Each case replays the window between the claim and the admission gate
(``_ensure_session_db_row``) through the real entry points.
"""

from __future__ import annotations

import io
import threading
import types

import pytest

from tui_gateway import server
from tui_gateway.compute_host import ComputeHost
from tui_gateway.host_supervisor import HostSupervisor
from tui_gateway.turn_marker import record_turn_start
from tests.tui_gateway.test_compute_host_turn_protocol import _session as _host_session
from tests.tui_gateway.test_compute_host_turn_protocol import _wait
from tests.tui_gateway.test_compute_host_turn_protocol import turn_env as turn_env_fixture
from tests.tui_gateway.test_tui_claim_bound_stop import _WAIT_S, _idle, _stop, _wait_for
from tests.tui_gateway.test_tui_claim_bound_stop import stop_window as stop_window_fixture
from tests.tui_gateway.test_tui_gateway_server import _session as _base_session

stop_window, turn_env = stop_window_fixture, turn_env_fixture


def _submit(text: str, **params) -> dict:
    return server.handle_request(
        {"id": text, "method": "prompt.submit", "params": {"session_id": "sid", "text": text, **params}})


def _stop_in_admission(session, pause) -> None:
    assert pause.entered.wait(_WAIT_S)
    assert _stop()["result"]["status"] == "interrupted"
    assert session["running"] is True, "Stop freed a claim its claimant still holds"


@pytest.fixture
def sent_attachments(monkeypatch):
    sent: list[list[str]] = []

    def route(_agent, prompt, attachments):
        sent.append(list(attachments))
        return prompt

    monkeypatch.setattr(server, "_route_turn_images", route)
    return sent


def test_attachment_staged_after_stop_rides_only_the_queued_prompt(stop_window, sent_attachments):
    """The stopped prompt's image never reaches the next prompt, and the image attached after the Stop for the
    corrected prompt is not wiped by settling the stopped turn: it rides the prompt queued after the Stop."""
    agent, session, _emitted, pause = stop_window
    session["attached_images"] = ["/stopped.png"]
    assert _submit("first")["result"]["status"] == "streaming"
    _stop_in_admission(session, pause)
    with session["history_lock"]:
        session["attached_images"].append("/next.png")
    assert _submit("second", queued=True)["result"]["status"] == "queued"
    pause.release.set()

    _wait_for(lambda: any(p == "second" for p, _ in agent.runs), "the queued prompt to run")
    _wait_for(lambda: _idle(session), "the queued turn to finish")
    assert [p for p, _ in agent.runs] == ["second"]
    assert sent_attachments == [["/next.png"]], "the stopped prompt's image rode the next prompt"
    assert session["attached_images"] == []


def test_attachment_staged_after_stop_stays_staged_for_the_next_prompt(stop_window, sent_attachments):
    agent, session, _emitted, pause = stop_window
    session["attached_images"] = ["/stopped.png"]
    session["attached_media"] = ["/stopped.ogg"]
    assert _submit("first")["result"]["status"] == "streaming"
    _stop_in_admission(session, pause)
    with session["history_lock"]:
        session["attached_images"].append("/next.png")
    pause.release.set()

    _wait_for(lambda: _idle(session), "the stopped turn to settle")
    assert agent.runs == [] and sent_attachments == []
    assert session["attached_images"] == ["/next.png"], "settling the stopped turn touched the next prompt's image"
    assert session["attached_media"] == [], "the stopped prompt's clip is still staged for the next prompt"


@pytest.fixture
def restores(monkeypatch):
    done: list[tuple[str, object]] = []
    monkeypatch.setattr(server, "_restore_agent_model_runtime", lambda _agent, snap: done.append(("once", snap)))
    monkeypatch.setattr(server, "_apply_model_switch", lambda _sid, _session, raw, **_kw: done.append(("moa", raw)))
    for name in ("_restart_slash_worker", "_persist_live_session_runtime", "_persist_live_session_system_prompt"):
        monkeypatch.setattr(server, name, lambda *_a, **_kw: None)
    return done


def test_stop_at_the_gate_restores_the_one_shot_model_and_moa_it_claimed(stop_window, restores):
    """After ``/model --once`` or ``/moa``, a stopped prompt must not leave the temporary model for the next one."""
    _agent, session, _emitted, pause = stop_window
    once = {"model": "base-model"}
    session["one_turn_model_restore"] = once
    session["moa_one_shot_restore"] = {"override": None, "model": "base-model", "provider": "base"}
    assert _submit("first")["result"]["status"] == "streaming"
    _stop_in_admission(session, pause)
    pause.release.set()

    _wait_for(lambda: _idle(session), "the stopped turn to settle")
    assert restores == [("once", once), ("moa", "base-model --provider base")]
    assert "one_turn_model_restore" not in session and "moa_one_shot_restore" not in session


def test_one_shot_requested_after_stop_belongs_to_the_next_prompt(stop_window, restores):
    _agent, session, _emitted, pause = stop_window
    assert _submit("first")["result"]["status"] == "streaming"
    _stop_in_admission(session, pause)
    after_stop = {"override": None, "model": "base-model", "provider": "base"}
    session["moa_one_shot_restore"] = after_stop  # /moa for the corrected prompt, while the stopped one settles
    pause.release.set()

    _wait_for(lambda: _idle(session), "the stopped turn to settle")
    assert restores == []
    assert session["moa_one_shot_restore"] is after_stop


def test_stopped_hosted_turn_answers_its_receipt_and_frees_its_slot_before_running(stop_window, monkeypatch):
    _agent, session, _emitted, pause = stop_window
    session["source"] = "bot_room"
    receipts: list[dict] = []
    slot_released_while_running: list[bool] = []
    monkeypatch.setattr(server, "_release_hosted_room_turn_slot",
                        lambda s: slot_released_while_running.append(bool(s.get("running"))))
    task = {"room_id": "r", "task_id": "t", "thread_id": "th", "turn_id": "tu", "member_id": "m", "owner": "o",
            "execution_generation": 1}
    resp = server._methods["prompt.submit"]("1", {
        "session_id": "sid", "text": "hosted", "_hosted_task": task, "_hosted_terminal_callback": receipts.append})
    assert resp["result"]["status"] == "streaming", resp
    _stop_in_admission(session, pause)
    pause.release.set()

    _wait_for(lambda: _idle(session), "the stopped hosted turn to settle")
    assert receipts == [{"status": "cancelled", "text": ""}]
    assert "_hosted_room_task" not in session
    assert slot_released_while_running == [True], "the hosted slot was not settled before running was released"


def test_stopped_auto_continue_leaves_nothing_for_the_next_prompt(stop_window, monkeypatch):
    """A Stop during the crash auto-continue: the next prompt's crash marker records its own text, attempt 0."""
    agent, session, _emitted, pause = stop_window
    monkeypatch.setattr(server, "_load_cfg", dict)
    monkeypatch.setattr(server, "_start_agent_build", lambda *_a: None)
    monkeypatch.setattr(server, "_wait_agent", lambda *_a, **_kw: None)
    markers: list[tuple[str, int]] = []
    real_record = server.record_turn_start

    def record(home, key, text, *, attempts=0, **kw):
        markers.append((text, attempts))
        return real_record(home, key, text, attempts=attempts, **kw)

    monkeypatch.setattr(server, "record_turn_start", record)
    record_turn_start(server._session_home(session), "session-key", "original crashed prompt")
    assert server._maybe_schedule_auto_continue("sid", session, "session-key") is not None
    _stop_in_admission(session, pause)
    pause.release.set()
    _wait_for(lambda: _idle(session), "the stopped continuation to settle")
    assert agent.runs == []
    assert session["_auto_continue_scheduled"] is False

    assert _submit("next")["result"]["status"] == "streaming"
    _wait_for(lambda: agent.runs and _idle(session), "the next prompt to finish")
    assert markers == [("next", 0)], "the next prompt's crash marker recorded the stopped continuation"


def test_stopped_slash_loop_turn_abandons_its_tick_before_running_is_released(stop_window, monkeypatch):
    agent, session, _emitted, pause = stop_window
    abandoned_while_running: list[bool] = []

    class _Loop:
        state = None

        def abandon_tick(self, **_kw):
            abandoned_while_running.append(bool(session.get("running")))

        def complete_tick(self, _reply):
            raise AssertionError("no reply answers a stopped tick")

    monkeypatch.setitem(server._methods, "command.dispatch",
                        lambda _rid, _params: {"result": {"type": "send", "message": "run the skill"}})
    monkeypatch.setattr(server, "_publish_session_control_snapshot", lambda *_a, **_kw: None)
    assert server._notif_claim_turn(session)
    tick = threading.Thread(
        target=server._notif_slash_loop_tick, args=("r-loop", "sid", session, _Loop(), "/skill"), daemon=True)
    tick.start()
    _stop_in_admission(session, pause)
    pause.release.set()
    tick.join(_WAIT_S)
    assert not tick.is_alive()

    _wait_for(lambda: _idle(session), "the stopped loop turn to settle")
    assert agent.runs == []
    assert abandoned_while_running[:1] == [True], abandoned_while_running


def _recording_agent(runs: list[str]):
    def run_conversation(prompt, *, conversation_history=None, stream_callback=None, **_kw):
        runs.append(prompt)
        return {"final_response": "ok", "messages": [
            *(conversation_history or []), {"role": "user", "content": prompt}, {"role": "assistant", "content": "ok"}]}

    return types.SimpleNamespace(session_id="s1-key", run_conversation=run_conversation,
                                 clear_interrupt=lambda: None, hard_interrupt=lambda *_a, **_kw: None)


@pytest.mark.parametrize("parent_gen", [0, 1], ids=["first-stop", "after-idle-stop"])
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_isolated_stop_during_startup_cancels_that_turn_and_a_queued_prompt_runs(turn_env, monkeypatch, warm,
                                                                                 parent_gen):
    """Turn isolation: a Stop while the child builds its first agent (cold) or installs the borrowed lease
    (warm) cancels the starting turn, and the prompt the parent queued after that Stop (carrying the
    parent's bumped queue generation) still runs. The child starts from the parent's generation, so an
    earlier idle Stop in the parent (``parent_gen=1``) does not leave the two sides apart."""
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    sid, runs = "s1", []
    agent = _recording_agent(runs)
    entered, release = threading.Event(), threading.Event()
    if warm:
        server._sessions[sid] = _host_session(agent)
    real_ensure = host._ensure_server_session

    def ensure(srv, frame):
        if frame["request_id"] == "stopped":
            entered.set()
            assert release.wait(_WAIT_S)
        srv._sessions.setdefault(sid, _host_session(agent))  # cold: the first build registers the session
        return real_ensure(srv, frame)

    monkeypatch.setattr(host, "_ensure_server_session", ensure)
    try:
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "stopped", "prompt": "stopped",
                           "queue_generation": parent_gen})
        assert entered.wait(_WAIT_S)
        host.handle_frame({"type": "interrupt", "sid": sid, "request_id": "stop", "stop": True})
        ack = _wait(out, lambda f: f["type"] == "interrupt.ack")
        release.set()
        stopped = _wait(out, lambda f: f["type"] == "turn.end" and f["request_id"] == "stopped")
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "queued", "prompt": "queued",
                           "queued_prompt_generation": parent_gen + 1, "queue_generation": parent_gen + 1})
        queued = _wait(out, lambda f: f["type"] in {"turn.end", "turn.error"} and f["request_id"] == "queued")
    finally:
        release.set()
        server._sessions.pop(sid, None)
        host.close()

    assert ack["applied"] is True, "the Stop found nothing to cancel during startup"
    assert stopped["interrupted"] is True
    assert queued["type"] == "turn.end" and queued["interrupted"] is False, queued
    assert runs == ["queued"], f"stopped startup turn ran or the queued prompt was dropped: {runs}"
    assert not host._starting and not host._missed_stops


def test_busy_correction_lets_a_starting_isolated_turn_run_and_the_queued_prompt_follow(turn_env, monkeypatch):
    """``busy=interrupt`` during cold startup: the parent queues the second message and sends a busy correction
    (``stop: false``), which never advanced the parent's generation. The child must neither cancel the starting
    turn nor advance its own generation alone, or the queued message arrives stale and never runs."""
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    sid, runs = "s1", []
    agent = _recording_agent(runs)
    entered, release = threading.Event(), threading.Event()
    real_ensure = host._ensure_server_session

    def ensure(srv, frame):
        if frame["request_id"] == "first":
            entered.set()
            assert release.wait(_WAIT_S)
        srv._sessions.setdefault(sid, _host_session(agent))
        return real_ensure(srv, frame)

    monkeypatch.setattr(host, "_ensure_server_session", ensure)
    try:
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "first", "prompt": "first",
                           "queue_generation": 0})
        assert entered.wait(_WAIT_S)
        host.handle_frame({"type": "interrupt", "sid": sid, "request_id": "busy", "stop": False})
        ack = _wait(out, lambda f: f["type"] == "interrupt.ack")
        release.set()
        first = _wait(out, lambda f: f["type"] in {"turn.end", "turn.error"} and f["request_id"] == "first")
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "queued", "prompt": "queued",
                           "queued_prompt_generation": 0, "queue_generation": 0})
        queued = _wait(out, lambda f: f["type"] in {"turn.end", "turn.error"} and f["request_id"] == "queued")
    finally:
        release.set()
        server._sessions.pop(sid, None)
        host.close()

    assert ack["applied"] is False
    assert first["type"] == "turn.end" and first["interrupted"] is False, first
    assert queued["type"] == "turn.end" and queued["interrupted"] is False, queued
    assert runs == ["first", "queued"], runs


def test_busy_correction_on_a_warm_child_keeps_the_parents_queue_generation(turn_env):
    out = io.StringIO()
    host = ComputeHost(stdout=out, heartbeat_secs=0)
    sid, runs = "s1", []
    session = server._sessions[sid] = _host_session(_recording_agent(runs))
    session.update(_queued_prompt_generation=3, _queue_generation_seeded=True)
    try:
        host.handle_frame({"type": "interrupt", "sid": sid, "request_id": "busy", "stop": False})
        _wait(out, lambda f: f["type"] == "interrupt.ack")
        assert session["_queued_prompt_generation"] == 3, "a busy correction advanced the child alone"
        host.handle_frame({"type": "interrupt", "sid": sid, "request_id": "stop", "stop": True})
        _wait(out, lambda f: f["type"] == "interrupt.ack" and f["request_id"] == "stop")
        assert session["_queued_prompt_generation"] == 4, "the user's Stop advances both sides"
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "queued", "prompt": "queued",
                           "queued_prompt_generation": 4, "queue_generation": 4})
        queued = _wait(out, lambda f: f["type"] in {"turn.end", "turn.error"} and f["request_id"] == "queued")
    finally:
        server._sessions.pop(sid, None)
        host.close()
    assert queued["type"] == "turn.end" and queued["interrupted"] is False and runs == ["queued"], queued


def test_parent_frames_carry_its_queue_generation_and_mark_busy_corrections(monkeypatch):
    session = {"history_lock": threading.Lock(), "_queued_prompt_generation": 2, "session_key": "k"}
    monkeypatch.setattr(server, "_session_cwd", lambda _s: "/")
    frame = server._compute_host_turn_frame("r", "sid", session, "hi")
    assert frame["queue_generation"] == 2

    sent: list[dict] = []
    supervisor = HostSupervisor.__new__(HostSupervisor)
    monkeypatch.setattr(supervisor, "start", lambda: None, raising=False)
    monkeypatch.setattr(supervisor, "_send_frame", sent.append, raising=False)
    supervisor.interrupt("sid", stop=False)
    supervisor.interrupt("sid", request_id="stop")
    assert [f["stop"] for f in sent] == [False, True]


@pytest.fixture
def deferred_build(stop_window, monkeypatch):
    """prompt.submit while the agent build is still running: the turn thread waits in _wait_agent_for_prompt."""
    agent, session, emitted, pause = stop_window
    pause.release.set()
    session["agent"], session["agent_ready"] = None, threading.Event()
    monkeypatch.setattr(server, "_start_agent_build", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_restart_completed_failed_agent_build", lambda *_a, **_kw: True)
    return agent, session, emitted


def _wait_settled(session) -> None:
    _wait_for(lambda: not session["running"] and session.get("_turn_claim") is None, "the stopped turn to settle")


def test_prompt_queued_after_a_stop_during_a_deferred_build_waits_for_the_build(deferred_build, monkeypatch):
    agent, session, emitted = deferred_build
    monkeypatch.setattr(server, "_AGENT_BUILD_WAIT_SLICE", 0.5)  # the Stop is noticed after the queueing
    assert _submit("first")["result"]["status"] == "streaming"
    assert _stop()["result"]["status"] == "interrupted"
    with session["history_lock"]:
        server._enqueue_prompt(session, "second", None)
    _wait_settled(session)
    session["agent"] = agent  # the build finishes after the Stop
    session["agent_ready"].set()

    _wait_for(lambda: agent.runs and _idle(session), "the queued prompt to run once the build finished")
    assert agent.runs == [("second", False)]
    assert not any(event == "message.complete" and payload.get("status") == "error" for event, payload in emitted)


def test_build_failure_after_a_stop_settles_the_stopped_turn_as_cancelled(deferred_build, restores, monkeypatch):
    """The Stop lands, then the build fails inside the same wait slice: the turn was cancelled, not failed. Its
    attachments are dropped, its one-shots undone, and a prompt queued after the Stop is drained."""
    _agent, session, emitted = deferred_build
    monkeypatch.setattr(server, "_AGENT_BUILD_WAIT_SLICE", 60.0)
    session.update(attached_images=["/stopped.png"], attached_media=["/stopped.ogg"])
    once = {"model": "base-model"}
    session["one_turn_model_restore"] = once
    session["moa_one_shot_restore"] = {"override": None, "model": "base-model", "provider": "base"}
    assert _submit("first")["result"]["status"] == "streaming"
    assert _stop()["result"]["status"] == "interrupted"
    with session["history_lock"]:
        server._enqueue_prompt(session, "second", None)
    session["agent_error"] = "MCP init boom"
    session["agent_ready"].set()

    _wait_for(lambda: _idle(session) and not session.get("queued_prompt"), "the stopped turn to settle and drain")
    assert session["attached_images"] == [] and session["attached_media"] == [], "the stopped prompt's files came back"
    assert restores == [("once", once), ("moa", "base-model --provider base")]
    first_terminal = next(payload for event, payload in emitted if event in {"message.complete", "error"})
    assert "cancelled" in str(first_terminal.get("message", "")).lower(), first_terminal


def _hosted_submit(receipts: list) -> dict:
    task = {"room_id": "r", "task_id": "t", "thread_id": "th", "turn_id": "tu", "member_id": "m", "owner": "o",
            "execution_generation": 1}
    return server._methods["prompt.submit"]("1", {
        "session_id": "sid", "text": "hosted", "_hosted_task": task, "_hosted_terminal_callback": receipts.append})


def test_hosted_build_failure_after_a_stop_answers_cancelled(deferred_build, monkeypatch):
    _agent, session, _emitted = deferred_build
    monkeypatch.setattr(server, "_AGENT_BUILD_WAIT_SLICE", 60.0)
    session["source"] = "bot_room"
    receipts: list[dict] = []
    assert _hosted_submit(receipts)["result"]["status"] == "streaming"
    assert _stop()["result"]["status"] == "interrupted"
    session["agent_error"] = "MCP init boom"
    session["agent_ready"].set()
    _wait_for(lambda: _idle(session), "the stopped hosted turn to settle")
    assert receipts == [{"status": "cancelled", "text": ""}]


@pytest.mark.parametrize("failure", ["storage", "thread_start"])
def test_synchronous_hosted_submit_failure_answers_only_through_the_rpc(stop_window, monkeypatch, failure):
    """No turn thread owns the turn yet: the room driver learns of the failure from the RPC alone (and requeues),
    never from a durable ``failed`` receipt that takes its fence away first."""
    _agent, session, _emitted, pause = stop_window
    pause.release.set()
    session["source"] = "bot_room"
    receipts: list[dict] = []
    if failure == "storage":
        monkeypatch.setattr(server, "_persist_session_row_for_submit",
                            lambda rid, *_a, **_kw: server._err(rid, 5072, "storage down"))
        assert _hosted_submit(receipts)["error"]["code"] == 5072
    else:
        real_thread = threading.Thread

        class _Thread(real_thread):
            def start(self):
                if self.name.startswith("prompt-submit-"):
                    raise RuntimeError("can't start new thread")
                super().start()

        class _Threading:
            Thread = _Thread

            def __getattr__(self, name):
                return getattr(threading, name)

        monkeypatch.setattr(server, "threading", _Threading())
        with pytest.raises(RuntimeError, match="can't start"):
            _hosted_submit(receipts)
    assert receipts == [], receipts
    assert session["running"] is False and session.get("_turn_claim") is None


def test_stopped_notification_turn_leaves_the_users_pending_one_shots(stop_window, restores):
    """``/moa`` (or ``/model --once``) armed for the user's next prompt: a notification turn that claims the session
    first and is stopped before admission must not undo it; the question sent next still runs on it."""
    agent, session, _emitted, pause = stop_window
    once, moa = {"model": "base-model"}, {"override": None, "model": "base-model", "provider": "base"}
    session["one_turn_model_restore"], session["moa_one_shot_restore"] = once, moa
    assert server._notif_claim_turn(session)
    claimant = threading.Thread(
        target=server._notif_submit, args=("r-wake", "sid", session, "wake", "test wake"), daemon=True)
    claimant.start()
    _stop_in_admission(session, pause)
    pause.release.set()
    claimant.join(_WAIT_S)
    _wait_for(lambda: _idle(session), "the stopped notification turn to settle")
    assert agent.runs == [] and restores == []
    assert session["one_turn_model_restore"] is once and session["moa_one_shot_restore"] is moa


def test_stopped_slash_loop_turn_undoes_only_the_override_its_command_armed(stop_window, restores, monkeypatch):
    agent, session, _emitted, pause = stop_window
    once = {"model": "user-model"}
    session["one_turn_model_restore"] = once  # the user's, for their own next prompt
    loop_moa = {"override": None, "model": "base-model", "provider": "base"}

    def dispatch(_rid, _params):
        session["moa_one_shot_restore"] = loop_moa  # the /loop command's own /moa
        return {"result": {"type": "send", "message": "ask the panel"}}

    class _Loop:
        state = None

        def abandon_tick(self, **_kw):
            pass

        def complete_tick(self, _reply):
            raise AssertionError("no reply answers a stopped tick")

    monkeypatch.setitem(server._methods, "command.dispatch", dispatch)
    monkeypatch.setattr(server, "_publish_session_control_snapshot", lambda *_a, **_kw: None)
    assert server._notif_claim_turn(session)
    tick = threading.Thread(
        target=server._notif_slash_loop_tick, args=("r-loop", "sid", session, _Loop(), "/moa ask"), daemon=True)
    tick.start()
    _stop_in_admission(session, pause)
    pause.release.set()
    tick.join(_WAIT_S)
    _wait_for(lambda: _idle(session), "the stopped loop turn to settle")
    assert agent.runs == []
    assert restores == [("moa", "base-model --provider base")]
    assert session["one_turn_model_restore"] is once


class _RecordingSupervisor:
    """The compute host as the parent sees it: the frames it was sent, in order."""

    def __init__(self):
        self.sent: list[tuple] = []

    def submit_turn(self, frame, *, on_complete=None):
        self.sent.append(("turn.start", frame["text"], [*frame["attached_images"], *frame["attached_media"]]))
        return frame["request_id"]

    def interrupt(self, _sid, *, request_id=None, stop=True):
        self.sent.append(("interrupt",))

    def has_pending_turn(self, _sid):
        return False


@pytest.fixture
def isolated_window(monkeypatch):
    """A turn-isolated (lazy) session whose first ``turn.start`` frame pauses while it is built: the window
    between the turn's claim and its send."""
    session = _base_session(agent_ready=threading.Event())
    session["agent"] = None
    server._sessions["sid"] = session
    supervisor = _RecordingSupervisor()
    entered, release = threading.Event(), threading.Event()
    real_frame = server._compute_host_turn_frame
    monkeypatch.setattr(server, "_load_cfg", lambda: {"dashboard": {"turn_isolation": True}})
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda _cfg=None: supervisor)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_emit", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_session_cwd", lambda _s: "/")

    def frame(rid, sid, sess, text, **kw):
        if text == "old":
            entered.set()
            assert release.wait(_WAIT_S)
        return real_frame(rid, sid, sess, text, **kw)

    monkeypatch.setattr(server, "_compute_host_turn_frame", frame)
    try:
        yield session, supervisor, entered, release
    finally:
        release.set()
        server._sessions.pop("sid", None)


@pytest.mark.parametrize("path", ["submit", "drain"])
def test_isolated_stop_before_turn_start_never_sends_the_stopped_prompt(isolated_window, path):
    """Turn isolation: a Stop after the turn is claimed but before its ``turn.start`` is written cancels it in
    the parent. The stopped prompt (and its attachment) never reaches the child, the cancelled claim is settled
    there, and the prompt queued after the Stop is sent alone with its own attachment."""
    session, supervisor, entered, release = isolated_window
    session["_compute_host_active"] = True  # An existing child receives Stop even before the next frame.
    result: dict = {}
    if path == "submit":
        session["attached_images"] = ["old.png"]
        worker = threading.Thread(target=lambda: result.update(_submit("old")), daemon=True)
    else:
        with session["history_lock"]:
            server._enqueue_prompt(session, "old", None, image_paths=["old.png"])
        worker = threading.Thread(target=server._drain_queued_prompt, args=("r", "sid", session), daemon=True)
    worker.start()
    assert entered.wait(_WAIT_S)
    assert _stop()["result"]["status"] == "interrupted"
    with session["history_lock"]:
        server._enqueue_prompt(session, "next", None, image_paths=["next.png"])
    release.set()
    worker.join(_WAIT_S)
    assert not worker.is_alive()

    assert supervisor.sent == [("interrupt",), ("turn.start", "next", ["next.png"])], supervisor.sent
    if path == "submit":
        assert result["result"]["status"] == "cancelled", result
    assert session.get("queued_prompt") is None
    assert session["running"] is True, "the follow-up's isolated turn is in flight"


def test_isolated_admission_stop_drains_a_successor_queued_in_the_gap(isolated_window):
    """Turn isolation: a Stop while an isolated admission is still uncommitted clears the queue and
    cancels its claim, and a successor submit that sees the stale ``running`` flag queues — it must be
    drained by the cancelled admission's settlement, not stranded (or overtaken by a later prompt)."""
    session, supervisor, entered, release = isolated_window
    result: dict = {}
    worker = threading.Thread(target=lambda: result.update(_submit("old")), daemon=True)
    worker.start()
    assert entered.wait(_WAIT_S)
    assert _stop()["result"]["status"] == "interrupted"
    assert session["running"] is True, "Stop freed a claim its admission still holds"
    # The successor arrives in the gap before the stopped admission reaches its commit point.
    successor = _submit("next", queued=True)
    assert successor["result"]["status"] == "queued", successor
    assert session.get("queued_prompt") and session["queued_prompt"]["text"] == "next"
    release.set()
    worker.join(_WAIT_S)
    assert not worker.is_alive()

    _wait_for(lambda: supervisor.sent, "the cancelled admission to drain the queued successor")
    assert supervisor.sent == [("turn.start", "next", [])], supervisor.sent
    assert result["result"]["status"] == "cancelled", result
    assert session.get("queued_prompt") is None
    assert session["running"] is True, "the drained successor's isolated turn is in flight"


def test_isolated_stop_after_turn_start_reaches_the_child_behind_the_frame(isolated_window, monkeypatch):
    """The other order: a Stop while the frame is being sent waits for the send, so the child is told about the
    starting turn before the interrupt that cancels it."""
    _session, supervisor, _entered, release = isolated_window
    sending, sent = threading.Event(), threading.Event()
    real_submit = supervisor.submit_turn

    def slow_submit(frame, **kw):
        sending.set()
        assert sent.wait(_WAIT_S)
        return real_submit(frame, **kw)

    monkeypatch.setattr(supervisor, "submit_turn", slow_submit)
    release.set()
    worker = threading.Thread(target=lambda: _submit("old"), daemon=True)
    worker.start()
    assert sending.wait(_WAIT_S)
    stopper = threading.Thread(target=_stop, daemon=True)
    stopper.start()
    stopper.join(0.2)
    assert stopper.is_alive(), "the Stop overtook the turn.start it is meant to cancel"
    sent.set()
    worker.join(_WAIT_S)
    stopper.join(_WAIT_S)
    assert [f[0] for f in supervisor.sent] == ["turn.start", "interrupt"], supervisor.sent


def test_post_stop_drain_after_a_failed_save_waits_for_the_build(deferred_build, monkeypatch):
    """The save fails on the RPC thread while the user presses Stop and queues a follow-up, before any build has
    started. The RPC answers at once; the follow-up is not consumed as a missing-agent error but waits for the
    build this drain starts, and runs once it is ready."""
    agent, session, emitted = deferred_build
    builds: list[str] = []
    monkeypatch.setattr(server, "_start_agent_build", lambda sid, _s: builds.append(sid))

    def failing_save(rid, *_a, **_kw):
        assert _stop()["result"]["status"] == "interrupted"
        with session["history_lock"]:
            server._enqueue_prompt(session, "second", None)
            server._release_active_session_slot(session)
        return server._err(rid, 5072, "storage down")

    monkeypatch.setattr(server, "_persist_session_row_for_submit", failing_save)
    assert _submit("first")["error"]["code"] == 5072
    assert session["running"] is False and session.get("queued_prompt"), "the follow-up was consumed unready"
    _wait_for(lambda: builds == ["sid"], "the drain to start the build the failed save never started")
    session["agent"] = agent
    session["agent_ready"].set()

    _wait_for(lambda: agent.runs and _idle(session), "the follow-up to run once the build finished")
    assert agent.runs == [("second", False)]
    assert not any(event == "message.complete" and payload.get("status") == "error" for event, payload in emitted)


def test_post_stop_drain_that_outwaits_the_build_ends_with_the_retryable_timeout(deferred_build, monkeypatch):
    agent, session, _emitted = deferred_build
    monkeypatch.setattr(server, "_AGENT_BUILD_WAIT_SLICE", 0.5)  # the Stop is noticed after the queueing
    monkeypatch.setattr(server, "_agent_build_wait_cap", lambda: 1.0)
    assert _submit("first")["result"]["status"] == "streaming"
    assert _stop()["result"]["status"] == "interrupted"
    with session["history_lock"]:
        server._enqueue_prompt(session, "second", None)

    _wait_for(lambda: _idle(session) and not session.get("queued_prompt"), "the follow-up to give up on the build")
    turn = session["inflight_turn"]
    assert turn["user"] == "second", "the timed-out follow-up is not replayable"
    assert "timed out after 1s" in turn["error"] and "retry once the session is ready" in turn["error"], turn
    assert turn["error_surface"]["retryable"] is True
    assert agent.runs == []


def test_stop_during_build_failure_settlement_drains_the_prompt_queued_after_it(deferred_build, monkeypatch):
    """The build fails (no Stop yet); while its terminal error is emitted the user presses Stop and queues a
    follow-up. The failure settles as cancelled and the follow-up is drained, not stranded."""
    _agent, session, _emitted = deferred_build
    monkeypatch.setattr(server, "_AGENT_BUILD_WAIT_SLICE", 60.0)
    real_emit_error = server._emit_terminal_turn_error
    stopped: list[bool] = []

    def emit_error(sid, sess, *a, **kw):
        if not stopped:
            stopped.append(True)
            assert _stop()["result"]["status"] == "interrupted"
            with sess["history_lock"]:
                server._enqueue_prompt(sess, "second", None)
        return real_emit_error(sid, sess, *a, **kw)

    monkeypatch.setattr(server, "_emit_terminal_turn_error", emit_error)
    assert _submit("first")["result"]["status"] == "streaming"
    session["agent_error"] = "MCP init boom"
    session["agent_ready"].set()

    _wait_for(lambda: stopped and _idle(session) and not session.get("queued_prompt"),
              "the follow-up queued during failure settlement to drain")
    assert session["inflight_turn"]["user"] == "second", "the follow-up never reached its turn"


def test_stop_before_the_turn_worker_starts_drains_the_prompt_queued_after_it(stop_window, monkeypatch):
    """Past the gate, a Stop lands and a follow-up is queued, then the worker fails to start: the stopped turn is
    released unrun and the follow-up runs instead of waiting behind it."""
    agent, session, _emitted, pause = stop_window
    pause.release.set()
    real_start = server._start_session_work
    failed: list[bool] = []

    def start(target, **kw):
        if not failed and kw.get("name", "").startswith("prompt-turn-"):
            failed.append(True)
            assert _stop()["result"]["status"] == "interrupted"
            with session["history_lock"]:
                server._enqueue_prompt(session, "second", None)
            raise RuntimeError("can't start new thread")
        return real_start(target, **kw)

    monkeypatch.setattr(server, "_start_session_work", start)
    assert _submit("first")["result"]["status"] == "streaming"
    _wait_for(lambda: agent.runs and _idle(session) and not session.get("queued_prompt"), "the follow-up to run")
    assert [p for p, _ in agent.runs] == ["second"], agent.runs
