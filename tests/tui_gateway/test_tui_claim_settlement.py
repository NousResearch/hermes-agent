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
from tui_gateway.turn_marker import record_turn_start
from tests.tui_gateway.test_compute_host_turn_protocol import _session as _host_session
from tests.tui_gateway.test_compute_host_turn_protocol import _wait
from tests.tui_gateway.test_compute_host_turn_protocol import turn_env as turn_env_fixture
from tests.tui_gateway.test_tui_claim_bound_stop import _WAIT_S, _idle, _stop, _wait_for
from tests.tui_gateway.test_tui_claim_bound_stop import stop_window as stop_window_fixture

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


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_isolated_stop_during_startup_cancels_that_turn_and_a_queued_prompt_runs(turn_env, monkeypatch, warm):
    """Turn isolation: a Stop while the child builds its first agent (cold) or installs the borrowed lease
    (warm) cancels the starting turn, and the prompt the parent queued after that Stop (carrying the
    parent's bumped queue generation) still runs."""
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
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "stopped", "prompt": "stopped"})
        assert entered.wait(_WAIT_S)
        host.handle_frame({"type": "interrupt", "sid": sid, "request_id": "stop"})
        ack = _wait(out, lambda f: f["type"] == "interrupt.ack")
        release.set()
        stopped = _wait(out, lambda f: f["type"] == "turn.end" and f["request_id"] == "stopped")
        host.handle_frame({"type": "turn.start", "sid": sid, "request_id": "queued", "prompt": "queued",
                           "queued_prompt_generation": 1})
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
