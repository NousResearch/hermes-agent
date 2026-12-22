"""Stop before worker publication (#173533 review): a Stop between turn admission and the
worker's publication must win.

``prompt.submit`` admits a turn under ``history_lock`` (running=True, in-flight turn) and only
later publishes ``session["_run_thread"]``. ``session.interrupt`` decides live-vs-stuck by
``_run_thread.is_alive()``, so a Stop in that gap saw no live thread and cleared the turn — and
the submit then published its worker anyway, answered ``streaming``, and a second submit was
admitted into the same agent-build wait (the first worker's late cleanup then wrote over the
successor's state).

Each admitted turn now carries an ownership token (``session["_turn_token"]``) that a successor
claim replaces. The publication boundary, the agent-build wait and the worker's cleanup paths
all check it.
"""

from __future__ import annotations

import threading
import time

import pytest

from hermes_cli import backend_retirement
from tui_gateway import server


@pytest.fixture(autouse=True)
def _fresh_retirement(monkeypatch):
    monkeypatch.setattr(backend_retirement, "retirement", backend_retirement.RetirementFence())


def _stop_session(sid: str, **extra) -> dict:
    session = {
        "history_lock": threading.Lock(), "running": False, "history": [], "session_key": sid,
        "agent": None, "agent_ready": threading.Event(), "agent_error": None, "attached_images": [],
        "cols": 80,
        **extra,
    }
    server._sessions[sid] = session
    return session


def _patch_submit_path(monkeypatch, persist=None):
    monkeypatch.setattr(server, "_ensure_active_session_slot", lambda *a: None)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *a: False)
    monkeypatch.setattr(server, "_persist_session_row_for_submit",
                        persist or (lambda *a: None))
    monkeypatch.setattr(server, "_restart_completed_failed_agent_build", lambda *a: True)
    monkeypatch.setattr(server, "_start_agent_build", lambda *a: None)


def test_stop_between_admission_and_publication_wins(monkeypatch):
    sid = "stop-before-publish"
    session = _stop_session(sid)
    entered, release = threading.Event(), threading.Event()
    started: list[str] = []

    def persist(rid, sess, text, display_kind, display_metadata):
        if text == "first":
            entered.set()  # the turn is admitted (running=True), the worker is not published yet
            assert release.wait(10)

    _patch_submit_path(monkeypatch, persist)
    monkeypatch.setattr(server, "_run_after_agent_ready", lambda *a, **k: started.append("worker"))
    try:
        reply = {}
        submit_first = threading.Thread(
            target=lambda: reply.setdefault(
                "first", server._methods["prompt.submit"]("r1", {"session_id": sid, "text": "first"})),
            daemon=True)
        submit_first.start()
        assert entered.wait(10)
        assert session["running"] is True

        # Stop lands while the submit owns the admission but has no live worker handle yet.
        interrupt = server._methods["session.interrupt"](2, {"session_id": sid})
        assert interrupt["result"]["status"] == "interrupted"
        assert session["running"] is False

        release.set()
        submit_first.join(10)

        # The stopped submit must not revive the turn, publish a worker or answer streaming.
        assert reply["first"]["result"] == {"status": "cancelled"}
        assert session["running"] is False
        assert session.get("_run_thread") is None
        assert session.get("inflight_turn") is None
        assert started == []

        # A successor is admitted cleanly and is the only worker.
        second = server._methods["prompt.submit"]("r2", {"session_id": sid, "text": "second"})
        assert second["result"]["status"] == "streaming"
        for _ in range(200):
            if started:
                break
            time.sleep(0.01)
        assert started == ["worker"]
    finally:
        server._sessions.pop(sid, None)


def test_publication_is_the_point_of_no_return(monkeypatch):
    """Contract pin (YANS311, #173533): once ``_publish_submit_worker`` returns True the handle is
    published under ``history_lock`` and that turn is past its point of no return. A legacy-lane
    Stop that then observes the handle's thread as not-yet-alive (published, ``start()`` not called
    yet) releases the admission, but the published worker keeps its own ``turn_token``: it must
    exit at the cancel/ownership gate after the build wait — never reaching the prompt runner,
    never writing over the successor. The successor is admitted cleanly and is the only runner."""
    sid = "stop-after-publication"
    session = _stop_session(sid)
    _patch_submit_path(monkeypatch)
    published, allow_start, wait_entered, wait_release = (
        threading.Event(), threading.Event(), threading.Event(), threading.Event())
    runners: list[str] = []
    wait_calls: list[str] = []

    def fake_wait_agent_for_prompt(sess, rid, sid_, *, turn_token=None):
        wait_calls.append(sid_)
        if len(wait_calls) == 1:  # first submit's worker: hold it inside the agent-build wait
            wait_entered.set()
            assert wait_release.wait(10)
        return None

    real_publish = server._publish_submit_worker
    phase = {"first": True}
    worker_thread: dict[str, threading.Thread] = {}

    def publish_then_stop(sess, run_thread, turn_token):
        owns = real_publish(sess, run_thread, turn_token)
        if owns and phase["first"]:
            phase["first"] = False
            worker_thread["first"] = run_thread
            published.set()  # handle published, run_thread.start() not called yet
            assert allow_start.wait(10)
        return owns

    def fake_run_prompt(rid, sid_, sess, text, **kwargs):
        runners.append(text)

    monkeypatch.setattr(server, "_wait_agent_for_prompt", fake_wait_agent_for_prompt)
    monkeypatch.setattr(server, "_publish_submit_worker", publish_then_stop)
    monkeypatch.setattr(server, "_run_prompt_submit", fake_run_prompt)
    try:
        reply = {}
        submit_first = threading.Thread(
            target=lambda: reply.setdefault(
                "first", server._methods["prompt.submit"]("r1", {"session_id": sid, "text": "first"})),
            daemon=True)
        submit_first.start()
        assert published.wait(10)

        # Legacy-lane Stop observes session["_run_thread"] as not alive and releases the admission.
        interrupt = server._methods["session.interrupt"](2, {"session_id": sid})
        assert interrupt["result"]["status"] == "interrupted"
        assert session["running"] is False
        allow_start.set()  # the submit now calls run_thread.start() on the published handle

        submit_first.join(10)
        # The published turn already answered streaming — publication is the point of no return.
        assert reply["first"]["result"]["status"] == "streaming"
        assert wait_entered.wait(10)  # its worker did enter the build wait
        wait_release.set()  # ...and then exits at the cancel/ownership gate
        worker_thread["first"].join(10)  # stale worker fully unwound before the successor runs
        assert not worker_thread["first"].is_alive()

        # The successor is admitted while the stale worker unwinds.
        second = server._methods["prompt.submit"]("r2", {"session_id": sid, "text": "second"})
        assert second["result"]["status"] == "streaming"
        for _ in range(200):
            if runners:
                break
            time.sleep(0.01)
        assert runners == ["second"]  # B alone reached the prompt runner
        assert session["running"] is True
        assert session["inflight_turn"]["user"] == "second"
    finally:
        wait_release.set()
        allow_start.set()
        server._sessions.pop(sid, None)


def test_superseded_worker_never_writes_over_the_successor(monkeypatch):
    successor_turn = {"assistant": "", "user": "second", "streaming": True, "started_at": 1.0, "updated_at": 1.0}
    session = {
        "history_lock": threading.Lock(), "running": True, "history": [], "session_key": "s",
        "_turn_token": object(), "_turn_cancel_requested": False, "inflight_turn": successor_turn,
    }
    old_token = object()  # a token that is no longer the session's
    emitted, prompts = [], []
    monkeypatch.setattr(server, "_emit", lambda *a, **k: emitted.append(a))
    monkeypatch.setattr(server, "_run_prompt_submit", lambda *a, **k: prompts.append(a))
    monkeypatch.setattr(server, "_wait_agent_for_prompt", lambda *a, **k: None)

    server._run_after_agent_ready("r", "s", session, "first", None, None, None, turn_token=old_token)

    assert prompts == [] and emitted == []
    assert session["running"] is True
    assert session["inflight_turn"] is successor_turn


def test_superseded_worker_timeout_does_not_fail_the_successor(monkeypatch):
    successor_turn = {"assistant": "", "user": "second", "streaming": True, "started_at": 1.0, "updated_at": 1.0}
    session = {
        "history_lock": threading.Lock(), "running": True, "history": [], "session_key": "s",
        "_turn_token": object(), "_turn_cancel_requested": False, "inflight_turn": successor_turn,
    }
    emitted = []
    monkeypatch.setattr(server, "_emit", lambda *a, **k: emitted.append(a))
    monkeypatch.setattr(server, "_wait_agent_for_prompt",
                        lambda *a, **k: {"error": {"message": "agent initialization timed out after 600s"}})
    monkeypatch.setattr(server, "_emit_terminal_turn_error",
                        lambda *a, **k: emitted.append(("terminal-error", a)))

    server._run_after_agent_ready("r", "s", session, "first", None, None, None, turn_token=object())

    assert emitted == []
    assert session["running"] is True
    assert session["inflight_turn"] is successor_turn


def test_wait_agent_for_prompt_honors_supersession(monkeypatch):
    ready = threading.Event()  # the build never finishes
    session = {"history_lock": threading.Lock(), "running": True, "agent_ready": ready,
               "_turn_token": object(), "_turn_cancel_requested": False}
    monkeypatch.setattr(server, "_AGENT_BUILD_WAIT_SLICE", 0.01)

    start = time.monotonic()
    err = server._wait_agent_for_prompt(session, "r", "s", turn_token=object())

    assert err is None  # the caller's cancel path owns the messaging
    assert time.monotonic() - start < 5.0


def test_stop_and_successor_claim_before_token_use_never_adopts_successor_token(monkeypatch):
    """The submit's ownership token must come from its own claim, not a later read of
    session["_turn_token"]: if a Stop + successor claim land between the claim and the
    publication check, a re-read hands the first submit the successor's token and both submit
    workers start."""
    sid = "stop-successor-claim"
    session = _stop_session(sid)
    started: list[str] = []
    successor_token: list[object] = []
    original_lock_in = server._lock_in_submit_turn

    def racing_lock_in(rid, sid_, sess, text, params, has_truncation, requested_rebind_ids,
                       hosted_task, display_kind):
        result = original_lock_in(rid, sid_, sess, text, params, has_truncation, requested_rebind_ids,
                                  hosted_task, display_kind)
        if text == "first":
            # Stop clears the admission, then a successor submit claims the same session before
            # this submit has used its token (the exact gap the old re-read lost).
            sess["running"] = False
            sess.pop("_run_thread", None)
            sess.pop("inflight_turn", None)
            original_lock_in(rid, sid_, sess, "second", {}, False, None, None, display_kind)
            successor_token.append(sess.get("_turn_token"))
        return result

    _patch_submit_path(monkeypatch)
    monkeypatch.setattr(server, "_lock_in_submit_turn", racing_lock_in)
    monkeypatch.setattr(server, "_run_after_agent_ready", lambda *a, **k: started.append("worker"))
    try:
        reply = server._methods["prompt.submit"]("r1", {"session_id": sid, "text": "first"})
        # The stopped submit must not publish a worker or answer streaming...
        assert reply["result"] == {"status": "cancelled"}
        assert started == []
        assert session.get("_run_thread") is None
        # ...and the successor's admission is left untouched.
        assert session["running"] is True
        assert session["_turn_token"] is successor_token[0]
        assert session["inflight_turn"]["user"] == "second"
    finally:
        server._sessions.pop(sid, None)
