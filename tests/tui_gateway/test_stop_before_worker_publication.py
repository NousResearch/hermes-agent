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
