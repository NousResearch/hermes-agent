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
import types

import pytest

from agent.interrupt_scope import InterruptScope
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


def test_stale_submit_publication_cannot_strand_or_release_a_successor(monkeypatch):
    """Candidate 3: after A publishes its worker, Stop + a successor B (admitted, published and
    started), then A reaches its publish->start gap. A must not start over B, overwrite B's handle,
    adopt B's claim or release B's running/claim on a start failure."""
    sid = "stale-publish-start"
    session = _stop_session(sid)
    _patch_submit_path(monkeypatch)
    published, allow_first_start = threading.Event(), threading.Event()
    b_entered, b_release = threading.Event(), threading.Event()
    threads: dict[str, threading.Thread] = {}
    claims: dict[str, object] = {}
    started = []

    real_publish = server._publish_submit_worker
    phase = {"first": True}

    def publish_gate(sess, run_thread, turn_token):
        owns = real_publish(sess, run_thread, turn_token)
        if owns and phase["first"]:
            phase["first"] = False
            threads["first"] = run_thread
            claims["first"] = turn_token
            published.set()
            assert allow_first_start.wait(10)
        elif owns:
            threads["second"] = run_thread
            claims["second"] = turn_token
        return owns

    def fake_wait(sess, rid, sid_, *, turn_token=None):
        return None

    def fake_run_prompt(rid, sid_, sess, text, **kwargs):
        started.append(text)
        if text == "second":
            b_entered.set()
            assert b_release.wait(10)

    monkeypatch.setattr(server, "_publish_submit_worker", publish_gate)
    monkeypatch.setattr(server, "_wait_agent_for_prompt", fake_wait)
    monkeypatch.setattr(server, "_run_prompt_submit", fake_run_prompt)
    try:
        replies: dict = {}
        submit_first = threading.Thread(
            target=lambda: replies.setdefault(
                "first", server._methods["prompt.submit"]("r1", {"session_id": sid, "text": "first"})),
            daemon=True)
        submit_first.start()
        assert published.wait(10)
        # Stop settles A (published, not started yet), then B claims and is started.
        assert server._methods["session.interrupt"](2, {"session_id": sid})["result"]["status"] == "interrupted"
        assert session["running"] is False
        replies["second"] = server._methods["prompt.submit"]("r2", {"session_id": sid, "text": "second"})
        assert replies["second"]["result"]["status"] == "streaming"
        assert b_entered.wait(10)
        assert session["_run_thread"] is threads["second"]
        assert session["_turn_claim"] is claims["second"]
        assert session["running"] is True

        allow_first_start.set()  # A now reaches _start_submit_turn_thread while B owns the session
        submit_first.join(10)
        assert replies["first"]["result"]["status"] == "streaming"
        assert threads["first"].ident is None, "stale A's worker was started after B took over"
        assert session["_run_thread"] is threads["second"]
        assert session["_turn_claim"] is claims["second"]
        assert session["running"] is True

        # Even a start failure on A's path must not clear B's running/claim.
        class _FailingThread:
            def start(self):
                raise RuntimeError("can't start new thread")

            def is_alive(self):
                return False

        server._start_submit_turn_thread("rA", sid, session, _FailingThread(), claims["first"],
                                         session.get("_run_thread"))
        assert session["_run_thread"] is threads["second"]
        assert session["_turn_claim"] is claims["second"]
        assert session["running"] is True
        assert started == ["second"]
    finally:
        b_release.set()
        allow_first_start.set()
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


def test_stale_stop_cleanup_cannot_clear_successor_that_reaches_the_runner(monkeypatch):
    """YANS311: A's Stop paused before its stale cleanup, B acquires, then A resumes.

    The cleanup must be conditioned on A's own token/claim so it cannot clear B's
    ``running``/``inflight_turn`` while leaving B's token behind; B's worker then reaches
    the prompt runner normally.
    """
    sid = "stale-stop-cleanup"
    token_a, claim_a = object(), InterruptScope()
    token_b, claim_b = object(), InterruptScope()
    inflight_a = {"assistant": "", "user": "first", "streaming": True, "started_at": 1.0, "updated_at": 1.0}
    inflight_b = {"assistant": "", "user": "second", "streaming": True, "started_at": 2.0, "updated_at": 2.0}
    session = _stop_session(
        sid, running=True, _turn_token=token_a, _turn_claim=claim_a, inflight_turn=inflight_a,
        _turn_cancel_requested=False, agent=types.SimpleNamespace())
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *a: False)
    monkeypatch.setattr(server, "_clear_pending", lambda *a: None)
    stop_entered, stop_release = threading.Event(), threading.Event()

    def blocking_hook(name, **_kwargs):
        if name == "agent_loop_stopped":
            stop_entered.set()
            assert stop_release.wait(10)

    from hermes_cli import plugins
    monkeypatch.setattr(plugins, "invoke_hook", blocking_hook)
    stop_thread = threading.Thread(
        target=lambda: server._interrupt_session_turn(sid, session), daemon=True)
    try:
        stop_thread.start()
        assert stop_entered.wait(10)  # A's Stop is latched and about to run its cleanup
        # Turn B acquires the session while A's Stop cleanup is paused.
        with session["history_lock"]:
            session.update(
                running=True, _turn_token=token_b, _turn_claim=claim_b,
                inflight_turn=inflight_b, _turn_cancel_requested=False,
            )
        stop_release.set()
        stop_thread.join(10)
        assert not stop_thread.is_alive()

        # A's stale cleanup left B's ownership and state intact.
        assert session["running"] is True
        assert session["_turn_token"] is token_b
        assert session["_turn_claim"] is claim_b
        assert session["inflight_turn"] is inflight_b

        # B's worker passes the post-build gate and reaches the prompt runner.
        runners = []
        monkeypatch.setattr(server, "_wait_agent_for_prompt", lambda *a, **k: None)
        monkeypatch.setattr(server, "_run_prompt_submit",
                            lambda rid, sid_, sess, text, **kwargs: runners.append(text))
        server._run_after_agent_ready("r-b", sid, session, "second", None, None, None, turn_token=token_b)
        assert runners == ["second"]
        assert session["running"] is True and session["inflight_turn"] is inflight_b
    finally:
        stop_release.set()
        server._sessions.pop(sid, None)


def _error_path_session(token, claim, inflight, **extra):
    session = {
        "history_lock": threading.Lock(), "running": True, "history": [], "session_key": "s",
        "agent": types.SimpleNamespace(), "agent_error": None, "cols": 80,
        "_turn_token": token, "_turn_claim": claim, "inflight_turn": inflight,
        "_turn_cancel_requested": False, "last_active": 0.0,
    }
    session.update(extra)
    return session


@pytest.mark.parametrize("path", ["build-failure", "timeout"])
def test_worker_error_path_does_not_overwrite_successor_claiming_before_terminal_write(monkeypatch, path):
    """YANS311: the build-failure and timeout terminal paths validate ownership and mutate
    running/in-flight in one critical section.

    A successor claims in the gap between the wait returning and the terminal write: the old
    code passed the separate token check and then overwrote B's running/in-flight. Here the
    terminator validates the token again inside its locked transition and writes nothing.
    """
    token_a, token_b = object(), object()
    claim_a, claim_b = InterruptScope(), InterruptScope()
    inflight_a = {"assistant": "", "user": "first", "streaming": True, "started_at": 1.0, "updated_at": 1.0}
    inflight_b = {"assistant": "", "user": "second", "streaming": True, "started_at": 2.0, "updated_at": 2.0}
    ready = threading.Event()

    if path == "build-failure":
        session = _error_path_session(
            token_a, claim_a, inflight_a, agent_ready=ready, agent_error="agent build died")
        session["_agent_build_thread"] = types.SimpleNamespace(is_alive=lambda: False)
    else:
        session = _error_path_session(token_a, claim_a, inflight_a, agent_ready=ready)
        monkeypatch.setattr(server, "_agent_build_wait_cap", lambda: 0.01)
    monkeypatch.setattr(server, "_AGENT_BUILD_WAIT_SLICE", 0.01)

    emitted = []
    real_terminal = server._emit_terminal_turn_error

    def claim_b_then_terminal(*args, **kwargs):
        # B claims after the pre-check and before the terminal state transition.
        with session["history_lock"]:
            session.update(
                running=True, _turn_token=token_b, _turn_claim=claim_b,
                inflight_turn=inflight_b, _turn_cancel_requested=False,
            )
        return real_terminal(*args, **kwargs)

    monkeypatch.setattr(server, "_emit", lambda *a, **k: emitted.append(a))
    monkeypatch.setattr(server, "_emit_terminal_turn_error", claim_b_then_terminal)
    try:
        server._run_after_agent_ready("r", "s", session, "first", None, None, None, turn_token=token_a)
        assert emitted == []
        assert session["running"] is True
        assert session["_turn_token"] is token_b
        assert session["_turn_claim"] is claim_b
        assert session["inflight_turn"] is inflight_b
        assert "error" not in session["inflight_turn"]
    finally:
        ready.set()
