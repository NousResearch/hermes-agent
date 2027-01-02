"""A Stop answered for a TUI turn claim stops that claim's turn, and only that claim's.

Replays the admission window between the claim and ``_admit_prompt_turn``: the turn thread
pauses inside ``_ensure_session_db_row`` (unlocked state.db I/O before the gate), the real
``session.interrupt`` RPC answers, then the thread resumes.  The gate must not erase that Stop
(it used to ``clear_interrupt()`` unconditionally), Stop must not free a claim its claimant still
holds, and a prompt queued after the Stop must still run on a clean agent.
"""

import contextlib
import threading
import time

import pytest

from agent import memory_provider
from agent import notification_presentation as presentation
from tui_gateway import server
from tui_gateway.stream_segments import SESSION_KEY
from tests.tui_gateway import test_tui_gateway_server as _base

_WAIT_S = 10.0


class _Agent:
    session_id = "session-key"
    model = "m"
    provider = "p"

    def __init__(self):
        self._interrupt_requested = False
        self.runs: list[tuple[str, bool]] = []
        self.ran = threading.Event()

    def hard_interrupt(self, message=None, *, tool_reason=None):
        self._interrupt_requested = True

    def interrupt(self, message=None):
        self._interrupt_requested = True

    def clear_interrupt(self, **_kwargs):
        self._interrupt_requested = False
        return True

    def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
        interrupted = self._interrupt_requested
        self.runs.append((prompt if isinstance(prompt, str) else str(prompt), interrupted))
        self.ran.set()
        return {"final_response": "ok", "messages": [], "api_calls": 1, "completed": True,
                "interrupted": interrupted}


class _DbRowPause:
    """Pause the turn thread's first ``_ensure_session_db_row`` (the pre-gate window) until released.
    prompt.submit's own persist call runs on the RPC (test) thread before the turn thread starts."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def __call__(self, _session):
        if threading.current_thread() is threading.main_thread():
            return True
        self.calls += 1
        if self.calls == 1:
            self.entered.set()
            assert self.release.wait(_WAIT_S), "test never released the paused admission"
        return True


def _wait_for(predicate, what: str) -> None:
    from tests.waiting import wait_until
    wait_until(predicate, timeout=_WAIT_S, what=what)


def _idle(session) -> bool:
    thread = session.get("_run_thread")
    return not session.get("running") and (thread is None or not thread.is_alive())


@pytest.fixture
def stop_window(monkeypatch):
    agent = _Agent()
    session = _base._session(agent=agent, agent_ready=threading.Event())
    session["agent_ready"].set()
    server._sessions["sid"] = session
    emitted: list[tuple[str, dict]] = []
    pause = _DbRowPause()
    monkeypatch.setattr(server, "_emit", lambda event, _sid, payload=None: emitted.append((event, payload or {})))
    monkeypatch.setattr(server, "make_stream_renderer", lambda _cols: None)
    monkeypatch.setattr(server, "render_message", lambda _raw, _cols: None)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_ensure_session_db_row", pause)
    try:
        yield agent, session, emitted, pause
    finally:
        pause.release.set()
        with contextlib.suppress(AssertionError):
            _wait_for(lambda: _idle(session), "session to settle")
        server._sessions.pop("sid", None)


def _stop() -> dict:
    return server.handle_request({"id": "stop", "method": "session.interrupt", "params": {"session_id": "sid"}})


def test_stop_during_submit_admission_holds_and_queued_prompt_runs_clean(stop_window):
    """TUI Gap 1: a Stop answered while prompt.submit's turn sits in ``_ensure_session_db_row`` never lets
    that turn run, and a prompt queued after the Stop still runs, on an agent without the Stop's interrupt."""
    agent, session, emitted, pause = stop_window
    resp = server.handle_request(
        {"id": "1", "method": "prompt.submit", "params": {"session_id": "sid", "text": "first"}})
    assert resp["result"]["status"] == "streaming"
    assert pause.entered.wait(_WAIT_S)

    assert _stop()["result"]["status"] == "interrupted"
    assert session["running"] is True, "Stop freed a claim its prompt.submit thread still holds"
    # Queued after the Stop was answered (the busy queue path), drained by _drain_queued_prompt,
    # which never resets _turn_cancel_requested.
    with session["history_lock"]:
        server._enqueue_prompt(session, "second", None)
    pause.release.set()

    _wait_for(lambda: any(p == "second" for p, _ in agent.runs), "the queued prompt to run")
    _wait_for(lambda: _idle(session), "the queued turn to finish")
    assert ("first", False) not in agent.runs, "the acknowledged Stop was erased: 'first' ran uninterrupted"
    assert [p for p, _ in agent.runs] == ["second"], agent.runs
    assert agent.runs == [("second", False)], "the queued prompt started already interrupted"
    assert any(event == "error" and "Turn cancelled" in str(payload.get("message"))
               for event, payload in emitted), emitted


def test_stop_during_synthesized_admission_never_releases_the_held_claim(stop_window):
    """A synthesized turn (notification wake) registers no ``_run_thread`` before its worker starts. A Stop in
    its pre-gate window must neither free its claim (Sid OneBusyOwner) nor let its body run."""
    agent, session, _emitted, pause = stop_window
    assert server._notif_claim_turn(session)
    result: dict = {}
    claimant = threading.Thread(
        target=lambda: result.setdefault(
            "accepted", server._notif_submit("r-wake", "sid", session, "wake", "test wake")),
        daemon=True)
    claimant.start()
    assert pause.entered.wait(_WAIT_S)

    assert _stop()["result"]["status"] == "interrupted"
    assert session["running"] is True, "Stop force-released a claim its claimant still holds"
    pause.release.set()
    claimant.join(_WAIT_S)
    assert not claimant.is_alive()
    _wait_for(lambda: _idle(session), "the session to settle")
    assert result["accepted"] is False
    assert agent.runs == [], f"a turn ran after its Stop was answered: {agent.runs}"
    assert session["running"] is False


def test_turn_without_stop_still_clears_a_stale_interrupt(stop_window):
    """Positive control: with no Stop for this claim, the gate still drops an earlier turn's leftover
    interrupt, so the body starts clean."""
    agent, session, _emitted, pause = stop_window
    agent._interrupt_requested = True  # left over from an earlier turn
    pause.release.set()
    resp = server.handle_request(
        {"id": "1", "method": "prompt.submit", "params": {"session_id": "sid", "text": "fresh"}})
    assert resp["result"]["status"] == "streaming"
    _wait_for(lambda: agent.ran.is_set(), "the turn to run")
    _wait_for(lambda: _idle(session), "the turn to finish")
    assert agent.runs == [("fresh", False)]


class _UnstartableThread(threading.Thread):
    def start(self):
        raise RuntimeError("can't start new thread")


def _assert_released(session) -> None:
    assert session["running"] is False
    assert session.get("_turn_claim") is None
    assert session.get(SESSION_KEY) is None


def test_turn_worker_start_failure_releases_the_claim_and_restores_run_thread(stop_window, monkeypatch):
    _agent, session, _emitted, pause = stop_window
    pause.release.set()
    previous = threading.Thread(target=lambda: None)
    previous.start()
    previous.join()
    session["_run_thread"] = previous
    monkeypatch.setattr(memory_provider, "spawn_context_thread",
                        lambda target, name=None: _UnstartableThread(target=target, name=name, daemon=True))
    assert server._notif_claim_turn(session)
    with pytest.raises(RuntimeError, match="can't start"):
        server._notif_submit("r-wake", "sid", session, "wake", "test wake")
    _assert_released(session)
    assert session["_run_thread"] is previous


def test_prompt_submit_thread_start_failure_releases_the_claim(stop_window, monkeypatch):
    agent, session, _emitted, pause = stop_window
    pause.release.set()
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

    server.threading = _Threading()
    try:
        with contextlib.suppress(RuntimeError):
            server.handle_request(
                {"id": "1", "method": "prompt.submit", "params": {"session_id": "sid", "text": "never"}})
    finally:
        server.threading = threading
    _assert_released(session)
    assert session.get("_run_thread") is None
    assert agent.runs == []


def test_turn_worker_setup_failure_releases_the_claim(stop_window, monkeypatch):
    agent, session, _emitted, pause = stop_window
    pause.release.set()

    def broken_turn(*_args, **_kwargs):
        raise RuntimeError("notification setup failed")

    monkeypatch.setattr(presentation, "notification_turn", broken_turn)
    monkeypatch.setattr(threading, "excepthook", lambda _args: None)
    assert server._notif_claim_turn(session)
    assert server._notif_submit("r-wake", "sid", session, "wake", "test wake") is True
    _wait_for(lambda: not session["running"], "failed worker setup to release the session")
    _assert_released(session)
    assert agent.runs == []


@pytest.mark.parametrize("stop_during_rebuild", [False, True])
def test_stop_interrupts_replacement_agent_rebuilt_during_turn_setup(stop_window, monkeypatch, stop_during_rebuild):
    """When _prepare_turn_input replaces session['agent'] (Execution toggle / bot capabilities), Stop must
    interrupt the replacement whether Stop lands during the rebuild or while the replacement is running."""
    old_agent, session, _emitted, pause = stop_window
    pause.release.set()

    entered = threading.Event()
    release_run = threading.Event()

    class _ReplacementAgent(type(old_agent)):
        def run_conversation(self, user_message, **_kwargs):
            entered.set()
            if not stop_during_rebuild:
                release_run.wait(_WAIT_S)
            return super().run_conversation(user_message, **_kwargs)

    replacement = _ReplacementAgent()
    real_prepare = server._prepare_turn_input

    def _prepare_and_swap(sid, sess, st, *args, **kwargs):
        prepared = real_prepare(sid, sess, st, *args, **kwargs)
        sess["agent"] = replacement
        st.agent = replacement
        if stop_during_rebuild:
            assert _stop()["result"]["status"] == "interrupted"
        return prepared

    monkeypatch.setattr(server, "_prepare_turn_input", _prepare_and_swap)
    res = server.handle_request({"id": "1", "method": "prompt.submit", "params": {"session_id": "sid", "text": "swap"}})
    assert res["result"]["status"] == "streaming"
    _wait_for(lambda: entered.is_set(), "replacement agent to start running")
    if not stop_during_rebuild:
        assert _stop()["result"]["status"] == "interrupted"
        release_run.set()
    _wait_for(lambda: _idle(session), "rebuilt turn to settle")
    assert old_agent.runs == []
    assert replacement.runs == [("swap", True)]


