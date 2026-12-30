"""A finite turn (``chat -q`` / ``-z``) waits for its own ``notify_on_complete`` processes before it
ends and resumes with their completion, instead of ending blind or spin-polling."""

import json
from types import SimpleNamespace

import pytest

import terminal_backends.process_registry as pr
from agent.turn_finite_completions import finite_completion_note
from gateway.session_finite import finite_turn_scope
from tests.waiting import wait_until


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("terminal:\n  oneshot_completion_wait_seconds: 15\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    spawned = []
    yield SimpleNamespace(path=tmp_path, spawned=spawned)
    for session in spawned:
        pr.process_registry.kill_process(session.id)


def _spawn(home, command, owner, notify=True):
    session = pr.process_registry.spawn_local(command, cwd=str(home.path), task_id=owner, owner_task_id=owner)
    if notify:
        pr.process_registry.arm_completion_notice(session)  # what the terminal tool's spawn does
    home.spawned.append(session)
    return session


def _agent(*, calls_made=1, max_iterations=90):
    from agent.iteration_budget import IterationBudget

    statuses = []
    return SimpleNamespace(_emit_diagnostic_status=statuses.append, statuses=statuses,
                           run_budget_seconds=None, _run_budget_started_at=None,
                           _api_call_count=calls_made, max_iterations=max_iterations,
                           iteration_budget=IterationBudget(max_iterations), _budget_grace_call=False)


def _queued_for(session):
    return [e for e in list(pr.process_registry.completion_queue.queue) if e.get("session_id") == session.id]


def test_finite_turn_resumes_with_the_completion(home):
    session = _spawn(home, "sleep 1; echo FINITE_DONE", "owner-fin")
    agent = _agent()
    with finite_turn_scope(True):
        note = finite_completion_note(agent, "owner-fin")
        assert note and "FINITE_DONE" in note and session.id in note
        assert not _queued_for(session), "the completion is consumed here, not left for a later turn"
        assert finite_completion_note(agent, "owner-fin") is None, "nothing left owed: the turn may end"
    assert agent.statuses


def _never_wait(monkeypatch, why):
    def refuse(*_args, **_kwargs):
        raise AssertionError(why)
    monkeypatch.setattr(pr.process_registry, "wait_for_pending_completions", refuse)


def test_non_finite_turn_is_untouched(home, monkeypatch):
    _spawn(home, "sleep 30", "owner-live")
    _never_wait(monkeypatch, "an interactive turn never blocks on its background jobs")
    assert finite_completion_note(_agent(), "owner-live") is None


def test_silent_processes_and_other_owners_are_left_alone(home):
    _spawn(home, "sleep 30", "owner-quiet", notify=False)
    other = _spawn(home, "echo OTHER", "owner-other")
    wait_until(lambda: _queued_for(other), timeout=10, what="the other owner's completion queued")
    with finite_turn_scope(True):
        assert finite_completion_note(_agent(), "owner-quiet") is None
    assert _queued_for(other), "another owner's completion stays queued for it"


def test_a_process_that_outlives_the_wait_is_reported_once(home, monkeypatch):
    monkeypatch.setattr(pr.ProcessRegistry, "_oneshot_completion_wait_seconds", staticmethod(lambda: 1.0))
    session = _spawn(home, "sleep 30", "owner-slow")
    agent = _agent()
    with finite_turn_scope(True):
        note = finite_completion_note(agent, "owner-slow")
        assert note and session.id in note and 'action="wait"' in note
        waits = []
        real = pr.process_registry.wait_for_pending_completions
        monkeypatch.setattr(pr.process_registry, "wait_for_pending_completions",
                            lambda owner, timeout, **_kw: waits.append(timeout) or real(owner, timeout=timeout, **_kw))
        assert finite_completion_note(agent, "owner-slow") is None, "a second timeout ends the turn"
    assert waits == [0.0], "the allowance is one deadline per turn, not one per round"


def test_the_wait_runs_under_the_activity_heartbeat(home, monkeypatch):
    import agent.tool_executor as executor

    beats = []
    real = executor._run_with_activity_heartbeat
    monkeypatch.setattr(executor, "_run_with_activity_heartbeat",
                        lambda agent, name, fn: beats.append(name) or real(agent, name, fn))
    monkeypatch.setattr(executor, "_run_tool_activity_heartbeat", lambda *a, **k: None)
    _spawn(home, "sleep 0.2; echo BEAT", "owner-beat")
    with finite_turn_scope(True):
        assert "BEAT" in finite_completion_note(_agent(), "owner-beat")
    assert beats == ["background completion"]


def test_off_notifications_never_hold_a_finite_turn(home, monkeypatch):
    from tools.terminal_tool import terminal_tool

    (home.path / ".hermes" / "config.yaml").write_text(
        "display:\n  background_process_notifications: \"off\"\n", encoding="utf-8")
    _spawn(home, "sleep 30", "owner-off")
    _never_wait(monkeypatch, "off notifications never hold a finite turn")
    with finite_turn_scope(True):
        assert finite_completion_note(_agent(), "owner-off") is None
        result = json.loads(terminal_tool(command="sleep 30", background=True, notify_on_complete=True))
    home.spawned.append(pr.process_registry.get(result["session_id"]))
    assert "completion_delivery" not in result


def test_a_gateway_hosted_finite_turn_holds_its_watcher_until_the_turn_ends(home):
    """The stop gate takes the completion while the turn runs; the gateway watcher waits for the
    turn to end and then writes only a completion the turn did not take (never the same exit twice)."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from gateway.session_finite import held_for_finite_turn
    from tools.terminal_tool import terminal_tool

    tokens = set_session_vars(platform="local", chat_id="c1", session_key="agent:main:local:dm:c1")
    try:
        with finite_turn_scope(True):
            result = json.loads(terminal_tool(command="sleep 30", background=True, notify_on_complete=True))
            session = pr.process_registry.get(result["session_id"])
            home.spawned.append(session)
            assert held_for_finite_turn(session.id)
    finally:
        clear_session_vars(tokens)
    assert result["notify_on_complete"] is True and "completion_delivery" in result
    assert session.watcher_platform == "local", "the watcher still covers a completion after the run"
    assert not held_for_finite_turn(session.id), "released when the finite turn ends"


def test_an_answer_on_the_last_model_call_leaves_the_completion_for_the_session(home, monkeypatch):
    """With no model call left nothing would read the result: the gate neither waits nor takes
    it, so the gateway watcher still writes it into the session after the run."""
    session = _spawn(home, "echo LAST_CALL", "owner-last")
    wait_until(lambda: _queued_for(session), timeout=10, what="the completion queued")
    _never_wait(monkeypatch, "no model call can read it")
    with finite_turn_scope(True):
        assert finite_completion_note(_agent(calls_made=2, max_iterations=2), "owner-last") is None
    assert _queued_for(session) and not pr.process_registry.is_completion_consumed(session.id)
