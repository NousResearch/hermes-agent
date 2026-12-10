"""A finite turn (``chat -q`` / ``-z``) waits for its own ``notify_on_complete`` processes before it
ends and resumes with their completion, instead of ending blind or spin-polling."""

import json
import time
from types import SimpleNamespace

import pytest

import terminal_backends.process_registry as pr
from agent.turn_finite_completions import finite_completion_note
from gateway.session_finite import finite_turn_scope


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
    session.notify_on_complete = notify
    home.spawned.append(session)
    return session


def _agent():
    statuses = []
    return SimpleNamespace(_emit_diagnostic_status=statuses.append, statuses=statuses,
                           run_budget_seconds=None, _run_budget_started_at=None)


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


def test_non_finite_turn_is_untouched(home):
    _spawn(home, "sleep 30", "owner-live")
    start = time.monotonic()
    assert finite_completion_note(_agent(), "owner-live") is None
    assert time.monotonic() - start < 2, "an interactive turn never blocks on its background jobs"


def test_silent_processes_and_other_owners_are_left_alone(home):
    _spawn(home, "sleep 30", "owner-quiet", notify=False)
    other = _spawn(home, "echo OTHER", "owner-other")
    deadline = time.monotonic() + 10
    while not _queued_for(other) and time.monotonic() < deadline:
        time.sleep(0.05)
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
        start = time.monotonic()
        assert finite_completion_note(agent, "owner-slow") is None, "a second timeout ends the turn"
    assert time.monotonic() - start < 0.5, "the allowance is one deadline per turn, not one per round"


def test_the_wait_runs_under_the_activity_heartbeat(home, monkeypatch):
    import agent.tool_executor as executor

    beats = []
    real = executor._run_with_activity_heartbeat
    monkeypatch.setattr(executor, "_run_with_activity_heartbeat",
                        lambda agent, name, fn: beats.append(name) or real(agent, name, fn))
    monkeypatch.setattr(executor, "_run_tool_activity_heartbeat", lambda *a, **k: None)
    _spawn(home, "echo BEAT", "owner-beat")
    with finite_turn_scope(True):
        assert "BEAT" in finite_completion_note(_agent(), "owner-beat")
    assert beats == ["background completion"]


def test_off_notifications_never_hold_a_finite_turn(home):
    from tools.terminal_tool import terminal_tool

    (home.path / ".hermes" / "config.yaml").write_text(
        "display:\n  background_process_notifications: \"off\"\n", encoding="utf-8")
    _spawn(home, "sleep 30", "owner-off")
    start = time.monotonic()
    with finite_turn_scope(True):
        assert finite_completion_note(_agent(), "owner-off") is None
        result = json.loads(terminal_tool(command="sleep 30", background=True, notify_on_complete=True))
    home.spawned.append(pr.process_registry.get(result["session_id"]))
    assert time.monotonic() - start < 2
    assert "completion_delivery" not in result


def test_a_gateway_hosted_finite_turn_arms_no_watcher(home):
    """The stop gate is the only consumer: a gateway watcher on the same process would deliver the
    exit a second time, as a follow-up turn."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from tools.terminal_tool import terminal_tool

    tokens = set_session_vars(platform="local", chat_id="c1", session_key="agent:main:local:dm:c1")
    try:
        with finite_turn_scope(True):
            result = json.loads(terminal_tool(command="sleep 30", background=True, notify_on_complete=True))
    finally:
        clear_session_vars(tokens)
    session = pr.process_registry.get(result["session_id"])
    home.spawned.append(session)
    assert result["notify_on_complete"] is True and "completion_delivery" in result
    assert not session.watcher_platform and not session.watcher_interval


def test_terminal_background_spawn_in_a_finite_turn_promises_delivery_not_polling(home):
    from tools.terminal_tool import terminal_tool

    with finite_turn_scope(True):
        result = json.loads(terminal_tool(command="sleep 30", background=True, notify_on_complete=True))
    home.spawned.append(pr.process_registry.get(result["session_id"]))
    assert result["notify_on_complete"] is True
    assert "Do NOT poll" in result["completion_delivery"]
    assert "poll it with" not in json.dumps(result)


def test_promoted_foreground_notes_point_at_wait_not_poll():
    from tools.terminal_tool import _with_promoted_note

    for notify in (True, False):
        data = json.loads(_with_promoted_note(json.dumps({"session_id": "p", "notify_on_complete": notify}), 900))
        note = data["promoted_from_foreground"]
        assert 'action=\\"wait\\"' in json.dumps(note) and 'action=\\"poll\\", session_id=...) until' not in note


def test_repeated_poll_in_a_finite_turn_turns_on_delivery(home):
    from tools import process_manage_tool

    session = _spawn(home, "sleep 30", "owner-poll", notify=False)
    with finite_turn_scope(True):
        results = [json.loads(process_manage_tool._handle_process({"action": "poll", "session_id": session.id}))
                   for _ in range(2)]
    assert session.notify_on_complete is True
    assert "Do NOT call process_manage wait or poll" in results[-1]["note"]


def test_repeated_poll_where_no_completion_can_arrive_points_at_wait(home):
    from gateway.session_context import clear_session_vars, set_session_vars
    from tools import process_manage_tool

    session = _spawn(home, "sleep 30", "owner-api", notify=False)
    tokens = set_session_vars(platform="api_server", chat_id="s1", session_key="", async_delivery=False)
    try:
        results = [json.loads(process_manage_tool._handle_process({"action": "poll", "session_id": session.id}))
                   for _ in range(2)]
    finally:
        clear_session_vars(tokens)
    assert session.notify_on_complete is False
    assert "note" not in results[0]
    assert 'action="wait"' in results[1]["note"] and session.id in results[1]["note"]
