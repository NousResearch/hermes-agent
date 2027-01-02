"""Repeated process_manage wait/poll on a silent running process promotes it to notify_on_complete."""

import json
import sys

import pytest

from agent.delegation_context import delegated_child_context
from tools import process_manage_tool
import terminal_backends.process_registry as pr


@pytest.fixture
def sleeper(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    # A login profile can print a banner before sleep, resetting the silence counter.
    monkeypatch.setattr(pr.process_registry, "_scope_argv",
                        lambda *a, **kw: [sys.executable, "-c", "import time; time.sleep(30)"])
    session = pr.process_registry.spawn_local("sleep 30", cwd=str(tmp_path), task_id="t-autonotify")
    session.notify_on_complete = False
    yield home, session
    pr.process_registry.kill_process(session.id)


def _wait(sid):
    return json.loads(process_manage_tool._handle_process({"action": "wait", "session_id": sid, "timeout": 1}))


def test_second_unchanged_wait_enables_notify_and_tells_model_to_stop(sleeper):
    _home, session = sleeper
    first = _wait(session.id)
    assert first["status"] == "timeout" and not session.notify_on_complete
    second = _wait(session.id)
    assert second["status"] == "timeout" and second["process_running"] is True
    assert session.notify_on_complete is True
    assert "Do NOT call process_manage wait or poll" in second["timeout_note"]


def test_child_cannot_rely_on_exit_delivery_even_with_notify_set(sleeper, monkeypatch):
    _home, session = sleeper
    monkeypatch.setenv("TERMINAL_TIMEOUT", "1")
    session.notify_on_complete = True
    with delegated_child_context():
        for _ in range(2):
            result = json.loads(process_manage_tool._handle_process(
                {"action": "wait", "session_id": session.id, "timeout": 30}))
            note = result["timeout_note"]
            assert "clamped" in note and "still running" in note
            assert "you will be notified" not in note.lower() and "wait again" in note
    assert session.notify_on_complete


def test_first_wait_can_promise_an_owned_notification(sleeper):
    _home, session = sleeper
    session.notify_on_complete = True
    note = _wait(session.id)["timeout_note"]
    assert "you will be notified" in note.lower() and "wait again" not in note
    assert session.notify_on_complete


def test_probe_failure_does_not_promise_a_notification(monkeypatch):
    """An unprovable capability read must not tell the model a completion will arrive."""
    from tools import process_registry_wait_policy as policy

    monkeypatch.setattr(
        "gateway.session_context.async_delivery_supported",
        lambda: (_ for _ in ()).throw(RuntimeError("broken binding")))
    assert policy._can_deliver_completion() is False


def test_opt_out_keeps_plain_polling(sleeper, tmp_path, monkeypatch):
    """The opt-out is read from the EFFECTIVE config, so an admin-managed value counts too."""
    _home, session = sleeper
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("terminal:\n  process_wait_auto_notify: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    for _ in range(3):
        result = _wait(session.id)
        assert result["status"] == "timeout"
        assert "Poll again later" in result["timeout_note"] and "notify_on_complete" not in result
    assert session.notify_on_complete is False


def test_caller_that_does_not_own_the_completion_keeps_plain_polling(tmp_path, monkeypatch):
    """A caller acting through the owning task but bound to session B must not be told to stop:
    the completion is routed to session A. (Session B alone cannot reach A's process at all, #108413.)"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    session = pr.process_registry.spawn_local("sleep 30", cwd=str(tmp_path), task_id="owner-a", session_key="owner-a")
    session.notify_on_complete = False
    monkeypatch.setenv("HERMES_SESSION_KEY", "caller-b")
    try:
        for _ in range(3):
            result = json.loads(process_manage_tool._handle_process(
                {"action": "wait", "session_id": session.id, "timeout": 1}, task_id="owner-a"))
            assert "Poll again later" in result["timeout_note"] and "notify_on_complete" not in result
        assert session.notify_on_complete is False
    finally:
        pr.process_registry.kill_process(session.id)


def test_exit_racing_promotion_is_never_lost(sleeper, monkeypatch):
    """The process exits after the policy saw it running but before it promotes: the exit was
    published while notify_on_complete was still off, so the result must report the exit rather
    than promise a completion message nobody will queue."""
    import tools.process_registry_wait_policy as policy

    _home, session = sleeper
    _wait(session.id)
    real_can_deliver = policy._can_deliver_completion

    def exit_lands_now():
        pr.process_registry._finish_exited(session, 0)
        return real_can_deliver()

    monkeypatch.setattr(policy, "_can_deliver_completion", exit_lands_now)
    result = _wait(session.id)
    queued = [e for e in list(pr.process_registry.completion_queue.queue) if e.get("session_id") == session.id]
    assert queued or result["status"] == "exited", result


def test_a_finite_turn_its_stop_gate_does_not_serve_is_never_promised_a_later_turn(tmp_path, monkeypatch):
    """A one-shot turn has no later turn. Where its own stop gate delivers the completion the promise
    holds; where it does not (a hosted agent's turn), a repeated check must get the wait hint, never
    "end your turn, the exit arrives as a message"."""
    from agent.runtime_scope import bind_state
    from gateway.session_finite import finite_turn_scope
    from terminal_backends.conformance import hosted_scope_for
    import tools.process_registry_wait_policy as policy

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with finite_turn_scope(True):
        assert policy._can_deliver_completion(), "the finite stop gate delivers it"
        with bind_state(hosted_scope_for("agent-finite")):
            assert not policy._can_deliver_completion()


def test_a_finite_turn_promised_an_already_notifying_job_holds_it(sleeper, monkeypatch):
    """A resumed session (``chat -q -c``) polls a job an earlier turn already set to notify. The finite
    note promises this turn the result, so the gateway watcher and drain must leave it to the turn."""
    from gateway.session_finite import finite_turn_scope, held_for_finite_turn
    import tools.process_registry_wait_policy as policy

    _home, session = sleeper
    session.notify_on_complete = True
    monkeypatch.setattr(policy, "_count_unchanged", lambda _session: policy._PROMOTE_AFTER)
    with finite_turn_scope(True):
        result = policy.apply_wait_poll_policy("poll", session.id, {"status": "running"})
        assert result.get("notify_on_complete") is True
        assert held_for_finite_turn(session.id)


def test_a_finite_first_wait_promises_only_a_job_its_stop_gate_reserved(sleeper):
    """A resumed one-shot turn's FIRST wait on a job an earlier turn armed: the promise holds only for
    the task the stop gate serves, and only once the job is held from the gateway watcher."""
    from gateway.session_finite import finite_turn_scope, held_for_finite_turn
    import tools.process_registry_wait_policy as policy

    _home, session = sleeper
    session.notify_on_complete = True
    with finite_turn_scope(True):
        other = policy.apply_wait_poll_policy("wait", session.id, {"status": "timeout"}, "t-other")
        assert "wait again" in other["timeout_note"] and not held_for_finite_turn(session.id)
        policy._forget(session.id)  # a first wait again, not the repeated-wait promotion
        owned = json.loads(process_manage_tool._handle_process(
            {"action": "wait", "session_id": session.id, "timeout": 1}, task_id=session.owner_task_id))
        assert "you will be notified" in owned["timeout_note"].lower()
        assert held_for_finite_turn(session.id)


def test_a_finite_repeated_check_promotes_only_a_job_its_stop_gate_reserved(sleeper, monkeypatch):
    """The repeated-check promotion on a finite turn: another task's job (same session) and a tool
    worker outliving its turn (closed hold) get the wait hint, never a promise nothing honours."""
    import contextvars
    from gateway.session_finite import finite_turn_scope, held_for_finite_turn
    import tools.process_registry_wait_policy as policy

    _home, session = sleeper
    monkeypatch.setattr(policy, "_count_unchanged", lambda _session: policy._PROMOTE_AFTER)
    with finite_turn_scope(True):
        other = policy.apply_wait_poll_policy("poll", session.id, {"status": "running"}, "t-other")
        ended = contextvars.copy_context()
    late = ended.run(policy.apply_wait_poll_policy, "poll", session.id, {"status": "running"},
                     session.owner_task_id)
    for result in (other, late):
        assert "process_manage(action=\"wait\"" in result["note"] and "notify_on_complete" not in result
    assert not session.notify_on_complete and not held_for_finite_turn(session.id)
