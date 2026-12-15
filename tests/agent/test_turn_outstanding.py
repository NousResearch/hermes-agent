"""``on_session_end`` reports the work a turn leaves behind: owner-only counts of subagents still running
(carried forward), still tearing down after a stop (cancelling), waiting on a promised automatic resume, and
the turn's own background processes, with the capture time; never a goal or command text."""

import json
from unittest.mock import patch

import pytest

from agent.subagents import registry
from terminal_backends.process_registry import ProcessSession, process_registry
from tests.agent.test_turn_finalizer_cleanup_guard import _run, _StubAgent


@pytest.fixture
def owned_work():
    """A running child and a cancelling child of ``sess-1``, a stranger's child, and two processes of ``task-1``."""
    with registry._active_subagents_lock:
        registry._active_subagents["sa-run"] = {
            "subagent_id": "sa-run", "goal": "SECRET GOAL", "owner_agent_session_id": "sess-1", "status": "running"}
        registry._active_subagents["sa-other"] = {
            "subagent_id": "sa-other", "goal": "x", "owner_agent_session_id": "sess-9", "status": "running"}
        registry._recent_subagents["sa-stop"] = {
            "goal": "x", "owner_agent_session_id": "sess-1", "ancestor_owner_session_ids": set(), "state": "stopping"}
    procs = {
        "proc_a": ProcessSession(id="proc_a", command="SECRET CMD", task_id="task-1", notify_on_complete=True),
        "proc_b": ProcessSession(id="proc_b", command="x", task_id="task-1"),
        "proc_c": ProcessSession(id="proc_c", command="x", task_id="task-9"),
    }
    with process_registry._lock:
        process_registry._running.update(procs)
    yield
    with registry._active_subagents_lock:
        for sid in ("sa-run", "sa-other"):
            registry._active_subagents.pop(sid, None)
        registry._recent_subagents.pop("sa-stop", None)
    with process_registry._lock:
        for pid in procs:
            process_registry._running.pop(pid, None)


def _session_end_kwargs(agent):
    seen = {}

    def capture(name, _logger, **kwargs):
        if name == "on_session_end":
            seen.update(kwargs)
        return []

    with patch("agent.turn_finalizer._invoke_hook_safely", side_effect=capture), \
            patch("hermes_cli.lifecycle.has_hook", side_effect=lambda name: name == "on_session_end"):
        _run(agent)
    return seen


def test_session_end_hook_sees_carried_forward_waiting_and_cancelling_work(owned_work):
    # sa-run appears in the waiting read too, as a child stopping for its quota between the two reads does:
    # it is counted once, as running.
    waiting = [{"subagent_id": "sa-quota", "goal": "SECRET GOAL", "status": "waiting_to_resume"},
               {"subagent_id": "sa-run", "goal": "SECRET GOAL", "status": "waiting_to_resume"}]
    with patch("agent.subagents.auto_resume.waiting_entries", return_value=waiting):
        outstanding = _session_end_kwargs(_StubAgent(raise_in=()))["outstanding"]

    assert isinstance(outstanding.pop("captured_at"), float)
    assert outstanding == {
        "subagents": {"carried_forward": 1, "cancelling": 1, "waiting_to_resume": 1},
        "processes": {"running": 2, "will_notify": 1},
    }
    assert "SECRET" not in json.dumps(outstanding)


def test_session_end_hook_without_listeners_builds_no_snapshot(owned_work):
    seen = {}

    def capture(name, _logger, **kwargs):
        seen[name] = kwargs
        return []

    with patch("agent.turn_finalizer._invoke_hook_safely", side_effect=capture), \
            patch("hermes_cli.lifecycle.has_hook", return_value=False), \
            patch("agent.subagents.auto_resume.waiting_entries") as waiting:
        _run(_StubAgent(raise_in=()))
    assert "outstanding" not in seen["on_session_end"]
    waiting.assert_not_called()
