"""A background fan-out split into independent completion units holds at most ``max_concurrent_children`` worker
threads: the call's later units wait without a thread and start as earlier ones finish, each unit still re-enters on
its own, out of order, and another call is never starved of a worker by the waiting units."""

from __future__ import annotations

import json
import threading
from unittest.mock import MagicMock

import pytest

import agent.subagents.spawn as dt
from agent.subagents import background as bg
from terminal_backends.process_registry import process_registry
from tests.tools.test_async_delegation import _drain_one

_CREDS = {"model": "m", "provider": None, "base_url": None, "api_key": None, "api_mode": None, "command": None,
          "args": None}


class _Child:
    def __init__(self, task_index):
        self._delegate_role = "leaf"
        self._subagent_id = f"sa-{task_index}"
        self._interrupt_requested = False
        self.model = "m"

    def interrupt(self, message=None):
        self._interrupt_requested = True

    def get_activity_summary(self):
        return {"api_call_count": 0, "current_tool": None, "last_activity_ts": 0}


def _parent(sid):
    parent = MagicMock()
    parent._delegate_depth = 0
    parent.session_id = sid
    parent._interrupt_requested = False
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    return parent


def _unit_threads():
    return sorted(t.name for t in threading.enumerate() if t.name.startswith("async-delegate_"))


@pytest.fixture
def harness(monkeypatch):
    bg._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()
    started = {i: threading.Event() for i in range(8)}
    release = {i: threading.Event() for i in range(8)}
    peak = [0]

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        item = int(goal.rsplit(" ", 1)[1])  # call-independent identity: the item number in the goal
        peak[0] = max(peak[0], len(_unit_threads()))
        started[item].set()
        assert release[item].wait(30)
        return {"task_index": task_index, "status": "completed", "summary": goal, "api_calls": 1,
                "duration_seconds": 0.1, "_child_role": "leaf"}

    monkeypatch.setattr("agent.subagents.config._load_config", lambda: {
        "max_concurrent_children": 2, "max_tasks_per_call": 6, "independent_completions": True})
    monkeypatch.setattr(dt, "_build_child_agent", lambda **kw: _Child(kw["task_index"]))
    monkeypatch.setattr(dt, "_run_single_child", run)
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: _CREDS)
    yield started, release, peak
    for event in release.values():
        event.set()
    bg._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()


def _goals(n, offset=0):
    return [{"goal": f"Independent item number {offset + i}"} for i in range(n)]


def test_waiting_units_hold_no_worker_and_still_complete_independently_out_of_order(harness):
    started, release, peak = harness
    handle = json.loads(dt.delegate_task(tasks=_goals(6), background=True, parent_agent=_parent("p-a")))
    assert handle["status"] == "dispatched" and len(handle["units"]) == 6, handle

    for i in (1, 0, 3, 2, 5, 4):  # each pair's later task finishes first
        assert started[i].wait(30), f"task {i} never started"
        assert len(_unit_threads()) <= 2, _unit_threads()
        release[i].set()
        event = _drain_one(timeout=30)
        assert event is not None and [r["task_index"] for r in event["results"]] == [i]

    assert peak[0] <= 2
    assert bg._executor._max_workers == 2  # the shared pool kept its configured size for the process lifetime


def test_a_later_call_gets_a_worker_while_the_first_call_has_units_waiting(harness):
    started, release, _ = harness
    first = json.loads(dt.delegate_task(tasks=_goals(5), background=True, parent_agent=_parent("p-a")))
    assert first["status"] == "dispatched", first
    assert started[0].wait(30) and started[1].wait(30)

    # The first call's two running units are blocked and three more wait: the second call must still get a worker.
    second = json.loads(dt.delegate_task(tasks=_goals(1, offset=5), background=True, parent_agent=_parent("p-b")))
    assert second["status"] == "dispatched", second
    assert started[5].wait(30), "the second call was starved by the first call's waiting units"
    assert not started[2].is_set()
    release[5].set()
    event = _drain_one(timeout=30)
    assert event is not None and event["delegation_id"] == second["delegation_id"]
