"""A wave slot belongs to the child's real worker: a timed-out child reports at once, but the next queued child only
starts once the abandoned worker has unwound and its deferred teardown ran (bounded, so a wedged worker cannot
starve the queue forever)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from agent.subagents import spawn, waves
from agent.subagents.waves import WaveGate
from tests.waiting import wait_until


class _SlowUnwindingChild:
    """Real ``_run_single_child`` double: its turn ignores the timeout until the test lets it unwind."""

    def __init__(self) -> None:
        self.tool_progress_callback = None
        self._credential_pool = None
        self._delegate_saved_tool_names = []
        self._delegate_role = "leaf"
        self._delegate_depth = 1
        self._subagent_id = None
        self._interrupt_requested = False
        self.model = "test-model"
        self.session_prompt_tokens = self.session_completion_tokens = 0
        self.session_estimated_cost_usd = 0.0
        self.session_cost_status = "unknown"
        self.started, self.allow_finish, self.closed = threading.Event(), threading.Event(), threading.Event()

    def run_conversation(self, **_kwargs):
        self.started.set()
        assert self.allow_finish.wait(timeout=30)
        self.session_estimated_cost_usd = 0.75  # a paid call the wait never saw
        return {"final_response": "", "completed": False, "interrupted": True, "api_calls": 1, "messages": []}

    def hard_interrupt(self, _reason=None):
        pass

    def get_activity_summary(self):
        return {"api_call_count": 1}

    def close(self):
        self.closed.set()


def _gate_two_children(monkeypatch, cost_cap=None, spent_before_timeout=0.0):
    monkeypatch.setattr("agent.subagents.child_run._get_child_timeout", lambda: 0.5)
    monkeypatch.setattr("agent.subagents.child_run._get_worktree_isolation", lambda: False)
    slow, nxt = _SlowUnwindingChild(), SimpleNamespace(_interrupt_requested=False)
    parent = SimpleNamespace(session_id="wave-slot", _current_task_id=None, _active_children=[slow],
                             _active_children_lock=threading.Lock())
    gate = WaveGate([{"goal": "a"}, {"goal": "b"}], [slow, nxt], 1, cost_cap, False)
    second_started = threading.Event()

    def run(i, child, start):
        return gate.run((i,), i, child, start, parent=None, release_unstarted=lambda _c: None)

    results: list = []
    first = threading.Thread(target=lambda: results.append(run(0, slow, lambda: spawn._run_single_child(
        task_index=0, goal="never settles in time", child=slow, parent_agent=parent))), daemon=True)
    first.start()
    assert slow.started.wait(10)
    slow.session_estimated_cost_usd = spent_before_timeout  # paid calls the timeout's cost snapshot does see
    second = threading.Thread(target=lambda: run(1, nxt, lambda: second_started.set() or {"task_index": 1}),
                              daemon=True)
    second.start()
    first.join(15)
    assert results and results[0]["status"] == "timeout", results  # the entry did not wait for the worker
    return gate, slow, second_started, second


def test_queued_child_waits_for_the_timed_out_worker_and_its_teardown(monkeypatch):
    gate, slow, second_started, second = _gate_two_children(monkeypatch)
    assert not second_started.wait(2.0), "next child started while the timed-out worker still ran"
    slow.allow_finish.set()
    assert second_started.wait(10)
    assert slow.closed.is_set(), "slot freed before the deferred teardown closed the child"
    assert gate._spent == pytest.approx(0.75)  # the abandoned worker's late spend is charged on release
    second.join(10)


@pytest.mark.parametrize(("cap", "starts"), [(0.50, False), (1.00, True)])
def test_a_worker_that_exits_before_its_slot_frees_has_its_late_spend_charged(monkeypatch, cap, starts):
    """One slot and a spend ceiling: the timed-out worker spends $0.75 and exits after its runner took the cost
    snapshot (which saw $0.25) but before the slot is released. That spend counts before the queued paid child is admitted: over a
    $0.50 ceiling it never starts, under $1.00 it does, and the call is charged $0.75 once either way."""
    finish = WaveGate._finish

    def worker_exits_first(self, unit, i, entry, child=None):
        if i == 0:
            child.allow_finish.set()
            assert child._delegate_worker_exit.wait(10)  # bound: hang protection only
        return finish(self, unit, i, entry, child)

    monkeypatch.setattr(WaveGate, "_finish", worker_exits_first)
    gate, slow, second_started, second = _gate_two_children(monkeypatch, cost_cap=cap, spent_before_timeout=0.25)
    second.join(10)
    assert not second.is_alive()
    assert slow.session_estimated_cost_usd == 0.75
    assert second_started.is_set() is starts, "queued child admitted against the wrong spend"
    assert gate._spent == pytest.approx(0.75)


def test_a_wedged_worker_cancels_waiters_without_reusing_a_live_slot(monkeypatch):
    monkeypatch.setattr(waves, "_ABANDONED_SLOT_HOLD_S", 2.0)
    began = time.monotonic()
    _gate, slow, second_started, second = _gate_two_children(monkeypatch)
    try:
        second.join(10)
        assert not second.is_alive(), "a wedged worker held the queue forever"
        assert not second_started.is_set(), "the timeout must not increase live concurrency"
        assert time.monotonic() - began >= 2.0
        assert not slow.closed.is_set()
    finally:
        slow.allow_finish.set()
    second.join(10)


def test_interrupted_join_charges_the_parent_for_the_abandoned_workers_late_spend(monkeypatch):
    """The parent's interrupt ends the join while a worker still runs; the dollar that worker spends afterwards
    still reaches the parent's session cost, exactly once."""
    import json
    from unittest.mock import MagicMock

    monkeypatch.setattr("agent.subagents.child_run._get_worktree_isolation", lambda: False)
    monkeypatch.setattr("agent.subagents.config._load_config", lambda: {"max_concurrent_children": 2})
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: {
        "model": "m", "provider": None, "base_url": None, "api_key": None, "api_mode": None, "command": None,
        "args": None})
    slow, fast = _SlowUnwindingChild(), _SlowUnwindingChild()
    fast.allow_finish.set()
    monkeypatch.setattr(spawn, "_build_child_agent", lambda **kw: (slow, fast)[kw["task_index"]])
    parent = MagicMock()
    parent._delegate_depth, parent.session_id, parent._interrupt_requested = 0, "late-cost", False
    parent._active_children, parent._active_children_lock = [], threading.Lock()
    parent.session_estimated_cost_usd = 0.0

    def interrupt_once_slow_runs():
        assert slow.started.wait(10)
        parent._interrupt_requested = True

    threading.Thread(target=interrupt_once_slow_runs, daemon=True).start()
    result = json.loads(spawn.delegate_task(tasks=[{"goal": "Run the slow synthetic task"}, {"goal": "Run the fast synthetic task"}], parent_agent=parent))
    assert "results" in result, result
    assert result["results"][0]["status"] == "interrupted"
    charged_at_join = parent.session_estimated_cost_usd
    assert charged_at_join == pytest.approx(0.75)  # the fast child's spend only

    slow.allow_finish.set()
    assert slow.closed.wait(10)
    wait_until(lambda: parent.session_estimated_cost_usd != charged_at_join, timeout=5, what="late worker spend")
    assert parent.session_estimated_cost_usd == pytest.approx(1.5)  # late $0.75 lands once, not twice
