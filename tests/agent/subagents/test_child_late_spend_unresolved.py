"""A child abandoned while its worker still runs (timeout, parallel interrupt) may yet be billed for an
in-flight request: its entry says ``spend_unresolved`` + ``unknown`` even before its first call, the
parent and every ancestor learn it, and the known total still counts. Finished workers and queued
children that never started are not flagged."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from agent import spend_ceiling
from agent.subagents import spawn
from agent.subagents.batch import _Batch, _run_children_parallel
from agent.subagents.child_run import _SchemaOutcome, _build_result_entry
from agent.subagents.results import _finalize_child_results


class _InFlightChild:
    """Blocks inside its model request until ``release``; the late response is billed to its own counters."""

    def __init__(self, prior_calls: int, prior_cost: float, late_cost: float = 5.0):
        self.tool_progress_callback = None
        self._credential_pool = None
        self._delegate_saved_tool_names = []
        self._delegate_role, self._delegate_depth, self._subagent_id = "leaf", 1, None
        self.session_id, self.model, self.provider = "late-child", "openai/gpt-x", "openrouter"
        self.base_url = "https://openrouter.ai/api/v1"
        self.session_api_calls, self.session_estimated_cost_usd = prior_calls, prior_cost
        self.session_cost_status = "estimated" if prior_calls else "unknown"
        self.session_cost_source = "provider" if prior_calls else "none"
        self._activity_ts, self._late_cost = time.time(), late_cost
        self.release, self.landed = threading.Event(), threading.Event()

    def steer(self, _text):
        return True

    def run_conversation(self, **_kw):
        self.release.wait(10)
        self.session_api_calls += 1
        self.session_estimated_cost_usd += self._late_cost
        self.session_cost_status = "estimated"
        self.landed.set()
        return {"final_response": "late", "completed": True, "api_calls": self.session_api_calls, "messages": []}

    def get_activity_summary(self):
        return {"api_call_count": self.session_api_calls, "current_tool": None,
                "last_activity_ts": self._activity_ts, "max_iterations": 50}

    def hard_interrupt(self, *_a, **_k):
        pass

    def close(self):
        pass


def _agent(session_id: str):
    agent = SimpleNamespace(
        session_id=session_id, _current_task_id=None, _active_children=[], _active_children_lock=threading.Lock(),
        _touch_activity=lambda _d: None, _interrupt_requested=False, session_estimated_cost_usd=0.0,
        session_cost_status="estimated", session_cost_source="provider", session_api_calls=1, model="openai/gpt-x",
        provider="openrouter", base_url="https://openrouter.ai/api/v1", api_key=None, context_compressor=None)
    spend_ceiling.bind(agent, 1.0, strict=True)
    agent.spend_ceiling_base_calls = 0
    return agent


@pytest.mark.parametrize("prior_calls,prior_cost,finishes", [(0, 0.0, False), (2, 0.1, False), (2, 0.1, True)])
def test_timed_out_running_worker_leaves_spend_unresolved_up_the_tree(monkeypatch, prior_calls, prior_cost, finishes):
    monkeypatch.setattr("agent.subagents.child_run._get_child_timeout", lambda: 0.4)
    monkeypatch.setattr("agent.subagents.child_run._get_worktree_isolation", lambda: False)
    monkeypatch.setattr("agent.spend_ceiling._route_has_pricing", lambda _a: True)
    child, parent = _InFlightChild(prior_calls, prior_cost, 0.2 if finishes else 5.0), _agent("parent")
    if finishes:
        child.release.set()
    parent._active_children.append(child)
    try:
        entry = spawn._run_single_child(0, "g", child=child, parent_agent=parent)
        _finalize_child_results([entry], [{"goal": "g"}], [(0, {"goal": "g"}, child)], parent)
        if finishes:  # the worker settled: its spend is final, no false positive
            assert "spend_unresolved" not in entry and entry["cost_status"] == "estimated"
            assert getattr(parent, "subagent_spend_unresolved", False) is False
            assert spend_ceiling.stop_before_call(parent, 2) is None
            return
        assert entry["status"] == "timeout"
        assert (entry["spend_unresolved"], entry["cost_status"], entry["cost_usd"]) == (True, "unknown", prior_cost)
        assert parent.subagent_spend_unresolved is True and parent.subagent_spend_unmetered is True
        assert parent.session_estimated_cost_usd == pytest.approx(prior_cost)  # the known total still counts
        assert spend_ceiling.stop_before_call(parent, 2) is not None
        # The parent itself finished, but its descendant's worker did not: the grandparent hears it.
        grandparent = _agent("grandparent")
        up = _build_result_entry(parent, {"final_response": "ok", "completed": True, "api_calls": 1}, 0, 1.0,
                                 _SchemaOutcome(None, None, [], 0))
        assert (up.get("spend_unresolved"), up["cost_status"]) == (True, "unknown")
        _finalize_child_results([up], [{"goal": "g"}], [(0, {"goal": "g"}, parent)], grandparent)
        assert grandparent.subagent_spend_unresolved is True
        assert spend_ceiling.stop_before_call(grandparent, 2) is not None
    finally:
        child.release.set()
        child.landed.wait(5)


def test_parallel_interrupt_flags_only_workers_still_running():
    parent = SimpleNamespace(_interrupt_requested=False, _delegate_spinner=None, quiet_mode=True)
    release, started = threading.Event(), {1: threading.Event(), 2: threading.Event()}

    def run_child(i, task, child):
        if i in started:
            started[i].set()
            release.wait(10)
        return {"task_index": i, "status": "completed", "summary": "done", "error": None, "api_calls": 1,
                "duration_seconds": 0, "cost_usd": 0.0, "cost_status": "estimated"}

    children = [SimpleNamespace(_delegate_role="leaf", session_api_calls=0, session_estimated_cost_usd=0.0,
                                session_cost_status="unknown") for _ in range(4)]
    tasks = [{"goal": f"task {i}"} for i in range(4)]
    # Two workers: 0 finishes, 1 and 2 hang in flight, 3 stays queued behind them and never starts.
    batch = _Batch(
        task_list=tasks, children=[(i, tasks[i], c) for i, c in enumerate(children)], parent_agent=parent,
        creds={}, context=None, top_role="leaf", max_children=2, live_deleg_id=None, live_writers=[], live_paths=[],
        origin_wake_sid="", origin_ui_session_id="", origin_owner_transport=None, origin_owner_session_record=None,
        origin_session_history_delivery=False, overall_start=time.monotonic(),
    )
    batch.run_child = run_child
    results: list = []
    worker = threading.Thread(target=_run_children_parallel, args=(batch, results), kwargs={"honor_parent_interrupt": True},
                              daemon=True)
    worker.start()
    try:
        assert started[1].wait(5) and started[2].wait(5)
        from tests.waiting import wait_until
        wait_until(lambda: any(entry["task_index"] == 0 for entry in results), timeout=5)
        parent._interrupt_requested = True
        worker.join(5)
        by_index = {e["task_index"]: e for e in results}
        assert sorted(i for i, e in by_index.items() if e.get("spend_unresolved")) == [1, 2]
        assert by_index[1]["cost_status"] == "unknown"
        assert by_index[0]["status"] == "completed" and by_index[3]["status"] == "interrupted"
    finally:
        release.set()
        worker.join(5)
