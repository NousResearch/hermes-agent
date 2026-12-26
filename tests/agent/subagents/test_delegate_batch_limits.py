"""One delegate_task call runs at most ``max_concurrent_children`` tasks and refuses a longer list; a child stopped
before its run begins never starts; a worker that outlives its join still charges the parent once."""

from __future__ import annotations

import json
import threading
from unittest.mock import MagicMock

import pytest

import agent.subagents.spawn as dt
from tests.waiting import wait_until

_CREDS = {"model": "m", "provider": None, "base_url": None, "api_key": None, "api_mode": None, "command": None,
          "args": None}


class _Child:
    """A built child with the legacy ``interrupt`` ABI, so a stop request is observable."""

    def __init__(self, task_index):
        self._delegate_role = "leaf"
        self._subagent_id = f"sa-{task_index}"
        self._interrupt_requested = False
        self.stopped = threading.Event()
        self.model = "m"

    def interrupt(self, message=None):
        self._interrupt_requested = True
        self.stopped.set()

    def get_activity_summary(self):
        return {"api_call_count": 0, "current_tool": None, "last_activity_ts": 0}


def _parent():
    parent = MagicMock()
    parent._delegate_depth = 0
    parent.session_id = "limits-parent"
    parent._interrupt_requested = False
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    return parent


def _install(monkeypatch, config, run):
    monkeypatch.setattr("agent.subagents.config._load_config", lambda: dict(config))
    monkeypatch.setattr(dt, "_build_child_agent", lambda **kw: _Child(kw["task_index"]))
    monkeypatch.setattr(dt, "_run_single_child", run)
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: _CREDS)


def _entry(i, status="completed", cost=0.0, **extra):
    return {"task_index": i, "status": status, "summary": f"item {i}", "api_calls": 1, "duration_seconds": 0.1,
            "_child_role": "leaf", "_child_cost_usd": cost, **extra}


def _tasks(n, **extra):
    return [{"goal": f"Process manifest item number {i}", **extra} for i in range(n)]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    from agent.subagents.registry import _active_subagents, _active_subagents_lock
    monkeypatch.setattr("agent.subagents.live_log.create_live_transcripts", lambda *a, **k: (None, [], []))
    yield
    with _active_subagents_lock:
        for sid in [s for s in _active_subagents if s.startswith("sa-")]:
            _active_subagents.pop(sid, None)


def test_max_concurrent_children_is_the_hard_limit_whatever_an_old_config_or_call_asks(monkeypatch):
    """A saved max_tasks_per_call / max_cost_usd_per_call (v1.1.1) neither queues extra tasks nor widens the schema,
    and a list at the limit still runs whole."""
    from tools.delegate_task_tool import _build_dynamic_schema_overrides

    started = []

    def run(task_index, **kw):
        started.append(task_index)
        return _entry(task_index, cost=5.0)

    _install(monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 9, "max_cost_usd_per_call": 1}, run)
    params = _build_dynamic_schema_overrides()["parameters"]["properties"]
    assert params["tasks"]["maxItems"] == 2
    assert "fail_fast" not in params and "key" not in params["tasks"]["items"]["properties"]

    refused = json.loads(dt.delegate_task(tasks=_tasks(3), parent_agent=_parent()))
    assert "max_concurrent_children is 2" in refused["error"] and started == []

    ran = json.loads(dt.delegate_task(tasks=_tasks(2), parent_agent=_parent()))
    assert [r["status"] for r in ran["results"]] == ["completed", "completed"]


def test_stop_landing_before_the_run_prevents_its_start_and_drops_the_registration():
    """A stop by id on the queued registration still wins over
    the later run, which never begins a turn, closes the child and forgets it."""
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _active_subagents

    class _Built(_Child):
        closed = False

        def run_conversation(self, **kw):
            raise AssertionError("a stopped queued child must never start a turn")

        def close(self):
            self.closed = True

    parent, child = _parent(), _Built(7)
    _register_child(child, parent, "queued goal", owner_session_id=None, owner_transport=None,
                    owner_session_record=None, status="queued")
    stop = json.loads(dt.delegate_task(action="stop", subagent_id="sa-7", parent_agent=parent))
    assert stop["status"] == "interrupt_requested", stop

    entry = dt._run_single_child(7, "queued goal", child=child, parent_agent=parent)
    assert entry["status"] == "cancelled" and entry["not_started"] is True
    assert child.closed and "sa-7" not in _active_subagents


def test_stop_landing_while_the_run_acquires_its_credential_promises_nothing_and_the_child_never_runs():
    """#171421: a run that already claimed its start but is parked in its credential lease is no longer reported as
    "will never start"; the stop is still honoured before the first turn: no ``subagent.start``, no turn, the
    lease is handed back and the registration is dropped."""
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _active_subagents

    in_lease, may_lease, events, released = threading.Event(), threading.Event(), [], []

    class _Pool:
        def acquire_lease(self, cred_id=None):
            in_lease.set()
            assert may_lease.wait(30)
            return "cred-1"

        def entries(self):
            return [type("E", (), {"id": "cred-1", "last_status": "ok", "base_url": None})()]

        def release_lease(self, cred_id):
            released.append(cred_id)

    class _Built(_Child):
        closed = False
        base_url = None
        _credential_pool = _Pool()

        def tool_progress_callback(self, event, *a, **kw):
            events.append(event)

        def run_conversation(self, **kw):
            raise AssertionError("a child stopped before its first turn must never run one")

        def close(self):
            self.closed = True

    parent, child = _parent(), _Built(8)
    _register_child(child, parent, "queued goal", owner_session_id=None, owner_transport=None,
                    owner_session_record=None, status="queued")
    out: dict = {}
    runner = threading.Thread(target=lambda: out.setdefault(
        "entry", dt._run_single_child(8, "queued goal", child=child, parent_agent=parent)), daemon=True)
    runner.start()
    assert in_lease.wait(30)

    stop = json.loads(dt.delegate_task(action="stop", subagent_id="sa-8", parent_agent=parent))
    assert stop["status"] == "interrupt_requested" and "never start" not in stop["note"], stop
    may_lease.set()
    runner.join(30)

    assert out["entry"]["status"] == "cancelled" and out["entry"]["not_started"] is True, out
    assert "subagent.start" not in events and "subagent.complete" in events, events
    assert released == ["cred-1"] and child.closed and "sa-8" not in _active_subagents


def test_agents_rows_name_each_running_task(monkeypatch):
    """/agents (gateway and CLI) lists each running task by its own number and real
    api-call count, never the monitor token's wrapper tuple ("child 2: (1, None, 0) api calls")."""
    from agent.subagents.background import list_async_delegations
    from gateway.slash_commands_status import _agents_delegation_lines
    from tests.tools.test_async_delegation import _drain_one

    release, started = threading.Event(), set()

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        started.add(task_index)
        assert release.wait(30)
        return _entry(task_index)

    _install(monkeypatch, {"max_concurrent_children": 2}, run)
    monkeypatch.setattr(_Child, "get_activity_summary",
                        lambda self: {"api_call_count": 7, "current_tool": None, "last_activity_ts": 0})
    handle = json.loads(dt.delegate_task(tasks=_tasks(2), background=True, parent_agent=_parent()))
    assert handle["status"] == "dispatched", handle
    try:
        wait_until(lambda: started == {0, 1}, timeout=30)
        (unit,) = [d for d in list_async_delegations() if d.get("status") == "running"]
        rows = _agents_delegation_lines(unit)[1:]
        assert [r.split("·")[0].strip() for r in rows] == ["- child 1: 7 api calls", "- child 2: 7 api calls"]
        assert [(c["task_index"], c["api_calls"]) for c in unit["children_activity"]] == [(0, 7), (1, 7)]
    finally:
        release.set()
    assert _drain_one(timeout=30)["status"] == "completed"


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


def test_interrupted_join_charges_the_parent_for_the_abandoned_workers_late_spend(monkeypatch):
    """The parent's interrupt ends the join while a worker still runs; the dollar that worker spends afterwards
    still reaches the parent's session cost, exactly once."""
    monkeypatch.setattr("agent.subagents.child_run._get_worktree_isolation", lambda: False)
    monkeypatch.setattr("agent.subagents.config._load_config", lambda: {"max_concurrent_children": 2})
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: {
        "model": "m", "provider": None, "base_url": None, "api_key": None, "api_mode": None, "command": None,
        "args": None})
    slow, fast = _SlowUnwindingChild(), _SlowUnwindingChild()
    fast.allow_finish.set()
    monkeypatch.setattr(dt, "_build_child_agent", lambda **kw: (slow, fast)[kw["task_index"]])
    parent = MagicMock()
    parent._delegate_depth, parent.session_id, parent._interrupt_requested = 0, "late-cost", False
    parent._active_children, parent._active_children_lock = [], threading.Lock()
    parent.session_estimated_cost_usd = 0.0

    def interrupt_once_slow_runs():
        assert slow.started.wait(10)
        parent._interrupt_requested = True

    threading.Thread(target=interrupt_once_slow_runs, daemon=True).start()
    result = json.loads(dt.delegate_task(tasks=[{"goal": "Run the slow synthetic task"}, {"goal": "Run the fast synthetic task"}], parent_agent=parent))
    assert "results" in result, result
    assert result["results"][0]["status"] == "interrupted"
    charged_at_join = parent.session_estimated_cost_usd
    assert charged_at_join == pytest.approx(0.75)  # the fast child's spend only

    slow.allow_finish.set()
    assert slow.closed.wait(10)
    wait_until(lambda: parent.session_estimated_cost_usd != charged_at_join, timeout=5, what="late worker spend")
    assert parent.session_estimated_cost_usd == pytest.approx(1.5)  # late $0.75 lands once, not twice
