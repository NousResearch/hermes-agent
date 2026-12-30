"""A background fan-out outlives the turn that dispatched it: its children stay on the session's roster and
every child's terminal event reaches the parent's viewers after the turn (RUN-002, #171421)."""

from __future__ import annotations

import json
import threading
import weakref
from types import SimpleNamespace

import pytest

import agent.subagents.spawn as dt
from gateway.config import Platform
from gateway.session_events import SessionEvents
from tests.agent.subagents.test_delegate_batch_limits import _CREDS, _Child, _entry, _tasks
from tests.gateway.test_local_viewer_events_turn import _turn


class _Parent:
    def __init__(self):
        self._delegate_depth = 0
        self.session_id = "fan-parent"
        self._interrupt_requested = False
        self._active_children = []
        self._active_children_lock = threading.Lock()
        self._delegate_spinner = None


def _dispatch(monkeypatch, n):
    from agent.subagents.progress import _build_child_progress_callback
    published, frames = [], []
    live = SimpleNamespace(tool_progress_mode=None, show_reasoning=False, event_stream=SessionEvents())
    live.event_stream.observers.add(frames.append)
    turn = _turn(Platform.LOCAL, published, live=live)
    authority = turn._approval_owner[0]
    authority.executing = {"s": 1}
    parent = _Parent()
    parent.tool_progress_callback = turn.progress_callback
    turn._ctx.agent_holder = [parent]
    gates = {i: threading.Event() for i in range(n)}

    def build(**kw):
        i = kw["task_index"]
        child = _Child(i)
        child._delegate_parent_ref = weakref.ref(parent)
        child.tool_progress_callback = _build_child_progress_callback(
            i, kw["goal"], parent, n, subagent_id=child._subagent_id, depth=1, model="m")
        child.tool_progress_callback("subagent.spawn_requested", preview=kw["goal"], status="queued")
        return child

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        from agent.subagents.child_run import _register_child
        if getattr(child, "_delegate_stop_requested", False) is True:
            return dt._stopped_before_start(task_index, child, parent_agent)
        _register_child(child, parent_agent, goal, task_index=task_index, owner_session_id=None, owner_transport=None,
                        owner_session_record=None)
        child.tool_progress_callback("subagent.start", preview=goal)
        assert gates[task_index].wait(30)
        child.tool_progress_callback("subagent.complete", status="completed", summary="ok", duration_seconds=0.1)
        dt._unregister_subagent(child._subagent_id, agent=child)
        return _entry(task_index)

    monkeypatch.setattr("agent.subagents.config._load_config",
                        lambda: {"max_concurrent_children": n})
    monkeypatch.setattr(dt, "_build_child_agent", build)
    monkeypatch.setattr(dt, "_run_single_child", run)
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: _CREDS)
    handle = json.loads(dt.delegate_task(tasks=_tasks(n), background=True, parent_agent=parent))
    assert handle["status"] == "dispatched", handle
    return SimpleNamespace(turn=turn, authority=authority, parent=parent, gates=gates, published=published,
                           frames=frames, handle=handle)


def _wait(pred, timeout=10.0):
    done = threading.Event()
    for _ in range(int(timeout / 0.02)):
        if pred():
            return True
        done.wait(0.02)
    return pred()


def _terminal(frames):
    return {f["params"]["payload"]["subagent_id"]: f["params"]["payload"]["status"]
            for f in frames if f["params"]["type"] == "subagent.complete"}


def test_children_keep_reporting_to_the_viewer_after_their_turn_ended(monkeypatch):
    from gateway.session_ancillary import subagent_records, subagent_row

    fan = _dispatch(monkeypatch, 2)
    assert _wait(lambda: sum(k == "subagent.start" for k, _ in fan.published) == 2)
    rows = {r["subagent_id"]: subagent_row(r) for r in subagent_records(fan.parent, include_fallback_evicted=False)}
    assert {k: (v["status"], v["task_index"]) for k, v in rows.items()} == {"sa-0": ("running", 0), "sa-1": ("running", 1)}
    assert all(isinstance(v["started_at"], float) for v in rows.values())

    fan.authority.executing = {"s": 2}  # the dispatching turn ended; a later turn owns the stream
    for gate in fan.gates.values():
        gate.set()
    assert _wait(lambda: len(_terminal(fan.frames)) == 2), fan.frames
    assert _terminal(fan.frames) == {"sa-0": "completed", "sa-1": "completed"}
    assert not subagent_records(fan.parent, include_fallback_evicted=False)


def test_a_queued_child_has_no_start_time_on_the_roster():
    from gateway.session_ancillary import subagent_row

    record = {"subagent_id": "sa-9", "started_at": 5.0}
    assert subagent_row({**record, "status": "queued"})["started_at"] is None
    assert subagent_row({**record, "status": "running"})["started_at"] == 5.0


def test_the_roster_row_projects_the_route_label():
    """The gateway subagent.list row carries the child's route identity when one is set, and a
    null for unrouted children, matching the event payload's additive-field contract."""
    from gateway.session_ancillary import subagent_row

    routed = {"subagent_id": "sa-1", "status": "running", "route_label": "stackr"}
    unrouted = {"subagent_id": "sa-2", "status": "running"}
    assert subagent_row(routed)["route_label"] == "stackr"
    assert subagent_row(unrouted)["route_label"] is None


@pytest.fixture(autouse=True)
def _no_registry_leaks(monkeypatch):
    monkeypatch.setattr("agent.subagents.live_log.create_live_transcripts", lambda *a, **k: (None, [], []))
    import agent.subagents.background as ad
    from agent.subagents.registry import _active_subagents, _active_subagents_lock
    ad._reset_for_tests()
    yield
    assert _wait(lambda: not ad.active_count())
    ad._reset_for_tests()
    with _active_subagents_lock:
        for sid in [s for s in _active_subagents if s.startswith("sa-")]:
            _active_subagents.pop(sid, None)
