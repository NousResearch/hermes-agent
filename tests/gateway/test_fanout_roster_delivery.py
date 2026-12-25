"""A background fan-out outlives the turn that dispatched it: its queued children stay on the session's roster with
no start time until they really start, and every child's terminal event reaches the parent's viewers after the turn,
cancelled ones included (RUN-002, #171421)."""

from __future__ import annotations

import json
import threading
import weakref
from types import SimpleNamespace

import pytest

import agent.subagents.spawn as dt
from gateway.config import Platform
from gateway.session_events import SessionEvents
from tests.agent.subagents.test_delegate_waves import _CREDS, _Child, _entry, _tasks
from tests.gateway.test_local_viewer_events_turn import _turn


class _Parent:
    def __init__(self):
        self._delegate_depth = 0
        self.session_id = "fan-parent"
        self._interrupt_requested = False
        self._active_children = []
        self._active_children_lock = threading.Lock()
        self._delegate_spinner = None


def _dispatch(monkeypatch, n, window):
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
                        lambda: {"max_concurrent_children": window, "max_tasks_per_call": n})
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


def test_queued_children_are_on_the_roster_and_their_terminal_events_outlive_the_turn(monkeypatch):
    from agent.subagents.registry import _active_subagents, _active_subagents_lock
    from gateway.session_ancillary import subagent_records, subagent_row

    fan = _dispatch(monkeypatch, 3, 1)
    assert _wait(lambda: any(k == "subagent.start" for k, _ in fan.published))
    rows = {r["subagent_id"]: subagent_row(r) for r in subagent_records(fan.parent, include_fallback_evicted=False)}
    assert {k: v["status"] for k, v in rows.items()} == {"sa-0": "running", "sa-1": "queued", "sa-2": "queued"}
    # A queued child has not started: no start time until its run registers it running.
    assert rows["sa-1"]["started_at"] is None and rows["sa-2"]["started_at"] is None
    assert isinstance(rows["sa-0"]["started_at"], float)

    fan.authority.executing = {"s": 2}  # the dispatching turn ended; a later turn owns the stream
    fan.gates[0].set()
    assert _wait(lambda: any(r.get("status") == "running" for k, r in dict(_active_subagents).items() if k == "sa-1"))
    with _active_subagents_lock:
        started = _active_subagents["sa-1"]["started_at"]
    rows = {r["subagent_id"]: subagent_row(r) for r in subagent_records(fan.parent, include_fallback_evicted=False)}
    assert rows["sa-1"]["started_at"] == started and rows["sa-2"]["started_at"] is None

    assert json.loads(dt.delegate_task(action="stop", subagent_id="sa-2", parent_agent=fan.parent))["status"] \
        == "interrupt_requested"
    fan.gates[1].set()
    assert _wait(lambda: len(_terminal(fan.frames)) == 3), fan.frames
    assert _terminal(fan.frames) == {"sa-0": "completed", "sa-1": "completed", "sa-2": "interrupted"}
    assert rows["sa-1"]["task_index"] == 1 and rows["sa-2"]["task_index"] == 2
    assert not subagent_records(fan.parent, include_fallback_evicted=False)


def test_cancelling_the_fan_out_after_its_turn_ends_every_queued_child_on_the_viewer_stream(monkeypatch):
    from agent.subagents.background import interrupt_for_session
    from gateway.session_ancillary import subagent_records

    fan = _dispatch(monkeypatch, 3, 1)
    assert _wait(lambda: any(k == "subagent.start" for k, _ in fan.published))
    fan.authority.executing = {}  # the dispatching turn ended and the session is idle
    assert interrupt_for_session(parent_session_id="fan-parent", reason="stop") >= 1
    fan.gates[0].set()  # the running child honours the cancel at its boundary
    assert _wait(lambda: len(_terminal(fan.frames)) == 3), (fan.frames, fan.published)
    assert {k: v for k, v in _terminal(fan.frames).items() if k != "sa-0"} == {
        "sa-1": "interrupted", "sa-2": "interrupted"}
    assert not subagent_records(fan.parent, include_fallback_evicted=False)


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
