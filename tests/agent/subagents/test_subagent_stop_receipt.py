"""A stop request is not a stopped worker: the child's receipt says which one it is.

A child stuck in a tool that ignores cancellation keeps its worker thread after the stop is
accepted (and after a parent interrupt abandons it). The live record carries the moment the stop
was requested, the parent's entry marks the worker's cleanup as pending, and the worker exiting
later closes the record without adding a second result. A child that settles after a stop reports
which tool calls finished, which never started and which have an unknown outcome.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from agent.completion_notices.rendering import _format_batch_delegation
from agent.subagents.batch import _Batch, _run_children_parallel
from agent.subagents.child_run import _SchemaOutcome, _build_result_entry
from agent.subagents.registry import (
    _register_subagent, _unregister_subagent, interrupt_subagent, list_active_subagents,
)
from tests.waiting import wait_until


class _DeafChild:
    """A child whose current tool ignores cancellation: the stop flag is set, the worker runs on."""

    def __init__(self, sid: str):
        self._subagent_id = sid
        self._delegate_role = "leaf"
        self._interrupt_requested = False

    def hard_interrupt(self, message=None):
        self._interrupt_requested = True


def _batch(children, parent):
    tasks = [{"goal": f"task {i}"} for i in range(len(children))]
    return _Batch(
        task_list=tasks, children=[(i, tasks[i], c) for i, c in enumerate(children)],
        parent_agent=parent, creds={}, context=None, top_role="leaf",
        max_children=len(children), live_deleg_id=None, live_writers=[], live_paths=[],
        origin_wake_sid="", origin_ui_session_id="", origin_owner_transport=None,
        origin_owner_session_record=None, origin_session_history_delivery=False,
        overall_start=time.monotonic(),
    )


def _records():
    return {r["subagent_id"]: r for r in list_active_subagents()}


def test_stopping_one_wedged_child_is_tracked_until_its_worker_exits():
    wedged, sibling = _DeafChild("sa-wedged"), _DeafChild("sa-sibling")
    for child in (wedged, sibling):
        _register_subagent({"subagent_id": child._subagent_id, "agent": child, "status": "running",
                            "started_at": time.time()})
    try:
        before = time.time()
        assert interrupt_subagent("sa-wedged") is True
        records = _records()
        # Request recorded on the stopped child only; the sibling keeps running untouched.
        assert records["sa-wedged"]["stop_requested_at"] >= before
        assert "stop_requested_at" not in records["sa-sibling"]
        assert sibling._interrupt_requested is False
        # A second stop request keeps the first request time (overdue is measured from it).
        first = records["sa-wedged"]["stop_requested_at"]
        assert interrupt_subagent("sa-wedged") is True
        assert _records()["sa-wedged"]["stop_requested_at"] == first
        # Late cleanup: the worker finally exits and closes its record; the sibling is still live.
        _unregister_subagent("sa-wedged", agent=wedged, stopping=True)
        assert set(_records()) == {"sa-sibling"}
    finally:
        _unregister_subagent("sa-wedged", agent=wedged)
        _unregister_subagent("sa-sibling", agent=sibling)


def test_parent_interrupt_reports_cleanup_pending_and_late_exit_adds_no_result():
    release, started = threading.Event(), threading.Event()
    wedged, quick = _DeafChild("sa-p-wedged"), _DeafChild("sa-p-quick")
    parent = SimpleNamespace(_interrupt_requested=False, _delegate_spinner=None, quiet_mode=True)
    late_exits = []

    def run_child(i, task, child):
        _register_subagent({"subagent_id": child._subagent_id, "agent": child, "status": "running",
                            "started_at": time.time()})
        try:
            if child is wedged:
                started.set()
                release.wait()  # the tool ignores cancellation
                late_exits.append(i)
                return {"task_index": i, "status": "interrupted", "summary": None, "error": "late",
                        "api_calls": 1, "duration_seconds": 9}
            return {"task_index": i, "status": "completed", "summary": "done", "error": None,
                    "api_calls": 1, "duration_seconds": 0}
        finally:
            _unregister_subagent(child._subagent_id, agent=child, stopping=True)

    batch = _batch([wedged, quick], parent)
    batch.run_child = run_child
    results, returned = [], threading.Event()
    driver = threading.Thread(target=lambda: (_run_children_parallel(batch, results, honor_parent_interrupt=True),
                                              returned.set()), daemon=True)
    driver.start()
    try:
        assert started.wait(5)
        parent._interrupt_requested = True
        assert returned.wait(5), "parent stayed blocked on the wedged worker"
        by_index = {e["task_index"]: e for e in results}
        assert by_index[0]["status"] == "interrupted"
        assert by_index[0]["cleanup"] == "pending"
        assert "cleanup" not in by_index[1]
        assert "stop_requested_at" in _records()["sa-p-wedged"]
        release.set()
        wait_until(lambda: "sa-p-wedged" not in _records(), timeout=5, what="wedged worker exit")
        # The late exit closes the live record and never becomes a second result for the parent.
        assert "sa-p-wedged" not in _records()
        assert late_exits == [0]
        assert len(results) == 2
    finally:
        release.set()
        driver.join(timeout=5)


def _tool_call(cid, name):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}


def test_stopped_child_reports_finished_skipped_and_unknown_calls():
    """Stop lands between two writes while a third call was never acknowledged."""
    messages = [
        {"role": "user", "content": "write three files"},
        {"role": "assistant", "content": "", "tool_calls": [_tool_call("c1", "write_file")]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"bytes_written": 3}'},
        {"role": "assistant", "content": "", "tool_calls": [
            _tool_call("c2", "write_file"), _tool_call("c3", "write_file"), _tool_call("c4", "terminal")]},
        {"role": "tool", "tool_call_id": "c2", "content": "interrupted; effects are unknown",
         "effect_disposition": "unknown"},
        {"role": "tool", "tool_call_id": "c3", "content": "skipped", "effect_disposition": "none"},
        {"role": "assistant", "content": "Operation interrupted."},
    ]
    child = SimpleNamespace(model="m", _delegate_role="leaf")
    schema = _SchemaOutcome(schema=None, valid=None, errors=[], retries=0)
    entry = _build_result_entry(child, {"interrupted": True, "final_response": "Operation interrupted.",
                                        "messages": messages, "api_calls": 2}, 0, 4.0, schema)
    assert entry["status"] == "interrupted"
    # c4 has no result row at all: nothing says whether it ran, so it is unknown, never "skipped".
    assert entry["stop_receipt"] == {"finished": 1, "skipped": 1, "unknown": 2}

    done = _build_result_entry(child, {"completed": True, "final_response": "ok", "messages": messages[:3],
                                       "api_calls": 1}, 0, 1.0, schema)
    assert "stop_receipt" not in done

    # A background unit's completion is how the parent hears about it: the receipt is spelled out there.
    notice = _format_batch_delegation({"goals": ["write three files"], "results": [{**entry, "task_index": 0}]},
                                      "deleg_x", time.time())
    assert "Stop receipt: 1 tool call(s) finished, 1 never started, 2 with an unknown outcome" in notice
    assert "Stopping undid nothing." in notice
