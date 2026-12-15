"""A stop request is not a stopped worker: the child's receipt says which one it is.

A child stuck in a tool that ignores cancellation keeps its worker thread after the stop is
accepted (and after a parent interrupt abandons it). The live record carries the moment the stop
was requested, the parent's entry marks the worker's cleanup as pending, and the worker exiting
later closes the record without adding a second result. A child that settles after a stop reports
which tool calls finished, which never started and which have an unknown outcome.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

from agent.completion_notices.rendering import _format_batch_delegation
from agent.subagents.batch import _Batch, _run_children_parallel
from agent.subagents.child_run import _ChildRun, _SchemaOutcome, _build_result_entry
from agent.subagents.stop_receipt import CallOutcomeLedger, stop_receipt
from agent.tool_dispatch_helpers import make_tool_result_message, record_call_outcome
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


class _Heartbeat:
    def stop(self):
        pass


def test_stopped_child_stays_live_until_its_abandoned_tool_worker_exits():
    """The child's loop gave up on a tool that ignores the stop and settled; the tool's worker thread runs on.
    Its record stays live as cleanup pending (sibling untouched, cleanup never blocks), and the worker's own
    exit closes the record and the child's resources once, with no second completion."""
    wedged, sibling = _DeafChild("sa-wedged"), _DeafChild("sa-sibling")
    wedged._tool_worker_threads, wedged._tool_worker_threads_lock = {12345}, threading.Lock()
    closed, completions = [], []
    wedged.close = lambda: closed.append(time.time())
    for child in (wedged, sibling):
        _register_subagent({"subagent_id": child._subagent_id, "agent": child, "status": "running",
                            "started_at": time.time()})
    run = _ChildRun(wedged, SimpleNamespace(), 0, "task", "sa-wedged", lambda *a, **k: completions.append(a))
    try:
        assert interrupt_subagent("sa-wedged") is True
        stop_at = _records()["sa-wedged"]["stop_requested_at"]
        assert "stop_requested_at" not in _records()["sa-sibling"] and sibling._interrupt_requested is False
        began = time.monotonic()
        run.cleanup(heartbeat=_Heartbeat(), child_pool=None, leased_cred_id=None, close_deferred=False)
        assert time.monotonic() - began < 2, "cleanup blocked on the wedged worker"
        held = _records()["sa-wedged"]
        assert held["cleanup"] == "pending" and held["stop_requested_at"] == stop_at
        assert closed == [] and set(_records()) == {"sa-wedged", "sa-sibling"}
        with wedged._tool_worker_threads_lock:
            wedged._tool_worker_threads.clear()  # the deaf tool finally returns
        wait_until(lambda: "sa-wedged" not in _records(), timeout=5, what="late cleanup")
        wait_until(lambda: closed, timeout=5, what="child close after worker exit")
        assert set(_records()) == {"sa-sibling"} and len(closed) == 1 and completions == []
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


def test_desktop_roster_row_carries_the_stop_and_pending_cleanup():
    """The canonical Desktop roster (``subagent.list`` on the gateway) projects the same stop facts as the TUI
    one, so a poll never reads a settled child whose worker is still alive as plain running."""
    from gateway.session_ancillary import subagent_row

    row = subagent_row({"subagent_id": "sa-1", "status": "running", "stop_requested_at": 12.5, "cleanup": "pending"})
    assert row["stop_requested_at"] == 12.5 and row["cleanup"] == "pending"


def _tool_call(cid, name, arguments="{}"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_stopped_child_receipt_separates_success_error_skipped_and_unknown():
    """Stop lands between two writes while a later call was never acknowledged. A write that returned an
    error is not counted as done, and every count names the calls behind it."""
    messages = [
        {"role": "user", "content": "write four files"},
        {"role": "assistant", "content": "", "tool_calls": [_tool_call("c1", "write_file", '{"path": "a.txt"}')]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"bytes_written": 3}'},
        {"role": "assistant", "content": "", "tool_calls": [_tool_call("c0", "write_file", '{"path": "ro.txt"}')]},
        {"role": "tool", "tool_call_id": "c0", "content": '{"error": "Permission denied: ro.txt"}'},
        # A tool's own failure report without an "error" key is still a failure, never "succeeded".
        {"role": "assistant", "content": "", "tool_calls": [_tool_call("c5", "terminal", '{"command": "make"}'),
                                                            _tool_call("c6", "write_file", '{"path": "c.txt"}')]},
        {"role": "tool", "tool_call_id": "c5", "content": '{"output": "", "exit_code": 1}'},
        {"role": "tool", "tool_call_id": "c6", "content": '{"success": false, "message": "disk full"}'},
        {"role": "assistant", "content": "", "tool_calls": [
            _tool_call("c2", "write_file", '{"path": "b.txt"}'), _tool_call("c3", "write_file"),
            _tool_call("c4", "terminal"),
            # A deferred tool run through the bridge is named by the tool it ran, with that tool's target.
            _tool_call("c7", "tool_call", '{"calls": [{"name": "archive_put", "arguments": {"path": "x.zip"}}]}')]},
        {"role": "tool", "tool_call_id": "c2", "content": "interrupted; effects are unknown",
         "effect_disposition": "unknown"},
        {"role": "tool", "tool_call_id": "c3", "content": "skipped", "effect_disposition": "none"},
        {"role": "assistant", "content": "Operation interrupted."},
    ]
    child = SimpleNamespace(model="m", _delegate_role="leaf")
    schema = _SchemaOutcome(schema=None, valid=None, errors=[], retries=0)
    entry = _build_result_entry(child, {"interrupted": True, "final_response": "Operation interrupted.",
                                        "messages": messages, "api_calls": 2}, 0, 4.0, schema)
    receipt = entry["stop_receipt"]
    # c4 has no result row at all: nothing says whether it ran, so it is unknown, never "skipped".
    assert {k: receipt[k] for k in ("succeeded", "failed", "skipped", "unknown")} == {
        "succeeded": 1, "failed": 3, "skipped": 1, "unknown": 3}
    assert [(c["call_id"], c["outcome"]) for c in receipt["calls"]] == [
        ("c1", "succeeded"), ("c0", "failed"), ("c5", "failed"), ("c6", "failed"), ("c2", "unknown"),
        ("c3", "skipped"), ("c4", "unknown"), ("c7", "unknown")]
    assert receipt["calls"][0]["tool"] == "write_file" and receipt["calls"][0]["target"] == "a.txt"
    assert receipt["calls"][-1]["tool"] == "archive_put" and receipt["calls"][-1]["target"] == "x.zip"

    done = _build_result_entry(child, {"completed": True, "final_response": "ok", "messages": messages[:3],
                                       "api_calls": 1}, 0, 1.0, schema)
    assert "stop_receipt" not in done

    # The stored completion notice is the durable receipt the parent (and a reopened chat) reads.
    notice = _format_batch_delegation({"goals": ["write four files"], "results": [{**entry, "task_index": 0}]},
                                      "deleg_x", time.time())
    assert "Stop receipt: 1 succeeded, 3 failed, 1 never started, 3 unknown" in notice
    assert "succeeded: write_file (a.txt)" in notice
    assert "failed: write_file (ro.txt), terminal, write_file (c.txt)" in notice
    assert "unknown: write_file (b.txt), terminal, archive_put (x.zip)" in notice
    assert "Stopping undid nothing" in notice


def test_stopped_bridge_batch_counts_each_connector_call_by_its_indexed_result():
    """One deferred-tool batch whose first call ran, whose second was cut off by the stop before it was made,
    and whose third never got a reply: three receipt lines, each with its own target and the id it ran under."""
    from tools.connectors.gateway.merge import assemble_results

    batch = {"calls": [{"name": "connectors__docs__put", "arguments": {"path": "one.md"}},
                       {"name": "connectors__docs__put", "arguments": {"path": "two.md"}},
                       {"name": "connectors__tickets__create", "arguments": {"path": "three"}}]}
    content = assemble_results(3, [
        {"index": 0, "name": "connectors__docs__put", "response": {"id": "d1"}},
        {"index": 1, "name": "connectors__docs__put", "error": {"code": "INTERRUPTED", "message": "Stopped by the user"}},
    ])
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [_tool_call("b1", "tool_call", json.dumps(batch))]},
        {"role": "tool", "tool_call_id": "b1", "content": json.dumps(content)},
    ]
    receipt = stop_receipt(messages)
    assert {k: receipt[k] for k in ("succeeded", "failed", "skipped", "unknown")} == {
        "succeeded": 1, "failed": 0, "skipped": 1, "unknown": 1}
    assert [(c["tool"], c.get("target"), c["outcome"], c["call_id"]) for c in receipt["calls"]] == [
        ("connectors__docs__put", "one.md", "succeeded", "b1#0"), ("connectors__docs__put", "two.md", "skipped", "b1#1"),
        ("connectors__tickets__create", "three", "unknown", "b1#2")]


def test_receipt_reads_outcomes_recorded_at_result_time_not_the_rewritten_transcript():
    """The transcript is not a record of outcomes: a browser error row is wrapped in untrusted-data delimiters and a
    compression replaces earlier rows with prose. Outcomes recorded as each result row was built survive both; a
    local deferred call keeps its own id and raw reply (an unindexed ``results`` list is its data, not a batch);
    ``calls`` given as a JSON string still name the tool that ran; older calls past the cap are counted as omitted."""
    child = SimpleNamespace(_call_outcome_recorder=CallOutcomeLedger())
    browser_error = json.dumps({"success": False, "error": "Navigation failed: net::ERR_NAME_NOT_RESOLVED " + "x" * 40})
    row = make_tool_result_message("browser_navigate", browser_error, "w1")
    assert "untrusted_tool_result" in row["content"]  # what the transcript holds is not the tool's raw report
    record_call_outcome(child, "w1", "browser_navigate", {"url": "https://nx.invalid"}, browser_error, failed=False)
    for i in range(22):  # earlier work a compression later folds into prose
        record_call_outcome(child, f"e{i}", "write_file", {"path": f"f{i}.txt"}, '{"bytes_written": 1}', failed=False)
    local = json.dumps({"calls": json.dumps([{"name": "web_extract", "arguments": {"urls": ["https://a.invalid"]}}])})
    record_call_outcome(child, "d1", "tool_call", local, json.dumps({"results": [{"url": "https://a.invalid"}]}),
                        failed=False)
    compressed = [{"role": "user", "content": "[CONTEXT COMPACTION] earlier turns summarized"},
                  {"role": "assistant", "content": "", "tool_calls": [_tool_call("d1", "tool_call", local)]},
                  {"role": "tool", "tool_call_id": "d1", "content": "{}"}]
    receipt = stop_receipt(compressed, child._call_outcome_recorder)
    assert {k: receipt[k] for k in ("succeeded", "failed", "skipped", "unknown")} == {
        "succeeded": 23, "failed": 1, "skipped": 0, "unknown": 0}
    assert receipt["omitted"] == 4 and len(receipt["calls"]) == 20
    assert receipt["calls"][-1] == {"tool": "web_extract", "outcome": "succeeded", "call_id": "d1",
                                    "target": "https://a.invalid"} or receipt["calls"][-1]["call_id"] == "d1"
    assert receipt["calls"][-1]["tool"] == "web_extract" and receipt["calls"][-1]["outcome"] == "succeeded"
    notice = _format_batch_delegation({"goals": ["g"], "results": [{"task_index": 0, "status": "interrupted",
                                                                    "stop_receipt": receipt}]}, "deleg_y", time.time())
    assert "4 earlier call(s) counted above but not listed" in notice


def test_late_cleanup_closes_the_child_inside_its_own_profile(tmp_path):
    """A profile-routed child whose stopped tool worker outlives its run is closed by an off-turn watcher; that
    teardown (``child.close()``, Relay scope) must run as the child's profile, never the parent's."""
    from hermes_constants import get_hermes_home, hermes_home_key

    home = tmp_path / "profiles" / "worker"
    home.mkdir(parents=True)
    wedged = _DeafChild("sa-prof")
    wedged._delegate_profile_home = str(home)
    wedged._tool_worker_threads, wedged._tool_worker_threads_lock = {1}, threading.Lock()
    seen = []
    wedged.close = lambda: seen.append(hermes_home_key(get_hermes_home()))
    _register_subagent({"subagent_id": "sa-prof", "agent": wedged, "status": "running", "started_at": time.time()})
    run = _ChildRun(wedged, SimpleNamespace(), 0, "task", "sa-prof", lambda *a, **k: None)
    try:
        run.cleanup(heartbeat=_Heartbeat(), child_pool=None, leased_cred_id=None, close_deferred=False)
        assert hermes_home_key(get_hermes_home()) != hermes_home_key(home)
        with wedged._tool_worker_threads_lock:
            wedged._tool_worker_threads.clear()
        wait_until(lambda: seen, timeout=5, what="late close")
        assert seen == [hermes_home_key(home)]
    finally:
        _unregister_subagent("sa-prof", agent=wedged)
