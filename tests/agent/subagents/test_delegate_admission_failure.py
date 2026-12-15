"""A background call whose durable dispatch record cannot be written starts no runner: the failed unit and every
later one are refused (never run inline), already-dispatched units keep their handles, and each unstarted child's
resources (parent registration, resume claim, live transcript, telemetry) are released."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest

from agent.subagents import background, batch as batch_mod, config as config_mod, continuation, resumable
from agent.subagents.background import ADMISSION_FAILED, ADMISSION_ERROR as _ERROR
from agent.subagents.batch import _Batch, _dispatch_background


class _Parent:
    def __init__(self):
        self.session_id = "admission-parent"
        self._active_children = []
        self._active_children_lock = threading.Lock()
        self._interrupt_requested = False


class _Child:
    def __init__(self, i):
        self.model = "test-model"
        self._subagent_id = f"sa-{i}"
        self._delegate_role = "leaf"
        self._delegate_claim = (None, f"sa-{i}", "finished")
        self.close_count = 0

    def close(self):
        self.close_count += 1


class _Writer:
    path = None

    def __init__(self):
        self.finalized = []

    def finalize(self, entry):
        self.finalized.append(entry)


@pytest.fixture
def harness(monkeypatch):
    state: dict[str, Any] = {"dispatches": [], "hand_backs": [], "telemetry": [], "inline": []}
    monkeypatch.setattr(batch_mod, "_resolve_async_wake_sid", lambda *_a, **_k: "")
    monkeypatch.setattr(batch_mod, "_resolve_async_session_key", lambda _p, origin: ("session-key", origin))
    monkeypatch.setattr(batch_mod, "_get_max_async_children", lambda: 3)
    monkeypatch.setattr(config_mod, "_get_independent_completions", lambda: True)
    monkeypatch.setattr(resumable, "_hand_back_pending", lambda pending: state["hand_backs"].append(pending) or True)
    monkeypatch.setattr(batch_mod, "finish_delegation_unit",
                        lambda _key, results, *, background: state["telemetry"].append(list(results)))

    def run_child(_self, *_args):
        raise AssertionError("an admission-refused unit must never run, not even inline")

    monkeypatch.setattr(_Batch, "run_child", run_child)

    def execute_inline(unit, **_kwargs):
        state["inline"].append([i for i, _, _ in unit.children])
        return {"results": [{"task_index": i, "status": "completed"} for i, _, _ in unit.children]}

    monkeypatch.setattr(batch_mod, "_execute_and_aggregate", execute_inline)

    def script(*outcomes):
        def fake_dispatch(**kwargs):
            outcome = outcomes[len(state["dispatches"])]
            state["dispatches"].append(kwargs)
            if outcome == "ok":
                return {"status": "dispatched", "delegation_id": kwargs["delegation_id"]}
            if outcome == "scheduler":
                return {"status": "rejected", "error": "Failed to schedule async delegation batch: boom"}
            return {"status": "rejected", "reason": ADMISSION_FAILED, "error": _ERROR}
        monkeypatch.setattr(background, "dispatch_async_delegation_batch", fake_dispatch)

    state["script"] = script
    return state


def _batch(n, *, detached_only=False):
    parent = _Parent()
    tasks = [{"goal": f"task {i}"} for i in range(n)]
    children = [_Child(i) for i in range(n)]
    parent._active_children.extend(children)
    writers = [_Writer() for _ in range(n)]
    return _Batch(
        task_list=tasks, children=[(i, tasks[i], c) for i, c in enumerate(children)], parent_agent=parent,
        creds={"model": "test-model"}, context=None, top_role="leaf", max_children=n, live_deleg_id=None,
        live_writers=writers, live_paths=[], origin_wake_sid="", origin_ui_session_id="",
        origin_owner_transport=None, origin_owner_session_record=None, origin_session_history_delivery=False,
        overall_start=time.monotonic(), detached_only=detached_only,
    ), parent, children, writers


def _assert_released(parent, child, writer, harness):
    assert child not in parent._active_children
    assert child.close_count == 1
    assert child._delegate_claim is None
    assert writer.finalized and writer.finalized[-1]["reason"] == ADMISSION_FAILED


@pytest.mark.parametrize("detached_only", [False, True])
def test_first_unit_admission_failure_refuses_whole_call(harness, detached_only, tmp_path):
    from pathlib import Path
    from agent.subagents.live_log import create_live_transcripts

    harness["script"]("fail")
    batch, parent, children, writers = _batch(3, detached_only=detached_only)
    batch.live_home = tmp_path
    batch.live_deleg_id, _, paths = create_live_transcripts(batch.task_list, home=tmp_path)

    result = json.loads(_dispatch_background(batch))

    manifest = json.loads((Path(paths[0]).parent / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["completed"] and all(t["status"] == "error" for t in manifest["tasks"])

    assert len(harness["dispatches"]) == 1, "later units must not be offered after an admission failure"
    assert harness["inline"] == []
    assert result["status"] == "rejected" and result["reason"] == ADMISSION_FAILED
    assert result["error"] == _ERROR  # verbatim: the automatic scheduler classifies by it
    assert "SYNCHRONOUSLY" not in json.dumps(result)
    if not detached_only:
        assert [r["task_index"] for r in result["refused"]] == [0, 1, 2]
    for child, writer in zip(children, writers):
        _assert_released(parent, child, writer, harness)
    # An automatic continue keeps its claim: the scheduler refunds the attempt against the still-claimed row.
    assert sorted(p[1] for p in harness["hand_backs"]) == ([] if detached_only else ["sa-0", "sa-1", "sa-2"])
    assert [r["task_index"] for r in harness["telemetry"][0]] == [0, 1, 2]


def test_a_refused_automatic_continue_hands_back_only_a_recorded_stop(harness):
    harness["script"]("fail")
    batch, _parent, (child,), _ = _batch(1, detached_only=True)
    child._delegate_run_origin, child._delegate_stop_requested = "auto", True

    _dispatch_background(batch)

    assert [(p[1], p[2]) for p in harness["hand_backs"]] == [("sa-0", "stopped")]


def test_capacity_rejection_still_falls_back_inline(harness):
    harness["script"]("scheduler")
    batch, *_ = _batch(1)

    result = json.loads(_dispatch_background(batch))

    assert harness["inline"] == [[0]]
    assert "SYNCHRONOUSLY" in result["note"]


def test_mid_split_admission_failure_keeps_dispatched_units_and_refuses_the_rest(harness):
    harness["script"]("ok", "scheduler", "fail")
    batch, parent, children, writers = _batch(4)

    result = json.loads(_dispatch_background(batch))

    assert len(harness["dispatches"]) == 3, "the unit after the failed one must never be offered"
    assert harness["inline"] == [[1]]  # an ordinary scheduler rejection before the failure still runs inline
    assert result["status"] == "dispatched"
    assert result["count"] == 1
    assert result["subagent_ids"] == ["sa-0"]
    assert [u["task_indexes"] for u in result["units"]] == [[0]]
    assert [r["task_index"] for r in result["inline_results"]] == [1]
    assert [r["task_index"] for r in result["refused"]] == [2, 3]
    assert all(r["reason"] == ADMISSION_FAILED and r["error"] == _ERROR for r in result["refused"])
    assert children[0] not in parent._active_children and children[0].close_count == 0  # detached, still owned
    for i in (2, 3):
        _assert_released(parent, children[i], writers[i], harness)
    assert sorted(p[1] for p in harness["hand_backs"]) == ["sa-2", "sa-3"]
    assert [r["task_index"] for r in harness["telemetry"][0]] == [2, 3]


def test_manual_continue_admission_refusal_returns_the_in_memory_spec(monkeypatch):
    spec, record = {"route": object()}, {"state": "finished"}
    refusal = json.dumps({"error": _ERROR, "status": "rejected", "reason": ADMISSION_FAILED})
    released, durable_releases = [], []
    monkeypatch.setattr(continuation, "_refusal", lambda _p: None)
    monkeypatch.setattr(continuation, "_claim", lambda _sid, _p, _auto: (spec, record, None))
    monkeypatch.setattr(continuation, "_start", lambda *_a, **_k: (refusal, None))
    monkeypatch.setattr(continuation, "_release_resume", lambda sid, s: released.append((sid, s)))
    monkeypatch.setattr(resumable, "release", lambda *a: durable_releases.append(a))

    out = continuation.continue_subagent("sa-1", "next step", _Parent(), background=True)

    assert out == refusal
    assert released == [("sa-1", spec)]
    assert durable_releases == []  # the batch's unstarted-child release already handed the durable claim back
