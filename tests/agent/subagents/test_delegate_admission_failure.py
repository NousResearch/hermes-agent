from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from typing import Any

import pytest

from agent.subagents import background, batch as batch_mod, config as config_mod, resumable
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
        self._delegate_claim = (None, f"sa-{i}", "finished", False)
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
        assert all(not getattr(child, "_delegation_unit_id", None) for _, _, child in unit.children)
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
            if outcome == "conflict":
                return {"status": "rejected", "reason": ADMISSION_FAILED, "error": background.ADMISSION_CONFLICT_ERROR}
            return {"status": "rejected", "reason": ADMISSION_FAILED, "error": _ERROR}
        from contextlib import nullcontext
        monkeypatch.setattr(background, "registered_dispatches", lambda *a, **kw: nullcontext(
            lambda did, runner: fake_dispatch(delegation_id=did, runner=runner)))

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
    assert result["error"] == _ERROR
    assert "SYNCHRONOUSLY" not in json.dumps(result)
    if detached_only:
        assert "refused" not in result
    else:
        assert [r["task_index"] for r in result["refused"]] == [0, 1, 2]
        assert all("_child_role" not in r for r in result["refused"])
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


def test_a_conflict_refusal_tells_the_parent_why(harness):
    harness["script"]("conflict")
    batch, *_ = _batch(2)

    result = json.loads(_dispatch_background(batch))

    assert result["reason"] == ADMISSION_FAILED and harness["inline"] == []
    assert result["error"] == background.ADMISSION_CONFLICT_ERROR
    assert {r["error"] for r in result["refused"]} == {background.ADMISSION_CONFLICT_ERROR}


def test_last_unit_collision_prevents_the_whole_split_from_running(harness, monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    batch, parent, children, writers = _batch(3)
    batch.live_deleg_id = "split"
    background._persist_dispatch({"delegation_id": "split-3", "session_key": "original", "dispatched_at": time.time()})
    saved = background.get_durable_delegation("split-3")
    monkeypatch.setattr(background, "_get_executor", lambda n: pytest.fail("submitted a partial call"))
    result = json.loads(_dispatch_background(batch))
    assert result["reason"] == ADMISSION_FAILED and not harness["inline"]
    assert saved is not None and background.get_durable_delegation("split-3") == saved
    assert all(background.get_durable_delegation(f"split-{i}") is None for i in (1, 2))
    for child, writer in zip(children, writers):
        _assert_released(parent, child, writer, harness)


def test_failed_first_submit_withdraws_the_whole_split_before_inline(harness, monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    batch, *_ = _batch(3)
    batch.live_deleg_id = "split"
    ids = [f"split-{i}" for i in (1, 2, 3)]
    snapshots = []

    def snapshot():
        return [did for did in ids if background.get_durable_delegation(did) is not None]

    class Refuse:
        def submit(self, *args):
            snapshots.append(snapshot())
            raise RuntimeError("executor shut down")

    def inline(unit, **kwargs):
        assert all(not getattr(child, "_delegation_unit_id", None) for _, _, child in unit.children)
        snapshots.append(snapshot())
        return {"results": []}

    monkeypatch.setattr(background, "_get_executor", lambda n: Refuse())
    monkeypatch.setattr(batch_mod, "_execute_and_aggregate", inline)
    assert "SYNCHRONOUSLY" in json.loads(_dispatch_background(batch))["note"]
    assert snapshots == [ids, []]
    assert not background.has_live_for_session(parent_session_id=batch.parent_agent.session_id)


def test_a_later_unit_runs_inline_only_after_the_split_registration_closes(harness, monkeypatch):
    events, rounds = [], []

    @contextmanager
    def registration(units, **_kwargs):
        rounds.append([unit["delegation_id"] for unit in units])

        def submit(did, _runner):
            events.append(did)
            if did == "split-2":
                return {"status": "rejected", "error": "Failed to schedule async delegation batch: boom"}
            return {"status": "dispatched", "delegation_id": did}
        yield submit
        events.append("closed")

    def inline(unit, **_kwargs):
        events.append("inline")
        return {"results": [{"task_index": i, "status": "completed"} for i, _, _ in unit.children]}

    monkeypatch.setattr(background, "registered_dispatches", registration)
    monkeypatch.setattr(batch_mod, "_execute_and_aggregate", inline)
    batch, *_ = _batch(3)
    batch.live_deleg_id = "split"

    result = json.loads(_dispatch_background(batch))

    # No unsubmitted sibling stays registered (nor the retirement fence held) while a fallback runs inline, and the
    # sibling after it is registered again only once the fallback ends.
    assert events == ["split-1", "split-2", "closed", "inline", "split-3", "closed"]
    assert rounds == [["split-1", "split-2", "split-3"], ["split-3"]]
    assert [u["delegation_id"] for u in result["units"]] == ["split-1", "split-3"]
    assert [r["task_index"] for r in result["inline_results"]] == [1]


def test_a_failed_withdrawal_runs_the_remaining_units_inline(harness, monkeypatch, tmp_path):
    from concurrent.futures import Future
    from persistence.sqlite.authority.coordination import SQLiteCoordinationRepository

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(background, "_records", {})  # split-1 is accepted and never started
    batch, *_ = _batch(3)
    batch.live_deleg_id = "split"
    submitted, failed = [], []

    class SecondRefused:
        def submit(self, fn):
            submitted.append(fn)
            if len(submitted) == 2:
                raise RuntimeError("executor shut down")
            accepted = Future()
            accepted.set_result(None)  # releases the worker reservation without running the child
            return accepted

    delete = SQLiteCoordinationRepository.delete_unscheduled_delegation

    def delete_once(self, *, delegation_id, registration_id):
        if delegation_id == "split-3" and not failed:
            failed.append(delegation_id)
            raise OSError("disk full")
        return delete(self, delegation_id=delegation_id, registration_id=registration_id)

    monkeypatch.setattr(background, "_get_executor", lambda n: SecondRefused())
    monkeypatch.setattr(SQLiteCoordinationRepository, "delete_unscheduled_delegation", delete_once)

    result = json.loads(_dispatch_background(batch))

    # split-3 keeps its row, so registering it again would refuse it: it runs inline after split-2 instead.
    assert failed == ["split-3"] and background.get_durable_delegation("split-3") is not None
    assert "refused" not in result and len(submitted) == 2
    assert harness["inline"] == [[1], [2]]
    assert [u["delegation_id"] for u in result["units"]] == ["split-1"]
    assert [r["task_index"] for r in result["inline_results"]] == [1, 2]


@pytest.mark.parametrize("detached_only", [False, True])
@pytest.mark.parametrize("count", [1, 3])
def test_retirement_never_offers_background_work(harness, monkeypatch, detached_only, count):
    from hermes_cli.backend_retirement import retirement

    monkeypatch.setattr(retirement, "acquire", lambda: False)
    monkeypatch.setattr(background, "_persist_dispatch", lambda *args: pytest.fail("registered while retiring"))
    batch, _, children, _ = _batch(count, detached_only=detached_only)
    result = json.loads(_dispatch_background(batch))
    if detached_only:
        assert "retiring" in result["error"] and not harness["inline"]
        assert all(child.close_count == 1 for child in children)
    else:
        assert harness["inline"] == [list(range(count))]
        assert "retiring" in result["note"] and "SYNCHRONOUSLY" in result["note"]


def test_capacity_rejection_still_falls_back_inline(harness):
    harness["script"]("scheduler")
    batch, *_ = _batch(1)

    result = json.loads(_dispatch_background(batch))

    assert harness["inline"] == [[0]]
    assert "SYNCHRONOUSLY" in result["note"]


def test_mid_split_admission_failure_keeps_dispatched_units_and_refuses_the_rest(harness, tmp_path):
    from pathlib import Path
    from agent.subagents.live_log import create_live_transcripts

    harness["script"]("ok", "scheduler", "fail")
    batch, parent, children, writers = _batch(4)
    batch.live_home = tmp_path
    batch.live_deleg_id, _, paths = create_live_transcripts(batch.task_list, home=tmp_path)

    result = json.loads(_dispatch_background(batch))

    manifest = json.loads((Path(paths[0]).parent / "manifest.json").read_text(encoding="utf-8"))
    assert not manifest.get("completed")
    assert [t["status"] for t in manifest["tasks"][2:]] == ["error", "error"]
    assert len(harness["dispatches"]) == 3, "the unit after the failed one must never be offered"
    assert harness["inline"] == [[1]]
    assert result["status"] == "dispatched"
    assert result["count"] == 1
    assert result["subagent_ids"] == ["sa-0"]
    assert [u["task_indexes"] for u in result["units"]] == [[0]]
    assert [r["task_index"] for r in result["inline_results"]] == [1]
    assert [r["task_index"] for r in result["refused"]] == [2, 3]
    assert all(r["reason"] == ADMISSION_FAILED and r["error"] == _ERROR for r in result["refused"])
    assert children[0] not in parent._active_children and children[0].close_count == 0
    for i in (2, 3):
        _assert_released(parent, children[i], writers[i], harness)
    assert sorted(p[1] for p in harness["hand_backs"]) == ["sa-2", "sa-3"]
    assert [r["task_index"] for r in harness["telemetry"][0]] == [2, 3]


@pytest.mark.parametrize("promised", [False, True])
def test_refused_manual_continue_returns_only_the_original_promise(harness, promised):
    harness["script"]("fail")
    batch, parent, (child,), _ = _batch(1)
    child._delegate_run_origin = "continue"
    resumable.hold_claim(child, parent, "sa-0", {"state": "resumable", "auto_promised": promised})

    result = json.loads(_dispatch_background(batch))

    assert result["reason"] == ADMISSION_FAILED
    (hand_back,) = harness["hand_backs"]
    assert hand_back[-1] is promised


def test_missing_start_write_alone_does_not_rearm_a_manual_continue(harness):
    child = _Child(0)
    child._delegate_run_origin = "continue"
    child._delegate_durable = {"pending": object()}
    resumable.hold_claim(child, _Parent(), "sa-0", {"state": "resumable", "auto_promised": True})
    assert resumable.release_unstarted(child)
    assert harness["hand_backs"][0][-1] is None
