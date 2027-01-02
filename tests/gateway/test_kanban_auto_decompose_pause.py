"""A pause while waiting for the model or the board writer must leave Triage untouched (#177201)."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import AsyncMock

import pytest

from agent import estop
from gateway import kanban_watchers as watchers
from gateway.kanban_watchers_dispatcher import _DispatcherSettings, _KanbanDispatcher
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_decompose
from hermes_cli.kanban_triage.retry import without_deferred


@pytest.mark.parametrize("reply_kind", ["children", "single", "error"])
def test_pause_during_auto_decompose_discards_reply_and_holds_dispatch(tmp_path, monkeypatch, reply_kind):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setattr(estop, "_canonical_root", lambda: tmp_path)
    kb.init_db()
    with kbc.connect_closing() as conn:
        roots = {kb.create_task(conn, title=title, triage=True): title for title in ("first", "second")}

    requests = []
    dispatches = []

    def reply(_action, task_id, **kwargs):
        requests.append(task_id)
        if len(requests) == 1:
            estop.engage()
            if reply_kind == "error":
                return None, "model timed out"
        title = "discarded" if len(requests) == 1 else "fresh"
        graph = {"fanout": True, "tasks": [{"title": title}]}
        single = {"fanout": False, "title": title}
        return json.dumps(graph if reply_kind == "children" else single), ""

    monkeypatch.setattr(kanban_decompose, "_call_aux", reply)
    monkeypatch.setattr(_KanbanDispatcher, "tick_once", lambda self: dispatches.append(True) or [])
    monkeypatch.setattr(watchers.asyncio, "sleep", AsyncMock())
    runner = watchers.GatewayKanbanWatchersMixin()
    runner._kanban_dispatcher_boot = lambda: (dict, kb, {})
    runner._release_kanban_dispatcher_lock = lambda: None

    async def stop_after_tick(interval):
        runner._running = False

    runner._sleep_between_ticks = stop_after_tick

    def tick():
        runner._running = True
        asyncio.run(runner._kanban_dispatcher_watcher())
        with kbc.connect_closing() as conn:
            return kb.list_tasks(conn)

    paused = tick()
    assert {task.id: (task.title, task.status) for task in paused} == {
        tid: (title, "triage") for tid, title in roots.items()
    }
    assert len(requests) == 1
    assert not dispatches

    assert set(without_deferred(list(roots))) == set(roots)
    assert estop.disengage()
    resumed = tick()
    assert len(requests) == 3 and set(requests[1:]) == set(roots)
    assert len(resumed) == (4 if reply_kind == "children" else 2)
    assert sum(task.title == "fresh" for task in resumed) == 2
    assert all(task.status != "triage" for task in resumed)
    assert dispatches == [True]


@pytest.mark.parametrize("reply_kind", ["single", "children", "error", "malformed"])
@pytest.mark.parametrize("change", ["title", "body", "assignee", "none"])
def test_resume_before_reply_only_applies_a_proposal_for_the_same_card(tmp_path, monkeypatch, reply_kind, change):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setattr(estop, "_canonical_root", lambda: tmp_path)
    kb.init_db()
    with kbc.connect_closing() as conn:
        root = kb.create_task(conn, title="original", body="first draft", triage=True)

    prompts = []

    def reply(_action, task_id, **kwargs):
        prompts.append(kwargs["user"])
        if len(prompts) == 1:
            estop.engage()
            with kbc.connect_closing() as conn:
                if change == "assignee":
                    assert kb.assign_task(conn, task_id, "reviewer")
                elif change != "none":
                    assert kb.edit_task(conn, task_id, **{change: "edited"})
            assert estop.disengage()
            if reply_kind == "malformed":
                return [{"text": "not a proposal"}], ""
            if reply_kind == "error":
                return None, "model timed out"
        spec = {"title": "old proposal" if len(prompts) == 1 else "fresh proposal", "body": "spec"}
        return json.dumps({"fanout": True, "tasks": [spec]} if reply_kind == "children" else {"fanout": False, **spec}), ""

    monkeypatch.setattr(kanban_decompose, "_call_aux", reply)
    dispatcher = _KanbanDispatcher(kb, _DispatcherSettings(60.0, None, None, 2, 0, True, None, None))
    applied = dispatcher.auto_decompose_tick(1)
    if change == "none":
        if reply_kind in ("error", "malformed"):
            assert applied == 0 and without_deferred([root]) == []
        else:
            assert applied == 1
        return

    with kbc.connect_closing() as conn:
        tasks = kb.list_tasks(conn)
        assert [(t.id, t.status) for t in tasks] == [(root, "triage")]
        assert not any(e.kind == "auto_decompose_failed" for e in kb.list_events(conn, root))
        task = tasks[0]
        assert getattr(task, change) == ("reviewer" if change == "assignee" else "edited")
    assert applied == 0
    assert dispatcher.auto_decompose_tick(1) == 1
    assert len(prompts) == 2
    if change != "assignee":
        assert "edited" in prompts[1]
    with kbc.connect_closing() as conn:
        assert "fresh proposal" in {task.title for task in kb.list_tasks(conn)}


@pytest.mark.parametrize("reply_kind", ["single", "children", "error", "crash"])
def test_pause_while_waiting_for_the_board_writer(tmp_path, monkeypatch, reply_kind):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setattr(estop, "_canonical_root", lambda: tmp_path)
    kb.init_db()
    with kbc.connect_closing() as conn:
        root = kb.create_task(conn, title="original", triage=True)

    requested, release, writing = Event(), Event(), Event()
    connect = kbc.connect

    def traced_connect(**kwargs):
        conn = connect(**kwargs)
        conn.set_trace_callback(lambda sql: writing.set() if sql == "BEGIN IMMEDIATE" else None)
        return conn

    def reply(*args, **kwargs):
        requested.set()
        assert release.wait(10)
        if reply_kind == "crash":
            raise RuntimeError("unexpected decomposer error")
        if reply_kind == "error":
            return None, "model timed out"
        child = {"title": "stale"}
        return json.dumps({"fanout": True, "tasks": [child]} if reply_kind == "children" else child), ""

    monkeypatch.setattr(kanban_decompose, "_call_aux", reply)
    with kbc.connect_closing() as writer, ThreadPoolExecutor(max_workers=1) as pool:
        attempt = pool.submit(_KanbanDispatcher._decompose_one, kanban_decompose, "default", root)
        assert requested.wait(10)
        monkeypatch.setattr(kbc, "connect", traced_connect)
        # The model returns while another connection owns the write transaction.
        with kb.write_txn(writer):
            release.set()
            assert writing.wait(10)
            estop.engage()
        assert attempt.result(timeout=10) == 0
        assert [(t.id, t.status, t.title) for t in kb.list_tasks(writer)] == [(root, "triage", "original")]
        assert not any(e.kind == "auto_decompose_failed" for e in kb.list_events(writer, root))
    assert estop.disengage()
    assert without_deferred([root]) == [root]
