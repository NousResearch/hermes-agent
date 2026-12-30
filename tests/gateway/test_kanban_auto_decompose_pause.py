"""A pause during the gateway's model call must leave Triage untouched (#177201)."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from agent import estop
from gateway import kanban_watchers as watchers
from gateway.kanban_watchers_dispatcher import _KanbanDispatcher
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
