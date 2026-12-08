"""A scratch directory stays until the worker recorded on the closing run is gone.

``complete_task`` removes the scratch directory immediately after the card
closes. The worker that just closed it is still running in that directory, so
the removal has to wait. The dispatcher tick removes it once that process is
no longer the one named on the run (#161501).
"""

from __future__ import annotations

import argparse
import json
import os
import select
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli import kanban_ops

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _scratch(conn, tid: str) -> Path:
    ws = kb.workspaces_root() / tid
    ws.mkdir(parents=True)
    (ws / "note.txt").write_text("in progress", encoding="utf-8")
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET workspace_kind='scratch', workspace_path=? WHERE id=?",
            (str(ws), tid),
        )
    return ws


def _kinds(conn, tid: str) -> list[str]:
    return [row["kind"] for row in conn.execute(
        "SELECT kind FROM task_events WHERE task_id=? ORDER BY id", (tid,),
    )]


def test_completion_keeps_scratch_while_its_worker_is_alive(conn):
    tid = kb.create_task(conn, title="own card", assignee="coder")
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    ws = _scratch(conn, tid)

    assert kb.complete_task(conn, tid, result="done", expected_run_id=run_id) is True

    assert (ws / "note.txt").read_text(encoding="utf-8") == "in progress"
    assert "workspace_cleanup_deferred_worker" in _kinds(conn, tid)
    assert "workspace_cleanup_finished" not in _kinds(conn, tid)
    run = conn.execute(
        "SELECT worker_pid FROM task_runs WHERE id=?", (run_id,),
    ).fetchone()
    assert run["worker_pid"] == os.getpid()


def test_completion_removes_scratch_when_no_worker_is_alive(conn):
    tid = kb.create_task(conn, title="idle card", assignee="coder")
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    ws = _scratch(conn, tid)

    assert kb.complete_task(conn, tid, result="done") is True

    assert not ws.exists()
    assert "workspace_cleanup_deferred_worker" not in _kinds(conn, tid)


def test_dispatcher_tick_removes_scratch_after_the_worker_exits(conn):
    tid = kb.create_task(conn, title="finishing", assignee="coder")
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    ws = _scratch(conn, tid)
    assert kb.complete_task(conn, tid, result="done", expected_run_id=run_id) is True
    assert ws.is_dir()

    conn.execute(
        "UPDATE task_runs SET worker_pid=? WHERE id=?",
        (2**22 + 9, run_id),
    )
    kbd.reap_terminal_workers(conn)

    assert not ws.exists()
    assert "workspace_cleanup_finished" in _kinds(conn, tid)


def test_failed_removal_is_retried_on_the_next_tick(conn, monkeypatch):
    tid = kb.create_task(conn, title="busy dir", assignee="coder")
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    ws = _scratch(conn, tid)
    assert kb.complete_task(conn, tid, result="done", expected_run_id=run_id) is True
    conn.execute("UPDATE task_runs SET worker_pid=? WHERE id=?", (2**22 + 11, run_id))

    real_rmtree = kbw.shutil.rmtree
    monkeypatch.setattr(kbw.shutil, "rmtree", lambda *_args, **_kwargs: None)
    kbd.reap_terminal_workers(conn)
    assert ws.is_dir()
    assert "workspace_cleanup_finished" not in _kinds(conn, tid)

    monkeypatch.setattr(kbw.shutil, "rmtree", real_rmtree)
    kbd.reap_terminal_workers(conn)
    assert not ws.exists()
    assert "workspace_cleanup_finished" in _kinds(conn, tid)


def test_reopened_deferred_task_keeps_workspace_until_recompleted(conn):
    tid = kb.create_task(conn, title="reopen pending", assignee="coder")
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    ws = _scratch(conn, tid)
    assert kb.complete_task(conn, tid, result="done", expected_run_id=run_id) is True
    assert "workspace_cleanup_deferred_worker" in _kinds(conn, tid)

    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='todo', completed_at=NULL WHERE id=?", (tid,))
    conn.execute("UPDATE task_runs SET worker_pid=? WHERE id=?", (2**22 + 12, run_id))
    kbd.reap_terminal_workers(conn)
    assert ws.is_dir()


def test_reopened_task_can_defer_and_reap_again_on_second_completion(conn):
    tid = kb.create_task(conn, title="reopen cycle", assignee="coder")
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    run1 = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    ws = _scratch(conn, tid)
    assert kb.complete_task(conn, tid, result="first", expected_run_id=run1) is True
    conn.execute("UPDATE task_runs SET worker_pid=? WHERE id=?", (2**22 + 13, run1))
    kbd.reap_terminal_workers(conn)
    assert not ws.exists()

    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='ready', completed_at=NULL WHERE id=?", (tid,))
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    run2 = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    ws2 = _scratch(conn, tid)
    assert kb.complete_task(conn, tid, result="second", expected_run_id=run2) is True
    assert ws2.is_dir()

    conn.execute("UPDATE task_runs SET worker_pid=? WHERE id=?", (2**22 + 14, run2))
    kbd.reap_terminal_workers(conn)
    assert not ws2.exists()
    cleanup_events = [k for k in _kinds(conn, tid) if k.startswith("workspace_cleanup_")]
    assert cleanup_events == [
        "workspace_cleanup_deferred_worker",
        "workspace_cleanup_finished",
        "workspace_cleanup_deferred_worker",
        "workspace_cleanup_finished",
    ]


_BIND_AND_WAIT = (
    "import sys\n"
    "from gateway.session_kanban import bind_worker_context\n"
    "bind_worker_context({'policy': {'source': 'kanban', 'kanban_json': sys.argv[1]}})\n"
    "print('bound', flush=True)\n"
    "input()\n"
)


@pytest.mark.platforms("linux", "macos")
def test_scratch_waits_for_the_bound_interpreter_after_the_submitter_exits(conn):
    """A managed run's agent is the interpreter ``bind_worker_context`` moved into the
    scratch dir, not the submitter on the run row. It can outlive the submitter."""
    tid = kb.create_task(conn, title="managed card", assignee="coder")
    claim = kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    ws = _scratch(conn, tid)
    context = dict(
        db=str(kb.kanban_db_path(board="default")), board="default", task_id=tid, run_id=run_id,
        claim_lock=claim.claim_lock, workspace=str(ws), workspaces_root=str(ws.parent),
        profile="coder", tenant=None, branch=None, goal_mode=False, max_runtime_seconds=None,
    )
    bound = subprocess.Popen(
        [sys.executable, "-c", _BIND_AND_WAIT, json.dumps(context)], cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert select.select([bound.stdout], [], [], 30)[0], "bound interpreter did not start"
        assert bound.stdout.readline().strip() == "bound"
        assert kb.complete_task(conn, tid, result="done", expected_run_id=run_id) is True
        # The submitter exits and the reaper clears it from the run row.
        conn.execute("UPDATE task_runs SET worker_pid=NULL, worker_started_at=NULL WHERE id=?", (run_id,))
        kbd.reap_terminal_workers(conn)
        assert (ws / "note.txt").read_text(encoding="utf-8") == "in progress"
    finally:
        bound.communicate(input="\n", timeout=30)

    kbd.reap_terminal_workers(conn)
    assert not ws.exists()
    assert "workspace_cleanup_finished" in _kinds(conn, tid)


_BOUND_PARENT = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "from gateway.session_kanban import bind_worker_context\n"
    "from hermes_cli import kanban_db as kb, kanban_db_connect as kbc\n"
    "frame = json.loads(sys.argv[1])\n"
    "bind_worker_context({'policy': {'source': 'kanban', 'kanban_json': sys.argv[1]}})\n"
    "with kbc.connect_closing(Path(frame['db'])) as conn:\n"
    "    assert kb.complete_task(conn, frame['task_id'], result='handoff', expected_run_id=frame['run_id'])\n"
    "print(os.getcwd(), flush=True)\n"
    "input()\n"
    "try:\n"
    "    print(os.getcwd(), flush=True)\n"
    "except FileNotFoundError:\n"
    "    print('cwd was removed', flush=True)\n"
)


@pytest.mark.platforms("linux", "macos")
def test_last_child_completion_keeps_a_live_parent_scratch(conn, tmp_path):
    """The parent card is done but its bound interpreter is still in the scratch dir
    when the last child completes."""
    parent = kb.create_task(conn, title="parent", assignee="coder")
    child = kb.create_task(conn, title="child", assignee="coder", parents=[parent],
                           workspace_kind="dir", workspace_path=str(tmp_path))
    claim = kb.claim_task(conn, parent, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, parent)
    ws = _scratch(conn, parent)
    context = dict(
        db=str(kb.kanban_db_path(board="default")), board="default", task_id=parent, run_id=run_id,
        claim_lock=claim.claim_lock, workspace=str(ws), workspaces_root=str(ws.parent),
        profile="coder", tenant=None, branch=None, goal_mode=False, max_runtime_seconds=None,
    )
    bound = subprocess.Popen(
        [sys.executable, "-c", _BOUND_PARENT, json.dumps(context)], cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert select.select([bound.stdout], [], [], 30)[0], "bound parent did not complete"
        assert bound.stdout.readline().strip() == str(ws)
        assert kb.claim_task(conn, child, claimer=kb._claimer_id()) is not None
        assert kb.complete_task(conn, child, result="done", expected_run_id=kb._current_run_id(conn, child))
    finally:
        after, _ = bound.communicate(input="\n", timeout=30)
    assert bound.returncode == 0
    assert after.strip() == str(ws)

    kbd.reap_terminal_workers(conn)
    assert not ws.exists()
    assert _kinds(conn, parent).count("workspace_cleanup_finished") == 1


def test_gc_keeps_an_archived_scratch_while_its_worker_is_alive(conn):
    tid = kb.create_task(conn, title="archived early", assignee="coder")
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    ws = _scratch(conn, tid)
    assert kb.complete_task(conn, tid, result="done", expected_run_id=run_id) is True
    assert kb.archive_task(conn, tid) is True

    gc_args = argparse.Namespace(event_retention_days=0, log_retention_days=0)
    assert kanban_ops._cmd_gc(gc_args) == 0
    assert (ws / "note.txt").read_text(encoding="utf-8") == "in progress"

    conn.execute("UPDATE task_runs SET worker_pid=? WHERE id=?", (2**22 + 15, run_id))
    kbd.reap_terminal_workers(conn)
    assert not ws.exists()


def test_deferred_scratch_reap_cost_does_not_grow_with_event_history(conn):
    tid = kb.create_task(conn, title="old card", assignee="coder")
    assert kb.complete_task(conn, tid, result="done") is True
    steps = 0

    def count_steps():
        nonlocal steps
        steps += 100
        return 0

    def reap_steps():
        nonlocal steps
        steps = 0
        conn.set_progress_handler(count_steps, 100)
        try:
            kbw.reap_deferred_scratch_workspaces(conn)
        finally:
            conn.set_progress_handler(None, 0)
        return steps

    before = reap_steps()
    with kb.write_txn(conn):
        conn.executemany(
            "INSERT INTO task_events(task_id, kind, created_at) VALUES (?, 'commented', 1)",
            [(tid,)] * 5000,
        )
    # Count SQLite VM work. One step per old event would exceed this margin.
    assert reap_steps() <= before + 1000
