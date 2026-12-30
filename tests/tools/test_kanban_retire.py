"""Narrow retirement of disposable cards a worker created.

A dispatcher worker may archive a card only when that same worker created it,
it was marked disposable at creation, it is done, and it has no dependency
edges. Operators keep the general archive. The worker pin is not a general one.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def worker_env(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="worker-test", assignee="test-worker", created_by="test-worker")
        kb.claim_task(conn, tid)
        run_id = kb._current_run_id(conn, tid)
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path()))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
    return tid


def _create_disposable(worker_env, **overrides):
    from tools import kanban_tools as kt

    args = {"title": "probe", "assignee": "probe-role", "disposable": True}
    args.update(overrides)
    out = json.loads(kt._handle_create(args))
    assert "error" not in out, out
    assert out["disposable"] is bool(args["disposable"])
    return out["task_id"]


def _complete(tid: str) -> None:
    conn = kbc.connect()
    try:
        assert kb.complete_task(conn, tid, summary="probe done")
    finally:
        conn.close()


def _status(tid: str) -> str:
    conn = kbc.connect()
    try:
        return kb.get_task(conn, tid).status
    finally:
        conn.close()


def _retire(tid: str) -> dict:
    from tools import kanban_tools as kt

    return json.loads(kt._handle_retire({"task_id": tid}))


def test_worker_retires_disposable_done_card_it_created(worker_env):
    tid = _create_disposable(worker_env)
    _complete(tid)
    out = _retire(tid)
    assert out["ok"] is True
    assert out["outcome"] == "archived"
    assert _status(tid) == "archived"
    again = _retire(tid)
    assert again["outcome"] == "already_archived"
    assert _status(tid) == "archived"


def test_retire_refuses_unmarked_done_card(worker_env):
    tid = _create_disposable(worker_env, disposable=False)
    _complete(tid)
    out = _retire(tid)
    assert "not marked disposable" in out["error"]
    assert _status(tid) == "done"


def test_retire_refuses_disposable_card_that_is_not_done(worker_env):
    tid = _create_disposable(worker_env)
    out = _retire(tid)
    assert "not done" in out["error"]
    assert _status(tid) == "ready"


def test_retire_refuses_when_a_dependency_edge_exists(worker_env):
    tid = _create_disposable(worker_env)
    other = _create_disposable(worker_env, title="other")
    _complete(tid)
    conn = kbc.connect()
    try:
        kb.link_tasks(conn, parent_id=tid, child_id=other)
    finally:
        conn.close()
    out = _retire(tid)
    assert "dependency edge" in out["error"]
    assert _status(tid) == "done"


def test_retire_refuses_a_card_created_by_another_task(worker_env):
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn, title="foreign", assignee="probe-role", created_by="test-worker",
            disposable=True, creator_task_id="t_someone_else",
        )
        assert kb.complete_task(conn, tid, summary="probe done")
    finally:
        conn.close()
    out = _retire(tid)
    assert "not created by this worker's card" in out["error"]
    assert _status(tid) == "done"


def test_retire_refuses_a_card_created_by_another_profile(worker_env):
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn, title="foreign-profile", assignee="probe-role", created_by="other-profile",
            disposable=True, creator_task_id=worker_env,
        )
        assert kb.complete_task(conn, tid, summary="probe done")
    finally:
        conn.close()
    out = _retire(tid)
    assert "not created by this worker" in out["error"]
    assert _status(tid) == "done"


def test_retire_refuses_the_workers_own_card(worker_env):
    out = _retire(worker_env)
    assert "own card" in out["error"]
    assert _status(worker_env) == "running"


def test_retire_refuses_a_different_board_argument(worker_env):
    tid = _create_disposable(worker_env)
    _complete(tid)
    from tools import kanban_tools as kt

    out = json.loads(kt._handle_retire({"task_id": tid, "board": "other-board"}))
    assert "refusing board" in out["error"]
    assert _status(tid) == "done"


def test_retire_without_dispatcher_pin_refuses(worker_env, monkeypatch):
    tid = _create_disposable(worker_env)
    _complete(tid)
    monkeypatch.delenv("HERMES_KANBAN_DB")
    out = _retire(tid)
    assert "HERMES_KANBAN_DB" in out["error"]
    assert _status(tid) == "done"


def test_orchestrator_cannot_use_retire(worker_env, monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK")
    out = _retire("t_anything")
    assert "dispatcher worker" in out["error"]


def _kanban_cmd(argv: list[str]) -> int:
    root = argparse.ArgumentParser(prog="hermes")
    kc.build_parser(root.add_subparsers())
    args = root.parse_args(["kanban", *argv])
    return kc.kanban_command(args)


def test_worker_cli_archive_is_narrow_and_operator_archive_stays_general(worker_env, capsys):
    disposable = _create_disposable(worker_env)
    plain = _create_disposable(worker_env, disposable=False, title="plain")
    _complete(disposable)
    _complete(plain)
    assert _kanban_cmd(["archive", plain]) == 1
    assert _status(plain) == "done"
    err = capsys.readouterr().err
    assert "not marked disposable" in err
    assert _kanban_cmd(["archive", disposable]) == 0
    assert _status(disposable) == "archived"

    os.environ.pop("HERMES_KANBAN_TASK", None)
    assert _kanban_cmd(["archive", plain]) == 0
    assert _status(plain) == "archived"


def test_migration_adds_disposable_default_zero(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    db = home / "kanban.db"
    import sqlite3
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE tasks (id TEXT PRIMARY KEY, title TEXT NOT NULL, status TEXT NOT NULL, "
        "created_at INTEGER NOT NULL)"
    )
    conn.execute(
        "INSERT INTO tasks (id, title, status, created_at) VALUES ('t_old', 'old', 'done', 1)"
    )
    conn.commit()
    conn.close()
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        row = conn.execute("SELECT disposable FROM tasks WHERE id = 't_old'").fetchone()
        assert int(row["disposable"]) == 0
        task = kb.get_task(conn, "t_old")
        assert task.disposable is False
    finally:
        conn.close()


def test_retire_schema_refuses_a_different_board_instead_of_ignoring_it():
    from tools.kanban_tools_schemas import KANBAN_RETIRE_SCHEMA

    description = KANBAN_RETIRE_SCHEMA["parameters"]["properties"]["board"]["description"]
    assert "refused" in description
    assert "Ignored" not in description


def test_retire_is_a_core_tool_and_exposed_to_codex_workers():
    from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS
    from tools.toolsets import _HERMES_CORE_TOOLS

    assert "kanban_retire" in _HERMES_CORE_TOOLS
    assert "kanban_retire" in EXPOSED_TOOLS
