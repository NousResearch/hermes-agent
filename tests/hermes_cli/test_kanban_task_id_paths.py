"""Tests ensuring kanban task ids stay a single path component at every sink.

Covers the shared ``task_path_segment`` helper, pre-existing database rows on
attachment, worker-log, scratch-workspace, and worktree paths, dispatcher
continuation past a refused task, operator cleanup (list/get/archive/delete/gc),
and dashboard/CLI error handling.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli import kanban_ops
from hermes_cli.kanban_worker_log import open_task_worker_log


@pytest.fixture
def kanban_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated kanban home with a ``default`` profile directory."""
    home = tmp_path / "home"
    (home / "profiles" / "default").mkdir(parents=True)
    (home / "profiles" / "default" / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    for var in (
        "HERMES_KANBAN_DB",
        "HERMES_KANBAN_WORKSPACES_ROOT",
        "HERMES_KANBAN_ATTACHMENTS_ROOT",
        "HERMES_KANBAN_BOARD",
        "HERMES_KANBAN_TASK",
    ):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb.create_board("alpha", name="Alpha")
    return home


def _insert_raw_task(
    conn,
    task_id: str,
    *,
    title: str = "raw",
    status: str = "ready",
    priority: int = 0,
    assignee: str | None = "default",
    workspace_kind: str = "scratch",
    workspace_path: str | None = None,
    branch_name: str | None = None,
) -> None:
    with kb.write_txn(conn):
        conn.execute(
            "INSERT INTO tasks "
            "(id, title, status, priority, assignee, workspace_kind, workspace_path, branch_name, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (task_id, title, status, priority, assignee, workspace_kind, workspace_path, branch_name, int(time.time())),
        )


def _git(*args: str, cwd: Path) -> None:
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, f"git {' '.join(args)} failed: {res.stderr}"


def _init_repo(repo: Path) -> Path:
    repo.mkdir(parents=True)
    _git("init", cwd=repo)
    _git("config", "user.name", "Test User", cwd=repo)
    _git("config", "user.email", "test@example.com", cwd=repo)
    _git("config", "commit.gpgsign", "false", cwd=repo)
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    _git("add", "README.md", cwd=repo)
    _git("commit", "-m", "init", cwd=repo)
    return repo


def _load_plugin_client() -> TestClient:
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("hermes_kanban_task_id_paths_api", plugin_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    app = FastAPI()
    app.include_router(mod.router)
    return TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# 1. Helper rule (imports the new symbol inside the test so other tests still run on base)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("valid_id", [
    "t_0123abcd",
    "a",
    "A_1",
    "_leading_underscore",
    "task-1.v2",
    "a" * 128,
])
def test_task_path_segment_accepts_plain_ids(valid_id: str) -> None:
    from hermes_cli.kanban_constants import task_path_segment

    assert task_path_segment(valid_id) == valid_id


@pytest.mark.parametrize("bad_id", [
    "",
    ".",
    "..",
    "../up",
    "a/../b",
    "a/b",
    "a\\b",
    "/abs/path",
    "C:\\win",
    "C:drive",
    ".hidden",
    "-leading-dash",
    "a\x00b",
    "t_12345678\n",
    "a" * 129,
    "has space",
])
def test_task_path_segment_rejects_non_segment_ids(bad_id: str) -> None:
    from hermes_cli.kanban_constants import task_path_segment

    with pytest.raises(ValueError, match="single path component"):
        task_path_segment(bad_id)


# ---------------------------------------------------------------------------
# 2. Pre-existing rows at every per-task filesystem sink
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["abs", "rel"])
def test_sinks_refuse_preexisting_non_segment_task_id(kanban_env: Path, tmp_path: Path, form: str) -> None:
    outside = tmp_path / f"outside-{form}"
    target_stem = outside / "nested" / "card"
    if form == "abs":
        bad_id = str(target_stem)
        att_id = str(target_stem)
        log_id = str(target_stem)
        ws_id = str(target_stem)
    else:
        bad_id = os.path.relpath(target_stem, kb.attachments_root("alpha"))
        att_id = bad_id
        log_id = os.path.relpath(target_stem, kb.worker_logs_dir("alpha"))
        ws_id = os.path.relpath(target_stem, kb.workspaces_root("alpha"))

    existing_log = tmp_path / f"readable-{form}.log"
    existing_log.write_text("outside log text\n", encoding="utf-8")
    read_id = (
        str(existing_log.with_suffix(""))
        if form == "abs"
        else os.path.relpath(existing_log.with_suffix(""), kb.worker_logs_dir("alpha"))
    )

    with kbc.connect_closing(board="alpha") as conn:
        for tid in dict.fromkeys((att_id, log_id, ws_id, read_id)):
            _insert_raw_task(conn, tid)

        with pytest.raises(ValueError):
            kb.task_attachments_dir(att_id, board="alpha")
        with pytest.raises(ValueError):
            kb.store_attachment_bytes(conn, att_id, "note.txt", b"data", board="alpha")

        with pytest.raises(ValueError):
            kb.worker_log_path(log_id, board="alpha")
        log_task = kb.get_task(conn, log_id)
        assert log_task is not None
        with pytest.raises(ValueError):
            open_task_worker_log(log_task, board="alpha")
        assert kb.read_worker_log(read_id, board="alpha") is None

        ws_task = kb.get_task(conn, ws_id)
        assert ws_task is not None
        with pytest.raises(ValueError):
            kbw.resolve_workspace(ws_task, board="alpha")

    assert not outside.exists()


@pytest.mark.parametrize("form", ["abs", "rel"])
def test_worktree_joins_refuse_without_creating_parent_dirs(kanban_env: Path, tmp_path: Path, form: str) -> None:
    repo = _init_repo(tmp_path / f"repo-{form}")
    outside_wt = tmp_path / f"outside-wt-{form}" / "missing-parent" / "leaf"
    outside_fb = tmp_path / f"outside-fb-{form}" / "missing-parent" / "leaf"
    wt_root = repo / ".worktrees"

    wt_id = str(outside_wt) if form == "abs" else os.path.relpath(outside_wt, wt_root)
    fb_id = str(outside_fb) if form == "abs" else os.path.relpath(outside_fb, wt_root)

    with pytest.raises(ValueError):
        kbw._anchored_worktree(repo, wt_id, "wt/safe-branch")
    assert not outside_wt.parent.parent.exists()

    # Fallback worktree join when task.workspace_path points at a linked worktree on another branch.
    occupied = wt_root / "occupied"
    _git("worktree", "add", "-b", "wt/other", str(occupied), "HEAD", cwd=repo)
    with kbc.connect_closing(board="alpha") as conn:
        _insert_raw_task(
            conn,
            fb_id,
            workspace_kind="worktree",
            workspace_path=str(occupied),
            branch_name="wt/safe-fallback",
        )
        fb_task = kb.get_task(conn, fb_id)
        assert fb_task is not None
        with pytest.raises(ValueError):
            kbw._resolve_worktree_workspace(fb_task, board="alpha")
    assert not outside_fb.parent.parent.exists()


def test_dashboard_log_route_returns_400_for_non_segment_id(kanban_env: Path) -> None:
    with kbc.connect_closing(board="alpha") as conn:
        _insert_raw_task(conn, ".hidden-task")
    client = _load_plugin_client()
    resp = client.get("/tasks/.hidden-task/log", params={"board": "alpha"})
    assert resp.status_code == 400


def test_cli_attach_and_log_return_clean_errors_for_non_segment_id(kanban_env: Path, tmp_path: Path) -> None:
    import argparse
    from hermes_cli.kanban import kanban_command
    from hermes_cli.kanban_parser import build_parser

    outside = tmp_path / "cli-outside"
    sample = tmp_path / "sample.txt"
    sample.write_text("hi", encoding="utf-8")

    parser = argparse.ArgumentParser(prog="hermes")
    build_parser(parser.add_subparsers(dest="cmd"))
    attach_args = parser.parse_args(["kanban", "--board", "alpha", "attach", str(outside), str(sample)])
    assert kanban_command(attach_args) != 0
    assert not outside.exists()

    outside_log = tmp_path / "cli-outside-log.log"
    outside_log.write_text("outside\n", encoding="utf-8")
    log_args = parser.parse_args(["kanban", "--board", "alpha", "log", str(outside_log.with_suffix(""))])
    assert kanban_command(log_args) != 0


# ---------------------------------------------------------------------------
# 3. Dispatcher continuation and cleanup of pre-existing rows
# ---------------------------------------------------------------------------


def test_dispatcher_records_refusal_and_continues(kanban_env: Path, tmp_path: Path) -> None:
    outside = tmp_path / "dispatch-outside"
    bad_id = str(outside)
    spawned: list[str] = []

    def _record_spawn(task, workspace, *, board=None):
        spawned.append(task.id)
        return 4242

    with kbc.connect_closing(board="alpha") as conn:
        _insert_raw_task(conn, bad_id, title="bad", status="ready", priority=10, assignee="default")
        good_id = kb.create_task(conn, title="good", priority=1, assignee="default")
        result = kbd.dispatch_once(conn, board="alpha", spawn_fn=_record_spawn, failure_limit=2)
        bad_task = kb.get_task(conn, bad_id)

    assert not outside.exists()
    assert spawned == [good_id]
    assert [s[0] for s in result.spawned] == [good_id]
    assert bad_task is not None
    assert bad_task.claim_lock is None
    assert bad_task.consecutive_failures == 1
    assert bad_task.last_failure_error and "workspace:" in bad_task.last_failure_error


@pytest.mark.parametrize("log_offset", [None, 0])
def test_dispatcher_continues_past_rate_limited_non_segment_id(
    kanban_env: Path, tmp_path: Path, log_offset: int | None,
) -> None:
    """The rate-limit hold reads the last run's log; an id with no log path must not end the tick."""
    bad_id = str(tmp_path / "rate-limited-outside")
    ended_at = int(time.time()) - 10
    spawned: list[str] = []

    def _record_spawn(task, workspace, *, board=None):
        spawned.append(task.id)
        return 4242

    with kbc.connect_closing(board="alpha") as conn:
        _insert_raw_task(conn, bad_id, title="bad", priority=10)
        with kb.write_txn(conn):
            run_id = conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at) "
                "VALUES (?, 'default', 'rate_limited', 'rate_limited', ?, ?)",
                (bad_id, ended_at - 10, ended_at),
            ).lastrowid
            if log_offset is not None:
                kb._append_event(conn, bad_id, "spawned", {"log_offset": log_offset}, run_id=run_id)
        good_id = kb.create_task(conn, title="good", priority=1, assignee="default")
        result = kbd.dispatch_once(conn, board="alpha", spawn_fn=_record_spawn)

    assert (bad_id, "rate_limit_cooldown") in result.respawn_guarded
    assert spawned == [good_id]


def test_preservation_cleanup_works_for_non_segment_ids(kanban_env: Path, tmp_path: Path) -> None:
    """Preservation guard: passes on base by design.

    Listing, reading, archiving, and deleting rows with non-segment ids must
    keep working so an operator can clean up a pre-existing board.
    """
    bad_archive = str(tmp_path / "archive-me")
    bad_delete = str(tmp_path / "delete-me")
    with kbc.connect_closing(board="alpha") as conn:
        _insert_raw_task(conn, bad_archive, title="archive-me", status="todo")  # ready is protected
        _insert_raw_task(conn, bad_delete, title="delete-me", status="ready")

        listed_ids = {t.id for t in kb.list_tasks(conn)}
        assert {bad_archive, bad_delete}.issubset(listed_ids)
        assert kb.get_task(conn, bad_archive) is not None

        assert kb.archive_task(conn, bad_archive) is True
        archived = kb.get_task(conn, bad_archive)
        assert archived is not None and archived.status == "archived"
        assert kb.delete_archived_task(conn, bad_archive) is True
        assert kb.get_task(conn, bad_archive) is None

        assert kb.delete_task(conn, bad_delete) is True
        assert kb.get_task(conn, bad_delete) is None


def test_preservation_minted_id_passes_every_sink(kanban_env: Path) -> None:
    """Preservation guard: passes on base by design."""
    with kbc.connect_closing(board="alpha") as conn:
        tid = kb.create_task(conn, title="normal", assignee="default")
        task = kb.get_task(conn, tid)
        assert task is not None
        assert kb.task_attachments_dir(tid, board="alpha") == kb.attachments_root("alpha") / tid
        assert kb.worker_log_path(tid, board="alpha") == kb.worker_logs_dir("alpha") / f"{tid}.log"
        ws = kbw.resolve_workspace(task, board="alpha")
        assert ws == kb.workspaces_root("alpha") / tid
        assert ws.is_dir()


# ---------------------------------------------------------------------------
# 4. ``kanban gc`` on archived scratch rows that never recorded a workspace path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["relative", "absolute", "space", "leading-dot"])
def test_gc_skips_archived_scratch_row_with_non_segment_id(
    kanban_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], form: str
) -> None:
    kb.create_board("beta", name="Beta")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "alpha")
    alpha_root = kb.workspaces_root()
    beta_live = kb.workspaces_root("beta") / "t_live"
    bad_id, kept = {
        "relative": ("../../beta/workspaces/t_live", beta_live),
        "absolute": (str(beta_live), beta_live),
        "space": ("Project 1", alpha_root / "Project 1"),
        "leading-dot": (".hidden", alpha_root / ".hidden"),
    }[form]
    collected = alpha_root / "t_0123abcd"
    for directory in (kept, collected):
        directory.mkdir(parents=True)
        (directory / "work.txt").write_text("work", encoding="utf-8")
    assert (alpha_root / bad_id).resolve() == kept.resolve()

    with kbc.connect_closing() as conn:
        # The skipped row comes first, so the valid one proves the sweep continues.
        _insert_raw_task(conn, bad_id, status="archived")
        _insert_raw_task(conn, collected.name, status="archived")

    assert kanban_ops._cmd_gc(argparse.Namespace(event_retention_days=0, log_retention_days=0)) == 0
    assert (kept / "work.txt").read_text(encoding="utf-8") == "work"
    assert not collected.exists()
    assert "GC complete: 1 workspace(s)" in capsys.readouterr().out
