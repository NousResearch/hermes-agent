"""Tests for remote Kanban workspace guards (SSH & unverified persistent paths)."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_workspace as kbw


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def test_ssh_workspace_guard_allows_scratch_and_shared_root(monkeypatch, tmp_path):
    shared = tmp_path / "kanban" / "workspaces"
    monkeypatch.setattr(kbw, "_assignee_terminal_backend", lambda _name: "ssh")
    monkeypatch.setattr(kbw._kb, "workspaces_root", lambda board=None: shared)

    assert kbw._ssh_workspace_guard_reason(
        {"workspace_kind": "scratch", "workspace_path": None}, "worker-spec", board=None,
    ) is None
    assert kbw._ssh_workspace_guard_reason(
        {"workspace_kind": "dir", "workspace_path": str(shared / "project")},
        "worker-spec", board=None,
    ) is None
    assert kbw._ssh_workspace_guard_reason(
        {"workspace_kind": "dir", "workspace_path": str(shared)},
        "worker-spec", board=None,
    ) is None


def test_ssh_workspace_guard_rejects_host_local_dir(monkeypatch, tmp_path):
    shared = tmp_path / "kanban" / "workspaces"
    monkeypatch.setattr(kbw, "_assignee_terminal_backend", lambda _name: "ssh")
    monkeypatch.setattr(kbw._kb, "workspaces_root", lambda board=None: shared)

    reason = kbw._ssh_workspace_guard_reason(
        {"workspace_kind": "dir", "workspace_path": "/home/hermes/workspace/routing-eval"},
        "worker-spec", board=None,
    )
    assert reason is not None
    assert "workspace incompatible with SSH assignee" in reason
    assert "workspace_kind='scratch'" in reason
    assert kbw._ssh_workspace_guard_reason(
        {"workspace_kind": "worktree", "workspace_path": "/srv/repo/.worktrees/t_1"},
        "worker-spec", board=None,
    ) is not None
    assert kbw._ssh_workspace_guard_reason(
        {"workspace_kind": "dir", "workspace_path": str(shared / "ok" / ".." / "..")},
        "worker-spec", board=None,
    ) is not None
    assert kbw._ssh_workspace_guard_reason(
        {"workspace_kind": "dir", "workspace_path": None},
        "worker-spec", board=None,
    ) is not None
    assert kbw._ssh_workspace_guard_reason(
        {"workspace_kind": "scratch", "workspace_path": "/home/hermes/workspace/legacy"},
        "worker-spec", board=None,
    ) is not None
    assert kbw._ssh_workspace_guard_reason(
        {"workspace_kind": "scratch", "workspace_path": str(shared / "legacy")},
        "worker-spec", board=None,
    ) is None


def test_assignee_terminal_backend_uses_effective_profile_config_over_stale_env(kanban_home):
    profile = kanban_home / "profiles" / "worker-spec"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(
        "terminal:\n  backend: local\n", encoding="utf-8",
    )
    (profile / ".env").write_text("TERMINAL_ENV=ssh\n", encoding="utf-8")

    # Current startup policy re-applies explicit terminal.* config after dotenv
    # loading so a stale legacy TERMINAL_ENV cannot silently flip the backend.
    assert kbw._assignee_terminal_backend("worker-spec") == "local"


def test_ssh_workspace_guard_fails_closed_when_backend_is_unknown(monkeypatch, tmp_path):
    shared = tmp_path / "shared"
    monkeypatch.setattr(kbw, "_assignee_terminal_backend", lambda _name: "unknown")
    monkeypatch.setattr(kbw._kb, "workspaces_root", lambda board=None: shared)

    reason = kbw._ssh_workspace_guard_reason(
        {"workspace_kind": "dir", "workspace_path": "/home/hermes/workspace/project"},
        "worker-spec", board=None,
    )
    assert reason is not None
    assert "unknown assignee" in reason


def test_dispatch_blocks_incompatible_ssh_workspace_before_spawn(
    kanban_home, all_assignees_spawnable, monkeypatch, tmp_path,
):
    shared = tmp_path / "shared"
    monkeypatch.setattr(kbw, "_assignee_terminal_backend", lambda _name: "ssh")
    monkeypatch.setattr(kbw._kb, "workspaces_root", lambda board=None: shared)
    spawned = []

    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="host local", assignee="worker-spec",
            workspace_kind="dir", workspace_path="/home/hermes/workspace/routing-eval",
        )
        result = kbd.dispatch_once(
            conn, spawn_fn=lambda task, workspace, board=None: spawned.append(task.id) or 42,
        )
        task = kb.get_task(conn, tid)

    assert spawned == []
    assert tid in result.auto_blocked
    assert task is not None
    assert task.status == "blocked"
    assert task.block_kind == "capability"


def test_dispatch_dry_run_reports_but_does_not_block_ssh_workspace(
    kanban_home, all_assignees_spawnable, monkeypatch, tmp_path,
):
    shared = tmp_path / "shared"
    monkeypatch.setattr(kbw, "_assignee_terminal_backend", lambda _name: "ssh")
    monkeypatch.setattr(kbw._kb, "workspaces_root", lambda board=None: shared)

    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="dry run", assignee="worker-spec",
            workspace_kind="dir", workspace_path="/home/hermes/workspace/project",
        )
        result = kbd.dispatch_once(conn, dry_run=True)
        task = kb.get_task(conn, tid)

    assert tid in result.auto_blocked
    assert task is not None
    assert task.status == "ready"


def test_dispatch_blocks_incompatible_review_once_and_unblock_restores_review(
    kanban_home, all_assignees_spawnable, monkeypatch, tmp_path,
):
    shared = tmp_path / "shared"
    monkeypatch.setattr(kbw, "_assignee_terminal_backend", lambda _name: "ssh")
    monkeypatch.setattr(kbw._kb, "workspaces_root", lambda board=None: shared)
    spawned = []

    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="review host local", assignee="worker-spec",
            workspace_kind="dir", workspace_path="/home/hermes/workspace/project",
        )
        assert kb.request_review(conn, tid, reviewer="worker-spec", force=True)
        first = kbd.dispatch_once(
            conn, spawn_fn=lambda task, workspace, board=None: spawned.append(task.id) or 42,
        )
        blocked = kb.get_task(conn, tid)
        second = kbd.dispatch_once(
            conn, spawn_fn=lambda task, workspace, board=None: spawned.append(task.id) or 43,
        )
        assert kb.unblock_task(conn, tid)
        resumed = kb.get_task(conn, tid)

    assert spawned == []
    assert tid in first.auto_blocked
    assert tid not in second.auto_blocked
    assert blocked is not None and blocked.status == "blocked"
    assert blocked.block_kind == "capability"
    assert resumed is not None and resumed.status == "review"


def test_cli_create_enforces_remote_workspace_guard(kanban_home, tmp_path):
    import argparse
    from hermes_cli import kanban as kcli
    from hermes_cli import kanban_parser as kparser

    for name, backend in (("sshpeer", "ssh"), ("dockerpeer", "docker")):
        prof = kanban_home / "profiles" / name
        prof.mkdir(parents=True)
        (prof / "config.yaml").write_text(f"terminal:\n  backend: {backend}\n", encoding="utf-8")

    host_dir = tmp_path / "host-repo"
    host_dir.mkdir()
    wrap = argparse.ArgumentParser(add_help=False)
    parser = kparser.build_parser(wrap.add_subparsers(dest="_top"))

    rc_unverified = kcli._cmd_create(parser.parse_args([
        "create", "cli docker dir unverified",
        "--assignee", "dockerpeer",
        "--workspace", f"dir:{host_dir}",
    ]))
    assert rc_unverified == 2

    rc_verified = kcli._cmd_create(parser.parse_args([
        "create", "cli docker dir verified",
        "--assignee", "dockerpeer",
        "--workspace", f"dir:{host_dir}",
        "--remote-workspace-verified",
    ]))
    assert rc_verified == 0

    kb.write_board_metadata("default", default_workdir=str(host_dir))
    try:
        rc_pathless_unverified = kcli._cmd_create(parser.parse_args([
            "create", "cli docker pathless worktree",
            "--assignee", "dockerpeer",
            "--workspace", "worktree",
        ]))
        assert rc_pathless_unverified == 2

        rc_ssh_override = kcli._cmd_create(parser.parse_args([
            "create", "cli ssh host dir",
            "--assignee", "sshpeer",
            "--workspace", f"dir:{host_dir}",
            "--remote-workspace-verified",
        ]))
        assert rc_ssh_override == 2
    finally:
        kb.write_board_metadata("default", default_workdir="")
