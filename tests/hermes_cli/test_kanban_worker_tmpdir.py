"""A kanban worker's scratch goes inside the task, not into the host's /tmp.

Where ``/tmp`` is a tmpfs it is RAM, and nothing prunes it: on this fleet a worker
that untarred a release bundle left ~93 MB per cut behind, twice per release (two
byte-identical copies under different names), and the files survived until reboot.
The dispatcher already resolves a managed scratch workspace per task and deletes it
at completion, so the worker's ``TMPDIR`` belongs in there.

The guard that matters is the flip side: ``dir`` and ``worktree`` workspaces are the
user's own checkout, so their workers keep the host's TMPDIR.

The spawn itself is faked at the seam (``kanban_db_dispatch.subprocess.Popen``) —
this asserts the environment the dispatcher hands over, not the process plumbing,
which the real-spawn tests already cover.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("linux")


def _spawn_env(tmp_path, monkeypatch, *, workspace_kind, workspace):
    """Run the real dispatcher env build and return what it handed the worker."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from hermes_cli.kanban_db_dispatch import _default_spawn

    monkeypatch.setenv("HOME", str(tmp_path))
    # Isolated Hermes home: the suite's home-IO guard refuses any write against the real ~/.hermes.
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
    db = tmp_path / "board.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db))
    # Pin the managed workspaces root so the test workspace is inside it (cleanup refuses to remove
    # a path outside every kanban-managed root, by design).
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(tmp_path / "workspaces"))
    conn = connect(db)
    tid = kb.create_task(
        conn,
        title="tmpdir task",
        assignee="default",
        workspace_kind=workspace_kind,
        workspace_path=str(workspace) if workspace_kind in ("dir", "worktree") else None,
    )
    kb.claim_task(conn, tid)
    task = kb.get_task(conn, tid)
    assert task is not None

    captured: dict[str, str] = {}

    class _FakeProc:
        pid = 4242

    def _fake_popen(cmd, *args, **kwargs):
        captured.update(kwargs.get("env") or {})
        return _FakeProc()

    monkeypatch.setattr("hermes_cli.kanban_db_dispatch.subprocess.Popen", _fake_popen)
    assert _default_spawn(task, str(workspace), board="default") == 4242
    return captured


def test_scratch_worker_tmpdir_lives_in_the_workspace(tmp_path, monkeypatch):
    workspace = tmp_path / "workspaces" / "t_scratch"
    workspace.mkdir(parents=True)
    env = _spawn_env(tmp_path, monkeypatch, workspace_kind="scratch", workspace=workspace)

    assert env["TMPDIR"] == str(workspace / ".tmp"), env
    assert (workspace / ".tmp").is_dir(), "the scratch TMPDIR must exist before the worker starts"
    # TERMINAL_CWD still points at the workspace itself, never at the temp dir.
    assert env["TERMINAL_CWD"] == str(workspace), env


def test_scratch_workspace_kind_defaults_to_the_workspace_tmpdir(tmp_path, monkeypatch):
    """`workspace_kind` unset means scratch (the enum default) and is pinned the same way."""
    workspace = tmp_path / "workspaces" / "t_default"
    workspace.mkdir(parents=True)
    env = _spawn_env(tmp_path, monkeypatch, workspace_kind=None, workspace=workspace)

    assert env["TMPDIR"] == str(workspace / ".tmp"), env


def test_dir_workspace_worker_keeps_the_host_tmpdir(tmp_path, monkeypatch):
    """A user checkout must not grow a .tmp dir because a worker ran in it."""
    workspace = tmp_path / "user-checkout"
    workspace.mkdir()
    env = _spawn_env(tmp_path, monkeypatch, workspace_kind="dir", workspace=workspace)

    # Whatever TMPDIR the dispatcher already had (the served home's scratch cache) stays as-is; the
    # point is that a `dir` workspace is never given one of its own.
    assert not str(env.get("TMPDIR") or "").startswith(str(workspace)), env
    assert not (workspace / ".tmp").exists(), "no temp dir may be created in a dir workspace"


def test_scratch_tmpdir_is_removed_with_the_workspace(tmp_path, monkeypatch):
    """Dropping a file in the worker's TMPDIR must not outlive the task."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_workspace as kbw
    from hermes_cli.kanban_db_connect import connect

    workspace = tmp_path / "workspaces" / "t_cleanup"
    workspace.mkdir(parents=True)
    env = _spawn_env(tmp_path, monkeypatch, workspace_kind="scratch", workspace=workspace)
    assert env["TMPDIR"] == str(workspace / ".tmp")
    (workspace / ".tmp" / "leftover.tar.gz").write_bytes(b"x" * 1024)

    conn = connect(tmp_path / "board.db")
    task = kb.list_tasks(conn)[0]
    kbw.set_workspace_path(conn, task.id, str(workspace))
    kbw._cleanup_workspace(conn, task.id)

    assert not (workspace / ".tmp").exists(), "the scratch TMPDIR must die with its workspace"
