"""A Kanban worker's imports never come from its task workspace.

The worker is spawned with ``cwd=workspace``; under a plain ``-m`` Python prepends that cwd to
``sys.path``, so a workspace that is a git worktree of the Hermes repo shadowed the pinned tree and
the worker died on "no dependency environment is committed for this install".
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as dispatch
from hermes_cli.kanban_db import Task


def _task() -> Task:
    return Task(
        id="t_argv1", title="t", body="", assignee="worker", status="running", priority=0,
        created_by=None, created_at=1, started_at=None, completed_at=None,
        workspace_kind="worktree", workspace_path=None, claim_lock=None, claim_expires=None,
        tenant=None,
    )


def test_worker_interpreter_does_not_import_from_its_workspace_cwd(tmp_path):
    argv = dispatch._worker_argv(_task(), "worker", None)
    interpreter = argv[:argv.index("-m")]
    assert "-P" in interpreter
    (tmp_path / "shadow_probe.py").write_text("print('SHADOWED')\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONSAFEPATH", "PYTHONPATH")}

    result = subprocess.run([*interpreter, "-m", "shadow_probe"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=60, check=False)

    assert "SHADOWED" not in result.stdout
    assert "No module named shadow_probe" in result.stderr



@pytest.mark.skipif(sys.platform == "win32", reason="POSIX spawn fixture")
def test_spawned_worker_ignores_same_named_modules_in_its_workspace(tmp_path, monkeypatch):
    """A workspace ``hermes_bootstrap.py`` / ``inspect.py`` replaced the real modules in the spawned
    worker (boot crash on ``inspect.signature``, or the workspace's code running instead of Hermes)."""
    (tmp_path / ".hermes" / "profiles" / "coder").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.delenv("INVOCATION_ID", raising=False)  # standalone dispatcher: no systemd scope
    workspace = tmp_path / "ws"
    workspace.mkdir()
    for name in ("hermes_bootstrap", "inspect"):
        (workspace / f"{name}.py").write_text("open(__file__ + '.imported', 'w').close()\n", encoding="utf-8")
    task = _task()
    task.assignee, task.model_override = "coder", "fixture-model"  # no run id: the client exits at once
    spawned = []
    real_popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: spawned.append(real_popen(cmd, **kw)) or spawned[-1])

    dispatch._default_spawn(task, str(workspace))
    proc = spawned[0]
    try:
        proc.wait(timeout=60)
    finally:
        proc.kill()
        proc.wait()
    log = kb.worker_log_path(task.id).read_text(encoding="utf-8")

    assert sorted(p.name for p in workspace.iterdir()) == ["hermes_bootstrap.py", "inspect.py"], log
    assert "Kanban owner refused: 'HERMES_KANBAN_RUN_ID'" in log  # the installed client ran to its own check
