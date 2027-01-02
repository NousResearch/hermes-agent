"""``hermes -w`` outside a Git repo uses the trusted adapter from the user's config.

A real fixture adapter script (no mocks of the adapter or of the filesystem): it copies the
project into a fresh sibling directory and removes it again. Hermes must never initialize Git in
the project, must refuse to clean up anything it did not create, and must stop (never fall back to
running unisolated) when the adapter fails.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

_ADAPTER = r'''
import json, os, shutil, sys
mode = sys.argv[1]
if mode == "fail":
    print("adapter exploded", file=sys.stderr); sys.exit(3)
if mode == "create":
    src = os.environ["HERMES_WORKSPACE_SOURCE"]
    dst = os.path.join(os.environ["WS_ROOT"], os.environ["HERMES_WORKSPACE_NAME"])
    shutil.copytree(src, dst)
    print(json.dumps({"path": dst, "handle": "h-" + os.environ["HERMES_WORKSPACE_NAME"]}))
elif mode == "create-source":
    print(json.dumps({"path": os.environ["HERMES_WORKSPACE_SOURCE"]}))
elif mode == "remove":
    shutil.rmtree(os.environ["HERMES_WORKSPACE_PATH"])
'''


def _configure(tmp_path: Path, create_mode: str, monkeypatch) -> Path:
    script = tmp_path / "adapter.py"
    script.write_text(_ADAPTER, encoding="utf-8")
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({"worktrees": {"adapter": {
        "create": [sys.executable, str(script), create_mode],
        "remove": [sys.executable, str(script), "remove"]}}}), encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / "notes.txt").write_text("hello\n", encoding="utf-8")
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir()
    monkeypatch.setenv("WS_ROOT", str(ws_root))
    monkeypatch.chdir(project)
    return project


def test_adapter_workspace_is_owned_and_cleaned_without_git(tmp_path, monkeypatch):
    from hermes_cli.worktree_adapter import AdapterError, remove_workspace
    from hermes_cli.worktree_ops import _setup_worktree
    import cli

    project = _configure(tmp_path, "create", monkeypatch)
    info = _setup_worktree(name="ws1")
    assert info and info["adapter"] and info["repo_root"] is None
    ws = Path(info["path"])
    assert (ws / "notes.txt").read_text() == "hello\n" and ws != project
    assert not (project / ".git").exists() and not (ws / ".git").exists()  # never `git init`

    # A path Hermes did not create (the user's project) is refused and left alone.
    with pytest.raises(AdapterError, match="did not create it"):
        remove_workspace(str(project), {"remove": ["false"], "timeout_s": 5})
    assert (project / "notes.txt").exists()

    cli._cleanup_worktree(info)  # session exit runs the adapter's remove for its own workspace
    assert not ws.exists() and project.is_dir()


def test_adapter_failure_or_user_root_stops_the_launch(tmp_path, monkeypatch):
    from hermes_cli.worktree_ops import _setup_worktree

    project = _configure(tmp_path, "fail", monkeypatch)
    assert _setup_worktree(name="ws2") is None
    assert not list((Path(os.environ["HERMES_HOME"]) / "worktree_adapter").glob("*.json"))

    (tmp_path / "b").mkdir()
    _configure(tmp_path / "b", "create-source", monkeypatch)  # adapter hands back the project itself
    assert _setup_worktree(name="ws3") is None
    assert not (project / ".git").exists()
