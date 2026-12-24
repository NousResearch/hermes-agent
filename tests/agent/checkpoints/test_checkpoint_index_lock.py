"""A git killed mid-write must not block every later checkpoint of the project (#116254)."""

import os
import subprocess
import time

import pytest

from agent.checkpoints import manager as cm
from hermes_constants import get_hermes_home


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "main.py").write_text("v = 1\n")
    mgr = cm.CheckpointManager(enabled=True, max_snapshots=50)
    assert mgr.ensure_checkpoint(str(root), "first")
    store = cm._store_path(get_hermes_home() / "checkpoints")
    return root, store, cm._index_path(store, cm._project_hash(str(root)))


def test_orphaned_lock_is_cleared_and_a_fresh_one_is_respected(project):
    root, _store, index = project
    lock = index.with_name(index.name + ".lock")
    (root / "main.py").write_text("v = 2\n")

    lock.touch()
    assert not cm.CheckpointManager(enabled=True).ensure_checkpoint(str(root), "live owner")
    assert lock.exists()

    old = time.time() - 3600
    os.utime(lock, (old, old))
    assert cm.CheckpointManager(enabled=True).ensure_checkpoint(str(root), "owner gone")
    assert not lock.exists()


def test_timed_out_git_releases_its_own_lock(project, monkeypatch):
    root, store, index = project
    lock = index.with_name(index.name + ".lock")

    def killed(cmd, **_kwargs):
        lock.touch()
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(cm.subprocess, "run", killed)
    assert not cm._run_git(["add", "-A"], store, str(root), index_file=index)[0]
    assert not lock.exists()
