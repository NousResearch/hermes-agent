"""A timed-out checkpoint git call stops everything it started (#162404)."""
from __future__ import annotations

import os
import time

import pytest

import agent.checkpoints.manager as checkpoints
from tests.waiting import wait_until


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.platforms("posix")
def test_timed_out_git_takes_the_processes_it_spawned_with_it(tmp_path):
    """``git gc`` forks ``repack`` and ``pack-objects``. Killing only gc left them packing for
    as long as the work took, so the timeout stopped nothing and the next prune's gc could
    run beside them. Any command git spawns behaves the same; an alias stands in for gc."""
    project = tmp_path / "project"
    project.mkdir()
    store = checkpoints._store_path(tmp_path / "checkpoints")
    assert checkpoints._init_store(store, str(project)) is None
    pid_file = tmp_path / "child.pid"
    ok, _, err = checkpoints._run_git(
        ["config", "alias.slow", f"!echo $$ > '{pid_file}'; exec sleep 60"], store, str(project))
    assert ok, err

    started = time.monotonic()
    ok, _, err = checkpoints._run_git(["slow"], store, str(project), timeout=2)

    assert not ok and "timed out" in err
    assert time.monotonic() - started < 30
    child = int(pid_file.read_text())
    wait_until(lambda: not _alive(child), timeout=5, what="the child git started to die with it")
