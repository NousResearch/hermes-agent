"""git_probe.warm_roots: warm calls schedule no work; probe pools run at background priority."""

from __future__ import annotations

import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from tui_gateway import git_probe


class _CountingPool(ThreadPoolExecutor):
    created = 0
    submitted = 0

    def __init__(self, *a, **kw):
        type(self).created += 1
        super().__init__(*a, **kw)

    def submit(self, *a, **kw):
        type(self).submitted += 1
        return super().submit(*a, **kw)


@pytest.fixture
def counted(monkeypatch):
    git_probe.invalidate()
    _CountingPool.created = _CountingPool.submitted = 0
    monkeypatch.setattr(git_probe, "ThreadPoolExecutor", _CountingPool)
    monkeypatch.setattr(git_probe, "_warm_pool", None, raising=False)
    spawned: list[tuple] = []

    def fake_git(cwd, *args):
        spawned.append((cwd, args))
        if cwd.startswith("/repo"):
            return "/repo" if "--show-toplevel" in args else "/repo/.git"
        return ""

    monkeypatch.setattr(git_probe, "run_git", fake_git)
    monkeypatch.setattr(os.path, "realpath", lambda p: p)
    yield spawned
    git_probe.invalidate()


def test_all_warm_call_creates_no_executor_and_submits_nothing(counted):
    cwds = [f"/repo/sub{i}" for i in range(5)] + [f"/nope/{i}" for i in range(5)]
    git_probe.warm_roots(cwds)
    cold_spawns = len(counted)
    assert cold_spawns == 15  # 5 repos x (toplevel + common dir) + 5 negatives x toplevel

    _CountingPool.created = _CountingPool.submitted = 0
    git_probe.warm_roots(cwds)
    git_probe.warm_roots(reversed(cwds))

    assert (_CountingPool.created, _CountingPool.submitted) == (0, 0)
    assert len(counted) == cold_spawns
    assert git_probe.resolve("/repo/sub0") == {"repo_root": "/repo", "worktree_root": "/repo"}


def test_cold_calls_reuse_one_executor_and_probe_only_misses(counted):
    git_probe.warm_roots(["/repo/a", "/nope/a"])
    git_probe.warm_roots(["/repo/a", "/repo/b", "/nope/b"])

    assert _CountingPool.created == 1
    assert _CountingPool.submitted == 4  # second call schedules only the two misses
    git_probe.invalidate()  # a known mutation re-probes
    git_probe.warm_roots(["/repo/a", "/nope/a"])
    assert _CountingPool.submitted == 6


@pytest.mark.platforms("linux")
def test_forked_child_can_warm_new_roots(counted):
    import signal

    git_probe.warm_roots(["/repo/a", "/repo/b"])
    parent_pool = git_probe._warm_executor()
    with git_probe._warm_pool_lock, git_probe._cache._lock:
        pid = os.fork()
        if pid == 0:
            signal.alarm(15)  # Bound a deadlock if a parent lock or pool survives.
            status = 1
            try:
                counted.clear()
                git_probe.warm_roots(["/repo/c", "/repo/d"])
                if len(counted) == 4 and git_probe._warm_executor() is not parent_pool:
                    status = 0
            finally:
                os._exit(status)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    assert git_probe._warm_executor() is parent_pool


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="thread nice is Linux-only")
def test_background_pool_threads_run_niced():
    from tui_gateway import methods_projects

    base = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())
    probes = {
        "tree": methods_projects._tree_pool,
        "git": git_probe._warm_executor(),
    }
    for name, pool in probes.items():
        nice = pool.submit(lambda: os.getpriority(os.PRIO_PROCESS, threading.get_native_id())).result()
        assert nice == max(base, git_probe.BACKGROUND_NICE), name
    # The caller's own thread is untouched.
    assert os.getpriority(os.PRIO_PROCESS, threading.get_native_id()) == base
