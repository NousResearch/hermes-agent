"""git_probe.warm_roots: warm calls schedule no work."""

from __future__ import annotations

import os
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


@pytest.mark.platforms("windows")
def test_history_skips_unc_shares_but_explicit_git_and_local_drives_still_probe(counted):
    shares = [r"\\wsl$\Fixture\work", "//host/share/src", r"\\?\UNC\host\share\src"]
    local = [r"C:\notes", r"\\?\C:\notes", r"\\.\D:\repo"]
    git_probe.warm_roots(shares + local)
    for cwd in shares:
        assert git_probe.resolve(cwd) is None
    assert {cwd for cwd, *_ in counted} == set(local)

    git_probe.branch(shares[0])
    assert counted[-1][0] == shares[0]


@pytest.mark.platforms("windows")
def test_history_reuses_only_complete_share_identity_without_probing(monkeypatch, counted):
    root = "//files.example.invalid/group/main"
    checkout = "//files.example.invalid/group/linked"
    cwd = checkout + "/src"

    def responds(path, *args):
        assert path == cwd
        return checkout if "--show-toplevel" in args else root + "/.git"

    with monkeypatch.context() as online:
        online.setattr(git_probe, "run_git", responds)
        assert git_probe.repo_root(cwd) == checkout
        assert git_probe.resolve(cwd) is None  # no common directory yet
        assert git_probe.common_repo_root(cwd) == root

    alternate = cwd.replace("files.example.invalid/group", "FILES.EXAMPLE.INVALID/GROUP").replace("/", "\\")
    assert git_probe.resolve(cwd.replace("/linked/", "/Linked/")) is None
    assert git_probe.resolve(alternate) == {"repo_root": root, "worktree_root": checkout}
    git_probe.invalidate()
    assert git_probe.resolve(cwd) is None
    assert counted == []
    for common in (root + "/modules/vendor", root + "/bare.git", ""):
        git_probe.invalidate()
        with monkeypatch.context() as online:
            online.setattr(git_probe, "run_git", lambda path, *args: checkout if "--show-toplevel" in args else common)
            assert git_probe.common_repo_root(cwd) == (checkout if common else "")


@pytest.mark.platforms("linux")
def test_forked_child_can_warm_new_roots(counted):
    import signal

    git_probe.warm_roots(["/repo/a", "/repo/b"])
    parent_pool = git_probe._warm_executor()
    with git_probe._warm_pool_lock, git_probe._cache._lock:
        pid = os.fork()  # windows-footgun: ok — Linux-only fork regression test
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


@pytest.mark.platforms("windows")
def test_share_history_uses_known_checkout_for_older_subfolders_and_rejects_conflicts(counted):
    from types import SimpleNamespace

    root = "//files.example.invalid/group/repo"
    checkout = "//files.example.invalid/group/linked"
    rows = [SimpleNamespace(cwd=checkout + "/src", git_repo_root=root, git_worktree_root=checkout)]
    db = SimpleNamespace(sessions=SimpleNamespace(saved_checkouts=lambda: rows))
    resolve = git_probe.history_resolver(db, [{"cwd": checkout + "/docs"}])
    assert resolve(checkout + "/docs") == {"repo_root": root, "worktree_root": checkout}
    assert resolve(checkout + "/.worktrees/other/src") is None
    assert resolve(checkout + "-other/docs") is None
    rows.append(SimpleNamespace(cwd=checkout, git_repo_root=root + "-other", git_worktree_root=checkout))
    from tui_gateway import project_tree

    resolve = git_probe.history_resolver(db, [{"cwd": checkout}])
    assert project_tree._session_checkout(checkout + "/docs", "", resolve) is None
    for owner in (root, root + "-other"):
        assert project_tree._session_checkout(checkout + "/docs", owner, resolve) == {
            "repo_root": owner, "worktree_root": checkout,
        }
    assert counted == []
