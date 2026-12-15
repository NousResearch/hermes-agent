"""Regression tests for gateway housekeeping orphan-process reaper and session process-group cleanup."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import MutableMapping
from types import SimpleNamespace

import pytest

from gateway.orphan_process_reaper import (
    detect_worktree_root,
    is_protected_process,
    reap_orphaned_processes,
    reset_session_absence_tracker,
)
from terminal_backends.process_registry import ProcessRegistry

pytestmark = pytest.mark.platforms("posix")


class _FakeRunnerView(MutableMapping):
    """Mirrors ``gateway.session_state.SessionFieldView`` (MutableMapping, not a plain dict)."""

    def __init__(self, data: dict[str, object]) -> None:
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return True
        time.sleep(0.05)
    return not _pid_exists(pid)


def test_ended_session_reaps_entire_process_group_after_absence_grace(tmp_path):
    """When a session disappears past absence grace, tracked non-persistent process group is reaped."""
    reset_session_absence_tracker()
    wt = tmp_path / "wt-hermes-b1"
    wt.mkdir()
    (wt / ".git").write_text("gitdir: /tmp/fake\n", encoding="utf-8")
    child_pid_file = tmp_path / "grandchild.pid"

    reg = ProcessRegistry()
    cmd = (
        f"{sys.executable} -c \"import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
        f"open({str(child_pid_file)!r}, 'w').write(str(p.pid)); "
        f"time.sleep(120)\""
    )
    sess = reg.spawn_local(
        cmd,
        cwd=str(wt),
        task_id="sess-ended-1",
        session_key="agent:main:local:dm:sess-ended-1",
        persist_on_release=False,
    )
    assert sess.pid is not None
    assert sess.worktree == str(wt.resolve())
    assert sess.pgid is not None and sess.pgid > 1

    deadline = time.monotonic() + 10.0
    while not child_pid_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert child_pid_file.exists(), "grandchild worker did not start"
    grandchild_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    assert _pid_exists(grandchild_pid)

    t0 = time.time()
    try:
        # 1) While session is active in a MutableMapping (like real SessionFieldView), NEVER reap!
        active_runner = SimpleNamespace(
            _running_agents=_FakeRunnerView({"agent:main:local:dm:sess-ended-1": object()}),
            _session_agents=_FakeRunnerView({}),
            session_authorities={},
        )
        r0 = reap_orphaned_processes(
            active_runner,
            registry=reg,
            ended_session_grace_seconds=30.0,
            orphan_grace_seconds=99999.0,
            process_iter_fn=list,
            now=t0,
        )
        assert r0.tracked_reaped == []
        assert _pid_exists(sess.pid) and _pid_exists(grandchild_pid)

        # 2) Session ends: first observation records absence timestamp, does NOT kill before grace.
        ended_runner = SimpleNamespace(
            _running_agents=_FakeRunnerView({}),
            _session_agents=_FakeRunnerView({}),
            session_authorities={},
        )
        r1 = reap_orphaned_processes(
            ended_runner,
            registry=reg,
            ended_session_grace_seconds=30.0,
            orphan_grace_seconds=99999.0,
            process_iter_fn=list,
            now=t0 + 5.0,
        )
        assert r1.tracked_reaped == []
        assert _pid_exists(sess.pid)

        # 3) After 30s of continuous absence, parent AND grandchild worker are reaped.
        r2 = reap_orphaned_processes(
            ended_runner,
            registry=reg,
            ended_session_grace_seconds=30.0,
            orphan_grace_seconds=99999.0,
            term_grace_seconds=1.0,
            process_iter_fn=list,
            now=t0 + 40.0,
        )
        assert len(r2.tracked_reaped) == 1
        assert r2.tracked_reaped[0].reason == "ended_session_child"
        assert _wait_gone(sess.pid, timeout=5.0)
        assert _wait_gone(grandchild_pid, timeout=5.0)
    finally:
        reset_session_absence_tracker()
        for pid in (sess.pid, grandchild_pid):
            if pid and _pid_exists(pid):
                try:
                    os.kill(pid, 9)
                except OSError:
                    pass


def test_missing_runner_session_sources_fail_closed(tmp_path):
    """If runner exposes no readable session map/authority, tracked processes are NEVER killed."""
    reset_session_absence_tracker()
    reg = ProcessRegistry()
    sess = reg.spawn_local(
        f"{sys.executable} -c 'import time; time.sleep(60)'",
        cwd=str(tmp_path),
        task_id="sess-unknown",
        session_key="agent:main:local:dm:sess-unknown",
        persist_on_release=False,
    )
    try:
        report = reap_orphaned_processes(
            SimpleNamespace(),
            registry=reg,
            ended_session_grace_seconds=0.0,
            orphan_grace_seconds=99999.0,
            process_iter_fn=list,
        )
        assert report.tracked_reaped == []
        assert sess.pid is not None and _pid_exists(sess.pid)
    finally:
        reset_session_absence_tracker()
        reg.kill_process(sess.id, source="test.cleanup")


def test_persist_on_release_process_survives_ended_session_reap(tmp_path):
    """Explicitly persisted background jobs are never killed by ended-session housekeeping."""
    reset_session_absence_tracker()
    reg = ProcessRegistry()
    sess = reg.spawn_local(
        f"{sys.executable} -c 'import time; time.sleep(60)'",
        cwd=str(tmp_path),
        task_id="sess-persisted",
        session_key="agent:main:local:dm:sess-persisted",
        persist_on_release=True,
    )
    fake_runner = SimpleNamespace(_running_agents={}, _session_agents={}, session_authorities={})
    try:
        report = reap_orphaned_processes(
            fake_runner,
            registry=reg,
            ended_session_grace_seconds=0.0,
            orphan_grace_seconds=99999.0,
            process_iter_fn=list,
        )
        assert report.tracked_reaped == []
        assert sess.pid is not None and _pid_exists(sess.pid)
    finally:
        reset_session_absence_tracker()
        reg.kill_process(sess.id, source="test.cleanup")


def test_untracked_orphaned_vitest_worktree_worker_is_reaped(tmp_path):
    """An untracked PPID=1 process with cwd in a git wt-hermes-* past grace is terminated and logged."""
    wt = tmp_path / "wt-hermes-b2"
    wt.mkdir()
    (wt / ".git").write_text("gitdir: /tmp/fake\n", encoding="utf-8")
    orphan = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        cwd=str(wt),
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        pgid = os.getpgid(orphan.pid)
        fake_now = time.time()
        fake_procs = [
            {
                "pid": orphan.pid,
                "ppid": 1,
                "uids": SimpleNamespace(real=os.getuid()),
                "create_time": fake_now - 700.0,
                "cwd": str(wt),
                "cmdline": ["node", "/usr/local/bin/vitest", "--maxWorkers=6"],
                "status": "running",
                "pgid": pgid,
            }
        ]
        reg = ProcessRegistry()
        report = reap_orphaned_processes(
            runner=None,
            registry=reg,
            orphan_grace_seconds=600.0,
            term_grace_seconds=1.0,
            process_iter_fn=lambda: fake_procs,
            now=fake_now,
        )
        assert len(report.untracked_reaped) == 1
        assert report.untracked_reaped[0].pid == orphan.pid
        assert report.untracked_reaped[0].reason == "orphaned_worktree_process"
        rc = orphan.wait(timeout=5.0)
        assert rc != 0
        assert _wait_gone(orphan.pid, timeout=2.0)
    finally:
        if orphan.poll() is None:
            orphan.kill()
            orphan.wait(timeout=3.0)


@pytest.mark.parametrize(
    "cmdline",
    [
        ["python3", "-m", "hermes_cli.main", "gateway", "run"],
        ["/Users/u/.local/bin/hermes", "--profile", "paid-ads", "gateway", "run"],
        ["/Users/u/.local/bin/hermes", "dashboard", "--no-open", "--port", "9119"],
        ["/Users/u/.local/bin/hermes", "serve", "--port", "9119"],
        ["/Users/u/.hermes/plugins/hermes-mobile/.venv/bin/python", "/Users/u/.hermes/plugins/hermes-mobile/dashboard/service.py"],
    ],
)
def test_protected_core_processes_are_tabu(cmdline):
    """Gateway, profile gateways, dashboard/serve, and mobile-push are strictly protected."""
    assert is_protected_process(999999, cmdline, protected_pids=set(), protected_pgids=set()) is True


def test_detect_worktree_root_matches_hermes_and_dot_worktrees(tmp_path):
    home = tmp_path / "hermes-home"
    wt1 = home / "worktrees" / "fix-x" / "sub"
    wt1.mkdir(parents=True)
    wt2 = tmp_path / "workspace" / "wt-hermes-b3" / "apps"
    wt2.mkdir(parents=True)
    (tmp_path / "workspace" / "wt-hermes-b3" / ".git").write_text("gitdir: /tmp/x\n", encoding="utf-8")
    wt3 = tmp_path / "repo" / ".worktrees" / "feat-a" / "pkg"
    wt3.mkdir(parents=True)
    (tmp_path / "repo" / ".worktrees" / "feat-a" / ".git").write_text("gitdir: /tmp/y\n", encoding="utf-8")
    no_git = tmp_path / "workspace" / "wt-hermes-nogit"
    no_git.mkdir(parents=True)

    assert detect_worktree_root(str(wt1), hermes_home=home) == str((home / "worktrees" / "fix-x").resolve())
    assert detect_worktree_root(str(wt2), hermes_home=home) == str((tmp_path / "workspace" / "wt-hermes-b3").resolve())
    assert detect_worktree_root(str(wt3), hermes_home=home) == str((tmp_path / "repo" / ".worktrees" / "feat-a").resolve())
    assert detect_worktree_root(str(no_git), hermes_home=home) == ""
