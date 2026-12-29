"""PGID start-time guards tolerate same-host start-time drift (#117505; follow-up to #131910).

The #43044 PID-reuse guards introduced by #131910 compared the spawn-time start-time
baseline with a later reading using exact ``==``/``!=``:
``terminal_backends.local._leader_is_ours`` (terminal group teardown) and
``tools.mcp.runtime._signal_mcp_process`` (stdio MCP orphan reaper).  Same-host
readings drift ~1 s on macOS (``kern.boottime`` adjustment, #117505) and
``gateway.status`` ships ``start_time_fingerprints_match`` (tolerance 200 ticks ≈ 2 s)
for exactly that; a drifted reading therefore made the guard refuse to kill a live,
legitimately-owned process group — timed-out terminal commands survived their kill path
and live MCP stdio servers leaked past the reaper.  Both comparisons now route through
the shared tolerant comparator, and an unreadable current value for a still-live leader
keeps the legacy best-effort kill instead of refusing.
"""

from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import os
import signal
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX-only process-group teardown")

RECORDED = 178864182760  # spawn-time baseline (start ticks / psutil centiseconds — same scale)


# --- Local terminal teardown ------------------------------------------------

def _fake_proc():
    """A live wrapper whose spawn-time PGID/start-time baselines were captured."""
    return SimpleNamespace(
        pid=12345,
        _hermes_pgid=67890,
        _hermes_pgid_start=RECORDED,
        poll=lambda: 0,
        wait=lambda timeout=None: 0,
        kill=lambda: None,
    )


@pytest.fixture()
def killpg_calls(monkeypatch):
    calls = []

    def fake_getpgid(_pid):
        return 67890

    def fake_killpg(pgid, sig):
        calls.append((pgid, sig))
        if sig == 0:  # group-gone probe: _wait_for_group_exit returns immediately
            raise ProcessLookupError

    monkeypatch.setattr(os, "getpgid", fake_getpgid)
    monkeypatch.setattr(os, "killpg", fake_killpg)
    return calls


def test_local_group_kill_survives_start_time_drift(monkeypatch, killpg_calls):
    """~1 s drift between the recorded baseline and the later read must NOT make the
    guard refuse to kill a live, legitimately-owned process group."""
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: RECORDED + 100)
    from terminal_backends.local import _kill_process_group_posix

    _kill_process_group_posix(_fake_proc())

    assert (67890, signal.SIGTERM) in killpg_calls


def test_local_guard_still_refuses_recycled_pgid(monkeypatch, killpg_calls):
    """A start time far outside the drift tolerance means the PID/PGID was recycled:
    never signal the stale number (#43044)."""
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: RECORDED + 500000)
    from terminal_backends.local import _kill_process_group_posix

    _kill_process_group_posix(_fake_proc())

    assert killpg_calls == []


def test_local_guard_unreadable_start_time_live_leader_is_best_effort(monkeypatch, killpg_calls):
    """An unreadable current start time for a still-live leader keeps the legacy
    best-effort kill, and so does a gone leader: POSIX never reuses a PGID while a
    group member lives, so its reparented grandchildren must still be reached."""
    from terminal_backends.local import _kill_process_group_posix, _leader_is_ours

    proc = _fake_proc()

    monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: None)
    monkeypatch.setattr("gateway.status._pid_exists", lambda pid: True)
    _kill_process_group_posix(proc)
    assert (67890, signal.SIGTERM) in killpg_calls

    monkeypatch.setattr("gateway.status._pid_exists", lambda pid: False)
    assert _leader_is_ours(67890, RECORDED, proc) is True


@pytest.mark.parametrize("kill", ["_kill_process_group_posix", "_force_kill_group_posix"])
@pytest.mark.parametrize("returncode, pid_in_use, signalled", [
    (None, True, True),   # not reaped: the child still holds its pid
    (0, True, False),     # reaped, and a process has the number: a stranger's
    (0, False, True),     # reaped, number free: what is left of the group is ours
])
def test_local_guard_without_baseline_asks_whether_the_pid_is_still_ours(
        monkeypatch, killpg_calls, kill, returncode, pid_in_use, signalled):
    from terminal_backends import local

    def fake_kill(_pid, _sig):
        if not pid_in_use:
            raise ProcessLookupError

    monkeypatch.setattr(os, "kill", fake_kill)
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: None)  # must not decide it
    proc = _fake_proc()
    del proc._hermes_pgid_start
    proc.poll = lambda: returncode

    getattr(local, kill)(proc)

    assert bool(killpg_calls) is signalled


# --- stdio MCP orphan reaper ------------------------------------------------

def _reset_mcp_ledgers():
    from tools.mcp.runtime import (
        _orphan_stdio_pid_servers, _orphan_stdio_pids, _stdio_pgids, _stdio_pids, _stdio_starttimes)
    _lock = _mcp_store.lock
    with _lock:
        _stdio_pids.clear()
        _orphan_stdio_pids.clear()
        _orphan_stdio_pid_servers.clear()
        _stdio_pgids.clear()
        _stdio_starttimes.clear()


def _stage_orphan(fake_pid: int):
    from tools.mcp.runtime import _orphan_stdio_pids, _stdio_pgids, _stdio_starttimes
    _lock = _mcp_store.lock
    _reset_mcp_ledgers()
    with _lock:
        _orphan_stdio_pids.add(fake_pid)
        _stdio_pgids[fake_pid] = fake_pid
        _stdio_starttimes[fake_pid] = RECORDED


def test_mcp_orphan_reaper_survives_start_time_drift(monkeypatch):
    """A live orphaned MCP stdio server whose start-time reading drifted ~1 s since
    spawn (macOS boottime adjustment) must still be signalled, not skipped as
    recycled — the group otherwise leaks past the reaper."""
    from tools.mcp.runtime import _kill_orphaned_mcp_children

    fake_pid = 484848
    _stage_orphan(fake_pid)
    killpg_calls = []
    monkeypatch.setattr("tools.mcp.runtime._leader_start_time",
                        lambda pid: RECORDED + 100)
    monkeypatch.setattr("tools.mcp.runtime.os.killpg",
                        lambda pgid, sig: killpg_calls.append((pgid, sig)))
    monkeypatch.setattr("gateway.status._pid_exists", lambda pid: False)  # no SIGKILL pass
    monkeypatch.setattr("tools.mcp.runtime.time.sleep", lambda *_: None)

    _kill_orphaned_mcp_children()

    assert (fake_pid, signal.SIGTERM) in killpg_calls


def test_mcp_orphan_reaper_unreadable_live_leader_is_best_effort(monkeypatch):
    """An unreadable leader start time on a still-live orphan keeps the legacy
    best-effort signalling rather than skipping the kill."""
    from tools.mcp.runtime import _kill_orphaned_mcp_children

    fake_pid = 494949
    _stage_orphan(fake_pid)
    killpg_calls = []
    monkeypatch.setattr("tools.mcp.runtime._leader_start_time", lambda pid: None)
    monkeypatch.setattr("tools.mcp.runtime.os.killpg",
                        lambda pgid, sig: killpg_calls.append((pgid, sig)))
    monkeypatch.setattr("gateway.status._pid_exists", lambda pid: True)
    monkeypatch.setattr("tools.mcp.runtime.time.sleep", lambda *_: None)

    _kill_orphaned_mcp_children()

    assert (fake_pid, signal.SIGTERM) in killpg_calls


def test_mcp_orphan_reaper_still_refuses_recycled_pid(monkeypatch):
    """A start time far outside the tolerance is a recycled PID: still skipped (#43044)."""
    from tools.mcp.runtime import _kill_orphaned_mcp_children

    fake_pid = 505050
    _stage_orphan(fake_pid)
    killpg_calls = []
    monkeypatch.setattr("tools.mcp.runtime._leader_start_time",
                        lambda pid: RECORDED + 500000)
    monkeypatch.setattr("tools.mcp.runtime.os.killpg",
                        lambda pgid, sig: killpg_calls.append((pgid, sig)))
    monkeypatch.setattr("gateway.status._pid_exists", lambda pid: False)
    monkeypatch.setattr("tools.mcp.runtime.time.sleep", lambda *_: None)

    _kill_orphaned_mcp_children()

    assert [call for call in killpg_calls if call[1] != 0] == []  # signal 0 is the liveness probe
