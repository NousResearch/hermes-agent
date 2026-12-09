"""LIVE Windows: spawning under a parent job that forbids breakaway (#68128).

A job without ``JOB_OBJECT_LIMIT_BREAKAWAY_OK`` (an IDE or agent host, Task Scheduler, the Desktop
app's) refuses ``CREATE_BREAKAWAY_FROM_JOB`` with WinError 5. Two kinds of child meet it:

* an OWNED child (the WhatsApp bridge, ``spawn_owned``) must not outlive its gateway, so it never
  breaks away: it stays in the gateway's jobs and their teardown takes it down. Breaking away made
  it fail to start under a no-breakaway parent (every reconnect) and, under a breakaway-OK parent,
  escape that parent's teardown and keep the port and the WhatsApp session.
* a DETACHED child (``popen_detached``: the Desktop launch, ``/update``) must outlive its parent,
  so it breaks away when the parent allows it and starts inside the job when the parent does not.

Real job objects, real processes: the driver stands in for the gateway / CLI. It runs on the base
interpreter (a venv's ``Scripts\\python.exe`` is a redirector whose real interpreter would not be the
process we put in the job), suspended until it is in the enclosing job.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import psutil
import pytest

# Native Windows only. The inline driver source is not a gateway, but the guard's token-wise peel of a
# ``-c`` literal can read one into it; each test reaps every process it starts.
pytestmark = [pytest.mark.platforms("windows"), pytest.mark.spawns_gateway_lookalike]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON = getattr(sys, "_base_executable", None) or sys.executable
_KILL_ON_CLOSE, _BREAKAWAY_OK = 0x2000, 0x0800
_DENIED = 3
_JOBS = pytest.mark.parametrize("job_flags", [_KILL_ON_CLOSE, _KILL_ON_CLOSE | _BREAKAWAY_OK],
                                ids=["parent-forbids-breakaway", "parent-allows-breakaway"])

_PRELUDE = (
    "import os, site, subprocess, sys, time\n"
    f"for p in {[str(_REPO_ROOT), *sys.path]!r}:\n"
    "    if os.path.isdir(p): site.addsitedir(p)\n"
    f"sys.path.insert(0, {str(_REPO_ROOT)!r})\n"
    "SLEEPER = [sys.executable, '-c', 'import time; time.sleep(300)']\n"
    "def report(pid):\n"
    "    with open(sys.argv[1] + '.tmp', 'w', encoding='utf-8') as f: f.write(str(pid))\n"
    "    os.replace(sys.argv[1] + '.tmp', sys.argv[1])\n"
    "    time.sleep(300)\n"
)

_OWNER = _PRELUDE + (
    "from hermes_cli.process_identity import attach_self_to_kill_on_close_job\n"
    "attach_self_to_kill_on_close_job()\n"  # the owner's boot step (gateway/run.py)
    "from plugins.platforms.whatsapp.adapter import _spawn_bridge_process\n"
    "try:\n"
    "    report(_spawn_bridge_process(SLEEPER, subprocess.DEVNULL, dict(os.environ)).pid)\n"
    "except PermissionError:\n"
    f"    raise SystemExit({_DENIED})\n"
)

_DESKTOP_LAUNCH = _PRELUDE + (
    "from hermes_cli.bundled_app import launch_detached\n"
    "try:\n"
    "    report(launch_detached(SLEEPER))\n"
    "except PermissionError:\n"
    f"    raise SystemExit({_DENIED})\n"
)


def _kernel32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    k.IsProcessInJob.restype = wintypes.BOOL
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.OpenProcess.restype = wintypes.HANDLE
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL
    return k


def _job(flags: int) -> int:
    """The enclosing job; closing it kills whatever the run left inside."""
    from hermes_cli.update_lock import new_kill_on_close_job

    return new_kill_on_close_job(flags & ~_KILL_ON_CLOSE)


def _in_job(k, pid: int, job: int) -> bool:
    handle = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    assert handle, f"OpenProcess({pid}) failed (winerror={ctypes.get_last_error()})"
    try:
        result = wintypes.BOOL()
        assert k.IsProcessInJob(handle, job, ctypes.byref(result)), ctypes.get_last_error()
        return bool(result.value)
    finally:
        k.CloseHandle(handle)


def _run_in_job(job: int, source: str, pid_file: Path) -> tuple[subprocess.Popen, int | None]:
    """Start ``source`` inside ``job``; return the driver and the pid it reported (None: it exited)."""
    from hermes_cli.update_lock import CREATE_SUSPENDED, assign_to_job, resume_suspended_child

    driver = subprocess.Popen([_PYTHON, "-I", "-c", source, str(pid_file)], cwd=str(pid_file.parent),
                              creationflags=CREATE_SUSPENDED)
    try:
        assign_to_job(job, driver)
        resume_suspended_child(driver)
    except BaseException:
        driver.kill()  # outside the job, closing it would not reach the suspended driver
        driver.wait(10)
        raise
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline and driver.poll() is None:
        if pid_file.exists():
            return driver, int(pid_file.read_text(encoding="utf-8-sig"))
        time.sleep(0.1)
    return driver, None


def _kill(pid: int | None) -> None:
    if pid is not None:
        try:
            psutil.Process(pid).kill()
        except psutil.Error:
            pass


@_JOBS
def test_whatsapp_bridge_starts_in_the_gateway_job_and_dies_with_it(tmp_path, job_flags):
    k = _kernel32()
    job = _job(job_flags)
    closed = False
    driver, bridge = None, None
    try:
        driver, bridge = _run_in_job(job, _OWNER, tmp_path / "bridge.pid")
        assert bridge is not None, f"bridge spawn failed: gateway exited {driver.poll()} ({_DENIED} = WinError 5)"
        assert _in_job(k, bridge, job), "the bridge broke away from the gateway's job"
        closed = bool(k.CloseHandle(job))  # the launching app quits: its kill-on-close job tears down
        assert closed
        try:
            psutil.Process(bridge).wait(timeout=20)
        except psutil.NoSuchProcess:
            pass
        except psutil.TimeoutExpired:
            pytest.fail("the bridge outlived the job its gateway runs in")
    finally:
        if driver is not None and driver.poll() is None:
            driver.kill()
        _kill(bridge)
        if not closed:
            k.CloseHandle(job)


@_JOBS
def test_detached_launch_starts_and_breaks_away_when_the_parent_allows(tmp_path, job_flags):
    k = _kernel32()
    job = _job(job_flags)
    driver, child = None, None
    try:
        driver, child = _run_in_job(job, _DESKTOP_LAUNCH, tmp_path / "child.pid")
        assert child is not None, f"detached launch failed: driver exited {driver.poll()} ({_DENIED} = WinError 5)"
        assert _in_job(k, child, job) is not bool(job_flags & _BREAKAWAY_OK), (
            "a detached child must break away exactly when the parent's job allows it")
    finally:
        if driver is not None and driver.poll() is None:
            driver.kill()
        _kill(child)
        k.CloseHandle(job)
