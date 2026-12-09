"""LIVE Windows: a hard-killed gateway takes its owned children down and nothing else.

A gateway-like parent runs the real startup self-attach, starts two owned children through
``spawn_owned`` (one with the detach flags the WhatsApp bridge passes, one that starts a plain
grandchild of its own), a detached child through
the documented detach path (``windows_detach_popen_kwargs``, retried without breakaway, as the
restart watcher spawns), and a plain child (what ``webbrowser.open`` starts). Then it is killed
with ``TerminateProcess``, which runs none of its cleanup. Only the owned trees may die with it.

Topology (real job objects, real processes): an enclosing job the test holds (KILL_ON_JOB_CLOSE
alone, as an IDE or agent host gives its children) > the job ``python.exe``'s launcher gives every
interpreter (KILL_ON_JOB_CLOSE | SILENT_BREAKAWAY_OK) > the parent. The enclosing job outlives the
parent, so a child that died with it was killed by the parent's own jobs.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("windows")  # native Windows only

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CREATE_SUSPENDED = 0x00000004
# The base interpreter, never a venv's Scripts\python.exe: that redirector adds a job of its own.
_PYTHON = getattr(sys, "_base_executable", None) or sys.executable

_PARENT = """\
import json, os, site, subprocess, sys, time
for entry in {path!r}:
    site.addsitedir(entry)
sys.path.insert(0, {repo!r})
from hermes_cli import process_identity
from hermes_cli._subprocess_compat import (
    windows_detach_flags, windows_detach_flags_without_breakaway, windows_detach_popen_kwargs)

sleeper = [sys.executable, "-c", "import time; time.sleep(120)"]
# The owned child starts a plain grandchild, as the bridge's node or a slash worker's shell does.
spawner = [sys.executable, "-c", "import os, subprocess, sys, time; "
           "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
           "open(sys.argv[1] + '.tmp', 'w').write(str(g.pid)); os.replace(sys.argv[1] + '.tmp', sys.argv[1]); "
           "time.sleep(120)", {out!r} + ".grandchild"]
quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
attached = process_identity.attach_self_to_kill_on_close_job()
owned = process_identity.spawn_owned(spawner, purpose="test-owned", **quiet)
# The WhatsApp bridge's call: an owner passing the detach flags still owns the child.
bridge = process_identity.spawn_owned(sleeper, purpose="test-bridge", creationflags=windows_detach_flags(), **quiet)
try:
    detached = subprocess.Popen(sleeper, **quiet, **windows_detach_popen_kwargs())
except OSError:
    detached = subprocess.Popen(sleeper, **quiet, creationflags=windows_detach_flags_without_breakaway())
plain = subprocess.Popen(sleeper, **quiet)
with open({out!r} + ".tmp", "w", encoding="utf-8") as fh:
    json.dump({{"attached": attached, "owned": owned.pid, "bridge": bridge.pid, "detached": detached.pid, "plain": plain.pid}}, fh)
os.replace({out!r} + ".tmp", {out!r})
time.sleep(120)
"""


def _kernel32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k.AssignProcessToJobObject.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL
    return k


def _alive_after_parent_kill(tmp_path: Path, job_flags=(0, 0x1000)) -> tuple[bool, dict[str, bool]]:
    """Run the parent in kill-on-close jobs with ``job_flags`` added (outermost first; default: the
    topology above), kill it, and return (attached, {child: alive})."""
    import psutil

    from hermes_cli.update_lock import new_kill_on_close_job, resume_suspended_child
    from tests.waiting import wait_until

    k = _kernel32()
    out = tmp_path / "children.json"
    script = tmp_path / "parent.py"
    script.write_text(_PARENT.format(path=[p for p in sys.path if p], repo=str(_REPO_ROOT), out=str(out)),
                      encoding="utf-8")
    jobs = [new_kill_on_close_job(flags) for flags in job_flags]
    children: dict[str, int] = {}
    try:
        parent = subprocess.Popen([_PYTHON, "-I", str(script)], cwd=str(tmp_path), creationflags=_CREATE_SUSPENDED)
        for job in jobs:  # outermost first: each later job nests inside the one before
            if not k.AssignProcessToJobObject(job, int(parent._handle)):
                error = ctypes.get_last_error()
                parent.kill()
                pytest.fail(f"AssignProcessToJobObject failed (winerror={error})")
        resume_suspended_child(parent)
        grandchild_file = Path(f"{out}.grandchild")
        wait_until(lambda: (out.exists() and grandchild_file.exists()) or parent.poll() is not None,
                   timeout=60, what="the parent's children")
        assert out.exists() and grandchild_file.exists(), f"parent exited {parent.poll()} before its children"
        report = json.loads(out.read_text(encoding="utf-8-sig"))
        children = {name: report[name] for name in ("owned", "bridge", "detached", "plain")}
        children["grandchild"] = int(grandchild_file.read_text(encoding="utf-8-sig"))
        procs = {name: psutil.Process(pid) for name, pid in children.items()}
        parent.kill()  # TerminateProcess: no atexit, no cleanup, like a crash or Task Manager kill
        parent.wait(timeout=30)
        psutil.wait_procs([procs[name] for name in ("owned", "bridge", "grandchild")], timeout=10)
        return report["attached"], {name: proc.is_running() for name, proc in procs.items()}
    finally:
        for pid in children.values():  # the detached child may sit outside every job we hold
            try:
                psutil.Process(pid).kill()
            except psutil.Error:
                pass
        for job in jobs:
            k.CloseHandle(job)


def test_hard_killed_gateway_takes_owned_children_and_leaves_the_rest(tmp_path):
    expected = {"owned": False, "bridge": False, "grandchild": False, "detached": True, "plain": True}
    assert _alive_after_parent_kill(tmp_path) == (True, expected)
