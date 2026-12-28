"""Update recovery children get a hidden console on Windows, never none.

A ``DETACHED_PROCESS`` child has no console, so each console program it starts (the restart's own
python helpers, schtasks, powershell, git) allocates a new one, and with Windows Terminal as the
default terminal each of those is a window over the user's desktop while the update recovers.
"""
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.platforms("windows")

_DETACHED_PROCESS = 0x00000008
_CREATE_NO_WINDOW = 0x08000000


def _completed(**_):
    return SimpleNamespace(returncode=0, stdout="", stderr="")


def test_profile_restart_runs_in_a_hidden_console(monkeypatch):
    from hermes_cli import update_restart_recovery as recovery

    seen = {}
    monkeypatch.setattr(recovery, "_child_environment", lambda profile=None: {})

    def run(argv, **kwargs):
        seen.update(kwargs)
        return _completed()

    assert recovery._run_profile_restart("default", run=run)
    assert seen["creationflags"] & _CREATE_NO_WINDOW
    assert not seen["creationflags"] & _DETACHED_PROCESS


def test_fresh_recovery_process_runs_in_a_hidden_console(monkeypatch):
    from hermes_cli import update_abort_recovery as abort_recovery

    seen = {}

    def run(argv, **kwargs):
        seen.update(kwargs)
        return _completed()

    monkeypatch.setattr(abort_recovery.subprocess, "run", run)
    abort_recovery._run_fresh_recovery_process(
        ["default"], {}, gateway_mode=False, recover_serve=False, skip_units=())
    assert seen["creationflags"] & _CREATE_NO_WINDOW
    assert not seen["creationflags"] & _DETACHED_PROCESS


_GRANDCHILD = (
    "import ctypes, json, sys; ids = (ctypes.c_uint * 8)(); "
    "sys.stdout.write(json.dumps(ctypes.windll.kernel32.GetConsoleProcessList(ids, 8)))"
)
_MIDDLE = (
    "import subprocess, sys; si = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=0); "
    f"sys.stdout.write(subprocess.run([sys.executable, '-c', {_GRANDCHILD!r}], capture_output=True, text=True, "
    "startupinfo=si).stdout)"
)


def _grandchild_console_members(flags: int) -> int:
    """Start a child with ``flags`` that runs a plain console grandchild; how many processes share its console.

    The grandchild starts with SW_HIDE only so the test itself shows no window: a new console is still
    a new console (one member), an inherited one has the parent in it too.
    """
    # The base interpreter: a venv's python.exe is a redirector that re-launches it, one more process
    # layer that would itself allocate the new console and hide what the flags do.
    python = getattr(sys, "_base_executable", None) or sys.executable
    out = subprocess.run([python, "-c", _MIDDLE], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                         creationflags=flags, timeout=60, check=True).stdout
    return json.loads(out)


def test_a_hidden_console_is_inherited_where_a_detached_child_makes_a_new_one():
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    # The grandchild joins the hidden console its parent owns: no console of its own, so no window.
    assert _grandchild_console_members(flags) >= 2
    # The old bundle: the parent has no console, so the grandchild allocates a new one (a window).
    assert _grandchild_console_members(subprocess.CREATE_NEW_PROCESS_GROUP | _DETACHED_PROCESS) == 1
