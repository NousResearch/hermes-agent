"""An elevated detached Windows gateway moves to the desktop's normal token (#159572)."""

from __future__ import annotations

import json
import os
import sys

import pytest

from hermes_cli.gateway_windows_unelevated import (
    KEEP_ELEVATION_FLAG, ShellProcess, restart_keeps_elevation, should_hand_to_shell)
from tests.waiting import wait_until


_KEPT = ["python", "-m", "hermes_cli.main", "gateway", "run", KEEP_ELEVATION_FLAG]
_PLAIN = ["python", "-m", "hermes_cli.main", "gateway", "run"]


@pytest.mark.parametrize(("target_pid", "argv", "elevated", "requested", "expected"), [
    (7, _PLAIN, False, True, False),   # an administrator's restart never upgrades a normal gateway
    (7, _KEPT, False, True, False),    # nor one carrying the flag but running normally (replayed)
    (7, _PLAIN, True, True, False),    # an accidental elevation (logon task, install) still moves
    (7, _PLAIN, None, True, False),    # an unreadable token keeps nothing
    (7, _KEPT, True, False, True),     # a gateway whose starter chose elevation keeps it
    (None, None, None, True, True),    # /restart: the old gateway exited and vouched for itself
    (None, None, None, False, False),  # Desktop / dashboard / scripts start at the normal level
])
def test_a_restart_keeps_only_the_elevation_the_replaced_gateway_chose(target_pid, argv, elevated, requested,
                                                                        expected):
    assert restart_keeps_elevation(target_pid=target_pid, target_argv=argv, target_elevated=elevated,
                                   requested=requested) is expected


def test_the_keep_flag_reaches_the_restart_and_the_respawned_run():
    """``/restart`` runs ``gateway restart --keep-elevation`` and the replacement runs ``gateway run
    --keep-elevation``: a parser that refused either would leave the gateway down after the stop."""
    import argparse

    from hermes_cli.subcommands import gateway as gateway_subcommands

    parser = argparse.ArgumentParser()
    gateway_subcommands.build_gateway_parser(parser.add_subparsers(dest="command"), cmd_gateway=lambda *_: None,
                                             cmd_proxy=lambda *_: None, cmd_gateway_enroll=lambda *_: None)
    for verb in ("restart", "run"):
        assert parser.parse_args(["gateway", verb, KEEP_ELEVATION_FLAG]).keep_elevation is True
        assert parser.parse_args(["gateway", verb]).keep_elevation is False


@pytest.mark.parametrize(("own_elevated", "shell", "expected"), [
    (True, ShellProcess(10, 1, True, False), True),     # filtered desktop of this user: move there
    (False, ShellProcess(10, 1, True, False), False),   # already unelevated
    (True, ShellProcess(10, 1, True, True), False),     # elevated desktop: every window attaches as is
    (True, ShellProcess(10, 1, True, None), False),     # unreadable shell token
    (True, ShellProcess(10, 1, False, False), False),   # another account's desktop: never its token
    (True, ShellProcess(10, 2, True, False), False),    # another session's desktop
    (True, ShellProcess(10, None, True, False), False),
    (True, None, False),                                # no desktop shell (session 0, before logon)
])
def test_only_this_users_filtered_desktop_in_this_session_takes_the_gateway(own_elevated, shell, expected):
    assert should_hand_to_shell(own_elevated=own_elevated, own_session=1, shell=shell) is expected


# The child reports atomically, then waits for the test to read its parent before it exits.
_REPORT = """
import json, os, sys
from hermes_dir_acl import process_elevation
from tests.waiting import wait_until
out, done = sys.argv[1], sys.argv[2]
print("stdout-159572", flush=True)
with open(out + ".tmp", "w", encoding="utf-8") as f:
    json.dump({"elevated": process_elevation(), "env": os.environ.get("PROBE_159572")}, f)
os.replace(out + ".tmp", out)
wait_until(lambda: os.path.exists(done), timeout=60, what="the test's release")
"""


@pytest.mark.platforms("windows")
def test_a_child_started_under_a_filtered_parent_runs_on_its_normal_token(tmp_path):
    """From this elevated process, a child of a filtered-token parent gets the parent's token, not
    ours, keeps the environment it was given (non-BMP text included) and writes to the stdio log."""
    import ctypes
    from ctypes import wintypes

    import psutil

    from hermes_cli.gateway_windows_unelevated import spawn_as_child_of
    from hermes_dir_acl import process_elevation
    from tests.e2e.core.windows_update._tokens import StandardUserProcess, hand_to_user

    if not process_elevation():
        pytest.skip("needs an elevated session (the Windows runner's)")
    hand_to_user(tmp_path)  # the filtered child writes its report here
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    parent = StandardUserProcess([sys.executable, "-c", "import threading; threading.Event().wait(120)"], cwd=tmp_path, env=env,
                                 log=tmp_path / "parent.log")
    out, done, log = tmp_path / "child.json", tmp_path / "done", tmp_path / "gateway-stdio.log"
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        process = kernel32.OpenProcess(0x1000 | 0x0080 | 0x0040, False, parent.pid)  # query, create, dup
        assert process, "harness: cannot open the filtered parent"
        pid = spawn_as_child_of(process, [sys.executable, "-c", _REPORT, str(out), str(done)], cwd=str(tmp_path),
                                env={**env, "PROBE_159572": "kept \U0001f41b"}, stdio_log=str(log))
        kernel32.CloseHandle(process)
        child = psutil.Process(pid)
        wait_until(out.exists, timeout=60, what="the child's report")
        assert child.ppid() == parent.pid
        assert json.loads(out.read_text(encoding="utf-8-sig")) == {"elevated": False, "env": "kept \U0001f41b"}
        done.touch()
        child.wait(60)
        assert "stdout-159572" in log.read_text(encoding="utf-8-sig", errors="replace")
    finally:
        done.touch()
        psutil.Process(parent.pid).kill()
