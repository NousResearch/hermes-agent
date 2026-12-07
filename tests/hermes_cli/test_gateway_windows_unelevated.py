"""An elevated detached Windows gateway moves to the desktop's normal token (#159572)."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

from hermes_cli.gateway_windows_unelevated import ShellProcess, should_hand_to_shell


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
import json, os, sys, time
from hermes_dir_acl import process_elevation
out, done = sys.argv[1], sys.argv[2]
print("stdout-159572", flush=True)
with open(out + ".tmp", "w", encoding="utf-8") as f:
    json.dump({"elevated": process_elevation(), "env": os.environ.get("PROBE_159572")}, f)
os.replace(out + ".tmp", out)
deadline = time.monotonic() + 60
while not os.path.exists(done) and time.monotonic() < deadline:
    time.sleep(0.2)
"""


@pytest.mark.platforms("windows")
def test_a_child_started_under_a_filtered_parent_runs_on_its_normal_token(tmp_path):
    """From this elevated process, a child of a filtered-token parent gets the parent's token, not
    ours, keeps the environment it was given (non-BMP text included) and writes to the stdio log."""
    import psutil

    from hermes_cli.gateway_windows_unelevated import spawn_as_child_of
    from hermes_dir_acl import process_elevation
    from tests.e2e.core.windows_update._tokens import StandardUserProcess, hand_to_user

    if not process_elevation():
        pytest.skip("needs an elevated session (the Windows runner's)")
    hand_to_user(tmp_path)  # the filtered child writes its report here
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    parent = StandardUserProcess([sys.executable, "-c", "import time; time.sleep(120)"], cwd=tmp_path, env=env,
                                 log=tmp_path / "parent.log")
    out, done, log = tmp_path / "child.json", tmp_path / "done", tmp_path / "gateway-stdio.log"
    try:
        pid = spawn_as_child_of(parent.pid, [sys.executable, "-c", _REPORT, str(out), str(done)], cwd=str(tmp_path),
                                env={**env, "PROBE_159572": "kept \U0001f41b"}, stdio_log=str(log))
        child = psutil.Process(pid)
        deadline = time.monotonic() + 60
        while not out.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        assert child.ppid() == parent.pid
        assert json.loads(out.read_text(encoding="utf-8-sig")) == {"elevated": False, "env": "kept \U0001f41b"}
        done.touch()
        child.wait(60)
        assert "stdout-159572" in log.read_text(encoding="utf-8-sig", errors="replace")
    finally:
        done.touch()
        psutil.Process(parent.pid).kill()
