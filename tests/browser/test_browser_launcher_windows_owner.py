"""LIVE Windows: private Chromium dies with its Hermes owner; a shared profile does not.

The launcher's ``_spawn_private_browser`` binds an ephemeral Chromium to this process's
owned-children kill-on-close job before it runs, so an abruptly killed owner takes the browser
and its helpers along. A persistent shared-profile Chromium must remain outside that job: other
Hermes processes can hold the same browser.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

from tests.waiting import pid_gone, wait_until

pytestmark = [pytest.mark.platforms("windows"), pytest.mark.live_system_guard_bypass]


_OWNER = """\
import json, os, sys, time
from browser import launcher

log_dir, ephemeral = sys.argv[1], sys.argv[2] == "1"
sleeper = [sys.executable, "-c", "import time; time.sleep(300)"]
spawn = launcher._spawn_private_browser if ephemeral else launcher._spawn
proc = spawn(sleeper, dict(os.environ), log_dir)
print(json.dumps({"pid": proc.pid}), flush=True)
time.sleep(300)
"""


def _start_owner(tmp_path: Path, *, ephemeral: bool):
    repo = Path(__file__).resolve().parents[2]
    script = tmp_path / "spawn_owner.py"
    script.write_text(_OWNER, encoding="utf-8")
    logs = tmp_path / "logs"
    logs.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ, HERMES_HOME=str(home), PYTHONPATH=str(repo))
    owner = subprocess.Popen(
        [sys.executable, str(script), str(logs), "1" if ephemeral else "0"],
        cwd=repo, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )
    try:
        line = owner.stdout.readline()
        if not line:
            stderr = owner.stderr.read()
            raise AssertionError(f"spawn owner exited before publishing its child: {stderr[-2000:]}")
        return owner, psutil.Process(int(json.loads(line)["pid"]))
    except BaseException:
        if owner.poll() is None:
            owner.kill()
        owner.wait(timeout=15)
        raise


def _stop_owner(owner, child) -> None:
    if owner.poll() is None:
        owner.kill()
    owner.wait(timeout=15)
    if child.is_running():
        child.kill()
    psutil.wait_procs([child], timeout=10)


def test_an_ephemeral_browser_dies_with_its_abruptly_killed_owner(tmp_path):
    owner, child = _start_owner(tmp_path, ephemeral=True)
    try:
        owner.kill()
        owner.wait(timeout=15)
        wait_until(lambda: pid_gone(child), timeout=15,
                   what="the ephemeral Chromium to die with its killed Hermes owner")
    finally:
        _stop_owner(owner, child)


def test_a_shared_profile_browser_outlives_its_killed_launcher(tmp_path):
    owner, child = _start_owner(tmp_path, ephemeral=False)
    try:
        owner.kill()
        owner.wait(timeout=15)
        assert child.is_running(), "a shared-profile Chromium must stay alive for its other holders"
    finally:
        _stop_owner(owner, child)
