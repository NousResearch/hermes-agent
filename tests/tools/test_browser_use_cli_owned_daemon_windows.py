"""LIVE Windows: a Browser Use harness daemon dies with the Hermes process that drove it (#121095).

The Windows arm of ``test_browser_use_cli_owned_daemon.py``: the harness detaches its daemon, so a killed
Hermes left it running for good. Real processes and real job objects; the owner stands in for the gateway.
"""

import os
import subprocess
import sys
import threading
from pathlib import Path

import psutil
import pytest

from hermes_cli import process_identity
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("windows")

_DAEMON = (  # publishes its own pid from inside the running module, as the real harness does
    "import json, os, sys, time\n"
    "tmp = sys.argv[1] + '.tmp'\n"
    "with open(tmp, 'w', encoding='utf-8') as f: f.write(json.dumps({'pid': os.getpid()}))\n"
    "os.replace(tmp, sys.argv[1])\n"
    "time.sleep(300)\n"
)

# argv: the daemon's pid file, its spawn tag ("": the owner's own, as browser_exec gives it)
_OWNER = (
    "import os, subprocess, sys, time\n"
    "from pathlib import Path\n"
    "from hermes_cli.process_identity import SPAWN_ENV_VAR, attach_self_to_kill_on_close_job, spawn_owned\n"
    "from tools import browser_use_cli\n"
    "attach_self_to_kill_on_close_job()\n"  # the gateway's boot step
    "pid_file, tag = Path(sys.argv[1]), sys.argv[2]\n"
    "env = browser_use_cli._base_subprocess_env()\n"
    "if tag: env[SPAWN_ENV_VAR] = tag\n"
    "sleeper = [sys.executable, '-c', 'import time; time.sleep(300)']\n"
    "child = spawn_owned(sleeper, purpose='test', stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)\n"
    "flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW\n"  # browser_harness._ipc.spawn_kwargs
    "d = subprocess.Popen([sys.executable, '-m', 'browser_harness.daemon', str(pid_file)], cwd=pid_file.parent.parent,\n"
    "                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, creationflags=flags, env=env)\n"
    "print(d.pid, flush=True)\n"  # first, so the test can reap the daemon whatever happens next
    "deadline = time.monotonic() + 60\n"
    "call = {'BH_RUNTIME_DIR': str(pid_file.parent)}\n"
    "while not pid_file.exists() or (owned := browser_use_cli._own_harness_daemon(call)) is None:\n"
    "    if time.monotonic() > deadline: raise SystemExit('the harness daemon never became ownable')\n"
    "    time.sleep(0.05)\n"
    "print(owned, browser_use_cli._published_daemon_pid(call), child.pid, flush=True)\n"
    "time.sleep(300)\n"
)


@pytest.fixture
def run_owner(tmp_path):
    """Start an owner that drives a detached daemon; returns (owner, owned?, daemon, another owned child)."""
    package = tmp_path / "browser_harness"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "daemon.py").write_text(_DAEMON, encoding="utf-8")
    (tmp_path / "runtime").mkdir()
    started: list[psutil.Process] = []

    def run(tag: str = ""):
        env = dict(os.environ, HERMES_HOME=str(tmp_path / "home"), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        owner = psutil.Popen([sys.executable, "-c", _OWNER, str(tmp_path / "runtime" / "bu-default.pid"), tag],
                             env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
        started.append(owner)
        watchdog = threading.Timer(90, owner.kill)  # a wedged owner ends the reads below
        watchdog.start()
        try:
            started.append(psutil.Process(int(owner.stdout.readline())))
            owned, *pids = owner.stdout.readline().split()
        finally:
            watchdog.cancel()
        daemon, child = (psutil.Process(int(pid)) for pid in pids)
        started.extend((daemon, child))
        return owner, owned == "True", daemon, child

    yield run
    for proc in started:
        if proc.is_running():
            proc.kill()
    psutil.wait_procs(started, timeout=10)


def test_a_killed_owner_takes_its_harness_daemon_with_it(run_owner):
    """Also when the owner already holds another child: Windows refuses the daemon that child's job."""
    owner, owned, daemon, child = run_owner()
    owner.kill()
    wait_until(lambda: not daemon.is_running() and not child.is_running(), timeout=15,
               what="the harness daemon and the owned child to die with their killed owner")
    assert owned


def test_a_daemon_another_hermes_started_outlives_this_one(run_owner):
    owner, owned, daemon, child = run_owner(tag=process_identity.build_spawn_tag("browser-harness-daemon"))
    assert not owned
    owner.kill()
    wait_until(lambda: not child.is_running(), timeout=15, what="the owner's own child to die")
    assert daemon.is_running()
