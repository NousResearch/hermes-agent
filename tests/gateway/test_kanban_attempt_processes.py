"""A card attempt the board ends takes every process it started along, and nothing else (#77862).

Real processes and the real watcher: a stand-in worker, leading its own session as WORKER_POPEN does,
starts one child per case under ``_watch_submitter``, then the dispatcher's spawned worker is gone.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from gateway.session_managed_worker import WORKER_POPEN

_WORKER = """
import json, os, sqlite3, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
from agent.turn_lineage import mark_turn_child_env
from gateway.session_kanban import _watch_submitter
from hermes_cli.process_identity import host_service_pids, own_process_groups
from terminal_backends.process_registry import process_registry

SLEEP = [sys.executable, "-c", "import time; print(flush=True); time.sleep(120)"]
SERVICE = [sys.executable, "-c", "import time; from hermes_cli.process_identity import register_self; "
           "register_self('serve'); print(flush=True); time.sleep(120)"]
GATEWAY = [sys.executable, sys.argv[2], "gateway", "run"]  # as `hermes gateway run`: in no ledger
DAEMON = [sys.executable, "-c", "import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', "
          "'import time; time.sleep(120)'], start_new_session=True, stdout=subprocess.DEVNULL); print(p.pid, flush=True)"]

def start(argv, env=None, **kwargs):
    env = mark_turn_child_env(dict(os.environ)) if env is None else env
    child = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, text=True, **kwargs)
    return child, child.stdout.readline().strip()

def job(persist):
    env = mark_turn_child_env(dict(os.environ))
    return process_registry._spawn_job(SimpleNamespace(), SLEEP, persist, env=env).pid

def in_one_group(argv, env=None):
    # A marked shell and argv beside it in the shell's group, as `argv & wait` runs.
    shell, pid = start(["/bin/sh", "-c", '"$@" & echo $!; wait', "sh", *argv], env, start_new_session=True)
    return shell.pid, int(pid)

def supervised_service():
    # The same in a running foreground command, whose group is supervised since its spawn.
    shell, service = in_one_group(SERVICE)
    own_process_groups([shell])
    return shell, service

other = dict(os.environ, HERMES_TURN_LINEAGE="another-attempt")
board = sqlite3.connect(sys.argv[1], isolation_level=None)
board.execute("CREATE TABLE task_runs (id, worker_pid, worker_started_at)")
board.execute("INSERT INTO task_runs VALUES (1, NULL, NULL)")
_watch_submitter(Path(sys.argv[1]), 1)
shell, gateway = in_one_group(GATEWAY)
fg_shell, fg_service = supervised_service()
mixed_shell, unmarked = in_one_group(["env", "-u", "HERMES_TURN_LINEAGE", "sleep", "120"])
IGNORES_TERM = [sys.executable, "-c", "import signal, time; signal.signal(15, signal.SIG_IGN); print(flush=True); time.sleep(120)"]
pids = {
    "shell_beside_gateway": shell,
    "KEEP gateway_in_shell_group": gateway,
    "command_beside_service": fg_shell,
    "KEEP service_in_command_group": fg_service,
    "shell_beside_unmarked": mixed_shell,
    "KEEP unmarked_in_shell_group": unmarked,
    "ignores_term": start(IGNORES_TERM, start_new_session=True)[0].pid,
    "own_group": start(SLEEP, process_group=0)[0].pid,
    "own_session": start(SLEEP, start_new_session=True)[0].pid,
    "daemon": int(start(DAEMON)[1]),
    "background_job": job(False),
    "KEEP persisted_job": job(True),
    "KEEP other_attempt": start(SLEEP, other, start_new_session=True)[0].pid,
    "KEEP host_service": start(SERVICE, start_new_session=True)[0].pid,
}
while not {fg_service, pids["KEEP host_service"]} <= host_service_pids():
    time.sleep(.05)
sys.__stdout__.write(json.dumps(pids) + "\\n")
sys.__stdout__.flush()
submitter = subprocess.Popen([sys.executable, "-c", ""])
submitter.wait()
board.execute("UPDATE task_runs SET worker_pid=?", (submitter.pid,))
time.sleep(60)
"""


def _alive(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass  # cleanup kills our own grandchildren after init adopted them
def test_an_ended_attempt_takes_exactly_its_own_processes(tmp_path):
    env = dict(os.environ, HERMES_HOME=str(tmp_path), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    env.pop("HERMES_TURN_LINEAGE", None)
    hermes = tmp_path / "hermes"
    hermes.write_text("import time; time.sleep(120)", encoding="utf-8")
    worker = subprocess.Popen([sys.executable, "-c", _WORKER, str(tmp_path / "board.db"), str(hermes)], env=env, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                              **WORKER_POPEN)
    pids = {}
    try:
        for line in worker.stdout:  # the jobs share this pipe: skip their lines
            if line.startswith("{"):
                pids = json.loads(line)
                break
        assert pids and worker.wait(timeout=30) != 0
        kept = {name for name in pids if name.startswith("KEEP")}
        deadline = time.monotonic() + 20
        while any(_alive(pid) for name, pid in pids.items() if name not in kept) and time.monotonic() < deadline:
            time.sleep(.1)
        assert {name for name, pid in pids.items() if _alive(pid)} == kept
    finally:
        worker.stdout.close()
        for pid in pids.values():
            if _alive(pid):
                os.kill(pid, 9)
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=5)
