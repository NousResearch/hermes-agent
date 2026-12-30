"""When memory runs out, the kernel kills a command an agent runs before the Hermes process that
started it, also where no systemd runs the machine (a container). At an equal score it picks the
largest process, which is often the gateway with every chat in it. No mark where one kill would end
more than the command: on a systemd machine (a unit stops as a whole by default; a command in its
own scope is still marked) and in a cgroup with ``memory.oom.group`` (Kubernetes)."""

import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.terminal_backends.test_agent_job_priority import (
    _background, _background_pty, _code_kernel, _cron_script, _foreground,
)

pytestmark = pytest.mark.platforms("linux")

SHOW = 'read -r n </proc/self/oom_score_adj; echo "OOM=$n"'
SCORE = Path("/proc/self/oom_score_adj")
needs_choom = pytest.mark.skipif(shutil.which("choom") is None, reason="choom (util-linux) is not installed")


@pytest.fixture
def real_check(tmp_path, monkeypatch):
    """Let ``unscoped_oom_prefix`` look for ``choom`` itself, with nothing remembered, as on a
    machine that systemd does not run (the test host usually is one that it does run)."""
    from gateway import systemd_scope

    monkeypatch.setattr(systemd_scope, "_SYSTEMD_RUNTIME_DIR", str(tmp_path / "no-systemd"), raising=False)
    monkeypatch.setattr(systemd_scope, "_CGROUP_ROOT", tmp_path / "no-cgroup", raising=False)
    monkeypatch.setattr(systemd_scope, "_unscoped_oom_prefix", None, raising=False)
    monkeypatch.setattr(systemd_scope, "_unscoped_oom_retry_at", 0.0, raising=False)
    monkeypatch.setattr(systemd_scope, "_scope_degraded_warned", set())


@pytest.fixture
def own_score(real_check):
    """This process's score, below 1000 for the test: a run that an agent's command started has 1000
    itself, so a command could not be told from Hermes."""
    before = SCORE.read_text(encoding="utf-8")
    if int(before) == 1000:
        try:
            SCORE.write_text("200", encoding="utf-8")
        except OSError:
            pytest.skip("this process has the highest score and may not lower it")
    yield int(SCORE.read_text(encoding="utf-8"))
    SCORE.write_text(before, encoding="utf-8")


def _script(path, body):
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _file_search(command, tmp_path, monkeypatch):
    from terminal_backends.local import LocalEnvironment
    from tools.builtin.files.operations import ShellFileOperations

    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        ops = ShellFileOperations(env, cwd=str(tmp_path))
        return ops.searcher._run_rg_native(["sh", "-c", shlex.quote(command)], 5, timeout=30).stdout
    finally:
        env.cleanup()


@pytest.mark.parametrize(
    "run", [_foreground, _background, _background_pty, _cron_script, _code_kernel, _file_search])
@needs_choom
def test_agent_command_is_killed_before_hermes(run, own_score, tmp_path, monkeypatch):
    found = re.search(r"OOM=(-?\d+)", run(SHOW, tmp_path, monkeypatch))
    assert found and int(found[1]) == 1000
    assert int(SCORE.read_text(encoding="utf-8")) == own_score


@pytest.mark.parametrize(
    "run", [_foreground, _background, _background_pty, _cron_script, _code_kernel, _file_search])
@needs_choom
def test_agent_command_in_a_systemd_unit_is_not_marked(run, own_score, tmp_path, monkeypatch):
    """The kernel would pick the marked command first, also when another program used the memory,
    and systemd would then stop the unit that holds it: the gateway, or a terminal tab."""
    from gateway import systemd_scope

    (tmp_path / "systemd").mkdir()
    monkeypatch.setattr(systemd_scope, "_SYSTEMD_RUNTIME_DIR", str(tmp_path / "systemd"), raising=False)
    found = re.search(r"OOM=(-?\d+)", run(SHOW, tmp_path, monkeypatch))
    assert found and int(found[1]) == own_score


@needs_choom
@pytest.mark.skipif(not os.path.isdir("/run/systemd/system"), reason="systemd does not run this machine")
def test_the_machine_that_systemd_runs_is_recognised(monkeypatch):
    from gateway import systemd_scope

    monkeypatch.setattr(systemd_scope, "_unscoped_oom_prefix", None, raising=False)
    assert systemd_scope.unscoped_oom_prefix() == []


@needs_choom
@pytest.mark.skipif(not os.path.exists("/sys/fs/cgroup/cgroup.controllers"), reason="no cgroup v2 here")
@pytest.mark.parametrize("group, marked", [("0", True), ("1", False)])
def test_no_mark_where_one_kill_takes_the_whole_cgroup(group, marked, own_score, tmp_path, monkeypatch):
    """Kubernetes sets ``memory.oom.group`` on its containers. A marked idle command would be picked
    when another pod used the node's memory, and the kernel would then end the whole container."""
    from gateway import systemd_scope

    (tmp_path / "cgroup").mkdir()
    (tmp_path / "cgroup" / "memory.oom.group").write_text(f"{group}\n", encoding="utf-8")
    monkeypatch.setattr(systemd_scope, "_CGROUP_ROOT", tmp_path / "cgroup", raising=False)
    found = re.search(r"OOM=(-?\d+)", _foreground(SHOW, tmp_path, monkeypatch))
    assert found and int(found[1]) == (1000 if marked else own_score)


@pytest.mark.spawns_gateway_lookalike  # a stub named hermes that prints its score and exits
def test_a_hermes_server_started_by_a_command_is_not_killed_first(own_score, tmp_path, monkeypatch):
    hermes = _script(tmp_path / "hermes", SHOW)
    for spawn in (_foreground, _background):
        assert f"OOM={own_score}" in spawn(f"{hermes} gateway run --force", tmp_path, monkeypatch)


KANBAN_WORKER = """
from argparse import Namespace
from hermes_cli import kanban_db as kb, kanban_db_dispatch as kbd, kanban_ops
from hermes_cli.kanban_db_connect import connect
with connect() as conn:
    kb.create_task(conn, title="t", assignee="default")
kbd._worker_argv = lambda *a: ["/bin/sh", "-c", f'cat /proc/self/oom_score_adj > {start}/score']
kanban_ops._cmd_dispatch(Namespace(max=None, dry_run=False, json=True))
os.wait()
"""
KANBAN_DAEMON = """
from argparse import Namespace
from hermes_cli import kanban_db_dispatch as kbd, kanban_ops
kbd.run_daemon = lambda **kwargs: shutil.copyfile("/proc/self/oom_score_adj", "score")
kanban_ops._cmd_daemon(Namespace(force=True, interval=60, max=None))
"""
ACP_SERVER = """
import acp
from acp_adapter import entry
async def serve(*args, **kwargs):
    shutil.copyfile("/proc/self/oom_score_adj", "score")
acp.run_agent = serve
entry.main([])
"""
MODEL_PROXY = """
from types import SimpleNamespace
from hermes_cli.proxy import cli
async def serve(*args, **kwargs):
    shutil.copyfile("/proc/self/oom_score_adj", "score")
cli.AIOHTTP_AVAILABLE, cli.run_server = True, serve
cli.get_adapter = lambda name: SimpleNamespace(name=name, display_name=name, is_authenticated=lambda: True)
cli.cmd_proxy_start(SimpleNamespace(provider="nous", host=None, port=None))
"""


@pytest.mark.parametrize("start", [KANBAN_WORKER, KANBAN_DAEMON, ACP_SERVER, MODEL_PROXY],
                         ids=["kanban-worker", "kanban-daemon", "acp", "proxy"])
@needs_choom
def test_a_long_lived_hermes_process_from_a_command_goes_back_to_a_service_score(start, tmp_path):
    """It outlives the command, so it must not be killed in the place of a later job."""
    root = str(Path(__file__).resolve().parents[2])
    env = {k: v for k, v in os.environ.items() if k != "INVOCATION_ID"}  # no systemd scope for the worker
    env.update(PYTHONPATH=root, HERMES_HOME=str(tmp_path / "home"), HERMES_KANBAN_DB=str(tmp_path / "board.db"))
    (tmp_path / "home").mkdir()
    result = subprocess.run(
        [str(shutil.which("choom")), "-n", "1000", "--", sys.executable, "-c",
         f"import os, shutil\nstart = os.getcwd()\n{start}"],
        cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
        stdin=subprocess.DEVNULL)
    assert (tmp_path / "score").exists(), result.stderr
    assert (tmp_path / "score").read_text(encoding="utf-8").strip() == "200"


@pytest.mark.parametrize("choom", ["refused", "missing"])
def test_a_command_still_runs_where_its_score_cannot_be_raised(choom, own_score, tmp_path, monkeypatch):
    from hermes_cli._subprocess_compat import agent_job_prefix

    if choom == "refused":
        _script(tmp_path / "choom", "exit 1")
    monkeypatch.setenv("PATH", str(tmp_path))
    result = subprocess.run([*agent_job_prefix("make"), "/bin/bash", "-c", f"{SHOW}; exit 7"], check=False,
                            capture_output=True, text=True, encoding="utf-8", timeout=30, stdin=subprocess.DEVNULL)
    assert (result.returncode, result.stdout.strip()) == (7, f"OOM={own_score}")


@needs_choom
def test_a_check_that_was_killed_is_made_again(real_check, tmp_path, monkeypatch, caplog):
    """The check itself has the highest score, so it can be the kernel's victim. That says nothing
    about ``choom``: remembering it would leave every later command unmarked."""
    from hermes_cli._subprocess_compat import agent_job_prefix

    _script(tmp_path / "choom", "kill -9 $$")
    with monkeypatch.context() as patched:
        patched.setenv("PATH", str(tmp_path))
        assert "1000" not in agent_job_prefix("make")
    assert "1000" in agent_job_prefix("make")
    assert "choom" not in caplog.text


@needs_choom
def test_a_check_that_times_out_is_made_again_later(real_check, monkeypatch):
    """A busy host is not a verdict, but the next commands must not each wait for the timeout."""
    from gateway import systemd_scope
    from hermes_cli._subprocess_compat import agent_job_prefix

    checks = []

    def busy(argv, **kwargs):
        checks.append(argv)
        raise subprocess.TimeoutExpired(argv, 3)

    with monkeypatch.context() as patched:
        patched.setattr(subprocess, "run", busy)
        for _ in range(3):
            assert "1000" not in agent_job_prefix("make")
    assert len(checks) == 1
    assert systemd_scope._unscoped_oom_retry_at > time.monotonic()
    monkeypatch.setattr(systemd_scope, "_unscoped_oom_retry_at", time.monotonic())
    assert "1000" in agent_job_prefix("make")


def test_a_choom_that_cannot_start_is_logged_once_and_tried_again_later(real_check, tmp_path, monkeypatch, caplog):
    from gateway import systemd_scope
    from hermes_cli._subprocess_compat import agent_job_prefix

    _script(tmp_path / "choom", "").write_bytes(b"not a program")  # executable, but exec refuses it
    monkeypatch.setenv("PATH", str(tmp_path))
    for _ in range(3):
        assert "1000" not in agent_job_prefix("make")
    assert len([r for r in caplog.records if "choom" in r.getMessage()]) == 1
    assert systemd_scope._unscoped_oom_retry_at > time.monotonic()


@needs_choom
def test_commands_that_start_together_share_one_check(real_check, monkeypatch):
    from hermes_cli._subprocess_compat import agent_job_prefix

    checks, second_check, run = [], threading.Event(), subprocess.run

    def held(argv, **kwargs):
        checks.append(argv)
        if len(checks) > 1:
            second_check.set()
        second_check.wait(timeout=0.5)  # time for the other commands to start their own check
        return run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", held)
    with ThreadPoolExecutor(8) as pool:
        prefixes = list(pool.map(agent_job_prefix, ["make"] * 8))
    assert len(checks) == 1
    assert all("1000" in prefix for prefix in prefixes)


@pytest.mark.parametrize("entry", ["", "."])
@needs_choom
def test_choom_is_not_taken_from_the_working_directory(entry, real_check, tmp_path, monkeypatch):
    from hermes_cli._subprocess_compat import agent_job_prefix

    _script(tmp_path / "choom", 'shift 3; exec "$@"')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join([entry, os.environ["PATH"]]))
    prefix = agent_job_prefix("make")
    assert "1000" in prefix
    assert os.path.isabs(prefix[0]) and Path(prefix[0]).parent != tmp_path


def test_a_score_that_cannot_be_raised_is_logged_once(real_check, tmp_path, monkeypatch, caplog):
    from hermes_cli._subprocess_compat import agent_job_prefix

    monkeypatch.setenv("PATH", str(tmp_path))
    for _ in range(3):
        agent_job_prefix("make")
    assert len([r for r in caplog.records if "choom" in r.getMessage()]) == 1
