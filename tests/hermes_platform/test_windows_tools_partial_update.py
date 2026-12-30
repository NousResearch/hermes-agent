"""Windows process cleanup on a partly updated install, without the resolver. What only Windows can show
runs there, against the real taskkill."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import psutil
import pytest

_RESOLVER = "hermes_platform.resolver.windows_system"
_CALLERS = (
    "agent.deadline", "agent.lsp.client", "cron.scheduler_script", "gateway.status_taskkill", "hermes_cli.main",
    "hermes_cli.bundle_migration.service_handoff", "hermes_cli.bundle_migration.services", "hermes_cli.clipboard",
    "hermes_cli.dashboard_procs", "hermes_cli.gateway_migrate_backends_windows", "hermes_cli.gateway_runtime_service",
    "hermes_cli.tools_config_cua", "hermes_cli.update_cmd", "hermes_cli.web_routers.profiles", "hermes_dir_acl",
    "speech.command_provider", "terminal_backends.process_registry", "tools.browser_use_cli",
)


@pytest.fixture
def no_resolver(monkeypatch):
    monkeypatch.setitem(sys.modules, _RESOLVER, None)  # importing it raises ModuleNotFoundError


def test_every_caller_imports_without_the_resolver(tmp_path):
    code = (f"import importlib, sys\nsys.modules[{_RESOLVER!r}] = None\n"
            f"for name in {_CALLERS!r}: importlib.import_module(name)\nprint('imported')")
    child = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2],
                           env={**os.environ, "HERMES_HOME": str(tmp_path)}, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120, check=False)
    assert child.stdout.split()[-1:] == ["imported"], child.stderr[-2000:]


def test_tools_run_by_name_without_the_resolver(no_resolver):
    from hermes_cli import update_cmd_windows
    from hermes_cli.bundle_migration import services

    assert update_cmd_windows._system_tool("taskkill") is None  # no ``executable=``: argv[0] is what runs
    assert services._system_tool("schtasks") is None


def _kill_probe(proc):
    from agent.deadline import kill_process_tree
    kill_process_tree(proc.pid)


def _kill_cron(proc):
    from cron.scheduler_script import _terminate_cron_script_process
    _terminate_cron_script_process(proc)


def _kill_speech(proc):
    from speech.command_provider import terminate_command_process_tree
    terminate_command_process_tree(proc)


def _kill_browser(proc):
    from tools.browser_use_cli import _kill_cli_process_group
    _kill_cli_process_group(proc)


def _kill_terminal(proc):
    from terminal_backends.process_registry import ProcessRegistry
    ProcessRegistry._terminate_host_pid(proc.pid)


def _kill_gateway(proc):
    from gateway.status_taskkill import taskkill_tree
    taskkill_tree(proc.pid)


def _kill_update(proc):
    from hermes_cli.update_cmd_windows import _stop_process_trees
    _stop_process_trees([proc.pid])


@pytest.fixture
def process_tree():
    """A running process, and its descendants including a grandchild that only a tree kill reaches."""
    grandchild = "import time; time.sleep(120)"
    child = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {grandchild!r}])"
    # The last argument names Hermes: two callers refuse to stop anything else.
    proc = subprocess.Popen([sys.executable, "-c", child, "hermes"], stdin=subprocess.DEVNULL)
    tree = []
    try:
        deadline = time.monotonic() + 30
        started = False
        while not started and time.monotonic() < deadline:
            time.sleep(0.1)
            with suppress(psutil.Error):  # a process still starting may refuse to show its command line
                tree = psutil.Process(proc.pid).children(recursive=True)
                started = any(p.cmdline()[-1:] == [grandchild] for p in tree)
        assert started, "the grandchild never started"
        yield proc, tree
    finally:
        for process in tree:
            with suppress(psutil.Error):
                process.kill()  # refuses a reused PID
        proc.kill()
        proc.wait(timeout=30)


@pytest.mark.platforms("windows")
@pytest.mark.parametrize(
    "kill", [_kill_probe, _kill_cron, _kill_speech, _kill_browser, _kill_terminal, _kill_gateway, _kill_update])
def test_real_tree_dies_without_the_resolver(no_resolver, process_tree, kill):
    proc, tree = process_tree
    kill(proc)
    proc.wait(timeout=30)
    assert not psutil.wait_procs(tree, timeout=30)[1]


@pytest.mark.platforms("windows")
def test_real_dashboard_process_stops_without_the_resolver(no_resolver, process_tree):
    from hermes_cli.dashboard_procs import _kill_pids_windows

    proc, _ = process_tree
    killed, failed = [], []
    _kill_pids_windows([proc.pid], killed, failed)  # this one stops single processes, not trees
    assert (killed, failed) == ([proc.pid], [])
    proc.wait(timeout=30)
