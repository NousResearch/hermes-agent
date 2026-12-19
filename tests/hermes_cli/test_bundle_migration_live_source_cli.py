"""A first bundled launch over a live source install (#125437 facet V): the old install's own
`hermes update` and `hermes dashboard` processes, found from the real process table."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hermes_cli.bundle_migration import inspect_source_install, migrate_from_source
from tests.waiting import wait_until
from tests.hermes_cli.bundle_migration_test_support import _fake_bundle_root, _init_source_repo, _seed_hermes_home


def _wait_started(proc: subprocess.Popen, marker: str) -> subprocess.Popen:
    import psutil

    def started() -> bool:  # its argv is readable once the interpreter is up
        try:
            return any(marker in arg for arg in psutil.Process(proc.pid).cmdline())
        except psutil.Error:
            return False

    wait_until(started, timeout=30)
    return proc


def _start_source_hermes(source_root: Path, hermes_home: Path, *command: str) -> subprocess.Popen:
    """The old install's console entry point: python <checkout>\\venv\\...\\hermes <cmd>."""
    entry = source_root / "venv" / ("Scripts" if os.name == "nt" else "bin") / "hermes"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text("import time\ntime.sleep(120)\n", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(entry), *command], env={**os.environ, "HERMES_HOME": str(hermes_home)},
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _wait_started(proc, str(entry))


def _start_published_launcher(source_root: Path, hermes_home: Path, *command: str) -> subprocess.Popen:
    """The old install's published launcher shape: python -I -c "<bootstrap: sys.path.insert(0, checkout)>" <cmd>."""
    from hermes_cli._launchers import runtime_command

    (source_root / "hermes_bootstrap.py").write_text("", encoding="utf-8")
    (source_root / "hermes_cli" / "main.py").write_text("import time\ntime.sleep(120)\n", encoding="utf-8")
    argv = runtime_command(source_root, command, python=sys.executable, home=hermes_home)
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _wait_started(proc, "hermes_bootstrap")


def _kill_tree(proc: subprocess.Popen) -> None:
    import psutil

    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except psutil.Error:
        children = []
    for child in children:
        with contextlib.suppress(psutil.Error):
            child.kill()
    proc.kill()
    proc.wait(10)
    psutil.wait_procs(children, timeout=10)


@pytest.mark.live_system_guard_bypass  # the "hermes" entry is a throwaway sleep script in tmp_path
@pytest.mark.platforms("any")
def test_the_switch_waits_for_the_old_update_then_stops_the_old_dashboard(tmp_path, monkeypatch):
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)
    update = _start_published_launcher(source_root, hermes_home, "update")
    dashboard = _start_source_hermes(source_root, hermes_home, "dashboard", "--no-open")
    stopped: list[int] = []
    bundle = _fake_bundle_root(tmp_path)

    def migrate():
        return migrate_from_source(hermes_home=hermes_home, running_bundle_root=bundle,
                                   delete_checkout=False,
                                   stop_pids_fn=lambda pids, _h, _w: (stopped.extend(pids) or list(pids)))
    try:
        found = inspect_source_install(hermes_home, running_bundle_root=bundle)
        # A venv's python.exe redirector on Windows runs the interpreter as a child with the same argv: both count.
        assert update.pid in found.running_update_pids and dashboard.pid in found.running_dashboard_pids
        assert not set(found.running_update_pids) & set(found.running_dashboard_pids)

        held = migrate()
        error = held.error or ""
        assert (held.ok, held.status) == (False, "refused")
        assert "still running `hermes update`" in error and str(update.pid) in error
        assert not stopped and update.poll() is None  # nothing changed, the update was not killed

        _kill_tree(update)
        switched = migrate()
        assert switched.ok, switched
        assert dashboard.pid in stopped
    finally:
        for proc in (update, dashboard):
            _kill_tree(proc)
