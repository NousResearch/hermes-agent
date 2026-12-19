"""A first bundled launch over a live source install (#125437 facet V): the old install's own
`hermes update` and `hermes dashboard` processes, found and stopped from the real process table."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hermes_cli.bundle_migration import migrate_from_source
from tests.waiting import wait_until
from tests.hermes_cli.bundle_migration_test_support import _fake_bundle_root, _init_source_repo, _seed_hermes_home

_SLEEPING_MAIN = "import time\n\ndef main():\n    time.sleep(120)\n\nif __name__ == '__main__':\n    main()\n"


def _start(argv: list[str], marker: str, **kwargs) -> subprocess.Popen:
    import psutil

    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            **kwargs)

    def started() -> bool:  # its argv is readable once the interpreter is up
        try:
            return any(marker in arg for arg in psutil.Process(proc.pid).cmdline())
        except psutil.Error:
            return False

    wait_until(started, timeout=30)
    return proc


def _published_launcher(source_root: Path, hermes_home: Path, command: str) -> subprocess.Popen:
    """``hermes_cli._launchers.runtime_command``: python -I -c "<bootstrap: sys.path.insert(0, checkout)>" <cmd>."""
    from hermes_cli._launchers import runtime_command

    return _start(runtime_command(source_root, (command,), python=sys.executable, home=hermes_home),
                  "hermes_bootstrap")


def _cmd_fallback_launcher(source_root: Path, hermes_home: Path, command: str) -> subprocess.Popen:
    """What the shipped ``hermes.cmd`` fallback runs, rendered by the real ``_launchers._cmd_launcher_body``:
    the launcher script, encoded, naming the checkout only inside it."""
    import re

    from hermes_cli._launchers import _cmd_launcher_body

    script = (f"import os, re, sys\nsys.path.insert(0, {str(source_root)!r})\n"
              "from hermes_cli.main import main\nsys.exit(main())\n")
    body = _cmd_launcher_body(Path(sys.executable), script)
    inline = re.search(r' -I -c "([^"]+)" %\*', body)
    assert inline is not None, body
    return _start([sys.executable, "-I", "-c", inline.group(1), command], "base64",
                  env={**os.environ, "HERMES_HOME": str(hermes_home)})


def _kill(proc: subprocess.Popen) -> None:
    import psutil

    with contextlib.suppress(psutil.Error):
        for child in psutil.Process(proc.pid).children(recursive=True):
            child.kill()
    proc.kill()
    proc.wait(10)


@pytest.mark.live_system_guard_bypass  # every "hermes" here is a sleeping stand-in under tmp_path
@pytest.mark.platforms("any")
def test_the_switch_waits_for_the_old_update_then_stops_only_the_old_dashboard(tmp_path, monkeypatch):
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)
    (source_root / "hermes_bootstrap.py").write_text("", encoding="utf-8")
    (source_root / "hermes_cli" / "main.py").write_text(_SLEEPING_MAIN, encoding="utf-8")
    worker = tmp_path / "worker.py"
    worker.write_text("import time\ntime.sleep(120)\n", encoding="utf-8")
    bundle = _fake_bundle_root(tmp_path)
    update = _cmd_fallback_launcher(source_root, hermes_home, "update")
    dashboard = _published_launcher(source_root, hermes_home, "dashboard")
    # Not a Hermes launch: the checkout's entry point is only an argument of another program.
    bystander = _start([sys.executable, str(worker), str(source_root / "venv" / "bin" / "hermes"), "dashboard"],
                       str(worker), env={**os.environ, "HERMES_HOME": str(hermes_home)})
    holder = None

    def migrate():
        return migrate_from_source(hermes_home=hermes_home, running_bundle_root=bundle, delete_checkout=False)
    try:
        held = migrate()
        assert (held.ok, held.status) == (False, "refused"), held
        assert "still running `hermes update`" in (held.error or "") and str(update.pid) in (held.error or "")
        assert update.poll() is None and dashboard.poll() is None  # nothing changed, nothing killed

        _kill(update)
        lock = ("import sys, time\nfrom hermes_cli.update_lock import UpdateLock\n"
                "lock = UpdateLock(install_root=sys.argv[1])\nassert lock.acquire_checkout(sys.argv[1])\n"
                "print('held', flush=True)\ntime.sleep(120)\n")
        holder = subprocess.Popen([sys.executable, "-c", lock, str(source_root)], stdout=subprocess.PIPE, text=True,
                                  cwd=Path(__file__).resolve().parents[2])
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        busy = migrate()  # an update holds the checkout lock: the switch waits for it too
        assert (busy.ok, busy.status) == (False, "refused") and "updating right now" in (busy.error or ""), busy
        assert dashboard.poll() is None
        _kill(holder)

        switched = migrate()
        assert switched.ok, switched
        assert dashboard.wait(15) is not None  # the production stop ended it, alone
        assert bystander.poll() is None
    finally:
        for proc in (update, dashboard, bystander, holder):
            if proc is not None:
                _kill(proc)
