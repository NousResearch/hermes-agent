"""A first bundled launch over a live source install (#125437 facet V), against real processes: only a
dashboard the old install's own spawn-ledger record names is stopped; any other window of the old install
holds the switch untouched, and look-alike command lines are never a reason to signal anything."""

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


def _start(argv: list[str], marker: str, *, program: str | None = None, **kwargs) -> subprocess.Popen:
    import psutil

    proc = subprocess.Popen(argv, stdin=subprocess.PIPE if program else subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, **kwargs)
    if program:  # `python -` runs what it reads from stdin
        assert proc.stdin is not None
        proc.stdin.write(program)
        proc.stdin.close()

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


def _record_as_the_old_install(proc: subprocess.Popen, source_root: Path, hermes_home: Path) -> None:
    """The entry every `hermes dashboard` writes for itself after binding (web_server → register_self):
    this pid, its exact create time, its checkout's install id and its home."""
    from hermes_constants import hermes_home_key
    from hermes_cli import process_identity

    import psutil

    # The process that runs the dashboard writes it: under a Windows venv redirector, that is its child.
    runner = psutil.Process(proc.pid)

    def same() -> list:
        return [child for child in runner.children() if child.cmdline() == runner.cmdline()]
    if os.name == "nt" and os.path.normcase(sys.executable) != os.path.normcase(getattr(sys, "_base_executable", "")):
        wait_until(lambda: bool(same()), timeout=30)
    same = same()
    pid = same[0].pid if same else proc.pid
    entry = process_identity._new_entry(pid, process_identity._process_create_time(pid), "dashboard",
                                        source_root, None, None)
    entry.hermes_home = hermes_home_key(hermes_home)
    assert process_identity._append_entry(entry)


def _kill(proc: subprocess.Popen) -> None:
    import psutil

    with contextlib.suppress(psutil.Error):
        for child in psutil.Process(proc.pid).children(recursive=True):
            child.kill()
    proc.kill()
    proc.wait(10)


@pytest.mark.live_system_guard_bypass  # every "hermes" here is a sleeping stand-in under tmp_path
@pytest.mark.platforms("any")
def test_the_switch_stops_only_the_recorded_old_dashboard_and_waits_for_every_other_old_window(tmp_path, monkeypatch):
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)
    (source_root / "hermes_bootstrap.py").write_text("", encoding="utf-8")
    (source_root / "hermes_cli" / "main.py").write_text(_SLEEPING_MAIN, encoding="utf-8")
    worker = tmp_path / "worker.py"
    worker.write_text("import time\ntime.sleep(120)\n", encoding="utf-8")
    entry_point = str(source_root / "venv" / "bin" / "hermes")
    bundle = _fake_bundle_root(tmp_path)
    env = {**os.environ, "HERMES_HOME": str(hermes_home)}
    update = _cmd_fallback_launcher(source_root, hermes_home, "update")
    dashboard = _published_launcher(source_root, hermes_home, "dashboard")
    _record_as_the_old_install(dashboard, source_root, hermes_home)
    unrecorded = _published_launcher(source_root, hermes_home, "dashboard")  # an old window with no record
    # Not Hermes launches: the checkout's entry point is only an argument (of a script, of a stdin program).
    bystanders = [_start([sys.executable, str(worker), entry_point, "dashboard"], str(worker), env=env),
                  _start([sys.executable, "-", entry_point, "dashboard"], entry_point, env=env,
                         program="import time\ntime.sleep(120)\n")]
    holder = None

    def migrate():
        return migrate_from_source(hermes_home=hermes_home, running_bundle_root=bundle, delete_checkout=False)

    def untouched() -> bool:
        return all(proc.poll() is None for proc in (dashboard, unrecorded, *bystanders))
    try:
        held = migrate()
        assert (held.ok, held.status) == (False, "refused"), held
        assert "still running `hermes update`" in (held.error or "") and str(update.pid) in (held.error or "")
        assert update.poll() is None and untouched()  # nothing changed, nothing signalled

        _kill(update)
        lock = ("import sys, time\nfrom hermes_cli.update_lock import UpdateLock\n"
                "lock = UpdateLock(install_root=sys.argv[1])\nassert lock.acquire_checkout(sys.argv[1])\n"
                "print('held', flush=True)\ntime.sleep(120)\n")
        holder = subprocess.Popen([sys.executable, "-c", lock, str(source_root)], stdout=subprocess.PIPE, text=True,
                                  cwd=Path(__file__).resolve().parents[2])
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        busy = migrate()  # an update holds the checkout lock: the switch waits for it too
        assert (busy.ok, busy.status) == (False, "refused") and "updating right now" in (busy.error or ""), busy
        assert untouched()
        _kill(holder)

        window = migrate()  # no record names it, so it is never signalled: the user closes it
        assert (window.ok, window.status) == (False, "refused"), window
        assert f"An old Hermes window is still running from {source_root}" in (window.error or "")
        assert str(unrecorded.pid) in (window.error or "") and untouched()
        _kill(unrecorded)

        switched = migrate()
        assert switched.ok, switched
        assert dashboard.wait(15) is not None  # the production stop ended the recorded dashboard, alone
        assert all(proc.poll() is None for proc in bystanders)
    finally:
        for proc in (update, dashboard, unrecorded, *bystanders, holder):
            if proc is not None:
                _kill(proc)


@pytest.mark.platforms("posix")
def test_a_lock_that_cannot_be_opened_is_reported_as_such_not_as_an_update(tmp_path, monkeypatch):
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)
    git_dir = source_root / ".git"
    git_dir.chmod(0o555)  # no update runs; the lock file simply cannot be created
    try:
        refused = migrate_from_source(hermes_home=hermes_home, running_bundle_root=_fake_bundle_root(tmp_path),
                                      delete_checkout=False)
    finally:
        git_dir.chmod(0o755)
    assert (refused.ok, refused.status) == (False, "refused"), refused
    assert "could not lock your previous install" in (refused.error or "") and "updating" not in (refused.error or "")
