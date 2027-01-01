"""``hermes browser close-profile`` finds the browser that owns a default-dir profile.

A browser started normally runs its default user-data-dir with no ``--user-data-dir`` flag, so
only its crashpad helper names the dir. On Linux/macOS Chromium records the owner in the
``SingletonLock`` symlink (``<hostname>-<pid>``); that PID is the main process to close, and
success means no holder is left (the cookie-DB probe is always False on POSIX).
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time

import pytest

import hermes_cli.browser_connect as bc

HOST = socket.gethostname()
needs_posix = pytest.mark.skipif(os.name != "posix", reason="SingletonLock is a POSIX symlink")


class FakeProc:
    def __init__(self, pid, name, cmdline, table, survives_kill=False):
        self.pid = pid
        self.info = {"name": name, "cmdline": cmdline}
        self._table = table
        self._survives = survives_kill

    def children(self, recursive=False):
        return []

    def terminate(self):
        if not self._survives:
            self._table.remove(self)

    kill = terminate


class FakePsutil:
    NoSuchProcess = type("NoSuchProcess", (Exception,), {})
    AccessDenied = type("AccessDenied", (Exception,), {})

    def __init__(self, table):
        self._table = table

    def process_iter(self, attrs=None):
        return iter(list(self._table))

    def wait_procs(self, procs, timeout=None):
        return [], [p for p in procs if p in self._table]


@pytest.fixture
def profile(tmp_path):
    src = tmp_path / "chrome-default"
    src.mkdir()
    return str(src)


def _lock(src, target):
    os.symlink(target, os.path.join(src, "SingletonLock"))


def _install(monkeypatch, table):
    monkeypatch.setitem(sys.modules, "psutil", FakePsutil(table))


CHROME = "/opt/google/chrome/chrome"


@needs_posix
class TestSingletonLockOwner:
    def test_lock_owner_without_user_data_dir_is_matched(self, profile, monkeypatch):
        table = []
        main = FakeProc(4242, "chrome", [CHROME, "https://example.com"], table)
        crashpad = FakeProc(4300, "chrome_crashpad", ["chrome_crashpad_handler",
                            f"--database={profile}/Crash Reports"], table)
        other = FakeProc(5000, "chrome", [CHROME, "--type=renderer"], table)
        table += [main, crashpad, other]
        _install(monkeypatch, table)
        _lock(profile, f"{HOST}-4242")
        assert list(bc._processes_holding_profile(profile)) == [main, crashpad]

    def test_lock_pid_must_still_be_a_browser(self, profile, monkeypatch):
        """A stale lock whose PID was recycled by a non-browser never matches it."""
        table = []
        table.append(FakeProc(4242, "sleep", ["sleep", "600"], table))
        _install(monkeypatch, table)
        _lock(profile, f"{HOST}-4242")
        assert list(bc._processes_holding_profile(profile)) == []

    def test_lock_pid_running_another_profile_is_not_matched(self, profile, monkeypatch):
        table = []
        table.append(FakeProc(4242, "chrome", [CHROME, "--user-data-dir=/tmp/other"], table))
        _install(monkeypatch, table)
        _lock(profile, f"{HOST}-4242")
        assert list(bc._processes_holding_profile(profile)) == []

    @pytest.mark.parametrize("target", ["other-host-4242", "no-pid-here", f"{HOST}-", "garbage"])
    def test_foreign_or_malformed_lock_matches_nothing(self, profile, monkeypatch, target):
        table = []
        table.append(FakeProc(4242, "chrome", [CHROME], table))
        _install(monkeypatch, table)
        _lock(profile, target)
        assert list(bc._processes_holding_profile(profile)) == []

    def test_no_lock_is_the_old_argv_only_behaviour(self, profile, monkeypatch):
        table = []
        table.append(FakeProc(4242, "chrome", [CHROME], table))
        _install(monkeypatch, table)
        assert list(bc._processes_holding_profile(profile)) == []

    def test_close_never_touches_a_stale_lock(self, profile, monkeypatch):
        """A dead owner leaves its lock; Chromium discards it itself, so close-profile must not."""
        _install(monkeypatch, [])
        _lock(profile, f"{HOST}-4242")
        ok, msg = bc.close_browser_holding_profile(profile, timeout=0.1)
        assert not ok and "no matching browser process" in msg
        assert os.readlink(os.path.join(profile, "SingletonLock")) == f"{HOST}-4242"


@needs_posix
class TestCloseReportsReality:
    @pytest.fixture(autouse=True)
    def _no_profile_db(self, monkeypatch):
        monkeypatch.setattr(bc, "_resolve_source_profile", lambda s: ("Default", None))
        monkeypatch.setattr(bc, "_profile_is_locked", lambda s, p: False)

    def test_success_when_the_owner_is_gone(self, profile, monkeypatch):
        table = []
        table.append(FakeProc(4242, "chrome", [CHROME], table))
        _install(monkeypatch, table)
        _lock(profile, f"{HOST}-4242")
        ok, msg = bc.close_browser_holding_profile(profile, timeout=0.1)
        assert ok, msg
        assert table == []

    def test_survivor_is_a_failure_naming_its_pid(self, profile, monkeypatch):
        """Killing only the crashpad helper while the browser lives used to read as success."""
        table = []
        main = FakeProc(4242, "chrome", [CHROME], table, survives_kill=True)
        crashpad = FakeProc(4300, "chrome_crashpad", ["chrome_crashpad_handler",
                            f"--database={profile}/Crash Reports"], table)
        table += [main, crashpad]
        _install(monkeypatch, table)
        _lock(profile, f"{HOST}-4242")
        ok, msg = bc.close_browser_holding_profile(profile, timeout=0.1)
        assert not ok
        assert "4242" in msg and "still running" in msg


@needs_posix
@pytest.mark.skipif(shutil.which("sleep") is None, reason="needs a sleep binary")
def test_real_process_named_chrome_is_closed_via_lock(profile, tmp_path):
    """No fakes: a real process whose executable is called ``chrome`` and whose argv carries no
    --user-data-dir, owning the dir through SingletonLock, is found, killed and reaped."""
    psutil = pytest.importorskip("psutil")
    fake_chrome = tmp_path / "chrome"
    os.symlink(shutil.which("sleep"), fake_chrome)
    proc = subprocess.Popen([str(fake_chrome), "600"])
    try:
        _lock(profile, f"{HOST}-{proc.pid}")
        assert [p.pid for p in bc._processes_holding_profile(profile)] == [proc.pid]
        ok, msg = bc.close_browser_holding_profile(profile, timeout=5)
        assert ok, msg
        deadline = time.monotonic() + 5
        while psutil.pid_exists(proc.pid) and time.monotonic() < deadline:
            proc.poll()
            time.sleep(0.05)
        assert not psutil.pid_exists(proc.pid)
    finally:
        proc.kill()
        proc.wait()
