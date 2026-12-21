"""Lock-ordering, integrity-scan budget, and owner-refusal tests for lagging store browse (#140315)."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from hermes_cli.web_server_sessions import _open_session_db_at_path
from persistence_assembly import open_store_admin
from tests.fixtures.storage_holder import (
    browse_budgets,
    browse_integrity_scan,
    forget_slow_scans,
)
from tests.hermes_cli.test_browse_schema_drift import (
    _file_state,
    _hold,
    _lagging_store_with_history,
    _profile_home,
    _session_columns,
)


def test_integrity_scan_runs_before_the_lock_is_taken(tmp_path, monkeypatch):
    """The full integrity scan is read-only and scales with file size.
    It must run BEFORE gateway.lock is reserved, so a booting gateway never waits on it."""
    from gateway.runtime_ownership import OwnershipConflict, ProfileOwnership

    home = _profile_home(tmp_path)
    path = _lagging_store_with_history(home, rows=10)
    original = browse_integrity_scan()
    lock_free_during_scan = []

    def spy(p, budget):
        other = ProfileOwnership()  # its own open file description: conflicts with any holder
        try:
            other.reserve([home])
            lock_free_during_scan.append(True)
        except OwnershipConflict:
            lock_free_during_scan.append(False)
        finally:
            other.close()
        return original(p, budget)

    monkeypatch.setattr("persistence.sqlite.admin._reconcile._integrity_problem", spy)
    _open_session_db_at_path(path, read_only=True).close()
    assert lock_free_during_scan == [True]
    assert "last_read_at" in _session_columns(path)


_SLOW_SCAN_BROWSE = r'''
import sys, time
from pathlib import Path
import hermes_cli.sqlite_safe_read as ssr
from fastapi import HTTPException
from hermes_cli.web_server_sessions import _open_session_db_at_path

original = ssr.connect_tracked

class SlowScan:
    """A real read-only connection whose integrity scan runs slowly (a cold multi-GB store)."""
    def __init__(self, conn):
        self._conn = conn
    def __getattr__(self, name):
        return getattr(self._conn, name)
    def execute(self, sql, *a):
        if sql.startswith("PRAGMA integrity_check"):
            time.sleep(float(sys.argv[2]))
        return self._conn.execute(sql, *a)
    def close(self):
        return self._conn.close()

def slowed(path, *a, **kw):
    conn = original(path, *a, **kw)
    return SlowScan(conn) if "mode=ro" in str(path) else conn

ssr.connect_tracked = slowed
print("started", flush=True)
try:
    _open_session_db_at_path(Path(sys.argv[1]), read_only=True).close()
    print("RESULT 200", flush=True)
except HTTPException as exc:
    print("RESULT", exc.status_code, exc.detail, flush=True)
'''


@pytest.mark.platforms("linux", "macos")
def test_gateway_boot_never_waits_on_a_slow_integrity_scan(tmp_path):
    """A browse scanning a large lagging store must not hold gateway.lock. A gateway
    booting mid-scan takes the lock at once; the browse then sees the owner and writes nothing."""
    import os
    import subprocess
    import sys
    import time

    from gateway.runtime_ownership import ProfileOwnership

    home = _profile_home(tmp_path)
    path = _lagging_store_with_history(home, rows=50)
    before = _file_state(path)
    browse = subprocess.Popen([sys.executable, "-c", _SLOW_SCAN_BROWSE, str(path), "4"], env=os.environ,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert browse.stdout.readline().strip() == "started"
    time.sleep(1.5)  # health: allow HX013 -- the child scan is a fixed 4 s stand-in; boot must land mid-scan
    booting = ProfileOwnership()
    try:
        started = time.monotonic()
        booting.reserve([home])  # no boot wait: the lock must simply be free
        took = time.monotonic() - started
        out = browse.communicate(timeout=60)[0]
    finally:
        booting.close()
    assert took < 0.5
    result = next(line for line in out.splitlines() if line.startswith("RESULT"))
    assert result.startswith("RESULT 503"), out
    assert "running gateway owns it" in result
    assert _file_state(path) == before


class _SlowProgress:
    """A real sqlite connection whose VM runs slowly, chaining to the code's own progress handler."""

    def __init__(self, conn):
        self._conn = conn
        self.set_progress_handler(None, 0)

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def set_progress_handler(self, handler, n):
        import time

        if handler is None:  # only the code's own budgeted reads run slowly; unbudgeted ones would just add wall time
            return self._conn.set_progress_handler(None, 0)

        def slow():
            time.sleep(0.01)  # health: allow HX013 -- the slowed VM IS the behaviour under test (cold disk)
            return handler()
        return self._conn.set_progress_handler(slow, 5)

    def close(self):
        return self._conn.close()


def test_slow_integrity_scan_is_bounded_and_not_repeated_on_every_poll(tmp_path, monkeypatch):
    """The pre-lock scan still has a deadline (retryable 503, nothing written), and a
    sidebar polling the same unchanged store does not rescan the whole file on every request."""
    import hermes_cli.sqlite_safe_read as ssr

    path = _lagging_store_with_history(_profile_home(tmp_path), rows=400)
    before = _file_state(path)
    original = ssr.connect_tracked
    monkeypatch.setattr(ssr, "connect_tracked", lambda p, *a, **kw: (
        _SlowProgress(original(p, *a, **kw)) if "mode=ro" in str(p) else original(p, *a, **kw)))
    monkeypatch.setattr("persistence.sqlite.admin._reconcile.BROWSE_INTEGRITY_BUDGET_S", 0.3)
    scans = []
    real_scan = browse_integrity_scan()
    monkeypatch.setattr("persistence.sqlite.admin._reconcile._integrity_problem",
                        lambda p, b: scans.append(1) or real_scan(p, b))
    for _ in range(3):
        with pytest.raises(HTTPException) as caught:
            _open_session_db_at_path(path, read_only=True)
        assert caught.value.status_code == 503
        assert "nothing was changed" in caught.value.detail
    assert scans == [1]
    assert _file_state(path) == before


@pytest.mark.platforms("linux", "macos")
def test_unopenable_lock_on_lagging_store_is_a_named_503(tmp_path):
    """A gateway.lock this user cannot open (left by a root-run gateway, #42685) must be a
    named 503 carrying the recovery text, with nothing written."""
    import os

    if os.geteuid() == 0:
        pytest.skip("root opens any file")
    home = _profile_home(tmp_path)
    path = _lagging_store_with_history(home, rows=10)
    lock = home / "gateway.lock"
    lock.write_text("")
    lock.chmod(0)
    before = _file_state(path)
    try:
        with pytest.raises(HTTPException) as caught:
            _open_session_db_at_path(path, read_only=True)
    finally:
        lock.chmod(0o600)
    assert caught.value.status_code == 503
    detail = str(caught.value.detail)
    assert "foreign_stale_lock" in detail and "nothing was changed" in detail
    assert _file_state(path) == before


@pytest.mark.platforms("linux", "macos")
def test_boot_refuses_at_once_when_another_home_has_a_real_owner(tmp_path):
    """A multiplexer boot reserving profile A (owned by a standalone gateway) and profile B
    (mid-browse) must refuse at once on A, not wait out B's browse first. Homes the boot did take
    while deciding are released again (all-or-nothing)."""
    import time

    from gateway.run_bootstrap import _reserve_waiting_out_browse_reconcile
    from gateway.runtime_ownership import OwnershipConflict, ProfileOwnership
    from persistence.core.admin import BROWSE_RECONCILE_PURPOSE

    owned_home = _profile_home(tmp_path, "alpha")
    browsed_home = _profile_home(tmp_path, "beta")
    free_home = _profile_home(tmp_path, "gamma")
    gateway = _hold(owned_home, 30)
    browse = _hold(browsed_home, 30, BROWSE_RECONCILE_PURPOSE)
    booting = ProfileOwnership()
    try:
        started = time.monotonic()
        with pytest.raises(OwnershipConflict):
            _reserve_waiting_out_browse_reconcile(booting, [free_home, owned_home, browsed_home], wait_s=10)
        assert time.monotonic() - started < 2, "refusal waited for an unrelated browse holder"
        assert booting.homes == [] or not any(booting.owns(h) for h in (free_home, owned_home, browsed_home))
    finally:
        booting.close()
        for proc in (gateway, browse):
            proc.kill()
            proc.wait()


def test_budget_refusal_on_unowned_store_names_repair_not_a_gateway(tmp_path, monkeypatch):
    """When the 3 s browse budget runs out on a store no gateway owns, the 503 names
    `hermes -p NAME sessions repair` (no time limit), says history is untouched, and never
    tells a user with no gateway to restart one."""
    import hermes_cli.sqlite_safe_read as ssr

    integrity_budget, reconcile_budget = browse_budgets()
    assert integrity_budget == reconcile_budget == 3.0
    path = _lagging_store_with_history(_profile_home(tmp_path), rows=400)
    before = _file_state(path)
    original = ssr.connect_tracked
    monkeypatch.setattr(ssr, "connect_tracked", lambda p, *a, **kw: (
        _SlowProgress(original(p, *a, **kw)) if "mode=ro" in str(p) else original(p, *a, **kw)))
    monkeypatch.setattr("persistence.sqlite.admin._reconcile.BROWSE_INTEGRITY_BUDGET_S", 0.3)
    with pytest.raises(HTTPException) as caught:
        _open_session_db_at_path(path, read_only=True)
    assert caught.value.status_code == 503
    detail = caught.value.detail
    assert "Run `hermes -p scribe sessions repair` to bring it up to date (it has no time limit)" in detail
    assert "Your history is untouched" in detail
    assert "gateway" not in detail.lower()
    assert _file_state(path) == before
    assert "last_read_at" not in _session_columns(path)

    # The named command really closes it: repair has no budget and catches the store up.
    monkeypatch.setattr(ssr, "connect_tracked", original)
    monkeypatch.setattr("persistence.sqlite._state.repair._live_writer_holds_db", lambda _p: False)
    report = open_store_admin(path, read_only=False).repair_declarative_schema(backup=False)
    assert report["repaired"], report
    forget_slow_scans()
    _open_session_db_at_path(path, read_only=True).close()
    assert "last_read_at" in _session_columns(path)


_LEGACY_GATEWAY = r'''
import sqlite3, sys, time
conn = sqlite3.connect(sys.argv[1])  # what a pre-v0.22.1 multiplexer does: no per-profile gateway.lock
conn.execute("SELECT count(*) FROM sessions").fetchone()
print("holding", flush=True)
time.sleep(60)
'''


@pytest.mark.platforms("linux")
def test_legacy_gateway_holding_the_store_without_a_lock_is_not_written(tmp_path):
    """A pre-v0.22.1 multiplex gateway keeps a named profile's state.db open without writing
    that profile's gateway.lock/gateway.pid. Browse treats it as the owner: no DDL, a named 503."""
    import os
    import subprocess
    import sys

    home = _profile_home(tmp_path)
    path = _lagging_store_with_history(home, rows=10)
    before = _file_state(path)
    legacy = subprocess.Popen(["hermes", "-c", _LEGACY_GATEWAY, str(path), "gateway", "run"],
                              executable=sys.executable, env=os.environ, stdout=subprocess.PIPE, text=True)
    try:
        assert legacy.stdout.readline().strip() == "holding"
        assert not (home / "gateway.lock").exists() or not (home / "gateway.lock").read_text()
        with pytest.raises(HTTPException) as caught:
            _open_session_db_at_path(path, read_only=True)
    finally:
        legacy.kill()
        legacy.wait()
    assert caught.value.status_code == 503
    assert "running gateway owns it" in caught.value.detail
    assert f"PID {legacy.pid}" in caught.value.detail
    assert _file_state(path) == before
    assert "last_read_at" not in _session_columns(path)


_MULTIPLEXER_LOCK = r'''
import fcntl, json, os, sys, time
fh = open(sys.argv[1], "a+")
fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
fh.seek(0); fh.truncate()
json.dump({"pid": os.getpid(), "kind": "hermes-gateway", "hermes_home": sys.argv[2]}, fh); fh.flush()
print("held", flush=True)
time.sleep(60)
'''


@pytest.mark.platforms("linux", "macos")
@pytest.mark.spawns_gateway_lookalike
def test_owned_refusal_names_the_owning_multiplexers_restart(tmp_path):
    """When the default multiplexer owns a named profile's lock, name the owner's own restart
    command from the lock record's hermes_home."""
    import os
    import subprocess
    import sys

    home = _profile_home(tmp_path)
    path = _lagging_store_with_history(home, rows=10)
    host = subprocess.Popen([sys.executable, "-c", _MULTIPLEXER_LOCK, str(home / "gateway.lock"), str(tmp_path)],
                            env=os.environ, stdout=subprocess.PIPE, text=True)
    try:
        assert host.stdout.readline().strip() == "held"
        with pytest.raises(HTTPException) as caught:
            _open_session_db_at_path(path, read_only=True)
    finally:
        host.kill()
        host.wait()
    detail = caught.value.detail
    assert caught.value.status_code == 503 and "running gateway owns it" in detail
    assert "`hermes gateway restart`" in detail
    assert "-p scribe gateway restart" not in detail


@pytest.mark.platforms("linux", "macos")
def test_read_only_lagging_store_gets_a_permissions_message(tmp_path):
    """A readonly database error from the catch-up names the permission problem and the path;
    history untouched."""
    import os

    if os.geteuid() == 0:
        pytest.skip("root writes read-only files")
    path = _lagging_store_with_history(_profile_home(tmp_path), rows=10)
    before = _file_state(path)
    path.chmod(0o444)
    try:
        with pytest.raises(HTTPException) as caught:
            _open_session_db_at_path(path, read_only=True)
    finally:
        path.chmod(0o600)
    detail = str(caught.value.detail)
    assert caught.value.status_code == 503
    assert "not writable" in detail and str(path) in detail
    assert "nothing was changed" in detail
    assert "restart" not in detail.lower()
    assert _file_state(path) == before
