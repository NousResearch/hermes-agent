"""``StoreAdmin.upgrade_declarative_schema`` on a real v1.0.4 store: the browse catch-up's safeguards, with an
unbudgeted integrity scan outside the profile's gateway lock and the DDL inside the browse budget under it."""

from __future__ import annotations

import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence import PermanentStoreError
from persistence_assembly import open_store_admin, profile_scope
from tests.fixtures.storage_holder import browse_integrity_scan
from tests.persistence_sqlite.conftest import profile_home

V1_0_4 = Path(__file__).resolve().parents[2] / "fixtures" / "state_db" / "v1_0_4.db"
_RECONCILE = "persistence.sqlite.admin._reconcile"


@pytest.fixture(autouse=True)
def _locked_phase_budget(monkeypatch):
    """A loaded host must not run out the 3 s locked-phase budget in tests that are not about it; the budget tests
    below pin it to 0, and the sibling test sets it back down (its lock wait is derived from the same budget)."""
    monkeypatch.setattr(f"{_RECONCILE}.BROWSE_RECONCILE_BUDGET_S", 120.0)


def _v1_0_4_store(name: str = "scribe") -> Path:
    path = profile_home(name) / "state.db"
    shutil.copyfile(V1_0_4, path)
    return path


def _admin(path: Path, *, read_only: bool = False):
    return open_store_admin(profile_scope(home=path.parent), read_only=read_only)


def _files(path: Path) -> tuple[bytes, bytes]:
    """The main file plus the WAL's content: a reader's empty sidecars and its shared-memory index are not writes."""
    wal = path.with_name(path.name + "-wal")
    return path.read_bytes(), wal.read_bytes() if wal.exists() else b""


def _session_ids(path: Path) -> list[str]:
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
        return [row[0] for row in conn.execute("SELECT id FROM sessions ORDER BY id")]


def test_a_lagging_store_is_upgraded_once_and_keeps_its_history():
    path = _v1_0_4_store()
    assert _admin(path, read_only=True).schema_drift_reason() is not None
    assert _admin(path).upgrade_declarative_schema() == {"upgraded": True, "error": None}
    assert _admin(path, read_only=True).schema_drift_reason() is None
    assert _session_ids(path) == ["fixture-alpha", "fixture-beta", "fixture-gamma"]
    assert _admin(path).upgrade_declarative_schema() == {"upgraded": False, "error": None}


def test_a_read_only_handle_refuses():
    path = _v1_0_4_store()
    with pytest.raises(PermanentStoreError):
        _admin(path, read_only=True).upgrade_declarative_schema()


def test_the_integrity_scan_runs_unbudgeted_before_the_lock_is_taken(monkeypatch):
    from gateway.runtime_ownership import OwnershipConflict, ProfileOwnership

    path = _v1_0_4_store()
    original, seen = browse_integrity_scan(), []

    def spy(p, budget):
        other = ProfileOwnership()  # its own open file description: conflicts with any holder
        try:
            other.reserve([path.parent])
            seen.append((budget, True))
        except OwnershipConflict:
            seen.append((budget, False))
        finally:
            other.close()
        return original(p, budget)

    monkeypatch.setattr(f"{_RECONCILE}._integrity_problem", spy)
    assert _admin(path).upgrade_declarative_schema()["upgraded"] is True
    assert seen == [(None, True)]


def test_a_damaged_store_is_reported_and_not_written():
    path = _v1_0_4_store()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE probe_other (v TEXT)")
        conn.execute("CREATE INDEX probe_other_index ON probe_other(v)")
        conn.execute("INSERT INTO probe_other(v) VALUES ('wrong-source')")
        conn.commit()
        target = conn.execute("SELECT rootpage FROM sqlite_master WHERE name='idx_sessions_source'").fetchone()[0]
        other = conn.execute("SELECT rootpage FROM sqlite_master WHERE name='probe_other_index'").fetchone()[0]
        conn.execute("PRAGMA writable_schema=ON")
        conn.execute("UPDATE sqlite_master SET rootpage=? WHERE name='idx_sessions_source'", (other,))
        conn.execute("UPDATE sqlite_master SET rootpage=? WHERE name='probe_other_index'", (target,))
        conn.execute("PRAGMA writable_schema=OFF")
        conn.commit()
    before = _files(path)
    report = _admin(path).upgrade_declarative_schema()
    assert report["upgraded"] is False and "malformed" in report["error"]
    assert _files(path) == before


def test_a_store_missing_its_history_tables_is_refused():
    path = _v1_0_4_store()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("DROP TABLE messages")
        conn.commit()
    before = _files(path)
    report = _admin(path).upgrade_declarative_schema()
    assert report["upgraded"] is False and "history tables are missing" in report["error"]
    assert _files(path) == before


def test_a_store_a_running_gateway_owns_is_refused():
    from gateway.runtime_ownership import ProfileOwnership

    path = _v1_0_4_store()
    before = _files(path)
    gateway = ProfileOwnership()  # what a running gateway holds on its profile
    gateway.reserve([path.parent])
    try:
        report = _admin(path).upgrade_declarative_schema()
    finally:
        gateway.close()
    assert report["upgraded"] is False and "running gateway owns the store" in report["error"]
    assert _files(path) == before


def test_a_store_changed_after_its_scan_is_not_written(monkeypatch):
    path = _v1_0_4_store()
    original = browse_integrity_scan()

    def scan_then_write(p, budget):
        problem = original(p, budget)
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))  # a commit landed after the scan
        return problem

    monkeypatch.setattr(f"{_RECONCILE}._integrity_problem", scan_then_write)
    before = _files(path)
    report = _admin(path).upgrade_declarative_schema()
    assert report["upgraded"] is False and "changed after its integrity scan" in report["error"]
    assert _files(path) == before


def test_ddl_past_the_browse_budget_rolls_back_and_names_the_repair(monkeypatch):
    path = _v1_0_4_store()
    monkeypatch.setattr(f"{_RECONCILE}.BROWSE_RECONCILE_BUDGET_S", 0.0)
    before = _files(path)
    report = _admin(path).upgrade_declarative_schema()
    assert report["upgraded"] is False
    assert "nothing was changed" in report["error"] and "`hermes -p scribe sessions repair`" in report["error"]
    assert _files(path) == before


def test_a_lockless_legacy_gateway_holding_the_store_is_refused(monkeypatch):
    path = _v1_0_4_store()
    monkeypatch.setattr(f"{_RECONCILE}._lockless_gateway_holder", lambda _path: "pid 4242 (hermes gateway run)")
    before = _files(path)
    report = _admin(path).upgrade_declarative_schema()
    assert report["upgraded"] is False and "running gateway owns the store (pid 4242" in report["error"]
    assert _files(path) == before


def test_a_locked_phase_that_runs_out_once_is_retried_and_upgrades(monkeypatch):
    from persistence.sqlite.admin import _reconcile

    path = _v1_0_4_store()
    original, calls = _reconcile._apply_additive_schema, []

    def slow_once(p, budget):
        calls.append(p)
        if len(calls) == 1:
            raise _reconcile.BrowseBudgetExceeded("the first attempt ran out")
        return original(p, budget)

    monkeypatch.setattr(f"{_RECONCILE}._UPGRADE_RETRY_PAUSE_S", 0.0)
    monkeypatch.setattr(f"{_RECONCILE}._apply_additive_schema", slow_once)
    assert _admin(path).upgrade_declarative_schema() == {"upgraded": True, "error": None}
    assert len(calls) == 2


def test_a_writer_holding_the_store_through_one_attempt_is_waited_out_by_the_next(monkeypatch):
    from persistence.sqlite.admin import _reconcile

    path = _v1_0_4_store()
    monkeypatch.setattr(f"{_RECONCILE}.BROWSE_RECONCILE_BUDGET_S", 0.3)  # the first attempt waits this long, then gives up
    monkeypatch.setattr(f"{_RECONCILE}._UPGRADE_RETRY_PAUSE_S", 0.0)
    writer = sqlite3.connect(path)
    writer.execute("UPDATE sessions SET title = 'Renamed' WHERE id = 'fixture-alpha'")  # a session rename in flight
    original, attempts = _reconcile._apply_additive_schema, []

    def first_attempt_meets_the_writer(p, budget):
        attempts.append(p)
        if len(attempts) > 1:  # the retry gets a roomy budget: only the first attempt is meant to run out
            budget = _reconcile._Budget(2.0)
        try:
            return original(p, budget)
        finally:
            writer.commit()  # the rename lands once the first attempt has waited out its budget

    monkeypatch.setattr(f"{_RECONCILE}._apply_additive_schema", first_attempt_meets_the_writer)
    try:
        report = _admin(path).upgrade_declarative_schema()
    finally:
        writer.close()
    assert report == {"upgraded": True, "error": None}
    assert len(attempts) == 2
    assert _session_ids(path) == ["fixture-alpha", "fixture-beta", "fixture-gamma"]


def test_a_store_written_once_after_its_scan_is_scanned_again_and_upgraded(monkeypatch):
    path = _v1_0_4_store()
    original, scans = browse_integrity_scan(), []

    def scan_then_write_once(p, budget):
        problem = original(p, budget)
        scans.append(p)
        if len(scans) == 1:
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))  # a commit landed after the scan
        return problem

    monkeypatch.setattr(f"{_RECONCILE}._UPGRADE_RETRY_PAUSE_S", 0.0)
    monkeypatch.setattr(f"{_RECONCILE}._integrity_problem", scan_then_write_once)
    assert _admin(path).upgrade_declarative_schema() == {"upgraded": True, "error": None}
    assert len(scans) == 2


_SIBLING = r'''
import sys, time
from pathlib import Path
from gateway.runtime_ownership import ProfileOwnership
from persistence.core.admin import BROWSE_RECONCILE_PURPOSE
owner = ProfileOwnership()
owner.reserve([Path(sys.argv[1])], purpose=BROWSE_RECONCILE_PURPOSE)
print("held", flush=True)
time.sleep(30)
'''


@pytest.mark.platforms("linux", "macos")
def test_a_sibling_catch_up_that_keeps_the_lock_is_reported_and_nothing_is_written(monkeypatch):
    import subprocess
    import sys

    monkeypatch.setattr(f"{_RECONCILE}.BROWSE_RECONCILE_BUDGET_S", 0.2)
    path = _v1_0_4_store()
    sibling = subprocess.Popen([sys.executable, "-c", _SIBLING, str(path.parent)], env=os.environ,
                               stdout=subprocess.PIPE, text=True)
    try:
        assert sibling.stdout.readline().strip() == "held"
        before = _files(path)
        report = _admin(path).upgrade_declarative_schema()
    finally:
        sibling.terminate()
        sibling.wait(timeout=10)
    assert report["upgraded"] is False and "another Hermes process is bringing the store up to date" in report["error"]
    assert _files(path) == before


def test_the_default_store_names_its_profile_in_the_repair_command(monkeypatch):
    from hermes_constants import get_hermes_home

    path = get_hermes_home() / "state.db"
    shutil.copyfile(V1_0_4, path)
    monkeypatch.setattr(f"{_RECONCILE}.BROWSE_RECONCILE_BUDGET_S", 0.0)
    report = _admin(path).upgrade_declarative_schema()
    # A sticky active profile retargets a bare `hermes sessions repair`.
    assert "`hermes -p default sessions repair`" in report["error"]


@pytest.mark.platforms("linux", "macos")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes any file")
def test_a_store_this_user_cannot_write_is_named_with_the_remedy():
    path = _v1_0_4_store()
    before = _files(path)
    path.chmod(0o444)
    try:
        report = _admin(path).upgrade_declarative_schema()
    finally:
        path.chmod(0o644)
    assert report["upgraded"] is False
    assert str(path) in report["error"] and "not writable" in report["error"] and "permissions" in report["error"]
    assert _files(path) == before


def test_the_browse_catch_up_still_reads_its_integrity_budget_when_it_runs(monkeypatch):
    path = _v1_0_4_store()
    original, remaining = browse_integrity_scan(), []

    def spy(p, budget):
        remaining.append(budget.remaining())
        return original(p, budget)

    monkeypatch.setattr(f"{_RECONCILE}.BROWSE_INTEGRITY_BUDGET_S", 0.3)  # what the browse budget tests patch
    monkeypatch.setattr(f"{_RECONCILE}._integrity_problem", spy)
    try:
        _admin(path).reconcile_drift_for_browse()
    except Exception:  # health: allow BLE001 -- a 0.3 s scan may run out; only the budget it got matters
        pass
    assert remaining and remaining[0] <= 0.3
