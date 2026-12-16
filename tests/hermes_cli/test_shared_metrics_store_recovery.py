"""Store recovery: a corrupt SQLite file must quarantine and rebuild, not fail forever.

A mangled header with an intact body (see the issue's byte probes) makes every
store touch raise ``file is not a database``. Before the self-heal, each tool
dispatch re-raised it and telemetry stayed down until a human moved the file.
"""

from __future__ import annotations

import os
import sqlite3
import stat
from datetime import UTC, datetime

import pytest

import hermes_cli.observability.shared_metrics.store as store_module
from hermes_cli.observability.shared_metrics import SharedMetricsStore

_MANGLED_PREFIX = b"SQLit\x17\x03\x03\x00\x13"


def _resource() -> dict[str, str]:
    return {
        "architecture": "x86_64",
        "hermes_version": "test-version",
        "install_method": "git",
        "os_family": "linux",
    }


def _record_started(store: SharedMetricsStore) -> None:
    store.record_counter(
        "hermes.task_run.started",
        {"entrypoint": "interactive", "execution_surface": "cli"},
        _resource(),
    )


def _mangle_header(path) -> bytes:
    """Reproduce the observed corruption: the first 10 bytes change, the body stays intact."""
    data = bytearray(path.read_bytes())
    data[:10] = _MANGLED_PREFIX
    damaged = bytes(data)
    path.write_bytes(damaged)
    return damaged


def test_corrupt_store_is_quarantined_and_rebuilt(tmp_path):
    database = tmp_path / "metrics.sqlite3"
    store = SharedMetricsStore(database, tmp_path / "outbox")
    _record_started(store)
    damaged = _mangle_header(database)

    rebuilt = SharedMetricsStore(database, tmp_path / "outbox")

    # The damaged file was kept aside for forensics, byte for byte, not deleted.
    [quarantined] = tmp_path.glob("metrics.sqlite3.corrupt_*")
    assert quarantined.is_file()
    assert quarantined.read_bytes() == damaged
    # The fresh store is usable again on both sides of the API.
    assert rebuilt.counter_snapshot() == []
    _record_started(rebuilt)
    [row] = rebuilt.counter_snapshot()
    assert row["metric_name"] == "hermes.task_run.started"
    assert row["value"] == 1


def test_quarantine_moves_stale_sidecars_with_the_damaged_file(tmp_path):
    database = tmp_path / "metrics.sqlite3"
    store = SharedMetricsStore(database, tmp_path / "outbox")
    _mangle_header(database)
    # Stale sidecars from the damaged file must not survive at the live path.
    for suffix in ("-wal", "-shm", "-journal"):
        (tmp_path / f"metrics.sqlite3{suffix}").write_bytes(b"stale")

    # Exercise the quarantine step directly: a real failed open may already have
    # removed the sidecars before recovery runs.
    store._quarantine_corrupt_database(sqlite3.DatabaseError("file is not a database"))

    [quarantined] = (
        path for path in tmp_path.glob("metrics.sqlite3.corrupt_*")
        if not path.name.endswith(("-wal", "-shm", "-journal"))
    )
    assert quarantined.is_file()
    for suffix in ("-wal", "-shm", "-journal"):
        assert not (tmp_path / f"metrics.sqlite3{suffix}").exists()
        assert (tmp_path / (quarantined.name + suffix)).read_bytes() == b"stale"


def test_quarantine_keeps_the_newest_five_regular_copies(tmp_path, monkeypatch):
    database = tmp_path / "metrics.sqlite3"
    SharedMetricsStore(database, tmp_path / "outbox")
    for stamp in ("20261001T000000_000000Z", "20261005T000000_000000Z",
                  "20261010T000000_000000Z", "20261015T000000_000000Z",
                  "20261020T000000_000000Z"):
        (tmp_path / f"metrics.sqlite3.corrupt_{stamp}").write_bytes(b"old")
    # Unrelated files that share the prefix must never be pruned.
    (tmp_path / "metrics.sqlite3.corrupt_manual_backup").write_bytes(b"keep me")
    (tmp_path / "metrics.sqlite3.corrupt_20261001T000000_000000Z-wal").write_bytes(b"old sidecar")
    _mangle_header(database)
    frozen = datetime(2026, 12, 16, 4, 35, 40, 123456, tzinfo=UTC)
    monkeypatch.setattr(store_module, "_utc_now", lambda: frozen)

    SharedMetricsStore(database, tmp_path / "outbox")

    kept = sorted(path.name for path in tmp_path.glob("metrics.sqlite3.corrupt_*"))
    assert kept == [
        "metrics.sqlite3.corrupt_20261005T000000_000000Z",
        "metrics.sqlite3.corrupt_20261010T000000_000000Z",
        "metrics.sqlite3.corrupt_20261015T000000_000000Z",
        "metrics.sqlite3.corrupt_20261020T000000_000000Z",
        "metrics.sqlite3.corrupt_20261216T043540_123456Z",
        "metrics.sqlite3.corrupt_manual_backup",
    ]
    assert (tmp_path / "metrics.sqlite3.corrupt_manual_backup").read_bytes() == b"keep me"
    # The rotated-out generation's sidecar goes with it.
    assert not (tmp_path / "metrics.sqlite3.corrupt_20261001T000000_000000Z-wal").exists()


def test_a_sibling_rebuild_is_not_quarantined(tmp_path, monkeypatch):
    """A sibling may heal the database before we take the recovery lock; re-check first."""
    database = tmp_path / "metrics.sqlite3"
    store = SharedMetricsStore(database, tmp_path / "outbox")
    _record_started(store)
    healthy = database.read_bytes()
    original = SharedMetricsStore._ensure_schema_once
    calls = {"count": 0}

    def first_open_sees_corruption(self):
        calls["count"] += 1
        if calls["count"] == 1:
            database.write_bytes(healthy)  # the sibling's rebuilt database lands now
            raise sqlite3.DatabaseError("file is not a database")
        return original(self)

    monkeypatch.setattr(SharedMetricsStore, "_ensure_schema_once", first_open_sees_corruption)

    rebuilt = SharedMetricsStore(database, tmp_path / "outbox")

    assert list(tmp_path.glob("metrics.sqlite3.corrupt_*")) == []
    [row] = rebuilt.counter_snapshot()
    assert row["metric_name"] == "hermes.task_run.started"


@pytest.mark.skipif(os.name != "posix", reason="POSIX file mode assertion")
def test_rebuilt_database_keeps_private_permissions(tmp_path):
    database = tmp_path / "metrics.sqlite3"
    SharedMetricsStore(database, tmp_path / "outbox")
    _mangle_header(database)

    SharedMetricsStore(database, tmp_path / "outbox")

    assert stat.S_IMODE(database.stat().st_mode) == 0o600


def test_a_second_schema_failure_propagates_after_one_quarantine(tmp_path, monkeypatch):
    database = tmp_path / "metrics.sqlite3"
    SharedMetricsStore(database, tmp_path / "outbox")
    calls = {"count": 0}

    def always_corrupt(self):
        calls["count"] += 1
        raise sqlite3.DatabaseError("file is not a database")

    monkeypatch.setattr(SharedMetricsStore, "_ensure_schema_once", always_corrupt)
    with pytest.raises(sqlite3.DatabaseError, match="file is not a database"):
        SharedMetricsStore(database, tmp_path / "outbox")

    # Initial open, re-check under the lock, one rebuild attempt: bounded, no loop.
    assert calls["count"] == 3
    [quarantined] = tmp_path.glob("metrics.sqlite3.corrupt_*")
    assert quarantined.is_file()


def test_truncated_store_is_quarantined_and_rebuilt(tmp_path):
    database = tmp_path / "metrics.sqlite3"
    store = SharedMetricsStore(database, tmp_path / "outbox")
    _record_started(store)
    truncated = database.read_bytes()[:100]
    database.write_bytes(truncated)

    rebuilt = SharedMetricsStore(database, tmp_path / "outbox")

    [quarantined] = tmp_path.glob("metrics.sqlite3.corrupt_*")
    assert quarantined.read_bytes() == truncated
    assert rebuilt.counter_snapshot() == []


def test_zero_length_store_is_created_without_quarantine(tmp_path):
    database = tmp_path / "metrics.sqlite3"
    database.write_bytes(b"")

    store = SharedMetricsStore(database, tmp_path / "outbox")

    assert list(tmp_path.glob("metrics.sqlite3.corrupt_*")) == []
    assert store.counter_snapshot() == []


def test_unrelated_database_errors_are_not_swallowed(tmp_path, monkeypatch):
    database = tmp_path / "metrics.sqlite3"
    store = SharedMetricsStore(database, tmp_path / "outbox")

    def unrelated_failure() -> None:
        raise sqlite3.DatabaseError("no such table: telemetry_state")

    monkeypatch.setattr(store, "_ensure_schema_once", unrelated_failure)
    with pytest.raises(sqlite3.DatabaseError, match="no such table"):
        store._ensure_schema()
    assert list(tmp_path.glob("metrics.sqlite3.corrupt_*")) == []
