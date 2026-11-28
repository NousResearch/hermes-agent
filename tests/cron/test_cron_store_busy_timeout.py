"""Every cron store must open with the shared ledger busy timeout.

``executions.db`` (plus the incident table that shares that file) and ``deliveries.db`` are opened
with ``synchronous_full=True``, so every commit fsyncs the WAL. A tick that dispatches several jobs
therefore serialises those commits behind one write lock. With ``open_db``'s 5s default, a worker
that merely had to wait its turn raised ``database is locked`` and exited before acknowledging
ownership, so the run was booked as a hard failure even though nothing was wrong with the job.

These tests pin the timeout the three stores hand to ``open_db``.
"""

from __future__ import annotations

import pytest

from cron import delivery_queue, executions, incidents


@pytest.fixture()
def open_db_calls(monkeypatch):
    """Capture ``open_db`` invocations instead of opening a real database."""
    calls: list[tuple[str, dict]] = []

    class _Conn:  # only returned; no code under test uses it here
        pass

    def fake_open_db(path, **kwargs):
        calls.append((str(path), kwargs))
        return _Conn()

    monkeypatch.setattr("hermes_cli.sqlite_util.open_db", fake_open_db)
    monkeypatch.setattr("cron.jobs._ensure_cron_dir", lambda _path: None)
    return calls


def test_executions_ledger_waits_out_write_lock(open_db_calls, tmp_path, monkeypatch):
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "executions.db")

    executions._connect()

    ((_, kwargs),) = open_db_calls
    assert kwargs["db_label"] == "cron/executions.db"
    assert kwargs["busy_timeout_ms"] == executions.LEDGER_BUSY_TIMEOUT_MS == 30_000


def test_incident_table_uses_the_same_timeout(open_db_calls, tmp_path, monkeypatch):
    # The incident table lives in the executions ledger file, so the ledger override wins.
    monkeypatch.setattr(incidents, "EXECUTIONS_FILE", None)
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "executions.db")

    incidents._connect()

    ((_, kwargs),) = open_db_calls
    assert kwargs["db_label"] == "cron/executions.db"
    assert kwargs["busy_timeout_ms"] == executions.LEDGER_BUSY_TIMEOUT_MS


def test_delivery_queue_waits_out_write_lock(open_db_calls, tmp_path, monkeypatch):
    monkeypatch.setattr(delivery_queue, "DELIVERY_DB", tmp_path / "deliveries.db")

    delivery_queue._connect()

    ((_, kwargs),) = open_db_calls
    assert kwargs["db_label"] == "cron/deliveries.db"
    assert kwargs["busy_timeout_ms"] == executions.LEDGER_BUSY_TIMEOUT_MS
