"""The repair health probe's full ``PRAGMA integrity_check`` renews the startup-watchdog lease while it runs."""

import sqlite3

import hermes_startup_watchdog
from persistence.sqlite._state import repair
from tests.persistence_sqlite.core.test_state_db_malformed_repair import _build_healthy_db


class _RecordingConnection:
    """Delegates to a real connection, recording progress-handler installs and the statements run under each."""

    def __init__(self, conn: sqlite3.Connection, events: list) -> None:
        self._conn, self._events = conn, events

    def set_progress_handler(self, handler, n):
        self._events.append(("handler", handler is not None))
        return self._conn.set_progress_handler(handler, n)

    def execute(self, sql, *args):
        self._events.append(("sql", sql))
        return self._conn.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def test_integrity_check_renews_the_lease_and_clears_the_handler(tmp_path, monkeypatch):
    # A full integrity_check of a multi-GB store outlasts the repair's one 900 s lease; the watchdog then
    # killed the repair mid-scan. The probe renews from SQLite's progress handler and removes it afterwards.
    db = tmp_path / "state.db"
    _build_healthy_db(db)
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE filler (x BLOB)")
        conn.executemany("INSERT INTO filler VALUES (?)", [(b"x" * 4000,)] * 500)
    renewals: list[tuple[float, str]] = []
    monkeypatch.setattr(hermes_startup_watchdog, "report_startup_progress",
                        lambda seconds, *, phase: renewals.append((seconds, phase)))
    monkeypatch.setattr(repair, "_INTEGRITY_CHECK_LEASE_RENEW_S", 0.0)
    monkeypatch.setattr(repair, "_INTEGRITY_CHECK_PROGRESS_OPS", 1_000)
    events: list = []
    connect = repair._connect_repair_durable
    monkeypatch.setattr(repair, "_connect_repair_durable",
                        lambda path, **kwargs: _RecordingConnection(connect(path, **kwargs), events))

    assert repair._db_opens_cleanly(db) is None

    assert len(renewals) > 1 and set(renewals) == {(900.0, "state_db_repair_integrity_check")}
    check = events.index(("sql", "PRAGMA integrity_check"))
    assert events[check - 1] == ("handler", True) and events[check + 1] == ("handler", False)
    assert ("handler", True) not in events[check + 1:]


def test_integrity_check_renews_the_lease_even_with_zero_sqlite_progress_callbacks(tmp_path, monkeypatch):
    """SQLite's OP_IntegrityCk can scan thousands of pages without firing progress callbacks;
    the background lease heartbeat must still renew until PRAGMA integrity_check returns."""
    import threading

    db = tmp_path / "state.db"
    _build_healthy_db(db)
    renewals: list[tuple[float, str]] = []
    renewed_twice = threading.Event()
    release_check = threading.Event()

    def _record_renewal(seconds: float, *, phase: str) -> None:
        renewals.append((seconds, phase))
        if len(renewals) >= 2:
            renewed_twice.set()

    class _SilentProgressConnection(_RecordingConnection):
        def set_progress_handler(self, handler, n):
            # Record install/clear, but never register with SQLite so 0 progress callbacks fire.
            self._events.append(("handler", handler is not None))

        def execute(self, sql, *args):
            self._events.append(("sql", sql))
            if sql == "PRAGMA integrity_check":
                assert renewed_twice.wait(5.0), "heartbeat thread did not renew lease with zero progress callbacks"
                release_check.set()
            return self._conn.execute(sql, *args)

    monkeypatch.setattr(hermes_startup_watchdog, "report_startup_progress", _record_renewal)
    monkeypatch.setattr(repair, "_INTEGRITY_CHECK_LEASE_RENEW_S", 0.01)
    events: list = []
    connect = repair._connect_repair_durable
    monkeypatch.setattr(repair, "_connect_repair_durable",
                        lambda path, **kwargs: _SilentProgressConnection(connect(path, **kwargs), events))

    assert repair._db_opens_cleanly(db) is None
    assert release_check.is_set()
    count_after_exit = len(renewals)
    assert count_after_exit >= 2 and set(renewals) == {(900.0, "state_db_repair_integrity_check")}
    check = events.index(("sql", "PRAGMA integrity_check"))
    assert events[check - 1] == ("handler", True) and events[check + 1] == ("handler", False)
