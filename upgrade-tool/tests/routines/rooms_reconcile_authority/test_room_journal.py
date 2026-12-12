import sqlite3
from collections import deque
from dataclasses import replace

import pytest

from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.room_open_memory import apply_journal


class PragmaScript:
    def __init__(self, script):
        self.script = deque(script)

    def execute(self, sql):
        expected, self.result = self.script.popleft()
        name = 'journal_mode' + expected if not expected or expected.startswith('=') else expected
        assert sql == f"PRAGMA {name}"
        if isinstance(self.result, Exception):
            raise self.result
        return self

    def fetchone(self):
        return self.result


@pytest.mark.parametrize("family", ["linux", "win32"])
def test_lock_waits_precede_eio_waits_and_guarded_delete(family):
    pauses = []
    machine = replace(Machine.current(), family=family, pause=pauses.append)
    conn = PragmaScript([
        ("", ("delete",)), ("=WAL", sqlite3.OperationalError("database is locked")),
        ("", ("delete",)), ("=WAL", sqlite3.OperationalError("database is locked")),
        ("", ("delete",)), ("=WAL", sqlite3.OperationalError("disk I/O error")),
        ("journal_mode=WAL", ("delete",)), ("", ("delete",)),
        ("busy_timeout", (10000,)), ("busy_timeout=0", None),
        ("journal_mode=DELETE", ("delete",)), ("busy_timeout=10000", None),
    ])
    apply_journal(conn, machine, "wal")
    assert pauses == [0.01, 0.02, 0.05]
    assert not conn.script


def test_non_eio_retry_error_is_not_treated_as_fallback():
    pauses = []
    machine = replace(Machine.current(), pause=pauses.append)
    conn = PragmaScript([
        ("", ("delete",)), ("=WAL", sqlite3.OperationalError("disk I/O error")),
        ("=WAL", sqlite3.OperationalError("not authorized")),
    ])
    with pytest.raises(sqlite3.OperationalError, match="not authorized"):
        apply_journal(conn, machine, "wal")
    assert not conn.script
    assert pauses == [0.05]


def test_explicit_delete_refusal_is_an_error():
    conn = PragmaScript([
        ("", ("delete",)), ("busy_timeout", (10000,)), ("busy_timeout=0", None),
        ("=DELETE", ("truncate",)), ("busy_timeout=10000", None),
    ])
    with pytest.raises(sqlite3.OperationalError, match="configured journal_mode=DELETE"):
        apply_journal(conn, Machine.current(), "delete")
    assert not conn.script
