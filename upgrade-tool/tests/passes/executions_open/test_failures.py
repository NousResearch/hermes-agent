"""Exercise the tagged WAL fallback against a real file-backed SQLite connection."""

import sqlite3
from collections import Counter, deque
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.executions_open_memory import Memory, add_column, configure
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.executions_declared_schema.since_0_20_6 import incidents

PROBE = "PRAGMA journal_mode"
WAL = "PRAGMA journal_mode=WAL"
DELETE = "PRAGMA journal_mode=DELETE"
EIO = "disk I/O error"
OTHER = "no such table: injected_failure"


class Faults(sqlite3.Connection):
    def inject(self, faults: dict[str, list[str | None]]) -> None:
        self.faults = {sql: deque(errors) for sql, errors in faults.items()}
        self.calls = Counter()

    def execute(self, sql, parameters=(), /):
        self.calls[sql] += 1
        queue = self.faults.get(sql)
        fault = queue.popleft() if queue else None
        if fault == OTHER:
            return super().execute("SELECT * FROM injected_failure")
        if fault is not None:
            # SQLite cannot deterministically produce a transient VFS EIO on a healthy test disk.
            raise sqlite3.OperationalError(fault)
        return super().execute(sql, parameters)


@pytest.mark.parametrize(
    "faults,opt_out,vulnerable,delays,journal,error",
    [
        ({PROBE: [EIO] * 3}, True, False, 3, "delete", None),
        ({PROBE: [EIO] * 4}, True, False, 4, "delete", "could not verify"),
        ({PROBE: [OTHER]}, False, True, 0, "delete", None),
        ({WAL: [EIO] * 2}, False, False, 2, "wal", None),
        ({WAL: [EIO] * 3}, False, False, 2, "delete", None),
        ({WAL: [OTHER]}, False, False, 0, "delete", OTHER),
        ({WAL: [EIO, OTHER]}, False, False, 1, "delete", OTHER),
        ({WAL: ["locking protocol"]}, False, False, 0, "delete", None),
        ({WAL: ["not authorized"], PROBE: [None, OTHER]}, False, False, 0, "delete", "not authorized"),
        ({DELETE: [OTHER]}, False, True, 0, "delete", None),
        ({DELETE: [OTHER]}, True, True, 0, "delete", OTHER),
        ({DELETE: [OTHER]}, True, False, 0, "delete", OTHER),
        ({"PRAGMA busy_timeout=5000": [None, OTHER]}, True, False, 0, "delete", None),
        ({"PRAGMA busy_timeout=5000": [OTHER]}, False, False, 0, "delete", OTHER),
        ({"PRAGMA journal_size_limit=67108864": [OTHER]}, False, False, 0, "wal", None),
        ({"PRAGMA checkpoint_fullfsync=1": [OTHER]}, False, False, 0, "wal", None),
        ({"PRAGMA synchronous=FULL": [OTHER]}, False, False, 0, "wal", None),
        ({"PRAGMA synchronous=FULL": [None, OTHER]}, False, False, 0, "wal", OTHER),
        ({"PRAGMA busy_timeout": [OTHER]}, True, False, 0, "delete", None),
        ({"PRAGMA busy_timeout=0": [OTHER]}, True, False, 0, "delete", OTHER),
        ({WAL: ["locking protocol"], DELETE: [OTHER]}, False, False, 0, "delete", OTHER),
    ],
)
def test_journal_failures(tmp_path: Path, faults, opt_out, vulnerable, delays, journal, error) -> None:
    pauses = []
    machine = replace(Machine.current(), pause=pauses.append, family="darwin")
    with closing(sqlite3.connect(tmp_path / "ledger", factory=Faults, autocommit=True)) as db:
        db.inject(faults)
        memory = Memory(not opt_out and not vulnerable, opt_out, vulnerable)
        if error is None:
            configure(db, memory, machine)
            assert db.execute("PRAGMA synchronous").fetchone()[0] == 2
        else:
            with pytest.raises(sqlite3.OperationalError, match=error):
                configure(db, memory, machine)
        assert pauses == [0.05] * delays
        db.inject({})
        assert db.execute(PROBE).fetchone()[0] == journal
        if DELETE in faults:
            assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


@pytest.mark.parametrize("probe_fails", [False, True])
def test_0212_keeps_store_usable_when_both_mode_changes_fail(tmp_path: Path, probe_fails: bool) -> None:
    with closing(sqlite3.connect(tmp_path / "ledger", factory=Faults, autocommit=True)) as db:
        db.inject(
            {WAL: ["locking protocol"], DELETE: [OTHER], PROBE: [None, None, OTHER if probe_fails else None]}
        )
        configure(db, Memory(True, False, False, fallback_readback=True), Machine.current())
        db.execute("CREATE TABLE retained(id TEXT)")
        assert db.execute(PROBE).fetchone()[0] == "delete"


def test_0213_unknown_mode_does_not_attempt_wal(tmp_path: Path) -> None:
    with closing(sqlite3.connect(tmp_path / "ledger", factory=Faults, autocommit=True)) as db:
        db.inject({PROBE: [OTHER], WAL: [OTHER]})
        configure(db, Memory(True, False, False, guard_unknown=True), Machine.current())
        assert db.execute(PROBE).fetchone()[0] == "delete"


def test_cross_vm_delete_failure_escapes(tmp_path: Path) -> None:
    with closing(sqlite3.connect(tmp_path / "ledger", factory=Faults, autocommit=True)) as db:
        db.inject({DELETE: [OTHER]})
        with pytest.raises(sqlite3.OperationalError, match=OTHER):
            configure(db, Memory(False, False, False, cross_vm=True), Machine.current())


def test_incident_declaration_does_not_retry_journal_after_execution_refusal(tmp_path: Path) -> None:
    pauses = []
    with closing(sqlite3.connect(tmp_path / "ledger", factory=Faults, autocommit=True)) as db:
        db.inject({WAL: ["locking protocol"]})
        machine = replace(Machine.current(), pause=pauses.append)
        state = PassState(
            "0.20.6",
            Mock(spec=HomeView),
            "cron/executions.db",
            Memory(True, False, False),
            Mock(spec=StepContext),
            machine,
        )
        configure(db, state.extra, machine)
        assert db.execute(PROBE).fetchone()[0] == "delete"
        incidents(db, state)
        assert db.execute(PROBE).fetchone()[0] == "delete"
        assert db.calls[WAL] == 1 and not pauses
        assert db.execute("PRAGMA synchronous").fetchone()[0] == 2


def test_mount_probe_failure_falls_through_to_wal(tmp_path: Path) -> None:
    with closing(sqlite3.connect(tmp_path / "ledger", factory=Faults, autocommit=True)) as db:
        db.inject({"PRAGMA database_list": [OTHER]})
        configure(db, Memory(False, False, False, cross_vm=True), Machine.current())
        assert db.execute(PROBE).fetchone()[0] == "wal"


def test_real_alter_errors_suppress_duplicate_but_stop_on_missing_table() -> None:
    state = PassState(
        "0.21.1",
        Mock(spec=HomeView),
        "cron/executions.db",
        Memory(False, False, False),
        Mock(spec=StepContext),
    )
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute("CREATE TABLE executions(handoff_pending INTEGER)")
        add_column(db, state, "handoff_pending INTEGER NOT NULL DEFAULT 0")
        assert not state.held
        db.execute("DROP TABLE executions")
        with pytest.raises(StopMember):
            add_column(db, state, "scheduled_instant TEXT")
        assert state.held
