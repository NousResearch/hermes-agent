"""Queue schema opens, independent of delivery claims or runtime draining."""

import sqlite3
from contextlib import suppress
from dataclasses import dataclass, replace

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.executions_open_memory import Memory as Journal
from hermes_upgrade.passes.executions_open_memory import configure, damaged_store, inspect, network_default
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.store_look import switches_to_wal

KEY = "cron/deliveries.db"
TARGETS = RELEASES[RELEASES.index("0.21.1") :]
WIDE = TARGETS[TARGETS.index("0.21.4") :]


@dataclass(frozen=True, slots=True)
class Memory:
    journal: Journal
    private: bool
    damage: str = ""


type State = PassState[Memory]


def settings(home: HomeView, machine: Machine, target: str, *, exists: bool) -> Memory:
    if not start_established(home):
        return Memory(Journal(False, False, False), private=False)
    journal = inspect(home, machine, target=target)
    position = TARGETS.index(target)
    mount = machine.mount_type(home.location(KEY)) if machine.family == "linux" else ""
    cross_vm = position >= TARGETS.index("0.21.3") and mount in {
        "virtiofs",
        "fuse.virtiofs",
        "9p",
        "9p2000",
        "9p2000.l",
        "9p2000.u",
    }
    network = position >= TARGETS.index("0.23.2") and network_default(home, mount)
    info = home.info(KEY) if exists else None
    return Memory(
        replace(
            journal,
            fallback_readback=target != "0.21.1",
            cross_vm=cross_vm,
            guard_unknown=position >= TARGETS.index("0.21.3"),
            network_default=network,
            typed_lock_errors=position >= TARGETS.index("0.21.5"),
            enable_wal=journal.enable_wal and not (cross_vm or network) and (
                not exists or switches_to_wal(home, KEY)
            ),
        ),
        machine.platform.posix_modes and (info is None or info.mode != 0o600),
    )


def start_established(home: HomeView) -> bool:
    # An existing queue admits DDL, not the gateway drain or its VFS policy.
    return False


# Copied from hermes-agent v2026.9.21 cron/delivery_queue.py:92-105; changes: stage the same savepoint.
def widen(db: sqlite3.Connection, table: str) -> None:
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    if not row or "'suppressed'" in row[0]:
        return
    new_sql = row[0].replace("'unknown'", "'unknown','suppressed'")

    with sqlitex.savepoint(db):
        db.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
        db.execute(new_sql)
        db.execute(f"INSERT INTO {table} SELECT * FROM {table}_old")
        db.execute(f"DROP TABLE {table}_old")


def narrow(db: sqlite3.Connection, table: str) -> bool:
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    return bool(row and "'suppressed'" not in row[0])


def widen_slot(db: sqlite3.Connection, state: State, table: str) -> None:
    try:
        widen(db, table)
    except sqlite3.DatabaseError as exc:
        stop_on_input_error(db, state, exc, f"widen {table}")
    attempted(state).add(table)


def stop_on_input_error(
    db: sqlite3.Connection, state: State, exc: sqlite3.DatabaseError, operation: str
) -> None:
    if db.in_transaction:
        db.execute("ROLLBACK")
    # Statements in the tagged initializer can fail on the stored schema or rows.
    # IO, permissions, authorization and unexpected tool failures remain fatal.
    code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
    if code not in (sqlite3.SQLITE_ERROR, sqlite3.SQLITE_CONSTRAINT) and not damaged_store(exc):
        raise exc
    state.stop("deliveries-open", f"{state.key}: SQLite could not {operation}")


def attempted(state: State) -> set[str]:
    value = state.invocation
    assert isinstance(value, set)
    return value


def prepare(db: sqlite3.Connection, home: HomeView, machine: Machine, target: str, memory: Memory) -> None:
    if not start_established(home):
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=5000")
        db.execute("PRAGMA synchronous=FULL")
        return
    # The first ledger chmods before WAL; open_db callers chmod after the declarations.
    if target in ("0.21.1", "0.21.2"):
        private(home, memory)
    configure(db, memory.journal, machine)


def private(home: HomeView, memory: Memory) -> None:
    if memory.private and not memory.journal.journal_unknown:
        with suppress(OSError):
            home.chmod(KEY, 0o600)
