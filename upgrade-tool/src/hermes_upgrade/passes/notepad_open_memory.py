"""Notepad connection policy; independent of any note operation."""

import sqlite3
from contextlib import suppress
from dataclasses import replace

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.executions_open_memory import Memory, inspect, network_default
from hermes_upgrade.passes.machine import Machine

KEY = "cron/notepad.db"
type State = PassState[Memory]


def settings(home: HomeView, machine: Machine, target: str, *, exists: bool) -> Memory:
    memory = inspect(home, KEY, machine, target=target, exists=exists)
    level = RELEASES.index(target)
    mount = machine.mount_type(home.location(KEY)) if machine.family == "linux" else ""
    cross = level >= RELEASES.index("0.21.3") and mount in {
        "virtiofs",
        "fuse.virtiofs",
        "9p",
        "9p2000",
        "9p2000.l",
        "9p2000.u",
    }
    network = level >= RELEASES.index("0.23.2") and network_default(home, mount)
    return replace(
        memory,
        fallback_readback=level >= RELEASES.index("0.21.2"),
        cross_vm=cross,
        guard_unknown=level >= RELEASES.index("0.21.3"),
        network_default=network,
        typed_lock_errors=level >= RELEASES.index("0.21.5"),
        enable_wal=memory.enable_wal and not (network or cross),
    )


def apply_wal_companions(db: sqlite3.Connection, machine: Machine) -> None:
    pragmas = ("journal_size_limit=67108864",)
    if machine.family == "darwin":
        pragmas += ("checkpoint_fullfsync=1", "synchronous=FULL")
    for pragma in pragmas:
        with suppress(sqlite3.OperationalError):
            db.execute(f"PRAGMA {pragma}")
