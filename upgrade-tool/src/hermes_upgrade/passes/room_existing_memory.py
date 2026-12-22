"""An existing hosted database, without a service launch or a new file."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.lib.sqlitex import table_exists, transaction
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine


@dataclass(frozen=True, slots=True)
class ExistingRoom:
    admitted: bool
    unreadable: bool = False


type State = PassState[ExistingRoom]


def schema_transaction(db: sqlite3.Connection):
    return transaction(db)


def members(ctx: StepContext, component: str) -> Iterator[Member]:
    seen: set[str] = set()
    for home in ctx.homes:
        if home.id in ctx.held:
            continue
        for key in ("state.db", "shared-state.db") if home.id == "root" else ("state.db",):
            if home.info(key, follow_symlinks=False) is None:
                continue
            location = home.location(key)
            if location not in seen:
                seen.add(location)
                yield Member(home, key, evidence_key=f"{key}:{component}")


def sidecars(ctx: StepContext, member: Member) -> Iterator[Member]:
    for suffix in ("-wal", "-shm", "-journal"):
        path = member.key + suffix
        if member.home.info(path, follow_symlinks=False) is not None:
            yield Member(member.home, path)


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    try:
        reader = home.store_reader(key)
        admitted = table_exists(reader, "hosted_rooms")
    except sqlite3.Error:
        # Do not confuse an invalid SQLite image with an error staging a valid file.
        with closing(sqlite3.connect(":memory:", autocommit=True)) as empty:
            yield empty, ExistingRoom(False, unreadable=True)
        return
    yield home.store(key) if write and admitted else reader, ExistingRoom(admitted)
