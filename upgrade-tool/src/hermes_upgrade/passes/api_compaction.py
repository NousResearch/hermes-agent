"""Compact eligible settled API admissions on an already-open state schema."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, Settings
from hermes_upgrade.passes.api_compaction_memory import Memory, Sweep, api_sweep_proven
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.admissions_compact_api_payload import ROUTINE, VARIANTS
from hermes_upgrade.routines.admissions_compact_api_payload import scan as scan_candidates

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    home, key = member.home, member.key
    memory = Memory(api_sweep_proven(ctx, home, machine))
    if not write and (not memory.eligible or not home.store_exists(key)):
        with closing(sqlite3.connect(":memory:")) as empty:
            yield empty, memory
        return
    yield home.store(key) if write else home.store_reader(key), memory


def scan(ctx: StepContext, member: Member, machine: Machine) -> Sweep:
    if api_sweep_proven(ctx, member.home, machine):
        return scan_candidates(member.home.store_reader(member.key))
    return Sweep()


def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for suffix in ("-wal", "-shm", "-journal"):
        if member.home.info(member.key + suffix, follow_symlinks=False):
            yield Member(member.home, member.key + suffix)


_OLD = RELEASES[RELEASES.index("0.22.1"):RELEASES.index("0.23.3")]
_NEW = RELEASES[RELEASES.index("0.23.3"):]
_OLD_GROUP = Group(ROUTINE, ROUTINE, "atomic", "v0.22.1:hermes_state.py:1031-1041")
_NEW_GROUP = Group(ROUTINE, ROUTINE, "atomic", "v0.23.3:persistence/sqlite/_holder.py:852-862")
BINDING = Binding(
    open_work,
    writes=_writes,
    invocation=scan,
    groups=dict.fromkeys(_OLD, (_OLD_GROUP,)) | dict.fromkeys(_NEW, (_NEW_GROUP,)),
    settings=(dict.fromkeys(_OLD, Settings(True, "v0.22.1:hermes_state.py:806"))
              | dict.fromkeys(_NEW, Settings(True, "v0.23.3:persistence/sqlite/_holder.py:543"))),
)
