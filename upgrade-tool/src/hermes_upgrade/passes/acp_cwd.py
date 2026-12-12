"""Promote already persisted ACP workspaces after the owning state store has opened."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.acp_cwd_memory import Memory
from hermes_upgrade.passes.api import Binding, Group, Member, Settings
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.sessions_acp_cwd import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


# Original: the base open owns creation and repairs; ACP only updates existing rows.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    home, key = member.home, member.key
    # Creation, opener repairs and journal policy belong to state-open, not this UPDATE.
    if not write and not home.store_exists(key):
        with closing(sqlite3.connect(":memory:")) as empty:
            yield empty, Memory()
        return
    yield home.store(key) if write else home.store_reader(key), Memory()


# Original: the engine removes sidecars on store publication; respect their levels too.
def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for suffix in ("-wal", "-shm", "-journal"):
        if member.home.info(member.key + suffix, follow_symlinks=False):
            yield Member(member.home, member.key + suffix)


_OLD_TARGETS = RELEASES[RELEASES.index("0.21.4") : RELEASES.index("0.23.3")]
_NEW_TARGETS = RELEASES[RELEASES.index("0.23.3") :]
_OLD_GROUP = Group(ROUTINE, ROUTINE, "atomic", "v2026.9.21:hermes_state.py:977-987,1067-1075")
_NEW_GROUP = Group(ROUTINE, ROUTINE, "atomic", "v0.23.3:persistence/sqlite/_holder.py:852-862,945-953")
BINDING = Binding(
    open_work,
    writes=_writes,
    groups=dict.fromkeys(_OLD_TARGETS, (_OLD_GROUP,)) | dict.fromkeys(_NEW_TARGETS, (_NEW_GROUP,)),
    settings=(
        dict.fromkeys(_OLD_TARGETS, Settings(True, "v2026.9.21:hermes_state.py:762"))
        | dict.fromkeys(_NEW_TARGETS, Settings(True, "v0.23.3:persistence/sqlite/_holder.py:543"))
    ),
)
