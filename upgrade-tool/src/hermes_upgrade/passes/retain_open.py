"""(b) RetainDB creation/replay requires provider initialization for an agent.
See v2026.8.13 agent/agent_init.py:1847 and plugins/memory/retaindb/__init__.py:
515-545, v0.22.1 agent/agent_init.py:1372 and provider:329-345, v0.23.5
agent/agent_init.py:1203 and provider:329-346. Stored selection/key does not
prove this live path. (c) Existing queues can get the fixed declaration:
all bundled readers declare pending before reading (last v0.23.5:187-199).
From 0.23.6 core leaves the file unused (v1.0.2 memory_provider_migration.py:
46-53); external provider acceptance is unknown.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, NoticePredicate, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.other_store_boundary import protect
from hermes_upgrade.passes.retain_open_memory import Memory, pending_replay
from hermes_upgrade.routines.retaindb_queue_schema import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    if home.store_exists(key):
        yield (home.store(key) if write else home.store_reader(key)), Memory(True)
    else:
        with closing(sqlite3.connect(":memory:")) as scratch:
            yield scratch, Memory(False)


def writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for suffix in ("-wal", "-shm", "-journal"):
        key = member.key + suffix
        if member.home.info(key, follow_symlinks=False):
            yield Member(member.home, key)


def save(db: sqlite3.Connection, state: PassState[Memory], stopped: bool) -> None:
    if stopped:
        state.home.discard(state.key)


_GROUP = Group(ROUTINE, ROUTINE, "atomic", "v2026.8.13:plugins/memory/retaindb/__init__.py:381-390")
BINDING = Binding(open_work, writes=writes, save=save, groups=dict.fromkeys(
    RELEASES[1:RELEASES.index("0.23.6")], (_GROUP,),
))
NOTICES = {"other-stores-retaindb-replay": NoticePredicate(entries=pending_replay)}
BINDING, VARIANTS = protect(BINDING, VARIANTS)
