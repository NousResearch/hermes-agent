"""(c) Compact proved duplicate exported bodies, without exporting or pruning.
First/mid/last: v0.21.6 shared_metrics.py:447-459,704-711;
v0.23.1:474-485,745ff; v1.0.2:492-504,763-793. Runtime export/flush
chooses when, but this UPDATE uses only persisted fields and fixed literals.
Export only reads unexported bodies and the sender only unclaimed/pending
bodies (v0.21.6 shared_metrics_sender.py:254-268; v1.0.2:254-269).
The local history copy must still match; a missing copy is not redundant.
(b) Receipts, date-based pruning and new package generation stay live.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.metrics_compact_memory import Memory
from hermes_upgrade.routines.metrics_exported_body_compaction import ROUTINE, VARIANTS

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


_GROUP = Group(ROUTINE, ROUTINE, "atomic", "v0.21.6:hermes_cli/observability/shared_metrics.py:704-711")
BINDING = Binding(open_work, writes=writes, save=save, groups=dict.fromkeys(
    RELEASES[RELEASES.index("0.21.6"):], (_GROUP,),
))
