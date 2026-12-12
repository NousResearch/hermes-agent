"""Leave worker retagging to the selected live dispatcher (S01)."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, NoticePredicate
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.worker_retag_memory import Memory, uncertain_workers
from hermes_upgrade.routines.sessions_kanban_worker_source import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    with closing(sqlite3.connect(":memory:")) as scratch:
        yield scratch, Memory()


BINDING = Binding(
    open_work,
    groups=dict.fromkeys(RELEASES[1:RELEASES.index("0.22.1")], (
        Group(ROUTINE, ROUTINE, "autocommit", "v0.22.2:hermes_cli/kanban_db_dispatch.py:2919-2923"),
    )),
)

NOTICES = {"state-backfills-worker-prefix": NoticePredicate(entries=uncertain_workers)}
