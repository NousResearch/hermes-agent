"""Leave Git-derived root backfill to the owning writable Projects refresh (S05)."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.project_roots_memory import Memory
from hermes_upgrade.routines.sessions_project_root import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    with closing(sqlite3.connect(":memory:")) as scratch:
        yield scratch, Memory()


BINDING = Binding(
    open_work,
    groups=dict.fromkeys(RELEASES[1:], (
        Group(ROUTINE, ROUTINE, "autocommit", "v1.0.2:tui_gateway/methods_projects.py:312-337"),
    )),
)
