"""Leave request-only adoption for an authenticated native client (G17)."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.native_adoption_memory import Memory
from hermes_upgrade.routines.local_adopt_legacy_session import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    # The transport gate precedes any store read inside the tagged adoption operation.
    with closing(sqlite3.connect(":memory:")) as scratch:
        yield scratch, Memory()


BINDING = Binding(
    open_work,
    groups=dict.fromkeys(RELEASES[RELEASES.index("0.22.1"):], (
        Group(ROUTINE, ROUTINE, "autocommit", "v0.22.1:gateway/session_local_migration.py:64-69"),
    )),
)
