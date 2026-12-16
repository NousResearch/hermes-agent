"""Leave legacy room adoption to the matching create request (class b, G16)."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from functools import partial

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_adopt_memory import Memory
from hermes_upgrade.passes.room_existing_memory import members
from hermes_upgrade.routines.rooms_adopt_legacy_authority import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    with closing(sqlite3.connect(":memory:")) as scratch:
        yield scratch, Memory()


_SOURCE = "v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:636-645"

BINDING = Binding(
    open_work,
    members=partial(members, component="hosted_rooms"),
    groups={t: (Group(ROUTINE, ROUTINE, "autocommit", _SOURCE),)
            for t, plan in PLANS.items() if "room-adopt" in plan},
)
