"""Leave Slack peer adoption to the matching incoming route (G08)."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.slack_adoption_memory import Memory
from hermes_upgrade.routines.routing_adopt_slack_peer import ROUTINE, VARIANTS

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
        Group(ROUTINE, ROUTINE, "autocommit", "v1.0.2:gateway/session.py:1033-1042"),
    )),
)
