"""No installation data is needed without a selected reopen request."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.sessions_reset_child_marker import has_excluded_legacy_edge

State = PassState[None]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[sqlite3.Connection, None]]:
    with closing(sqlite3.connect(":memory:")) as scratch:
        yield scratch, None


def has_excluded_reset_children(home: HomeView) -> bool:
    if not home.store_exists("state.db"):
        return False
    try:
        return has_excluded_legacy_edge(home.store_reader("state.db"))
    except OSError, sqlite3.DatabaseError:
        return False
