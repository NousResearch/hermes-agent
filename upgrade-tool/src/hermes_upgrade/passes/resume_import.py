"""Stranded lineage adoption is reached only by a specific profile-scoped TUI resume miss."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, NoticePredicate
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.resume_import_memory import Memory, rejected_pending_import
from hermes_upgrade.routines.sessions_stranded_lineage import ROUTINE, VARIANTS

__all__ = ["BINDING", "NOTICES", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    # No store access is due in the absence of the RPC.
    with closing(sqlite3.connect(":memory:")) as scratch:
        yield scratch, Memory()


BINDING = Binding(
    open_work,
    groups=dict.fromkeys(RELEASES[RELEASES.index("0.20.6"):], (
        Group(ROUTINE, ROUTINE, "autocommit", "v2026.8.27:tui_gateway/methods_session.py:487-541"),
    )),
)
NOTICES = {"state-backfills-rejected-import": NoticePredicate(applies=rejected_pending_import)}
