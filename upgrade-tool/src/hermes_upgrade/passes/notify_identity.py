"""Subscription backfill only follows a real, matching registration."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES, git_tag
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.notify_identity_memory import Memory
from hermes_upgrade.routines.kanban_notify_identity_fill import VARIANTS as IDENTITIES

VARIANTS = IDENTITIES


@contextmanager
def _open(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    # No installation datum establishes a live caller's registration.
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        yield db, Memory()


def _group(target: str) -> tuple[Group, ...]:
    if target in RELEASES[1 : RELEASES.index("0.21.1")]:
        origin = "v2026.8.13:hermes_cli/kanban_db.py:11018-11094"
    else:
        origin = f"{git_tag(target)}:hermes_cli/kanban_db_notify.py:67"
    slot = "kanban-notify-identity-fill"
    return (Group(slot, slot, "atomic", origin),)


def _members(ctx: StepContext) -> tuple[Member, ...]:
    return ()


BINDING = Binding(_open, members=_members, groups={target: _group(target) for target in RELEASES[1:]})
