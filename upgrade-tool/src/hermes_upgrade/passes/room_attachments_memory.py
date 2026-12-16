"""An existing attachment family in a hosted placement, and what its first initializer added."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.lib.sqlitex import table_exists
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.room_existing_memory import members as placements

FAMILY = ("hosted_room_attachments", "hosted_room_attachment_blobs")


@dataclass(slots=True)
class Attachments:
    """`admitted`: either family table exists (EAGER.md: existing family only, never a first upload).
    `added`: this open's `columns` phase added catalog_name, so `first-add-fill` folds the names."""

    admitted: bool
    unreadable: bool = False
    added: bool = False


type State = PassState[Attachments]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    try:
        reader = home.store_reader(key)
        admitted = any(table_exists(reader, name) for name in FAMILY)
    except sqlite3.Error:
        with closing(sqlite3.connect(":memory:", autocommit=True)) as empty:
            yield empty, Attachments(False, unreadable=True)
        return
    yield home.store(key) if write and admitted else reader, Attachments(admitted)


def members(ctx: StepContext) -> Iterator[Member]:
    yield from placements(ctx, component="hosted_room_attachments")
