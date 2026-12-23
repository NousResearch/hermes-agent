"""Eager (c): declare the table in an existing notepad store without creating notes.

get_note/list_notes run the declaration before reading (v2026.8.13:cron/notepad.py:
41-75,123-149; v1.0.2:cron/notepad.py:36-65,108-134). No request-only file
creation, journal or mode change, or note CRUD is part of the migration.

A notepad whose declaration is pending but whose stored permissions refuse the opener's write
(J23 retired: one rule for every store) is left untouched and reported once; it is not upgraded
on a private copy, and siblings continue.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES, git_tag
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, Settings
from hermes_upgrade.passes.executions_open_memory import integrity_failed, schema_probe
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.notepad_open_memory import KEY
from hermes_upgrade.passes.other_store_boundary import REFUSED, opener_refused
from hermes_upgrade.routines.notepad_declared_schema import VARIANTS


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[sqlite3.Connection, str]]:
    home = member.home
    fault = home.linked_store_fault(KEY)
    probe = None if fault else schema_probe(home, KEY)
    if probe is None or (write and integrity_failed(probe)):
        damage = fault or (
            "SQLite could not read the notepad schema" if probe is None else "SQLite integrity check failed"
        )
        with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
            yield db, damage
        return
    # Write opens follow a pending probe only. v2026.8.13:cron/notepad.py:41-60 and
    # v1.0.2:cron/notepad.py:36-57 run the CREATE on the actual path, so stored permissions that
    # refuse that write leave the original untouched; the staged copy is not the opener's access.
    if write and opener_refused(home, KEY):
        with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
            yield db, REFUSED
        return
    db = home.store(KEY) if write else probe
    if write:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=5000")
    yield db, ""


def members(ctx: StepContext) -> Iterator[Member]:
    if ctx.home.store_exists(KEY):
        yield Member(ctx.home, KEY)


_SLOT = "notepad-declared-schema"
_SOURCES = {t: f"{git_tag(t)}:cron/notepad.py:_connect,_initialize_schema,_transaction" for t in RELEASES[1:]}
BINDING = Binding(
    open_work,
    members=members,
    groups={t: (Group(_SLOT, _SLOT, "autocommit", source),) for t, source in _SOURCES.items()},
    settings={t: Settings(False, source) for t, source in _SOURCES.items()},
)

__all__ = ["BINDING", "VARIANTS"]
