"""Initialize the existing notes store without making a note request."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES, git_tag
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, Settings
from hermes_upgrade.passes.executions_open_memory import _journal
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.notepad_open_memory import KEY, Memory, State, apply_wal_companions, settings
from hermes_upgrade.routines.notepad_declared_schema import VARIANTS


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    home = member.home
    exists = home.store_exists(KEY)
    memory = settings(home, machine, ctx.target, exists=exists)
    if not exists:
        with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
            yield db, memory
        return
    db = home.store(KEY) if write else home.store_reader(KEY)
    if write:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=5000")
        if _journal(db, memory, machine) == "wal":
            apply_wal_companions(db, machine)
    yield db, memory


def admit(db: sqlite3.Connection, state: State) -> bool:
    # No idle start opens the notepad; dormant declarations await the class (c) ruling.
    return False


_SLOT = "notepad-declared-schema"
_SOURCES = {t: f"{git_tag(t)}:cron/notepad.py:_connect,_initialize_schema,_transaction" for t in RELEASES[1:]}
BINDING = Binding(
    open_work,
    admit=admit,
    groups={t: (Group(_SLOT, _SLOT, "autocommit", source),) for t, source in _SOURCES.items()},
    settings={t: Settings(False, source) for t, source in _SOURCES.items()},
)

__all__ = ["BINDING", "VARIANTS"]
