"""(b) Absent registry: initial cwd lookup is a TUI session request, not server boot.
v2026.8.13:tui_gateway/methods_session.py:119-153 -> server.py:5194-5221;
v0.22.2:methods_session.py:371,480 -> server.py:2296-2309;
v1.0.2:methods_session.py:270,380 -> server.py:1384-1398. Caller supplies
session/profile/cwd; an on-disk project or cwd is not that request. Explicit
Projects CLI/RPC, named-task creation and workspace inventory also choose a
live object (v1.0.2:hermes_cli/projects_cmd.py:97, kanban_db.py:1040-1064,
web_routers/chat_workspaces.py:45-62). No idle start evidence.
(c) Existing registry declarations only: fixed names, nullable columns, no
row/default-selection changes. project_for_path reads via connect first at
v2026.8.13:hermes_cli/projects_db.py:155-180,733ff; v0.22.2:114-133,462ff;
v1.0.2:114-133,494ff. Old shapes are still accepted by that additive opener.
The VFS-dependent WAL decision stays with the real opener.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.projects_open_memory import Memory
from hermes_upgrade.routines.projects_declared_schema import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    existing = home.store_exists(key)
    mem = Memory(existing)
    if write and mem.active:
        yield home.store(key), mem
    elif existing:
        yield home.store_reader(key), mem
    else:
        with closing(sqlite3.connect(":memory:")) as scratch:
            yield scratch, mem


def writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for suffix in ("-wal", "-shm", "-journal"):
        key = member.key + suffix
        if member.home.info(key, follow_symlinks=False):
            yield Member(member.home, key)


def save(db: sqlite3.Connection, state: PassState[Memory], stopped: bool) -> None:
    if stopped:
        state.home.discard(state.key)


_GROUP = Group(ROUTINE, ROUTINE, "atomic", "v1.0.2:hermes_cli/projects_db.py:114-133")
BINDING = Binding(open_work, writes=writes, save=save, groups={
    target: (_GROUP,) for target in RELEASES[RELEASES.index("0.20.1"):]
})
