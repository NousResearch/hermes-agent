"""(a) API adapter construction before bind reaches run store factory:
v2026.8.31:gateway/platforms/api_server.py:1559-1561, v0.22.2:1225 ->
api_server_runs.py:211-214, v1.0.2:1085 -> api_server_runs.py:298-301.
Requires proved launch, effective adapter enable, and installed aiohttp.web;
none of the latter is proved by an existing DB, so unknown vetoes creation.
(b) Request-selected group store (v1.0.2:tui_gateway/methods_groups.py:176),
and HTTP reservation, lookup and status changes need actual caller data.
(c) Existing ledger uses fixed declarations, optional columns in tagged order
and unique index. Lookup/reserve readers only run after constructor, with no
new reservation/status/owner selected by the migration. Constructor still
accepts the oldest shape, v2026.8.31:gateway/platforms/api_server_run_idempotency.py:
34-115, v0.22.2 same module, and v1.0.2:69-115. Duplicate run IDs are damage,
not permission to choose a winner. Journal policy stays with the live opener.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, PassState
from hermes_upgrade.passes.idempotency_open_memory import MODE_SUFFIXES, Memory, needs_mode, schema_pending
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.other_store_boundary import protect
from hermes_upgrade.passes.responses_open_memory import api_startup, gateway_launch_selected
from hermes_upgrade.routines.runs_idempotency_schema import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    existing = home.store_exists(key)
    boot = gateway_launch_selected(ctx, home, machine) and api_startup(home, ctx.target, machine).constructor
    tighten = boot and machine.family != "win32" and (
        not existing or any(needs_mode(home, key + suffix) for suffix in MODE_SUFFIXES)
    )
    mem = Memory(existing or boot, tighten)
    if existing and tighten and not schema_pending(home.store_reader(key)):
        # Mode-only work must not stage/checkpoint and retire a surviving WAL family.
        with closing(sqlite3.connect(":memory:")) as scratch:
            yield scratch, Memory(True, True, mode_only=True)
        return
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
    if not stopped and state.extra.tighten:
        for suffix in MODE_SUFFIXES:
            key = state.key + suffix
            if needs_mode(state.home, key):
                try:
                    state.home.chmod(key, 0o600)
                except OSError:
                    continue


_GROUP = Group(
    ROUTINE, ROUTINE, "autocommit", "v1.0.2:gateway/platforms/api_server_run_idempotency.py:89-115",
)
BINDING = Binding(open_work, writes=writes, save=save, groups={
    target: (_GROUP,) for target in RELEASES[RELEASES.index("0.21.0"):]
})
BINDING, VARIANTS = protect(BINDING, VARIANTS)
