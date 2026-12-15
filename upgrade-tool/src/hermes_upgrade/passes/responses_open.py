"""(c) Existing response stores get the target's entire constructor data unit.

Durable opens settle then evict (v0.22.1 response store:78-85,193-212;
v0.23.3:92-99,212-231; v1.0.2:92-99,215-234). Their lookup and retry
readers now see the retained rows (first :98-115,215-240; final :127-144,
237-262). Inline opens through 0.22.2 do not evict.
(a) Creation, journal setup and chmod still require the modeled start.
(b) Caller-selected gets, puts, deletes and listener work are not replayed.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.other_store_boundary import protect
from hermes_upgrade.passes.responses_open_memory import (
    IDENTITIES,
    Memory,
    ResponseOpen,
    api_startup,
    gateway_launch_selected,
    known_owner,
    prefer_wal,
    sqlite_provider,
)
from hermes_upgrade.routines.response_admission_settlement import VARIANTS as ADMISSION_VARIANTS
from hermes_upgrade.routines.response_constructor_retention import ROUTINE as RETENTION
from hermes_upgrade.routines.response_constructor_retention import VARIANTS as RETENTION_VARIANTS
from hermes_upgrade.routines.response_replay_settlement import ROUTINE as REPLAY
from hermes_upgrade.routines.response_replay_settlement import VARIANTS as REPLAY_VARIANTS
from hermes_upgrade.routines.response_schema import ROUTINE as SCHEMA
from hermes_upgrade.routines.response_schema import VARIANTS as SCHEMA_VARIANTS
from hermes_upgrade.routines.response_schema import pending as schema_pending

__all__ = ["BINDING", "VARIANTS"]
VARIANTS = (*SCHEMA_VARIANTS, *REPLAY_VARIANTS, *ADMISSION_VARIANTS, *RETENTION_VARIANTS)


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    if not sqlite_provider(home, ctx.target, machine):
        with closing(sqlite3.connect(":memory:")) as scratch:
            yield scratch, Memory(False, False, False)
        return
    existing = home.store_exists(key)
    durable = ctx.target in IDENTITIES
    if existing and durable and not known_owner(home, key, machine):
        with closing(sqlite3.connect(":memory:")) as scratch:
            yield scratch, Memory(True, False, False, unresolved_owner=True)
        return
    tighten = machine.family != "win32" and _needs_mode(member)
    header_is_wal = existing and home.read_prefix(key, 20)[18:20] == b"\x02\x02"
    api = api_startup(home, ctx.target, machine)
    startup = gateway_launch_selected(home) and api.constructor and (api.usable_key or not durable)
    wal = startup and not header_is_wal and prefer_wal(home, machine, ctx.target)
    mem = Memory(existing or startup, wal, startup and tighten)
    if existing:
        reader = home.store_reader(key)
        probe_memory = Memory(True, wal, False)
        content = PassState(ctx.target, home, key, probe_memory, ctx, machine)
        slots = (REPLAY_VARIANTS[0], ADMISSION_VARIANTS[0], RETENTION_VARIANTS[0]) if durable else ()
        if tighten and startup and not schema_pending(reader, content) and not any(
            callable(v.pending) and v.pending(reader, content) for v in slots
        ):
            with closing(sqlite3.connect(":memory:")) as scratch:
                yield scratch, Memory(True, False, True, mode_only=True)
            return
        yield home.store(key) if write else reader, mem
        return
    if not write:
        with closing(sqlite3.connect(":memory:")) as scratch:
            yield scratch, mem
        return
    yield home.store(key) if write else home.store_reader(key), mem


def _needs_mode(member: Member) -> bool:
    home, key = member.home, member.key
    main = home.info(key)
    return main is None or any(
        _chmod_needed(info) for info in (main, *(home.info(key + s) for s in ("-wal", "-shm")))
    )


def _chmod_needed(info) -> bool:
    # The engine journals chmod rather than trying it here. A known foreign
    # owner is not a permission grant; leave that member to the real opener.
    return info is not None and info.mode != 0o600 and info.owned_by_effective_user is not False


def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for suffix in ("-wal", "-shm", "-journal"):
        key = member.key + suffix
        if member.home.info(key, follow_symlinks=False):
            yield Member(member.home, key)


def save(db: sqlite3.Connection, state: PassState[Memory], stopped: bool) -> None:
    if not stopped and state.extra.tighten:
        for suffix in ("", "-wal", "-shm"):
            key = state.key + suffix
            try:
                if _chmod_needed(state.home.info(key)):
                    state.home.chmod(key, 0o600)
            except OSError:
                continue


_OLD = Group(SCHEMA, SCHEMA, "autocommit", "v2026.8.3:gateway/platforms/api_server.py:800-813")
_DDL = Group(SCHEMA, SCHEMA, "autocommit", "v0.22.1:gateway/platforms/api_server_response_store.py:57-77")
_SETTLE = Group(REPLAY, RETENTION, "atomic", "v0.22.1:gateway/platforms/api_server_response_store.py:78-212")


def invocation(ctx: StepContext, member: Member, machine: Machine) -> ResponseOpen:
    return ResponseOpen()


BINDING = Binding(
    open_work,
    invocation=invocation,
    writes=_writes,
    save=save,
    groups={target: (_DDL, _SETTLE) if target in IDENTITIES else (_OLD,) for target in RELEASES[1:]},
)
BINDING, VARIANTS = protect(BINDING, VARIANTS)
