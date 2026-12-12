"""Prepare authority in each startup placement; import only into the root shared store."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

import yaml
from ruamel.yaml.error import YAMLError

from hermes_upgrade import git_tag
from hermes_upgrade.engine.api import StepContext, UpgradeError
from hermes_upgrade.lib.writers import direct_mode, since
from hermes_upgrade.passes.api import Binding, Group, Member, Settings
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_open_memory import (
    SHARED_DB,
    STATE_DB,
    Memory,
    enable_wal,
    needs_import,
    read_config,
    wal_allowed,
)
from hermes_upgrade.routines import rooms_import_pre_isolation, rooms_reconcile_authority

VARIANTS = (*rooms_reconcile_authority.VARIANTS, *rooms_import_pre_isolation.VARIANTS)


def _members(ctx: StepContext) -> Iterator[Member]:
    # v2026.8.31:gateway/hosted_rooms.py:269-275; v2026.9.11:gateway/hosted_rooms.py:398-413.
    if not since(ctx.target, "0.21.2"):
        yield Member(ctx.root, STATE_DB)
        return
    shared_open = _standalone_open(ctx)
    if shared_open:
        yield Member(ctx.root, SHARED_DB)
    # v0.22.1:gateway/session_hosted_service.py:15-19,245-263;
    # v1.0.2:gateway/session_hosted_service.py:53-58 and tui_gateway/hosted_room_service.py:184-195.
    if since(ctx.target, "0.22.1"):
        seen = {ctx.root.location(SHARED_DB)} if shared_open else set()
        for home in ctx.homes:
            if home.id in ctx.held:
                continue
            location = home.location(STATE_DB)
            if location not in seen:
                seen.add(location)
                yield Member(home, STATE_DB)


def _standalone_open(ctx: StepContext) -> bool:
    # Existing shared store is opened for canonical handoff, even on relayed dashboards.
    # v1.0.2:gateway/hosted_rooms_gateway_import.py:103-110; web_server_app.py:96-106.
    if not since(ctx.target, "1.0.0") or ctx.root.info(SHARED_DB, follow_symlinks=False) is not None:
        return True
    try:
        dashboard = read_config(ctx.root, ctx.target).get("dashboard")
    except OSError:
        return True  # A load failure selects legacy, not the unset default.
    except (ValueError, YAMLError, yaml.YAMLError):
        return False  # The release returns defaults after a parse error.
    mode = dashboard.get("sessions") if isinstance(dashboard, dict) else None
    return mode is not None and str(mode).strip().lower() != "gateway"


def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for suffix in ("-wal", "-shm", "-journal"):
        path = member.key + suffix
        if member.home.info(path, follow_symlinks=False):
            yield Member(member.home, path)


@contextmanager
def _open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    home, key = member.home, member.key
    created = home.info(key, follow_symlinks=False) is None
    if not write:
        if created:
            with closing(sqlite3.connect(":memory:")) as empty:
                yield empty, Memory(needs_import(empty, key, ctx.target))
            return
        try:
            db = home.store_reader(key)
            db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            memory = Memory(needs_import(db, key, ctx.target))
        except (OSError, sqlite3.Error, UpgradeError):
            with closing(sqlite3.connect(":memory:")) as empty:
                yield empty, Memory(unreadable=True)
            return
        yield db, memory
        return

    # Check before staging: a failed open must not publish a recovered/replacement image.
    if not created:
        try:
            reader = home.store_reader(key)
            reader.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            needs_import(reader, key, ctx.target)
        except (OSError, sqlite3.Error, UpgradeError):
            with closing(sqlite3.connect(":memory:")) as empty:
                yield empty, Memory(unreadable=True)
            return
    db = home.store(key)
    header = home.read_prefix(key, 20)
    # From the persistence split, state placement inherits the holder's journal mode.
    if (
        (key == SHARED_DB or not since(ctx.target, "0.23.3"))
        and header[18:20] != b"\x02\x02"
        and wal_allowed(home, key, ctx.target, machine)
    ):
        enable_wal(db)
    if created:
        mode = direct_mode(None, 0o022, platform=machine.platform)
        if mode is not None:
            home.writable(key).chmod(mode)
    yield db, Memory(needs_import(db, key, ctx.target))


def _boundary(target: str) -> str:
    if target == "0.21.0":
        return "v2026.8.31:gateway/hosted_rooms.py:1136-1144"
    if since(target, "0.23.3"):
        return f"{git_tag(target)}:persistence/sqlite/gateway/_hosted_store.py:60-76,134-141"
    if not since(target, "0.21.3"):
        return f"{git_tag(target)}:gateway/hosted_rooms_common.py:130-138"
    return f"{git_tag(target)}:gateway/hosted_rooms_common.py:114-127"


BINDING = Binding(
    _open_work,
    members=_members,
    writes=_writes,
    groups={
        t: (Group(slots[0].name, slots[-1].name, "atomic", _boundary(t)),)
        for t, plan in PLANS.items()
        if (slots := plan.get("room-open"))
    },
    settings={t: Settings(True, _boundary(t)) for t, plan in PLANS.items() if "room-open" in plan},
)
