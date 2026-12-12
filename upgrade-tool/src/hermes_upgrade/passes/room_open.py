"""Prepare authority in startup placements; import only into the root shared store.

Router claims are class (c) starting in 0.23.0: the fixed declaration is
independent of which call will acquire it. The target `_claim` and final
`claim_router_call`/`release_router_call` consume that declaration; no row
operation is replayed (class (b)).

| Target | Declaration and consumer |
| --- | --- |
| 0.23.0 | v0.23.0:tui_gateway/hosted_room_router_call.py:85-87,105-125 |
| 0.23.4 | v0.23.4:persistence/sqlite/gateway/hosted_rooms.py:68-70,764-786 |
| 1.0.2 | v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:69-71,862-884 |
"""

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

import yaml
from ruamel.yaml.error import YAMLError

from hermes_upgrade import git_tag
from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Binding, Group, Member, Settings
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_open_memory import (
    SHARED_DB,
    STATE_DB,
    Memory,
    State,
    apply_journal,
    journal_action,
    needs_import,
    read_config,
)
from hermes_upgrade.routines import (
    rooms_import_pre_isolation,
    rooms_reconcile_authority,
    rooms_router_claims_schema,
)

VARIANTS = (
    *rooms_reconcile_authority.VARIANTS,
    *rooms_import_pre_isolation.VARIANTS,
    *rooms_router_claims_schema.VARIANTS,
)


def _members(ctx: StepContext) -> Iterator[Member]:
    # v2026.8.31:gateway/hosted_rooms.py:269-275; v2026.9.11:gateway/hosted_rooms.py:398-413.
    root = ctx.root
    served = root.is_file("gateway_state.json")
    if not since(ctx.target, "0.21.2"):
        if root.store_exists(STATE_DB) and (served or _standalone_configured(root, ctx.target)):
            yield Member(root, STATE_DB, evidence_key=f"{STATE_DB}:hosted_rooms")
        return
    shared_open = _standalone_configured(root, ctx.target) or (
        not since(ctx.target, "0.22.1") and served
    ) or root.info(SHARED_DB, follow_symlinks=False) is not None
    if shared_open:
        yield Member(root, SHARED_DB, evidence_key=f"{SHARED_DB}:hosted_rooms")
    # v0.22.1:gateway/session_hosted_service.py:15-19,245-263;
    # v1.0.2:gateway/session_hosted_service.py:53-58 and tui_gateway/hosted_room_service.py:184-195.
    if since(ctx.target, "0.22.1"):
        multiplex = _authored_multiplex(root, ctx.target)
        seen = {root.location(SHARED_DB)} if shared_open else set()
        for home in ctx.homes:
            if home.id in ctx.held or not _canonical_eligible(root, home, ctx.target, multiplex):
                continue
            location = home.location(STATE_DB)
            if location not in seen:
                seen.add(location)
                yield Member(home, STATE_DB, evidence_key=f"{STATE_DB}:hosted_rooms")


# Copied from hermes-agent v0.22.1 gateway/config.py:765-774; changes: persisted choices only.
def _authored_multiplex(root: HomeView, target: str) -> bool:
    try:
        data = read_config(root, target)
    except (OSError, ValueError, YAMLError, yaml.YAMLError):
        return False
    value = data.get("multiplex_profiles")
    gateway = data.get("gateway")
    if value is None and isinstance(gateway, dict):
        value = gateway.get("multiplex_profiles")
    return str(value).strip().lower() in {"true", "yes", "on", "1"}


def _canonical_eligible(root: HomeView, home: HomeView, target: str, multiplex: bool) -> bool:
    if not home.store_exists(STATE_DB):
        return False  # state-open already ran; the holder owns creation.
    name = home.id.removeprefix("profile:") if home.id != "root" else "default"
    if since(target, "0.23.4") and root.info(
        f"profiles_run_elsewhere/{name}.json", follow_symlinks=False
    ) is not None:
        return False
    if home.id == "root":
        # The local native-gateway start is evidenced by its persisted state; a holder
        # alone (e.g. plain CLI or the fresh driver) is not evidence that rooms opened.
        return root.is_file("gateway_state.json") or multiplex
    if (
        not multiplex or name == "default" or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name)
        or root.info(f"profiles/.deleted/{name}") is not None or home.info("gateway.parked") is not None
    ):
        return False
    try:
        gateway = read_config(home, target).get("gateway")
    except (OSError, ValueError, YAMLError, yaml.YAMLError):
        return True  # v1.0.2:hermes_cli/profiles.py:1029-1068.
    value = gateway.get("standalone") if isinstance(gateway, dict) else None
    if isinstance(value, str):
        return value.strip().lower() not in {"true", "yes", "on", "1"}
    return not bool(value)


def _standalone_configured(home: HomeView, target: str) -> bool:
    # The driver's native gateway does not also start the dashboard. Explicit
    # legacy mode selects the separate local dashboard branch when configured.
    # v1.0.2:hermes_cli/web_server_session_relay.py:42-91, web_server_app.py:87-106.
    try:
        dashboard = read_config(home, target).get("dashboard")
    except OSError:
        return True
    except (ValueError, YAMLError, yaml.YAMLError):
        return False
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
    conn = None
    memory = None
    action = "inherit"
    try:
        # Shared startup runs in root scope first; canonical home opens use their own config.
        write_open = key == STATE_DB or _standalone_configured(ctx.root, ctx.target) or (
            ctx.root.is_file("gateway_state.json")
            and (not since(ctx.target, "0.22.1") or since(ctx.target, "0.22.6"))
        )
        policy = rooms_reconcile_authority.connection.for_target(ctx.target)
        if (key == SHARED_DB or not policy.profile_holder) and (
            created or home.read_prefix(key, 20)[18:20] != b"\x02\x02"
        ):
            action = journal_action(
                home, key, ctx.root if key == SHARED_DB else home, ctx.target, machine,
                cross_vm=policy.cross_vm, network=policy.network,
            )
        if not created:
            conn = home.store_reader(key)
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            memory = Memory(
                needs_import(conn, key, ctx.target), journal_pending=write_open and action == "wal"
            )
    except (OSError, sqlite3.Error):
        with closing(sqlite3.connect(":memory:")) as empty:
            yield empty, Memory(unreadable=True, existing=False)
        return
    if write:
        # Staging failures belong to the tool, not the tagged SQLite opener.
        conn = home.store(key)
    try:
        if write and conn is not None:
            memory = Memory(needs_import(conn, key, ctx.target))
            if created or not since(ctx.target, "0.23.0"):
                apply_journal(conn, machine, action)
            else:
                memory.journal_after = action
    except sqlite3.Error:
        if write and created and home.info(key, follow_symlinks=False) is not None:
            home.remove(key)
        with closing(sqlite3.connect(":memory:")) as empty:
            yield empty, Memory(unreadable=True, existing=False)
        return
    if write and created:
        # v2026.9.21:hermes_cli/sqlite_util.py:42-63 and v1.0.2:_hosted_store.py:72-76
        # create via sqlite3.connect, without chmod. Canonical holder creation is state-open.
        home.chmod(key, machine.created_mode())
    if conn is not None and memory is not None:
        yield conn, memory
    else:
        with closing(sqlite3.connect(":memory:")) as empty:
            yield empty, Memory(needs_import(empty, key, ctx.target), existing=False)


def _save(conn: sqlite3.Connection, state: State, stopped: bool) -> None:
    # Journal mode commits outside the schema transaction; don't publish it on a failed declaration.
    if not stopped and state.extra.journal_after != "inherit":
        apply_journal(conn, state.machine, state.extra.journal_after)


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
    save=_save,
    groups={
        t: (Group(slots[0].name, slots[-1].name, "atomic", _boundary(t)),)
        for t, plan in PLANS.items()
        if (slots := plan.get("room-open"))
    },
    settings={t: Settings(True, _boundary(t)) for t, plan in PLANS.items() if "room-open" in plan},
)
