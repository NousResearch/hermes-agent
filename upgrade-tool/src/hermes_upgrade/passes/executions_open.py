"""Open existing execution ledgers without running live recovery.

Incident DDL is already eager (c), not scheduled recovery: its CREATE/indexes and
nullable ALTER depend only on the ledger (v2026.8.27:cron/incidents.py:81-110;
v1.0.2:cron/incidents.py:75-103). All incident readers initialize first
(v2026.8.27:114-128,262-301; v0.22.6:107-111,264-293;
v1.0.2:63-111,281-310), so an early empty table does not change their results.
From 0.20.6 through 0.21.3 accept only the original rowid table
(v2026.8.27:cron/incidents.py:89-102). From 0.21.4 accept that shape,
the new CREATE with alerted_at before closed_at, or the old CREATE with
alerted_at appended by ALTER (v2026.9.21:cron/incidents.py:73-98).
Only absent or declared job/state indexes qualify in either era.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, Refused, Settings
from hermes_upgrade.passes.executions_open_memory import (
    Memory,
    configure,
    inspect,
    network_default,
    planning_reader,
)
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.other_store_boundary import original_refusal, write_refusal
from hermes_upgrade.passes.store_look import UNOBSERVED, journal_mode, may_exist
from hermes_upgrade.routines import (
    executions_declared_schema,
    executions_delivery_outcome,
    executions_handoff_columns,
    executions_occurrence_column,
    executions_progress_column,
    executions_widen_status,
)

VARIANTS = (
    *executions_declared_schema.VARIANTS,
    *executions_handoff_columns.VARIANTS,
    *executions_occurrence_column.VARIANTS,
    *executions_delivery_outcome.VARIANTS,
    *executions_progress_column.VARIANTS,
    *executions_widen_status.VARIANTS,
)

_PROGRESS_TARGETS = RELEASES[RELEASES.index("0.21.6") : RELEASES.index("0.22.5") + 1]
_WIDEN_TARGETS = RELEASES[RELEASES.index("0.22.6") :]
_LONG_TIMEOUT_TARGETS = RELEASES[RELEASES.index("0.23.6") :]
_NETWORK_GUARD_TARGETS = RELEASES[RELEASES.index("0.23.2") :]

_INITIALIZERS = {
    "0.20.1": "v2026.8.13:cron/executions.py:27-83",
    "0.20.2": "v2026.8.16:cron/executions.py:30-87",
    "0.20.3": "v2026.8.16.2:cron/executions.py:30-87",
    "0.20.4": "v2026.8.18:cron/executions.py:30-87",
    "0.20.5": "v2026.8.19:cron/executions.py:30-87",
    "0.20.6": "v2026.8.27:cron/executions.py:30-87",
    "0.21.0": "v2026.8.31:cron/executions.py:30-89",
    "0.21.1": "v2026.9.7:cron/executions.py:36-87; cron/ledger.py:12-47",
    "0.21.2": "v2026.9.11:cron/executions.py:36-88; cron/ledger.py:12-47",
    "0.21.3": "v2026.9.14:cron/executions.py:35-96; hermes_cli/sqlite_util.py:18-79",
    "0.21.4": "v2026.9.21:cron/executions.py:40-101; hermes_cli/sqlite_util.py:18-79",
    "0.21.5": "v2026.9.24:cron/executions.py:40-101; hermes_cli/sqlite_util.py:18-79",
    **{
        target: f"v{target}:cron/executions.py:44-106; hermes_cli/sqlite_util.py:18-79"
        for target in _PROGRESS_TARGETS
    },
    **{
        target: f"v{target}:cron/executions.py:50-59,62-105; hermes_cli/sqlite_util.py:18-67"
        for target in _WIDEN_TARGETS
    },
    **{
        target: f"v{target}:cron/executions.py:49-66,69-112; hermes_cli/sqlite_util.py:18-67"
        for target in _LONG_TIMEOUT_TARGETS
    },
}
_INCIDENT_INITIALIZERS = {
    "0.20.6": "v2026.8.27:cron/incidents.py:55-58,81-128",
    "0.21.0": "v2026.8.31:cron/incidents.py:55-60,83-130",
    "0.21.1": "v2026.9.7:cron/incidents.py:54-95; cron/ledger.py:12-47",
    "0.21.2": "v2026.9.11:cron/incidents.py:54-95; cron/ledger.py:12-47",
    "0.21.3": "v2026.9.14:cron/incidents.py:54-97",
    "0.21.4": "v2026.9.21:cron/incidents.py:58-106",
    "0.21.5": "v2026.9.24:cron/incidents.py:58-106",
    **{target: f"v{target}:cron/incidents.py:63-111" for target in (*_PROGRESS_TARGETS, *_WIDEN_TARGETS)},
}
_FIRST = "executions-declared-schema/base"
_INDEX = "executions-declared-schema/indexes"
_TAIL = "executions-declared-schema/tail"
_INCIDENTS = "executions-declared-schema/incidents"


def _scheduler_start_established(home_view: HomeView, profile: str | None) -> bool:
    # Interim launch-scope resolver: never infer a scheduler launch for an absent ledger.
    return may_exist(home_view, "cron/executions.db")


def _members(ctx: StepContext) -> Iterator[Member]:
    if _scheduler_start_established(ctx.home, ctx.home.profile):
        yield Member(ctx.home, "cron/executions.db")


# The parent open_work creates for an absent ledger; the same test guards the mkdir there.
def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    if not may_exist(member.home, member.key) and member.home.info("cron") is None:
        yield Member(member.home, "cron")


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    home, key = member.home, member.key
    exists = may_exist(home, key)
    if exists and (reason := original_refusal(home, key)):
        yield None, Refused("executions-open", f"{key}: {reason}")
        return
    memory = inspect(home, machine, target=ctx.target)
    target = ctx.target
    # v0.22.1:hermes_state_wal.py:277-304 defers transitions under a held process config lock;
    # the stopped Hermes process cannot hold that lock during an offline upgrade.
    if target in (*_PROGRESS_TARGETS, *_WIDEN_TARGETS, "0.21.2", "0.21.3", "0.21.4", "0.21.5"):
        mount = machine.mount_type(home.location(key)) if machine.family == "linux" else ""
        cross_vm = target != "0.21.2" and mount in {
            "virtiofs",
            "fuse.virtiofs",
            "9p",
            "9p2000",
            "9p2000.l",
            "9p2000.u",
        }
        default_delete = target in _NETWORK_GUARD_TARGETS and network_default(home, mount)
        memory = replace(
            memory,
            fallback_readback=True,
            guard_unknown=target != "0.21.2",
            cross_vm=cross_vm,
            network_default=default_delete,
            typed_lock_errors=target in RELEASES[RELEASES.index("0.21.5") :],
            execution_timeout=30000 if target in _LONG_TIMEOUT_TARGETS else 5000,
            enable_wal=memory.enable_wal and not (cross_vm or default_delete),
        )
    if not exists and not write:
        with closing(sqlite3.connect(":memory:", autocommit=True)) as empty:
            yield empty, memory
        return
    if exists and memory.enable_wal:
        if (mode := journal_mode(home, key)) == "unknown":
            yield None, Refused("executions-open", f"{key}: {UNOBSERVED}")
            return
        memory = replace(memory, enable_wal=mode == "rollback")
    probe, reason = planning_reader(home, key, "execution", full=write) if exists else (None, "")
    if reason:
        yield None, Refused("executions-open", f"{key}: {reason}")
        return
    # Write opens follow a pending probe only. The tagged opener initializes the actual path and
    # propagates a failed write (v1.0.2:hermes_cli/sqlite_util.py:42-66), so stored permissions that
    # refuse it leave the ledger untouched and reported once (J23 retired); the staged copy is not
    # the opener's access.
    # configure() switches a store that is not in WAL mode to WAL exactly when enable_wal is set.
    if write and exists and (reason := write_refusal(home, key, switch=memory.enable_wal)):
        yield None, Refused("executions-open", f"{key}: {reason}")
        return
    if write and not exists and home.info("cron") is None:
        home.mkdir("cron", mode=machine.created_mode(0o777))
    if write:
        db = home.store(key)
        if not exists and machine.platform.posix_modes:
            home.chmod(key, machine.created_mode())
        configure(db, memory, machine)
        yield db, memory
    else:
        assert probe is not None
        yield probe, memory


def _groups(target: str, source: str) -> tuple[Group, ...]:
    incident = _INCIDENT_INITIALIZERS.get(target)
    if incident is None:
        return (Group(_FIRST, _INCIDENTS, "autocommit", source),)
    if target in _WIDEN_TARGETS:
        return (
            Group(_FIRST, _FIRST, "autocommit", source),
            Group(
                "executions-widen-status",
                "executions-widen-status",
                "autocommit",
                f"v{target}:cron/executions.py:{'115-140' if target in _LONG_TIMEOUT_TARGETS else '108-133'}",
            ),
            Group("executions-handoff-columns", _TAIL, "autocommit", source),
            Group(_INCIDENTS, _INCIDENTS, "autocommit", incident),
        )
    return (Group(_FIRST, _TAIL, "autocommit", source), Group(_INCIDENTS, _INCIDENTS, "autocommit", incident))


# Original: the binding tracks the J19 diagnostic separately from any durable schema change.
def _invocation(ctx: StepContext, member: Member, machine: Machine) -> set[str]:
    return set()


BINDING = Binding(
    open_work,
    members=_members,
    writes=_writes,
    invocation=_invocation,
    groups={target: _groups(target, source) for target, source in _INITIALIZERS.items()},
    settings={target: Settings(False, source) for target, source in _INITIALIZERS.items()},
)
