"""Eager (c): declare and widen an existing delivery queue, even if dormant.

The first queue transaction initializes before get_status reads both tables
(v2026.9.7:cron/delivery_queue.py:97-129,175-186; v1.0.2:89-151,206-217).
Claims, sends and retention are caller actions, not schema work. Journal and
chmod still require a modelled start; none is inferred from a queue file.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade import git_tag
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, Refused, Settings
from hermes_upgrade.passes.deliveries_open_memory import (
    KEY,
    TARGETS,
    WIDE,
    Memory,
    State,
    attempted,
    prepare,
    private,
    settings,
)
from hermes_upgrade.passes.executions_open_memory import planning_reader
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.other_store_boundary import original_refusal, write_refusal
from hermes_upgrade.passes.store_look import UNOBSERVED, StoreUnobserved, may_exist
from hermes_upgrade.routines import (
    deliveries_declared_schema,
    deliveries_widen_status,
    delivery_tombstones_widen_status,
)

VARIANTS = (
    *deliveries_declared_schema.VARIANTS,
    *deliveries_widen_status.VARIANTS,
    *delivery_tombstones_widen_status.VARIANTS,
)


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    home = member.home
    probe, reason, memory = None, original_refusal(home, KEY), None
    if not reason:
        try:
            memory = settings(home, machine, ctx.target, exists=True)
        except StoreUnobserved:
            reason = UNOBSERVED
    if memory is not None:
        probe, reason = planning_reader(home, KEY, "queue", full=write)
    if probe is None or memory is None:
        yield None, Refused("deliveries-open", f"{KEY}: {reason}")
        return
    # Write opens follow a pending probe only. The tagged queue opener runs its initializer on the
    # actual path (v2026.9.7:cron/delivery_queue.py:97-129; v1.0.2:89-151), so stored permissions
    # that refuse that write leave the queue untouched and reported once (J23 retired); the staged
    # copy is not the opener's access.
    if write and (reason := write_refusal(home, KEY, switch=memory.journal.enable_wal)):
        yield None, Refused("deliveries-open", f"{KEY}: {reason}")
        return
    db = home.store(KEY) if write else probe
    if write:
        prepare(db, home, machine, ctx.target, memory)
    yield db, memory


def members(ctx: StepContext) -> Iterator[Member]:
    if may_exist(ctx.home, KEY):
        yield Member(ctx.home, KEY)


def invocation(ctx: StepContext, member: Member, machine: Machine) -> set[str]:
    # A same-text rebuild repeats on a later open, not within the framework's settling loop.
    return set()


def save(db: sqlite3.Connection, state: State, stopped: bool) -> None:
    if (
        not stopped
        and state.extra.private
        and state.extra.journal.journal_unknown
        and "mode-not-decided" not in attempted(state)
    ):
        attempted(state).add("mode-not-decided")
        state.ctx.owe(
            "unknown", "deliveries-open: file-mode tightening not decided; configuration unavailable"
        )
    if not stopped and state.target not in ("0.21.1", "0.21.2"):
        private(state.home, state.extra)


def source(target: str) -> str:
    span = "81-131" if target in ("0.21.1", "0.21.2") else "79-136" if target == "0.21.3" else "89-161"
    return f"{git_tag(target)}:cron/delivery_queue.py:{span}"


BINDING = Binding(
    open_work,
    members=members,
    invocation=invocation,
    save=save,
    groups={
        target: (
            Group(
                "deliveries-widen-status" if target in WIDE else "deliveries-declared-schema",
                "deliveries-declared-schema",
                "autocommit",
                source(target),
            ),
        )
        for target in TARGETS
    },
    settings={target: Settings(False, source(target)) for target in TARGETS},
)
