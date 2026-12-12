"""Open an existing delivery queue before the scheduler drains it."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import git_tag
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member, Settings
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
from hermes_upgrade.passes.machine import Machine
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
    exists = home.store_exists(KEY)
    memory = settings(home, machine, ctx.target, exists=exists)
    if not exists:
        with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
            yield db, memory
        return
    db = home.store(KEY) if write else home.store_reader(KEY)
    if write:
        prepare(db, home, machine, ctx.target, memory)
    yield db, memory


def admit(db: sqlite3.Connection, state: State) -> bool:
    # A queue is not evidence that a gateway drain will run. Await launch-scope resolution.
    return False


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
    admit=admit,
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
