"""Start/ready handoff uses the two root stores, never named-profile fan-in."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade.engine.api import StepContext, UpgradeError
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_handoff_memory import SOURCE, TARGET, Invocation, Memory, identity
from hermes_upgrade.passes.room_launch import gateway_start
from hermes_upgrade.routines import rooms_handoff_standalone

VARIANTS = rooms_handoff_standalone.VARIANTS


def _members(ctx: StepContext) -> Iterator[Member]:
    root = ctx.root
    # The migration reproduces the local native gateway start, not a dashboard-only run.
    if (
        gateway_start(root, ctx.target) is True
        and root.info(SOURCE, follow_symlinks=False) is not None
        and root.store_exists(TARGET)
        and root.location(SOURCE) != root.location(TARGET)
    ):
        yield Member(root, SOURCE, evidence_key=f"{SOURCE}:hosted_rooms")


def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    yield Member(member.home, TARGET, evidence_key=f"{TARGET}:hosted_rooms")
    for key in (SOURCE, TARGET):
        for suffix in ("-wal", "-shm", "-journal"):
            if member.home.info(key + suffix, follow_symlinks=False) is not None:
                yield Member(member.home, key + suffix)


def _invocation(ctx: StepContext, member: Member, machine: Machine) -> Invocation:
    try:
        local = identity(member.home.read_text("install_id"))
    except OSError, UnicodeError, UpgradeError:
        local = None
    subject = f"sid:{machine.user_id}" if machine.family == "win32" else f"uid:{machine.user_id}"
    return Invocation(local, subject)


@contextmanager
def _work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home = member.home
    try:
        db = home.store_reader(SOURCE)
        db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        if write:
            db = home.store(SOURCE)
            db.execute("PRAGMA foreign_keys=ON")
    except sqlite3.Error, UpgradeError, OSError:
        with closing(sqlite3.connect(":memory:")) as empty:
            yield empty, Memory(bad=True)
        return
    yield db, Memory()


GROUPS = {
    target: (
        Group(
            "rooms-handoff-standalone/start",
            "rooms-handoff-standalone/ready",
            "autocommit",
            "v0.22.6:gateway/hosted_rooms_gateway_import.py:139-154,164-184",
        ),
    )
    for target, passes in PLANS.items()
    if "room-handoff" in passes
}
BINDING = Binding(_work, members=_members, writes=_writes, groups=GROUPS, invocation=_invocation)
