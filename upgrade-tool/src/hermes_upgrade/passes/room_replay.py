"""Eager policy snapshot sync over admitted local room logs (class (c)).

| Target | Tagged snapshot and materialization |
| --- | --- |
| 0.21.0 | v2026.8.31:gateway/hosted_room_policy_checkpoint.py:224-270,440-540 |
| 0.22.7 | v0.22.7:gateway/hosted_room_policy_checkpoint.py:198-339,341-365 |
| 1.0.2 | v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:366-389,431-502 |

Target and final snapshot read the converted cursor, threads, and watermarks;
transcript and publication readers also see the replayed state. The sync has a
fixed tagged page bound. Caller-specific snapshot budgets, remote pages,
router actions, acknowledgements and worker leases are outside the unit.
"""

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext, UpgradeError
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.room_replay_memory import Room, exists, ready
from hermes_upgrade.routines import rooms_policy_replay

VARIANTS = rooms_policy_replay.VARIANTS


def _local(ctx: StepContext) -> str | None:
    try:
        value = ctx.root.read_bytes("install_id").decode("utf-8-sig").strip().lower()
    except OSError, UnicodeError, UpgradeError:
        return None
    return "install:" + value if re.fullmatch(r"[0-9a-f]{32}", value) else None


def _rooms(db: sqlite3.Connection, local: str | None, canonical: bool) -> Iterator[str]:
    owner = "EXISTS(SELECT 1 FROM state_meta WHERE key='gateway.hosted.owner.v1:'||r.room_id)"
    owned = owner if canonical and exists(db, "state_meta") else "0"
    projected = """(EXISTS(SELECT 1 FROM hosted_room_policy_cursors c WHERE c.room_id=r.room_id)
                  OR EXISTS(SELECT 1 FROM hosted_room_policy_transcript_state s WHERE s.room_id=r.room_id))"""
    # Never project an explicitly foreign or fenced room just because it has an old cursor.
    yield from (
        row[0]
        for row in db.execute(
            f"""SELECT r.room_id FROM hosted_rooms r WHERE r.disbanded_at IS NULL
                AND (r.authority_gateway_id=? OR (r.authority_gateway_id='legacy' AND {projected}))
                AND ({owned if canonical else '1'} OR {projected}) ORDER BY r.room_id""",
            (local,),
        )
    )


def _members(ctx: StepContext) -> Iterator[Member]:
    local = _local(ctx)
    seen: set[str] = set()
    for home in ctx.homes:
        if home.id in ctx.held:
            continue
        for key in ("state.db", "shared-state.db") if home.id == "root" else ("state.db",):
            if not home.store_exists(key):
                continue
            location = home.location(key)
            if location in seen:
                continue
            seen.add(location)
            try:
                db = home.store_reader(key)
                if not ready(db) or not exists(db, "hosted_rooms") or not exists(db, "hosted_room_events"):
                    continue
                canonical = key == "state.db" and since(ctx.target, "0.22.1")
                for room in _rooms(db, local, canonical):
                    if isinstance(room, str) and room:
                        yield Member(home, f"{key}#{room}")
            except OSError, sqlite3.Error, UpgradeError:
                continue


def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    key = member.key.partition("#")[0]
    # Dated child rows are independent; only physical admission of the container is relevant here.
    yield Member(member.home, key, evidence_key=member.key)
    for suffix in ("-wal", "-shm", "-journal"):
        if member.home.info(key + suffix, follow_symlinks=False) is not None:
            yield Member(member.home, key + suffix)


@contextmanager
def _open(ctx: StepContext, member: Member, write: bool, machine: Machine):
    key, _, room = member.key.partition("#")
    home = member.home
    db = home.store(key) if write else home.store_reader(key)
    tip, gateway, epoch = db.execute(
        "SELECT next_seq-1,authority_gateway_id,authority_epoch FROM hosted_rooms WHERE room_id=?", (room,)
    ).fetchone()
    blocked = (
        key == "shared-state.db"
        and since(ctx.target, "0.21.4")
        and not (
            exists(db, "hosted_room_legacy_imports")
            and db.execute("SELECT 1 FROM hosted_room_legacy_imports WHERE source='state.db'").fetchone()
        )
    )
    yield db, Room(room, int(tip), str(gateway), int(epoch), blocked)


BINDING = Binding(
    _open,
    members=_members,
    writes=_writes,
    groups={
        t: (
            Group(
                "rooms-policy-replay",
                "rooms-policy-replay",
                "autocommit",
                "v2026.8.31:gateway/hosted_room_policy_checkpoint.py:440-521; "
                "v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:431-472",
            ),
        )
        for t, passes in PLANS.items()
        if "room-replay" in passes
    },
)
