"""Offline half of the canonical gateway's standalone-room takeover."""

import json
import re
import sqlite3
from dataclasses import dataclass

from hermes_upgrade.lib.sqlitex import transaction
from hermes_upgrade.passes.api import PassState

SOURCE = "shared-state.db"
TARGET = "state.db"
RECEIPTS = "hosted_room_gateway_handoffs"
OWNER = "gateway.hosted.owner.v1:"
SUFFIX = ":gateway-store"


@dataclass(slots=True)
class Invocation:
    local: str | None
    subject: str
    timestamp: float | None = None

    @property
    def fence(self) -> str:
        return (self.local or "") + SUFFIX


@dataclass(slots=True)
class Memory:
    bad: bool = False


type State = PassState[Memory]


class PendingCopy(sqlite3.DatabaseError):
    """The source open/import or destination publication did not complete."""


# Copied from hermes-agent v1.0.2 hermes_cli/install_identity.py:50-58; changes: caller uses overlay.
def identity(data: str) -> str | None:
    text = data.strip().lower()
    return f"install:{text}" if re.fullmatch(r"[0-9a-f]{32}", text) else None


def table(db: sqlite3.Connection, name: str) -> str | None:
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    return row[0] if row else None


def columns(db: sqlite3.Connection, name: str) -> tuple[str, ...]:
    return tuple(row[1] for row in db.execute(f"PRAGMA table_info({_quote(name)})"))


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _invocation(state: State) -> Invocation:
    assert isinstance(state.invocation, Invocation)
    return state.invocation


# Copied from hermes-agent v0.22.6 gateway/hosted_rooms_gateway_import.py:78-89; changes: probe separately.
def _fenced(db: sqlite3.Connection, fence: str) -> frozenset[str]:
    receipt_filter = f" AND room_id NOT IN (SELECT room_id FROM {RECEIPTS})" if table(db, RECEIPTS) else ""
    return frozenset(
        row[0]
        for row in db.execute(
            "SELECT room_id FROM hosted_rooms WHERE authority_gateway_id=? AND disbanded_at IS NULL"
            + receipt_filter,
            (fence,),
        )
    )


def _forward_settled(db: sqlite3.Connection) -> bool:
    return bool(
        table(db, "hosted_room_legacy_imports")
        and db.execute(
            "SELECT 1 FROM hosted_room_legacy_imports WHERE source=?",
            (TARGET,),
        ).fetchone()
    )


def pending(db: sqlite3.Connection, state: State) -> bool:
    call = _invocation(state)
    if state.extra.bad or call.local is None:
        return True
    try:
        return bool(
            not _forward_settled(db)
            or not table(db, RECEIPTS)
            or _fenced(db, call.fence)
            or db.execute(
                "SELECT 1 FROM hosted_rooms WHERE disbanded_at IS NULL AND authority_gateway_id=?",
                (call.local,),
            ).fetchone()
            or _former_fence(db, call.fence)
        )
    except sqlite3.Error:
        return True


def _former_fence(db: sqlite3.Connection, fence: str) -> bool:
    return (
        db.execute(
            "SELECT 1 FROM hosted_rooms WHERE authority_gateway_id GLOB 'install:*:gateway-store'"
            " AND authority_gateway_id<>? AND disbanded_at IS NULL"
            + (f" AND room_id NOT IN (SELECT room_id FROM {RECEIPTS})" if table(db, RECEIPTS) else ""),
            (fence,),
        ).fetchone()
        is not None
    )


# Copied from hermes-agent v0.22.6 gateway/hosted_room_replicas.py:25-27,68-77; changes: inline JSON helpers.
def _event(
    db: sqlite3.Connection, room: str, seq: int, kind: str, old: str, new: str, epoch: int, now: float
):
    payload = json.dumps(
        {"previous_gateway_id": old, "authority_gateway_id": new, "authority_epoch": epoch},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    db.execute(
        """INSERT INTO hosted_room_events
               (room_id,seq,event_id,kind,actor_json,authority_epoch,payload_json,created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
        (
            room,
            seq,
            f"system:authority-{kind}:{epoch}",
            f"authority.{kind}",
            '{"id":"authority-control","kind":"system"}',
            epoch,
            payload,
            now,
        ),
    )


# Copied from hermes-agent v0.22.6 gateway/hosted_room_replicas.py:262-283; changes: overlay transaction.
def _demote(db: sqlite3.Connection, room: str, local: str, fence: str, epoch: int, now: float) -> None:
    with transaction(db):
        row = db.execute(
            "SELECT authority_gateway_id,authority_epoch,next_seq FROM hosted_rooms"
            " WHERE room_id=? AND disbanded_at IS NULL",
            (room,),
        ).fetchone()
        if row is None:
            raise PendingCopy("missing source room")
        if row[:2] == (fence, epoch):
            return
        if row[0] != local or epoch <= int(row[1]):
            raise PendingCopy("source authority did not admit demotion")
        _event(db, room, row[2], "lost", local, fence, epoch, now)
        _update(db, room, fence, epoch, now)


# Copied from hermes-agent v0.22.6 gateway/hosted_rooms_gateway_import.py:62-75; changes: no live service.
def _fence_source(db: sqlite3.Connection, state: State, local: str, fence: str) -> None:
    offset = 0
    while True:
        page = db.execute(
            "SELECT room_id,authority_gateway_id,authority_epoch,members_json,"
            " revision,created_at,updated_at,next_seq FROM hosted_rooms WHERE disbanded_at IS NULL"
            " ORDER BY updated_at DESC,room_id ASC LIMIT 500 OFFSET ?",
            (offset,),
        ).fetchall()
        # list_rooms hydrates the whole page before any demotion.
        rows = [
            (r[0], r[1], int(r[2]), json.loads(r[3]), int(r[4]), float(r[5]), float(r[6]), int(r[7]))
            for r in page
        ]
        for room, gateway, epoch, *_ in rows:
            if gateway == local:
                _demote(db, room, local, fence, epoch + 1, state.machine.now().timestamp())
        if len(page) < 500:
            return
        offset += len(page)


def _update(db: sqlite3.Connection, room: str, gateway: str, epoch: int, now: float) -> None:
    db.execute(
        """UPDATE hosted_rooms SET authority_gateway_id=?,authority_epoch=?,next_seq=next_seq+1,
               revision=revision+1,updated_at=? WHERE room_id=?""",
        (gateway, epoch, now, room),
    )


# Copied from hermes-agent v0.22.6 gateway/hosted_rooms_legacy_import.py:50-115; changes: only= branch.
def _copy(source: sqlite3.Connection, dest: sqlite3.Connection, missing: frozenset[str], skip_claims: bool):
    names = [
        row[0]
        for row in source.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'hosted_room*'"
        )
    ]
    for name in sorted(names, key=lambda n: (n != "hosted_rooms", n)):
        if (
            name in {"hosted_room_driver_leases", "hosted_room_legacy_imports"}
            or name.endswith(("_next", "_migrating"))
            or (skip_claims and name == "hosted_room_router_claims")
        ):
            continue
        if not table(dest, name):
            ddl = table(source, name)
            assert ddl is not None
            dest.execute(ddl)
        selected = tuple(c for c in columns(source, name) if c in columns(dest, name))
        if "room_id" not in selected:
            continue
        fields = ", ".join(map(_quote, selected))
        index = selected.index("room_id")
        rows = (
            row
            for row in source.execute(f"SELECT {fields} FROM {_quote(name)}")
            if str(row[index]) in missing
        )
        values = ", ".join("?" for _ in selected)
        dest.executemany(f"INSERT INTO {_quote(name)} ({fields}) VALUES ({values})", rows)
    # The source has already passed room-open and the receipt guard; its core
    # tables provide authority, actor and event_bytes, so no legacy defaults are needed.


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/hosted_rooms.py:496-521; changes: stopped writer.
def _publish(
    source: sqlite3.Connection,
    dest: sqlite3.Connection,
    fenced: frozenset[str],
    call: Invocation,
    now: float,
    skip_claims: bool,
    allow_missing_claim: bool,
) -> None:
    assert call.local is not None
    with transaction(dest):
        known = {
            row[0]
            for row in dest.execute(
                "SELECT room_id FROM hosted_rooms UNION SELECT room_id FROM hosted_room_retired_ids"
            )
        }
        missing = fenced - known
        if missing:
            _copy(source, dest, missing, skip_claims)
        for room in sorted(missing):
            row = dest.execute(
                "SELECT authority_epoch,next_seq FROM hosted_rooms WHERE room_id=?", (room,)
            ).fetchone()
            if row is None:
                if allow_missing_claim:
                    continue
                raise PendingCopy("copied room is missing")
            epoch = int(row[0]) + 1
            _event(dest, room, row[1], "claimed", call.fence, call.local, epoch, now)
            _update(dest, room, call.local, epoch, now)
            dest.execute(
                "INSERT OR IGNORE INTO state_meta(key,value) VALUES (?,?)", (OWNER + room, call.subject)
            )


# Copied from hermes-agent v0.22.6 gateway/hosted_rooms_gateway_import.py:120-157;
# changes: overlay and G11/G13.
def run(
    db: sqlite3.Connection,
    state: State,
    *,
    ready: bool,
    skip_claims: bool,
    source: str,
    allow_missing_claim: bool = False,
) -> None:
    call = _invocation(state)
    if state.extra.bad:
        state.stop("G11", "shared-state.db could not be opened for handoff.")
    if call.local is None:
        state.stop("G13", "install_id is unavailable; shared-state.db room authority was not rebound.")
    with state.suppressed(PendingCopy, source=source):
        _handoff(db, state, call, skip_claims, allow_missing_claim)
        return
    # The start failure is provisional until the tagged ready retry (v1.0.2:
    # gateway/hosted_rooms_gateway_import.py:127-144). Keep earlier committed fences.
    if ready and pending(db, state):
        state.hold("G11", f"Room handoff from {SOURCE} to {TARGET} remains incomplete after ready.")


def _handoff(
    db: sqlite3.Connection, state: State, call: Invocation, skip_claims: bool, allow_missing_claim: bool
) -> None:
    assert call.local is not None
    try:
        if not _forward_settled(db) or "event_bytes" not in columns(db, "hosted_rooms"):
            state.stop("G11", "shared-state.db has no completed forward import for handoff.")
        target = state.home.store_reader(TARGET)
        if not table(target, "hosted_rooms") or not table(target, "state_meta"):
            raise PendingCopy("destination opener not settled")
        _fence_source(db, state, call.local, call.fence)
        with transaction(db):
            db.execute(
                f"CREATE TABLE IF NOT EXISTS {RECEIPTS} (room_id TEXT PRIMARY KEY, handed_at REAL NOT NULL)"
            )
            fenced = _fenced(db, call.fence)
        if _former_fence(db, call.fence) and not fenced:
            state.hold("G13", "shared-state.db has unreceipted fences for another installation identity.")
        if not fenced:
            return
        if call.timestamp is None:
            call.timestamp = state.machine.now().timestamp()
    except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError) as exc:
        raise PendingCopy("handoff preparation failed") from exc

    # The release can retry a database failure, not a failed upgrade stage.
    dest = state.home.store(TARGET)
    now = call.timestamp
    try:
        dest.execute("PRAGMA foreign_keys=ON")
        _publish(db, dest, fenced, call, now, skip_claims, allow_missing_claim)
        with transaction(db):
            db.executemany(
                f"INSERT OR IGNORE INTO {RECEIPTS} (room_id,handed_at) VALUES (?,?)",
                [(room, now) for room in sorted(fenced)],
            )
    except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError) as exc:
        raise PendingCopy("handoff left unconverted") from exc
