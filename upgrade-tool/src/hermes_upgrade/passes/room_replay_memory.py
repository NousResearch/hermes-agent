"""Durable room-log projection, independent of the worker and policy planner."""

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass

from hermes_upgrade.lib.sqlitex import transaction
from hermes_upgrade.passes.api import PassState

PREFIX = "hosted_room_policy_"
TABLES = tuple(
    PREFIX + name
    for name in (
        "cursors",
        "transcript_state",
        "transcript",
        "threads",
        "events",
        "watermarks",
        "publications",
    )
)
EVENTS = "room_id,seq,event_id,kind,actor_json,authority_epoch,payload_json,created_at"
TERMINAL = frozenset({"turn.settled", "turn.failed", "turn.cancelled", "turn.deferred"})
REOPENED = (*sorted(TERMINAL), "message.member", "room.assignment", "room.routed", "room.continued")
PAGE_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Rules:
    stamp: int
    late: bool = True
    receipts: bool = False
    assignment: bool = False
    routing: bool = False
    protect_newer: bool = False


@dataclass(frozen=True, slots=True)
class Room:
    id: str
    tip: int
    gateway: str
    epoch: int
    blocked: bool


type State = PassState[Room]


def exists(db, name):
    return (
        db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
        is not None
    )


def ready(db):
    return all(exists(db, table) for table in TABLES)


def _position(db, room):
    row = db.execute("SELECT through_seq FROM hosted_room_policy_cursors WHERE room_id=?", (room,)).fetchone()
    stamp = db.execute(
        "SELECT schema_version FROM hosted_room_policy_transcript_state WHERE room_id=?", (room,)
    ).fetchone()
    return int(row[0]) if row else None, int(stamp[0]) if stamp else 0


def pending(db, state: State, rules: Rules):
    if state.extra.blocked:
        return True
    try:
        cursor, stamp = _position(db, state.extra.id)
        return stamp <= rules.stamp and (stamp < rules.stamp or cursor != state.extra.tip)
    except sqlite3.Error, ValueError, TypeError:
        return True


# Copied from hermes-agent v0.23.1 gateway/hosted_rooms.py:500-506; changes: positional overlay rows.
def _event(row):
    room, seq, key, kind, actor, epoch, payload, created = row
    return {
        "room_id": room,
        "seq": int(seq),
        "event_id": key,
        "kind": kind,
        "actor": json.loads(actor),
        "authority_epoch": int(epoch) if epoch is not None else None,
        "payload": json.loads(payload),
        "created_at": float(created),
        "idempotent": False,
    }


def _text(values, key):
    return str(values.get(key) or "")


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/hosted_room_policy.py:167-191; changes: none.
def _active(db, event, thread, discussion):
    db.execute(
        "INSERT OR IGNORE INTO hosted_room_policy_events"
        "(room_id,thread_id,discussion_event_id,seq,event_json)"
        " VALUES(?,?,?,?,?)",
        (
            event["room_id"],
            thread,
            discussion,
            event["seq"],
            json.dumps(event, sort_keys=True, separators=(",", ":")),
        ),
    )


def _transcript(db, event, thread, settled=None):
    room, seq, kind = (event[k] for k in ("room_id", "seq", "kind"))
    db.execute(
        """INSERT INTO hosted_room_policy_transcript(room_id,thread_id,seq,kind,settled_seq)
               VALUES(?,?,?,?,?) ON CONFLICT(room_id,thread_id,seq) DO UPDATE SET
               settled_seq=COALESCE(excluded.settled_seq,hosted_room_policy_transcript.settled_seq)""",
        (room, thread, seq, kind, settled),
    )
    if kind in {"message.user", "message.member"}:
        cutoff = db.execute(
            "SELECT seq FROM hosted_room_policy_transcript WHERE room_id=? AND thread_id=?"
            " AND kind IN ('message.user','message.member') ORDER BY seq DESC LIMIT 1 OFFSET 23",
            (room, thread),
        ).fetchone()
        if cutoff:
            db.execute(
                "DELETE FROM hosted_room_policy_transcript WHERE room_id=? AND thread_id=? AND seq<?",
                (room, thread, cutoff[0]),
            )


def _thread(db, event, thread):
    db.execute(
        """INSERT INTO hosted_room_policy_threads
               (room_id,thread_id,discussion_event_id,latest_user_seq,completed)
               VALUES(?,?,?,?,0) ON CONFLICT(room_id,thread_id) DO UPDATE SET
               discussion_event_id=excluded.discussion_event_id,
               latest_user_seq=excluded.latest_user_seq,completed=0""",
        (event["room_id"], thread, event["event_id"], event["seq"]),
    )
    _active(db, event, thread, event["event_id"])


# Copied from hermes-agent v2026.8.31 gateway/hosted_room_policy_checkpoint.py:224-270;
# changes: shared row decoder.
def _backfill(db, room, cursor):
    committed = {}
    for seq, payload in db.execute(
        "SELECT seq,payload_json FROM hosted_room_events"
        " WHERE room_id=? AND seq<=? AND kind='turn.settled' ORDER BY seq",
        (room, cursor),
    ):
        if message := _text(json.loads(payload), "message_event_id"):
            committed[message] = seq
    for row in db.execute(
        f"SELECT {EVENTS} FROM hosted_room_events WHERE room_id=? AND seq<=?"
        " AND kind IN ('message.user','message.member') ORDER BY seq",
        (room, cursor),
    ):
        if row[3] == "message.member" and row[2] not in committed:
            continue
        event = _event(row)
        if thread := _text(event["payload"], "thread_id"):
            _transcript(db, event, thread, committed.get(row[2]))


def _settled(db, room, discussion, message, late):
    if not late:
        rows = db.execute(
            "SELECT event_json FROM hosted_room_policy_events WHERE room_id=? AND discussion_event_id=?",
            (room, discussion),
        ).fetchall()
        return next((e for (raw,) in rows if (e := json.loads(raw)).get("event_id") == message), None)
    row = db.execute(
        f"SELECT {EVENTS} FROM hosted_room_events WHERE room_id=? AND event_id=?", (room, message)
    ).fetchone()
    if row:
        event = _event(row)
        if event["kind"] == "message.member" and _text(event["payload"], "discussion_event_id") == discussion:
            return event
    return None


# Copied from hermes-agent v0.23.1 gateway/hosted_room_policy_checkpoint.py:216-252;
# changes: select older gates.
def _discussion(db, event, payload, rules):
    room, seq, kind = (event[k] for k in ("room_id", "seq", "kind"))
    thread, discussion = _text(payload, "thread_id"), _text(payload, "discussion_event_id")
    active = db.execute(
        "SELECT 1 FROM hosted_room_policy_events WHERE room_id=? AND discussion_event_id=? LIMIT 1",
        (room, discussion),
    ).fetchone()
    if active:
        _active(db, event, thread, discussion)
    if (not active and not rules.late) or kind not in TERMINAL:
        return
    task = _text(payload, "task_id")
    generation = int(payload.get("execution_generation") or 0) if kind == "turn.deferred" else 0
    if task:
        db.execute(
            "INSERT OR IGNORE INTO hosted_room_policy_publications"
            "(room_id,task_id,kind,execution_generation,seq)"
            " VALUES(?,?,?,?,?)",
            (room, task, kind, generation, seq),
        )
    member = _text(payload, "member_id")
    seen = int(payload.get("seen_through_seq") or 0)
    if kind == "turn.settled" and payload.get("message_event_id"):
        committed = _settled(db, room, discussion, payload["message_event_id"], rules.late)
        if committed is not None:
            seen = max(seen, committed["seq"])
            _transcript(db, committed, thread, seq)
    elif rules.receipts:
        _transcript(db, event, thread)
    if member and seen > 0:
        db.execute(
            """INSERT INTO hosted_room_policy_watermarks(room_id,thread_id,member_id,seen_through_seq)
                   VALUES(?,?,?,?) ON CONFLICT(room_id,thread_id,member_id) DO UPDATE SET
                   seen_through_seq=MAX(hosted_room_policy_watermarks.seen_through_seq,excluded.seen_through_seq)""",
            (room, thread, member, seen),
        )


# Copied from hermes-agent v0.23.1 gateway/hosted_room_policy_checkpoint.py:264-295;
# changes: select older gate.
def _continue(db, event, payload, rules):
    room, discussion = event["room_id"], _text(payload, "discussion_event_id")
    row = db.execute(
        f"SELECT {EVENTS} FROM hosted_room_events WHERE room_id=? AND event_id=?", (room, discussion)
    ).fetchone()
    if not row or row[3] != "message.user":
        return
    source = _event(row)
    thread = _text(source["payload"], "thread_id")
    if (
        rules.protect_newer
        and db.execute(
            """SELECT 1 FROM hosted_room_events WHERE room_id=? AND seq>? AND seq<=?
            AND kind='message.user' AND json_extract(payload_json,'$.thread_id')=? LIMIT 1""",
            (room, source["seq"], event["seq"], thread),
        ).fetchone()
    ):
        return
    _thread(db, source, thread)
    for row in db.execute(
        f"""SELECT {EVENTS} FROM hosted_room_events WHERE room_id=? AND seq>? AND seq<=?
            AND kind IN ({",".join("?" for _ in REOPENED)})
            AND json_extract(payload_json,'$.discussion_event_id')=? ORDER BY seq""",
        (room, source["seq"], event["seq"], *REOPENED, discussion),
    ).fetchall():
        _active(db, _event(row), thread, discussion)


def _apply(db, event, rules):
    room, seq, kind = (event[k] for k in ("room_id", "seq", "kind"))
    payload = event["payload"] if isinstance(event["payload"], Mapping) else {}
    thread = _text(payload, "thread_id")
    if kind == "message.user" and thread and event["event_id"]:
        _thread(db, event, thread)
        _transcript(db, event, thread)
    elif (
        kind in TERMINAL
        or kind == "message.member"
        or (rules.assignment and kind == "room.assignment")
        or (rules.routing and kind == "room.routed")
    ):
        _discussion(db, event, payload, rules)
    elif kind == "room.activity":
        discussion = _text(payload, "discussion_event_id")
        db.execute(
            "DELETE FROM hosted_room_policy_events WHERE room_id=? AND discussion_event_id=?",
            (room, discussion),
        )
        query = "DELETE FROM hosted_room_policy_threads WHERE room_id=? AND thread_id=?"
        if rules.protect_newer:
            db.execute(query + " AND discussion_event_id=?", (room, thread, discussion))
        else:
            db.execute(query, (room, thread))
    elif kind == "room.stop_requested":
        db.execute(
            "UPDATE hosted_room_policy_cursors SET stopped_through_seq=MAX(stopped_through_seq,?)"
            " WHERE room_id=?",
            (seq, room),
        )
    elif rules.routing and kind == "room.continued":
        _continue(db, event, payload, rules)


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/hosted_rooms.py:327-367;
# changes: return events only.
def _page(db, room: Room, cursor):
    rows = db.execute(
        f"""WITH candidates AS (SELECT {EVENTS},SUM(LENGTH(CAST(event_id AS BLOB)) +
                    LENGTH(CAST(kind AS BLOB)) + LENGTH(CAST(actor_json AS BLOB)) +
                    LENGTH(CAST(payload_json AS BLOB))) OVER (ORDER BY seq) AS bytes
                FROM hosted_room_events WHERE room_id=? AND seq>? ORDER BY seq LIMIT 500)
                SELECT {EVENTS} FROM candidates WHERE bytes<=? ORDER BY seq""",
        (room.id, cursor, PAGE_BYTES),
    ).fetchall()
    events = list(map(_event, rows))
    if not events:
        raise ValueError("cursor did not advance")

    def fits(n):
        end = events[n - 1]["seq"]
        page = {
            "events": events[:n],
            "cursor": end,
            "latest_seq": room.tip,
            "has_more": end < room.tip,
            "authority": {"gateway_id": room.gateway, "epoch": room.epoch},
        }
        return len(json.dumps(page, ensure_ascii=False, separators=(",", ":")).encode()) <= PAGE_BYTES

    low, high = 1, len(events)
    if not fits(high):
        while low < high:
            middle = (low + high + 1) // 2
            if fits(middle):
                low = middle
            else:
                high = middle - 1
        if not fits(low):
            raise ValueError("first event exceeds the page budget")
    return events[:high]


def _prepare(db, room, cursor, stamp, rules):
    with transaction(db):
        db.execute(
            "INSERT OR IGNORE INTO hosted_room_policy_cursors"
            "(room_id,through_seq,stopped_through_seq,updated_at)"
            " VALUES(?,0,0,0)",
            (room,),
        )
        if stamp < rules.stamp:
            if rules.stamp == 1:
                _backfill(db, room, cursor)
            else:
                for name in ("events", "threads", "watermarks", "transcript"):
                    db.execute(f"DELETE FROM {PREFIX}{name} WHERE room_id=?", (room,))
                db.execute(
                    "UPDATE hosted_room_policy_cursors SET through_seq=0,stopped_through_seq=0"
                    " WHERE room_id=?",
                    (room,),
                )
                cursor = 0
            db.execute(
                "INSERT INTO hosted_room_policy_transcript_state(room_id,schema_version) VALUES(?,?)"
                " ON CONFLICT(room_id) DO UPDATE SET schema_version=excluded.schema_version",
                (room, rules.stamp),
            )
    return cursor


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/hosted_room_policy.py:431-472;
# changes: offline pages.
def replay(db, state: State, rules: Rules):
    room = state.extra
    if room.blocked:
        state.stop("G11", "Room policy replay needs a completed forward import.")
    try:
        cursor, stamp = _position(db, room.id)
        if stamp > rules.stamp or (stamp == rules.stamp and cursor == room.tip):
            return
        cursor = _prepare(db, room.id, cursor or 0, stamp, rules)
        if cursor < 0 or cursor > room.tip:
            raise ValueError("cursor outside durable log")
        while cursor < room.tip:
            page = _page(db, room, cursor)
            with transaction(db):
                for event in page:
                    _apply(db, event, rules)
                cursor = page[-1]["seq"]
                cur = db.execute(
                    "UPDATE hosted_room_policy_cursors SET through_seq=?,updated_at=? WHERE room_id=?",
                    (cursor, float(page[-1]["created_at"] or 0), room.id),
                )
                if cur.rowcount != 1:
                    raise ValueError("room policy cursor disappeared during replay")
    except sqlite3.Error, ValueError, TypeError, AttributeError, OverflowError:
        state.stop("G15", "Room policy replay could not advance through the durable log.")
