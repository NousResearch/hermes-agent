"""The hosted-room work-record capture: bounded room-scoped evidence of driver tasks and remote-run receipts, recorded
inside the transaction that changed them, never executable driver state or authority.

The record rules are ``session_rules.hosted_rooms``'. The tables are main's (same names, columns, keys and cascades):
in ``state.db`` STRICT, created by the holder's open hook beside the hosted-room tables; in ``shared-state.db`` plain,
created by the first capture that finds them missing, inside its savepoint of the caller's transaction. Main's
immutability, replace and authority-transition triggers come with them; each reads at most its own row's key.
The byte and row budget is checked by the capture before it writes (main also repeats it in triggers that sum every
work-record row, which this provider leaves out: no trigger program here scans a table).

``capture_transition_locked`` swallows every work-record failure under its savepoint; ``AuthorityHistoryError`` from the
lineage read and ``HostedRoomError`` from the roster check escape and roll the caller's transaction back.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any, Optional

from persistence.gateway.hosted_rooms import AuthorityHistoryError, DriverStateError, RoomProbeUnavailableError
from session_rules.hosted_rooms import (
    INVALID_TABLE, LIMITATIONS, MAX_AUTHORITY_SPANS, MAX_BYTES, MAX_RECEIPTS, MAX_STORE_BYTES, MAX_STORE_ROWS,
    MAX_TASKS, SOURCE_TABLE, _RECEIPT_FIELDS, _TASK_FIELDS, AuthoritySpan, InvalidStoredWorkRecord,
    WorkRecordCapacityError, WorkRecordError, WorkRecordPrefixError, _gateway, _validate_roster, at_sequence, digest,
    encode, retained_fields, roster_digest, scope, validate, validate_history, validate_provenance, validate_stored,
)
from session_rules.hosted_tasks import normalize_task_payload

from .. import sql_registry
from .._holder import StoreHolder, register_open_hook
from ._hosted_common import SELECT_EVENT_AT
from ._hosted_schema import HOSTED_PATIENCE_S, ensure_profile
from ._hosted_store import HostedConnection, HostedRow, probe

__all__ = ["TRANSFER_KINDS", "capture_locked", "capture_transition_locked", "read_history_locked"]

# Main's logger name for work-record warnings.
logger = logging.getLogger("gateway.hosted_room_work_records")


def _q(name: str, cls: str, sql: str, **bound: str) -> str:
    return sql_registry.declare(f"hosted.work.{name}", cls, sql, **bound)


# ------------------------------------------------------------------ storage

_KEY = "room_id, producer_gateway_id, producer_epoch"
_DISPOSITIONS = "('current','superseded_authority','historical','invalid')"
_TABLES: tuple[tuple[str, str], ...] = (
    # Orphans are opaque evidence, not snapshots: every original column kept, every mutation refused.
    (INVALID_TABLE, """evidence_id INTEGER PRIMARY KEY, source_table TEXT NOT NULL,
        room_id TEXT NOT NULL, revision INTEGER NOT NULL, digest TEXT NOT NULL, record_json TEXT NOT NULL,
        target_install_id TEXT, route_generation TEXT, status TEXT,
        disposition TEXT NOT NULL CHECK(disposition='invalid')"""),
    (SOURCE_TABLE, f"""room_id TEXT NOT NULL, revision INTEGER NOT NULL, digest TEXT NOT NULL, record_json TEXT NOT NULL,
        producer_gateway_id TEXT NOT NULL, producer_epoch INTEGER NOT NULL,
        disposition TEXT NOT NULL CHECK(disposition IN {_DISPOSITIONS}),
        PRIMARY KEY({_KEY}), FOREIGN KEY(room_id) REFERENCES hosted_rooms(room_id) ON DELETE CASCADE"""),
)


def _triggers() -> tuple[tuple[str, str], ...]:
    """Main's guards bar the budget pair: (name, ``CREATE TRIGGER IF NOT EXISTS`` statement)."""
    out: list[tuple[str, str]] = []
    for table in (SOURCE_TABLE,):
        out += [
            (f"trg_{table}_immutable_v2", f"""CREATE TRIGGER IF NOT EXISTS trg_{table}_immutable_v2
            BEFORE UPDATE ON {table} WHEN
                NEW.room_id!=OLD.room_id OR NEW.producer_gateway_id!=OLD.producer_gateway_id
                OR NEW.producer_epoch!=OLD.producer_epoch
                OR (OLD.disposition!='current' AND (NEW.record_json!=OLD.record_json OR NEW.revision!=OLD.revision
                    OR NEW.digest!=OLD.digest OR NEW.disposition!=OLD.disposition))
            BEGIN SELECT RAISE(ABORT, 'historical work record is immutable'); END"""),
            (f"trg_{table}_delete_v2", f"""CREATE TRIGGER IF NOT EXISTS trg_{table}_delete_v2 BEFORE DELETE ON {table}
            WHEN OLD.disposition!='current' AND EXISTS (SELECT 1 FROM hosted_rooms
                WHERE room_id=OLD.room_id AND disbanded_at IS NULL)
            BEGIN SELECT RAISE(ABORT, 'historical work record is immutable'); END"""),
            # INSERT OR REPLACE deletes internally: refuse it before the conflict can remove an immutable snapshot.
            (f"trg_{table}_replace_v2", f"""CREATE TRIGGER IF NOT EXISTS trg_{table}_replace_v2
            BEFORE INSERT ON {table} WHEN EXISTS (SELECT 1 FROM {table} p WHERE p.room_id=NEW.room_id
                AND p.producer_gateway_id=NEW.producer_gateway_id AND p.producer_epoch=NEW.producer_epoch
                AND p.disposition!='current')
            BEGIN SELECT RAISE(ABORT, 'historical work record is immutable'); END"""),
        ]
    for operation in ("INSERT", "UPDATE", "DELETE"):
        out.append((f"trg_work_invalid_{operation.lower()}", f"""CREATE TRIGGER IF NOT EXISTS
            trg_work_invalid_{operation.lower()} BEFORE {operation} ON {INVALID_TABLE}
            BEGIN SELECT RAISE(ABORT, 'invalid work evidence is immutable'); END"""))
    # A raw authority update by an older owner also freezes old evidence. Created last: its presence says all are.
    out.append(("trg_work_authority_transition_v3", f"""CREATE TRIGGER IF NOT EXISTS trg_work_authority_transition_v3
        AFTER UPDATE OF authority_gateway_id,authority_epoch ON hosted_rooms BEGIN
        UPDATE {SOURCE_TABLE} SET disposition='historical' WHERE room_id=NEW.room_id AND disposition='current'
            AND (producer_gateway_id!=NEW.authority_gateway_id OR producer_epoch!=NEW.authority_epoch);
        END"""))
    return tuple(out)


_TRIGGERS = _triggers()
# Main's ``_v3`` authority trigger replaced ``_v2`` (b5a7f00a3da); a shared file an older build wrote may hold ``_v2``.
_TRIGGER_DDL = (_q("ddl.drop_authority_transition_v2", "admin",
                   "DROP TRIGGER IF EXISTS trg_work_authority_transition_v2"),
                *(_q(f"ddl.{name}", "admin", sql) for name, sql in _TRIGGERS))
#: The work-record DDL of each file, keyed by ``strict``: STRICT tables in ``state.db``, main's plain ones in the shared
#: file; the same triggers in both.
_DDL: dict[bool, tuple[str, ...]] = {
    True: tuple(_q(f"ddl.{name}", "admin", f"CREATE TABLE IF NOT EXISTS {name} ({body}) STRICT")
                for name, body in _TABLES) + _TRIGGER_DDL,
    False: tuple(_q(f"shared_ddl.{name}", "admin", f"CREATE TABLE IF NOT EXISTS {name} ({body})")
                 for name, body in _TABLES) + _TRIGGER_DDL,
}
_PRESENT = _q("present", "admin", f"SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='{_TRIGGERS[-1][0]}'",
              reason="the schema table: one row per declared table, index and trigger",
              expect="SCAN sqlite_master")


def ensure_tables(conn: Any, *, strict: bool) -> None:
    """Inside the caller's transaction: create the work-record tables and their triggers unless they exist."""
    if conn.execute(_PRESENT).fetchone() is None:
        for statement in _DDL[strict]:
            conn.execute(statement)


def _on_open(holder: StoreHolder) -> None:
    """Create the tables of a ``state.db`` that lacks them. The check is the hosted-room probe (a short-wait read-only
    connection), so opening a store that has them costs the holder nothing; a capture creates them in any case."""
    try:
        present = probe(holder.db_path, SOURCE_TABLE, _PRESENT, (), "hosted work records are unavailable")
    except RoomProbeUnavailableError:
        present = False
    if not present:
        ensure_profile(holder)
        holder.write(lambda conn: ensure_tables(conn, strict=True), patience_s=HOSTED_PATIENCE_S)


register_open_hook(_on_open)


# ------------------------------------------------------------------ statements

def _row_size_sql(table: str) -> str:
    # The longest bounded disposition is reserved up front so freezing or cleanup still runs at capacity; every
    # variable column is charged as bytes.
    return "20+" + "+".join(f"COALESCE(length(CAST({k} AS BLOB)),0)" for k in retained_fields(table))


_BUDGET_TABLES = (SOURCE_TABLE, INVALID_TABLE)
_USAGE = _q("budget.usage", "hot read", "SELECT " + " + ".join(
    f"(SELECT COALESCE(SUM({_row_size_sql(t)}),0) FROM {t})" for t in _BUDGET_TABLES) + ", " + " + ".join(
    f"(SELECT COUNT(*) FROM {t})" for t in _BUDGET_TABLES),
    reason=f"every work-record row of the file: at most MAX_STORE_ROWS ({MAX_STORE_ROWS}) by this budget",
    expect=f"SCAN {SOURCE_TABLE}")
_OLD_SIZE = _q("budget.old_size", "hot read",
               f"SELECT {_row_size_sql(SOURCE_TABLE)} FROM {SOURCE_TABLE} WHERE {' AND '.join(k + '=?' for k in _KEY.split(', '))}")
_SOURCE_COLUMNS = ("room_id", "producer_gateway_id", "producer_epoch", "revision", "digest", "record_json", "disposition")
_SAVE = _q("save", "hot write", f"""INSERT INTO {SOURCE_TABLE} ({', '.join(_SOURCE_COLUMNS)}) VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT({_KEY}) DO UPDATE SET revision=excluded.revision, digest=excluded.digest,
    record_json=excluded.record_json, disposition=excluded.disposition""")
_PREVIOUS = _q("previous", "hot read",
               f"SELECT * FROM {SOURCE_TABLE} WHERE room_id=? AND producer_gateway_id=? AND producer_epoch=?")
# Every examined value, not merely a key that may since have been replaced; IS keeps NULL and BLOB distinctions.
_INVALIDATE_COLUMNS = ("room_id", "revision", "digest", "record_json", "producer_gateway_id", "producer_epoch",
                       "disposition")
_INVALIDATE = _q("invalidate", "hot write", f"UPDATE {SOURCE_TABLE} SET disposition='invalid' WHERE "
                 + " AND ".join(f'"{column}" IS ?' for column in _INVALIDATE_COLUMNS))
_OWNER = _q("owner", "hot read",
            "SELECT authority_gateway_id FROM hosted_rooms WHERE room_id=? AND disbanded_at IS NULL")
_ROOM = _q("room", "hot read", """SELECT authority_gateway_id, authority_epoch, members_json, next_seq, disbanded_at
    FROM hosted_rooms WHERE room_id=?""")

#: Committed authority transfers, each the first event of its span. ``authority.claimed`` is the new owner's record;
#: ``authority.lost`` is the record the outgoing owner commits when it is fenced to a proven newer epoch. Both carry the
#: same previous/next/epoch payload and are checked alike.
TRANSFER_KINDS = ("authority.claimed", "authority.lost")
_HISTORY = _q("history", "hot read", f"""SELECT seq, authority_epoch, actor_json, payload_json
    FROM hosted_room_events INDEXED BY idx_hosted_room_events_kind
    WHERE room_id=? AND kind IN {TRANSFER_KINDS} ORDER BY seq LIMIT ? + 0""",
              reason="the room's authority transfers only (one per claim or fence), not its whole log; the sort "
                     "merges the two kinds' runs",
              expect="idx_hosted_room_events_kind")
_PREFIX = _q("prefix", "hot read", """SELECT seq, authority_epoch, actor_json, kind FROM hosted_room_events
    WHERE room_id=? AND seq<=? ORDER BY seq""")
_STOP = _q("stop", "hot read", """SELECT seq, payload_json FROM hosted_room_events
    WHERE room_id=? AND kind='room.stop_requested' ORDER BY seq DESC LIMIT 1""")
# Published terminal tasks already travel in canonical history: outstanding tasks and unpublished results only.
_UNPUBLISHED = """NOT EXISTS (SELECT 1 FROM hosted_room_policy_publications AS p
    WHERE p.room_id=t.room_id AND p.task_id=t.task_id AND p.kind IN ('turn.settled','turn.failed','turn.cancelled'))"""
_TASKS = _q("tasks", "hot read", f"""SELECT task_id, thread_id, turn_id, source_event_seq, payload_json, payload_digest,
    status, execution_generation, cancel_generation, settlement_id, cancel_id
    FROM hosted_room_driver_tasks AS t WHERE room_id=?
    AND (status NOT IN ('settled','failed','cancelled') OR {_UNPUBLISHED}) ORDER BY task_id LIMIT ? + 0""")
_RECEIPTS = _q("receipts", "hot read", f"""SELECT {', '.join(sorted(_RECEIPT_FIELDS))} FROM hosted_room_remote_runs AS t
    WHERE room_id=? AND {_UNPUBLISHED} ORDER BY task_id, execution_generation, member_id LIMIT ? + 0""",
               reason="one room's receipts, read up to MAX_RECEIPTS + 1; the sort holds that page",
               expect="SEARCH t USING INDEX")


# ------------------------------------------------------------------ authority history and lineage

def read_history_locked(conn: HostedConnection, room_id: str, *, gateway_id: str,
                        epoch: int) -> Optional[list[dict[str, Any]]]:
    """The committed authority transfers of the room, read inside the caller's transaction; None for a room still at
    epoch 1 or adopted from ``legacy`` (never retroactively certified)."""
    rows = conn.execute(_HISTORY, (room_id, MAX_AUTHORITY_SPANS)).fetchall()
    if len(rows) >= MAX_AUTHORITY_SPANS:
        raise AuthorityHistoryError("authority history exceeds its bound")
    if not rows:
        if epoch == 1:
            return None
        raise AuthorityHistoryError("current authority has no committed lineage")
    first = json.loads(rows[0]["payload_json"])
    if isinstance(first, dict) and first.get("previous_gateway_id") == "legacy":
        return None
    if not isinstance(first, dict) or "previous_gateway_id" not in first:
        raise AuthorityHistoryError("authority history has no previous owner")
    history = [AuthoritySpan(_gateway(first["previous_gateway_id"]), 1, 0)]
    for row in rows:
        actor, payload = json.loads(row["actor_json"]), json.loads(row["payload_json"])
        if actor != {"kind": "system", "id": "authority-control"} or not isinstance(payload, dict):
            raise AuthorityHistoryError("authority claim provenance is invalid")
        expected = history[-1].epoch + 1
        if (payload.get("previous_gateway_id") != history[-1].gateway_id
                or type(payload.get("authority_epoch")) is not int or payload["authority_epoch"] != expected
                or row["authority_epoch"] != expected):
            raise AuthorityHistoryError("authority claim does not extend its predecessor")
        history.append(AuthoritySpan(_gateway(payload.get("authority_gateway_id")), expected, int(row["seq"])))
    result = [span.as_mapping() for span in history]
    validate_history(result, gateway_id=gateway_id, epoch=epoch)
    return result


def _source_prefix_locked(conn: HostedConnection, room_id: str, authority: dict[str, Any],
                          seq: int) -> tuple[Any, str]:
    """Verify the room log up to ``seq`` against the authority history; the spans and the history digest."""
    history = read_history_locked(conn, room_id, gateway_id=authority["gateway_id"], epoch=authority["epoch"])
    if history is None:
        raise WorkRecordPrefixError("successor work evidence has no verified lineage")
    spans = validate_history(history, gateway_id=authority["gateway_id"], epoch=authority["epoch"])
    count = 0
    for event in conn.execute(_PREFIX, (room_id, seq)):
        count += 1
        span = at_sequence(spans, count)
        actor = json.loads(event["actor_json"])
        boundary = span.epoch > 1 and count == span.from_seq
        if (event["seq"] != count or event["authority_epoch"] != span.epoch
                or (actor.get("kind") == "gateway" and actor.get("id") != span.gateway_id)
                or (event["kind"] in TRANSFER_KINDS) != boundary):
            raise WorkRecordPrefixError("work record history prefix is not verified")
    if count != seq:
        raise WorkRecordPrefixError("work record history prefix is unavailable")
    return spans, digest(history)


def _history_anchor(conn: HostedConnection, room_id: str, seq: int) -> str:
    """The digest of the room event at ``seq``, or of an empty history when ``seq`` is 0."""
    if seq == 0:
        return digest([])
    row = conn.execute(SELECT_EVENT_AT, (room_id, seq)).fetchone()
    if row is None:
        raise WorkRecordPrefixError("work record history prefix is unavailable")
    return digest([row["seq"], row["event_id"], row["kind"], json.loads(row["actor_json"]),
                   row["authority_epoch"], json.loads(row["payload_json"]), float(row["created_at"])])


# ------------------------------------------------------------------ capture

def _row_size(values: dict[str, Any], table: str) -> int:
    """:func:`_row_size_sql` of one proposed row: text as UTF-8 bytes, integers as their decimal text."""
    return 20 + sum(len(str(values[k]).encode("utf-8")) for k in retained_fields(table) if values.get(k) is not None)


def _budget(conn: HostedConnection, proposed: dict[str, Any]) -> None:
    """Refuse a write that would push the work-record tables past their byte or row budget."""
    total, count = conn.execute(_USAGE).fetchone()
    old = conn.execute(_OLD_SIZE, (proposed["room_id"], proposed["producer_gateway_id"],
                                   proposed["producer_epoch"])).fetchone()
    size = _row_size(proposed, SOURCE_TABLE)
    if total - (old[0] if old else 0) + size > MAX_STORE_BYTES or count - bool(old) + 1 > MAX_STORE_ROWS:
        raise WorkRecordCapacityError("work record storage is full")


def _save_locked(conn: HostedConnection, record: dict[str, Any]) -> None:
    """Upsert the current record of its scope after the budget check."""
    values = dict(zip(_SOURCE_COLUMNS, (*scope(record), record["revision"], record["digest"], encode(record),
                                        "current")))
    _budget(conn, values)
    conn.execute(_SAVE, tuple(values.values()))


def _validate_stored_locked(conn: HostedConnection, row: HostedRow) -> dict[str, Any]:
    """Validate the stored row; an invalid current row is marked ``invalid`` (matching every examined value, under
    its own savepoint of the caller's transaction) and the error propagates. Historical rows are never rewritten."""
    try:
        return validate_stored(row)
    except InvalidStoredWorkRecord:
        if row["disposition"] == "current":
            conn.execute("SAVEPOINT work_record_invalidate")
            try:
                conn.execute(_INVALIDATE, tuple(row[column] for column in _INVALIDATE_COLUMNS))
            except BaseException:
                conn.execute("ROLLBACK TO work_record_invalidate")
                conn.execute("RELEASE work_record_invalidate")
                raise
            conn.execute("RELEASE work_record_invalidate")
        raise


def _capture_tasks(conn: HostedConnection, room_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]],
                                                                      Optional[str]]:
    """The room's outstanding tasks and unpublished receipts within their bounds, or empty lists and why not."""
    rows = conn.execute(_TASKS, (room_id, MAX_TASKS + 1)).fetchall()
    receipts = [dict(row) for row in conn.execute(_RECEIPTS, (room_id, MAX_RECEIPTS + 1))]
    if len(rows) > MAX_TASKS or len(receipts) > MAX_RECEIPTS:
        return [], [], "bounds_exceeded"
    tasks = []
    for row in rows:
        try:
            payload, encoded, payload_digest = normalize_task_payload(json.loads(row["payload_json"]))
        except (ValueError, DriverStateError):
            return [], [], "unsupported_task"
        if (payload_digest != row["payload_digest"] or encoded != row["payload_json"]
                or payload["source_event_seq"] != row["source_event_seq"]):
            return [], [], "unsupported_task"
        tasks.append({**{key: row[key] for key in _TASK_FIELDS - {"payload_sha256", "phase", "member_id", "profile"}},
                      "payload_sha256": payload_digest, "phase": row["status"], "profile": payload["target_profile"],
                      "member_id": payload.get("target_member_id", payload["target_profile"])})
    return tasks, receipts, None


def capture_locked(conn: HostedConnection, *, room_id: str, local_gateway_id: str,
                   through_seq: Optional[int] = None) -> dict[str, Any]:
    """Commit a new revision of the room's work record only when its consistent source view changed."""
    ensure_tables(conn, strict=conn.placement == "profile")
    room = conn.execute(_ROOM, (room_id,)).fetchone()
    if room is None or room["authority_gateway_id"] != local_gateway_id or room["disbanded_at"] is not None:
        raise WorkRecordError("work record source is unavailable")
    seq = room["next_seq"] - 1
    if through_seq is not None and seq > through_seq:
        raise WorkRecordPrefixError("history delivery must precede work records")
    tasks, receipts, reason = _capture_tasks(conn, room_id)
    stop = conn.execute(_STOP, (room_id,)).fetchone()
    # This runtime has no durable peer revocation completion proof, so a stop is never closing.
    content: dict[str, Any] = {
        "version": 1 if room["authority_epoch"] == 1 else 2, "room_id": room_id, "home_install_id": local_gateway_id,
        "authority": {"gateway_id": local_gateway_id, "epoch": room["authority_epoch"]},
        "roster_sha256": roster_digest(json.loads(room["members_json"])),
        "history": {"seq": seq, "event_sha256": _history_anchor(conn, room_id, seq)},
        "availability": "unavailable" if reason else "available", "reason": reason,
        "tasks": tasks, "receipts": receipts, "limitations": LIMITATIONS,
        "stop": {"closing": False, "revocation_complete": False, "seq": stop["seq"] if stop else 0,
                 "cancel_id": json.loads(stop["payload_json"]).get("cancel_id") if stop else None},
    }
    spans = None
    if content["version"] == 2:
        spans, content["lineage_sha256"] = _source_prefix_locked(conn, room_id, content["authority"], seq)
        content["incompleteness"] = ["prior_authority_work_unknown"]
    previous = conn.execute(_PREVIOUS, scope(content)).fetchone()
    previous_record = _validate_stored_locked(conn, previous) if previous is not None else None
    revision = previous_record["revision"] + 1 if previous_record else 1
    record = {**content, "revision": revision, "digest": digest(content)}
    if len(encode(record).encode("utf-8")) > MAX_BYTES:
        content.update(tasks=[], receipts=[], availability="unavailable", reason="bounds_exceeded")
        record = {**content, "revision": revision, "digest": digest(content)}
    try:
        validate(record)
        _validate_roster(record, json.loads(room["members_json"]))
        if spans is not None:
            validate_provenance(record, spans)
    except WorkRecordError:
        if reason is not None:
            raise
        content.update(tasks=[], receipts=[], availability="unavailable", reason="unsupported_task")
        record = validate({**content, "revision": revision, "digest": digest(content)})
    if previous_record is not None and previous_record["digest"] == record["digest"]:
        return previous_record
    _save_locked(conn, record)
    return record


def capture_transition_locked(conn: HostedConnection, room_id: str) -> None:
    """Observe committed driver facts inside the caller's transaction, without making evidence an execution gate: a
    rejected evidence write rolls back only its savepoint; malformed retained bytes are classified in place."""
    owner = conn.execute(_OWNER, (room_id,)).fetchone()
    if owner is None:
        return
    conn.execute("SAVEPOINT work_transition_capture")
    try:
        capture_locked(conn, room_id=room_id, local_gateway_id=owner[0])
    except InvalidStoredWorkRecord:
        logger.warning("Hosted work evidence invalid for room %s", room_id)
    except (WorkRecordError, sqlite3.Error):
        conn.execute("ROLLBACK TO work_transition_capture")
        logger.warning("Hosted work evidence unavailable for room %s", room_id, exc_info=True)
    finally:
        conn.execute("RELEASE work_transition_capture")
