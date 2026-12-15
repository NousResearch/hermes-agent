"""SQLite hooks for host assignments and follow-ups owed by exact member attempts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from persistence import JsonValue
from persistence.gateway.hosted_rooms import DriverStateError, HostedTaskIdentity, InvalidTaskTransitionError, StaleTaskError
from session_rules.room_parallel_attempts import check_parallel_start
from session_rules.hosted_tasks import followup_receipt

from ._hosted_store import SchemaStep


def _schema_ready(conn: sqlite3.Connection, _path: Path) -> bool:
    return conn.execute("""SELECT count(*) FROM sqlite_master WHERE name IN
        ('hosted_room_followups', 'idx_hosted_room_child_activity', 'idx_hosted_room_report_origin',
         'hosted_room_followup_settled')"""
        ).fetchone()[0] == 4


def _initialize(conn: sqlite3.Connection, _path: Path) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS hosted_room_followups (
        room_id TEXT NOT NULL, task_id TEXT NOT NULL, execution_generation INTEGER NOT NULL, authority_epoch INTEGER NOT NULL,
        PRIMARY KEY(room_id, task_id),
        FOREIGN KEY(room_id, task_id) REFERENCES hosted_room_driver_tasks(room_id, task_id) ON DELETE CASCADE)""")
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_hosted_room_child_activity ON hosted_room_driver_tasks
        (room_id, json_extract(payload_json,'$.target_member_id'), started_at DESC, task_id)
        WHERE execution_generation>0 AND started_at IS NOT NULL AND (status='running' OR json_type(result_json,'$.room_followup')='object'
        OR json_type(payload_json,'$.room_followup')='object')""")
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_hosted_room_report_origin ON hosted_room_driver_tasks
        (room_id, json_extract(payload_json,'$.room_followup.task_id'))
        WHERE json_type(payload_json,'$.room_followup')='object'""")

    # All normal, stopping and recovered settlements update settlement_id. Identical replays
    # do not update the row, so they cannot re-enroll an already consumed obligation.
    conn.execute("""CREATE TRIGGER IF NOT EXISTS hosted_room_followup_settled
        AFTER UPDATE OF settlement_id ON hosted_room_driver_tasks
        WHEN OLD.settlement_id IS NULL AND NEW.settlement_id IS NOT NULL AND NEW.status='settled'
            AND json_type(NEW.result_json, '$.room_followup')='object'
        BEGIN
            INSERT INTO hosted_room_followups SELECT room_id, NEW.task_id, NEW.execution_generation, authority_epoch
                FROM hosted_rooms WHERE room_id=NEW.room_id;
        END""")


FOLLOWUPS_STEP: SchemaStep = (_schema_ready, _initialize)


def settlement_result(status: str, result: JsonValue) -> JsonValue:
    """A malformed optional descriptor never blocks committing the terminal reply."""
    if status == "settled" and isinstance(result, dict) and "room_followup" in result:
        if followup_receipt(result["room_followup"]) is None:
            return {key: value for key, value in result.items() if key != "room_followup"}
    return result


def _fenced(conn: sqlite3.Connection, row: sqlite3.Row, room: sqlite3.Row, member_id: str) -> bool:
    if (row["followup_epoch"], row["run_gateway_id"]) != (room["authority_epoch"], room["authority_gateway_id"]):
        return True
    return conn.execute("""SELECT 1 FROM hosted_room_events WHERE room_id=? AND seq>? AND
        (kind='room.stop_requested' OR (kind='room.members_changed' AND NOT EXISTS (
            SELECT 1 FROM json_each(payload_json,'$.members') WHERE json_extract(value,'$.member_id')=?)))
        LIMIT 1""", (row["room_id"], row["source_event_seq"], member_id)).fetchone() is not None


def consume(
    conn: sqlite3.Connection, room: sqlite3.Row, identity: HostedTaskIdentity, payload: dict[str, Any],
    cursor: int | None,
) -> None:
    origin = payload["room_followup"]
    member_id = payload.get("target_member_id")
    if not isinstance(member_id, str) or not member_id:
        raise StaleTaskError("room follow-up requires a target member")
    parent = conn.execute("""SELECT t.*, f.authority_epoch AS followup_epoch FROM hosted_room_followups f
        JOIN hosted_room_driver_tasks t USING(room_id, task_id)
        WHERE t.room_id=? AND t.task_id=? AND t.thread_id=? AND t.turn_id=? AND t.status='settled'
            AND t.execution_generation=? AND t.execution_generation=f.execution_generation""",
        (identity.room_id, origin["task_id"], origin["thread_id"], origin["turn_id"],
         origin["execution_generation"])).fetchone()
    if (not parent or parent["thread_id"] != identity.thread_id
            or parent["source_event_seq"] != payload["source_event_seq"]
            or json.loads(parent["payload_json"]).get("target_member_id") != member_id
            or json.loads(parent["result_json"])["room_followup"]["delegation_ids"] != origin["delegation_ids"]):
        raise StaleTaskError("follow-up differs from the recorded room workload")
    if cursor != room["next_seq"] - 1 or _fenced(conn, parent, room, member_id) or conn.execute("""
            SELECT 1 FROM hosted_room_driver_tasks WHERE room_id=? AND status IN ('queued','running','stopping') LIMIT 1
            """, (identity.room_id,)).fetchone():
        raise StaleTaskError("room changed before follow-up admission")
    conn.execute("DELETE FROM hosted_room_followups WHERE room_id=? AND task_id=? AND execution_generation=?",
                 (identity.room_id, origin["task_id"], origin["execution_generation"]))


def start_is_parallel(conn: sqlite3.Connection, identity: HostedTaskIdentity, row: sqlite3.Row, order_by: str) -> bool:
    """Stop fences both staged host work and reports. New chat supersedes only staged host work."""
    payload = json.loads(row["payload_json"])
    followup = payload.get("room_followup")
    if (payload.get("host_assignment") or followup) and conn.execute("""
            SELECT 1 FROM hosted_room_events WHERE room_id=? AND seq>? AND (
                kind='room.stop_requested' OR
                (? AND kind='message.user' AND json_extract(payload_json,'$.thread_id')=?)) LIMIT 1""",
            (identity.room_id, row["source_event_seq"], not followup, identity.thread_id)).fetchone():
        raise InvalidTaskTransitionError("hosted room task was stopped or superseded")
    members = payload.get("parallel_members")
    if not members:
        return False
    rows = conn.execute(f"""SELECT thread_id, source_event_seq, json_extract(payload_json,'$.parallel_members'),
        json_extract(payload_json,'$.target_member_id'), status, json_extract(payload_json,'$.host_assignment.seq')
        FROM hosted_room_driver_tasks WHERE room_id=? AND status IN ('queued','running','indeterminate','stopping')
        {order_by}""", (identity.room_id,))
    ordered = [(thread, (source, assignment), json.loads(group) if group else None, target, status)
               for thread, source, group, target, status, assignment in rows]
    check_parallel_start((identity.thread_id, (row["source_event_seq"], payload["host_assignment"]["seq"]),
                          members, payload["target_member_id"], "queued"), ordered)
    return True


def _depth(conn: sqlite3.Connection, row: sqlite3.Row) -> int:
    """Count every ancestor, including turns that passed without a public message."""
    return conn.execute("""WITH RECURSIVE chain(payload_json) AS (
        VALUES (?)
        UNION ALL
        SELECT parent.payload_json FROM chain
        JOIN hosted_room_driver_tasks parent ON parent.room_id=?
            AND parent.task_id=json_extract(chain.payload_json,'$.room_followup.task_id')
            AND parent.execution_generation=json_extract(chain.payload_json,'$.room_followup.execution_generation')
        ) SELECT count(*) FROM chain""", (row["payload_json"], row["room_id"])).fetchone()[0]


def pending(conn: sqlite3.Connection, room_id: str) -> tuple[dict[str, Any], ...]:
    from .hosted_room_driver import _task_from_row
    from .hosted_rooms import _event_from_row

    room = conn.execute("SELECT next_seq, authority_epoch, authority_gateway_id FROM hosted_rooms WHERE room_id=?",
                        (room_id,)).fetchone()
    outstanding = []
    for row in conn.execute("""
        SELECT t.*, f.authority_epoch AS followup_epoch FROM hosted_room_followups f
        JOIN hosted_room_driver_tasks t USING(room_id, task_id)
        WHERE f.room_id=? AND t.execution_generation=f.execution_generation
        ORDER BY t.source_event_seq, t.created_at, t.task_id""", (room_id,)):
        task = _task_from_row(row)
        source = conn.execute("SELECT * FROM hosted_room_events WHERE room_id=? AND seq=?",
                              (room_id, row["source_event_seq"])).fetchone()
        if source is None or source["kind"] != "message.user":
            raise DriverStateError("follow-up lost its originating room message")
        # Keep the run reference on its original event. A nudge may own the thread's
        # current foreground work and Continue budget while the child is pending.
        current = conn.execute("""SELECT * FROM hosted_room_events
            WHERE room_id=? AND seq>? AND kind='message.user' AND json_extract(payload_json,'$.thread_id')=?
            ORDER BY seq DESC LIMIT 1""", (room_id, source["seq"], row["thread_id"])).fetchone() or source
        policy = conn.execute("""SELECT
            COUNT(*) FILTER (WHERE kind='message.member') AS messages,
            COUNT(*) FILTER (WHERE kind='room.continued') AS continues
            FROM hosted_room_events WHERE room_id=? AND seq>? AND json_extract(payload_json,'$.discussion_event_id')=?""",
            (room_id, current["seq"], current["event_id"])).fetchone()
        latest = conn.execute("""SELECT json_extract(payload_json,'$.status') FROM hosted_room_events
            WHERE room_id=? AND seq>? AND kind IN ('room.activity', 'room.continued')
            AND json_extract(payload_json,'$.discussion_event_id')=? ORDER BY seq DESC LIMIT 1""",
            (room_id, current["seq"], current["event_id"])).fetchone()
        outstanding.append({"task": task, "source": _event_from_row(source), "discussion": _event_from_row(current),
                            "stopped": _fenced(conn, row, room, task["payload"]["target_member_id"]),
                            "chain_depth": _depth(conn, row), "messages": policy["messages"],
                            "continues": policy["continues"], "discussion_status": latest[0] if latest else None,
                            "cursor": room["next_seq"] - 1})
    return tuple(outstanding)


def activity_attempts(conn: sqlite3.Connection, room_id: str, member_id: str) -> tuple[dict[str, Any], ...]:
    from .hosted_room_driver import _task_from_row

    # A long-running child may outlive several later turns. Include outstanding obligations
    # first, then recent attempts (a running parent may not have produced its receipt yet).
    outstanding = conn.execute("""SELECT t.* FROM hosted_room_followups f JOIN hosted_room_driver_tasks t
        USING(room_id,task_id) WHERE f.room_id=? AND json_extract(t.payload_json,'$.target_member_id')=?
        AND t.execution_generation=f.execution_generation ORDER BY t.started_at DESC, t.task_id LIMIT 3""",
        (room_id, member_id))
    attempts = {r["task_id"]: _task_from_row(r) for r in outstanding}
    recent = conn.execute(
        """SELECT * FROM hosted_room_driver_tasks WHERE room_id=? AND json_extract(payload_json,'$.target_member_id')=?
           AND execution_generation>0 AND started_at IS NOT NULL AND (status='running' OR json_type(result_json,'$.room_followup')='object'
           OR json_type(payload_json,'$.room_followup')='object')
           ORDER BY started_at DESC, task_id LIMIT 3""", (room_id, member_id))
    for row in recent:
        if row["task_id"] not in attempts:
            attempts[row["task_id"]] = _task_from_row(row)
    return tuple(attempts.values())


def dismiss(conn: sqlite3.Connection, identity: HostedTaskIdentity, generation: int) -> None:
    conn.execute("DELETE FROM hosted_room_followups WHERE room_id=? AND task_id=? AND execution_generation=?",
                 (identity.room_id, identity.task_id, generation))
