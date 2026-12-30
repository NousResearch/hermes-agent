"""The subagent-record verbs of the sqlite-v2 ``CoordinationRepository`` (``SubagentLedgerVerbs``): the ``subagents``
rows of state.db, each verb one ledger write transaction or one read.

The record columns are typed; ``record_text`` holds the run record the caller decodes as ``document``. A write whose
record the caller computed from a row it read applies only while the stored row still equals that row, compared inside
the write. The parent-supersession check walks the compression chain down to its live tip on the verb's own
connection. A read on a profile whose store does not exist creates nothing and answers empty. A write does nothing when
the profile's directory is gone, and creates the store in an existing one.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable, Literal, Optional, TypeVar, cast

from persistence import AuthorityRefusal, DelegationId, JsonValue, PersistenceError, SessionId
from persistence.authority.subagents import (
    AUTO_RESUME_CANCELLED, AUTO_RESUME_MAX_ATTEMPTS, GATEWAY_SHUTDOWN, SUBAGENT_EXPIRED_RETENTION_SECONDS, AutoRefusal,
    AutoResumeClaim, AutoStart, DelegationRoute, GaveUpCompletion, GiveUpOutcome, SubagentLimits, SubagentRecord,
    SubagentRecovery, SubagentState, SubagentWrite, parent_superseded_note,
)

from .. import sql_registry
from .._lineage import MAX_DEPTH
from ._shared import LEDGER_PATIENCE_S, read, write

__all__ = ["KEEP_PROTECTED_ROUTES", "OWED_IN_RECORD", "SubagentLedgerVerbs", "record_columns", "recover_subagents"]

T = TypeVar("T")

# The log records keep main's logger name: the delegation tool's.
logger = logging.getLogger("agent.subagents.spawn")

_COLUMNS = "id, state, pinned, stop_cause, owner_pid, owner_started_at, record_text, created_at, updated_at, expires_at"
# Callers cannot set the ledger's claim or cancellation markers by replacing the run document.
_RUN_ONLY = ("state", "stop_cause", "auto_claim", "auto_cancel")
_CANCEL_STATES = (SubagentState.SUPERSEDED, SubagentState.STOPPED)

#: A promised record whose give-up has not been recorded: its parent is owed exactly one report. This is the SQL
#: reading of the record the ``owed`` column holds (0 where it is false or NULL); the migration check compares them.
OWED_IN_RECORD = "(json_extract(record_text, '$.auto_promised') AND json_extract(record_text, '$.auto_gave_up') IS NULL)"
# The column of that reading: every write of ``record_text`` sets ``owed`` and ``unit_id`` in the same statement.
_OWED = "owed = 1"
# The same test where the reader's row order is its plan's: ``+owed`` does not imply ``owed = 1``, so subagents_owed is
# not a candidate and the statement plans, and orders its rows, as it did on the JSON path.
_OWED_SAME_PLAN = "+owed = 1"
# The one marker of a debt the parent cleared: ``auto_promised`` false, set in the same write as the cancel.
_CANCEL_DEBT = "'$.auto_promised', json('false')"
#: The delegation prune keeps the unit row a child may still report through: a silent unit is 'delivered', the first
#: kind the count cap deletes, and the child's give-up failure is routed through that row. A claim takes the row out
#: of 'resumable' and a manual claim clears its debt, yet a refused continue hands the promise back and an unstarted
#: automatic run returns the row still owed, so a claimed child keeps its route too. ``+unit_id`` drops the column's
#: affinity, so a number compares with a delegation id as the ``json_extract`` value it replaces did (as text).
KEEP_PROTECTED_ROUTES = (
    "id NOT IN (SELECT +unit_id FROM subagents WHERE state IN ('claimed', 'resumable', 'expired') "
    f"AND (state = 'claimed' OR {_OWED}) AND unit_id IS NOT NULL)")

_SUBAGENT_SCAN = ("subagents is a ledger the limits bound (records expire and age out; pins are capped), so a pass "
                  "over its rows or one state range is bounded by the retained records")

_GET = sql_registry.declare("subagents.get", "hot read", f"SELECT {_COLUMNS} FROM subagents WHERE id = ?1")
# The in-flight and expiring states are a small minority beside the expired majority, but sqlite_stat1 averages rows
# per state value over the dominant ones and the planner then prefers a scan: the index is pinned.
_INFLIGHT = sql_registry.declare(
    "subagents.inflight", "maintenance",
    f"SELECT {_COLUMNS} FROM subagents INDEXED BY subagents_state WHERE state IN ('running', 'claimed')")
_CONTINUABLE = sql_registry.declare(
    "subagents.continuable", "hot read",
    "SELECT id FROM subagents WHERE state = 'resumable' AND COALESCE(unit_id, "
    "json_extract(record_text, '$.delegation_id')) = ?1 ORDER BY created_at",
    reason="the sort is over the resumable records only (one subagents_state range): " + _SUBAGENT_SCAN,
    expect="SEARCH subagents USING INDEX subagents_state",
)
_PINNED = sql_registry.declare(
    "subagents.pinned", "maintenance",
    f"SELECT {_COLUMNS} FROM subagents WHERE state IN ('resumable', 'superseded', 'running', 'claimed') "
    "AND pinned = 1 AND (expires_at IS NULL OR expires_at > ?1) ORDER BY updated_at DESC LIMIT ?2 + 0",
    reason="the sort is over four subagents_state ranges: " + _SUBAGENT_SCAN,
    expect="SEARCH subagents USING INDEX subagents_state",
)
_CANDIDATES = sql_registry.declare(
    "subagents.auto_candidates", "maintenance",
    f"SELECT {_COLUMNS} FROM subagents WHERE state IN ('resumable', 'expired') "
    f"AND (state = 'resumable' OR {_OWED_SAME_PLAN}) AND (?1 = 0 OR {_OWED_SAME_PLAN}) ORDER BY updated_at",
    reason="the sort merges two subagents_state ranges: " + _SUBAGENT_SCAN,
    expect="SEARCH subagents USING INDEX subagents_state",
)
_HAS_OWED = sql_registry.declare(
    "subagents.has_owed", "maintenance",
    f"SELECT 1 FROM subagents WHERE state IN ('resumable', 'expired') AND {_OWED} LIMIT 1",
)
# The caller lists the rows in the order they come (``delegate_task`` list).
_WAITING = sql_registry.declare(
    "subagents.waiting", "maintenance",
    f"SELECT {_COLUMNS} FROM subagents WHERE state = 'resumable' AND {_OWED_SAME_PLAN} "
    "AND (expires_at IS NULL OR expires_at > ?1)",
)
_ROUTE = sql_registry.declare(
    "subagents.delegation_route", "hot read",
    "SELECT origin_route, origin_ui_session_id, parent_session_id, origin_session_id, task_text, result_text, "
    "dispatched_at, updated_at FROM delegations WHERE id = ?1",
)
# The live tip of a compression chain: from the parent down through each compression-ended session's preferred
# continuation child (compression-ended first, then open, then newest), capped; a missing parent is its own tip.
_TIP = sql_registry.declare(
    "subagents.chain_tip", "hot read",
    f"""WITH RECURSIVE down(id, depth) AS (
            SELECT ?1, 0
            UNION ALL
            SELECT (SELECT l.session_id FROM links l CROSS JOIN sessions c ON c.id = l.session_id
                    WHERE l.from_session_id = down.id AND l.kind = 'continuation'
                      AND c.created_via NOT IN ('tool', 'subagent')
                    ORDER BY CASE WHEN c.end_reason = 'compression' THEN 0 WHEN c.ended_at IS NULL THEN 1 ELSE 2 END,
                             c.created_at DESC, c.id DESC LIMIT 1), down.depth + 1
            FROM down CROSS JOIN sessions p ON p.id = down.id
            WHERE p.end_reason = 'compression' AND down.depth < {MAX_DEPTH})
        SELECT d.id, s.id IS NOT NULL, s.ended_at, s.end_reason FROM down d LEFT JOIN sessions s ON s.id = d.id
        WHERE d.id IS NOT NULL ORDER BY d.depth DESC LIMIT 1""",
    reason="recursive walk down one compression chain (at most MAX_DEPTH steps); each step sorts the continuation "
           "children of one session found through links_from, and the final sort is over the chain",
    expect="SEARCH l USING",
)
_UPSERT = sql_registry.declare(
    "subagents.upsert", "hot write",
    """INSERT INTO subagents (id, state, pinned, stop_cause, owner_pid, owner_started_at, owed, unit_id, record_text,
                              created_at, updated_at, expires_at)
       VALUES (?1, ?2, ?3, ?4, ?5, ?6, COALESCE(?10 AND ?11, 0), ?12, ?7, ?8, ?8, ?9)
       ON CONFLICT(id) DO UPDATE SET state = excluded.state, pinned = excluded.pinned,
           stop_cause = excluded.stop_cause, owner_pid = excluded.owner_pid,
           owner_started_at = excluded.owner_started_at, owed = excluded.owed, unit_id = excluded.unit_id,
           record_text = excluded.record_text, updated_at = excluded.updated_at, expires_at = excluded.expires_at""",
)
_EXPIRE = sql_registry.declare(
    "subagents.limits.expire", "maintenance",
    "UPDATE subagents INDEXED BY subagents_state SET pinned = 0, state = 'expired' "
    "WHERE state IN ('resumable', 'completed', 'stopped', "
    "'superseded') AND expires_at IS NOT NULL AND expires_at <= ?1",
)
_DROP_EXPIRED = sql_registry.declare(
    "subagents.limits.drop_expired", "maintenance",
    "DELETE FROM subagents WHERE state = 'expired' AND updated_at < ?1 AND owed = 0",
)
_CAP_PINS = sql_registry.declare(
    "subagents.limits.cap_pins", "maintenance",
    "UPDATE subagents SET pinned = 0 WHERE pinned = 1 AND id NOT IN ("
    "SELECT id FROM subagents WHERE pinned = 1 ORDER BY updated_at DESC LIMIT ?1 + 0)",
    reason="the pin cap reads every pinned record: " + _SUBAGENT_SCAN,
    expect="SCAN subagents",
)
_NOTE = sql_registry.declare(
    "subagents.note", "hot write",
    """UPDATE subagents SET
           record_text = json_remove(CASE WHEN :debt THEN json_set(record_text, '$.auto_note', :note, """
    + _CANCEL_DEBT + """)
                                          ELSE json_set(record_text, '$.auto_note', :note) END, '$.auto_claim'),
           updated_at = :now,
           pinned = CASE WHEN :state IS NOT NULL AND :unpin THEN 0 ELSE pinned END,
           state = COALESCE(:state, state),
           owed = COALESCE(:owed, owed)
       WHERE id = :id AND (instr(:from_states, ',' || state || ',') > 0
                           OR (:unstarted AND state = 'claimed'
                               AND json_extract(record_text, '$.auto_claim') IS NOT NULL))""",
)
_CANCEL_EXPIRED = sql_registry.declare(
    "subagents.cancel_expired", "hot write",
    f"UPDATE subagents SET record_text = json_set(record_text, '$.auto_note', ?1, {_CANCEL_DEBT}), updated_at = ?2, "
    f"owed = 0 WHERE id = ?3 AND state = 'expired' AND {_OWED}",
)
_CANCEL_MANUAL = sql_registry.declare(
    "subagents.cancel_manual_claim", "hot write",
    "UPDATE subagents SET record_text = json_set(record_text, '$.auto_cancel', json_object('state', ?1, 'note', ?2)), "
    "updated_at = ?3 WHERE id = ?4 AND state = 'claimed' AND json_extract(record_text, '$.auto_claim') IS NULL",
)
# The running children of a session's units: the stop rides on the row (``$.auto_cancel``, the first one kept) for
# the child's later outcome, without moving its owner, state, pins or ``updated_at``.
_CANCEL_RUNNING = sql_registry.declare(
    "subagents.cancel_running", "hot write",
    """UPDATE subagents SET record_text = json_set(record_text, '$.auto_cancel', json_object('state', 'superseded',
                                                                                        'note', ?4))
       WHERE state = 'running' AND json_extract(record_text, '$.auto_cancel') IS NULL
         AND typeof(unit_id) = 'text' AND unit_id IN (
             SELECT d.id FROM delegations d WHERE (?1 != '' AND d.origin_route = ?1)
                 OR (?2 != '' AND d.origin_ui_session_id = ?2) OR (?3 != '' AND d.parent_session_id = ?3))""",
    reason="delegations is a ledger the prune caps and dispatch bounds: the selector match reads it whole once into the "
           "IN list, and the children are one subagents_state range",
    expect="SCAN d",
)
# The session's running units with a recorded child stop offering their report: the late outcome is kept, the parent
# is not woken. ``updated_at`` stays, so a stale owner's recovery still lands.
_DROP_RUNNING_UNITS = sql_registry.declare(
    "subagents.drop_running_units", "hot write",
    """UPDATE delegations SET delivery_state = 'dropped'
       WHERE state = 'running' AND delivery_state != 'dropped'
         AND ((?1 != '' AND origin_route = ?1) OR (?2 != '' AND origin_ui_session_id = ?2)
              OR (?3 != '' AND parent_session_id = ?3))
         AND id IN (SELECT +unit_id FROM subagents WHERE unit_id IS NOT NULL)""",
    reason="the recorded units are read from subagents whole (" + _SUBAGENT_SCAN + "), each unit looked up by its "
           "delegations primary key",
    expect="SCAN subagents",
)
_REFUND = sql_registry.declare(
    "subagents.refund", "hot write",
    "UPDATE subagents SET record_text = json_set(record_text, '$.auto_attempts', "
    "MAX(COALESCE(json_extract(record_text, '$.auto_attempts'), 1) - 1, 0)) WHERE id = ?1",
)
_COMPLETION = sql_registry.declare(
    "subagents.give_up.completion", "hot write",
    """INSERT INTO delegations (id, origin_route, origin_ui_session_id, parent_session_id, state,
           dispatched_at, completed_at, updated_at, event_text, result_text, delivery_state, delivery_attempts,
           owner_pid, owner_started_at, task_text, origin_session_id)
       VALUES (?1, ?2, ?3, ?4, 'failed', ?5, ?6, ?7, ?8, ?9, 'pending', 0, ?10, ?11, ?12, ?13)
       ON CONFLICT(id) DO NOTHING""",
)
_CHECKPOINT = sql_registry.declare(
    "subagents.checkpoint", "hot write",
    "UPDATE subagents SET record_text = json_set(record_text, '$.cwd', ?1, '$.repo_baselines', json(?2)), "
    "updated_at = ?3 WHERE id = ?4 AND state = 'running'",
)
_SHUTDOWN = sql_registry.declare(
    "subagents.gateway_shutdown", "maintenance",
    "UPDATE subagents SET stop_cause = ?1 WHERE state = 'running' AND owner_pid = ?2",
)
# ``?6``, when not NULL, is the debt the caller observed (a missing ``auto_promised`` is false).
_CLAIM = sql_registry.declare(
    "subagents.claim", "hot write",
    f"UPDATE subagents SET state = 'claimed', owner_pid = ?1, owner_started_at = ?2, updated_at = ?3, "
    f"record_text = json_set(record_text, {_CANCEL_DEBT}), owed = 0 WHERE id = ?4 AND state = ?5 "
    "AND (?6 IS NULL OR COALESCE(json_extract(record_text, '$.auto_promised'), 0) = ?6)",
)
# The third column is whether a promise set now is owed: the record is an object (``json_set`` leaves any other root
# unchanged) and holds no give-up (the other half of ``OWED_IN_RECORD``).
_CLAIMED_CANCEL = sql_registry.declare(
    "subagents.hand_back.read", "hot read",
    "SELECT json_extract(record_text, '$.auto_cancel.state'), json_extract(record_text, '$.auto_cancel.note'), "
    "json_type(record_text) = 'object' AND json_extract(record_text, '$.auto_gave_up') IS NULL "
    "FROM subagents WHERE id = ?1 AND state = 'claimed' AND (?2 IS NULL OR owner_pid = ?2)",
)
_HAND_BACK = sql_registry.declare(
    "subagents.hand_back", "hot write",
    """UPDATE subagents SET
           record_text = json_remove(
               CASE WHEN :promised IS NULL THEN
                        CASE WHEN :note_set THEN json_set(record_text, '$.auto_note', :note) ELSE record_text END
                    ELSE json_set(CASE WHEN :note_set THEN json_set(record_text, '$.auto_note', :note)
                                       ELSE record_text END, '$.auto_promised', json(:promised)) END,
               '$.auto_claim', '$.auto_cancel'),
           state = :state,
           pinned = CASE WHEN :unpin THEN 0 ELSE pinned END,
           owed = COALESCE(:owed, owed)
       WHERE id = :id AND state = 'claimed' AND (:owner IS NULL OR owner_pid = :owner)""",
)
_AUTO_CLAIM = sql_registry.declare(
    "subagents.auto_claim", "maintenance",
    "UPDATE subagents SET state = 'claimed', owner_pid = ?1, owner_started_at = ?2, updated_at = ?3, "
    "record_text = json_set(record_text, '$.auto_attempts', ?4, '$.auto_last_at', ?3, '$.auto_claim', ?5) "
    "WHERE id = ?6 AND state = 'resumable'",
)
_SETTLE_REFUSAL = sql_registry.declare(
    "subagents.settle_refusal", "maintenance",
    """UPDATE subagents SET
           record_text = json_remove(CASE :kind
                   WHEN 'cancelled' THEN json_set(record_text, '$.auto_attempts', :attempts)
                   WHEN 'transient' THEN json_set(record_text, '$.auto_attempts', :attempts, '$.auto_note', :note)
                   ELSE json_set(record_text, '$.auto_off', :note, '$.auto_note', :note) END, '$.auto_claim'),
           state = CASE WHEN state = 'claimed' AND owner_pid = :owner THEN 'resumable' ELSE state END
       WHERE id = :id""",
)
# Only the promise of the unit the caller observed on the record (``?5``, NULL for a child without one).
_GIVE_UP = sql_registry.declare(
    "subagents.give_up", "maintenance",
    "UPDATE subagents SET record_text = json_set(record_text, '$.auto_gave_up', ?1, '$.auto_off', ?1, "
    f"'$.auto_note', ?1), updated_at = ?2, owed = ?4 WHERE id = ?3 AND state IN ('resumable', 'expired') AND {_OWED} "
    "AND unit_id IS ?5",
)
_UNIT_STAMP = sql_registry.declare(
    "subagents.give_up.unit", "maintenance", "SELECT updated_at FROM delegations WHERE id = ?1")
# The waiting children of a session's units, joined in SQL: a child whose ``$.unit_id`` names a delegation one of the
# session's selectors matches. Read first on a pooled reader, so a session with nothing to supersede takes no writer.
# A text ``unit_id`` is a JSON string member: an object or array never reaches the column (``record_columns``).
_SESSION_CHILDREN = sql_registry.declare(
    "subagents.session_children", "hot read",
    f"""SELECT id FROM subagents WHERE state IN ('claimed', 'resumable', 'expired')
          AND (state = 'claimed' OR (state = 'resumable' AND (?4 = 0 OR {_OWED_SAME_PLAN}))
               OR (state = 'expired' AND {_OWED_SAME_PLAN}))
          AND typeof(unit_id) = 'text' AND unit_id IN (
              SELECT d.id FROM delegations d WHERE (?1 != '' AND d.origin_route = ?1)
                  OR (?2 != '' AND d.origin_ui_session_id = ?2) OR (?3 != '' AND d.parent_session_id = ?3))""",
    reason="delegations is a ledger the prune caps (DELEGATION_MAX_RETAINED_TERMINAL terminal rows, "
           "DELEGATION_MAX_DURABLE_PENDING pending ones, plus the running units): the selector match reads it whole "
           "once into the IN list, and the children are three subagents_state ranges",
    expect="SCAN d",
)
# The reader's probe of a session stop, one statement: a unit of the session with a child ``_SESSION_CHILDREN`` names
# or a running child not yet marked, or a running unit with a recorded child whose delivery is not dropped yet.
_STOP_DUE = sql_registry.declare(
    "subagents.session_stop_due", "hot read",
    f"""SELECT 1 FROM delegations d
        WHERE ((?1 != '' AND d.origin_route = ?1) OR (?2 != '' AND d.origin_ui_session_id = ?2)
               OR (?3 != '' AND d.parent_session_id = ?3))
          AND (d.id IN (SELECT +unit_id FROM subagents WHERE state IN ('claimed', 'resumable', 'expired', 'running')
                        AND (state = 'claimed' OR (state = 'resumable' AND (?4 = 0 OR {_OWED_SAME_PLAN}))
                             OR (state = 'expired' AND {_OWED_SAME_PLAN})
                             OR (state = 'running' AND json_extract(record_text, '$.auto_cancel') IS NULL))
                        AND typeof(unit_id) = 'text')
               OR (d.state = 'running' AND d.delivery_state != 'dropped'
                   AND d.id IN (SELECT +unit_id FROM subagents WHERE unit_id IS NOT NULL)))
        LIMIT 1""",
    reason="the recorded units are read from subagents whole (" + _SUBAGENT_SCAN + "), the children from its "
           "subagents_state ranges, each unit looked up by its delegations primary key",
    expect="SCAN subagents",
)


def _record(row: Sequence[Any]) -> SubagentRecord:
    sid, state, pinned, cause, pid, started, raw, created, updated, expires = row
    return SubagentRecord(subagent_id=sid, state=SubagentState(state), pinned=bool(pinned), stop_cause=cause,
                          owner_pid=pid, owner_started_at=started, document=json.loads(raw or "{}"),
                          created_at=created, updated_at=updated, expires_at=expires)


def _row(conn: Any, sid: str) -> Optional[SubagentRecord]:
    got = conn.execute(_GET, (sid,)).fetchone()
    return None if got is None else _record(got)


def _rows(conn: Any, sql: str, params: Sequence[Any] = ()) -> tuple[SubagentRecord, ...]:
    return tuple(_record(row) for row in conn.execute(sql, params).fetchall())


def _matches(row: Optional[Sequence[Any]], expected: Optional[SubagentRecord]) -> bool:
    """Whether a stored row still equals ``expected`` (``_record(row) == expected``): the typed columns are compared
    first, and the stored document is decoded only when they all agree."""
    if row is None or expected is None:
        return row is None and expected is None
    sid, state, pinned, cause, pid, started, _raw, created, updated, expires = row
    if (sid, state, bool(pinned), cause, pid, started, created, updated, expires) != (
            expected.subagent_id, SubagentState(expected.state).value, expected.pinned, expected.stop_cause,
            expected.owner_pid, expected.owner_started_at, expected.created_at, expected.updated_at,
            expected.expires_at):
        return False
    return _record(row) == expected


_INT64 = range(-2 ** 63, 2 ** 63)


def _stored(value: Any) -> Any:
    """A document member as the record's encoder (``json.dumps(..., default=str)``) stores it, decoded."""
    return value if value is None or isinstance(value, (str, int, float, list, tuple, dict)) else str(value)


def record_columns(document: Any, *, strict: bool = True) -> tuple[Any, int, Any]:
    """The values a write of ``document`` binds for its two columns: ``promised`` and ``unsettled`` (``owed`` is SQL's
    ``COALESCE(promised AND unsettled, 0)``, which is ``OWED_IN_RECORD`` over the stored record, a text member read as SQL
    reads it) and ``unit_id`` (the value ``json_extract(record_text, '$.unit_id')`` returns).

    A ``unit_id`` other than a string, null, boolean or 64-bit integer (an object, an array, a real, a wider integer)
    raises ``ValueError`` (``strict``) or is None: the column would not hold what today's read returns (an object's
    JSON text; a real as SQLite's own decimal conversion of the stored text, which can differ from Python's in the
    last bit). No writer builds one: ``agent/subagents/resumable.py`` sets ``unit_id`` from ``_delegation_unit_id``,
    which ``agent/subagents/batch.py`` assigns a string, and every other record write carries the stored member over.
    A document that is no object has no members."""
    doc = document if isinstance(document, Mapping) else {}
    promised = _stored(doc.get("auto_promised"))
    if isinstance(promised, (list, tuple, dict)):
        promised = 0  # json_extract returns its JSON text, which SQL reads as 0
    elif isinstance(promised, float):
        promised = json.dumps(promised)  # its stored token: SQL reads the text as it reads the JSON number
    elif isinstance(promised, int):
        promised = int(promised) if promised in _INT64 else 1  # json_extract returns a nonzero real
    unit = _stored(doc.get("unit_id"))
    if isinstance(unit, bool):
        unit = int(unit)
    elif not (unit is None or isinstance(unit, str) or (isinstance(unit, int) and unit in _INT64)):
        if strict:
            raise ValueError(f"a subagent record's unit_id must be a string, null, boolean or 64-bit integer, "
                             f"got {type(unit).__name__}")
        unit = None
    return promised, int(_stored(doc.get("auto_gave_up")) is None), unit


def _upsert(conn: Any, sid: str, record: SubagentWrite, now: float, previous: Optional[SubagentRecord]) -> None:
    """Write ``record`` over ``previous`` (the stored row, None for none). A cancellation recorded on ``previous``
    (a manual claim's, or a running child's session stop) survives a running write and overrides a resumable outcome:
    no automatic retry, no report, and ``stopped`` also unpins."""
    document = {k: v for k, v in record.document.items() if k not in _RUN_ONLY}
    state, pinned = SubagentState(record.state), record.pinned
    cancel = previous.document.get("auto_cancel") if previous is not None else None
    if isinstance(cancel, dict):
        if state == SubagentState.RUNNING:
            document["auto_cancel"] = cancel
        elif state == SubagentState.RESUMABLE:
            state = SubagentState(cancel["state"])
            pinned = pinned and state != SubagentState.STOPPED
            document.pop("auto_gave_up", None)
            document.update(auto_promised=False, auto_note=cancel["note"])
    conn.execute(_UPSERT, (sid, state.value, int(pinned), record.stop_cause,
                           record.owner_pid, record.owner_started_at,
                           json.dumps(document, ensure_ascii=False, default=str), now, record.expires_at,
                           *record_columns(document)))


def _apply_limits(conn: Any, limits: SubagentLimits, now: float) -> None:
    """The TTL unpins and retires a record; an expired record nobody is owed ages out; beyond the cap the oldest pins
    drop (the rows stay continuable)."""
    conn.execute(_EXPIRE, (now,))
    conn.execute(_DROP_EXPIRED, (now - SUBAGENT_EXPIRED_RETENTION_SECONDS - limits.ttl_hours * 3600,))
    conn.execute(_CAP_PINS, (max(limits.max_resumable, 0),))


def _states(states: Sequence[SubagentState]) -> str:
    """``states`` as the ``,a,b,`` list the note statement matches with ``instr``."""
    return "," + ",".join(SubagentState(s).value for s in states) + ","


def _note(conn: Any, sid: str, *, state: Optional[SubagentState], note: str, now: float,
          from_states: Sequence[SubagentState] = (SubagentState.RESUMABLE,), unpin: bool = False,
          unstarted_claim: bool = False) -> bool:
    """Record why the scheduler will not (or no longer) run this record; ``state`` moves it when given (a cancel state
    also clears its debt). ``unstarted_claim`` also admits a record an automatic continue claimed whose run has not
    started (``$.auto_claim``)."""
    target = SubagentState(state).value if state else None
    debt = state in _CANCEL_STATES  # the cancel clears ``auto_promised``: nothing is owed after it
    return conn.execute(_NOTE, {
        "debt": int(debt), "note": note, "now": now, "state": target, "unpin": int(unpin),
        "id": sid, "from_states": _states(from_states), "unstarted": int(unstarted_claim), "owed": 0 if debt else None,
    }).rowcount == 1


def _cancel_expired(conn: Any, sid: str, note: str, now: float) -> bool:
    """A cancel that lands after the TTL moved an owed record to ``expired`` but before a tick reported it."""
    return conn.execute(_CANCEL_EXPIRED, (note, now, sid)).rowcount == 1


def _cancel_manual_claim(conn: Any, sid: str, *, state: SubagentState, note: str, now: float) -> bool:
    """A cancel that lands while the parent's own continue holds the row (``claimed``, no ``$.auto_claim``) before it
    ran: the decision rides on the row (``$.auto_cancel``) for the hand-back."""
    return conn.execute(_CANCEL_MANUAL, (SubagentState(state).value, note, now, sid)).rowcount == 1


def superseded_reason(conn: Any, parent_sid: str) -> Optional[str]:
    """Why the parent no longer wants its child resumed, from the live tip of its compression chain, read on ``conn``
    (inside a write transaction nothing the parent does lands between this answer and the write acting on it). The
    walk starts at ``parent_sid`` itself: an unknown id is its own tip, which ``_TIP`` answers as missing."""
    tip = conn.execute(_TIP, (parent_sid,)).fetchone()
    if tip is None or not tip[1]:
        return parent_superseded_note(None, tip_exists=False)
    return parent_superseded_note(tip[3] if tip[2] is not None else None, tip_exists=True)


def _unstarted_auto_claim(record: SubagentRecord) -> bool:
    return record.state == SubagentState.CLAIMED and bool(record.document.get("auto_claim"))


def _attempts(record: SubagentRecord) -> int:
    return int(cast(Any, record.document.get("auto_attempts")) or 0)


def _insert_completion(conn: Any, completion: GaveUpCompletion, now: float) -> None:
    """The give-up's failed completion on its own ledger row, pending, never replacing a row: an occupied report id
    refuses ``admission_conflict`` (the write rolls back)."""
    evt, result = completion.event, completion.result
    task = {k: evt.get(k) for k in ("goal", "goals", "context", "toolsets", "role", "model", "is_batch")}
    if conn.execute(_COMPLETION, (
            evt["delegation_id"], evt.get("session_key") or "", evt.get("origin_ui_session_id") or "",
            evt.get("parent_session_id"), evt.get("dispatched_at") or now, evt.get("completed_at") or now, now,
            json.dumps(evt), json.dumps(result), completion.owner_pid, completion.owner_started_at, json.dumps(task),
            evt.get("origin_session_id") or "")).rowcount != 1:
        raise AuthorityRefusal("admission_conflict", field="delegation_id")


def recover_subagents(conn: Any, recoveries: Sequence[SubagentRecovery], limits: Optional[SubagentLimits],
                      now: float) -> None:
    """Boot recovery's subagent half, on the recovery's own transaction: each record still held by the same dead owner
    (``running`` or ``claimed``, read inside the write) honors any recorded cancel, the limits applied after each."""
    for recovery in recoveries:
        row = _row(conn, recovery.subagent_id)
        if row is None or row.state not in (SubagentState.RUNNING, SubagentState.CLAIMED) or (
                row.owner_pid, row.owner_started_at) != (recovery.owner_pid, recovery.owner_started_at):
            continue
        _upsert(conn, recovery.subagent_id, recovery.write, now, row)
        if limits is not None:
            _apply_limits(conn, limits, now)


class _RouteMoved(Exception):
    """Rolls a give-up back when the unit row is not as the caller observed it: changed or gone since the completion
    was built, or present when the caller saw none."""


def _at(now: Optional[float]) -> float:
    return time.time() if now is None else now


class SubagentLedgerVerbs:
    """The subagent-record verbs; the host class provides ``_store``."""

    _store: Any

    def _exists(self) -> bool:
        """Whether this profile's store exists: a verb on a removed or never-created store creates nothing."""
        return Path(self._store.store_path).exists()

    def _subagent_write(self, fn: Callable[[Any], T], gone: Any = None) -> T:
        """``fn(conn)`` in one ledger write; ``gone`` when the profile's home is gone (nothing is created)."""
        if not Path(self._store.store_path).parent.exists():
            logger.debug("resumable subagent record skipped: %s is gone", Path(self._store.store_path).parent)
            return gone
        return write(self._store, fn, patience_s=LEDGER_PATIENCE_S)

    def _subagent_read(self, fn: Callable[[Any], T], gone: Any = None) -> T:
        if not self._exists():
            return gone
        return read(self._store, fn, patience_s=LEDGER_PATIENCE_S)

    # ── reads ────────────────────────────────────────────────────────────

    def get_subagent(self, *, subagent_id: str) -> Optional[SubagentRecord]:
        return self._subagent_read(lambda conn: _row(conn, subagent_id))

    def list_inflight_subagents(self) -> tuple[SubagentRecord, ...]:
        return self._subagent_read(lambda conn: _rows(conn, _INFLIGHT), ())

    def list_continuable_subagents(self, *, unit_id: str) -> tuple[str, ...]:
        return self._subagent_read(
            lambda conn: tuple(row[0] for row in conn.execute(_CONTINUABLE, (unit_id,)).fetchall()), ())

    def list_pinned_subagents(self, *, max_resumable: int, now: Optional[float] = None) -> tuple[SubagentRecord, ...]:
        self._store.require_open()
        try:
            return self._subagent_read(lambda conn: _rows(conn, _PINNED, (_at(now), max(max_resumable, 0))), ())
        except PersistenceError:
            return ()

    def list_auto_resume_candidates(self, *, owed_only: bool = False) -> tuple[SubagentRecord, ...]:
        return self._subagent_read(lambda conn: _rows(conn, _CANDIDATES, (int(owed_only),)), ())

    def has_owed_subagents(self) -> bool:
        self._store.require_open()
        try:
            return self._subagent_read(lambda conn: conn.execute(_HAS_OWED).fetchone() is not None, False)
        except PersistenceError:  # unreadable here: the caller's writer pass decides
            return True

    def list_waiting_subagents(self, *, now: Optional[float] = None) -> tuple[SubagentRecord, ...]:
        return self._subagent_read(lambda conn: _rows(conn, _WAITING, (_at(now),)), ())

    def subagent_parent_superseded(self, *, parent_session_id: SessionId) -> Optional[str]:
        if not self._exists():
            return parent_superseded_note(None, tip_exists=False)
        return self._subagent_read(lambda conn: superseded_reason(conn, str(parent_session_id)))

    def get_delegation_route(self, *, delegation_id: DelegationId) -> Optional[DelegationRoute]:
        got = self._subagent_read(lambda conn: conn.execute(_ROUTE, (str(delegation_id),)).fetchone())
        if got is None:
            return None
        origin, origin_ui, parent, origin_sid, task_text, result_text, dispatched_at, updated_at = got
        return DelegationRoute(delegation_id=DelegationId(str(delegation_id)), origin_session=origin,
                               origin_ui_session_id=origin_ui, parent_session_id=parent,
                               origin_session_id=origin_sid or "", task=json.loads(task_text) if task_text else None,
                               result=json.loads(result_text) if result_text else None,
                               dispatched_at=dispatched_at, updated_at=updated_at)

    # ── run records ──────────────────────────────────────────────────────

    def put_subagent(self, *, subagent_id: str, write: SubagentWrite, expected: Optional[SubagentRecord],
                     limits: Optional[SubagentLimits] = None, now: Optional[float] = None) -> bool:
        at = _at(now)

        def _do(conn: Any) -> bool:
            if not _matches(conn.execute(_GET, (subagent_id,)).fetchone(), expected):
                return False
            _upsert(conn, subagent_id, write, at, expected)
            if limits is not None:
                _apply_limits(conn, limits, at)
            return True
        return bool(self._subagent_write(_do, False))

    def start_auto_resumed_run(self, *, subagent_id: str, write: SubagentWrite, expected: SubagentRecord,
                               owner_pid: int, now: Optional[float] = None) -> AutoStart:
        """The run-start write of a run the scheduler started gives the parent its last word first: the parent's
        decision stays on the row and the attempt is refunded."""
        at = _at(now)

        def _do(conn: Any) -> AutoStart:
            row = _row(conn, subagent_id)
            if row is not None and _unstarted_auto_claim(row) and row.owner_pid == owner_pid:
                reason = superseded_reason(conn, str(row.document["auto_claim"]))
                if not reason:
                    if row != expected:
                        return AutoStart(written=False, cancelled=None)
                    _upsert(conn, subagent_id, write, at, row)
                    return AutoStart(written=True, cancelled=None)
                _note(conn, subagent_id, state=SubagentState.SUPERSEDED, note=reason, now=at, from_states=(),
                      unstarted_claim=True)
            elif row is not None and row.state in (SubagentState.STOPPED, SubagentState.SUPERSEDED):
                reason = row.document.get("auto_note") or "its parent stopped it"
            else:
                return AutoStart(written=False, cancelled=(
                    f"{AUTO_RESUME_CANCELLED}: the record moved ({row.state.value if row else 'gone'})"))
            conn.execute(_REFUND, (subagent_id,))
            return AutoStart(written=False, cancelled=f"{AUTO_RESUME_CANCELLED}: {reason}")
        return self._subagent_write(_do, AutoStart(written=False, cancelled=None))

    def checkpoint_subagent(self, *, subagent_id: str, cwd: str, repo_baselines: Mapping[str, JsonValue],
                            now: Optional[float] = None) -> bool:
        at = _at(now)
        return bool(self._subagent_write(lambda conn: conn.execute(
            _CHECKPOINT, (cwd, json.dumps(repo_baselines), at, subagent_id)).rowcount == 1, False))

    def mark_subagents_gateway_shutdown(self, *, owner_pid: int) -> int:
        return int(self._subagent_write(
            lambda conn: conn.execute(_SHUTDOWN, (GATEWAY_SHUTDOWN, owner_pid)).rowcount, 0) or 0)

    def apply_subagent_limits(self, *, limits: SubagentLimits, subagent_id: Optional[str] = None,
                              now: Optional[float] = None) -> Optional[SubagentRecord]:
        at = _at(now)

        def _do(conn: Any) -> Optional[SubagentRecord]:
            _apply_limits(conn, limits, at)
            return None if subagent_id is None else _row(conn, subagent_id)
        return self._subagent_write(_do)

    # ── continue ─────────────────────────────────────────────────────────

    def claim_subagent(self, *, subagent_id: str, expected_state: SubagentState, owner_pid: int,
                       owner_started_at: Optional[int], expected_promised: Optional[bool] = None,
                       now: Optional[float] = None) -> bool:
        at = _at(now)
        promised = None if expected_promised is None else int(expected_promised)
        return self._subagent_write(lambda conn: conn.execute(
            _CLAIM, (owner_pid, owner_started_at, at, subagent_id, SubagentState(expected_state).value,
                     promised)).rowcount, 0) == 1

    def hand_back_subagent(self, *, subagent_id: str, state: SubagentState, promised: Optional[bool] = None,
                           owner_pid: Optional[int] = None) -> None:
        """A stop that landed during the claim (``$.auto_cancel``) wins over handing a promise back."""
        def _do(conn: Any) -> None:
            got = conn.execute(_CLAIMED_CANCEL, (subagent_id, owner_pid)).fetchone()
            if got is None:
                return
            target, hand_promised, note, unpin = SubagentState(state).value, promised, None, False
            if got[0]:  # the parent cancelled it during the claim: no automatic resume, no report
                hand_promised = False
                if target == "resumable":
                    target, note = got[0], got[1]
                    unpin = target == "stopped"
            conn.execute(_HAND_BACK, {
                "promised": None if hand_promised is None else json.dumps(bool(hand_promised)),
                "note_set": int(note is not None), "note": note, "state": target, "unpin": int(unpin),
                "id": subagent_id, "owner": owner_pid,
                # A promise handed back is owed unless a give-up is recorded; no promise leaves ``owed`` as it is.
                "owed": None if hand_promised is None else int(bool(hand_promised) and bool(got[2])),
            })
        self._subagent_write(_do)

    # ── automatic resume ─────────────────────────────────────────────────

    def note_subagent(self, *, subagent_id: str, note: str, state: Optional[SubagentState] = None,
                      from_states: Sequence[SubagentState] = (SubagentState.RESUMABLE,), unpin: bool = False,
                      unstarted_claim: bool = False, now: Optional[float] = None) -> bool:
        at = _at(now)
        return bool(self._subagent_write(lambda conn: _note(
            conn, subagent_id, state=state, note=note, now=at, from_states=from_states, unpin=unpin,
            unstarted_claim=unstarted_claim), False))

    def cancel_expired_subagent(self, *, subagent_id: str, note: str, now: Optional[float] = None) -> bool:
        at = _at(now)
        return bool(self._subagent_write(lambda conn: _cancel_expired(conn, subagent_id, note, at), False))

    def cancel_manual_subagent_claim(self, *, subagent_id: str,
                                     state: Literal[SubagentState.STOPPED, SubagentState.SUPERSEDED], note: str,
                                     now: Optional[float] = None) -> bool:
        at = _at(now)
        return bool(self._subagent_write(
            lambda conn: _cancel_manual_claim(conn, subagent_id, state=state, note=note, now=at), False))

    def claim_auto_resume(self, *, subagent_id: str, expected_attempts: int, parent_session_id: SessionId,
                          owner_pid: int, owner_started_at: Optional[int],
                          now: Optional[float] = None) -> AutoResumeClaim:
        """One write re-reads the row, re-runs supersession on that connection and, only while it is still
        ``resumable``, unsuperseded, uncancelled and under the cap, claims it and spends the attempt before it runs."""
        at = _at(now)
        parent_sid = str(parent_session_id)

        def _do(conn: Any) -> AutoResumeClaim:
            row = _row(conn, subagent_id)
            if (row is None or row.state != SubagentState.RESUMABLE or row.document.get("auto_off")
                    or not row.document.get("auto_promised")
                    or _attempts(row) != expected_attempts
                    or expected_attempts >= AUTO_RESUME_MAX_ATTEMPTS):
                return AutoResumeClaim(record=None, superseded=None)
            if reason := superseded_reason(conn, parent_sid):
                _note(conn, subagent_id, state=SubagentState.SUPERSEDED, note=reason, now=at)
                return AutoResumeClaim(record=None, superseded=reason)
            conn.execute(_AUTO_CLAIM, (owner_pid, owner_started_at, at, expected_attempts + 1, parent_sid,
                                       subagent_id))
            return AutoResumeClaim(record=_row(conn, subagent_id), superseded=None)
        return self._subagent_write(_do, AutoResumeClaim(record=None, superseded=None))

    def confirm_auto_start(self, *, subagent_id: str) -> Optional[str]:
        def _do(conn: Any) -> Optional[str]:
            row = _row(conn, subagent_id)
            if row is None or not _unstarted_auto_claim(row):
                return AUTO_RESUME_CANCELLED
            if reason := superseded_reason(conn, str(row.document["auto_claim"])):
                _note(conn, subagent_id, state=SubagentState.SUPERSEDED, note=reason, now=time.time(),
                      from_states=(), unstarted_claim=True)
                return f"{AUTO_RESUME_CANCELLED}: {reason}"
            return None
        return self._subagent_write(_do, AUTO_RESUME_CANCELLED)

    def settle_auto_refusal(self, *, subagent_id: str, claimed_at: float, kind: AutoRefusal, attempts: int, note: str,
                            owner_pid: int) -> None:
        """Only the automatic claim by ``owner_pid`` at ``claimed_at`` settles; on a row a stop or supersession moved
        since, a cancelled or transient refusal refunds only the attempt."""
        def _do(conn: Any) -> None:
            row = _row(conn, subagent_id)
            if (row is None or row.owner_pid != owner_pid or row.document.get("auto_last_at") != claimed_at
                    or _attempts(row) != attempts + 1):
                return
            if _unstarted_auto_claim(row):
                conn.execute(_SETTLE_REFUSAL, {"kind": AutoRefusal(kind).value, "attempts": attempts, "note": note,
                                               "owner": owner_pid, "id": subagent_id})
            elif (kind in (AutoRefusal.CANCELLED, AutoRefusal.TRANSIENT)
                  and row.state in (SubagentState.STOPPED, SubagentState.SUPERSEDED)):
                conn.execute(_REFUND, (subagent_id,))
        self._subagent_write(_do)

    def give_up_auto_resume(self, *, subagent_id: str, reason: str, unit_id: Optional[DelegationId],
                            completion: Optional[GaveUpCompletion], now: Optional[float] = None) -> GiveUpOutcome:
        """One write settles only the promise for ``unit_id`` and records its one failed completion as its own pending
        ledger row, so a crash on either side of the commit leaves the report replayable and never doubled."""
        at = _at(now)

        def _do(conn: Any) -> GiveUpOutcome:
            # A cancel since the caller read it cleared the debt, or the record now names another unit: no decision.
            # The give-up settles the debt: the row was owed, and a reason recorded clears it (a null one does not).
            if conn.execute(_GIVE_UP, (reason, at, subagent_id, int(reason is None), unit_id)).rowcount != 1:
                return GiveUpOutcome.NOT_OWED
            got = conn.execute(_UNIT_STAMP, (unit_id,)).fetchone()
            if completion is None:
                if got is not None:
                    raise _RouteMoved
                return GiveUpOutcome.NO_ROUTE
            if got is None or got[0] != completion.unit_updated_at:
                raise _RouteMoved
            _insert_completion(conn, completion, at)
            return GiveUpOutcome.RECORDED
        try:
            return self._subagent_write(_do, GiveUpOutcome.NOT_OWED)
        except _RouteMoved:
            return GiveUpOutcome.ROUTE_MOVED

    def supersede_subagents_for_session(self, *, note: str, session_key: str = "", origin_ui_session_id: str = "",
                                        parent_session_id: str = "", promised_only: bool = False) -> int:
        if not (session_key or origin_ui_session_id or parent_session_id):
            return 0

        selectors = (session_key or "", origin_ui_session_id or "", parent_session_id or "", int(promised_only))

        def children(conn: Any) -> list[str]:
            return [row[0] for row in conn.execute(_SESSION_CHILDREN, selectors).fetchall()]

        # Read first: the common call matches nothing and takes no writer. The write re-reads the match, so a child
        # that moved in between is judged as it stands.
        if not self._subagent_read(lambda conn: conn.execute(_STOP_DUE, selectors).fetchone() is not None, False):
            return 0

        def _do(conn: Any) -> int:
            now = time.time()
            # Revoke the running units' delivery, then mark their running children (even with ``promised_only``: the
            # setting can change before the child finishes); a later resumable outcome honors the cancel.
            conn.execute(_DROP_RUNNING_UNITS, selectors[:3])
            conn.execute(_CANCEL_RUNNING, (*selectors[:3], note))
            return sum(_note(conn, sid, state=SubagentState.SUPERSEDED, note=note, now=now, unstarted_claim=True)
                       or _cancel_expired(conn, sid, note, now)
                       or _cancel_manual_claim(conn, sid, state=SubagentState.SUPERSEDED, note=note, now=now)
                       for sid in children(conn))
        return int(self._subagent_write(_do, 0) or 0)

    def dismiss_subagent(self, *, expected: SubagentRecord, note: str,
                         now: Optional[float] = None) -> Optional[Literal["dismissed", "recorded"]]:
        at = _at(now)
        sid = expected.subagent_id

        def _do(conn: Any) -> Optional[Literal["dismissed", "recorded"]]:
            record = _row(conn, sid)
            if record is None or record != expected:
                return None
            if record.state == SubagentState.CLAIMED and not record.document.get("auto_claim"):
                # The parent's continue goes on; if it is refused the hand-back ends the row ``stopped``.
                return "recorded" if _cancel_manual_claim(conn, sid, state=SubagentState.STOPPED, note=note,
                                                          now=at) else None
            done = _note(conn, sid, state=SubagentState.STOPPED, note=note, now=at,
                         from_states=(SubagentState.RESUMABLE, SubagentState.SUPERSEDED), unpin=True,
                         unstarted_claim=True) or _cancel_expired(conn, sid, note, at)
            return "dismissed" if done else None
        return self._subagent_write(_do)
