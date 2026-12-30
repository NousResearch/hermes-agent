"""The worker delegation ledger on sqlite-v2: the ``delegation.*`` operations of the receipt stream and the pending
event read, on the ``delegations`` table ``CoordinationRepository`` also serves.

A worker's delegation row names its execution in ``owner_run_id`` and its session in ``parent_session_id``; the
legacy route fields map to columns as ``session_key`` -> ``origin_route``, the others by name, and the task, event and
result documents are ``task_text``, ``event_text`` and ``result_text``. Every handler is bound to one verified worker
process (:func:`delegation_handler`), whose identity is checked before the receipt transaction runs; each first checks
that the row belongs to the execution on its session.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Callable, Mapping, Optional

from persistence import AuthorityRefusal
from persistence.authority.coordination import (
    COMPLETION_DELIVERIES, DELEGATION_COMPLETION_STATUSES, DELEGATION_EVENT_KEYS,
    DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_ORIGIN_SOURCES, DELEGATION_ROUTE_KEYS,
)
from persistence.workers.delegations import dispatch_units

from .. import sql_registry
from ..authority.coordination import claim_pending_delivery, reserve_report_slot
from ._core import Handler

__all__ = ["DELEGATION_OPERATIONS", "delegation_handler", "pending_event"]

#: The route keys a dispatch carries and a completion echoes, by their ``delegations`` column.
_ROUTE_COLUMNS = {key: ("origin_route" if column == "origin_session" else column)
                  for key, column in DELEGATION_ROUTE_KEYS.items()}

_ROW = sql_registry.declare(
    "workers.delegations.row", "hot read",
    """SELECT d.parent_session_id, d.owner_run_id, d.state, d.result_text, d.origin_route, d.origin_ui_session_id,
              d.origin_session_id, d.dispatched_at, d.completed_at, d.delivery_state, d.delivery_attempts,
              d.event_text
       FROM delegations d WHERE d.id = ?1""",
)
_ROW_COLUMNS = ("parent_session_id", "owner_run_id", "state", "result_text", "origin_route", "origin_ui_session_id",
                "origin_session_id", "dispatched_at", "completed_at", "delivery_state", "delivery_attempts",
                "event_text")
_ORIGIN = sql_registry.declare(
    "workers.delegations.origin", "hot read",
    """SELECT o.source, o.session_key FROM session_origins o
       WHERE o.session_id = ?1""",
)
_DISPATCH = sql_registry.declare(
    "workers.delegations.dispatch", "hot write",
    """INSERT INTO delegations AS d (id, origin_route, origin_ui_session_id, parent_session_id, state, dispatched_at,
           updated_at, owner_pid, owner_started_at, task_text, origin_session_id, owner_run_id)
       VALUES (?1, ?2, ?3, ?4, 'running', ?5, ?6, ?7, ?8, ?9, ?10, ?11)""",
)
_COMPLETE = sql_registry.declare(
    "workers.delegations.complete", "hot write",
    """UPDATE delegations AS d SET state = ?2, completed_at = ?3, updated_at = ?4, event_text = ?5, result_text = ?6,
           delivery_state = ?7, delivered_at = CASE WHEN ?7 = 'delivered' THEN ?4 END
       WHERE d.id = ?1""",
)
_PARTIAL = sql_registry.declare(
    "workers.delegations.partial", "hot write",
    "UPDATE delegations AS d SET result_text = ?2, updated_at = ?3 WHERE d.id = ?1",
)
# The ack, drop, defer and release of a claimed delivery: each clears the claim, only while that claim still holds
# the pending delivery.
_DELIVERY = {
    action: sql_registry.declare(
        f"workers.delegations.{action}", "hot write",
        f"""UPDATE delegations AS d SET {sets}, updated_at = ?3, delivery_claim = NULL, delivery_claimed_at = NULL
           WHERE d.id = ?1 AND d.delivery_state = 'pending' AND d.delivery_claim = ?2""",
    )
    for action, sets in (
        ("ack", "delivery_state = 'delivered', delivered_at = ?3"),
        ("drop", "delivery_state = 'dropped'"),
        ("defer", "delivery_attempts = MAX(0, d.delivery_attempts - 1)"),
        ("release", "delivery_state = CASE WHEN d.delivery_attempts >= ?4 THEN 'dropped' ELSE d.delivery_state END"),
    )
}
_WITHDRAW = sql_registry.declare(
    "workers.delegations.withdraw", "hot write",
    "DELETE FROM delegations AS d WHERE d.id = ?1 AND d.state = 'running' AND d.result_text IS NULL",
)


def _shape(payload: Any, keys: set[str]) -> None:
    """The payload must be a dict with exactly ``keys``."""
    if not isinstance(payload, dict) or set(payload) != keys:
        raise AuthorityRefusal("invalid_params")


def _text(value: Any) -> str:
    """A non-empty string of at most 512 characters."""
    if not isinstance(value, str) or not value or len(value) > 512:
        raise AuthorityRefusal("invalid_params")
    return value


def _number(value: Any) -> float:
    """A finite, non-negative number (not a bool)."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise AuthorityRefusal("invalid_params")
    return value  # type: ignore[no-any-return]


def _owned(conn: Any, session_id: str, execution_id: str, delegation_id: Any) -> dict[str, Any]:
    """The delegation row, ``not_found`` without one, ``permission_denied`` unless this execution on this session
    owns it."""
    _text(delegation_id)
    row = conn.execute(_ROW, (delegation_id,)).fetchone()
    if row is None:
        raise AuthorityRefusal("not_found")
    found = dict(zip(_ROW_COLUMNS, row))
    if found["parent_session_id"] != session_id or found["owner_run_id"] != execution_id:
        raise AuthorityRefusal("permission_denied")
    return found


def _dispatch(conn: Any, session_id: str, payload: Any, *, execution_id: str, worker_pid: int,
              owner_started_at: Optional[int], probe_refused: Optional[str]) -> dict[str, Any]:
    """On an occupied id a passing-probe ``refusal_receipt`` dispatch records ``{'refused': 'admission_conflict'}``
    instead of raising, and a full report budget records ``{'refused': 'delegation_capacity'}``."""
    units = dispatch_units(payload)
    _number(payload["dispatched_at"])
    origin = conn.execute(_ORIGIN, (session_id,)).fetchone()
    # Only local producers dispatch: a native or child origin needs an owner-reserved route, not a worker-chosen one.
    if origin is None or origin[0] not in DELEGATION_ORIGIN_SOURCES:
        raise AuthorityRefusal("unsupported_producer")
    if (payload["parent_session_id"] != session_id or payload["session_key"] != (origin[1] or "")
            or payload["origin_ui_session_id"] not in ("", session_id)
            or payload["origin_session_id"] not in ("", session_id)):
        raise AuthorityRefusal("permission_denied")
    for did in units:
        if conn.execute(_ROW, (did,)).fetchone() is not None:
            if payload.get("refusal_receipt") and probe_refused is None:
                return {"refused": "admission_conflict"}
            _owned(conn, session_id, execution_id, did)
            raise AuthorityRefusal("admission_conflict")  # an exact retry was answered by its receipt already
    if probe_refused is not None:
        raise AuthorityRefusal(probe_refused)
    try:
        reserve_report_slot(conn, units)
    except AuthorityRefusal as exc:
        # Committed as the receipt, like a ``child.reserve`` refusal: a raised one rolls the receipt back and leaves
        # the entry pending in the worker's journal, which then refuses every later write of the turn.
        return {"refused": exc.reason}
    now = time.time()
    conn.executemany(_DISPATCH, [(did, payload["session_key"], payload["origin_ui_session_id"], session_id,
                                  payload["dispatched_at"], now, worker_pid, owner_started_at, json.dumps(task),
                                  payload["origin_session_id"], execution_id) for did, task in units.items()])
    return {"value": None}


def _complete(conn: Any, session_id: str, payload: Any, *, execution_id: str) -> dict[str, Any]:
    _shape(payload, {"event", "result"} | ({"delivery"} if isinstance(payload, dict) and "delivery" in payload
                                            else set()))
    event, delivery = payload["event"], payload.get("delivery", "pending")
    if (delivery not in COMPLETION_DELIVERIES or not isinstance(event, dict) or set(event) - DELEGATION_EVENT_KEYS
            or not isinstance(payload["result"], dict) or event.get("type") != "async_delegation"
            or event.get("status") not in DELEGATION_COMPLETION_STATUSES):
        raise AuthorityRefusal("invalid_params")
    row = _owned(conn, session_id, execution_id, event.get("delegation_id"))
    if any(event.get(key, "") != (row[column] or "") for key, column in _ROUTE_COLUMNS.items()):
        raise AuthorityRefusal("permission_denied")
    _number(event.get("completed_at"))
    if row["state"] != "running":
        raise AuthorityRefusal("admission_conflict")
    conn.execute(_COMPLETE, (event["delegation_id"], event["status"], event["completed_at"], time.time(),
                             json.dumps(event), json.dumps(payload["result"]), delivery))
    return {"value": None}


def _child(conn: Any, session_id: str, payload: Any, *, execution_id: str) -> dict[str, Any]:
    _shape(payload, {"delegation_id", "entry"})
    row = _owned(conn, session_id, execution_id, payload["delegation_id"])
    entry = payload["entry"]
    if not isinstance(entry, dict) or type(entry.get("task_index")) is not int or entry["task_index"] < 0:
        raise AuthorityRefusal("invalid_params")
    if row["state"] != "running":
        return {"value": None}
    previous = json.loads(row["result_text"] or "{}")
    results = [item for item in previous.get("results", []) if item.get("task_index") != entry["task_index"]]
    results.append(entry)
    conn.execute(_PARTIAL, (payload["delegation_id"], json.dumps({"results": results, "partial": True}), time.time()))
    return {"value": None}


def _read(conn: Any, session_id: str, payload: Any, *, execution_id: str) -> dict[str, Any]:
    _shape(payload, {"delegation_id"})
    row = _owned(conn, session_id, execution_id, payload["delegation_id"])
    return {"value": {
        "delegation_id": payload["delegation_id"], "origin_session": row["origin_route"], "state": row["state"],
        "dispatched_at": row["dispatched_at"], "completed_at": row["completed_at"],
        "delivery_state": row["delivery_state"], "delivery_attempts": row["delivery_attempts"],
        "origin_session_id": row["origin_session_id"],
        "result": json.loads(row["result_text"]) if row["result_text"] else None,
    }}


def _claim(conn: Any, session_id: str, payload: Any, *, execution_id: str) -> dict[str, Any]:
    _shape(payload, {"delegation_id", "claim_id"})
    row = _owned(conn, session_id, execution_id, payload["delegation_id"])
    _text(payload["claim_id"])
    if row["state"] == "running":
        return {"value": False}
    # Each claim spends one attempt; with none left the delivery is dropped.
    return {"value": bool(claim_pending_delivery(conn, payload["delegation_id"], payload["claim_id"], time.time()))}


def _delivery(conn: Any, session_id: str, payload: Any, *, execution_id: str, action: str) -> dict[str, Any]:
    _shape(payload, {"delegation_id", "claim_id"})
    _owned(conn, session_id, execution_id, payload["delegation_id"])
    _text(payload["claim_id"])
    params: tuple[Any, ...] = (payload["delegation_id"], payload["claim_id"], time.time())
    if action == "release":
        params += (DELEGATION_MAX_DELIVERY_ATTEMPTS,)
    return {"value": conn.execute(_DELIVERY[action], params).rowcount == 1}


def _unscheduled(conn: Any, session_id: str, payload: Any, *, execution_id: str) -> dict[str, Any]:
    _shape(payload, {"delegation_id"})
    row = _owned(conn, session_id, execution_id, payload["delegation_id"])
    if row["state"] != "running" or row["result_text"] is not None:
        raise AuthorityRefusal("admission_conflict")
    conn.execute(_WITHDRAW, (payload["delegation_id"],))
    return {"value": None}


_BODIES: dict[str, Callable[..., dict[str, Any]]] = {
    "complete": _complete, "child": _child, "read": _read, "claim": _claim, "unscheduled": _unscheduled,
    **{action: (lambda conn, sid, payload, *, execution_id, action=action:
                _delivery(conn, sid, payload, execution_id=execution_id, action=action)) for action in _DELIVERY},
}

#: Every ``delegation.*`` operation of the receipt stream.
DELEGATION_OPERATIONS = frozenset({"delegation.dispatch", *("delegation." + name for name in _BODIES)})


def delegation_handler(operation: str, *, execution_id: Any, worker_pid: Any, worker_birth: Any,
                       owner_started_at: Optional[int], probe_refused: Optional[str]) -> Handler:
    """The handler of one ``delegation.*`` operation, bound to the verified worker process; the identity is checked
    here, before the receipt (``invalid_params`` for an execution id outside the text bound, a pid that is not a
    positive int or a birth that is not a finite non-negative number, and for an unknown operation)."""
    _text(execution_id)
    if type(worker_pid) is not int or worker_pid <= 0:
        raise AuthorityRefusal("invalid_params")
    _number(worker_birth)
    if not isinstance(operation, str) or operation not in DELEGATION_OPERATIONS:
        raise AuthorityRefusal("invalid_params")
    name = operation.removeprefix("delegation.")
    if name == "dispatch":
        return lambda holder, conn, sid, payload: _dispatch(
            conn, sid, payload, execution_id=execution_id, worker_pid=worker_pid, owner_started_at=owner_started_at,
            probe_refused=probe_refused)
    body = _BODIES[name]
    return lambda holder, conn, sid, payload: body(conn, sid, payload, execution_id=execution_id)


def pending_event(conn: Any, *, session_id: str, execution_id: str, delegation_id: Any) -> Optional[Mapping[str, Any]]:
    """The stored event of the execution's delegation while its delivery is pending, else None (ownership first)."""
    row = _owned(conn, session_id, execution_id, delegation_id)
    if row["delivery_state"] != "pending" or row["event_text"] is None:
        return None
    return json.loads(row["event_text"])  # type: ignore[no-any-return]
