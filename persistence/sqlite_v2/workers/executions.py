"""``WorkerExecutionRepository`` on sqlite-v2 and its six sibling worker protocols on one object, registered as the
store's ``worker_executions``.

Each receipted verb builds its operation's wire payload from its typed parameters and runs the one receipt
transaction of :mod:`._core`; a verb whose payload carries open keyword keys checks that key set before the store. The
execution lifecycle (register, adopt, the admission reservation and its loss) runs its own write; the receipted
operations of this module are ``execution.finish``, ``usage.main``, ``usage.auxiliary`` and ``child.reserve``, the
lease operations live in :mod:`._leases` and the ledger in :mod:`._delegations`. The session, transcript and
compression operations are looked up in the same operation registry by name.

Usage lands on the ``usage`` ledger of the addressed session: ``usage.main`` appends a ``call`` entry
(``absolute`` an ``absolute`` baseline, which keeps the session's actual cost when the report carries none). Only a
report with usage (tokens, calls or an estimated cost) names a route; a main-loop report falls back to the session's
current model and provider for each one it leaves empty and to its current base URL and mode (the newest ``route``
entry, or call naming one) for each it leaves out. ``usage.auxiliary`` appends an ``aux`` entry under its task. A
clock the report carries is stored on ``session_runtime`` with the owner's context generation stamped in.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import secrets
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Unpack, cast

from persistence import AuthorityRefusal, CompressionPublishRefused
from persistence.authority.admissions import AdmissionId
from persistence.authority.vocabulary import OwnerRule, admission_fingerprint
from persistence.conversation.messages import ConversationPeer
from persistence.conversation.sessions import NewSession, SessionLifecycleStatus, SessionLineageKind, TitleSource
from persistence.core.fences import AuthorityEpoch, ExecutionGeneration
from persistence.core.identity import JsonValue, MessageId, SessionId
from persistence.workers.compaction import (
    WorkerArchiveResult, WorkerCompaction, WorkerCompressionPublication, WorkerPublishResult,
)
from persistence.workers.compression import WorkerCooldown, WorkerCooldownSnapshot
from persistence.workers.compression_reads import WorkerLineageView
from persistence.workers.delegations import (
    WorkerDelegationChild, WorkerDelegationClaim, WorkerDelegationCompletion, WorkerDelegationDispatch,
    WorkerDelegationPayload, WorkerDelegationView, delegation_payload,
)
from persistence.workers.executions import (
    UNVERIFIED_CHECK_OFFSETS_S, AdmissionWorkerScope, ChildExecution, ChildReservation, DetachedHoldVerdict,
    DetachedWorkerHold, DetachedWorkerReservation, WorkerAuxiliaryUsage, WorkerExecutionId, WorkerExecutionRecord,
    WorkerKind, WorkerMainUsage, WorkerStatus, WorkerTurnLease,
)
from persistence.workers.receipts import WorkerToolDispatch
from persistence.workers.sessions import (
    RowAnnotation, ToolPin, TranscriptAppendOptions, WorkerActivity, WorkerAppendResult, WorkerBillingRoute,
    WorkerMessage, WorkerSessionCreate, WorkerTitleResult,
)
from persistence.workers.vocabulary import CHILD_SEPARATOR
from session_rules.legacy_local import same_owner
from session_rules.session_ids import new_session_id
from session_rules.surfaces import created_surface

from .. import sql_registry
from .._backend import register_repository
from ..authority._admissions_rows import sync_turn_clock
from ..conversation._session_writes import FACETS, append_prefix, create_in_txn
from ..conversation.lineage import stamp_ancestors
from ..conversation.usage import _CLOCK_SET, _GENERATION, _PREFIX_FACETS, LEDGER_COST, SESSION_FACTS
from ..housekeeping.projections_maint import _BUMP_FIRST_USAGE_MODEL, bump_session_projection_revision
from ..housekeeping.state_meta import _GET as _META_GET
from ..housekeeping.state_meta import _SET as _META_SET
from . import _core
from . import _leases
from . import _session
from ._core import (
    ADMISSION_WORKER_PREFIX, PAGE_READ, PERSIST_OPERATIONS, Run, apply_receipt, assignment, bump_revision, check_epoch,
    descendant_range, lineage_states, physical_target, read_run, register_operation, registered_handler,
    resolve_target, retire, runtime_lineage, secret_digest, text, wire_result,
)
from ._delegations import delegation_handler, pending_event

__all__ = ["SQLiteV2WorkerExecutionRepository"]

_MAIN_USAGE_KEYS = WorkerMainUsage.__required_keys__ | WorkerMainUsage.__optional_keys__
_AUXILIARY_USAGE_KEYS = WorkerAuxiliaryUsage.__required_keys__ | WorkerAuxiliaryUsage.__optional_keys__
_CREATE_KEYS = WorkerSessionCreate.__required_keys__ | WorkerSessionCreate.__optional_keys__
_APPEND_OPTION_KEYS = TranscriptAppendOptions.__required_keys__ | TranscriptAppendOptions.__optional_keys__
_KINDS = frozenset(kind.value for kind in WorkerKind)
_COUNTERS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
             "api_call_count")
_COSTS = ("estimated_cost_usd", "actual_cost_usd")

_INSERT_RUN = sql_registry.declare(
    "workers.exec.insert", "hot write",
    """INSERT INTO runs AS r (id, kind, session_id, origin_turn_id, status, owner_epoch, generation, adoption_digest,
           created_at, updated_at)
       VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?9)""",
)
_ADOPT_RUN = sql_registry.declare(
    "workers.exec.adopt", "hot write",
    "UPDATE runs AS r SET owner_epoch = ?2, status = 'running', updated_at = ?3 WHERE r.id = ?1",
)
# The started or unknown admissions an adoption carries along: those of the session at the execution's generation and
# owner epoch, and every member of the execution the worker was reserved for (a grouped claim's head and siblings share
# its session, owner epoch and generation), with the session each belongs to.
_LINKED_TURNS = sql_registry.declare(
    "workers.exec.linked_turns", "hot read",
    """SELECT t.id, t.session_id FROM turns t INDEXED BY p1_turns_live_cover
       WHERE t.session_id = ?1 AND t.status != 'terminal' AND t.status IN ('started', 'unknown')
         AND t.generation = ?2 AND t.owner_epoch = ?3
       UNION ALL
       SELECT m.id, m.session_id FROM turns o CROSS JOIN turns m INDEXED BY p1_turns_live_cover ON m.session_id = o.session_id
       WHERE o.id = ?4 AND o.status IN ('started', 'unknown') AND o.generation = ?2 AND o.owner_epoch = ?3
         AND m.status != 'terminal' AND m.status IN ('started', 'unknown') AND m.generation = ?2 AND m.owner_epoch = ?3""",
)
_ADOPT_TURN = sql_registry.declare(
    "workers.exec.adopt_turn", "hot write",
    """UPDATE turns AS t SET owner_epoch = ?2, status = 'started'
       WHERE t.id = ?1 AND t.generation = ?3 AND t.owner_epoch = ?4 AND t.status IN ('started', 'unknown')""",
)
_TURN = sql_registry.declare(
    "workers.exec.turn", "hot read",
    "SELECT t.session_id, t.status, t.owner_epoch, t.generation, t.principal_id FROM turns t WHERE t.id = ?1",
)
_TURN_TOMBSTONE = sql_registry.declare(
    "workers.exec.turn_tombstone", "hot read",
    "SELECT 1 FROM receipts k WHERE k.key = 'turn_tombstone:' || ?1 AND k.kind = 'turn_tombstone'",
)
# Every started member of a lost worker's execution (a grouped claim's head and siblings: one session, owner epoch and
# generation) goes unknown.
_LOSE_TURN = sql_registry.declare(
    "workers.exec.lose_turn", "hot write",
    """UPDATE turns AS t SET status = 'unknown'
       WHERE t.session_id = ?1 AND t.status != 'terminal' AND t.status = 'started' AND t.owner_epoch = ?2
         AND t.generation = ?3""")
_LIVE_ON = sql_registry.declare(
    "workers.exec.live_on", "hot read",
    "SELECT 1 FROM runs r INDEXED BY runs_session_status WHERE r.session_id = ?1 AND r.status != 'terminal' LIMIT 1",
)
_SET_GENERATION = sql_registry.declare(
    "workers.exec.set_generation", "hot write",
    """INSERT INTO leases AS l (session_id, resource, generation) VALUES (?1, 'turn', ?2)
       ON CONFLICT(session_id, resource) DO UPDATE SET generation = excluded.generation""",
)
_LIVE_CHILDREN = sql_registry.declare(
    "workers.exec.live_children", "hot read",
    """SELECT COUNT(*) FROM runs r
       WHERE r.id >= ?1 AND r.id < ?2 AND instr(substr(r.id, ?3), '/') = 0 AND r.status != 'terminal'""",
)
_PARENT_PROFILE = sql_registry.declare(
    "workers.exec.parent_profile", "hot read", "SELECT o.profile_name FROM session_origins o WHERE o.session_id = ?1")
# The newest main-loop billing field of ``s`` a route entry set, or a call named.
_ROUTE_FIELD = """(SELECT u.{col} FROM usage u WHERE u.session_id = s.id AND u.task = '' AND u.billing_provider IS NOT NULL
      AND (u.entry = 'route' OR (u.entry = 'call' AND u.{col} IS NOT NULL)) ORDER BY u.id DESC LIMIT 1)"""
_ROUTE_FACTS = sql_registry.declare(
    "workers.exec.route_facts", "hot read",
    f"""SELECT {SESSION_FACTS['model']}, {SESSION_FACTS['billing_provider']},
           {_ROUTE_FIELD.format(col='billing_base_url')}, {_ROUTE_FIELD.format(col='billing_mode')},
           {LEDGER_COST.format(agg='SUM', col='actual_cost_usd')}
       FROM sessions s WHERE s.id = ?1""",
    reason="one session's facts: a backward walk of its prefix entries and of its usage_session range to the newest "
           "row naming each field, and its ledger since the latest baseline (O(session usage rows))",
    expect="usage_session (session_id=?)",
)
_USAGE_ROW = sql_registry.declare(
    "workers.exec.usage", "hot write",
    """INSERT INTO usage AS u (session_id, entry, at, model, billing_provider, billing_base_url, billing_mode, task,
           api_calls, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens,
           estimated_cost_usd, actual_cost_usd, cost_status, cost_source, pricing_version)
       VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)""",
)
_STAMP_SURFACE = sql_registry.declare(
    "workers.exec.stamp_surface", "hot write",
    """UPDATE session_origins AS o SET created_source = ?2, updated_at = ?3
       WHERE o.session_id = ?1 AND COALESCE(o.created_source, '') IN ('', 'unknown', 'local')""",
)
# Every ``tool.dispatch`` receipt of the executions now on a session, by execution then sequence.
_TOOL_DISPATCHES = sql_registry.declare(
    "workers.exec.tool_dispatches", "hot read",
    """SELECT r.id, rr.sequence, rr.result_text, r.generation FROM runs r INDEXED BY runs_session_status
         JOIN run_receipts rr ON rr.run_id = r.id
       WHERE r.session_id = ?1 AND rr.result_text IS NOT NULL AND json_valid(rr.result_text)
         AND json_type(rr.result_text, '$.tool_dispatch') = 'object'
       ORDER BY r.id, rr.sequence""",
    reason="one session's executions (a runs_session_status range) and each one's receipts (a primary-key range); "
           "the sort is over those rows",
    expect="runs_session_status (session_id=?)",
)


def _key_set(keys: Any, allowed: frozenset[str], required: frozenset[str] = frozenset()) -> None:
    """A keyword payload's key set, checked before the store."""
    if set(keys) - allowed or required - set(keys):
        raise AuthorityRefusal("invalid_params")


def _record(run: Run) -> WorkerExecutionRecord:
    public = run.public()
    return WorkerExecutionRecord(
        execution_id=WorkerExecutionId(public["execution_id"]), session_id=SessionId(public["session_id"]),
        kind=WorkerKind(public["kind"]), owner_epoch=AuthorityEpoch(public["owner_epoch"]),
        generation=ExecutionGeneration(public["generation"]), status=WorkerStatus(public["status"]),
        last_sequence=public["last_sequence"],
    )


def _messages(messages: Sequence[Any]) -> list[Any]:
    return [dict(message) if isinstance(message, Mapping) else message for message in messages]


def _annotations(result: Mapping[str, Any]) -> tuple[RowAnnotation, ...]:
    return tuple(RowAnnotation.from_wire(annotation) for annotation in result["annotations"])


def _tool_dispatch_record(row: Mapping[str, Any]) -> WorkerToolDispatch:
    return WorkerToolDispatch(
        execution_id=WorkerExecutionId(row["execution_id"]), session_id=SessionId(row["session_id"]),
        generation=ExecutionGeneration(row["generation"]), sequence=row["sequence"], tool_call_id=row["tool_call_id"],
        tool_name=row["tool_name"], dispatched_at=row["dispatched_at"])


def _insert_run(conn: Any, execution_id: str, kind: str, session_id: str, status: str, epoch: int, generation: int,
                digest: str, *, origin_turn_id: Optional[str] = None) -> None:
    conn.execute(_INSERT_RUN, (execution_id, kind, session_id, origin_turn_id, status, epoch, generation, digest,
                               time.time()))


def _turn(conn: Any, admission_id: Any) -> dict[str, Any]:
    """The admission's row (``status`` ``terminal`` for a retired tombstone); ``not_found`` without either."""
    row = conn.execute(_TURN, (admission_id,)).fetchone() if isinstance(admission_id, str) else None
    if row is not None:
        return dict(zip(("session_id", "status", "owner_epoch", "generation", "principal_id"), row))
    if isinstance(admission_id, str) and conn.execute(_TURN_TOMBSTONE, (admission_id,)).fetchone() is not None:
        return {"session_id": None, "status": "terminal", "owner_epoch": None, "generation": None, "principal_id": None}
    raise AuthorityRefusal("not_found")


# ── the receipted operations of this module ──────────────────────────────────


def _finish(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    if payload:
        raise AuthorityRefusal("invalid_params")
    return {"status": "terminal"}


def _tool_dispatch(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    """Writes nothing: the receipt the transaction stores is the evidence ``tool_dispatches`` reads."""
    if not isinstance(payload, dict) or set(payload) != {"tool_call_id", "tool_name"}:
        raise AuthorityRefusal("invalid_params")
    return {"tool_dispatch": {"session_id": session_id, "tool_call_id": text(payload["tool_call_id"]),
                              "tool_name": text(payload["tool_name"]), "dispatched_at": time.time()}}


def _checked_usage(payload: Mapping[str, Any], allowed: frozenset[str]) -> None:
    """The report's keys within ``allowed`` and each value in its bounds, else ``invalid_params``."""
    if set(payload) - allowed:
        raise AuthorityRefusal("invalid_params")
    for key, value in payload.items():
        if key in _COUNTERS:
            valid = type(value) is int and 0 <= value <= 2**53
        elif key in _COSTS:
            valid = value is None or (type(value) in (int, float) and 0 <= value <= 1e12)
        elif key == "absolute":
            valid = type(value) is bool
        else:
            valid = value is None or (isinstance(value, str) and len(value) <= 4096)
        if not valid:
            raise AuthorityRefusal("invalid_params")


def _stamped_clock(conn: Any, session_id: str, clock: str) -> str:
    """The clock with the owner's durable context generation stamped in when it decodes to a JSON object."""
    try:
        event = json.loads(clock)
    except ValueError:
        return clock
    if not isinstance(event, dict):
        return clock
    event["generation"] = int(conn.execute(_GENERATION, (session_id,)).fetchone()[0])
    return json.dumps(event, separators=(",", ":"))


def _target(conn: Any, addressed: str) -> str:
    """The session usage of ``addressed`` lands on."""
    target = resolve_target(conn, addressed)
    if target is None:
        raise AuthorityRefusal("not_found")
    return target[0]


def _name_serving_model(conn: Any, sid: str, model: str) -> None:
    """The first accounted call names the model that served it (a fallback, when the configured one failed), as the
    queued path does."""
    found = conn.execute(_PREFIX_FACETS, (sid,)).fetchone()
    if found is None or found[FACETS.index("model")] in (None, model):
        return
    append_prefix(conn, sid, None, {**dict(zip(FACETS, found)), "model": model}, "model",
                  known=dict(zip(("system_prompt", "tools_json"), found[len(FACETS):])))


def _usage_main(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    raw_source = payload.get("source")
    source = raw_source if isinstance(raw_source, str) else None
    usage = {key: value for key, value in payload.items() if key != "source"}
    _checked_usage(usage, _MAIN_USAGE_KEYS - {"source"})
    absolute, task = bool(usage.get("absolute")), usage.get("task") or ""
    counts = [int(usage.get(key) or 0) for key in _COUNTERS]
    has_usage = any(counts) or bool(usage.get("estimated_cost_usd"))
    model, provider, base_url, mode = (usage.get(key) if has_usage else None for key in (
        "model", "billing_provider", "billing_base_url", "billing_mode"))
    actual = usage.get("actual_cost_usd")
    sid = _target(conn, session_id)
    inherit = has_usage and not task and not (model and provider and base_url is not None and mode is not None)
    if inherit or (absolute and actual is None):
        facts = conn.execute(_ROUTE_FACTS, (sid,)).fetchone()
        if inherit:
            model, provider = model or facts[0], provider or facts[1]
            base_url = facts[2] if base_url is None else base_url
            mode = facts[3] if mode is None else mode
        if absolute and actual is None:
            actual = facts[4]
    row = conn.execute(_USAGE_ROW, (sid, "absolute" if absolute else "call", time.time(), model, provider,
                                    base_url, mode, task, counts[5], *counts[:5], usage.get("estimated_cost_usd"),
                                    actual, usage.get("cost_status"), usage.get("cost_source"),
                                    usage.get("pricing_version")))
    if (model is not None and not task and conn.execute(_BUMP_FIRST_USAGE_MODEL, (sid, row.lastrowid)).rowcount
            and not absolute and usage.get("model") and usage.get("billing_provider")):
        _name_serving_model(conn, sid, model)                        # the session's first call with a model
    if usage.get("prompt_cache_clock") is not None:
        conn.execute(_CLOCK_SET, (session_id, _stamped_clock(conn, session_id, usage["prompt_cache_clock"]),
                                  time.time()))
    surfaced = created_surface(source)
    if surfaced and conn.execute(_STAMP_SURFACE, (sid, surfaced, time.time())).rowcount:
        bump_session_projection_revision(conn)
        stamp_ancestors(conn, sid)
    return {"value": None}


def _usage_auxiliary(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    _checked_usage(payload, _AUXILIARY_USAGE_KEYS | {"task"})
    if not payload.get("task"):
        raise AuthorityRefusal("invalid_params")
    counts = [int(payload.get(key) or 0) for key in _COUNTERS[:5]]
    calls = payload.get("api_call_count", 1)
    sid = _target(conn, session_id)
    conn.execute(_USAGE_ROW, (sid, "aux", time.time(), payload.get("model") or "unknown",
                              payload.get("billing_provider") or "", payload.get("billing_base_url") or "", "",
                              payload["task"], calls, *counts, payload.get("estimated_cost_usd"), None, None, None,
                              None))
    return {"value": None}


for _name, _handler in {**_leases.HANDLERS, **_session.HANDLERS, "execution.finish": _finish,
                       "tool.dispatch": _tool_dispatch, "usage.main": _usage_main, "usage.auxiliary": _usage_auxiliary}.items():
    register_operation(_name, _handler)


def _reserve_child_body(conn: Any, session_id: str, payload: Any, *, epoch: int, execution_id: str,
                        identity: Mapping[str, Any], principal: str, limits: tuple[int, int],
                        refused_code: Optional[str]) -> dict[str, Any]:
    """``child.reserve``: a new subagent session and a running child execution under this one, within the depth and
    live-children limits (a refusal is a committed receipt, not an error)."""
    secret = payload.get("secret") if isinstance(payload, dict) else None
    if set(payload) != {"secret"} or not isinstance(secret, str) or not 16 <= len(secret) <= 256:
        raise AuthorityRefusal("invalid_params")
    max_children, max_depth = limits
    prefix = execution_id + CHILD_SEPARATOR
    low, high = descendant_range(execution_id)
    live = conn.execute(_LIVE_CHILDREN, (low, high, len(prefix) + 1)).fetchone()[0]
    if refused_code is None and prefix.count(CHILD_SEPARATOR) > max_depth:
        refused_code = "delegation_depth_exceeded"
    if refused_code is None and live >= max_children:
        refused_code = "delegation_capacity"
    if refused_code is not None:
        return {"refused": refused_code}
    parent = conn.execute(_PARENT_PROFILE, (session_id,)).fetchone()
    child_sid, child_eid = new_session_id(), prefix + secrets.token_hex(8)
    create_in_txn(conn, NewSession(session_id=SessionId(child_sid), source="subagent",
                                   parent_session_id=SessionId(session_id),
                                   lineage_kind=SessionLineageKind.DELEGATE,
                                   profile_name=parent[0] if parent else None),
                  own_profile=None, now=time.time())
    scope = dict(identity, session_id=child_sid, execution_id=child_eid, generation=0, secret=secret)
    claim = admission_fingerprint(canonical_target=child_sid, payload=scope | {"principal": principal})
    _insert_run(conn, child_eid, "child", child_sid, "running", epoch, 0, secret_digest(claim))
    return {"child": {"session_id": child_sid, "execution_id": child_eid, "generation": 0}}


# ── detached workers ─────────────────────────────────────────────────────────
#
# A worker reserved with ``detach_socket`` may outlive its owner: the reservation's identity and listener (never its
# secret) are declared in ``state_meta`` under ``gateway.detached_worker.v1.<execution_id>``. A declaration is linked
# while its admission is ``started`` at its generation and owner epoch and the run it reserved is that admission's
# compute run, on the session it was declared on (or moved from by a publication), at the generations both sessions
# still hold. A lost worker whose liveness cannot be proven is held instead of retired
# (``gateway.detached_worker_hold.v1.<execution_id>``, linked while its admission is ``unknown``); a hold's re-checks
# promote it back to a reservation under the current epoch, or release it once the worker is proven gone. Boot recovery
# (``transfer_detached_workers``, called from the admissions' recover) carries verified survivors to the new epoch.

DETACHED_RECORD_PREFIX = "gateway.detached_worker.v1."
DETACHED_HOLD_PREFIX = "gateway.detached_worker_hold.v1."
_UNVERIFIED_CHECK_WINDOW_S = UNVERIFIED_CHECK_OFFSETS_S[-1]
_RESERVATION_KEYS = ("admission_id", "execution_id", "session_id", "generation", "pid", "birth", "socket")
# Stored, never returned: on Linux ``birth`` is a boot-relative start tick, so the boot it was read in is part of the
# worker's identity (a reused pid can carry the same tick after a reboot).
_RECORD_KEYS = frozenset(_RESERVATION_KEYS) | {"boot_id"}
_HOLD_KEYS = _RECORD_KEYS | {"target_session_id", "first_detected_at", "check_deadline_at"}
# A Stop accepted for the held generation rides the hold, and the reservation it is promoted to, across a restart.
_STOP_KEY = "stop_generation"

# The admission and run a declaration names, with the admission's owner epoch and session and the run's status.
_DETACHED_LINK = sql_registry.declare(
    "workers.exec.detached.link", "hot read",
    """SELECT t.owner_epoch, t.session_id, r.status FROM runs r CROSS JOIN turns t ON t.id = r.origin_turn_id
       WHERE r.id = ?1 AND t.id = ?2 AND t.generation = ?3 AND t.status = +?4 AND r.kind = 'compute'
         AND r.generation = t.generation AND r.owner_epoch = t.owner_epoch AND ?5 IN (r.session_id, r.origin_session_id)
         AND COALESCE((SELECT l.generation FROM leases l WHERE l.session_id = r.session_id AND l.resource = 'turn'), 0)
             = r.generation
         AND COALESCE((SELECT l.generation FROM leases l WHERE l.session_id = t.session_id AND l.resource = 'turn'), 0)
             = t.generation""",
)
_DETACHED_RANGE = sql_registry.declare(
    "workers.exec.detached.range", "hot read",
    "SELECT m.key, m.value FROM state_meta m INDEXED BY sqlite_autoindex_state_meta_1 WHERE m.key >= ?1 AND m.key < ?2")
_DETACHED_DELETE = sql_registry.declare(
    "workers.exec.detached.delete", "hot write", "DELETE FROM state_meta AS m WHERE m.key = ?1")
_MEMBERS_HEAD = sql_registry.declare(
    "workers.exec.detached.head", "hot read",
    "SELECT t.session_id, t.generation FROM turns t WHERE t.id = ?1 AND t.status = ?2 AND t.owner_epoch = ?3")
# Every member of an execution (a grouped claim's head and siblings) starts under the new epoch.
_MEMBERS_MOVE = sql_registry.declare(
    "workers.exec.detached.move_members", "hot write",
    """UPDATE turns AS t SET status = 'started', owner_epoch = ?5
       WHERE t.session_id = ?1 AND t.status != 'terminal' AND t.status = +?2 AND t.owner_epoch = ?3 AND t.generation = ?4""",
)
_RUN_EPOCH = sql_registry.declare(
    "workers.exec.detached.run_epoch", "hot write",
    """UPDATE runs AS r SET owner_epoch = ?2, status = COALESCE(?4, r.status), updated_at = ?5
       WHERE r.id = ?1 AND r.owner_epoch = ?3""",
)
_CHILDREN_EPOCH = sql_registry.declare(
    "workers.exec.detached.children_epoch", "hot write",
    """UPDATE runs AS r SET owner_epoch = ?3, status = CASE WHEN ?5 AND r.status = 'unknown' THEN 'running'
                                                            ELSE r.status END, updated_at = ?6
       WHERE r.id >= ?1 AND r.id < ?2 AND r.kind = 'child' AND r.owner_epoch = ?4""",
)
_HOLD_RUN = sql_registry.declare(
    "workers.exec.detached.hold_run", "hot write",
    "UPDATE runs AS r SET status = 'unknown', updated_at = ?2 WHERE r.id = ?1 AND r.status IN ('registered', 'running')",
)
_HOLD_CHILDREN = sql_registry.declare(
    "workers.exec.detached.hold_children", "hot write",
    """UPDATE runs AS r SET status = 'unknown', updated_at = ?3
       WHERE r.id >= ?1 AND r.id < ?2 AND r.status IN ('registered', 'running')""",
)


def _valid_record(key: str, prefix: str, record: Any, expected: frozenset[str]) -> Optional[str]:
    """The execution id a well-formed declaration or hold under ``key`` names, else None."""
    if not isinstance(record, dict) or set(record) - {_STOP_KEY} != expected:
        return None
    if _STOP_KEY in record and type(record[_STOP_KEY]) is not int:
        return None
    if (type(record["pid"]) is not int or record["pid"] <= 0
            or type(record["birth"]) not in (int, float) or not math.isfinite(record["birth"])):
        return None
    if record["boot_id"] is not None and not isinstance(record["boot_id"], str):
        return None
    if type(record["generation"]) is not int or not all(
            isinstance(record[field], str) and record[field] for field in ("session_id", "socket", "admission_id")):
        return None
    execution_id = ADMISSION_WORKER_PREFIX + record["admission_id"]
    if record["execution_id"] != execution_id or key != prefix + execution_id:
        return None
    return execution_id


def _record_link(conn: Any, key: str, record: Any) -> Optional[tuple[Any, ...]]:
    """``(owner epoch, admission session, run status)`` of a linked declaration (a terminal run may still have a live
    producer waiting for its exact finish receipt), else None."""
    execution_id = _valid_record(key, DETACHED_RECORD_PREFIX, record, _RECORD_KEYS)
    if execution_id is None:
        return None
    link = conn.execute(_DETACHED_LINK, (execution_id, record["admission_id"], record["generation"], "started",
                                         record["session_id"])).fetchone()
    return link if link is not None and link[2] in ("registered", "running", "terminal") else None


def _hold_link(conn: Any, key: str, record: Any) -> Optional[tuple[Any, ...]]:
    """``(owner epoch, admission session, run status)`` of a linked hold, else None."""
    execution_id = _valid_record(key, DETACHED_HOLD_PREFIX, record, _HOLD_KEYS)
    if execution_id is None:
        return None
    if (not isinstance(record["target_session_id"], str) or not record["target_session_id"]
            or any(type(record[k]) not in (int, float) or not math.isfinite(record[k])
                   for k in ("first_detected_at", "check_deadline_at"))):
        return None
    link = conn.execute(_DETACHED_LINK, (execution_id, record["admission_id"], record["generation"], "unknown",
                                         record["session_id"])).fetchone()
    if link is None or link[1] != record["target_session_id"] or link[2] not in ("unknown", "terminal"):
        return None
    return link


def _worker_liveness(record: Mapping[str, Any]) -> Literal["alive", "dead", "unverified"]:
    """Verified alive, positively gone (exited, zombie, recycled, or declared in an earlier boot), or inconclusive.
    On Linux the birth is start ticks since boot, which repeat across reboots, so an unreadable boot id (at declaration
    or now) proves neither a reboot nor the same boot: a matching process is then only ``unverified``. Elsewhere the
    birth is the wall-clock create time, which identifies the incarnation alone."""
    import psutil
    from hermes_cli.process_identity import _live_boot_id, worker_birth
    pid, birth = record["pid"], record["birth"]
    if os.name != "posix" or pid == os.getpid():
        return "dead"
    recorded, current = record["boot_id"], _live_boot_id()
    if recorded and current and recorded != current:
        return "dead"
    boot_proven = bool(recorded and current) or not getattr(psutil, "LINUX", False)
    # One fresh retry for an unreadable process identity, never for a known exit or mismatch.
    for _ in range(2):
        try:
            proc = psutil.Process(pid)
            real_uid = proc.uids().real
            live_birth = worker_birth(proc)
            status = proc.status()
            running = proc.is_running()
        except psutil.NoSuchProcess:
            return "dead"
        except (psutil.Error, OSError):
            continue
        if status == psutil.STATUS_ZOMBIE or not running:
            return "dead"
        if real_uid != os.getuid() or live_birth != birth:
            return "dead"
        return "alive" if boot_proven else "unverified"
    return "unverified"


def _decoded(raw: Any) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def _records(conn: Any, prefix: str, linker: Callable[[Any, str, Any], Any]) -> list[tuple[str, Any, Any]]:
    rows = conn.execute(_DETACHED_RANGE, (prefix, prefix[:-1] + "/")).fetchall()
    return [(key, record, linker(conn, key, record)) for key, record in ((k, _decoded(v)) for k, v in rows)]


def _public(record: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key != "boot_id"}


def _stored(conn: Any, key: str) -> Any:
    row = conn.execute(_META_GET, (key,)).fetchone()
    return None if row is None else _decoded(row[0])


def clear_detached_reservation(conn: Any, execution_id: str) -> None:
    """Drop the execution's declaration and hold (any terminal transition but its own finish)."""
    conn.execute(_DETACHED_DELETE, (DETACHED_RECORD_PREFIX + execution_id,))
    conn.execute(_DETACHED_DELETE, (DETACHED_HOLD_PREFIX + execution_id,))


def detached_hold_for_admission(conn: Any, admission_id: str) -> Optional[dict[str, Any]]:
    """The active hold of ``admission_id``'s worker, or None (a held turn is not discardable)."""
    key = DETACHED_HOLD_PREFIX + ADMISSION_WORKER_PREFIX + str(admission_id)
    record = _stored(conn, key)
    return _public(record) if record is not None and _hold_link(conn, key, record) is not None else None


def held_root_execution_ids(conn: Any) -> frozenset[str]:
    """The executions a hold names: boot recovery keeps their children."""
    rows = conn.execute(_DETACHED_RANGE, (DETACHED_HOLD_PREFIX, DETACHED_HOLD_PREFIX[:-1] + "/")).fetchall()
    return frozenset(key[len(DETACHED_HOLD_PREFIX):] for key, _ in rows)


def _move_members(conn: Any, admission_id: str, epoch: int, old_epoch: int, status: str) -> bool:
    """Start every member of the admission's execution under ``epoch`` (a grouped claim runs its head and siblings on
    one worker at one generation; moving the head alone would leave the siblings fenced on the old epoch)."""
    head = conn.execute(_MEMBERS_HEAD, (admission_id, status, old_epoch)).fetchone()
    if head is None:
        return False
    conn.execute(_MEMBERS_MOVE, (head[0], status, old_epoch, head[1], epoch))
    sync_turn_clock(conn, head[0])      # a held turn found alive runs again, on its first clock (main 6e15c2a9328)
    return True


def _promote(conn: Any, epoch: int, key: str, record: Mapping[str, Any], old_epoch: int,
             worker_status: str) -> DetachedWorkerReservation:
    """A held worker proven alive becomes a reservation under ``epoch`` again, with its execution and children."""
    now = time.time()
    status = "terminal" if worker_status == "terminal" else "running"
    if (conn.execute(_RUN_EPOCH, (record["execution_id"], epoch, old_epoch, status, now)).rowcount != 1
            or not _move_members(conn, record["admission_id"], epoch, old_epoch, "unknown")):
        raise AuthorityRefusal("stale_generation")
    conn.execute(_CHILDREN_EPOCH, (*descendant_range(record["execution_id"]), epoch, old_epoch, True, now))
    stored = {k: record[k] for k in _RECORD_KEYS | {_STOP_KEY} if k in record}
    conn.execute(_META_SET, (DETACHED_RECORD_PREFIX + record["execution_id"], json.dumps(stored)))
    conn.execute(_DETACHED_DELETE, (key,))
    bump_revision(conn, record["target_session_id"])
    return cast(DetachedWorkerReservation, _public(stored))


def _hold(conn: Any, key: str, record: Mapping[str, Any], target_session_id: str, now: float,
          stop_generation: Any = None) -> None:
    hold = dict(record, target_session_id=target_session_id, first_detected_at=now,
                check_deadline_at=now + _UNVERIFIED_CHECK_WINDOW_S)
    if type(stop_generation) is int and stop_generation == record["generation"]:
        hold[_STOP_KEY] = stop_generation
    conn.execute(_META_SET, (DETACHED_HOLD_PREFIX + record["execution_id"], json.dumps(hold)))
    conn.execute(_DETACHED_DELETE, (key,))


def _hold_unverified_loss(conn: Any, execution_id: str, *, require_exit: bool, stop_generation: Any) -> bool:
    """A lost detached worker this owner cannot inspect may still run: hold it (as boot recovery does) instead of
    retiring it. With ``require_exit`` a verifiably live worker is held too. True when held."""
    key = DETACHED_RECORD_PREFIX + execution_id
    record = _stored(conn, key)
    link = None if record is None else _record_link(conn, key, record)
    if link is None:
        return False
    verdict = _worker_liveness(record)
    if verdict == "dead" or (verdict == "alive" and not require_exit):
        return False
    now = time.time()
    _hold(conn, key, record, link[1], now, stop_generation)
    conn.execute(_HOLD_RUN, (execution_id, now))
    conn.execute(_HOLD_CHILDREN, (*descendant_range(execution_id), now))
    return True


def transfer_detached_workers(conn: Any, epoch: int) -> None:
    """Boot recovery's first step, on its write after the epoch rotated: carry verified survivors to ``epoch`` and hold
    unverified ones. A hold from an earlier restart is re-evaluated first, keeping its deadline."""
    for key, record, link in _records(conn, DETACHED_HOLD_PREFIX, _hold_link):
        if link is None:
            conn.execute(_DETACHED_DELETE, (key,))
            continue
        verdict = _worker_liveness(record)
        if verdict == "dead":
            conn.execute(_DETACHED_DELETE, (key,))
        elif verdict == "alive":
            _promote(conn, epoch, key, record, link[0], link[2])
    now = time.time()
    for key, record, link in _records(conn, DETACHED_RECORD_PREFIX, _record_link):
        if link is not None and link[0] == epoch:
            continue  # a repeated recovery keeps a current reservation
        if link is None or not 0 < link[0] < epoch:
            conn.execute(_DETACHED_DELETE, (key,))
            continue
        verdict = _worker_liveness(record)
        if verdict == "dead":
            conn.execute(_DETACHED_DELETE, (key,))
            continue
        if verdict == "unverified":
            _hold(conn, key, record, link[1], now)
            continue
        if (conn.execute(_RUN_EPOCH, (record["execution_id"], epoch, link[0], None, now)).rowcount != 1
                or not _move_members(conn, record["admission_id"], epoch, link[0], "started")):
            raise AuthorityRefusal("stale_generation")  # rolls the whole recovery back
        # Child ids encode their reserving ancestry: only the verified root's children move, terminal ones for exact
        # receipts, not writes.
        conn.execute(_CHILDREN_EPOCH, (*descendant_range(record["execution_id"]), epoch, link[0], False, now))


# ── the repository ───────────────────────────────────────────────────────────


class SQLiteV2WorkerExecutionRepository:
    """See ``persistence.workers.executions.WorkerExecutionRepository`` and its six sibling protocols."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def _persist(self, operation: str, payload: Any, *, epoch: Any, execution_id: Any, session_id: Any,
                 generation: Any, sequence: Any) -> Any:
        holder = self._store.holder()
        with _core.refused():
            if operation in _session.DRAINED_READS:
                holder.drain_usage()
            with _session.usage_flushes(holder.usage_buffer):
                result = apply_receipt(holder, epoch=epoch, execution_id=execution_id, session_id=session_id,
                                       generation=generation, sequence=sequence, operation=operation,
                                       payload=payload, handler=lambda h, conn, sid, body: registered_handler(
                                           operation)(h, conn, sid, body))
            if operation == "session.title":
                _session.stamp_title_candidate(holder, execution_id, sequence, result)
            return result

    def _value(self, operation: str, payload: Any, epoch: Any, execution_id: Any, session_id: Any, generation: Any,
               sequence: Any) -> Any:
        return self._persist(operation, payload, epoch=epoch, execution_id=execution_id, session_id=session_id,
                             generation=generation, sequence=sequence)["value"]

    def _receipt(self, operation: str, payload: Any, epoch: Any, execution_id: Any, session_id: Any, generation: Any,
                 sequence: Any, worker_pid: Any, worker_birth: Any, owner_started_at: Optional[int] = None,
                 probe_refused: Optional[str] = None) -> Any:
        with _core.refused():
            handler = delegation_handler(operation, execution_id=execution_id, worker_pid=worker_pid,
                                         worker_birth=worker_birth, owner_started_at=owner_started_at,
                                         probe_refused=probe_refused)
            return apply_receipt(self._store.holder(), epoch=epoch, execution_id=execution_id, session_id=session_id,
                                 generation=generation, sequence=sequence, operation=operation, payload=payload,
                                 handler=handler)

    def _ledger(self, operation: str, payload: Any, epoch: Any, execution_id: Any, session_id: Any, generation: Any,
                sequence: Any, worker_pid: Any, worker_birth: Any, owner_started_at: Optional[int] = None,
                probe_refused: Optional[str] = None) -> Any:
        return self._receipt(operation, payload, epoch, execution_id, session_id, generation, sequence, worker_pid,
                             worker_birth, owner_started_at, probe_refused)["value"]

    # ── WorkerExecutionRepository ─────────────────────────────────────────────

    def detached_reservations(self, *, epoch: AuthorityEpoch) -> tuple[DetachedWorkerReservation, ...]:
        with _core.refused(), self._store.holder().read() as conn:
            check_epoch(conn, epoch)
            return tuple(cast(DetachedWorkerReservation, _public(record))
                         for _, record, link in _records(conn, DETACHED_RECORD_PREFIX, _record_link)
                         if link is not None and link[0] == epoch)

    def detached_holds(self, *, epoch: AuthorityEpoch) -> tuple[DetachedWorkerHold, ...]:
        with _core.refused(), self._store.holder().read() as conn:
            check_epoch(conn, epoch)
            return tuple(cast(DetachedWorkerHold, _public(record))
                         for _, record, link in _records(conn, DETACHED_HOLD_PREFIX, _hold_link) if link is not None)

    def recheck_detached_hold(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId) -> DetachedHoldVerdict:
        # Re-verified outside the write (the process probe), then only a verified change commits.
        key = DETACHED_HOLD_PREFIX + str(execution_id)
        holder = self._store.holder()
        with _core.refused():
            with holder.read() as conn:
                check_epoch(conn, epoch)
                record = _stored(conn, key)
                if record is None or _hold_link(conn, key, record) is None:
                    return DetachedHoldVerdict(status="missing")
            verdict = _worker_liveness(record)
            now = time.time()

            def write(conn: Any) -> DetachedHoldVerdict:
                check_epoch(conn, epoch)
                live = _stored(conn, key)
                link = None if live is None else _hold_link(conn, key, live)
                if link is None:
                    conn.execute(_DETACHED_DELETE, (key,))
                    return DetachedHoldVerdict(status="missing")
                if verdict == "dead":
                    conn.execute(_DETACHED_DELETE, (key,))
                    return DetachedHoldVerdict(status="dead")
                if verdict == "alive":
                    reservation = _promote(conn, epoch, key, live, link[0], link[2])
                    return DetachedHoldVerdict(status="alive", reservation=reservation)
                return DetachedHoldVerdict(status="unverified",
                                           check_window_expired=now >= float(live["check_deadline_at"]))
            return holder.write(write)  # type: ignore[no-any-return]

    def record_hold_stop(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId,
                         generation: ExecutionGeneration) -> bool:
        key = DETACHED_HOLD_PREFIX + str(execution_id)

        def write(conn: Any) -> bool:
            check_epoch(conn, epoch)
            record = _stored(conn, key)
            link = None if record is None else _hold_link(conn, key, record)
            if link is None or link[0] != epoch or type(generation) is not int or record["generation"] != generation:
                return False
            if record.get(_STOP_KEY) != generation:
                conn.execute(_META_SET, (key, json.dumps(dict(record, **{_STOP_KEY: generation}))))
            return True
        with _core.refused():
            return bool(self._store.holder().write(write))

    def register(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, kind: WorkerKind, adoption_secret: str, require_idle: bool = False) -> WorkerExecutionRecord:
        with _core.refused():
            text(execution_id)
            text(session_id)
            kind_value = getattr(kind, "value", kind)
            if kind_value not in _KINDS:
                raise AuthorityRefusal("invalid_params")
            digest = secret_digest(adoption_secret)

            def write(conn: Any) -> Run:
                check_epoch(conn, epoch)
                target = resolve_target(conn, session_id)
                if target is None:
                    raise AuthorityRefusal("not_found")
                sid, current = target
                if type(generation) is not int or current != generation:
                    raise AuthorityRefusal("stale_generation")
                old = read_run(conn, execution_id)
                if old is not None:
                    if (old["session_id"], old["generation"], old["kind"], old["owner_epoch"],
                            old["adoption_digest"]) != (sid, generation, kind_value, epoch, digest):
                        raise AuthorityRefusal("admission_conflict")
                    return old
                turns, runs = lineage_states(conn, runtime_lineage(conn, sid))
                if require_idle and turns:
                    raise AuthorityRefusal("stale_generation")
                if runs:
                    raise AuthorityRefusal("stale_generation")
                if "unknown" in turns:
                    raise AuthorityRefusal("unknown_execution")
                _insert_run(conn, execution_id, kind_value, sid, "registered", epoch, generation, digest)
                return assignment(conn, execution_id, session_id, generation)
            return _record(self._store.holder().write(write))

    def adopt(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, adoption_secret: str) -> WorkerExecutionRecord:
        with _core.refused():
            digest = secret_digest(adoption_secret)

            def write(conn: Any) -> Run:
                check_epoch(conn, epoch)
                run = assignment(conn, execution_id, session_id, generation)
                if run["status"] == "terminal":
                    raise AuthorityRefusal("stale_generation")
                if not hmac.compare_digest(run["adoption_digest"], digest):
                    raise AuthorityRefusal("permission_denied")
                # An admission-reserved worker dies with the owner that reserved it: only its own epoch adopts it, so
                # a late handshake never re-arms an admission recovery already judged unknown.
                if run["id"].startswith(ADMISSION_WORKER_PREFIX) and run["owner_epoch"] != epoch:
                    raise AuthorityRefusal("stale_epoch")
                # Every member of the linked execution moves together (a grouped claim is one turn); rows of two
                # sessions conflict.
                linked = dict(conn.execute(_LINKED_TURNS, (session_id, generation, run["owner_epoch"],
                                                           run["origin_turn_id"])).fetchall())
                if len(set(linked.values())) > 1:
                    raise AuthorityRefusal("admission_conflict")
                for turn_id in sorted(linked):
                    if conn.execute(_ADOPT_TURN, (turn_id, epoch, generation, run["owner_epoch"])).rowcount != 1:
                        raise AuthorityRefusal("stale_generation")
                for target in set(linked.values()):
                    sync_turn_clock(conn, target)    # a turn recovery marked unknown runs again, on its first clock
                conn.execute(_ADOPT_RUN, (run["id"], epoch, time.time()))
                return assignment(conn, execution_id, session_id, generation)
            return _record(self._store.holder().write(write))

    def reserve_for_admission(self, *, epoch: AuthorityEpoch, admission_id: AdmissionId, principal_id: str, profile_id: str, pid: int, birth: float, secret: str,
                              owner: OwnerRule | None, worker_subject: str | None = None,
                              detach_socket: str | None = None) -> AdmissionWorkerScope:
        def write(conn: Any) -> dict[str, Any]:
            check_epoch(conn, epoch)
            admission = _turn(conn, admission_id)
            if admission["status"] != "started" or admission["owner_epoch"] != epoch:
                raise AuthorityRefusal("producer_not_started")
            if not same_owner(admission["principal_id"], principal_id, owner):
                raise AuthorityRefusal("permission_denied")
            logical, generation = admission["session_id"], admission["generation"]
            target = resolve_target(conn, logical)
            if target is None:
                raise AuthorityRefusal("not_found")
            if target[1] != generation:
                raise AuthorityRefusal("stale_generation")
            sid = physical_target(conn, logical)
            execution_id = ADMISSION_WORKER_PREFIX + admission_id
            if read_run(conn, execution_id) is not None:
                raise AuthorityRefusal("admission_conflict")
            if conn.execute(_LIVE_ON, (sid,)).fetchone() is not None:
                raise AuthorityRefusal("stale_generation")
            # The private worker fence follows its physical assignment; the admission keeps its logical owner and
            # names the worker through ``origin_turn_id``.
            if sid != logical:
                conn.execute(_SET_GENERATION, (sid, generation))
            scope = {"profile_id": profile_id, "session_id": sid, "execution_id": execution_id,
                     "generation": generation, "pid": pid, "birth": birth, "secret": secret}
            claim = admission_fingerprint(canonical_target=sid,
                                          payload=scope | {"principal": worker_subject or principal_id})
            _insert_run(conn, execution_id, "compute", sid, "registered", epoch, generation, secret_digest(claim),
                        origin_turn_id=str(admission_id))
            if detach_socket is not None:
                # The reservation's identity and listener, never its secret.
                from hermes_cli.process_identity import _live_boot_id
                record = {key: scope[key] for key in ("pid", "birth", "execution_id", "generation", "session_id")}
                record.update(admission_id=admission_id, socket=detach_socket, boot_id=_live_boot_id())
                conn.execute(_META_SET, (DETACHED_RECORD_PREFIX + execution_id, json.dumps(record)))
            return scope
        with _core.refused():
            scope = self._store.holder().write(write)
        return AdmissionWorkerScope(
            profile_id=scope["profile_id"], session_id=SessionId(scope["session_id"]),
            execution_id=WorkerExecutionId(scope["execution_id"]), generation=ExecutionGeneration(scope["generation"]),
            pid=scope["pid"], birth=scope["birth"], secret=scope["secret"], epoch=AuthorityEpoch(epoch))

    def lose_reservation(self, *, epoch: AuthorityEpoch, admission_id: AdmissionId, execution_id: WorkerExecutionId,
                         generation: ExecutionGeneration, require_exit: bool = False,
                         stop_generation: ExecutionGeneration | None = None) -> None:
        def write(conn: Any) -> None:
            check_epoch(conn, epoch)
            admission = _turn(conn, admission_id)
            if (admission["status"] != "started" or admission["owner_epoch"] != epoch
                    or admission["generation"] != generation):
                raise AuthorityRefusal("stale_generation")
            run = read_run(conn, execution_id)
            if run is None or run["generation"] != generation or run["owner_epoch"] != epoch:
                raise AuthorityRefusal("stale_generation")
            # A detached worker whose exit cannot be proven is held, not retired: its hold's re-checks decide.
            if not _hold_unverified_loss(conn, run["id"], require_exit=require_exit, stop_generation=stop_generation):
                retire(self._store.holder(), conn, run["id"], run["session_id"])
                clear_detached_reservation(conn, run["id"])
            conn.execute(_LOSE_TURN, (admission["session_id"], epoch, generation))
            sync_turn_clock(conn, admission["session_id"])           # a lost turn stops the clock (main 6e15c2a9328)
            bump_revision(conn, admission["session_id"])
        with _core.refused():
            self._store.holder().write(write)

    def reserve_child(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, secret: str | WorkerDelegationPayload, profile_id: str, pid: int, birth: float, principal: str, max_concurrent_children: int, max_spawn_depth: int, refused: str | None = None) -> ChildReservation:
        payload = secret.payload if isinstance(secret, WorkerDelegationPayload) else {"secret": secret}
        identity = {"profile_id": profile_id, "pid": pid, "birth": birth}

        def handler(holder: Any, conn: Any, sid: str, body: Any) -> dict[str, Any]:
            return _reserve_child_body(conn, sid, body, epoch=epoch, execution_id=str(execution_id),
                                       identity=identity, principal=principal,
                                       limits=(max_concurrent_children, max_spawn_depth), refused_code=refused)
        with _core.refused():
            result = apply_receipt(self._store.holder(), epoch=epoch, execution_id=execution_id,
                                   session_id=session_id, generation=generation, sequence=sequence,
                                   operation="child.reserve", payload=payload, handler=handler)
        child = result.get("child")
        if child is None:
            return ChildReservation(refused=result["refused"])
        return ChildReservation(child=ChildExecution(
            session_id=SessionId(child["session_id"]), execution_id=WorkerExecutionId(child["execution_id"]),
            generation=ExecutionGeneration(child["generation"])))

    def persist_operation(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, operation: str, payload: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        if not isinstance(operation, str) or (operation not in PERSIST_OPERATIONS and operation != PAGE_READ):
            raise AuthorityRefusal("invalid_params")
        try:
            # The worker wire's reply: a long annotation list travels as pages (``receipt.annotations``), never
            # inline, so the frame never grows with the batch. Typed in-process verbs get the result whole.
            return wire_result(self._persist(operation, payload, epoch=epoch, execution_id=execution_id,  # type: ignore[no-any-return]
                                             session_id=session_id, generation=generation, sequence=sequence),
                               operation)
        except RuntimeError as exc:
            # A publication's precondition refusals are plain RuntimeErrors; its typed refusals subclass it.
            if operation != "compression.publish" or type(exc) is not RuntimeError:
                raise
            raise CompressionPublishRefused(session_id, str(exc)) from exc

    def finish(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> None:
        self._persist("execution.finish", {}, epoch=epoch, execution_id=execution_id, session_id=session_id,
                      generation=generation, sequence=sequence)

    def record_usage(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, **usage: Unpack[WorkerMainUsage]) -> None:
        _key_set(usage, _MAIN_USAGE_KEYS)
        self._value("usage.main", dict(usage), epoch, execution_id, session_id, generation, sequence)

    def record_auxiliary_usage(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, task: str, **usage: Unpack[WorkerAuxiliaryUsage]) -> None:
        _key_set(usage, _AUXILIARY_USAGE_KEYS)
        self._value("usage.auxiliary", dict(usage, task=task), epoch, execution_id, session_id, generation, sequence)

    def acquire_turn_lease(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, lease: WorkerTurnLease) -> bool:
        payload = {"holder": lease.holder, "ttl_seconds": lease.ttl_seconds}
        return bool(self._value("turn.acquire", payload, epoch, execution_id, session_id, generation, sequence))

    def renew_turn_lease(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, lease: WorkerTurnLease) -> bool:
        payload = {"holder": lease.holder, "ttl_seconds": lease.ttl_seconds}
        return bool(self._value("turn.renew", payload, epoch, execution_id, session_id, generation, sequence))

    def cleanup_turn_lease(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, target_session_id: SessionId, holder: str) -> None:
        self._persist("turn.cleanup", {"target": target_session_id, "holder": holder}, epoch=epoch,
                      execution_id=execution_id, session_id=session_id, generation=generation, sequence=sequence)

    def verify_claim(self, *, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, adoption_secret: str) -> WorkerExecutionRecord:
        with _core.refused():
            return _record(_core.verify_claim(self._store.holder(), execution_id=execution_id, session_id=session_id,
                                              generation=generation, adoption_secret=adoption_secret))

    def execution_session(self, *, execution_id: WorkerExecutionId) -> SessionId | None:
        with _core.refused():
            found = _core.execution_session(self._store.holder(), execution_id)
        return None if found is None else SessionId(found)

    def has_live_worker(self) -> bool:
        with _core.refused():
            return _core.has_live_worker(self._store.holder())

    # ── WorkerSessionVerbs ────────────────────────────────────────────────────

    def set_session_title(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, title: str | None, source: TitleSource) -> WorkerTitleResult:
        result = self._persist("session.title", {"title": title, "source": getattr(source, "value", source)}, epoch=epoch,
                               execution_id=execution_id, session_id=session_id, generation=generation, sequence=sequence)
        return WorkerTitleResult(value=bool(result["value"]), error=result.get("error"),
                                 title_candidate=result.get("title_candidate"))

    def set_session_title_source(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, source: TitleSource) -> bool:
        return bool(self._value("session.title_source", {"source": getattr(source, "value", source)}, epoch,
                                execution_id, session_id, generation, sequence))

    def next_session_title(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, base_title: str) -> str:
        return str(self._value("session.next_title", {"base_title": base_title}, epoch, execution_id, session_id,
                               generation, sequence))

    def touch_session_activity(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, activity: WorkerActivity) -> None:
        payload = {"ts": activity.ts, "description": activity.description, "provenance": activity.provenance}
        if activity.turn_started_at is not None:       # sent only when set (main 6e15c2a9328)
            payload["turn_started_at"] = activity.turn_started_at
        self._value("session.activity", payload, epoch, execution_id, session_id, generation, sequence)

    def clear_session_activity(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> None:
        self._value("session.activity_clear", {}, epoch, execution_id, session_id, generation, sequence)

    def set_session_billing_route(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, route: WorkerBillingRoute) -> None:
        payload = {"provider": route.provider, "base_url": route.base_url, "billing_mode": route.billing_mode}
        self._value("session.billing_route", payload, epoch, execution_id, session_id, generation, sequence)

    def set_latest_user_api_content(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, content: JsonValue, api_content: str) -> int:
        return int(self._value("session.api_content", {"content": content, "api_content": api_content}, epoch,
                               execution_id, session_id, generation, sequence))

    def set_message_api_content(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, row_id: MessageId, content: JsonValue, api_content: str) -> int:
        payload = {"row_id": row_id, "content": content, "api_content": api_content}
        return int(self._value("session.message_api_content", payload, epoch, execution_id, session_id, generation,
                               sequence))

    def set_user_message_content(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, row_id: MessageId, content: JsonValue, display_metadata: Optional[Mapping[str, JsonValue]] = None) -> int:
        payload: dict[str, Any] = {"row_id": row_id, "content": content}
        if display_metadata is not None:
            payload["display_metadata"] = dict(display_metadata)
        return int(self._value("session.user_content", payload, epoch, execution_id, session_id, generation, sequence))

    def create_session(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, **fields: Unpack[WorkerSessionCreate]) -> SessionId:
        _key_set(fields, _CREATE_KEYS, frozenset({"source"}))
        return SessionId(self._value("session.create", dict(fields), epoch, execution_id, session_id, generation,
                                     sequence))

    def end_session(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, end_reason: str) -> None:
        self._value("session.end", {"end_reason": end_reason}, epoch, execution_id, session_id, generation, sequence)

    def session_lifecycle(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> SessionLifecycleStatus:
        return SessionLifecycleStatus(self._value("session.lifecycle", {}, epoch, execution_id, session_id, generation,
                                                  sequence))

    def set_session_system_prompt(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, system_prompt: str | None) -> None:
        self._value("session.prompt", {"system_prompt": system_prompt}, epoch, execution_id, session_id, generation,
                    sequence)

    def patch_session_sidecars(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, patch: Mapping[str, JsonValue]) -> None:
        payload = {"patch": dict(patch) if isinstance(patch, Mapping) else patch}
        self._value("session.sidecars", payload, epoch, execution_id, session_id, generation, sequence)

    def set_session_tool_pin(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, tool_pin: ToolPin | None) -> None:
        payload = {"tool_names": dict(tool_pin) if isinstance(tool_pin, Mapping) else tool_pin}
        self._value("session.tools", payload, epoch, execution_id, session_id, generation, sequence)

    def latest_conversation_role(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> str | None:
        return self._value("session.tail_role", {}, epoch, execution_id, session_id, generation, sequence)  # type: ignore[no-any-return]

    def message_role(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, row_id: int) -> str | None:
        return self._value("session.row_role", {"row_id": row_id}, epoch, execution_id, session_id, generation, sequence)  # type: ignore[no-any-return]

    def append_transcript(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, messages: Sequence[WorkerMessage], **options: Unpack[TranscriptAppendOptions]) -> WorkerAppendResult:
        _key_set(options, _APPEND_OPTION_KEYS)
        result = self._persist("transcript.append", {"messages": _messages(messages), **options}, epoch=epoch,
                               execution_id=execution_id, session_id=session_id, generation=generation, sequence=sequence)
        return WorkerAppendResult(count=result["count"], annotations=_annotations(result))

    def record_tool_dispatch(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, tool_call_id: str, tool_name: str) -> WorkerToolDispatch:
        result = self._persist("tool.dispatch", {"tool_call_id": tool_call_id, "tool_name": tool_name}, epoch=epoch,
                               execution_id=execution_id, session_id=session_id, generation=generation, sequence=sequence)
        return _tool_dispatch_record(dict(result["tool_dispatch"], execution_id=execution_id, generation=generation,
                                          sequence=sequence))

    # ── WorkerCompressionRepository ───────────────────────────────────────────

    def acquire_compression_lock(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, lease: WorkerTurnLease) -> bool:
        payload = {"holder": lease.holder, "ttl_seconds": lease.ttl_seconds}
        return bool(self._value("compression.lock.acquire", payload, epoch, execution_id, session_id, generation, sequence))

    def renew_compression_lock(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, lease: WorkerTurnLease) -> bool:
        payload = {"holder": lease.holder, "ttl_seconds": lease.ttl_seconds}
        return bool(self._value("compression.lock.renew", payload, epoch, execution_id, session_id, generation, sequence))

    def compression_lock_holder(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> str | None:
        return self._value("compression.lock.holder", {}, epoch, execution_id, session_id, generation, sequence)  # type: ignore[no-any-return]

    def cleanup_compression_lock(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, target_session_id: SessionId, holder: str) -> None:
        self._value("compression.cleanup", {"target": target_session_id, "holder": holder}, epoch, execution_id,
                    session_id, generation, sequence)

    def record_compression_cooldown(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, cooldown: WorkerCooldown) -> None:
        payload = {"cooldown_until": cooldown.cooldown_until, "error": cooldown.error}
        self._value("compression.cooldown.record", payload, epoch, execution_id, session_id, generation, sequence)

    def restore_compression_cooldown(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, snapshot: WorkerCooldownSnapshot) -> None:
        payload = {"snapshot": {"session_exists": snapshot.session_exists, "cooldown_until": snapshot.cooldown_until,
                                "error": snapshot.error}}
        self._value("compression.cooldown.restore", payload, epoch, execution_id, session_id, generation, sequence)

    def clear_compression_cooldown(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> None:
        self._value("compression.cooldown.clear", {}, epoch, execution_id, session_id, generation, sequence)

    def set_compression_fallback_streak(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, streak: int) -> None:
        self._value("compression.fallback", {"value": streak}, epoch, execution_id, session_id, generation, sequence)

    def set_compression_ineffective_count(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, count: int) -> None:
        self._value("compression.ineffective", {"value": count}, epoch, execution_id, session_id, generation, sequence)

    def set_compression_count(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, count: int) -> None:
        self._value("compression.count", {"value": count}, epoch, execution_id, session_id, generation, sequence)

    def set_compression_recovery_deadline(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, deadline: float | None) -> None:
        self._value("compression.recovery", {"value": deadline}, epoch, execution_id, session_id, generation, sequence)

    def compression_watermark(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> int:
        return int(self._value("compression.watermark", {}, epoch, execution_id, session_id, generation, sequence))

    def reopen_orphaned_compression(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> bool:
        return bool(self._value("compression.reopen", {}, epoch, execution_id, session_id, generation, sequence))

    def compression_boundary(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, peer: ConversationPeer) -> int | None:
        payload = {"session_key": peer.session_key, "source": peer.source}
        return self._value("compression.boundary", payload, epoch, execution_id, session_id, generation, sequence)  # type: ignore[no-any-return]

    # ── WorkerCompressionReads ────────────────────────────────────────────────

    def compression_session_context(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, target_session_id: SessionId) -> Mapping[str, JsonValue]:
        return self._persist("compression.context", {"target": target_session_id}, epoch=epoch, execution_id=execution_id,  # type: ignore[no-any-return]
                             session_id=session_id, generation=generation, sequence=sequence)["session"]

    def compression_lineage_view(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, target_session_id: SessionId) -> WorkerLineageView:
        view = self._persist("compression.lineage", {"target": target_session_id}, epoch=epoch, execution_id=execution_id,
                             session_id=session_id, generation=generation, sequence=sequence)
        return WorkerLineageView(
            readable_ids=tuple(SessionId(s) for s in view["readable_ids"]), lineage=tuple(SessionId(s) for s in view["lineage"]),
            root=SessionId(view["root"]), tip=SessionId(view["tip"]), resume=SessionId(view["resume"]),
            identity=(bool(view["identity"][0]), str(view["identity"][1])), tool_root=SessionId(view["tool_root"]))

    def compression_history(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, target_session_id: SessionId, include_ancestors: bool, include_inactive: bool, repair_alternation: bool, include_row_ids: bool, include_compacted: bool) -> tuple[Mapping[str, JsonValue], ...]:
        payload = {"target": target_session_id, "include_ancestors": include_ancestors, "include_inactive": include_inactive,
                   "repair_alternation": repair_alternation, "include_row_ids": include_row_ids,
                   "include_compacted": include_compacted}
        return tuple(self._persist("compression.history", payload, epoch=epoch, execution_id=execution_id,
                                   session_id=session_id, generation=generation, sequence=sequence)["messages"])

    # ── WorkerCompactionVerbs ─────────────────────────────────────────────────

    def compact_transcript(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, compaction: WorkerCompaction) -> WorkerArchiveResult:
        result = self._persist("compression.archive", compaction.payload(), epoch=epoch, execution_id=execution_id,
                               session_id=session_id, generation=generation, sequence=sequence)
        return WorkerArchiveResult(value=int(result["value"]), annotations=_annotations(result))

    def publish_compression_child(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, publication: WorkerCompressionPublication) -> WorkerPublishResult:
        result = self.persist_operation(epoch=epoch, execution_id=execution_id, session_id=session_id,
                                        generation=generation, sequence=sequence, operation="compression.publish",
                                        payload=publication.payload())
        moved = result["worker_assignment"]
        if not isinstance(moved, Mapping):
            raise RuntimeError(f"unexpected worker_assignment payload: {moved!r}")
        return WorkerPublishResult(parent=SessionId(str(moved["parent"])), session_id=SessionId(str(moved["session_id"])),
                                   annotations=_annotations(result))

    def append_compression_transcript(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, messages: Sequence[WorkerMessage], compression_lock_holder: str | None, turn_lease_holder: str | None, turn_lease_ttl_seconds: float) -> WorkerAppendResult:
        payload = {"messages": _messages(messages), "compression_lock_holder": compression_lock_holder,
                   "turn_lease_holder": turn_lease_holder, "turn_lease_ttl_seconds": turn_lease_ttl_seconds}
        result = self._persist("compression.append", payload, epoch=epoch, execution_id=execution_id,
                               session_id=session_id, generation=generation, sequence=sequence)
        return WorkerAppendResult(count=result["count"], annotations=_annotations(result))

    # ── WorkerReceiptReads ────────────────────────────────────────────────────

    def claim_origin(self, *, execution_id: WorkerExecutionId, session_id: SessionId) -> SessionId:
        with _core.refused():
            return SessionId(_core.claim_origin(self._store.holder(), execution_id=execution_id, session_id=session_id))

    def publication_target(self, *, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, operation: str, payload: Mapping[str, JsonValue]) -> SessionId:
        with _core.refused():
            return SessionId(_core.publication_target(self._store.holder(), execution_id=execution_id,
                                                      session_id=session_id, generation=generation, sequence=sequence,
                                                      operation=operation, payload=payload))

    def tool_dispatches(self, *, session_id: SessionId) -> tuple[WorkerToolDispatch, ...]:
        with _core.refused(), self._store.holder().read() as conn:
            rows = conn.execute(_TOOL_DISPATCHES, (session_id,)).fetchall()
        return tuple(_tool_dispatch_record(dict(json.loads(row[2])["tool_dispatch"], execution_id=row[0],
                                                sequence=row[1], generation=row[3])) for row in rows)

    # ── WorkerDelegationLedger ────────────────────────────────────────────────

    def dispatch_delegation(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, dispatch: WorkerDelegationDispatch | WorkerDelegationPayload, worker_pid: int, worker_birth: float, owner_started_at: int | None, probe_refused: Literal['permission_denied', 'worker_not_live'] | None = None) -> Literal['admission_conflict', 'delegation_capacity'] | None:
        # A refusal the ledger commits as this sequence's receipt (an occupied id under ``refusal_receipt``, a full
        # report budget) is returned, not raised, so its replay answers it again.
        return self._receipt("delegation.dispatch", delegation_payload(dispatch), epoch, execution_id, session_id,  # type: ignore[no-any-return]
                             generation, sequence, worker_pid, worker_birth, owner_started_at=owner_started_at,
                             probe_refused=probe_refused).get("refused")

    def complete_delegation(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, completion: WorkerDelegationCompletion | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> None:
        self._ledger("delegation.complete", delegation_payload(completion), epoch,
                     execution_id, session_id, generation, sequence, worker_pid, worker_birth)

    def record_delegation_child(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, child: WorkerDelegationChild | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> None:
        self._ledger("delegation.child", delegation_payload(child), epoch,
                     execution_id, session_id, generation, sequence, worker_pid, worker_birth)

    def read_delegation(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, delegation_id: str | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> WorkerDelegationView:
        return WorkerDelegationView(**self._ledger("delegation.read", delegation_payload(delegation_id), epoch,
                                                   execution_id, session_id, generation, sequence, worker_pid,
                                                   worker_birth))

    def _delivery(self, action: str, claim: WorkerDelegationClaim | WorkerDelegationPayload, *identity: Any) -> bool:
        return bool(self._ledger("delegation." + action, delegation_payload(claim), *identity))

    def claim_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        return self._delivery("claim", claim, epoch, execution_id, session_id, generation, sequence, worker_pid, worker_birth)

    def ack_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        return self._delivery("ack", claim, epoch, execution_id, session_id, generation, sequence, worker_pid, worker_birth)

    def drop_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        return self._delivery("drop", claim, epoch, execution_id, session_id, generation, sequence, worker_pid, worker_birth)

    def defer_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        return self._delivery("defer", claim, epoch, execution_id, session_id, generation, sequence, worker_pid, worker_birth)

    def release_delegation_delivery(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, claim: WorkerDelegationClaim | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> bool:
        return self._delivery("release", claim, epoch, execution_id, session_id, generation, sequence, worker_pid, worker_birth)

    def withdraw_delegation(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, delegation_id: str | WorkerDelegationPayload, worker_pid: int, worker_birth: float) -> None:
        self._ledger("delegation.unscheduled", delegation_payload(delegation_id), epoch, execution_id, session_id,
                     generation, sequence, worker_pid, worker_birth)

    def pending_delegation_event(self, *, execution_id: WorkerExecutionId, session_id: SessionId, delegation_id: str) -> Mapping[str, JsonValue] | None:
        with _core.refused(), self._store.holder().read() as conn:
            return pending_event(conn, session_id=session_id, execution_id=execution_id,  # type: ignore[return-value]
                                 delegation_id=delegation_id)


register_repository("worker_executions", SQLiteV2WorkerExecutionRepository, {"receipted_writes": True})
