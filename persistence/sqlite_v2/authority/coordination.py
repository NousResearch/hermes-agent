"""``CoordinationRepository`` on sqlite-v2: the compression lock, the turn lease, the hygiene streak, handoffs, the
delegation ledger with its subagent records (``_subagents``) and the delivery obligations (``_obligations``), each verb
one state.db transaction.

Both fences are ``leases`` rows: the compression lock under resource ``compaction`` keyed by the session id as given,
the turn lease under ``turn`` keyed by the conversation (``_shared.conversation_key``). A lease row persists: release
clears its holder and keeps its ``generation`` and ``revision`` (the turn fences the admissions bump), and the
long-expired sweep clears holders the same way. A holder may claim a row with no holder, one expired (the compression
lock strictly before now, the turn lease at or before now) or one held by a provably dead ``pid=`` holder; a live
holder re-acquiring confirms without moving the expiry. Handoffs are ``handoffs`` rows, the hygiene streak a
``hygiene_runtime`` row, the delegation ledger ``delegations``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Callable, Literal, Optional

from persistence import AuthorityRefusal, DelegationId, JsonValue, PersistenceError, SessionId, StoreReplaced
from persistence.authority import coordination as coordination_spec
from persistence.authority.coordination import (
    COMPLETION_DELIVERIES, DELEGATION_CLAIM_STALE_SECONDS, DELEGATION_FAILURE_WINDOW_SECONDS,
    DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_MAX_RETAINED_TERMINAL,
    DELEGATION_ORPHAN_STALE_SECONDS, DELEGATION_REPLAY_MAX_AGE_SECONDS, DELEGATION_RETENTION_SECONDS,
    TURN_LEASE_SWEEP_GRACE_SECONDS, DelegationRecord, DelegationRecovery, DeliveryState, FinishedDelegationRow,
    HandoffState, HandoffStatus, InflightDelegation, OrphanCompletion, OwnerStamp, PendingCompletion, PendingHandoff,
    RecordedOwner, cancelled_delegation_payload,
)
from persistence.authority.subagents import SubagentLimits, SubagentRecovery
from persistence.core.errors import HandoffUnsettled
from process_identity import holder_process_is_dead

from .. import sql_registry
from .._backend import register_repository, translated
from .._lineage import resolve_session_id
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._local import local_lineage_ids
from ._obligations import DeliveryObligationVerbs
from ._shared import (
    CONVERSATION_KEY_REASON, LEDGER_PATIENCE_S, compression_relatives, conversation_key_of, idle_refusal, read, write,
)
from ._subagents import KEEP_PROTECTED_ROUTES, SubagentLedgerVerbs, recover_subagents

__all__ = ["SQLiteV2CoordinationRepository", "claim_pending_delivery", "handoff_settled_refusal", "reserve_report_slot"]

# The log records keep main's logger names: the store's and the delegation tool's.
logger = logging.getLogger("hermes_state")
_delegation_logger = logging.getLogger("agent.subagents.background")

# What the compression-lock writes log and answer as their empty value: a store failure or a torn-down backend. A
# replaced store is neither: ``StoreReplaced`` propagates so the caller re-acquires the store.
_LOCK_FAILURES = (PersistenceError, RuntimeError)

_DELEGATION_SCAN = ("delegations is a ledger the prune caps (DELEGATION_MAX_RETAINED_TERMINAL settled rows) and dispatch "
                    "bounds (DELEGATION_MAX_DURABLE_PENDING pending ones, the running units among them)")

# ── leases ──────────────────────────────────────────────────────────────────

_LEASE = sql_registry.declare(
    "coordination.lease.get", "hot read",
    "SELECT holder, expires_at FROM leases WHERE session_id = ?1 AND resource = ?2",
)
# Insert the row, or take it over while its holder is still the one the caller judged free.
_LEASE_CLAIM = sql_registry.declare(
    "coordination.lease.claim", "hot write",
    """INSERT INTO leases (session_id, resource, holder, acquired_at, expires_at) VALUES (?1, ?2, ?3, ?4, ?5)
       ON CONFLICT(session_id, resource) DO UPDATE SET holder = excluded.holder, acquired_at = excluded.acquired_at,
           expires_at = excluded.expires_at, epoch = NULL
       WHERE leases.holder IS ?6""",
)
_LEASE_REFRESH = sql_registry.declare(
    "coordination.lease.refresh", "hot write",
    "UPDATE leases SET expires_at = ?1 WHERE session_id = ?2 AND resource = ?3 AND holder = ?4",
)
_LEASE_RELEASE = sql_registry.declare(
    "coordination.lease.release", "hot write",
    "UPDATE leases SET holder = NULL, acquired_at = NULL, expires_at = NULL, epoch = NULL "
    "WHERE session_id = ?1 AND resource = ?2 AND holder = ?3",
)
_LEASE_SWEEP = sql_registry.declare(
    "coordination.lease.sweep", "hot write",
    "UPDATE leases SET holder = NULL, acquired_at = NULL, expires_at = NULL, epoch = NULL "
    "WHERE expires_at IS NOT NULL AND expires_at < ?1 AND resource = 'turn'",
)
_LOCK_HOLDER = sql_registry.declare(
    "coordination.compression_lock.holder", "hot read",
    "SELECT holder FROM leases WHERE session_id = ?1 AND resource = 'compaction' AND holder IS NOT NULL "
    "AND expires_at >= ?2",
)
# The turn-lease statements key the row by the conversation in the same statement (``_shared.conversation_key_of``):
# the session id is bound as ``:sid``.
_KEY = conversation_key_of(":sid")
_TURN_EXPIRY = sql_registry.declare(
    "coordination.turn_lease.expires_at", "hot read",
    f"SELECT expires_at FROM leases WHERE session_id = {_KEY} AND resource = 'turn' AND holder = :holder",
    reason=CONVERSATION_KEY_REASON, expect="SEARCH l USING",
)
_TURN_REFRESH = sql_registry.declare(
    "coordination.turn_lease.refresh", "hot write",
    f"UPDATE leases SET expires_at = :expires WHERE session_id = {_KEY} AND resource = 'turn' AND holder = :holder",
    reason=CONVERSATION_KEY_REASON, expect="SEARCH l USING",
)
_TURN_RELEASE = sql_registry.declare(
    "coordination.turn_lease.release", "hot write",
    f"""UPDATE leases SET holder = NULL, acquired_at = NULL, expires_at = NULL, epoch = NULL
        WHERE session_id = {_KEY} AND resource = 'turn' AND holder = :holder""",
    reason=CONVERSATION_KEY_REASON, expect="SEARCH l USING",
)
# The acquire's read: the conversation key, its row's holder and expiry (NULLs when there is no row), and whether any
# turn row expired before the sweep cutoff (one leases_expires seek), so the sweep UPDATE runs only when it has work.
_TURN_CLAIM_READ = sql_registry.declare(
    "coordination.turn_lease.claim_read", "hot read",
    f"""SELECT k.key, t.holder, t.expires_at,
               EXISTS (SELECT 1 FROM leases s INDEXED BY leases_expires
                       WHERE s.expires_at IS NOT NULL AND s.expires_at < :cutoff AND s.resource = 'turn')
        FROM (SELECT {_KEY} AS key) k LEFT JOIN leases t ON t.session_id = k.key AND t.resource = 'turn'""",
    reason=CONVERSATION_KEY_REASON, expect="SEARCH l USING",
)
_LIVE_TURN_LEASES = sql_registry.declare(
    "coordination.turn_lease.live", "maintenance",
    "SELECT session_id, holder FROM leases WHERE expires_at IS NOT NULL AND expires_at > ?1 AND resource = 'turn' "
    "AND holder IS NOT NULL",
)

# ── hygiene ─────────────────────────────────────────────────────────────────

_HYGIENE_BUMP = sql_registry.declare(
    "coordination.hygiene.bump", "hot write",
    """INSERT INTO hygiene_runtime (session_key, failure_streak, updated_at) VALUES (?1, 1, ?2)
       ON CONFLICT(session_key) DO UPDATE SET failure_streak = hygiene_runtime.failure_streak + 1,
           updated_at = excluded.updated_at
       RETURNING failure_streak""",
)
_HYGIENE_RESET = sql_registry.declare(
    "coordination.hygiene.reset", "hot write", "DELETE FROM hygiene_runtime WHERE session_key = ?1")

# ── handoffs ────────────────────────────────────────────────────────────────

_HANDOFF_REQUEST = sql_registry.declare(
    "coordination.handoff.request", "hot write",
    """INSERT INTO handoffs (session_id, state, platform, error, requested_at, updated_at)
       SELECT ?1, 'pending', ?2, NULL, ?3, ?3 WHERE EXISTS (SELECT 1 FROM sessions WHERE id = ?1)
       ON CONFLICT(session_id) DO UPDATE SET state = 'pending', platform = excluded.platform, error = NULL,
           requested_at = excluded.requested_at, updated_at = excluded.updated_at
       WHERE handoffs.state IN ('completed', 'failed')""",
)
_HANDOFF_CLAIM = sql_registry.declare(
    "coordination.handoff.claim", "hot write",
    "UPDATE handoffs SET state = 'running', updated_at = ?2 WHERE session_id = ?1 AND state = 'pending'",
)
_HANDOFF_COMPLETE = sql_registry.declare(
    "coordination.handoff.complete", "hot write",
    "UPDATE handoffs SET state = 'completed', error = NULL, updated_at = ?2 WHERE session_id = ?1",
)
_HANDOFF_FAIL = sql_registry.declare(
    "coordination.handoff.fail", "hot write",
    "UPDATE handoffs SET state = 'failed', error = ?1, updated_at = ?2 "
    "WHERE session_id = ?3 AND (?4 = '' OR instr(?4, ',' || state || ',') > 0)",
)
_HANDOFF_RECLAIM = sql_registry.declare(
    "coordination.handoff.reclaim_running", "maintenance",
    "UPDATE handoffs SET state = 'failed', error = ?1, updated_at = ?2 "
    "WHERE state IN ('pending', 'running') AND state = 'running' RETURNING session_id",
)
_HANDOFF_GET = sql_registry.declare(
    "coordination.handoff.get", "hot read", "SELECT state, platform, error FROM handoffs WHERE session_id = ?1")
_HANDOFF_PENDING = sql_registry.declare(
    "coordination.handoff.pending", "maintenance",
    """SELECT h.session_id, h.platform, s.title, s.created_at FROM handoffs h
       CROSS JOIN sessions s ON s.id = h.session_id
       WHERE h.state IN ('pending', 'running') AND h.state = 'pending' ORDER BY s.created_at""",
    reason="the sort is over the pending handoffs only (one handoffs_pending range), a handful at a time",
    expect="SEARCH h USING",
)
_HANDOFF_ANY_PENDING = sql_registry.declare(
    "coordination.handoff.any_pending", "maintenance", "SELECT 1 FROM handoffs WHERE state IN ('pending', 'running') AND state = 'pending' LIMIT 1")

# ── delegation ledger ──────────────────────────────────────────────────────

_DISPATCH = sql_registry.declare(
    "delegations.dispatch", "hot write",
    """INSERT INTO delegations (id, origin_route, origin_ui_session_id, parent_session_id, state,
           dispatched_at, updated_at, delivery_state, delivery_attempts, owner_pid, owner_started_at, task_text,
           origin_session_id)
       VALUES (?1, ?2, ?3, ?4, 'running', ?5, ?6, 'pending', 0, ?7, ?8, ?9, ?10)
       ON CONFLICT(id) DO NOTHING""",
)
# The outstanding report promises other than the call's own ids (``?1``, a JSON array of them).
_RESERVE = sql_registry.declare(
    "delegations.reserve", "hot read",
    "SELECT COUNT(*) FROM delegations WHERE delivery_state = 'pending' AND id NOT IN (SELECT value FROM json_each(?1))",
    reason="counts the pending range of delegations_delivery, bounded by DELEGATION_MAX_DURABLE_PENDING at dispatch; "
           "json_each walks the call's own unit ids",
    expect="delegations_delivery",
)
_PRUNE_DELIVERED = sql_registry.declare(
    "delegations.prune.delivered", "maintenance",
    f"DELETE FROM delegations WHERE delivery_state = 'delivered' AND updated_at < ?1 AND {KEEP_PROTECTED_ROUTES}",
    reason="the delivered rows are one delegations_delivery range; the kept units are the claimed and owed subagent "
           "records",
    expect="SEARCH delegations USING INDEX delegations_delivery",
)
_PRUNE_DUE = sql_registry.declare(
    "delegations.prune.due", "maintenance",
    f"SELECT 1 FROM delegations WHERE delivery_state = 'delivered' AND updated_at < ?1 AND {KEEP_PROTECTED_ROUTES} "
    "LIMIT 1",
    reason="the reader's probe of delegations.prune.delivered: the same delegations_delivery range, first row only",
    expect="SEARCH delegations USING INDEX delegations_delivery",
)
# Settled rows: finished, their delivery ``delivered`` or ``dropped``. A ``pending`` row is an outstanding report
# promise, bounded at dispatch (``reserve_report_slot``), and the prune never counts or deletes it.
_SETTLED = f"state != 'running' AND delivery_state != 'pending' AND {KEEP_PROTECTED_ROUTES}"
_TERMINAL_COUNT = sql_registry.declare(
    "delegations.prune.terminal_count", "maintenance",
    f"SELECT COUNT(*) FROM delegations WHERE {_SETTLED}",
    reason=f"counts the settled rows: {_DELEGATION_SCAN}",
    expect="SCAN delegations",
)
_TERMINAL_CAP = sql_registry.declare(
    "delegations.prune.terminal_cap", "maintenance",
    f"""DELETE FROM delegations WHERE id IN (
            SELECT id FROM delegations WHERE {_SETTLED}
            ORDER BY CASE delivery_state WHEN 'delivered' THEN 0 ELSE 1 END, updated_at LIMIT ?1 + 0)""",
    reason=f"orders the settled rows to drop the overflow: {_DELEGATION_SCAN}",
    expect="SCAN delegations",
)
_COMPLETION = sql_registry.declare(
    "delegations.complete", "hot write",
    "UPDATE delegations SET state = ?1, completed_at = ?2, updated_at = ?3, event_text = ?4, result_text = ?5, "
    "delivery_state = ?6, delivered_at = CASE WHEN ?6 = 'delivered' THEN COALESCE(delivered_at, ?3) END "
    "WHERE id = ?7",
)
# Merge one finished child (``?1``, a JSON object) into a running unit's stored partial by ``task_index`` in SQL: the
# stored results whose task_index differs, in order, then the child; the partial is rewritten as
# ``{"results": [...], "partial": true}``. The rows are ordered in a subquery (an aggregate outer query never flattens
# it) and ``json()`` is applied outside the sort, so no SQLite version's sorter strips the JSON subtype.
_PARTIAL_MERGE = sql_registry.declare(
    "delegations.partial.merge", "hot write",
    """UPDATE delegations SET result_text = json_object(
           'results', (SELECT json_group_array(json(m.value)) FROM (SELECT u.value FROM (
               SELECT r.value AS value, r.key AS pos FROM json_each(COALESCE(NULLIF(delegations.result_text, ''),
                                                                            '{}'), '$.results') r
               WHERE json_extract(r.value, '$.task_index') IS NOT json_extract(?1, '$.task_index')
               UNION ALL SELECT ?1, 9223372036854775807) u ORDER BY u.pos) m),
           'partial', json('true')),
           updated_at = ?2
       WHERE id = ?3 AND state = 'running'
       RETURNING delivery_state""",
    reason="the unit's own stored partial (one row by primary key): json_each walks its results, bounded by the "
           "unit's batch size, and the sort orders them",
    expect="SEARCH delegations USING PRIMARY KEY (id=?)",
)
_RECOVER = sql_registry.declare(
    "delegations.recover", "maintenance",
    "UPDATE delegations SET state = 'unknown', completed_at = ?1, updated_at = ?2, event_text = ?3, "
    "result_text = ?4, delivery_state = ?5, delivered_at = CASE WHEN ?5 = 'delivered' THEN COALESCE(delivered_at, ?2) "
    "END WHERE id = ?6 AND state = ?7 AND updated_at = ?8",
)
# An expired row under a live claim is left to its claimant; a row inside the window is returned even while claimed,
# because its copy needs the startup marker for the TUI ownership check. ``?1`` is the stale-claim cutoff, ``?2`` now,
# ``?3`` the replay age cap.
_STARTUP_REPLAY = """delivery_state = 'pending' AND state != 'running' AND event_text IS NOT NULL
       AND (delivery_claim IS NULL OR delivery_claimed_at < ?1
            OR ?2 - COALESCE(NULLIF(completed_at, 0), NULLIF(dispatched_at, 0), ?2) <= ?3)"""
_REPLAYABLE = sql_registry.declare(
    "delegations.replayable", "maintenance",
    f"""SELECT id, event_text, completed_at, dispatched_at FROM delegations WHERE {_STARTUP_REPLAY}
       ORDER BY completed_at, id""",
    reason="replays the pending range of delegations_delivery in completion order; the range is bounded by "
           "DELEGATION_MAX_DURABLE_PENDING",
    expect="delegations_delivery",
)
_DROP_STALE_REPLAY = sql_registry.declare(
    "delegations.replay.drop", "maintenance",
    "UPDATE delegations SET delivery_state = 'dropped', delivery_claim = NULL, delivery_claimed_at = NULL, "
    "updated_at = ?1 WHERE id = ?2 AND delivery_state = 'pending'",
)
_ORPHANS = sql_registry.declare(
    "delegations.orphans", "maintenance",
    """SELECT id, event_text, completed_at, dispatched_at, owner_pid, owner_started_at, delivery_attempts, updated_at
       FROM delegations
       WHERE delivery_state = 'pending' AND state != 'running' AND event_text IS NOT NULL AND updated_at < ?1
         AND (delivery_claim IS NULL OR delivery_claimed_at < ?2)
       ORDER BY completed_at, id""",
    reason="reads the pending range of delegations_delivery in completion order; the range is bounded by "
           "DELEGATION_MAX_DURABLE_PENDING",
    expect="delegations_delivery",
)
_DELIVERY_STATE = sql_registry.declare(
    "delegations.delivery_state", "hot read", "SELECT delivery_state FROM delegations WHERE id = ?1")
# Take a free or stale claim of a pending delivery, spending one attempt; with none left (``?5``) the same write drops
# the delivery instead. The returned state tells the two apart.
_CLAIM_DELIVERY = sql_registry.declare(
    "delegations.delivery.claim", "hot write",
    """UPDATE delegations SET
           delivery_state = CASE WHEN delivery_attempts >= ?5 THEN 'dropped' ELSE delivery_state END,
           delivery_claim = CASE WHEN delivery_attempts >= ?5 THEN NULL ELSE ?1 END,
           delivery_claimed_at = CASE WHEN delivery_attempts >= ?5 THEN NULL ELSE ?2 END,
           delivery_attempts = CASE WHEN delivery_attempts >= ?5 THEN delivery_attempts ELSE delivery_attempts + 1 END,
           updated_at = ?2
       WHERE id = ?3 AND delivery_state = 'pending' AND (delivery_claim IS NULL OR delivery_claimed_at < ?4)
       RETURNING delivery_state""",
)
_RELEASE_SPENT = sql_registry.declare(
    "delegations.delivery.release_spent", "hot write",
    """UPDATE delegations SET delivery_state = 'dropped', delivery_claim = NULL, delivery_claimed_at = NULL,
           updated_at = ?1
       WHERE id = ?2 AND delivery_state = 'pending' AND delivery_claim = ?3 AND delivery_attempts >= ?4""",
)
_RELEASE = sql_registry.declare(
    "delegations.delivery.release", "hot write",
    """UPDATE delegations SET delivery_claim = NULL, delivery_claimed_at = NULL, updated_at = ?1
       WHERE id = ?2 AND delivery_state = 'pending' AND delivery_claim = ?3""",
)
_DEFER = sql_registry.declare(
    "delegations.delivery.defer", "hot write",
    """UPDATE delegations SET delivery_claim = NULL, delivery_claimed_at = NULL,
           delivery_attempts = MAX(0, delivery_attempts - 1), updated_at = ?1
       WHERE id = ?2 AND delivery_state = 'pending' AND delivery_claim = ?3""",
)
_DROP = sql_registry.declare(
    "delegations.delivery.drop", "hot write",
    """UPDATE delegations SET delivery_state = 'dropped', updated_at = ?1, delivery_claim = NULL,
           delivery_claimed_at = NULL
       WHERE id = ?2 AND delivery_state = 'pending' AND delivery_claim = ?3""",
)
_COMPLETE = sql_registry.declare(
    "delegations.delivery.complete", "hot write",
    """UPDATE delegations SET delivery_state = 'delivered', delivered_at = ?1, updated_at = ?1, delivery_claim = NULL,
           delivery_claimed_at = NULL
       WHERE id = ?2 AND delivery_state = 'pending' AND delivery_claim = ?3""",
)
_MARK_DELIVERED = sql_registry.declare(
    "delegations.delivery.mark_delivered", "hot write",
    "UPDATE delegations SET delivery_state = 'delivered', delivered_at = ?1, updated_at = ?1 "
    "WHERE id = ?2 AND delivery_state != 'delivered'",
)
_REOPEN_SPENT = sql_registry.declare(
    "delegations.reopen.spent", "hot write",
    "UPDATE delegations SET delivery_state = 'dropped', updated_at = ?1 "
    "WHERE id = ?2 AND delivery_state = 'delivered' AND delivery_attempts >= ?3",
)
_REOPEN = sql_registry.declare(
    "delegations.reopen", "hot write",
    "UPDATE delegations SET delivery_state = 'pending', delivered_at = NULL, updated_at = ?1 "
    "WHERE id = ?2 AND delivery_state = 'delivered' AND event_text IS NOT NULL",
)
_REPLAY_ONE = sql_registry.declare(
    "delegations.replay.one", "hot read",
    "SELECT id, event_text, completed_at, dispatched_at FROM delegations WHERE id = ?1",
)
# Only the local dispatch of that registration, while it is running and has no results.
_DELETE = sql_registry.declare(
    "delegations.delete", "hot write",
    "DELETE FROM delegations WHERE id = ?1 AND state = 'running' AND owner_run_id IS NULL AND result_text IS NULL "
    "AND json_extract(task_text, '$.registration_id') = ?2",
)
_GET = sql_registry.declare(
    "delegations.get", "hot read",
    "SELECT origin_route, state, dispatched_at, completed_at, result_text, delivery_state, delivery_attempts, "
    "origin_session_id FROM delegations WHERE id = ?1",
)
_FINISHED = sql_registry.declare(
    "delegations.finished", "hot read",
    """SELECT id, state, dispatched_at, completed_at, task_text, result_text FROM delegations
       WHERE ((?1 != '' AND origin_ui_session_id = ?1) OR parent_session_id IN (SELECT value FROM json_each(?2)))
         AND state != 'running' AND completed_at >= ?3
       ORDER BY completed_at DESC LIMIT ?4 + 0""",
    reason=f"matches a session's units by its selectors: {_DELEGATION_SCAN}",
    expect="SCAN delegations",
)
_INFLIGHT = sql_registry.declare(
    "delegations.inflight", "maintenance",
    """SELECT id, origin_route, origin_ui_session_id, parent_session_id, dispatched_at, owner_pid, owner_started_at,
              task_text, origin_session_id, result_text, state, updated_at
       FROM delegations WHERE state = 'running'""",
    reason=f"the boot recovery reads the running units: {_DELEGATION_SCAN}",
    expect="SCAN delegations",
)
_ACTIVE_OWNERS = sql_registry.declare(
    "delegations.active_owners", "maintenance",
    "SELECT owner_pid, owner_started_at FROM delegations WHERE state IN ('running', 'stalling', 'finalizing')",
    reason=f"the owner stamps of the units still working: {_DELEGATION_SCAN}",
    expect="SCAN delegations",
)
_HAS_REPLAYABLE = sql_registry.declare(
    "delegations.has_replayable", "maintenance", f"SELECT 1 FROM delegations WHERE {_STARTUP_REPLAY} LIMIT 1")
_ADMITTED = sql_registry.declare(
    "delegations.admitted", "hot read",
    "SELECT event_text, completed_at, dispatched_at, delivery_attempts FROM delegations "
    "WHERE id = ?1 AND delivery_state = 'delivered' AND event_text IS NOT NULL",
)


def _handoff_write(conn: Any, statement: str, params: tuple) -> int:
    """Run one handoff row write; a changed row moves the session-list revision (``handoff_state`` is listed)."""
    changed = conn.execute(statement, params).rowcount
    if changed:
        bump_session_projection_revision(conn)
    return changed


def handoff_settled_refusal(conn: Any, session_id: str, *, now: Optional[float] = None) -> Optional[str]:
    """Why durable work owns ``session_id``'s runtime lineage (the session, the segments of its local conversation
    and their compression relatives): ``unknown_execution``, ``session_busy`` or None."""
    resolved = resolve_session_id(conn, session_id) or session_id
    return idle_refusal(conn, compression_relatives(conn, local_lineage_ids(conn, resolved)), now=now)


def reserve_report_slot(conn: Any, delegation_ids: Collection[str]) -> None:
    """Refuse ``delegation_capacity`` unless the outstanding report promises (``pending`` rows: running reservations
    and finished, undelivered completions, claimed or not) other than ``delegation_ids``' own leave a slot for each of
    them under ``DELEGATION_MAX_DURABLE_PENDING``; on the dispatch's own write, so two dispatches cannot share the last
    slot and a split call reserves all its units or none."""
    ids = list(delegation_ids)
    (outstanding,) = conn.execute(_RESERVE, (json.dumps(ids),)).fetchone()
    # Looked up on the spec module, not imported by name: every backend reads the same attribute, so a test shrinks
    # the cap for all of them in one place.
    if outstanding + len(ids) > coordination_spec.DELEGATION_MAX_DURABLE_PENDING:
        raise AuthorityRefusal("delegation_capacity", field="outstanding_reports",
                               detail=f"{outstanding} child reports are still owed")


def claim_pending_delivery(conn: Any, delegation_id: str, claim_id: str, now: float) -> Optional[bool]:
    """Claim ``delegation_id``'s free or stale pending delivery on the caller's write, spending one attempt: True when
    claimed, False when its attempts were spent and the delivery is dropped instead, None when nothing was claimable
    (no row, a live claim, or no pending delivery)."""
    row = conn.execute(_CLAIM_DELIVERY, (claim_id, now, delegation_id, now - DELEGATION_CLAIM_STALE_SECONDS,
                                         DELEGATION_MAX_DELIVERY_ATTEMPTS)).fetchone()
    if row is None:
        return None
    if row[0] == DeliveryState.DROPPED:
        _exhausted_warning(delegation_id)
        return False
    return True


def _startup_replay_params(now: float) -> tuple[float, float, float]:
    return now - DELEGATION_CLAIM_STALE_SECONDS, now, DELEGATION_REPLAY_MAX_AGE_SECONDS


def _completion_payload(conn: Any, delegation_id: str, event: JsonValue, result: JsonValue, delivery: str,
                        cancelled_error: Optional[str] = None) -> tuple[str, str, str]:
    """The event, result and delivery an outcome stores, resolved on the outcome's own write: a delivery a session
    stop dropped stays dropped, its outcome kept without retry promises."""
    row = conn.execute(_DELIVERY_STATE, (delegation_id,)).fetchone()
    if row is not None and row[0] == DeliveryState.DROPPED:
        delivery = DeliveryState.DROPPED
        event, result = cancelled_delegation_payload(event, result, cancelled_error)
    return json.dumps(event), json.dumps(result), str(delivery)


def _replay_pending(conn: Any, rows: Sequence[Sequence[Any]], now: float) -> tuple[PendingCompletion, ...]:
    """Each pending ``(id, event_text, completed_at, dispatched_at)`` row as a completion to offer, or terminally
    dropped past ``DELEGATION_REPLAY_MAX_AGE_SECONDS``."""
    offered = []
    for delegation_id, payload, completed_at, dispatched_at in rows:
        if _past_replay_age(now, completed_at, dispatched_at):
            conn.execute(_DROP_STALE_REPLAY, (now, delegation_id))
            _delegation_logger.warning("Async delegation %s: pending completion is %.1fh old (cap %.1fh); terminally "
                                       "dropping the replay (result remains queryable).", delegation_id,
                                       (now - (completed_at or dispatched_at)) / 3600.0,
                                       DELEGATION_REPLAY_MAX_AGE_SECONDS / 3600.0)
            continue
        offered.append(PendingCompletion(delegation_id=DelegationId(delegation_id), event=json.loads(payload),
                                         completed_at=completed_at, dispatched_at=dispatched_at))
    return tuple(offered)


def _past_replay_age(now: float, completed_at: Optional[float], dispatched_at: Optional[float]) -> bool:
    age_basis = completed_at or dispatched_at
    return bool(age_basis) and (now - age_basis) > DELEGATION_REPLAY_MAX_AGE_SECONDS


def _json_object(raw: Optional[str]) -> dict[str, Any]:
    """A JSON object column as a dict: ``{}`` when empty, undecodable or not an object."""
    try:
        value = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _exhausted_warning(delegation_id: str) -> None:
    _delegation_logger.warning("Async delegation %s exhausted its %d delivery attempts; marking terminally dropped "
                               "(result remains queryable).", delegation_id, DELEGATION_MAX_DELIVERY_ATTEMPTS)


def _orphan_offered(row: Sequence[Any], *, exclude_ids: frozenset[DelegationId], dead_owners: frozenset[RecordedOwner],
                    lost_ids: frozenset[DelegationId]) -> bool:
    """Whether an orphan candidate is this sweep's: a lost copy, or an unexcluded row of a dead owner."""
    delegation_id, pid, started = row[0], row[4], row[5]
    return delegation_id in lost_ids or (
        delegation_id not in exclude_ids and RecordedOwner(pid=pid, started_at=started) in dead_owners)


_UNREAD: Any = object()


def _claim_lease(conn: Any, key: str, resource: str, holder: str, now: float, expires_at: float,
                 stale: Callable[[str, Optional[float]], bool], row: Any = _UNREAD) -> tuple[bool, Optional[str]]:
    """Claim ``key``'s ``resource`` row for ``holder`` on the caller's write: a row with no holder or one ``stale``
    judges reclaimable is taken over, ours included; our live row is confirmed without moving its expiry. Returns
    ``(acquired, reclaimed_holder)``, the reclaimed holder None when it was ours. ``row`` is the ``(holder,
    expires_at)`` the caller already read on this write (None for no row); read here when not given."""
    if row is _UNREAD:
        row = conn.execute(_LEASE, (key, resource)).fetchone()
    current = row[0] if row is not None else None
    if current is not None and not stale(current, row[1]):
        return current == holder, None
    conn.execute(_LEASE_CLAIM, (key, resource, holder, now, expires_at, current))
    return True, None if current == holder else current


class SQLiteV2CoordinationRepository(DeliveryObligationVerbs, SubagentLedgerVerbs):
    """Compression lock, turn lease, hygiene streak, handoffs and the two ledgers of the bound profile's state.db."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def _ledger_write(self, fn: Callable[[Any], Any]) -> Any:
        return write(self._store, fn, patience_s=LEDGER_PATIENCE_S)

    def _ledger_read(self, fn: Callable[[Any], Any]) -> Any:
        return read(self._store, fn, patience_s=LEDGER_PATIENCE_S)

    # ── compression lock ────────────────────────────────────────────────────

    def try_acquire_compression_lock(self, *, session_id: SessionId, holder: str, ttl_seconds: float = 300.0) -> bool:
        if not session_id:
            return False
        now = time.time()
        expires_at = now + ttl_seconds

        def _do(conn: Any) -> tuple[bool, Optional[str]]:
            return _claim_lease(conn, str(session_id), "compaction", holder, now, expires_at,
                                lambda h, e: e is None or e < now or holder_process_is_dead(h))
        try:
            acquired, reclaimed = write(self._store, _do)
        except StoreReplaced:
            raise
        except _LOCK_FAILURES as exc:
            # False makes the caller skip compression: safe when the lock subsystem is broken.
            logger.warning("try_acquire_compression_lock(%s) failed: %s", session_id, exc)
            return False
        if reclaimed:
            logger.warning("Reclaimed stale compression lock for session=%s (holder=%s)", session_id, reclaimed)
        return bool(acquired)

    def refresh_compression_lock(self, *, session_id: SessionId, holder: str, ttl_seconds: float = 300.0) -> bool:
        """Ownership is decided by ``holder`` alone, not ``expires_at``: a live owner whose refresher stalled past its
        TTL revives its still-unclaimed row; a reclaim cannot interleave because the writes are serialised."""
        if not session_id or not holder:
            return False
        expires_at = time.time() + ttl_seconds
        try:
            return write(self._store, lambda conn: conn.execute(
                _LEASE_REFRESH, (expires_at, str(session_id), "compaction", holder)).rowcount > 0)
        except StoreReplaced:
            raise
        except _LOCK_FAILURES as exc:
            logger.warning("refresh_compression_lock(%s) failed: %s", session_id, exc)
            return False

    def release_compression_lock(self, *, session_id: SessionId, holder: str) -> None:
        if not session_id:
            return
        try:
            write(self._store, lambda conn: conn.execute(_LEASE_RELEASE, (str(session_id), "compaction", holder)))
        except StoreReplaced:
            raise
        except _LOCK_FAILURES as exc:
            logger.warning("release_compression_lock(%s) failed: %s", session_id, exc)

    def get_compression_lock_holder(self, *, session_id: SessionId) -> Optional[str]:
        if not session_id:
            return None
        now = time.time()
        try:
            row = read(self._store, lambda conn: conn.execute(_LOCK_HOLDER, (str(session_id), now)).fetchone())
        except StoreReplaced:
            # A handle whose store file was replaced on disk still holds its original state writer open to the inode
            # it opened; answer the holder read from that store rather than failing on a fresh reader open.
            holder = self._store.holder()
            writer = getattr(holder, "_writers", {}).get("state")
            if writer is None:
                raise
            with holder._locks["state"]:
                holder._require_open()
                row = writer.execute(_LOCK_HOLDER, (str(session_id), now)).fetchone()
        return None if row is None else row[0]

    # ── turn lease ──────────────────────────────────────────────────────────

    def try_acquire_turn_lease(self, *, session_id: SessionId, holder: str, ttl_seconds: float = 300.0,
                               patience_s: Optional[float] = None) -> bool:
        if not session_id or not holder:
            return False
        now = time.time()
        expires_at = now + max(0.1, float(ttl_seconds))

        def _do(conn: Any) -> bool:
            # A holder that died without releasing leaves its row behind, and nothing else revisits a conversation
            # nobody resumes: rows expired long ago lose their holder. The grace keeps the recent expiries a live
            # owner can renew from a starved refresher. The sweep runs only when the read found such a row; it may
            # clear this conversation's own row, so the row is read again after it.
            cutoff = now - TURN_LEASE_SWEEP_GRACE_SECONDS
            key, current, current_expiry, sweep = conn.execute(
                _TURN_CLAIM_READ, {"sid": str(session_id), "cutoff": cutoff}).fetchone()
            row = None if current is None and current_expiry is None else (current, current_expiry)
            if sweep:
                conn.execute(_LEASE_SWEEP, (cutoff,))
                row = _UNREAD
            return _claim_lease(conn, key, "turn", holder, now, expires_at,
                                lambda h, e: e is None or float(e) <= now or holder_process_is_dead(h), row)[0]
        return bool(write(self._store, _do, patience_s=patience_s))

    def refresh_turn_lease(self, *, session_id: SessionId, holder: str, ttl_seconds: float = 300.0,
                           patience_s: Optional[float] = None) -> bool:
        """``expires_at`` is stamped before the write waits, so a caller timestamp taken before this call never
        exceeds it."""
        if not session_id or not holder:
            return False
        expires_at = time.time() + max(0.1, float(ttl_seconds))

        def _do(conn: Any) -> bool:
            return conn.execute(_TURN_REFRESH, {"sid": str(session_id), "expires": expires_at,
                                                "holder": holder}).rowcount > 0
        return bool(write(self._store, _do, patience_s=patience_s))

    def release_turn_lease(self, *, session_id: SessionId, holder: str) -> None:
        if not session_id or not holder:
            return
        write(self._store, lambda conn: conn.execute(_TURN_RELEASE, {"sid": str(session_id), "holder": holder}))

    def turn_lease_expires_at(self, *, session_id: SessionId, holder: str) -> Optional[float]:
        if not session_id or not holder:
            return None
        row = read(self._store, lambda conn: conn.execute(
            _TURN_EXPIRY, {"sid": str(session_id), "holder": holder}).fetchone())
        return float(row[0]) if row and row[0] is not None else None

    def list_active_turn_lease_ids(self) -> tuple[SessionId, ...]:
        try:
            rows = read(self._store, lambda conn: conn.execute(_LIVE_TURN_LEASES, (time.time(),)).fetchall())
            return tuple(SessionId(str(key)) for key, holder in rows
                         if key and not holder_process_is_dead(str(holder or "")))
        except Exception:  # health: allow BLE001 -- the listing is advisory and never raises
            logger.warning("list_active_turn_lease_ids failed; returning empty set", exc_info=True)
            return ()

    def list_unexpired_turn_lease_holders(self, *, now: float) -> Optional[tuple[str, ...]]:
        """Every turn lease's holder unexpired at ``now``, a dead process's included (the caller judges liveness). The
        ``leases`` table is part of every v2 store, so the answer is never None; a store failure raises."""
        rows = read(self._store, lambda conn: conn.execute(_LIVE_TURN_LEASES, (now,)).fetchall())
        return tuple(str(holder) for _key, holder in rows)

    # ── hygiene streak ──────────────────────────────────────────────────────

    def increment_hygiene_failure_streak(self, *, session_key: str) -> int:
        if not session_key:
            return 1
        return int(write(self._store, lambda conn: conn.execute(
            _HYGIENE_BUMP, (session_key, time.time())).fetchone()[0]))

    def reset_hygiene_failure_streak(self, *, session_key: str) -> None:
        if not session_key:
            return
        write(self._store, lambda conn: conn.execute(_HYGIENE_RESET, (session_key,)))

    # ── handoffs ────────────────────────────────────────────────────────────

    def request_handoff(self, *, session_id: SessionId, platform: str, require_settled: bool = False) -> bool:
        def _do(conn: Any) -> int:
            if require_settled:
                reason = handoff_settled_refusal(conn, str(session_id))
                if reason is not None:
                    raise HandoffUnsettled(reason)
            return _handoff_write(conn, _HANDOFF_REQUEST, (str(session_id), platform, time.time()))
        return write(self._store, _do) > 0

    def check_handoff_settled(self, *, session_id: SessionId) -> None:
        def _do(conn: Any) -> None:
            reason = handoff_settled_refusal(conn, str(session_id))
            if reason is not None:
                raise HandoffUnsettled(reason)
        write(self._store, _do)

    def claim_handoff(self, *, session_id: SessionId) -> bool:
        return write(self._store, lambda conn: _handoff_write(conn, _HANDOFF_CLAIM, (str(session_id), time.time()))) > 0

    def complete_handoff(self, *, session_id: SessionId) -> None:
        write(self._store, lambda conn: _handoff_write(conn, _HANDOFF_COMPLETE, (str(session_id), time.time())))

    def fail_handoff(self, *, session_id: SessionId, error: str,
                     only_states: Optional[tuple[HandoffStatus, ...]] = None) -> bool:
        """``only_states`` makes the write a compare-and-swap on the state: a waiter that gives up passes
        ``(pending,)``, since the watcher owns the terminal state of a row it claimed."""
        states = "," + ",".join(HandoffStatus(s).value for s in only_states) + "," if only_states else ""
        return write(self._store, lambda conn: _handoff_write(
            conn, _HANDOFF_FAIL, (error[:500], time.time(), str(session_id), states))) > 0

    def reclaim_stale_running_handoffs(self, *, error: str) -> tuple[SessionId, ...]:
        """A ``running`` row at watcher startup belongs to a previous gateway that died mid-dispatch; it is failed, not
        re-queued, because the dead gateway may already have dispatched the turn."""
        try:
            def _do(conn: Any) -> list[str]:
                found = [row[0] for row in conn.execute(_HANDOFF_RECLAIM, (error[:500], time.time())).fetchall()]
                if found:
                    bump_session_projection_revision(conn)
                return found
            ids = write(self._store, _do)
        except Exception:  # health: allow BLE001 -- the reclaim never raises; it logs the stranded rows
            logger.warning("reclaim_stale_running_handoffs failed; stranded 'running' handoff rows (if any) were left "
                           "in place", exc_info=True)
            return ()
        return tuple(SessionId(sid) for sid in ids)

    def get_handoff(self, *, session_id: SessionId) -> Optional[HandoffState]:
        try:
            row = read(self._store, lambda conn: conn.execute(_HANDOFF_GET, (str(session_id),)).fetchone())
            if row is None or row[0] is None:
                return None
            return HandoffState(state=HandoffStatus(row[0]), platform=row[1], error=row[2])
        except Exception:  # health: allow BLE001 -- handoff state is advisory; a failed read answers no handoff
            return None

    def list_pending_handoffs(self) -> tuple[PendingHandoff, ...]:
        try:
            rows = read(self._store, lambda conn: conn.execute(_HANDOFF_PENDING).fetchall())
            return tuple(PendingHandoff(session_id=SessionId(sid), platform=platform, title=title,
                                        started_at=float(started)) for sid, platform, title, started in rows)
        except Exception:  # health: allow BLE001 -- the watcher polls again; a failed read answers none pending
            return ()

    def has_pending_handoffs(self) -> bool:
        return read(self._store, lambda conn: conn.execute(_HANDOFF_ANY_PENDING).fetchone()) is not None

    # ── delegation ledger ───────────────────────────────────────────────────

    def record_delegation_dispatch(self, *, delegation_id: DelegationId, origin_session: str,
                                   origin_ui_session_id: str, parent_session_id: Optional[SessionId],
                                   dispatched_at: float, owner: OwnerStamp, task: JsonValue,
                                   origin_session_id: str = '',
                                   siblings: Sequence[tuple[DelegationId, JsonValue]] = ()) -> None:
        """The unit and its split siblings in one write, each running with its delivery pending and no attempts
        spent, after their report slots are reserved; an id already stored refuses the whole call."""
        now = time.time()
        rows = [(did, origin_session, origin_ui_session_id, parent_session_id, dispatched_at, now, owner.pid,
                 owner.started_at, json.dumps(payload), origin_session_id)
                for did, payload in ((delegation_id, task), *siblings)]

        def _do(conn: Any) -> None:
            reserve_report_slot(conn, [row[0] for row in rows])
            if conn.executemany(_DISPATCH, rows).rowcount != len(rows):
                raise AuthorityRefusal("admission_conflict", field="delegation_id")
        self._ledger_write(_do)

    def prune_delegation_ledger(self) -> None:
        """Bound settled history (delivered or dropped), preferring delivered records for deletion. A pending row is an
        outstanding report promise, bounded at dispatch, never here. A unit a waiting child reports on is kept out of
        the retention and the cap (``KEEP_PROTECTED_ROUTES``)."""
        cutoff = time.time() - DELEGATION_RETENTION_SECONDS

        def _due(conn: Any) -> bool:
            # The reader's probe (V2GC-N2): a call with nothing past retention and the count under its cap takes no
            # writer; the write below re-checks each step, so a row landing after the probe waits for the next call.
            return (conn.execute(_PRUNE_DUE, (cutoff,)).fetchone() is not None
                    or conn.execute(_TERMINAL_COUNT).fetchone()[0] > DELEGATION_MAX_RETAINED_TERMINAL)

        if not self._store.read_only:
            with translated(), self._store.holder().read(snapshot=True, patience_s=LEDGER_PATIENCE_S) as conn:
                if not _due(conn):  # one snapshot: "nothing due" holds at one point in time
                    return

        def _do(conn: Any) -> None:
            conn.execute(_PRUNE_DELIVERED, (cutoff,))
            (terminal,) = conn.execute(_TERMINAL_COUNT).fetchone()
            if terminal > DELEGATION_MAX_RETAINED_TERMINAL:
                conn.execute(_TERMINAL_CAP, (terminal - DELEGATION_MAX_RETAINED_TERMINAL,))
        self._ledger_write(_do)

    def record_delegation_completion(self, *, delegation_id: DelegationId, state: str, completed_at: float,
                                     event: JsonValue, result: JsonValue,
                                     delivery: Literal["pending", "delivered"] = "pending") -> Optional[DeliveryState]:
        """The finished state, event and result; a ``pending`` completion then waits for delivery, a ``delivered`` one
        (every child of the unit waits on a promised automatic resume) is recorded but never offered. A session stop
        wins over a later offer: the delivery stays ``dropped``. Returns the effective delivery, None for no row."""
        if delivery not in COMPLETION_DELIVERIES:
            raise AuthorityRefusal("invalid_params", field="delivery")
        now = time.time()

        def _do(conn: Any) -> Optional[DeliveryState]:
            payload = _completion_payload(conn, delegation_id, event, result, delivery)
            changed = conn.execute(_COMPLETION, (state, completed_at, now, *payload, delegation_id)).rowcount
            return DeliveryState(payload[2]) if changed else None
        return self._ledger_write(_do)

    def record_unit_child(self, *, delegation_id: DelegationId, entry: Mapping[str, JsonValue]) -> Optional[DeliveryState]:
        """Merge one finished child of a still-running unit into the stored partial by ``task_index``; the caller
        redacts ``entry``, and the stored partial holds only entries redacted that way. Returns the running unit's
        delivery state, None when it is missing or not running."""
        if not isinstance(entry, Mapping):
            raise AuthorityRefusal("invalid_params", field="entry")

        child = json.dumps(dict(entry))
        row = self._ledger_write(lambda conn: conn.execute(_PARTIAL_MERGE, (child, time.time(), delegation_id)).fetchone())
        return None if row is None else DeliveryState(row[0])

    def recover_abandoned_delegations(self, *, recoveries: Sequence[DelegationRecovery],
                                      subagent_recoveries: Sequence[SubagentRecovery] = (),
                                      limits: Optional[SubagentLimits] = None) -> int:
        """Each recovery lands only while its row keeps the state and ``updated_at`` the caller read, after the
        subagent records still held by their dead owners; the caller probes owners and builds each record and event
        outside the transaction."""
        now = time.time()

        def _do(conn: Any) -> int:
            recover_subagents(conn, subagent_recoveries, limits, now)
            recovered = 0
            for recovery in recoveries:
                recovered += conn.execute(_RECOVER, (
                    recovery.completed_at, now,
                    *_completion_payload(conn, recovery.delegation_id, recovery.event, recovery.result,
                                         recovery.delivery, recovery.cancelled_error),
                    recovery.delegation_id, recovery.expected_state, recovery.expected_updated_at)).rowcount
            return recovered
        return self._ledger_write(_do)

    def take_replayable_completions(self) -> tuple[PendingCompletion, ...]:
        """Every finished, undelivered completion to replay, oldest first; one past the replay age cap is dropped,
        unless a live claim holds it (its claimant settles it)."""
        now = time.time()
        return self._ledger_write(lambda conn: _replay_pending(
            conn, conn.execute(_REPLAYABLE, _startup_replay_params(now)).fetchall(), now))

    def sweep_orphaned_completions(self, *, now: float, exclude_ids: frozenset[DelegationId] = frozenset(),
                                   dead_owners: frozenset[RecordedOwner],
                                   lost_ids: frozenset[DelegationId] = frozenset()) -> tuple[PendingCompletion, ...]:
        """The owner probe and the caller's lost copies arrive as ``dead_owners`` and ``lost_ids``; the offer runs in
        the caller after the commit."""
        # The reader's probe (V2GC-N1): when no candidate this sweep owns is exhausted or past the replay age, the
        # sweep writes nothing, and its answer is the offers read here; otherwise the write re-reads and acts.
        mine = [] if self._store.read_only else [
            row for row in self._orphan_rows(now)
            if _orphan_offered(row, exclude_ids=exclude_ids, dead_owners=dead_owners, lost_ids=lost_ids)]
        if not self._store.read_only and not any(
                (row[6] or 0) >= DELEGATION_MAX_DELIVERY_ATTEMPTS or _past_replay_age(now, row[2], row[3]) for row in mine):
            return tuple(PendingCompletion(delegation_id=DelegationId(row[0]), event=json.loads(row[1]),
                                           completed_at=row[2], dispatched_at=row[3]) for row in mine)

        def _do(conn: Any) -> tuple[PendingCompletion, ...]:
            orphans = []
            for row in conn.execute(_ORPHANS, (now - DELEGATION_ORPHAN_STALE_SECONDS,
                                               now - DELEGATION_CLAIM_STALE_SECONDS)).fetchall():
                if not _orphan_offered(row, exclude_ids=exclude_ids, dead_owners=dead_owners, lost_ids=lost_ids):
                    continue
                if (row[6] or 0) >= DELEGATION_MAX_DELIVERY_ATTEMPTS:
                    # Its last claimant died holding the final attempt; converge like release_delivery.
                    conn.execute(_DROP_STALE_REPLAY, (now, row[0]))
                    _exhausted_warning(row[0])
                    continue
                orphans.append(row[:4])
            return _replay_pending(conn, orphans, now)
        return self._ledger_write(_do)

    def _one_row(self, sql: str, params: tuple[Any, ...]) -> bool:
        """One delivery UPDATE; True when exactly one row changed."""
        return bool(self._ledger_write(lambda conn: conn.execute(sql, params).rowcount == 1))

    def mark_delegation_delivered(self, *, delegation_id: DelegationId) -> bool:
        return self._one_row(_MARK_DELIVERED, (time.time(), delegation_id))

    def claim_delivery(self, *, delegation_id: DelegationId, claim_id: str) -> bool:
        """Claim a pending completion for delivery (a stale claim is taken over); each claim spends one attempt, and
        with none left the delivery is dropped (False)."""
        now = time.time()

        def _do(conn: Any) -> bool:
            claimed = claim_pending_delivery(conn, delegation_id, claim_id, now)
            if claimed is not None:
                return claimed
            # Not claimable, or no row: an event created before durable dispatch answers True.
            return conn.execute(_DELIVERY_STATE, (delegation_id,)).fetchone() is None
        return bool(self._ledger_write(_do))

    def release_delivery(self, *, delegation_id: DelegationId, claim_id: str) -> bool:
        """Attempts are counted at claim time; once the budget is spent the row converges to terminal ``dropped``."""
        now = time.time()

        def _do(conn: Any) -> bool:
            if conn.execute(_RELEASE_SPENT, (now, delegation_id, claim_id,
                                             DELEGATION_MAX_DELIVERY_ATTEMPTS)).rowcount == 1:
                _exhausted_warning(delegation_id)
                return True
            return conn.execute(_RELEASE, (now, delegation_id, claim_id)).rowcount == 1
        return bool(self._ledger_write(_do))

    def defer_delivery(self, *, delegation_id: DelegationId, claim_id: str) -> bool:
        """Give the claim back and refund the attempt it spent."""
        return self._one_row(_DEFER, (time.time(), delegation_id, claim_id))

    def drop_delivery(self, *, delegation_id: DelegationId, claim_id: str) -> bool:
        return self._one_row(_DROP, (time.time(), delegation_id, claim_id))

    def complete_delivery(self, *, delegation_id: DelegationId, claim_id: str) -> bool:
        return self._one_row(_COMPLETE, (time.time(), delegation_id, claim_id))

    def reopen_admitted_completion(self, *, delegation_id: DelegationId) -> Optional[PendingCompletion]:
        """A delivered completion goes back to pending (dropped once its attempts are spent); the caller offers the
        returned completion after the commit."""
        now = time.time()

        def _do(conn: Any) -> Optional[PendingCompletion]:
            if conn.execute(_REOPEN_SPENT, (now, delegation_id, DELEGATION_MAX_DELIVERY_ATTEMPTS)).rowcount == 1:
                _exhausted_warning(delegation_id)
                return None
            if conn.execute(_REOPEN, (now, delegation_id)).rowcount != 1:
                return None
            offered = _replay_pending(conn, conn.execute(_REPLAY_ONE, (delegation_id,)).fetchall(), now)
            return offered[0] if offered else None
        return self._ledger_write(_do)

    def delete_unscheduled_delegation(self, *, delegation_id: DelegationId, registration_id: str) -> None:
        """The cleanup of a dispatch whose submit was never scheduled: only that registration's local running row, and
        only while it has no results."""
        self._ledger_write(lambda conn: conn.execute(_DELETE, (delegation_id, registration_id)))

    def get_delegation(self, *, delegation_id: DelegationId) -> Optional[DelegationRecord]:
        """The ledger row; the caller redacts ``result``."""
        row = self._ledger_read(lambda conn: conn.execute(_GET, (delegation_id,)).fetchone())
        return None if row is None else DelegationRecord(
            delegation_id=delegation_id, origin_session=row[0], state=row[1], dispatched_at=row[2],
            completed_at=row[3], result=json.loads(row[4]) if row[4] else None,
            delivery_state=DeliveryState(row[5]), delivery_attempts=row[6], origin_session_id=row[7] or "")

    def list_finished_delegations(self, *, origin_ui_session_id: str = '', parent_session_id: str = '',
                                  limit: int = 20, now: Optional[float] = None,
                                  parent_session_ids: Collection[str] = ()) -> tuple[FinishedDelegationRow, ...]:
        """A session's delegations finished inside the failure window, newest first across every selector (each of
        ``parent_session_ids`` is one more parent selector) in one read; the caller expands failed tasks."""
        parents = sorted({parent_session_id, *parent_session_ids} - {''})
        if not origin_ui_session_id and not parents:
            return ()
        cutoff = (now if now is not None else time.time()) - DELEGATION_FAILURE_WINDOW_SECONDS
        rows = self._ledger_read(lambda conn: conn.execute(
            _FINISHED, (origin_ui_session_id or "", json.dumps(parents), cutoff, limit)).fetchall())
        return tuple(FinishedDelegationRow(
            delegation_id=DelegationId(did), state=state, dispatched_at=dispatched_at, completed_at=completed_at,
            task=_json_object(task_text), result=_json_object(result_text))
            for did, state, dispatched_at, completed_at, task_text, result_text in rows)

    def list_inflight_delegations(self) -> tuple[InflightDelegation, ...]:
        """The candidates of ``recover_abandoned_delegations``, with the ``updated_at`` its conditional update
        compares."""
        rows = self._ledger_read(lambda conn: conn.execute(_INFLIGHT).fetchall())
        return tuple(InflightDelegation(
            delegation_id=DelegationId(did), origin_session=route, origin_ui_session_id=origin_ui,
            parent_session_id=parent_id, dispatched_at=dispatched_at, owner_pid=pid, owner_started_at=started,
            task=json.loads(task_text or "{}"), origin_session_id=origin_sid or "",
            result=json.loads(result_text) if result_text else None, state=last_state, updated_at=updated_at)
            for (did, route, origin_ui, parent_id, dispatched_at, pid, started, task_text, origin_sid, result_text,
                 last_state, updated_at) in rows)

    def list_active_delegation_owners(self) -> Optional[tuple[RecordedOwner, ...]]:
        """The owner stamp of every delegation in ``running``, ``stalling`` or ``finalizing``, NULLs kept, whatever its
        process state (the caller judges liveness). ``delegations`` is part of every v2 store, so the answer is never
        None; a store failure raises."""
        rows = read(self._store, lambda conn: conn.execute(_ACTIVE_OWNERS).fetchall())
        return tuple(RecordedOwner(pid=pid, started_at=started) for pid, started in rows)

    def has_replayable_completions(self) -> bool:
        return self._ledger_read(lambda conn: conn.execute(
            _HAS_REPLAYABLE, _startup_replay_params(time.time())).fetchone()) is not None

    def _orphan_rows(self, now: float) -> list[Any]:
        return self._ledger_read(lambda conn: conn.execute(
            _ORPHANS, (now - DELEGATION_ORPHAN_STALE_SECONDS, now - DELEGATION_CLAIM_STALE_SECONDS)).fetchall())

    def list_orphan_completion_owners(self, *, now: float) -> frozenset[RecordedOwner]:
        """The owner stamps of the completions ``sweep_orphaned_completions`` would consider."""
        return frozenset(RecordedOwner(pid=row[4], started_at=row[5]) for row in self._orphan_rows(now))

    def list_orphan_completions(self, *, now: float) -> tuple[OrphanCompletion, ...]:
        return tuple(OrphanCompletion(delegation_id=DelegationId(row[0]),
                                      owner=RecordedOwner(pid=row[4], started_at=row[5]), updated_at=row[7])
                     for row in self._orphan_rows(now))

    def list_orphan_completion_offers(self, *, now: float, exclude_ids: frozenset[DelegationId] = frozenset(),
                                      dead_owners: frozenset[RecordedOwner],
                                      lost_ids: frozenset[DelegationId] = frozenset()) -> tuple[PendingCompletion, ...]:
        """The completions ``sweep_orphaned_completions`` returns for the same arguments, read before its drops
        commit."""
        return tuple(
            PendingCompletion(delegation_id=DelegationId(row[0]), event=json.loads(row[1]), completed_at=row[2],
                              dispatched_at=row[3])
            for row in self._orphan_rows(now)
            if _orphan_offered(row, exclude_ids=exclude_ids, dead_owners=dead_owners, lost_ids=lost_ids)
            and (row[6] or 0) < DELEGATION_MAX_DELIVERY_ATTEMPTS and not _past_replay_age(now, row[2], row[3]))

    def get_admitted_completion(self, *, delegation_id: DelegationId) -> Optional[PendingCompletion]:
        """The completion ``reopen_admitted_completion`` returns, read before the reopen commits."""
        row = self._ledger_read(lambda conn: conn.execute(_ADMITTED, (delegation_id,)).fetchone())
        if (row is None or row[3] >= DELEGATION_MAX_DELIVERY_ATTEMPTS
                or _past_replay_age(time.time(), row[1], row[2])):
            return None
        return PendingCompletion(delegation_id=delegation_id, event=json.loads(row[0]), completed_at=row[1],
                                 dispatched_at=row[2])


register_repository("coordination", SQLiteV2CoordinationRepository, {"transactional_claims": True})
