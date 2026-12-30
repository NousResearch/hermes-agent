"""The admission ledger's write transactions on sqlite-v2: admit, claim and its return, settlement, cancellation, the
steering handoff, unknown marking, rehoming, retargeting, boot recovery and the operator's resolution of an unknown
turn. Each runs in one ``state.db`` write transaction; the transcript-touching ones (a ``/retry`` rewrite, a turn
boundary) take transcript patience and carry the queued usage rows.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from typing import Any, Callable, Literal, Mapping, Optional, cast

from persistence.authority.admissions import (
    AdmissionWait, check_batch, check_return_batch, merged_wait, raise_gate, wait_values, wait_view,
)
from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX, ADMITTED_REQUEST_CONFLICT, STEERING
from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import CHILD_SEPARATOR
from session_rules.results import compact_result

from .. import sql_registry
from .._holder import ACTIVITY_WRITE_PATIENCE_S, TRANSCRIPT_WRITE_PATIENCE_S
from ..conversation._parts import SPILL_BYTES
from ..conversation._payloads import _PUT
from ..ddl.state import turn_typed
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._admissions_extras import (
    authorize_admission, check_replaced_input, close_discarded_turn, prepare_boundary, prepare_rewrite,
    replacement_binding,
)
from ._admissions_hold import add_held, held_requests, parse_hold, release_hold
from ._admissions_rows import (
    COLS, IDENTITY, WAIT_PREFIX, TurnRow, admission, admission_digest, bump_revision, check_epoch, digest_of,
    drop_meta, encode_result, encoded_admission, encoded_payload, execution_rows, fence_epoch, get_meta,
    local_relatives, physical_target, put_meta, requeue_transfer, require_session, result_text, retire_workers,
    runtime_lineage, settle_transfers, settled_row, sync_turn_clock, text, tombstone_row,
)
from ._shared import compression_relatives

__all__ = [
    "admit", "cancel", "claim", "clear_wait", "hold_queue", "mark_unknown", "record_wait", "recover", "rehome_queued",
    "release_queue_hold", "resolve_unknown", "retarget_automation", "retired_identity", "retired_replay",
    "return_claim", "revert_steer", "send_next", "settle", "steer",
]

logger = logging.getLogger("hermes_state")

# The admission's fences in one read: the epoch, the target, its retirement, its queued count, its queue hold.
_ADMIT_FACTS = sql_registry.declare(
    "admissions.admit.facts", "hot write",
    """SELECT (SELECT MAX(epoch) FROM epochs),
       EXISTS (SELECT 1 FROM sessions WHERE id = ?1),
       EXISTS (SELECT 1 FROM receipts WHERE key = 'retired_session:' || ?1 AND kind = 'retired_session'),
       (SELECT COUNT(*) FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status = 'queued'),
       (SELECT value FROM state_meta WHERE key = 'gateway.queue_hold.v1.' || ?1)""")
# The store-wide admission sequence (the protocol's ``seq``): later admissions are strictly greater on every session,
# and a deleted or vacuumed turn never lets a later one reuse its number. The admission's ordinal is the value.
_ALLOCATE = sql_registry.declare(
    "admissions.admit.allocate", "hot write",
    "UPDATE store SET admission_seq = admission_seq + 1 WHERE singleton = 1 RETURNING admission_seq")
_INSERT = sql_registry.declare(
    "admissions.admit.insert", "hot write",
    f"""INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json,
                  payload_digest, owner_epoch, admitted_at, p_platform, p_no_automation, p_api_media_type, p_api_history_type, p_att_media_type, p_native_media_type)
VALUES (?1, ?2, ?16, ?3, ?4, ?5, 'queued', ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
RETURNING {COLS}""")
_REQUEST_OF = sql_registry.declare(
    "admissions.request_of", "hot write", "SELECT request_id FROM turns WHERE id = ?1")
_RETIRED_FACTS = sql_registry.declare(
    "admissions.retired.facts", "hot read",
    """SELECT (SELECT MAX(epoch) FROM epochs),
       EXISTS (SELECT 1 FROM receipts WHERE key = 'retired_session:' || ?1 AND kind = 'retired_session')""")
_RETIRED_IDENTITY = sql_registry.declare(
    "admissions.retired.identity", "hot read",
    """SELECT substr(key, 16), principal_id, session_id, request_id, digest, result_json FROM receipts
WHERE session_id = ?1 AND kind = 'turn_tombstone' AND principal_id = ?2 AND request_id = ?3 ORDER BY key""",
    reason="one session's tombstones (its receipts_session range); the caller takes the first, so a duplicated "
           "identity is read in key order",
    expect="receipts_session")
# The claim's head: the first queued redirect, else the first queued row (a redirect runs alone before ordinary input).
_HEAD = """WITH head(id) AS (SELECT COALESCE(
    (SELECT id FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status = 'queued' AND intent = 'redirect'
     ORDER BY ordinal LIMIT 1),
    (SELECT id FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status = 'queued'
     ORDER BY ordinal LIMIT 1)))
"""
# The claim's fences and its head in one read: the epoch, the session, the started or unknown rows, the queued head
# (and the owner epoch it holds while queued), the transcript high-water mark (``messages.id`` is global), the head's
# request id, the session's queue hold and whether the head holds a stale wait record.
_CLAIM_FACTS = sql_registry.declare(
    "admissions.claim.facts", "hot write",
    _HEAD + """SELECT (SELECT MAX(epoch) FROM epochs),
       EXISTS (SELECT 1 FROM sessions WHERE id = ?1),
       (SELECT group_concat(status) FROM turns
        WHERE session_id = ?1 AND status != 'terminal' AND status IN ('started', 'unknown')),
       head.id,
       (SELECT owner_epoch FROM turns WHERE id = head.id),
       (SELECT COALESCE(MAX(id), 0) FROM messages),
       (SELECT request_id FROM turns WHERE id = head.id),
       (SELECT value FROM state_meta WHERE key = 'gateway.queue_hold.v1.' || ?1),
       EXISTS (SELECT 1 FROM state_meta WHERE key = 'gateway.admission.wait.v1.' || head.id)
FROM head""",
    reason="the head is one row (a COALESCE of two LIMIT 1 seeks on the session's live turns), read once",
    expect="SCAN head")
_SIBLINGS = sql_registry.declare(
    "admissions.claim.siblings", "hot write",
    f"""SELECT {COLS} FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status = 'queued'
  AND ordinal > (SELECT ordinal FROM turns WHERE id = ?2) ORDER BY ordinal LIMIT ?3 + 0""")
_LIVE_WORKERS = sql_registry.declare(
    "admissions.workers.live", "hot write",
    """SELECT DISTINCT status FROM runs
WHERE session_id IN (SELECT value FROM json_each(?1)) AND status IN ('registered', 'running', 'unknown')""",
    reason="the claimed session's runtime lineage (a JSON array of its compression and local relatives, capped), "
           "each a runs_session_status seek; the distinct sort holds at most the four live statuses",
    expect="runs_session_status")
# :data:`_CLAIM_FACTS` with :data:`_LIVE_WORKERS` (``?2``, as a comma list), in one read: a claim that found no queued
# head judges the turns and the workers at one moment.
_CLAIM_STATE = sql_registry.declare(
    "admissions.claim.state", "hot read",
    _HEAD + """SELECT (SELECT MAX(epoch) FROM epochs),
       EXISTS (SELECT 1 FROM sessions WHERE id = ?1),
       (SELECT group_concat(status) FROM turns
        WHERE session_id = ?1 AND status != 'terminal' AND status IN ('started', 'unknown')),
       head.id,
       (SELECT owner_epoch FROM turns WHERE id = head.id),
       (SELECT COALESCE(MAX(id), 0) FROM messages),
       (SELECT group_concat(status) FROM (SELECT DISTINCT status FROM runs
        WHERE session_id IN (SELECT value FROM json_each(?2)) AND status IN ('registered', 'running', 'unknown')))
FROM head""",
    reason="the claimed session's runtime lineage (a JSON array of its compression and local relatives, capped), "
           "each a runs_session_status seek; the distinct sort holds at most the four live statuses",
    expect="runs_session_status")
_NEXT_GENERATION = sql_registry.declare(
    "admissions.generation.next", "hot write",
    """INSERT INTO leases(session_id, resource, generation, revision) VALUES (?1, 'turn', 1, 0)
ON CONFLICT(session_id, resource) DO UPDATE SET generation = generation + 1
RETURNING generation""")
_GENERATION = sql_registry.declare(
    "admissions.generation", "hot write",
    "SELECT generation FROM leases WHERE session_id = ?1 AND resource = 'turn'")
_SET_GENERATION = sql_registry.declare(
    "admissions.generation.set", "hot write",
    "UPDATE leases SET generation = ?2 WHERE session_id = ?1 AND resource = 'turn'")
_START = sql_registry.declare(
    "admissions.claim.start", "hot write",
    f"""UPDATE turns SET status = 'started', owner_epoch = ?2, generation = ?3, transcript_mark = ?4, started_at = ?5
WHERE id = ?1 AND status = 'queued' RETURNING {COLS}""")
_CLAIM_WORKER = sql_registry.declare(
    "admissions.return.worker", "hot write",
    """SELECT 1 FROM runs WHERE session_id IN (SELECT value FROM json_each(?1)) AND owner_epoch = ?2
  AND generation = ?3 LIMIT 1""",
    reason="the turn's own sessions (a JSON array of at most two ids), each a runs_session_status range",
    expect="SEARCH runs USING INDEX runs_session_status")
_CLAIM_ORIGIN_WORKER = sql_registry.declare(
    "admissions.return.origin_worker", "hot write",
    "SELECT 1 FROM runs WHERE origin_turn_id = ?1 AND owner_epoch = ?2 AND generation = ?3 LIMIT 1")
_CLAIM_TRANSFER = sql_registry.declare(
    "admissions.return.transfer", "hot write",
    """SELECT 1 FROM turns WHERE session_id = ?1 AND status = 'terminal' AND outcome = 'steering' AND owner_epoch = ?2
  AND generation = ?3 LIMIT 1""")
_UNSTART = sql_registry.declare(
    "admissions.return.unstart", "hot write",
    """UPDATE turns SET status = 'queued', owner_epoch = ?2, generation = NULL, transcript_mark = NULL, started_at = NULL
WHERE id = ?1 AND status = 'started'""")
# The settlement's fences in one read: the epoch, the row, its session and the session's generation, the claim's
# transcript mark, how many live rows share its execution (a grouped claim's members), whether it holds a wait
# record and whether its worker holds a detached declaration or hold (main c718d90ae82). The terminal update returns only what it changed beyond the stored result (the row read before it carries
# the rest).
_SETTLE_FACTS = sql_registry.declare(
    "admissions.settle.facts", "hot write",
    f"""SELECT (SELECT MAX(epoch) FROM epochs), EXISTS (SELECT 1 FROM sessions s WHERE s.id = t.session_id),
       (SELECT l.generation FROM leases l WHERE l.session_id = t.session_id AND l.resource = 'turn'),
       t.transcript_mark,
       (SELECT COUNT(*) FROM turns m WHERE m.session_id = t.session_id AND m.status != 'terminal'
        AND m.status IN ('started', 'unknown') AND m.owner_epoch IS t.owner_epoch AND m.generation = t.generation),
       EXISTS (SELECT 1 FROM state_meta WHERE key = 'gateway.admission.wait.v1.' || t.id),
       EXISTS (SELECT 1 FROM state_meta WHERE key IN ('gateway.detached_worker.v1.admission-worker:' || t.id,
                                                      'gateway.detached_worker_hold.v1.admission-worker:' || t.id)),
       {", ".join("t." + c.strip() for c in COLS.split(","))}
FROM turns t WHERE t.id = ?1""")
_MARK = sql_registry.declare("admissions.transcript_mark", "hot write", "SELECT transcript_mark FROM turns WHERE id = ?1")
_TERMINAL = sql_registry.declare(
    "admissions.settle.terminal", "hot write",
    """UPDATE turns SET status = 'terminal', outcome = ?2, result_text = COALESCE(?3, result_text),
                 result_sha256 = COALESCE(?5, result_sha256), settled_at = ?4
WHERE id = ?1 RETURNING status, outcome""")
# The outbox: one pending delivery per live subscription of the settled turn's session (subscriptions_session).
_OUTBOX = sql_registry.declare(
    "admissions.settle.outbox", "hot write",
    """INSERT OR IGNORE INTO deliveries(id, turn_id, subscription_id, state, created_at, updated_at)
SELECT lower(hex(randomblob(16))), ?1, id, 'pending', ?3, ?3 FROM subscriptions
WHERE session_id = ?2 AND ended_at IS NULL""")
_CANCEL = sql_registry.declare(
    "admissions.cancel.queued", "hot write",
    f"""UPDATE turns SET status = 'terminal', outcome = 'cancelled', settled_at = ?2 WHERE id = ?1 AND status = 'queued'
RETURNING {COLS}""")
_STARTED_CLAIM = sql_registry.declare(
    "admissions.steer.claim", "hot write",
    """SELECT 1 FROM turns INDEXED BY p1_turns_live_cover
WHERE session_id = ?1 AND status != 'terminal' AND status = 'started' AND owner_epoch = ?2 AND generation = ?3 LIMIT 1""",
    reason="the session's live turns (the p1_turns_live_cover partial index), pinned: without statistics the planner "
           "takes the (session_id, ordinal) key on the rowid form and reads every turn of the session",
    expect="SEARCH turns USING INDEX p1_turns_live_cover (session_id=?)")
_STEER = sql_registry.declare(
    "admissions.steer", "hot write",
    f"""UPDATE turns SET status = 'terminal', outcome = 'steering', owner_epoch = ?2, generation = ?3, settled_at = ?4
WHERE id = ?1 AND status = 'queued' RETURNING {COLS}""")
# Every started member of the execution goes with it: one lost turn, one operator resolution.
_MARK_UNKNOWN = sql_registry.declare(
    "admissions.mark_unknown", "hot write",
    """UPDATE turns SET status = 'unknown'
WHERE session_id = ?1 AND status != 'terminal' AND status = 'started' AND owner_epoch = ?2 AND generation = ?3""")
_HAS_UNKNOWN = sql_registry.declare(
    "admissions.unknown_on", "hot write",
    "SELECT 1 FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status = 'unknown' LIMIT 1")
_QUEUED_PREFIX = sql_registry.declare(
    "admissions.rehome.rows", "hot write",
    f"""SELECT {COLS} FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status = 'queued'
  AND substr(principal_id, 1, ?2) = ?3 ORDER BY ordinal""")
_REHOME = sql_registry.declare(
    "admissions.rehome", "hot write",
    "UPDATE turns SET session_id = ?2, payload_digest = ?3 WHERE id = ?1 AND status = 'queued'")
_QUEUED_OF = sql_registry.declare(
    "admissions.retarget.rows", "hot write",
    f"""SELECT {COLS} FROM turns WHERE session_id = ?1 AND status != 'terminal' AND status = 'queued'
  AND principal_id = ?2 ORDER BY ordinal""")
_RETARGET = sql_registry.declare(
    "admissions.retarget", "hot write",
    "UPDATE turns SET payload_json = ?2, p_platform = ?4, p_no_automation = ?5, p_api_media_type = ?6, p_api_history_type = ?7, "
    "p_att_media_type = ?8, p_native_media_type = ?9, payload_digest = ?3 WHERE id = ?1 AND status = 'queued'")
_STALE_CHILDREN = sql_registry.declare(
    "admissions.recover.children", "maintenance",
    """SELECT id, session_id FROM runs WHERE kind = 'child' AND status IN ('registered', 'running', 'unknown')
  AND owner_epoch != ?1""")
_END_CHILD_SESSION = sql_registry.declare(
    "admissions.recover.end_child", "maintenance",
    "UPDATE sessions SET ended_at = ?2, end_reason = 'agent_close' WHERE id = ?1 AND ended_at IS NULL")
_UNKNOWN_WORKERS = sql_registry.declare(
    "admissions.recover.workers", "maintenance",
    """UPDATE runs SET status = 'unknown', updated_at = ?2
WHERE kind IN ('cron', 'child', 'compute', 'kanban') AND status IN ('registered', 'running') AND owner_epoch != ?1""")
_LOST_STEERS = sql_registry.declare(
    "admissions.recover.steers", "maintenance",
    "UPDATE turns SET outcome = 'interrupted' WHERE status = 'terminal' AND outcome = 'steering' AND owner_epoch != ?1",
    reason="boot recovery, once per owner start: the in-flight steers only (the sc3_steers_narrow partial index on "
           "terminal 'steering' rows)",
    expect="SEARCH turns USING INDEX sc3_steers_narrow (outcome=?)")
_UNKNOWN_TURNS = sql_registry.declare(
    "admissions.recover.turns", "maintenance",
    """UPDATE turns SET status = 'unknown' WHERE status != 'terminal' AND status = 'started' AND owner_epoch != ?1
RETURNING session_id""",
    reason="boot recovery: the live turns only (the p1_turns_live_cover partial index)",
    expect="p1_turns_live_cover")


def _write(holder: Any, fn: Any, *, transcript: bool = False) -> Any:
    if transcript:
        return holder.write(fn, patience_s=TRANSCRIPT_WRITE_PATIENCE_S, flush_usage=True)
    return holder.write(fn)


class _Stage(Exception):
    """Raised inside a write that needs a body committed (or a rewrite prepared) before it can finish: the write
    rolls back, the stage runs outside it, and the write runs again."""

    def __init__(self, run: Callable[[], None]) -> None:
        super().__init__("stage before write")
        self.run = run


def _staged(holder: Any, fn: Any, *, transcript: bool = False, stages: int = 2) -> Any:
    """``fn`` in one write, rerun after each stage it asks for (each stage is asked for at most once; ``stages`` is
    how many distinct ones it may ask for)."""
    for _ in range(stages + 1):
        try:
            return _write(holder, fn, transcript=transcript)
        except _Stage as stage:
            stage.run()
    raise AuthorityRefusal("storage_unavailable")


class _Result:
    """A settled result's stored form: inline text, or the digest of its body in payloads.db once that body is
    committed (bodies over the spill size)."""

    def __init__(self, holder: Any, result: Mapping[str, Any]) -> None:
        self.holder, self.result, self.spilled = holder, result, set()
        self.done: dict[str, tuple[Optional[str], Optional[str]]] = {}

    def columns(self, row: Mapping[str, Any]) -> tuple[Optional[str], Optional[str]]:
        """The stored columns for ``row`` (the result compacted against its own text), computed once per row."""
        if row["id"] not in self.done:
            self.done[row["id"]] = self._columns(row["payload"])
        return self.done[row["id"]]

    def _columns(self, payload: Any) -> tuple[Optional[str], Optional[str]]:
        user = payload.get("text") if isinstance(payload, dict) else None
        stored = result_text(encode_result(compact_result(dict(self.result), user_message=user)))
        data = stored.encode("utf-8")
        if len(data) <= SPILL_BYTES:
            return stored, None
        sha = hashlib.sha256(data).hexdigest()
        if sha not in self.spilled:
            raise _Stage(lambda: self._spill(sha, data))
        return None, sha

    def _spill(self, sha: str, data: bytes) -> None:
        self.holder.write(lambda conn: conn.execute(_PUT, (sha, len(data), "application/json", data, time.time())),
                          file="payloads", patience_s=TRANSCRIPT_WRITE_PATIENCE_S)
        self.spilled.add(sha)


# ------------------------------------------------------------------ admit

def retired_identity(conn: Any, *, principal_id: str, session_id: str, request_id: str, digest: str) -> TurnRow:
    """On a retired target: the tombstone of the exact retry, ``not_found`` for an unseen identity,
    ``admission_conflict`` for another digest."""
    found = conn.execute(_RETIRED_IDENTITY, (session_id, principal_id, request_id)).fetchone()
    if found is None:
        raise AuthorityRefusal("not_found")
    row = tombstone_row(*found)
    if row["payload_digest"] != digest:
        raise AuthorityRefusal("admission_conflict", **ADMITTED_REQUEST_CONFLICT)
    return row


def retired_replay(holder: Any, *, epoch: int, principal_id: str, session_id: str, request_id: str,
                   payload: Mapping[str, Any], intent: str) -> Optional[TurnRow]:
    for value in (principal_id, session_id, request_id):
        text(value)
    _stored, _canonical, digest = encoded_admission(session_id, payload, intent)
    with holder.read() as conn:
        current, retired = conn.execute(_RETIRED_FACTS, (session_id,)).fetchone()
        fence_epoch(epoch, current)
        if not retired:
            return None
        return retired_identity(conn, principal_id=principal_id, session_id=session_id, request_id=request_id,
                                digest=digest)


def _fenced(conn: Any, session_id: str) -> bool:
    """Whether an ``unknown`` turn on the session or an ``unknown`` worker on its runtime lineage fences its FIFO (the
    fence ``claim`` refuses ``unknown_execution`` on)."""
    if conn.execute(_HAS_UNKNOWN, (session_id,)).fetchone() is not None:
        return True
    lineage = json.dumps(sorted(runtime_lineage(conn, session_id)))
    return any(status == "unknown" for (status,) in conn.execute(_LIVE_WORKERS, (lineage,)))


def _admit_hold(conn: Any, *, session_id: str, request_id: str, stored_hold: Optional[str], replaced: tuple,
                inherits_hold_from: Optional[str], resumes_hold: bool) -> tuple[bool, bool]:
    """The queue hold's change in the write that creates the row: a held request this one replaces (``replaced``) or
    moves from (``inherits_hold_from``) holds this one; ``resumes_hold`` releases the hold unless the FIFO is fenced.
    Returns ``(held, kept)`` for :class:`AdmissionHold`."""
    held = parse_hold(session_id, stored_hold)
    holds = bool(held) and any(
        (found := conn.execute(_REQUEST_OF, (previous,)).fetchone()) is not None and found[0] in held
        for previous in replaced if previous is not None)
    if inherits_hold_from is not None and request_id in held_requests(conn, inherits_hold_from):
        holds = True
    if holds:
        held = add_held(conn, session_id, (request_id,), held)
    kept = False
    if resumes_hold:
        kept = _fenced(conn, session_id)
        if not kept and (stored_hold is not None or holds):
            release_hold(conn, session_id)
            held = frozenset()
    return request_id in held, kept


def admit(holder: Any, *, epoch: int, principal_id: str, session_id: str, request_id: str,
          payload: Mapping[str, Any], intent: str, gate: Any, replaces: Any, supersedes: Any, api_target: Any,
          rewrite: Any, hosted: Any, fold: Any, resumes_hold: bool = False, inherits_hold_from: Optional[str] = None,
          hold_result: Any = None) -> tuple[TurnRow, bool]:
    for value in (principal_id, session_id, request_id):
        text(value)
    if intent not in ("queue", "steer", "redirect"):
        raise AuthorityRefusal("invalid_params")
    stored, _canonical, digest = encoded_admission(session_id, payload, intent)
    typed = turn_typed(payload)  # from the same snapshot as ``stored``: the gate below may hold the caller's mapping
    prepared: list[Any] = [None]
    if hold_result is not None:  # stamped only by the write that creates the row
        hold_result.held = hold_result.kept = False

    def prepare() -> None:
        prepared[0] = prepare_rewrite(holder, rewrite)

    def write(conn: Any) -> tuple[TurnRow, bool]:
        if hold_result is not None:  # this attempt's outcome only: a retried write starts over
            hold_result.held = hold_result.kept = False
        current, exists, retired, queued, stored_hold = conn.execute(_ADMIT_FACTS, (session_id,)).fetchone()
        fence_epoch(epoch, current)
        if retired:
            return retired_identity(conn, principal_id=principal_id, session_id=session_id, request_id=request_id,
                                    digest=digest), False
        if not exists:
            raise AuthorityRefusal("not_found")
        found = conn.execute(IDENTITY, (principal_id, session_id, request_id)).fetchone()
        if found is not None:
            old = TurnRow.of(found)
            if old["payload_digest"] != digest:
                raise AuthorityRefusal("admission_conflict", **ADMITTED_REQUEST_CONFLICT)
            if replaces is not None:
                check_replaced_input(conn, replaces.admission_id,
                                     replacement_binding(principal_id, session_id, request_id))
            return old, False
        # The cap holds behind an unknown head too: a paused FIFO must not grow without bound.
        if queued >= ADMISSION_QUEUE_MAX:
            logger.warning("Admission refused (queue_full) for session %s: %d/%d queued (principal=%s)",
                           session_id, queued, ADMISSION_QUEUE_MAX, principal_id)
            raise AuthorityRefusal("queue_full")
        raise_gate(gate)
        # Only a new admission rewrites: an exact replay never encodes or spills the replacement.
        if rewrite is not None and prepared[0] is None:
            raise _Stage(prepare)
        now = time.time()
        authorize_admission(conn, holder, principal_id=principal_id, session_id=session_id, request_id=request_id,
                            replaces=replaces, supersedes=supersedes, api_target=api_target, rewrite=prepared[0],
                            hosted=hosted, fold=fold, now=now)
        replaced = (replaces and replaces.admission_id, supersedes, fold and fold.admission_id)
        held, kept = _admit_hold(conn, session_id=session_id, request_id=request_id, stored_hold=stored_hold,
                                 replaced=replaced, inherits_hold_from=inherits_hold_from, resumes_hold=resumes_hold)
        if hold_result is not None:  # ``kept`` is the fence's decision: an empty stored hold says nothing of it
            hold_result.held, hold_result.kept = held, kept
        (ordinal,) = conn.execute(_ALLOCATE).fetchone()
        row = conn.execute(_INSERT, (uuid.uuid4().hex, session_id, principal_id, request_id, intent, stored, digest,
                                     epoch, now, *typed, ordinal)).fetchone()
        return TurnRow.of(row), True

    return _staged(holder, write, transcript=rewrite is not None)


# ------------------------------------------------------------------ claim and its return

def _refusals(facts: Any, *, epoch: int, gate: Any) -> set[str]:
    """The refusals a claim's facts decide, in order (the epoch fence, the gate, the session, an unknown turn), and
    the statuses of the session's started or unknown turns."""
    current, exists, blocked = facts[:3]
    fence_epoch(epoch, current)
    raise_gate(gate)
    if not exists:
        raise AuthorityRefusal("not_found")
    blocked = set(str(blocked or "").split(",")) - {""}
    if "unknown" in blocked:
        raise AuthorityRefusal("unknown_execution")
    return blocked


def _decide(blocked: set[str], workers: set[str], head_id: Any, head_epoch: Any, mark: Any, *, head: Any,
            any_head: Any) -> Any:
    """``None`` or ``False`` when nothing is claimed, else ``(head id, head's owner epoch, transcript mark)``."""
    if "unknown" in workers:
        raise AuthorityRefusal("unknown_execution")
    if blocked or workers:
        return None
    if head is not any_head and head_id != head:
        return False
    if head_id is None:
        return None
    return head_id, head_epoch, mark


def claim(holder: Any, *, epoch: int, session_id: str, gate: Any, head: Any, any_head: Any,
          batch: tuple[str, ...] = ()) -> Any:
    """The head is read on a reader first, in one statement without a transaction. A queued head takes the writer,
    which checks everything again. No queued head: the refusals those facts decide stand as read (one gate call),
    and the workers and the head are judged on one read snapshot that reads the turns again with the workers; no
    write transaction opens.

    A claim returns ``(members, mark)``: each started member's row with the owner epoch it held while queued, the head
    first and then its ``batch`` siblings, all at one generation (one execution)."""
    batch = check_batch(head if isinstance(head, str) else None, batch)
    with holder.read() as conn:
        facts = conn.execute(_CLAIM_FACTS, (session_id,)).fetchone()
    if facts[3] is None:
        _refusals(facts, epoch=epoch, gate=gate)
        with holder.read(snapshot=True) as conn:
            lineage = json.dumps(sorted(runtime_lineage(conn, session_id)))
            state = conn.execute(_CLAIM_STATE, (session_id, lineage)).fetchone()
        if state[3] is None:
            blocked = _refusals(state, epoch=epoch, gate=None)
            workers = set(str(state[6] or "").split(",")) - {""}
            return _decide(blocked, workers, *state[3:6], head=head, any_head=any_head)
        # A head queued since the first read: the write judges it.

    def write(conn: Any) -> Any:
        facts = conn.execute(_CLAIM_FACTS, (session_id,)).fetchone()
        blocked = _refusals(facts, epoch=epoch, gate=gate)
        local = local_relatives(conn, session_id)
        workers = {row[0] for row in conn.execute(
            _LIVE_WORKERS, (json.dumps(sorted(compression_relatives(conn, local))),))}
        found = _decide(blocked, workers, *facts[3:6], head=head, any_head=any_head)
        if found is None or found is False:
            return found
        head_id, head_epoch, mark = found
        siblings: list[TurnRow] = []
        if batch:
            siblings = [TurnRow.of(r) for r in conn.execute(_SIBLINGS, (session_id, head_id, len(batch))).fetchall()]
            if tuple(sibling["id"] for sibling in siblings) != batch:
                return False
        # A person's Stop holds these rows until they resume the queue (``hold_queue``), across restarts.
        if parse_hold(session_id, facts[7]) & {facts[6], *(sibling["request_id"] for sibling in siblings)}:
            raise AuthorityRefusal("queue_held")
        (generation,) = conn.execute(_NEXT_GENERATION, (session_id,)).fetchone()
        members = []
        started_at = time.time()
        for member_id, queued_epoch in ((head_id, head_epoch), *((s["id"], s["owner_epoch"]) for s in siblings)):
            started = conn.execute(_START, (member_id, epoch, generation, mark, started_at)).fetchone()
            if started is None:
                raise AuthorityRefusal("stale_generation")
            members.append((TurnRow.of(started), queued_epoch))
        sync_turn_clock(conn, session_id, local)
        # A fresh claim starts with no wait: a returned claim's generation is reused, so its record must not read on.
        if facts[8] or siblings:
            drop_meta(conn, (WAIT_PREFIX + row["id"] for row, _epoch in members))
        return members, int(mark)
    return _write(holder, write)


def _lease_generation(conn: Any, session_id: str) -> int:
    row = conn.execute(_GENERATION, (session_id,)).fetchone()
    return int(row[0]) if row else 0


def return_claim(holder: Any, *, epoch: int, admission_id: str, generation: int,
                 queued_owner_epoch: Optional[int], batch: Optional[Mapping[str, Optional[int]]] = None) -> TurnRow:
    """Every member of the execution goes back to the queue, each with its own queued owner epoch (``batch`` names
    the other members exactly)."""
    def write(conn: Any) -> TurnRow:
        check_epoch(conn, epoch)
        row = admission(conn, admission_id)
        if row["status"] == "queued" and row["generation"] is None:
            return row
        if (row["status"] != "started" or row["owner_epoch"] != epoch or type(generation) is not int
                or row["generation"] != generation):
            raise AuthorityRefusal("stale_generation")
        session_id = row["session_id"]
        targets = sorted({session_id, physical_target(conn, session_id)})
        if (_lease_generation(conn, session_id) != generation
                or conn.execute(_CLAIM_WORKER, (json.dumps(targets), epoch, generation)).fetchone()
                or conn.execute(_CLAIM_ORIGIN_WORKER, (admission_id, epoch, generation)).fetchone()
                or conn.execute(_CLAIM_TRANSFER, (session_id, epoch, generation)).fetchone()):
            raise AuthorityRefusal("stale_generation")
        others = [member for member in execution_rows(conn, row) if member["id"] != admission_id]
        if any(member["status"] != "started" for member in others):
            raise AuthorityRefusal("stale_generation")
        check_return_batch((member["id"] for member in others), batch)
        epochs = {**(batch or {}), admission_id: queued_owner_epoch}
        members = (admission_id, *(member["id"] for member in others))
        for member_id in members:
            conn.execute(_UNSTART, (member_id, epochs[member_id]))
        conn.execute(_SET_GENERATION, (session_id, generation - 1))
        drop_meta(conn, (WAIT_PREFIX + member_id for member_id in members))
        sync_turn_clock(conn, session_id)
        return admission(conn, admission_id)
    return _write(holder, write)


# ------------------------------------------------------------------ settlement

def _current_claim(conn: Any, epoch: int, admission_id: str,
                   generation: Any) -> tuple[TurnRow, Any, int, bool, bool]:
    """The row while ``(epoch, generation)`` is its live claim (settle's composite fence), else ``stale_generation``,
    with the claim's transcript mark, how many rows share its execution, whether it holds a wait record and whether
    its worker holds a detached declaration or hold."""
    facts = conn.execute(_SETTLE_FACTS, (admission_id,)).fetchone()
    if facts is None:                                          # no live row: its tombstone, else not_found
        check_epoch(conn, epoch)
        row = admission(conn, admission_id)
        require_session(conn, row["session_id"])
        raise AuthorityRefusal("stale_generation")
    current, exists, lease_generation, mark, members, waits, detached = facts[:7]
    fence_epoch(epoch, current)
    row = TurnRow.of(facts[7:])
    if not exists:
        raise AuthorityRefusal("not_found")
    if (row["status"] != "started" or row["owner_epoch"] != epoch or type(generation) is not int
            or row["generation"] != generation or (lease_generation or 0) != generation):
        raise AuthorityRefusal("stale_generation")
    return row, mark, members, bool(waits), bool(detached)


def _terminal(conn: Any, row: TurnRow, outcome: str, stored: Optional[_Result], now: float) -> TurnRow:
    """``row`` terminal with ``outcome`` and, when given, the result stored compacted against its own text."""
    inline, sha = (None, None) if stored is None else stored.columns(row)
    return settled_row(row, conn.execute(_TERMINAL, (row["id"], outcome, inline, now, sha)).fetchone(), inline, sha)


def settle(holder: Any, *, epoch: int, admission_id: str, generation: int, outcome: str,
           result: Optional[Mapping[str, Any]], transfers: Optional[Mapping[str, Any]], boundary: Any) -> TurnRow:
    """Every member of the row's execution settles identically in the same write: one boundary, the result stored
    for each member, each terminal with ``outcome``."""
    if outcome not in ("completed", "interrupted", "rejected", "failed"):
        raise AuthorityRefusal("invalid_params")
    stored = None if result is None else _Result(holder, result)
    closing = None if boundary is None else prepare_boundary(holder, boundary.notice, boundary.display_metadata)

    def write(conn: Any) -> TurnRow:
        row, mark, count, waits, detached = _current_claim(conn, epoch, admission_id, generation)
        members = [row] if count <= 1 else execution_rows(conn, row)
        if stored is not None:                  # every spill this write needs is staged before anything is written
            for member in members:
                stored.columns(member)
        retire_workers(holder, conn, row, epoch, detached=detached)
        if closing is not None:
            close_discarded_turn(conn, row["session_id"], closing, replace_after=boundary.replace_after, mark=mark)
        now = time.time()
        settled = {member["id"]: _terminal(conn, member, outcome, stored, now) for member in members}
        if waits or len(members) > 1:
            drop_meta(conn, (WAIT_PREFIX + member_id for member_id in settled))
        settle_transfers(conn, epoch=epoch, generation=generation, transfers=transfers, outcome=outcome)
        sync_turn_clock(conn, row["session_id"])
        bump_revision(conn, row["session_id"])
        conn.execute(_OUTBOX, (admission_id, row["session_id"], now))
        return settled[admission_id]
    # A spilled result is staged once per distinct body: at most one per member, and a batch is within the queue cap.
    return _staged(holder, write, transcript=boundary is not None, stages=2 + ADMISSION_QUEUE_MAX)


def cancel(holder: Any, *, epoch: int, admission_id: str) -> TurnRow:
    def write(conn: Any) -> TurnRow:
        check_epoch(conn, epoch)
        row = admission(conn, admission_id)
        if row["status"] == "unknown":
            raise AuthorityRefusal("unknown_execution")
        # A steer in transfer reads as its running claim and settles with it: as started, not cancellable.
        if row["status"] == "started" or row["outcome"] == STEERING:
            raise AuthorityRefusal("stale_generation")
        if row["status"] == "queued":
            return TurnRow.of(conn.execute(_CANCEL, (admission_id, time.time())).fetchone())
        return row
    return _write(holder, write)


def steer(holder: Any, *, epoch: int, admission_id: str, generation: int) -> tuple[TurnRow, bool]:
    def write(conn: Any) -> tuple[TurnRow, bool]:
        check_epoch(conn, epoch)
        row = admission(conn, admission_id)
        if row["status"] == "terminal" and row["outcome"] in (STEERING, "steered"):
            return row, False
        if row["status"] != "queued":
            raise AuthorityRefusal("admission_started")
        if type(generation) is not int or conn.execute(
                _STARTED_CLAIM, (row["session_id"], epoch, generation)).fetchone() is None:
            raise AuthorityRefusal("session_idle")
        return TurnRow.of(conn.execute(_STEER, (admission_id, epoch, generation, time.time())).fetchone()), True
    return _write(holder, write)


_SET_REDIRECT = sql_registry.declare(
    "admissions.send_next.redirect", "hot write",
    "UPDATE turns SET intent = 'redirect' WHERE id = ?1",
)
_QUEUED_REDIRECTS = sql_registry.declare(
    "admissions.send_next.redirects", "hot write",
    "SELECT ordinal, id FROM turns WHERE session_id = ?1 AND status = 'queued' AND intent = 'redirect' ORDER BY ordinal",
)
_MAX_ORDINAL = sql_registry.declare(
    "admissions.send_next.max_ordinal", "hot write",
    "SELECT COALESCE(MAX(ordinal), 0) FROM turns WHERE session_id = ?1",
)
_SET_ORDINAL = sql_registry.declare(
    "admissions.send_next.set_ordinal", "hot write",
    "UPDATE turns SET ordinal = ?1 WHERE id = ?2",
)
_UNKNOWN_FENCE = sql_registry.declare(
    "admissions.send_next.unknown_fence", "hot write",
    """SELECT 1 FROM turns WHERE session_id = ?1 AND status = 'unknown'
UNION ALL SELECT 1 FROM runs WHERE session_id = ?1 AND status = 'unknown'
LIMIT 1""",
)


def revert_steer(holder: Any, *, epoch: int, admission_id: str, generation: int) -> bool:
    def write(conn: Any) -> bool:
        check_epoch(conn, epoch)
        return requeue_transfer(conn, admission_id, epoch, generation)
    return _write(holder, write)


def send_next(holder: Any, *, epoch: int, admission_id: str) -> tuple[TurnRow, bool]:
    """Promote a still-queued admission ahead of ordinary FIFO (and ahead of earlier queued redirects) and release any
    queue hold unless an unknown turn or worker fences the session."""
    def write(conn: Any) -> tuple[TurnRow, bool]:
        check_epoch(conn, epoch)
        row = admission(conn, admission_id)
        if row["status"] != "queued":
            raise AuthorityRefusal("admission_started")
        sid = row["session_id"]
        conn.execute(_SET_REDIRECT, (admission_id,))
        places = conn.execute(_QUEUED_REDIRECTS, (sid,)).fetchall()
        order = [admission_id, *(other for _, other in places if other != admission_id)]
        moves = [(place[0], moved) for place, moved in zip(places, order) if place[1] != moved]
        if moves:
            high = int(conn.execute(_MAX_ORDINAL, (sid,)).fetchone()[0])
            conn.executemany(_SET_ORDINAL, [(high + 1 + i, moved) for i, (_, moved) in enumerate(moves)])
            conn.executemany(_SET_ORDINAL, moves)
        fenced = conn.execute(_UNKNOWN_FENCE, (sid,)).fetchone() is not None
        if not fenced:
            release_hold(conn, sid)
        return admission(conn, admission_id), fenced
    return _write(holder, write)


def mark_unknown(holder: Any, *, epoch: int, admission_id: str, generation: int,
                 transfers: Optional[Mapping[str, Any]]) -> Literal["unknown", "terminal"]:
    def write(conn: Any) -> Literal["unknown", "terminal"]:
        check_epoch(conn, epoch)
        row = admission(conn, admission_id)
        if row["owner_epoch"] != epoch or row["generation"] != generation:
            raise AuthorityRefusal("stale_generation")
        if row["status"] in ("terminal", "unknown"):
            return row["status"]
        if row["status"] != "started":
            raise AuthorityRefusal("stale_generation")
        conn.execute(_MARK_UNKNOWN, (row["session_id"], epoch, generation))
        sync_turn_clock(conn, row["session_id"])
        # A steer it carried is never replayed: interrupted if delivered, else queued again.
        settle_transfers(conn, epoch=epoch, generation=generation, transfers=transfers, outcome="unknown")
        bump_revision(conn, row["session_id"])
        return "unknown"
    return _write(holder, write)


def resolve_unknown(holder: Any, *, epoch: int, admission_id: str, generation: int, notice: Optional[str],
                    captured: Any, owner_settle: bool = False) -> TurnRow:
    """The operator's resolution: never requeues. ``captured`` (this owner's result, for a row it marked) commits with
    the discarded turn's boundary, which carries ``notice`` unless the captured result commits. Every ``unknown``
    member of the execution resolves identically in the same write. ``owner_settle`` (the owner settling a lost chat
    turn itself): a terminal row refuses ``stale_generation`` instead of replaying, so one caller wins."""
    stored = None if captured is None else _Result(holder, captured.result)
    closings = {notice: prepare_boundary(holder, notice)}
    if notice is not None:
        closings[None] = prepare_boundary(holder, None)

    def write(conn: Any) -> TurnRow:
        check_epoch(conn, epoch)
        row = admission(conn, admission_id)
        if (not owner_settle and type(generation) is int and row["generation"] == generation
                and row["status"] == "terminal" and (row["outcome"] == "interrupted" or row["result_text"] is not None
                                                     or row["result_sha256"] is not None)):
            return row
        if type(generation) is not int or row["status"] != "unknown" or row["generation"] != generation:
            raise AuthorityRefusal("stale_generation")
        members = [member for member in execution_rows(conn, row) if member["status"] == "unknown"]
        from ..workers.executions import detached_hold_for_admission
        # The hold is keyed on the group's head: a sibling's id must not resolve the held group.
        if any(detached_hold_for_admission(conn, member["id"]) is not None for member in members):
            raise AuthorityRefusal("unknown_execution", detail="detached_worker_unverified")
        outcome = "interrupted"
        commits = stored is not None and row["owner_epoch"] == epoch
        if commits:
            outcome = captured.outcome
            if outcome not in ("completed", "interrupted", "failed"):
                raise AuthorityRefusal("invalid_params")
            for member in members:                  # every spill is staged before anything is written
                stored.columns(member)
        (mark,) = conn.execute(_MARK, (admission_id,)).fetchone()
        close_discarded_turn(conn, row["session_id"], closings[None if commits else notice], mark=mark)
        retire_workers(holder, conn, row, row["owner_epoch"])
        now = time.time()
        settled = {member["id"]: _terminal(conn, member, outcome, stored if commits else None, now)
                   for member in members}
        drop_meta(conn, (WAIT_PREFIX + member_id for member_id in settled))
        sync_turn_clock(conn, row["session_id"])  # its worker may have stamped a clock while it was unknown
        bump_revision(conn, row["session_id"])
        return settled.get(admission_id) or admission(conn, admission_id)
    return _staged(holder, write, transcript=True, stages=2 + ADMISSION_QUEUE_MAX)


# ------------------------------------------------------------------ queue hold and wait records

def hold_queue(holder: Any, *, epoch: int, session_id: str, request_ids: Any) -> frozenset[str]:
    request_ids = frozenset(request_ids)
    for value in request_ids:
        text(value)

    def write(conn: Any) -> frozenset[str]:
        check_epoch(conn, epoch)
        require_session(conn, session_id)
        return add_held(conn, session_id, request_ids)
    return _write(holder, write)


def release_queue_hold(holder: Any, *, epoch: int, session_id: str) -> bool:
    def write(conn: Any) -> bool:
        check_epoch(conn, epoch)
        return release_hold(conn, session_id)
    return _write(holder, write)


def _held_wait(conn: Any, admission_id: str) -> Optional[dict]:
    stored = get_meta(conn, WAIT_PREFIX + admission_id)
    return None if stored is None else json.loads(stored)


def record_wait(holder: Any, *, epoch: int, admission_id: str, generation: int, first_observed_at: Any,
                deadline_at: Any) -> AdmissionWait:
    """Evidence beside the claim, under ``settle``'s fence; a repeat at this fence never widens its times."""
    first, deadline = wait_values(first_observed_at, deadline_at)

    def write(conn: Any) -> AdmissionWait:
        row = _current_claim(conn, epoch, admission_id, generation)[0]
        stored = merged_wait(_held_wait(conn, admission_id), epoch=epoch, generation=generation, first=first,
                             deadline=deadline)
        put_meta(conn, WAIT_PREFIX + admission_id, json.dumps(stored))
        # Never None: the claim fence above matched the record's epoch and generation and a started row.
        return cast(AdmissionWait, wait_view(admission_id, stored, row["status"], row["owner_epoch"],
                                             row["generation"]))
    # Evidence written from inside the live wait: a busy writer must not hold the turn for the full write budget.
    return holder.write(write, patience_s=ACTIVITY_WRITE_PATIENCE_S)


def clear_wait(holder: Any, *, epoch: int, admission_id: str, generation: int) -> bool:
    """Only the caller's own fence's record goes."""
    def write(conn: Any) -> bool:
        check_epoch(conn, epoch)
        held = _held_wait(conn, admission_id)
        if held is None or held.get("epoch") != epoch or held.get("generation") != generation:
            return False
        drop_meta(conn, (WAIT_PREFIX + admission_id,))
        return True
    # Run on every wait exit, Stop included; a record it leaves behind is dropped by settlement.
    return holder.write(write, patience_s=ACTIVITY_WRITE_PATIENCE_S)


# ------------------------------------------------------------------ moving queued rows

def rehome_queued(holder: Any, *, epoch: int, old_session_id: str, new_session_id: str,
                  principal_prefix: str) -> list[str]:
    """Move the old FIFO's queued ``principal_prefix*`` rows to ``new_session_id`` keeping id, request id and ordinal
    (the store-wide admission sequence, so no row of the target holds it); the digest is re-keyed; a moved row the old
    session's queue hold names stays held on the new session; nothing moves behind an ``unknown`` row."""
    for value in (old_session_id, new_session_id, principal_prefix):
        text(value)

    def write(conn: Any) -> list[str]:
        check_epoch(conn, epoch)
        require_session(conn, new_session_id)
        if conn.execute(_HAS_UNKNOWN, (old_session_id,)).fetchone() is not None:
            return []
        rows = [TurnRow.of(r) for r in conn.execute(
            _QUEUED_PREFIX, (old_session_id, len(principal_prefix), principal_prefix)).fetchall()]
        if not rows:
            return []
        for row in rows:
            conn.execute(_REHOME, (row["id"], new_session_id,
                                   digest_of(new_session_id, row["payload_json"], row["intent"])))
        # A held row stays held where it moved: only a Resume or a person's new input releases it.
        moved_held = held_requests(conn, old_session_id) & {row["request_id"] for row in rows}
        if moved_held:
            add_held(conn, new_session_id, moved_held)
        bump_revision(conn, old_session_id)
        bump_revision(conn, new_session_id)
        return [row["id"] for row in rows]
    return _write(holder, write)


def retarget_automation(holder: Any, *, epoch: int, session_id: str, principal_id: str, old_targets: list[str],
                        new_target: str) -> list[str]:
    for value in (session_id, principal_id, new_target, *old_targets):
        text(value)
    stale = set(old_targets)

    def write(conn: Any) -> list[str]:
        check_epoch(conn, epoch)
        require_session(conn, new_target)
        if conn.execute(_HAS_UNKNOWN, (session_id,)).fetchone() is not None:
            return []
        moved = []
        for row in [TurnRow.of(r) for r in conn.execute(_QUEUED_OF, (session_id, principal_id)).fetchall()]:
            payload = row["payload"]
            descriptor = payload.get("local_automation_v1") if isinstance(payload, dict) else None
            if not isinstance(descriptor, dict) or descriptor.get("target") not in stale:
                continue
            descriptor["target"] = new_target
            stored, canonical = encoded_payload(payload)
            typed = turn_typed(payload)
            conn.execute(_RETARGET, (row["id"], stored,
                                     admission_digest(session_id, payload, stored, canonical, row["intent"]), *typed))
            moved.append(row["id"])
        if moved:
            bump_revision(conn, session_id)
        return moved
    return _write(holder, write)


def recover(holder: Any, *, epoch: int) -> int:
    """Boot recovery; never replays started work: stale children retire with their sessions ended, foreign-epoch
    live workers and started turns go ``unknown``, foreign-epoch in-flight steers settle ``interrupted``."""
    def write(conn: Any) -> int:
        check_epoch(conn, epoch)
        from ..workers.executions import held_root_execution_ids, transfer_detached_workers
        transfer_detached_workers(conn, epoch)
        now = time.time()
        children = conn.execute(_STALE_CHILDREN, (epoch,)).fetchall()
        held = tuple(root + CHILD_SEPARATOR for root in held_root_execution_ids(conn)) if children else ()
        if held:   # a held detached root keeps its live children (legacy retire_stale_children)
            children = [child for child in children if not child[0].startswith(held)]
        if children:
            from ..workers._core import retire
            for run_id, _sid in children:    # with its read receipts, each a copy of the sub-agent's transcript
                retire(holder, conn, run_id, None, now=now)
            conn.executemany(_END_CHILD_SESSION, [(sid, now) for _run_id, sid in children if sid])
            bump_session_projection_revision(conn)
        conn.execute(_UNKNOWN_WORKERS, (epoch, now))
        conn.execute(_LOST_STEERS, (epoch,))
        lost = conn.execute(_UNKNOWN_TURNS, (epoch,)).fetchall()
        for session_id in sorted({sid for (sid,) in lost}):
            sync_turn_clock(conn, session_id)
        return len(lost)
    return _write(holder, write)
