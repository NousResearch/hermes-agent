"""The worker receipt transaction on sqlite-v2 and the fences, reads and retirement it shares with the worker verbs.

An execution is a ``runs`` row: its assignment is its ``session_id``, its fences ``owner_epoch`` and ``generation``,
its receipt cursor ``last_sequence``. A session's runtime generation and revision are the ``generation`` and
``revision`` of its ``turn`` lease row (absent: 0). Each receipted write is one ``BEGIN IMMEDIATE``
on state.db: the epoch fence, the assignment, the execution's owner epoch, the replay or conflict of a committed
``run_receipts`` row, the live status, the strict sequence, the operation's handler, then the receipt, the run's cursor
and status, and the session's revision + 1 when the handler changed a row (always for ``execution.finish``). A
receipt's result is kept inline (``result_text``) up to the spill threshold; a larger one is committed to
payloads.db first, inside the receipt's transaction, and named by ``result_sha256`` (a read result under
:data:`READ_RESULT_MEDIA`). When an execution ends, its read receipts (a result carrying ``messages`` or ``session``)
shrink to :data:`RETIRED_RECEIPT` so a full-history copy never outlives the execution.

A receipt's reply is bounded before it commits: a worker-wire reply (:func:`wire_result`) over
``RECEIPT_RESULT_MAX_BYTES`` is refused ``receipt_result_too_large`` inside the write, so nothing commits and the
sequence is not spent. On that wire a per-row annotation list over ``RECEIPT_ANNOTATION_PAGE_BYTES`` travels as
``annotation_pages`` / ``annotation_count`` and is read back one page per :data:`PAGE_READ` receipt; the receipt itself
stores the whole result, so an exact replay answers what it answered first. One receipt's pages are a transient cache in
``state_meta`` (``worker-annotations:<execution>:<sequence>:<page>``), built by its first page read, dropped by the next
receipt that is not a page read and when the execution ends, and rebuilt from the stored receipt when missing.

Handlers are looked up by operation name in one registry: every name :data:`PERSIST_OPERATIONS` lists may be applied
from a payload as sent; a handler module registers its operations with :func:`register_operation` at import. A
publication moves an execution with :func:`move_execution`, which keeps the first parent it left in
``origin_session_id`` (the claim origin). Refusals are raised as the contract's typed ones by :func:`refused`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from collections.abc import Mapping
from contextlib import contextmanager
from itertools import pairwise
from typing import Any, Callable, Iterator, Optional

from persistence import AuthorityRefusal, FenceStale, ProofRejected, StaleFenceKind, UnknownExecution
from persistence.authority.bindings import local_session_id
from persistence.authority.vocabulary import admission_fingerprint
from persistence.conversation.sessions import END_REASON_COMPRESSION
from persistence.core.canonical import canonical_json
from persistence.workers.vocabulary import (
    CHILD_SEPARATOR, RECEIPT_ANNOTATION_PAGE_BYTES, RECEIPT_PAYLOAD_MAX_BYTES, RECEIPT_RESULT_MAX_BYTES,
)

from .. import sql_registry
from .._backend import translated
from .._holder import TRANSCRIPT_WRITE_PATIENCE_S
from ..authority._local import local_lineage_owner, local_receipt
from ..authority._shared import compression_relatives
from ..conversation._parts import SPILL_BYTES
from ..conversation._payloads import _PUT as _PUT_RESULT      # the one payload upsert: refreshes a stale stamp only
from ..conversation._session_graph import Graph, nodes
from ..housekeeping.projections_maint import bump_session_projection_revision
from ..housekeeping.state_meta import _GET as _META_GET
from ..housekeeping.state_meta import _SET as _META_SET

__all__ = [
    "ADMISSION_WORKER_PREFIX", "PAGE_READ", "PERSIST_OPERATIONS", "READ_RESULT_MEDIA", "RETIRED_RECEIPT", "Run",
    "apply_receipt", "assignment",
    "bump_revision", "check_epoch", "claim_origin", "descendant_range", "execution_session", "has_live_worker",
    "lineage_states", "move_execution", "physical_target", "publication_target", "read_run", "receipt_digest",
    "refused", "register_operation", "registered_handler", "resolve_target", "retire", "runtime_lineage",
    "secret_digest", "text", "verify_claim", "wire_result",
]

#: The execution id prefix of an admission-reserved compute worker.
ADMISSION_WORKER_PREFIX = "admission-worker:"

#: What a terminal execution's read receipt shrinks to; its replay is refused ``stale_generation``.
RETIRED_RECEIPT = {"retired": True}

#: The media type of a spilled read result (one a retirement shrinks); other spilled results are ``application/json``.
READ_RESULT_MEDIA = "application/vnd.hermes.worker-read+json"

#: Every operation ``persist_operation`` applies from a payload as sent (``child.reserve`` and the ``delegation.*``
#: ledger take caller values and have their own verbs).
PERSIST_OPERATIONS = frozenset({
    "execution.finish", "usage.main", "usage.auxiliary", "turn.acquire", "turn.renew", "turn.cleanup",
    "transcript.append", "tool.dispatch",
    "session.title", "session.title_source", "session.next_title", "session.activity", "session.activity_clear",
    "session.billing_route", "session.api_content", "session.message_api_content", "session.user_content",
    "session.create", "session.end", "session.lifecycle", "session.prompt", "session.sidecars", "session.tools",
    "session.tail_role", "session.row_role",
    "compression.lock.acquire", "compression.lock.renew", "compression.lock.holder", "compression.cleanup",
    "compression.append", "compression.reopen", "compression.watermark", "compression.archive",
    "compression.publish", "compression.context", "compression.lineage", "compression.boundary",
    "compression.history", "compression.cooldown.record", "compression.cooldown.restore",
    "compression.cooldown.clear", "compression.fallback", "compression.ineffective", "compression.count",
    "compression.recovery",
})

#: The receipt-stream read of one page of a stored receipt's annotations (``{"sequence", "page"}``); the receipt
#: machinery serves it, so it has no handler.
PAGE_READ = "receipt.annotations"

#: The ``state_meta`` key prefix of the annotation page cache.
ANNOTATION_PAGE_PREFIX = "worker-annotations:"

#: ``handler(holder, conn, session_id, payload) -> result``: runs on the receipt's connection and never commits.
Handler = Callable[[Any, Any, str, Any], Mapping[str, Any]]

_HANDLERS: dict[str, Handler] = {}

_LEGACY_BINDING_PREFIX = "gateway.local_legacy.v1:"
_FENCE_KINDS = {kind.value: kind for kind in StaleFenceKind}
_UNIQUE_RECEIPT_KEYS = ("session_id", "profile_id", "principal_id", "legacy_session_id")

_EPOCH = sql_registry.declare(
    "workers.core.epoch", "hot read", "SELECT e.epoch FROM epochs e ORDER BY e.epoch DESC LIMIT 1",
    reason="the newest epoch only: a backward walk of the epochs rowid stopped by LIMIT 1",
    expect="SCAN e",
)
_RUN = sql_registry.declare(
    "workers.core.run", "hot read",
    """SELECT r.id, r.session_id, r.kind, r.owner_epoch, r.generation, r.status, r.last_sequence, r.adoption_digest,
              r.origin_turn_id, r.origin_session_id
       FROM runs r WHERE r.id = ?1""",
)
# An addressed session as (session, its runtime generation).
_TARGET = sql_registry.declare(
    "workers.core.target", "hot read",
    """SELECT s.id, COALESCE((SELECT l.generation FROM leases l WHERE l.session_id = s.id AND l.resource = 'turn'), 0)
       FROM sessions s WHERE s.id = ?1""",
    reason="the addressed session by one primary-key seek; the lease is a primary-key seek",
    expect="SEARCH s USING PRIMARY KEY",
)
_REVISION = sql_registry.declare(
    "workers.core.revision", "hot write",
    """INSERT INTO leases AS l (session_id, resource, revision) SELECT ?1, 'turn', 1
       WHERE EXISTS (SELECT 1 FROM sessions s WHERE s.id = ?1)
       ON CONFLICT(session_id, resource) DO UPDATE SET revision = l.revision + 1""",
)
_RECEIPT = sql_registry.declare(
    "workers.core.receipt", "hot read",
    """SELECT rr.payload_digest, rr.result_text, rr.result_sha256 FROM run_receipts rr
       WHERE rr.run_id = ?1 AND rr.sequence = ?2""",
)
_PUT_RECEIPT = sql_registry.declare(
    "workers.core.receipt.put", "hot write",
    """INSERT INTO run_receipts AS rr (run_id, sequence, payload_digest, result_text, result_sha256)
       VALUES (?1, ?2, ?3, ?4, ?5)""",
)
_RESULT = sql_registry.declare(
    "workers.core.result", "hot read", "SELECT CAST(p.data AS TEXT) FROM pl.payloads p WHERE p.sha256 = ?1")
_SPILLED = sql_registry.declare(
    "workers.core.spilled", "hot read",
    """SELECT rr.run_id, rr.sequence, rr.result_sha256 FROM run_receipts rr
       WHERE (rr.run_id = ?1 OR (rr.run_id >= ?2 AND rr.run_id < ?3)) AND rr.result_sha256 IS NOT NULL""",
)
_SPILLED_READS = sql_registry.declare(
    "workers.core.spilled_reads", "hot read",
    "SELECT p.sha256 FROM json_each(?1) j CROSS JOIN pl.payloads p ON p.sha256 = j.value WHERE p.media_type = ?2",
    reason="the json_each argument is the spilled receipts of the executions one retirement ends; each is a payloads "
           "primary-key seek",
    expect="VIRTUAL TABLE INDEX",
)
_RETIRE_SPILLED = sql_registry.declare(
    "workers.core.retire_spilled", "hot write",
    "UPDATE run_receipts AS rr SET result_text = ?3, result_sha256 = NULL WHERE rr.run_id = ?1 AND rr.sequence = ?2",
)
_ADVANCE = sql_registry.declare(
    "workers.core.advance", "hot write",
    """UPDATE runs AS r SET last_sequence = ?2, status = ?3, updated_at = ?4,
           ended_at = CASE WHEN ?3 = 'terminal' THEN ?4 END
       WHERE r.id = ?1""",
)
_CHANGES = sql_registry.declare("workers.core.changes", "hot read", "SELECT total_changes() AS workers_changed")
_TERMINAL = sql_registry.declare(
    "workers.core.terminal", "hot write",
    "UPDATE runs AS r SET status = 'terminal', ended_at = ?2, updated_at = ?2 WHERE r.id = ?1 AND r.status != 'terminal'",
)
# Every live descendant of an execution goes terminal with it, in one statement over the primary-key range.
_RETIRE_DESCENDANTS = sql_registry.declare(
    "workers.core.retire_descendants", "hot write",
    """UPDATE runs AS r SET status = 'terminal', ended_at = ?3, updated_at = ?3
       WHERE r.id >= ?1 AND r.id < ?2 AND r.status != 'terminal' RETURNING session_id""",
)
_COMPACT = sql_registry.declare(
    "workers.core.compact", "hot write",
    """UPDATE run_receipts AS rr SET result_text = ?4
       WHERE (rr.run_id = ?1 OR (rr.run_id >= ?2 AND rr.run_id < ?3)) AND rr.result_text IS NOT NULL
         AND json_valid(rr.result_text)
         AND (json_type(rr.result_text, '$.messages') IS NOT NULL OR json_type(rr.result_text, '$.session') IS NOT NULL)""",
)
_END_ROWS = sql_registry.declare(
    "workers.core.end_rows", "hot write",
    """UPDATE sessions AS s SET ended_at = ?2, end_reason = 'agent_close'
       WHERE s.id IN (SELECT j.value FROM json_each(?1) j) AND s.ended_at IS NULL""",
    reason="the json_each argument is the few sessions of the executions one retirement ended (the execution and its "
           "live children); each is a sessions primary-key seek",
    expect="VIRTUAL TABLE INDEX",
)
_MOVE = sql_registry.declare(
    "workers.core.move", "hot write",
    """UPDATE runs AS r SET session_id = ?2, origin_session_id = COALESCE(r.origin_session_id, ?3), updated_at = ?4
       WHERE r.id = ?1""",
)
_LIVE_WORKER = sql_registry.declare(
    "workers.core.live_any", "maintenance",
    """SELECT 1 FROM runs r INDEXED BY runs_open
       WHERE r.kind IN ('cron', 'child', 'compute', 'kanban') AND r.status IN ('registered', 'running', 'unknown')
       LIMIT 1""",
)
_LINEAGE_RUNS = sql_registry.declare(
    "workers.core.lineage_runs", "hot read",
    """SELECT DISTINCT r.status FROM json_each(?1) j
         CROSS JOIN runs r INDEXED BY runs_session_status ON r.session_id = j.value
       WHERE r.status IN ('registered', 'running', 'unknown')""",
    reason="the json_each argument is one runtime lineage (a session, its local owner and their compression "
           "relatives); each member is a runs_session_status range and the DISTINCT sort is over those few rows",
    expect="VIRTUAL TABLE INDEX",
)
_LINEAGE_TURNS = sql_registry.declare(
    "workers.core.lineage_turns", "hot read",
    """SELECT DISTINCT t.status FROM json_each(?1) j
         CROSS JOIN turns t INDEXED BY p1_turns_live_cover ON t.session_id = j.value
       WHERE t.status != 'terminal'""",
    reason="the json_each argument is one runtime lineage; each member is a p1_turns_live_cover range over its live "
           "turns (the queue cap bounds them) and the DISTINCT sort is over those rows",
    expect="VIRTUAL TABLE INDEX",
)
# One key range of the annotation page cache: an execution's, or its descendants'.
_DROP_PAGES = sql_registry.declare(
    "workers.core.drop_pages", "hot write", "DELETE FROM state_meta WHERE key >= ?1 AND key < ?2")
_LEGACY_BINDING = sql_registry.declare(
    "workers.core.legacy_binding", "hot read", "SELECT m.value FROM state_meta m WHERE m.key = ?1")
# The children of every id of a lineage, by links_from (the lineage check's chain steps read them all at once).
_LINEAGE_CHILDREN = sql_registry.declare(
    "workers.core.lineage_children", "hot read",
    "SELECT l.session_id FROM json_each(?1) j CROSS JOIN links l INDEXED BY links_from ON l.from_session_id = j.value",
    reason="the json_each argument is one receipt lineage (a few ids); each is a links_from range over its children",
    expect="VIRTUAL TABLE INDEX",
)


# ── refusals and input checks ────────────────────────────────────────────────


def _typed(exc: AuthorityRefusal) -> AuthorityRefusal:
    """The contract subclass of a fence, unknown-execution or proof refusal; ``exc`` itself for any other code."""
    if exc.reason in _FENCE_KINDS:
        typed: AuthorityRefusal = FenceStale(_FENCE_KINDS[exc.reason], "authority", "")
    elif exc.reason == "unknown_execution":
        typed = UnknownExecution("authority", "")
    elif exc.reason == "permission_denied":
        typed = ProofRejected("authority", "")
    else:
        return exc
    typed.field, typed.detail = exc.field, exc.detail
    return typed


@contextmanager
def refused() -> Iterator[None]:
    """Raise plain refusals as the contract's typed refusals and the store's failures as the contract's errors."""
    try:
        with translated():
            yield
    except AuthorityRefusal as exc:
        if type(exc) is not AuthorityRefusal:
            raise
        typed = _typed(exc)
        if typed is exc:
            raise
        raise typed from exc


def text(value: Any) -> str:
    """``value`` when it is a non-empty string of at most 1024 characters, else ``invalid_params``."""
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise AuthorityRefusal("invalid_params")
    return value


def secret_digest(secret: Any) -> str:
    """The SHA-256 hex digest of a secret that passes :func:`text`."""
    return hashlib.sha256(text(secret).encode("utf-8")).hexdigest()


def receipt_digest(session_id: str, operation: str, payload: Any) -> str:
    """The receipt digest of one operation on its wire payload (``invalid_params`` for an unencodable payload)."""
    encoded = canonical_json(payload)
    return admission_fingerprint(canonical_target=session_id,
                                 payload={"operation": operation, "payload": json.loads(encoded)})


# ── fences and the run row ───────────────────────────────────────────────────


class Run(dict):  # type: ignore[type-arg]
    """One ``runs`` row as read by ``workers.core.run``, keyed by column name."""

    _COLUMNS = ("id", "session_id", "kind", "owner_epoch", "generation", "status", "last_sequence", "adoption_digest",
                "origin_turn_id", "origin_session_id")

    @property
    def assigned(self) -> str:
        """The id the execution is assigned to: its session."""
        return self["session_id"]

    def public(self) -> dict[str, Any]:
        """The record fields of the row (no adoption digest)."""
        return {"execution_id": self["id"], "session_id": self.assigned, "kind": self["kind"],
                "owner_epoch": self["owner_epoch"], "generation": self["generation"], "status": self["status"],
                "last_sequence": self["last_sequence"]}


def read_run(conn: Any, execution_id: Any) -> Optional[Run]:
    """The execution's row, or None."""
    if not isinstance(execution_id, str) or not execution_id:
        return None
    row = conn.execute(_RUN, (execution_id,)).fetchone()
    return None if row is None else Run(zip(Run._COLUMNS, row))


def check_epoch(conn: Any, epoch: Any) -> None:
    """``stale_epoch`` unless ``epoch`` is an int equal to the newest epoch ``epochs`` records."""
    row = conn.execute(_EPOCH).fetchone()
    if type(epoch) is not int or row is None or row[0] != epoch:
        raise AuthorityRefusal("stale_epoch")


def resolve_target(conn: Any, addressed: Any) -> Optional[tuple[str, int]]:
    """``(session, runtime generation)`` of an addressed session id: the generation is the session's turn lease row's
    (0 without one). None when the id names no session."""
    if not isinstance(addressed, str) or not addressed:
        return None
    row = conn.execute(_TARGET, (addressed,)).fetchone()
    return None if row is None else (row[0], int(row[1]))


def bump_revision(conn: Any, session_id: str) -> None:
    """Move the session's runtime revision by one (nothing for a missing session)."""
    conn.execute(_REVISION, (session_id,))


def assignment(conn: Any, execution_id: Any, session_id: str, generation: Any) -> Run:
    """The execution's row after the assignment checks: ``not_found`` without one, ``permission_denied`` when it is
    assigned to another session, ``stale_generation`` for a generation other than the row's or the session's."""
    run = read_run(conn, execution_id)
    if run is None:
        raise AuthorityRefusal("not_found")
    target = resolve_target(conn, session_id)
    if target is None or run["session_id"] != target[0]:
        raise AuthorityRefusal("permission_denied")
    if type(generation) is not int or run["generation"] != generation or target[1] != generation:
        raise AuthorityRefusal("stale_generation")
    return run


def _stored_result(holder: Any, conn: Any, row: tuple[Any, ...]) -> Any:
    """The decoded result of a committed ``(digest, result_text, result_sha256)`` receipt: inline, else its body read
    on a reader (committed before the receipt that names it)."""
    if row[1] is not None:
        return json.loads(row[1])
    if row[2] is None:
        return RETIRED_RECEIPT
    with holder.read() as reader:
        found = reader.execute(_RESULT, (row[2],)).fetchone()
    if found is None:
        raise AuthorityRefusal("storage_unavailable")
    return json.loads(found[0])


def _receipt_assignment(holder: Any, conn: Any, execution_id: Any, session_id: str, generation: Any, sequence: Any,
                        digest: str) -> tuple[Run, Optional[tuple[Any, ...]], Any]:
    """:func:`assignment`, except that an identical committed publication still addressed to the parent it left
    resolves to the execution's current session; with the committed receipt at ``sequence`` and its matching
    result (None when absent or another digest)."""
    row = conn.execute(_RECEIPT, (execution_id, sequence)).fetchone() if isinstance(execution_id, str) else None
    stored = _stored_result(holder, conn, row) if row is not None and row[0] == digest else None
    moved = stored.get("worker_assignment") if isinstance(stored, Mapping) else None
    if isinstance(moved, Mapping) and moved.get("parent") == session_id:
        current = read_run(conn, execution_id)
        if current is not None:
            return assignment(conn, execution_id, current.assigned, generation), row, stored
    return assignment(conn, execution_id, session_id, generation), row, stored


def move_execution(conn: Any, execution_id: str, parent: str, child: str) -> None:
    """Assign the execution to ``child`` (a publication's move), keeping the first parent it left as its claim
    origin."""
    conn.execute(_MOVE, (execution_id, child, parent, time.time()))


# ── retirement ───────────────────────────────────────────────────────────────


def descendant_range(execution_id: str) -> tuple[str, str]:
    """``(low, high)`` bounding every descendant id of ``execution_id`` on the primary key (``;`` sorts right after
    the separator's ``:``)."""
    return execution_id + CHILD_SEPARATOR, execution_id + CHILD_SEPARATOR[:-1] + ";"


def retire(holder: Any, conn: Any, execution_id: str, session_id: Optional[str], *,
           now: Optional[float] = None) -> None:
    """End an execution for good on the caller's write: the row goes terminal (when it is not yet), its live
    descendants with it, the annotation page caches of all of them go, the read receipts of all of them shrink to
    :data:`RETIRED_RECEIPT`, and the open session row of each retired child (and of the execution itself when it is a
    child) ends ``agent_close``."""
    at = time.time() if now is None else now
    low, high = descendant_range(execution_id)
    retired = json.dumps(RETIRED_RECEIPT)
    conn.execute(_TERMINAL, (execution_id, at))
    drop_annotation_pages(conn, execution_id, descendants=True)
    ended = [row[0] for row in conn.execute(_RETIRE_DESCENDANTS, (low, high, at)).fetchall() if row[0]]
    conn.execute(_COMPACT, (execution_id, low, high, retired))
    spilled = conn.execute(_SPILLED, (execution_id, low, high)).fetchall()
    if spilled:
        with holder.read() as reader:
            reads = {row[0] for row in reader.execute(
                _SPILLED_READS, (json.dumps(sorted({row[2] for row in spilled})), READ_RESULT_MEDIA))}
        conn.executemany(_RETIRE_SPILLED, [(run_id, seq, retired) for run_id, seq, sha in spilled if sha in reads])
    if CHILD_SEPARATOR in execution_id and session_id:
        ended.append(session_id)
    if ended and conn.execute(_END_ROWS, (json.dumps(sorted(set(ended))), at)).rowcount:
        bump_session_projection_revision(conn)


# ── the runtime lineage and the physical target ──────────────────────────────


def _unavailable() -> AuthorityRefusal:
    return AuthorityRefusal("storage_unavailable")


def _validated_tip(conn: Any, receipt: Mapping[str, Any]) -> str:
    """The tip of a creation receipt's lineage, else ``storage_unavailable``: the id is the local identity (or its
    legacy binding matches), the lineage is non-empty, duplicate-free and runs from the root to the entry's session,
    each hop is a reset continuation or the compression chain step, and the tip has no chain step."""
    try:
        legacy = "legacy_session_id" in receipt
        root = receipt["legacy_session_id"] if legacy else receipt["session_id"]
        if legacy:
            stored = conn.execute(_LEGACY_BINDING, (_LEGACY_BINDING_PREFIX + str(root),)).fetchone()
            expected = {key: receipt[key] for key in _UNIQUE_RECEIPT_KEYS}
            if root != receipt["session_id"] or stored is None or json.loads(stored[0]) != expected:
                raise _unavailable()
        elif root != local_session_id(receipt["profile_id"], receipt["principal_id"], receipt["request_id"]):
            raise _unavailable()
        lineage = receipt.get("lineage", [root])
        if (not isinstance(lineage, list) or not lineage or not all(isinstance(sid, str) for sid in lineage)
                or len(set(lineage)) != len(lineage) or lineage[0] != root
                or lineage[-1] != receipt["entry"]["session_id"]):
            raise _unavailable()
    except (KeyError, TypeError, ValueError) as exc:
        raise _unavailable() from exc
    children = [row[0] for row in conn.execute(_LINEAGE_CHILDREN, (json.dumps(lineage),)).fetchall()]
    graph = Graph.of(nodes(conn, [*lineage, *children]))
    for parent_id, child_id in pairwise(lineage):
        parent, child = graph.get(parent_id), graph.get(child_id)
        if parent is None or child is None or child.parent_id != parent_id:
            raise _unavailable()
        if parent.end_reason == "session_reset":
            valid = child.config.get("_reset_from") == parent_id
        else:
            valid = parent.end_reason == END_REASON_COMPRESSION and graph.chain_step(parent_id) == child_id
        if not valid:
            raise _unavailable()
    if graph.chain_step(lineage[-1]) is not None:
        raise _unavailable()
    return str(lineage[-1])


def physical_target(conn: Any, session_id: str) -> str:
    """The transcript a local owner currently writes: the validated tip of its creation receipt, the session itself
    without one; ``storage_unavailable`` for a receipt naming another id or a stale lineage."""
    receipt = local_receipt(conn, session_id)
    if receipt is None:
        return session_id
    if receipt.get("session_id") != session_id:
        raise _unavailable()
    return _validated_tip(conn, receipt)


def runtime_lineage(conn: Any, session_id: str) -> set[str]:
    """The ids one worker exclusion covers: the session and its physical target, its local owner and the owner's
    target when the owner's lineage holds the session, and every compression relative of those."""
    targets = {session_id, physical_target(conn, session_id)}
    owner = local_lineage_owner(conn, session_id)
    if owner != session_id:
        targets.update({owner, physical_target(conn, owner)})
    return compression_relatives(conn, targets)


def lineage_states(conn: Any, session_ids: set[str]) -> tuple[set[str], set[str]]:
    """``(turn statuses, run statuses)`` of the live work on ``session_ids``."""
    ids = json.dumps(sorted(session_ids))
    return ({row[0] for row in conn.execute(_LINEAGE_TURNS, (ids,)).fetchall()},
            {row[0] for row in conn.execute(_LINEAGE_RUNS, (ids,)).fetchall()})


# ── the receipt transaction ──────────────────────────────────────────────────


def register_operation(operation: str, handler: Handler) -> None:
    """Register the handler of one :data:`PERSIST_OPERATIONS` name (once)."""
    if operation not in PERSIST_OPERATIONS:
        raise ValueError(f"{operation!r} is not a worker operation")
    if operation in _HANDLERS:
        raise ValueError(f"worker operation {operation!r} already registered")
    _HANDLERS[operation] = handler


def registered_handler(operation: str) -> Handler:
    """The registered handler of a known operation; ``NotImplementedError`` while its module is not built yet."""
    handler = _HANDLERS.get(operation)
    if handler is None:
        raise NotImplementedError(f"sqlite-v2 worker operation {operation!r} is not implemented yet")
    return handler


def _result_cells(holder: Any, result: Any, now: float) -> tuple[Optional[str], Optional[str]]:
    """``(result_text, result_sha256)`` of a result: inline up to the spill threshold, else its body committed to
    payloads.db first and named by digest."""
    encoded = json.dumps(result, ensure_ascii=True, allow_nan=False)
    if len(encoded) <= SPILL_BYTES:  # ASCII: one byte a character
        return encoded, None
    data = encoded.encode("ascii")
    sha = hashlib.sha256(data).hexdigest()
    media = READ_RESULT_MEDIA if isinstance(result, Mapping) and ("messages" in result or "session" in result) \
        else "application/json"
    holder.write(lambda conn: conn.execute(_PUT_RESULT, (sha, len(data), media, data, now)), file="payloads",
                 patience_s=TRANSCRIPT_WRITE_PATIENCE_S)
    return None, sha


def _page_prefix(execution_id: str) -> str:
    return f"{ANNOTATION_PAGE_PREFIX}{execution_id}:"


def drop_annotation_pages(conn: Any, execution_id: str, *, descendants: bool = False) -> None:
    """Delete the execution's annotation page cache (and its descendants' with ``descendants``)."""
    own = _page_prefix(execution_id)
    conn.execute(_DROP_PAGES, (own, own[:-1] + ";"))
    if descendants:
        low, high = descendant_range(execution_id)
        conn.execute(_DROP_PAGES, (ANNOTATION_PAGE_PREFIX + low, ANNOTATION_PAGE_PREFIX + high))


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _split_pages(annotations: list[Any]) -> list[list[Any]]:
    """Deterministic page boundaries: each page encodes (compactly) to at most ``RECEIPT_ANNOTATION_PAGE_BYTES``."""
    pages: list[list[Any]] = []
    page: list[Any] = []
    size = 2
    for item in annotations:
        length = len(_compact(item)) + 1
        if page and size + length > RECEIPT_ANNOTATION_PAGE_BYTES:
            pages.append(page)
            page, size = [], 2
        page.append(item)
        size += length
    pages.append(page)
    return pages


def wire_result(result: Any, operation: Optional[str] = None) -> Any:
    """What the worker wire carries for a receipt result: inline when its annotations are short, else the result
    without them plus ``annotation_pages`` / ``annotation_count``; a page read is already bounded."""
    annotations = result.get("annotations") if isinstance(result, Mapping) else None
    if operation == PAGE_READ or not isinstance(annotations, list):
        return result
    if len(_compact(annotations)) <= RECEIPT_ANNOTATION_PAGE_BYTES:
        return result
    rest = {key: value for key, value in result.items() if key != "annotations"}
    return {**rest, "annotation_pages": len(_split_pages(annotations)), "annotation_count": len(annotations)}


def _annotation_page(holder: Any, conn: Any, execution_id: str, payload: Any, *, cache: bool) -> dict[str, Any]:
    """One page of a stored receipt's annotations, from the cache, else rebuilt from the stored receipt; a rebuild
    fills the cache with this receipt's pages unless ``cache`` is False (an exact replay of a page read, which may
    come after the execution ended and its cache was dropped)."""
    if (not isinstance(payload, dict) or set(payload) != {"sequence", "page"} or type(payload["sequence"]) is not int
            or type(payload["page"]) is not int):
        raise AuthorityRefusal("invalid_params")
    sequence, page = payload["sequence"], payload["page"]
    cached = conn.execute(_META_GET, (f"{_page_prefix(execution_id)}{sequence}:{page}",)).fetchone()
    if cached is not None:
        return {"annotations": json.loads(cached[0])}
    row = conn.execute(_RECEIPT, (execution_id, sequence)).fetchone()
    result = _stored_result(holder, conn, row) if row is not None else None
    annotations = result.get("annotations") if isinstance(result, Mapping) else None
    if not isinstance(annotations, list):
        raise AuthorityRefusal("not_found", field="page")
    pages = _split_pages(annotations)
    if not 0 <= page < len(pages):
        raise AuthorityRefusal("not_found", field="page")
    if cache:
        conn.executemany(_META_SET, [(f"{_page_prefix(execution_id)}{sequence}:{n}", _compact(items))
                                     for n, items in enumerate(pages)])
    return {"annotations": pages[page]}


def apply_receipt(holder: Any, *, epoch: Any, execution_id: Any, session_id: Any, generation: Any, sequence: Any,
                  operation: Any, payload: Any, handler: Handler) -> Any:
    """Run one receipted operation (see the module docstring) and return its stored result. A :data:`PAGE_READ` is
    served by the receipt machinery (``handler`` unused) and stores only a marker of the page it read."""
    if type(sequence) is not int or sequence < 1 or not isinstance(operation, str):
        raise AuthorityRefusal("invalid_params")
    encoded = canonical_json(payload)
    if len(encoded.encode("utf-8", errors="surrogatepass")) > RECEIPT_PAYLOAD_MAX_BYTES:
        raise AuthorityRefusal("invalid_params")
    decoded = json.loads(encoded)
    target = session_id if isinstance(session_id, str) else ""
    digest = admission_fingerprint(canonical_target=target, payload={"operation": operation, "payload": decoded})
    page_read = operation == PAGE_READ

    def write(conn: Any) -> Any:
        check_epoch(conn, epoch)
        run, old, stored = _receipt_assignment(holder, conn, execution_id, target, generation, sequence, digest)
        if run["owner_epoch"] != epoch:
            raise AuthorityRefusal("stale_epoch")
        if old is not None:
            if old[0] != digest:
                raise AuthorityRefusal("admission_conflict")
            if stored == RETIRED_RECEIPT:
                raise AuthorityRefusal("stale_generation")
            if page_read:  # served again from the paged receipt, never stored twice
                return _annotation_page(holder, conn, run["id"], decoded, cache=False)
            return stored
        if run["status"] not in ("registered", "running"):
            raise AuthorityRefusal("stale_generation")
        if sequence != run["last_sequence"] + 1:
            raise AuthorityRefusal("invalid_params")
        finishing = operation == "execution.finish"
        if page_read:  # a page read only fills its cache: no session state changes
            result, changed = _annotation_page(holder, conn, run["id"], decoded, cache=True), False
        else:
            before = conn.execute(_CHANGES).fetchone()[0]
            result = handler(holder, conn, target, json.loads(encoded))
            changed = finishing or conn.execute(_CHANGES).fetchone()[0] != before
            drop_annotation_pages(conn, run["id"])  # the previous receipt's page cache is done with
        wire = len(json.dumps(wire_result(result, operation), ensure_ascii=True, allow_nan=False))
        if wire > RECEIPT_RESULT_MAX_BYTES:
            # Raised inside the write: the handler's rows roll back with it, the sequence is not spent, and no reply
            # the worker could never receive (or replay) is committed.
            raise AuthorityRefusal("receipt_result_too_large", field="result", detail=f"{operation} reply {wire} bytes")
        now = time.time()
        kept = {"annotation_page": decoded} if page_read else result
        conn.execute(_PUT_RECEIPT, (run["id"], sequence, digest, *_result_cells(holder, kept, now)))
        conn.execute(_ADVANCE, (run["id"], sequence, "terminal" if finishing else "running", now))
        if changed:
            bump_revision(conn, run["session_id"])
        if finishing:
            retire(holder, conn, run["id"], run["session_id"], now=now)
        return result

    return holder.write(write, patience_s=TRANSCRIPT_WRITE_PATIENCE_S)


# ── the reads outside any receipted write ────────────────────────────────────


def verify_claim(holder: Any, *, execution_id: Any, session_id: Any, generation: Any, adoption_secret: Any) -> Run:
    """The claim check: ``not_found``, ``permission_denied`` (another session), ``stale_generation`` (another
    generation, no session counter), then the secret (``invalid_params`` outside the text bound, ``permission_denied``
    on a digest mismatch)."""
    with holder.read() as conn:
        run = read_run(conn, execution_id)
    if run is None:
        raise AuthorityRefusal("not_found")
    if run.assigned != session_id:
        raise AuthorityRefusal("permission_denied")
    if type(generation) is not int or run["generation"] != generation:
        raise AuthorityRefusal("stale_generation")
    if not hmac.compare_digest(run["adoption_digest"], secret_digest(adoption_secret)):
        raise AuthorityRefusal("permission_denied")
    return run


def execution_session(holder: Any, execution_id: Any) -> Optional[str]:
    """The id an execution is assigned to, or None."""
    if not isinstance(execution_id, str) or not execution_id:
        return None
    with holder.read() as conn:
        run = read_run(conn, execution_id)
    return None if run is None else run.assigned


def has_live_worker(holder: Any) -> bool:
    """Whether any execution is not terminal."""
    with holder.read() as conn:
        return conn.execute(_LIVE_WORKER).fetchone() is not None


def claim_origin(holder: Any, *, execution_id: Any, session_id: str) -> str:
    """The session the execution's claim is bound to: the first parent a publication moved it from, else
    ``session_id`` unchanged."""
    with holder.read() as conn:
        run = read_run(conn, execution_id)
    origin = run["origin_session_id"] if run is not None else None
    return origin or session_id


def publication_target(holder: Any, *, execution_id: Any, session_id: Any, generation: Any, sequence: Any,
                       operation: Any, payload: Any) -> str:
    """The session a worker request addresses: ``session_id`` for any operation but ``compression.publish``; for a
    publication, the execution's current session when an identical committed publication moved it from
    ``session_id``, after the assignment checks."""
    if operation != "compression.publish":
        return session_id  # type: ignore[no-any-return]
    target = session_id if isinstance(session_id, str) else ""
    digest = receipt_digest(target, operation, payload)
    with holder.read() as conn:
        return _receipt_assignment(holder, conn, execution_id, target, generation, sequence, digest)[0].assigned
