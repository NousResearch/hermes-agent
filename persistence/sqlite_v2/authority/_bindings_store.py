"""The storage primitives of the sqlite-v2 bindings repository: where each binding fact lives and the one-statement reads
and writes over it, each on the caller's connection.

- A local creation receipt is a ``receipts`` row of kind ``create`` at ``create:<creation id>``; its ``result_json`` is
  the stored receipt (``entry.session_id`` the current target, ``lineage`` the segments, the creation id alone when
  absent).
- A legacy binding (the legacy adoption arm's record) is the ``state_meta`` value at ``gateway.local_legacy.v1:<id>``.
- An import's history-control record is the ``state_meta`` value at ``gateway.history_control.v1.<id>``.
- An API binding receipt is a ``receipts`` row of kind ``bind`` at ``bind:<id>``; a declared conversation key a row of
  kind ``declared_key`` at ``declared_key:<key>`` naming its session in ``session_id``.
- A retired id is a ``retired_session`` receipt at ``retired_session:<id>``; its sweep expiry is ``expiring``.
- A route is the ``routes`` row of scope ``''`` keyed by the session key, the entry as written in ``entry_text``.
- The runtime generation and revision of a session are the ``generation`` and ``revision`` of its ``turn`` lease row.

Refusals are raised as the contract's typed refusals (``stale_epoch`` as ``FenceStale``, ``permission_denied`` as
``ProofRejected``, ``unknown_execution`` as ``UnknownExecution``) by :func:`refused`, which also translates the store's
failures.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Optional, Sequence

from persistence import (
    AuthorityRefusal, CompressionInProgress, FenceStale, ProofRejected, SessionId, StaleFenceKind, TurnLeaseLost,
    UnknownExecution,
)
from persistence.authority.bindings import SessionBinding
from persistence.core.canonical import canonical_json
from process_identity import holder_process_is_dead

from .. import sql_registry
from .._backend import translated
from ..ddl.state import receipt_typed
from ._shared import conversation_key

__all__ = [
    "BIND_PREFIX",
    "CREATE_PREFIX",
    "DECLARED_PREFIX",
    "HISTORY_PREFIX",
    "LEGACY_PREFIX",
    "RETIRED_PREFIX",
    "binding_record",
    "bump_lease",
    "check_epoch",
    "create_receipt",
    "decode",
    "meta_value",
    "receipt_cells",
    "receipt_dict",
    "receipt_of",
    "refused",
    "require_idle",
    "require_not_executing",
    "route_entry",
    "route_held",
    "unavailable",
    "write_route",
]

CREATE_PREFIX = "create:"
BIND_PREFIX = "bind:"
DECLARED_PREFIX = "declared_key:"
RETIRED_PREFIX = "retired_session:"
LEGACY_PREFIX = "gateway.local_legacy.v1:"
HISTORY_PREFIX = "gateway.history_control.v1."

_FENCE_KINDS = {kind.value: kind for kind in StaleFenceKind}

from ..housekeeping.state_meta import _GET as _META
from ._admissions_rows import _EPOCH

_CREATE_RECEIPT = sql_registry.declare(
    "bindings.receipt", "hot read",
    "SELECT result_json FROM receipts INDEXED BY p1_receipts_key WHERE key = 'create:' || ?1 AND kind = 'create'",
)
_ROUTE = sql_registry.declare(
    "bindings.route", "hot read", "SELECT entry_text FROM routes WHERE route_scope = '' AND session_key = ?1",
)
_PUT_ROUTE = sql_registry.declare(
    "bindings.route.put", "hot write",
    """INSERT INTO routes(route_scope, session_key, entry_text, session_ref, updated_at) VALUES ('', ?1, ?2, ?3, ?4)
    ON CONFLICT(route_scope, session_key) DO UPDATE SET entry_text = excluded.entry_text,
        session_ref = excluded.session_ref""",
)
_BUMP_LEASE = {
    column: sql_registry.declare(
        f"bindings.lease.{column}", "hot write",
        f"""INSERT INTO leases(session_id, resource, {column}) SELECT ?1, 'turn', 1
        WHERE EXISTS (SELECT 1 FROM sessions WHERE id = ?1)
        ON CONFLICT(session_id, resource) DO UPDATE SET {column} = {column} + 1""",
    )
    for column in ("generation", "revision")
}
# The live ledger work on one session: turns not yet terminal (?2 = 1 counts a queued turn too) and live runs.
_LIVE_WORK = sql_registry.declare(
    "bindings.live_work", "hot read",
    """SELECT status FROM turns WHERE session_id = ?1 AND status != 'terminal' AND (?2 OR status != 'queued')
    UNION ALL SELECT status FROM runs WHERE session_id = ?1 AND status IN ('registered', 'running', 'unknown')""",
)
_LEASE = sql_registry.declare(
    "bindings.lease", "hot read",
    "SELECT holder, expires_at FROM leases WHERE session_id = ?1 AND resource = ?2 AND holder IS NOT NULL",
)
_ENDED_BY_COMPRESSION = sql_registry.declare(
    "bindings.compression_closed", "hot read",
    "SELECT 1 FROM sessions WHERE id = ?1 AND end_reason = 'compression' AND ended_at IS NOT NULL",
)


def _typed(exc: AuthorityRefusal) -> AuthorityRefusal:
    """The contract subclass for a fence, unknown-execution or proof refusal; ``exc`` itself for any other code."""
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
    """Raise plain refusals as the contract's typed ones and the store's failures as the contract's errors."""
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


def unavailable() -> AuthorityRefusal:
    return AuthorityRefusal("storage_unavailable")


def check_epoch(conn: Any, epoch: Any) -> None:
    """Refuse ``stale_epoch`` unless ``epoch`` is an int equal to the current owner epoch."""
    row = conn.execute(_EPOCH).fetchone()
    if type(epoch) is not int or row is None or row[0] is None or row[0] != epoch:
        raise FenceStale(StaleFenceKind.STALE_EPOCH, "runtime_epoch", "singleton")


def decode(text: Any) -> Any:
    """A stored JSON text decoded (``ValueError`` when malformed)."""
    if not isinstance(text, str):
        raise ValueError("stored receipt is not text")
    return json.loads(text)


# The receipt members ``receipt_typed`` reads the stored text of when they hold an object or an array.
_TEXT_MEMBERS = ("lineage", "route", "operation", "status", "revision", "branched_session_id")


def receipt_cells(receipt: Mapping[str, Any]) -> tuple:
    """``receipt_typed(receipt, canonical_json(receipt))`` without walking that text (WA-N2): the canonical encoding
    spells a nested value exactly as it spells that value alone, so the object or array members the typed columns read
    are cut from the canonical text of those members only, never from the whole receipt and its policy."""
    nested = {key: receipt[key] for key in _TEXT_MEMBERS if isinstance(receipt.get(key), (Mapping, list, tuple))}
    return receipt_typed(receipt, canonical_json(nested))


def create_receipt(conn: Any, creation_id: str) -> Optional[str]:
    """The stored creation receipt text of ``creation_id``, or None."""
    row = conn.execute(_CREATE_RECEIPT, (creation_id,)).fetchone()
    return None if row is None else row[0]


def receipt_dict(conn: Any, creation_id: str) -> Optional[dict[str, Any]]:
    """The creation receipt of ``creation_id`` decoded to an object, or None when it is absent or does not decode to
    one."""
    try:
        value = decode(create_receipt(conn, creation_id))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def meta_value(conn: Any, key: str) -> Optional[str]:
    row = conn.execute(_META, (key,)).fetchone()
    return None if row is None else row[0]


def binding_record(receipt: Any) -> SessionBinding:
    """The stored receipt as a detached ``SessionBinding``; one that is not an object or misses an identity field is
    ``storage_unavailable``."""
    try:
        if not isinstance(receipt, dict):
            raise TypeError("receipt is not an object")
        lineage = receipt.get("lineage", [receipt["session_id"]])
        return SessionBinding(
            profile_id=receipt["profile_id"], principal_id=receipt["principal_id"], request_id=receipt["request_id"],
            session_id=SessionId(receipt["session_id"]), route=receipt["route"], entry=receipt["entry"],
            policy=receipt["policy"], lineage=tuple(SessionId(sid) for sid in lineage),
            legacy_session_id=receipt.get("legacy_session_id"))
    except (AttributeError, TypeError, KeyError) as exc:
        raise unavailable() from exc


def receipt_of(binding: SessionBinding) -> dict[str, Any]:
    """The receipt dict a ``SessionBinding`` was read from (``lineage`` present unless it is the default)."""
    receipt: dict[str, Any] = {
        "profile_id": binding.profile_id, "principal_id": binding.principal_id, "request_id": binding.request_id,
        "session_id": binding.session_id, "route": binding.route, "entry": dict(binding.entry),
        "policy": dict(binding.policy)}
    if binding.legacy_session_id is not None:
        receipt["legacy_session_id"] = binding.legacy_session_id
    if binding.lineage != (binding.session_id,):
        receipt["lineage"] = list(binding.lineage)
    return json.loads(json.dumps(receipt))


def route_held(conn: Any, route: str) -> bool:
    """Whether ``route`` is in the routing index."""
    return conn.execute(_ROUTE, (route,)).fetchone() is not None


def route_entry(conn: Any, route: str) -> Optional[dict[str, Any]]:
    """The routing entry ``route`` holds, decoded, or None (absent, or not an object)."""
    row = conn.execute(_ROUTE, (route,)).fetchone()
    if row is None:
        return None
    try:
        entry = json.loads(row[0])
    except (TypeError, ValueError):
        return None
    return entry if isinstance(entry, dict) else None


def write_route(conn: Any, route: str, entry: dict[str, Any], now: Optional[float] = None) -> None:
    """Store ``entry`` as ``route``'s routing entry (canonical JSON text, the target in ``session_ref``)."""
    target = entry.get("session_id")
    conn.execute(_PUT_ROUTE, (route, canonical_json(entry), target if isinstance(target, str) else None,
                              time.time() if now is None else now))


def bump_lease(conn: Any, session_id: str, column: str) -> None:
    """Advance the session's runtime ``generation`` or ``revision`` (its turn lease row's counter)."""
    conn.execute(_BUMP_LEASE[column], (session_id,))


def _live_states(conn: Any, session_id: str, *, queued: bool) -> set[str]:
    return {row[0] for row in conn.execute(_LIVE_WORK, (session_id, int(queued))).fetchall()}


def _refuse_states(states: set[str]) -> None:
    if "unknown" in states:
        raise AuthorityRefusal("unknown_execution")
    if states:
        raise AuthorityRefusal("session_busy")


def require_not_executing(conn: Any, session_ids: Sequence[str]) -> None:
    """Refuse while a turn is started or unknown, or a run is live, on any of ``session_ids`` (a queued follower waits
    on the owner and runs against whatever target the write publishes)."""
    for sid in session_ids:
        _refuse_states(_live_states(conn, sid, queued=False))


def _live(row: Any, now: float) -> bool:
    return row is not None and row[1] is not None and row[1] > now and not holder_process_is_dead(row[0])


def require_idle(conn: Any, session_ids: Sequence[str], *, now: Optional[float] = None) -> None:
    """Refuse while any of ``session_ids`` has queued, started or unknown turns or a live run, then (for a row not
    ended by compression, whose live successor carries its leases) while a live turn lease on its conversation
    (``TurnLeaseLost``) or a live compaction lease (``CompressionInProgress``) is held by a process not provably dead."""
    at = time.time() if now is None else now
    for sid in session_ids:
        _refuse_states(_live_states(conn, sid, queued=True))
        if conn.execute(_ENDED_BY_COMPRESSION, (sid,)).fetchone() is not None:
            continue
        if _live(conn.execute(_LEASE, (conversation_key(conn, sid), "turn")).fetchone(), at):
            raise TurnLeaseLost(SessionId(sid))
        if _live(conn.execute(_LEASE, (sid, "compaction")).fetchone(), at):
            raise CompressionInProgress(SessionId(sid))
