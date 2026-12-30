"""The shared steps of the sqlite-v2 runtime authority, each on the caller's connection: the identity checks, the epoch
fence, the mutation receipts, the runtime counters and the refusal translation.

Where each runtime fact lives:

- The store-wide epoch is the newest ``epochs`` row (``MAX(epoch)``, one primary-key seek).
- A mutation receipt is a ``receipts`` row of kind ``mutation`` at the ``gateway.mutation.v1.*`` key
  ``mutation_receipt_key`` derives; ``digest`` holds the request digest and ``result_json`` the receipt result (the
  committed result as canonical JSON). The row outlives its session, so an exact retry of a delete replays.
- A session's runtime revision and generation are the ``revision`` and ``generation`` of its ``turn`` lease row
  (``0`` while the row is absent).
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from typing import Any, Iterable, Iterator, Optional

from persistence import AuthorityRefusal, FenceStale, ProofRejected, StaleFenceKind, UnknownExecution
from persistence.core.canonical import canonical_json

from .. import sql_registry
from .._backend import translated
from .._lineage import resolve_session_id
from ..ddl.state import receipt_typed

__all__ = [
    "bump",
    "check_epoch",
    "counters",
    "current_epoch",
    "has_receipt",
    "refused",
    "replay",
    "sqlite_payload_json",
    "sqlite_text",
    "store_receipt",
    "text",
]

_FENCE_KINDS = {kind.value: kind for kind in StaleFenceKind}

_EPOCH = sql_registry.declare("runtime.epoch", "hot read", "SELECT MAX(e.epoch) FROM epochs e")
_RECEIPT = sql_registry.declare(
    "runtime.receipt", "hot read",
    "SELECT r.digest, r.result_json FROM receipts r WHERE r.key = ?1 AND r.kind = 'mutation'",
)
_PUT_RECEIPT = sql_registry.declare(
    "runtime.receipt.put", "hot write",
    """INSERT INTO receipts(key, kind, principal_id, session_id, request_id, digest, result_json, created_at,
        r_session_id, r_lineage, r_target, r_route, r_operation, r_status, r_revision, r_branched)
    VALUES (?1, 'mutation', ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)""",
)
_COUNTERS = sql_registry.declare(
    "runtime.counters", "hot read",
    "SELECT l.revision, l.generation FROM leases l WHERE l.session_id = ?1 AND l.resource = 'turn'",
)
_BUMP = {
    column: sql_registry.declare(
        f"runtime.bump.{column}", "hot write",
        f"""INSERT INTO leases(session_id, resource, {column}) SELECT s.id, 'turn', 1 FROM sessions s WHERE s.id = ?1
        ON CONFLICT(session_id, resource) DO UPDATE SET {column} = leases.{column} + 1""",
    )
    for column in ("revision", "generation")
}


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


def text(value: Any) -> str:
    """``value`` when it is an identity text (a non-empty string of at most 1024 characters), else ``invalid_params``."""
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise AuthorityRefusal("invalid_params")
    return value


def sqlite_text(value: str) -> str:
    """JSON text bindable by SQLite: a split surrogate pair re-joined, an unpaired surrogate replaced by U+FFFD."""
    if value.isascii():
        return value
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return value


def sqlite_payload_json(value: Any) -> str:
    """``canonical_json(value)``, bindable by SQLite: canonical text holding a surrogate is stored with every non-ASCII
    character escaped, so the decoded value (and every digest derived from it) is unchanged."""
    encoded = canonical_json(value)
    if encoded.isascii():
        return encoded
    try:
        encoded.encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return encoded


def current_epoch(conn: Any) -> Optional[int]:
    row = conn.execute(_EPOCH).fetchone()
    return None if row is None or row[0] is None else int(row[0])


def check_epoch(conn: Any, epoch: Any) -> None:
    """``stale_epoch`` unless ``epoch`` is an int equal to the store's current epoch."""
    current = current_epoch(conn)
    if type(epoch) is not int or current is None or current != epoch:
        raise AuthorityRefusal("stale_epoch")


def replay(conn: Any, key: str, digest: str) -> Optional[dict[str, Any]]:
    """The stored result of an exact retry, None when unseen; another request under the key is ``admission_conflict``."""
    row = conn.execute(_RECEIPT, (key,)).fetchone()
    if row is None:
        return None
    if row[0] != digest:
        raise AuthorityRefusal("admission_conflict")
    return json.loads(row[1])


def has_receipt(conn: Any, key: str) -> bool:
    return conn.execute(_RECEIPT, (key,)).fetchone() is not None


def store_receipt(conn: Any, key: str, digest: str, result: Any, *, principal_id: Optional[str] = None,
                  session_id: Optional[str] = None, request_id: Optional[str] = None) -> dict[str, Any]:
    """Store ``result`` as the mutation receipt at ``key``; returns the result as a replay will read it."""
    stored = sqlite_text(canonical_json(result))
    replay = json.loads(stored)
    conn.execute(_PUT_RECEIPT, (key, principal_id, session_id, request_id, digest, stored, time.time(),
                                *receipt_typed(replay, stored)))
    return replay


def counters(conn: Any, session_id: str) -> Optional[tuple[int, int]]:
    """``(revision, generation)`` of the session ``session_id`` names, None when no session holds the id."""
    resolved = resolve_session_id(conn, session_id)
    if resolved is None:
        return None
    row = conn.execute(_COUNTERS, (resolved,)).fetchone()
    return (0, 0) if row is None else (int(row[0]), int(row[1]))


def bump(conn: Any, session_ids: Iterable[str], column: str = "revision") -> None:
    """Advance ``column`` once on the session of each id that names one (each session once)."""
    sessions = dict.fromkeys(sid for raw in session_ids if raw and (sid := resolve_session_id(conn, raw)))
    for sid in sessions:
        conn.execute(_BUMP[column], (sid,))
