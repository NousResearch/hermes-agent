"""The worker lease operations on sqlite-v2: the turn lease (``turn.acquire``, ``turn.renew``, ``turn.cleanup``) and
the compression lock (``compression.lock.acquire``, ``.renew``, ``.holder``, ``compression.cleanup``), each a handler
of the receipt transaction (``_core``).

Both fences are the ``leases`` rows ``CoordinationRepository`` serves, through its own statements: the turn lease on
the worker session's conversation key, the compression lock on the session as given. A row is never deleted (its
``generation`` and ``revision`` are the session's runtime fences): a release clears the holder. An acquire takes a
row with no holder, one expired or one whose holder this host proves dead, and confirms a live row of the same
holder; a cleanup releases a holder's row on a target the worker may read (its lineage and compression relatives)
that shares the worker session's conversation key.
"""

from __future__ import annotations

import math
import time
from typing import Any

from persistence import AuthorityRefusal
from process_identity import holder_process_is_dead

from .._lineage import lineage_session_ids
from ..authority._shared import compression_relatives, conversation_key
from ..authority.coordination import _LEASE_REFRESH, _LEASE_RELEASE, _LOCK_HOLDER, _claim_lease
from ._core import Handler, text

__all__ = ["HANDLERS", "authorize_target"]

_TTL_MIN, _TTL_MAX = 0.1, 3600.0


def _ttl(value: Any) -> float:
    """A lease TTL: a finite number (not a bool) in ``[0.1, 3600]``."""
    if type(value) not in (int, float) or not math.isfinite(value) or not _TTL_MIN <= value <= _TTL_MAX:
        raise AuthorityRefusal("invalid_params")
    return float(value)


def _lease(payload: Any) -> tuple[str, float]:
    """``(holder, ttl)`` of a ``{"holder", "ttl_seconds"}`` payload."""
    if not isinstance(payload, dict) or set(payload) != {"holder", "ttl_seconds"}:
        raise AuthorityRefusal("invalid_params")
    return text(payload["holder"]), _ttl(payload["ttl_seconds"])


def _cleanup(payload: Any) -> tuple[str, str]:
    """``(target, holder)`` of a ``{"target", "holder"}`` payload."""
    if not isinstance(payload, dict) or set(payload) != {"target", "holder"}:
        raise AuthorityRefusal("invalid_params")
    return text(payload["target"]), text(payload["holder"])


def authorize_target(conn: Any, session_id: str, target: str) -> None:
    """``permission_denied`` unless ``target`` is in the worker session's lineage or among its compression
    relatives."""
    readable = set(lineage_session_ids(conn, session_id)) | compression_relatives(conn, [session_id])
    if target not in readable:
        raise AuthorityRefusal("permission_denied")


def _same_conversation(conn: Any, session_id: str, target: str) -> str:
    """The worker session's conversation key, ``permission_denied`` unless ``target`` shares it."""
    key = conversation_key(conn, session_id)
    if conversation_key(conn, target) != key:
        raise AuthorityRefusal("permission_denied")
    return key


def _turn_acquire(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    lease_holder, ttl = _lease(payload)
    now = time.time()
    acquired, _ = _claim_lease(conn, conversation_key(conn, session_id), "turn", lease_holder, now, now + ttl,
                               lambda h, e: e is None or float(e) <= now or holder_process_is_dead(h))
    return {"value": bool(acquired)}


def _turn_renew(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    lease_holder, ttl = _lease(payload)
    key = conversation_key(conn, session_id)
    return {"value": conn.execute(_LEASE_REFRESH, (time.time() + ttl, key, "turn", lease_holder)).rowcount > 0}


def _turn_cleanup(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    target, lease_holder = _cleanup(payload)
    authorize_target(conn, session_id, target)
    conn.execute(_LEASE_RELEASE, (_same_conversation(conn, session_id, target), "turn", lease_holder))
    return {"released": True}


def _lock_acquire(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    lease_holder, ttl = _lease(_with_default_ttl(payload))
    now = time.time()
    acquired, _ = _claim_lease(conn, session_id, "compaction", lease_holder, now, now + ttl,
                               lambda h, e: e is None or e < now or holder_process_is_dead(h))
    return {"value": bool(acquired)}


def _lock_renew(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    lease_holder, ttl = _lease(_with_default_ttl(payload))
    return {"value": conn.execute(_LEASE_REFRESH, (time.time() + ttl, session_id, "compaction",
                                                   lease_holder)).rowcount > 0}


def _with_default_ttl(payload: Any) -> Any:
    """A compression lock payload may leave ``ttl_seconds`` out (300 s); a turn lease payload may not."""
    if isinstance(payload, dict) and "ttl_seconds" not in payload and set(payload) == {"holder"}:
        return {**payload, "ttl_seconds": 300.0}
    return payload


def _lock_holder(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    if payload != {}:
        raise AuthorityRefusal("invalid_params")
    row = conn.execute(_LOCK_HOLDER, (session_id, time.time())).fetchone()
    return {"value": row[0] if row else None}


def _lock_cleanup(holder: Any, conn: Any, session_id: str, payload: Any) -> dict[str, Any]:
    target, lease_holder = _cleanup(payload)
    authorize_target(conn, session_id, target)
    _same_conversation(conn, session_id, target)
    conn.execute(_LEASE_RELEASE, (target, "compaction", lease_holder))
    return {"value": None}


#: The lease operations of the receipt stream, by name.
HANDLERS: dict[str, Handler] = {
    "turn.acquire": _turn_acquire, "turn.renew": _turn_renew, "turn.cleanup": _turn_cleanup,
    "compression.lock.acquire": _lock_acquire, "compression.lock.renew": _lock_renew,
    "compression.lock.holder": _lock_holder, "compression.cleanup": _lock_cleanup,
}
