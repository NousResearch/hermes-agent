"""Process-local turn leases for delegated MCP sessions.

Identity is taken from the turn that issues the lease: ``session_id``, host,
profile, and ``caller_kind``. ``caller_kind`` is the closed set operator,
subagent, fork, cron, and oneshot. The turn lease is not a prompt field.
The token stays in process memory and is not written to a log or a tool error.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import hmac
import logging
import secrets
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, NoReturn

from hermes_constants import hermes_home_key

logger = logging.getLogger(__name__)

CALLER_KINDS = frozenset({"operator", "subagent", "fork", "cron", "oneshot"})

_DUMMY_LEASE = "A" * 43
_LOCK = threading.Lock()
_ROWS: list[DelegatedMcpLease] = []

_ONESHOT_CONTEXT_SOURCES = frozenset({"kanban", "tool", "oneshot", "a2a"})
_ONESHOT_RECORD_SOURCES = frozenset({"kanban", "tool", "oneshot", "a2a", "webhook"})
_DIRECT_CHAT = frozenset({None, "", "dm", "private"})


class DelegatedMcpLeaseError(Exception):
    """Public refusal. The message and ``code`` do not name the internal reason."""

    code = "lease_rejected"

    def __init__(self, message: str = "lease rejected") -> None:
        super().__init__(message)
        self.code = "lease_rejected"


@dataclass(slots=True)
class DelegatedMcpLease:
    token: str
    agent_ref: weakref.ref
    context: contextvars.Context
    home_key: str
    session_id: str
    turn_id: str
    project: str | None
    cwd: str | None
    caller_kind: str
    host_id: str
    issued_at: float

    def __repr__(self) -> str:
        return (
            "DelegatedMcpLease("
            f"session_id={self.session_id!r}, turn_id={self.turn_id!r}, "
            f"host_id={self.host_id!r}, caller_kind={self.caller_kind!r})"
        )


def _session_id_of(agent: Any) -> str:
    session_id = getattr(agent, "session_id", None)
    return session_id if isinstance(session_id, str) else ""


def _correlation(token: Any) -> str:
    raw = token.encode("utf-8") if isinstance(token, str) else b""
    return hashlib.sha256(raw).hexdigest()[:8]


def _reject(
    outcome: str,
    *,
    token: Any,
    host_id: str | None,
    session_id: str | None,
    tool_name: str | None,
) -> NoReturn:
    logger.info(
        "delegated_mcp_lease outcome=%s correlation=%s host_id=%s session_id=%s tool=%s",
        outcome,
        _correlation(token),
        host_id or "",
        session_id or "",
        tool_name or "",
    )
    raise DelegatedMcpLeaseError("lease rejected")


def _purge_locked(agent: Any) -> None:
    _ROWS[:] = [row for row in _ROWS if row.agent_ref() is not agent]


def _drop_dead_locked() -> None:
    _ROWS[:] = [row for row in _ROWS if row.agent_ref() is not None]


def _classify_context(agent: Any) -> str | None:
    """Most restricted match. Raises through to the caller on a probe error."""
    from cron.execution_identity import current_cron_execution
    from hermes_cli.plugin_session import (
        fork_origin,
        in_delegated_child,
        session_source,
        turn_origin,
    )

    if int(getattr(agent, "_delegate_depth", 0) or 0) > 0 or in_delegated_child():
        return "subagent"
    if getattr(agent, "_persist_disabled", False) or fork_origin():
        return "fork"
    if getattr(agent, "platform", None) == "cron" or current_cron_execution() is not None:
        return "cron"
    if turn_origin() is not None or session_source() in _ONESHOT_CONTEXT_SOURCES:
        return "oneshot"
    if getattr(agent, "_oneshot_session", None) is True:
        return "oneshot"
    session_id = _session_id_of(agent)
    if not session_id.strip():
        return "oneshot"
    return None


def _classify_record(record: Any) -> str:
    if record is None:
        # No row is not evidence of an operator. Every other unreadable case in
        # derive_caller_kind degrades to the restricted kind, so do the same
        # here: "operator" is the only key to cronjob_manage.
        return "oneshot"
    from persistence.conversation.sessions import SessionLineageKind

    source = getattr(record, "source", None)
    if source == "subagent":
        return "subagent"
    if getattr(record, "lineage_kind", None) == SessionLineageKind.DELEGATE:
        return "subagent"
    config = getattr(record, "model_config", None) or {}
    if isinstance(config, dict) and config.get("_delegate_from"):
        return "subagent"
    if source == "cron":
        return "cron"
    if source in _ONESHOT_RECORD_SOURCES:
        return "oneshot"
    if getattr(record, "chat_type", None) not in _DIRECT_CHAT:
        return "oneshot"
    return "operator"


def _lookup_session(session_id: str) -> Any:
    """One direct session read. Exceptions propagate to ``derive_caller_kind``."""
    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence, profile_scope

    database = open_persistence(profile_scope(home=get_hermes_home()), eager=True)
    try:
        return database.sessions.get(session_id)
    finally:
        close = getattr(database, "close", None)
        if callable(close):
            close()


def derive_caller_kind(agent: Any) -> str:
    """Classify the turn thread. A probe or record error is oneshot."""
    try:
        kind = _classify_context(agent)
    except Exception as exc:  # health: allow BLE001 -- fail-closed caller probe logs only exception type to avoid leaking credentials
        logger.debug("delegated_mcp caller probe failed type=%s", type(exc).__name__)
        return "oneshot"
    if kind is not None:
        return kind if kind in CALLER_KINDS else "oneshot"
    session_id = _session_id_of(agent)
    if not session_id.strip():
        return "oneshot"
    try:
        record = _lookup_session(session_id)
    except Exception as exc:  # health: allow BLE001 -- fail-closed session lookup logs only exception type to avoid leaking credentials
        logger.debug("delegated_mcp session read failed type=%s", type(exc).__name__)
        return "oneshot"
    kind = _classify_record(record)
    return kind if kind in CALLER_KINDS else "oneshot"


def issue_lease(
    agent: Any,
    *,
    turn_id: str,
    host_id: str,
    project: str | None = None,
    cwd: str | None = None,
) -> DelegatedMcpLease:
    """Issue a multi-use lease on the turn thread and replace that agent's rows."""
    if not isinstance(host_id, str) or not host_id:
        raise ValueError("host_id is required")
    context = contextvars.copy_context()
    caller_kind = derive_caller_kind(agent)
    if caller_kind not in CALLER_KINDS:
        caller_kind = "oneshot"
    lease = DelegatedMcpLease(
        token=secrets.token_urlsafe(32),
        agent_ref=weakref.ref(agent),
        context=context,
        home_key=hermes_home_key(),
        session_id=_session_id_of(agent),
        turn_id=turn_id if isinstance(turn_id, str) else str(turn_id),
        project=project,
        cwd=cwd,
        caller_kind=caller_kind,
        host_id=host_id,
        issued_at=time.monotonic(),
    )
    # Purge and insert share the lock. The lock is not re-entrant.
    with _LOCK:
        _purge_locked(agent)
        _drop_dead_locked()
        _ROWS.append(lease)
    return lease


def _scan(token: Any) -> DelegatedMcpLease | None:
    # hmac.compare_digest rejects non-ASCII str. Those tokens are not comparable:
    # scan the dummy only, still under the lock, and leave the row unmatched.
    valid = isinstance(token, str) and len(token) <= 128 and token.isascii()
    presented = token if valid else _DUMMY_LEASE
    matched: DelegatedMcpLease | None = None
    with _LOCK:
        kept: list[DelegatedMcpLease] = []
        for row in _ROWS:
            if valid:
                hit = bool(hmac.compare_digest(presented, row.token))
            else:
                hmac.compare_digest(_DUMMY_LEASE, row.token)
                hit = False
            if hit and matched is None:
                matched = row
            if row is matched or row.agent_ref() is not None:
                kept.append(row)
        _ROWS[:] = kept
        hmac.compare_digest(presented, _DUMMY_LEASE)
    if not valid or matched is None:
        return None
    return matched


def validate_lease(
    token: Any,
    *,
    expected_host_id: str,
    expected_home_key: str | None = None,
    tool_name: str | None = None,
) -> DelegatedMcpLease:
    """Return the live lease or raise ``DelegatedMcpLeaseError``. Does not revoke."""
    matched = _scan(token)
    if matched is None:
        _reject(
            "unknown_token",
            token=token,
            host_id=expected_host_id,
            session_id="",
            tool_name=tool_name,
        )
    if expected_home_key is None:
        expected_home_key = hermes_home_key()
    if expected_home_key != matched.home_key:
        _reject(
            "other_profile",
            token=matched.token,
            host_id=matched.host_id,
            session_id=matched.session_id,
            tool_name=tool_name,
        )
    if expected_host_id != matched.host_id:
        _reject(
            "other_host",
            token=matched.token,
            host_id=matched.host_id,
            session_id=matched.session_id,
            tool_name=tool_name,
        )
    agent = matched.agent_ref()
    if agent is None:
        with _LOCK:
            _ROWS[:] = [row for row in _ROWS if row is not matched]
        _reject(
            "parent_gone",
            token=matched.token,
            host_id=matched.host_id,
            session_id=matched.session_id,
            tool_name=tool_name,
        )
    if getattr(agent, "_current_turn_id", None) != matched.turn_id:
        _reject(
            "turn_moved_on",
            token=matched.token,
            host_id=matched.host_id,
            session_id=matched.session_id,
            tool_name=tool_name,
        )
    return matched


def revoke_lease(token: Any) -> None:
    """Drop a lease. Unknown tokens and non-strings are a no-op."""
    if not isinstance(token, str):
        return
    with _LOCK:
        _ROWS[:] = [row for row in _ROWS if row.token != token]


def purge_agent_leases(agent: Any) -> None:
    """Drop every row whose agent is this object."""
    with _LOCK:
        _purge_locked(agent)


@contextlib.contextmanager
def commit_fence(
    lease: DelegatedMcpLease,
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> Iterator[None]:
    """Serialize a short publication step against ``revoke_lease`` / ``purge_agent_leases``.

    Holds ``_LOCK`` across the final cancellation/lease check and the caller's
    atomic publication so revocation and commit have a strict linearizable order.
    """
    with _LOCK:
        if check_cancelled is not None:
            check_cancelled()
        if not any(row is lease for row in _ROWS):
            raise DelegatedMcpLeaseError("lease rejected")
        agent = lease.agent_ref()
        if agent is None or getattr(agent, "_current_turn_id", None) != lease.turn_id:
            raise DelegatedMcpLeaseError("lease rejected")
        yield
