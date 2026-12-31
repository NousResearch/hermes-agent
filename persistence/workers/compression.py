"""The worker receipt stream's compression state operations.

A managed worker drives its compressor's durable state through the owner (``agent/compaction/turn/runtime_bridge.py``); each verb is one operation of the receipt transaction documented in :mod:`persistence.workers.executions`. Each writes the state the owner's own verbs read: the compression lock and turn lease of :class:`persistence.authority.coordination.CoordinationRepository`, the cooldown and counters on the session row, the transcript's active rows. Values are kept as sent (epoch-second floats), so the digest matches the producer's. Payload checks refuse with ``invalid_params`` after the receipt fences and the replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Any, Protocol

from ..conversation.messages import ConversationPeer
from ..core.errors import AuthorityRefusal
from ..core.fences import AuthorityEpoch, ExecutionGeneration
from ..core.identity import SessionId

if TYPE_CHECKING:
    from .executions import WorkerExecutionId, WorkerTurnLease

__all__ = ["BREAKER_METHODS", "WorkerCompressionRepository", "WorkerCooldown", "WorkerCooldownSnapshot", "validate_breaker_payload"]


BREAKER_METHODS = {
    "compression.breaker.get": "get_compression_breaker_state",
    "compression.breaker.set": "set_compression_breaker_state",
    "compression.breaker.claim": "claim_compression_recovery_probe",
    "compression.breaker.validate": "validate_compression_recovery_probe",
    "compression.breaker.release": "release_compression_recovery_probe",
}


def _finite_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def _counter(value: Any) -> bool:
    return type(value) is int and 0 <= value < 1 << 63


def _token(value: Any) -> bool:
    return isinstance(value, str) and len(value) <= 1024


_PROBE_FIELDS = {"now": _finite_number, "probe_token": _token}
_BREAKER_PAYLOAD_FIELDS = {
    "compression.breaker.get": ({}, {}),
    "compression.breaker.set": ({
        "ineffective_count": _counter,
        "fallback_streak": lambda value: value is None or _counter(value),
        "expected_probe_token": lambda value: value is None or _token(value),
    }, {"recovery_at": _finite_number}),
    "compression.breaker.claim": ({"now": _finite_number, "recovery_seconds": _finite_number},
                                  {"bypass_deadline": lambda value: type(value) is bool,
                                   "preview": lambda value: type(value) is bool}),
    "compression.breaker.validate": (_PROBE_FIELDS, {}),
    "compression.breaker.release": (_PROBE_FIELDS, {}),
}


def validate_breaker_payload(operation: str, payload: Any) -> None:
    """Check the closed wire payload before passing it unchanged to the lineage repository."""
    required, optional = _BREAKER_PAYLOAD_FIELDS[operation]
    if not isinstance(payload, dict) or required.keys() - payload.keys():
        raise AuthorityRefusal("invalid_params")
    checks = required | optional
    if any(key not in checks or not checks[key](value) for key, value in payload.items()):
        raise AuthorityRefusal("invalid_params")
    if operation == "compression.breaker.claim" and not isfinite(float(payload["now"]) + max(1.0, float(payload["recovery_seconds"]))):
        raise AuthorityRefusal("invalid_params")
    if operation == "compression.breaker.set" and payload["expected_probe_token"] is None:
        if payload["ineffective_count"] != 0 or payload["fallback_streak"] not in (None, 0) or payload.get("recovery_at", 0.0) != 0.0:
            raise AuthorityRefusal("invalid_params")


@dataclass(frozen=True, slots=True)
class WorkerCooldown:
    """A ``compression.cooldown.record`` payload ``{"cooldown_until", "error"}``: a finite epoch-second deadline and the latest diagnostic."""

    cooldown_until: float
    error: str | None = None


@dataclass(frozen=True, slots=True)
class WorkerCooldownSnapshot:
    """The cooldown a worker captured before an attempt (``{"session_exists", "cooldown_until", "error"}``), restored after a failed one."""

    session_exists: bool
    cooldown_until: float | None = None
    error: str | None = None


class WorkerCompressionRepository(Protocol):
    """The worker compression state operations; each runs the receipt transaction on the worker's session ``session_id``."""

    def acquire_compression_lock(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, lease: WorkerTurnLease) -> bool:
        """``compression.lock.acquire``: the session's compression lock for ``lease.holder`` until now + ``ttl_seconds``; an expired lock or one whose holder this host proves dead is reclaimed; a live lock of the same holder answers True unchanged, another holder's False."""
        ...

    def renew_compression_lock(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, lease: WorkerTurnLease) -> bool:
        """``compression.lock.renew``: move the expiry of ``lease.holder``'s lock to now + ``ttl_seconds``, expired or not; True when a row changed."""
        ...

    def compression_lock_holder(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> str | None:
        """``compression.lock.holder`` with ``{}``: the holder of the unexpired lock, else ``None``; a replay answers the holder recorded then."""
        ...

    def cleanup_compression_lock(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, target_session_id: SessionId, holder: str) -> None:
        """``compression.cleanup`` with ``{"target", "holder"}``: the target readable by the worker and on its conversation key (``permission_denied``); then ``holder``'s lock on the target is deleted."""
        ...

    def record_compression_cooldown(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, cooldown: WorkerCooldown) -> None:
        """``compression.cooldown.record``: the stored deadline merge-maxes with ``cooldown_until``; the error is always replaced."""
        ...

    def restore_compression_cooldown(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, snapshot: WorkerCooldownSnapshot) -> None:
        """``compression.cooldown.restore`` with ``{"snapshot"}``: deadline and error written as captured; a snapshot taken without a session row, or a read-back that differs, is :class:`persistence.CooldownRestoreRefused` and commits nothing."""
        ...

    def clear_compression_cooldown(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> None:
        """``compression.cooldown.clear`` with ``{}``: the restore of ``(True, None, None)``."""
        ...

    def set_compression_fallback_streak(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, streak: int) -> None:
        """``compression.fallback`` with ``{"value"}``: a non-negative int."""
        ...

    def set_compression_ineffective_count(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, count: int) -> None:
        """``compression.ineffective`` with ``{"value"}``: a non-negative int."""
        ...

    def set_compression_count(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, count: int) -> None:
        """``compression.count`` with ``{"value"}``: a non-negative int, the session's committed compactions (#146153). An owner from before this verb refuses it as an unknown operation."""
        ...

    def set_compression_recovery_deadline(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, deadline: float | None) -> None:
        """``compression.recovery`` with ``{"value"}``: a finite number of epoch seconds, or ``None`` to disarm."""
        ...

    def compression_watermark(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> int:
        """``compression.watermark`` with ``{}``: the newest active row id of the session, 0 when none."""
        ...

    def reopen_orphaned_compression(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int) -> bool:
        """``compression.reopen`` with ``{}``: clear the compression end stamp of a session with no continuation child and no live lock (an expired lock row is deleted); False otherwise."""
        ...

    def compression_boundary(self, *, epoch: AuthorityEpoch, execution_id: WorkerExecutionId, session_id: SessionId, generation: ExecutionGeneration, sequence: int, peer: ConversationPeer) -> int | None:
        """``compression.boundary`` with ``{"session_key", "source"}``: the peer must be the worker session's own (``permission_denied``); the conversation generation ``MessageRepository.latest_conversation_boundary`` reads."""
        ...
