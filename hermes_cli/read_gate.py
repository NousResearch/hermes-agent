"""Fail-closed verification for stored values that can drive an action."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Generic, Literal, TypeVar


T = TypeVar("T")
R = TypeVar("R")

_RECOVERY = "Re-fetch from the system of record or ask its owner before acting."


class ReadGateAuthError(RuntimeError):
    """A source read failed because its authority rejected the caller.

    Authentication failures must reach the integration's existing recovery
    path instead of being flattened into a generic unavailable-source result.
    """


@dataclass(frozen=True)
class GateRecord(Generic[T]):
    """A stored claim and the provenance of its last source-of-record check."""

    value: T
    source: str | None
    checked_at: datetime | None

    def verify(self, fetch_source: Callable[[], T]) -> Verified[T] | Unverified[T]:
        """Re-read the authority and compare it with this stored claim."""
        if not self.source or self.checked_at is None:
            return Unverified(self, "missing_provenance", "claim has no traceable source and last-check time")
        try:
            current = fetch_source()
        except ReadGateAuthError:
            raise
        except Exception as exc:  # health: allow BLE001 -- fetch_source is an injected system-of-record boundary; every read failure must stop the action
            return Unverified(self, "source_unavailable", f"system of record could not be read: {type(exc).__name__}")
        if current != self.value:
            return Unverified(self, "mismatch", "stored claim differs from the system of record")
        return Verified(self, current, datetime.now().astimezone())


@dataclass(frozen=True)
class Verified(Generic[T]):
    record: GateRecord[T]
    value: T
    verified_at: datetime


@dataclass(frozen=True)
class Unverified(Generic[T]):
    record: GateRecord[T]
    cause: Literal["missing_provenance", "source_unavailable", "mismatch"]
    reason: str
    decision: str = "stop"
    recovery: str = _RECOVERY


class ReadGateStopped(RuntimeError):
    """Raised before an action when its driving claim cannot be verified."""

    def __init__(self, result: Unverified[object]):
        self.result = result
        super().__init__(f"Unverified claim: {result.reason}. {result.recovery}")


def require_verified(record: GateRecord[T], fetch_source: Callable[[], T]) -> Verified[T]:
    """Return verified source data or stop the caller before it can act."""
    result = record.verify(fetch_source)
    if isinstance(result, Unverified):
        raise ReadGateStopped(result)
    return result


def run_verified(
    record: GateRecord[T], fetch_source: Callable[[], T], action: Callable[[T], R]
) -> R:
    """Run ``action`` only when a fresh source read confirms the stored claim."""
    return action(require_verified(record, fetch_source).value)


__all__ = [
    "GateRecord",
    "ReadGateAuthError",
    "ReadGateStopped",
    "Unverified",
    "Verified",
    "require_verified",
    "run_verified",
]
