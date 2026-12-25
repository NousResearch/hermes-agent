"""Structured results returned by execution isolation backends."""

from dataclasses import dataclass, field
from enum import Enum


class IsolationStatus(str, Enum):
    """Outcome of an isolation attempt."""

    NOT_STARTED = "not_started"
    ENFORCED = "enforced"
    DEGRADED = "degraded"
    FAILED = "failed"


@dataclass(frozen=True)
class IsolationFailure:
    """A restriction or setup operation that could not be enforced."""

    restriction: str
    code: str
    message: str

    def __post_init__(self) -> None:
        if not self.restriction:
            raise ValueError("Failure restriction cannot be empty")
        if not self.code:
            raise ValueError("Failure code cannot be empty")
        if not self.message:
            raise ValueError("Failure message cannot be empty")


@dataclass(frozen=True)
class IsolationResult:
    """Evidence returned by an isolation backend after an attempt."""

    status: IsolationStatus
    backend: str
    pid: int | None = None
    enforced_restrictions: frozenset[str] = field(default_factory=frozenset)
    failures: tuple[IsolationFailure, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.status, IsolationStatus):
            raise TypeError("status must be an IsolationStatus")
        if not self.backend:
            raise ValueError("backend cannot be empty")
        if self.pid is not None and (
            isinstance(self.pid, bool) or not isinstance(self.pid, int) or self.pid <= 0
        ):
            raise ValueError("pid must be a positive integer or None")
        if self.status == IsolationStatus.ENFORCED and self.failures:
            raise ValueError("An enforced result cannot contain failures")
        if self.status == IsolationStatus.FAILED and self.pid is not None:
            raise ValueError("A failed launch cannot report a running process")

    @property
    def is_enforced(self) -> bool:
        """True only when the backend reports complete enforcement."""
        return self.status == IsolationStatus.ENFORCED
