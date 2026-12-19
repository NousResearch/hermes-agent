"""Kanban dispatch and worker lifecycle."""

from dataclasses import dataclass

from .ids import (
    TaskId,
)
from .projection import (
    Arguments,
    Event,
)

@dataclass(frozen=True, slots=True, kw_only=True)
class Job(Event):
    """Common fields for deprecated Kanban task and worker lifecycle events."""

    profile_name: str
    board: str | None = None
    task_id: TaskId
    assignee: str | None = None
    run_id: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskClaimed(Job):
    """Snapshot emitted when the Kanban dispatcher claims a task (before spawn)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskCompleted(Job):
    """Snapshot emitted when a Kanban task completion commits."""

    summary: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskBlocked(Job):
    """Snapshot emitted when a Kanban task enters the blocked state."""

    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerSpawned(Job):
    """Snapshot emitted after a Kanban worker PID is recorded."""

    worker_pid: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerExited(Job):
    """Snapshot emitted when a sweep detects a Kanban worker exit."""

    worker_pid: int | None = None
    exit_kind: str
    exit_code: int | None = None
    outcome: str
    retry_status: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StaleClaim(Job):
    """Snapshot emitted when an expired Kanban task claim is reclaimed."""

    worker_pid: int | None = None
    heartbeat_stale: bool
    retry_status: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskUpdated(Job):
    """Snapshot emitted when a Kanban task row is edited outside claim, complete, or block."""

    changed_fields: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class DispatchTick(Event):
    """Snapshot emitted after a Kanban dispatch pass finishes outside the board lock."""
    profile_name: str
    board: str | None = None
    dry_run: bool
    outcome: str
    result: Arguments
