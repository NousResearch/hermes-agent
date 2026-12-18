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
    profile_name: str
    board: str | None = None
    task_id: TaskId
    assignee: str | None = None
    run_id: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskClaimed(Job):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskCompleted(Job):
    summary: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskBlocked(Job):
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerSpawned(Job):
    worker_pid: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerExited(Job):
    worker_pid: int | None = None
    exit_kind: str
    exit_code: int | None = None
    outcome: str
    retry_status: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StaleClaim(Job):
    worker_pid: int | None = None
    heartbeat_stale: bool
    retry_status: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskUpdated(Job):
    changed_fields: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class DispatchTick(Event):
    profile_name: str
    board: str | None = None
    dry_run: bool
    outcome: str
    result: Arguments
