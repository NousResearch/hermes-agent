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
    """Fields shared by Kanban task events."""

    profile_name: str
    board: str | None = None
    task_id: TaskId
    assignee: str | None = None
    run_id: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskClaimed(Job):
    """A task claimed by the dispatcher."""


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskCompleted(Job):
    """A completed task and its summary."""

    summary: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskBlocked(Job):
    """A blocked task and the reason."""

    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerSpawned(Job):
    """A worker that started on a task."""

    worker_pid: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerExited(Job):
    """A worker whose process is gone, and what happens to its task."""

    worker_pid: int | None = None
    exit_kind: str
    exit_code: int | None = None
    outcome: str
    retry_status: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StaleClaim(Job):
    """A task reclaimed after its claim expired."""

    worker_pid: int | None = None
    heartbeat_stale: bool
    retry_status: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskUpdated(Job):
    """A changed task. `changed_fields` lists names only."""

    changed_fields: list[str]


@dataclass(frozen=True, slots=True, kw_only=True)
class DispatchTick(Event):
    """One dispatcher pass. `outcome` is `ok`, `idle` or `skipped_locked`."""

    profile_name: str
    board: str | None = None
    dry_run: bool
    outcome: str
    result: Arguments
