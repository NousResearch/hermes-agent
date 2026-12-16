"""One scheduler tick: pick the next runnable job, execute it behind capacity
and gates, verify what completed, and hand failures to the recovery engine.

This is the pipeline link the design doc's phase 2 ends with — deliberately
ONE job per tick with every existing guard in the loop:

  queue.get_next_job (PENDING/QUEUED/RETRYING, priority order)
    → workload capacity check (no capacity: the job stays put)
    → run_job (gated execution; refused/success/failure, persisted)
    → completed: VerificationEngine.verify_job (real checks on the project)
    → failed: analyze_failure + determine_recovery + execute_recovery,
      persisted (RETRYING re-enters the queue for the next tick)

The scheduler's own loop may call run_tick() per tick; this module holds the
logic so it is testable without the scheduler's threads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from autoschedule.config.schema import ExecutionConfig
from autoschedule.execution.job_executor import run_job
from autoschedule.models import JobStatus, Project, ScheduledJob
from autoschedule.recovery.recovery_engine import RecoveryEngine
from autoschedule.verification.verification_engine import VerificationEngine


@dataclass
class TickOutcome:
    """What one tick did (or why it did nothing)."""

    ran: bool = False
    reason: Optional[str] = None
    job_id: Optional[str] = None
    status: Optional[str] = None  # the job's status after the tick
    verified: Optional[bool] = None  # verification result, when run
    recovery: Optional[str] = None  # recovery strategy applied, when failed
    details: dict[str, Any] = field(default_factory=dict)


def run_tick(
    config: Optional[ExecutionConfig] = None,
    *,
    queue: Optional[Any] = None,
    workload: Optional[Any] = None,
    project_lookup: Optional[Callable[[ScheduledJob], Optional[Project]]] = None,
    verification_engine: Optional[VerificationEngine] = None,
    recovery_engine: Optional[RecoveryEngine] = None,
) -> TickOutcome:
    """Execute at most one job for this tick. Never raises on job failure."""
    if queue is None:
        from autoschedule.scheduling.job_queue import get_job_queue

        queue = get_job_queue()
    if workload is None:
        from autoschedule.intelligence.workload_manager import get_workload_manager

        workload = get_workload_manager()
    config = config or ExecutionConfig()

    job = queue.get_next_job()
    if job is None:
        return TickOutcome(ran=False, reason="no runnable jobs")

    # Capacity first: a full profile leaves the job queued, untouched.
    can_schedule, why = workload.can_schedule_job(job)
    if not can_schedule:
        return TickOutcome(ran=False, reason=f"capacity: {why}", job_id=job.job_id)

    project: Optional[Project] = None
    if project_lookup is not None:
        project = project_lookup(job)
    if project is None:
        return TickOutcome(
            ran=False,
            reason="project for job not resolvable",
            job_id=job.job_id,
        )

    outcome = TickOutcome(ran=True, job_id=job.job_id)
    try:
        execution = run_job(job, project, config, queue)
    except (OSError, ValueError, RuntimeError) as exc:  # a broken plan/engine: record, do not crash the tick
        job.status = JobStatus.FAILED
        job.error = f"execution engine error: {exc}"
        queue.update_job(job)
        outcome.status = job.status.value
        outcome.details["engine_error"] = str(exc)
        return outcome

    outcome.status = job.status.value

    if execution.refused:
        # Gates closed (or nothing executable): the job is BLOCKED, nothing ran.
        outcome.details["refusal_reason"] = execution.refusal_reason
        return outcome

    if job.status == JobStatus.COMPLETED:
        engine = verification_engine or VerificationEngine()
        try:
            report = engine.verify_job(job, project)
            outcome.verified = report.overall_success
            job.verification_state = job.verification_state or {}
            job.verification_state["overall_success"] = report.overall_success
            queue.update_job(job)
        except (OSError, ValueError, RuntimeError) as exc:
            outcome.details["verification_error"] = str(exc)
        return outcome

    if job.status == JobStatus.FAILED:
        engine = recovery_engine or RecoveryEngine()
        try:
            context = engine.analyze_failure(job, job.error or "execution failed")
            action = engine.determine_recovery(context)
            engine.execute_recovery(context, action)
            queue.update_job(job)
            outcome.recovery = action.strategy.value
            outcome.details["recovery_description"] = action.description
        except (OSError, ValueError, RuntimeError) as exc:
            outcome.details["recovery_error"] = str(exc)
        return outcome

    return outcome
