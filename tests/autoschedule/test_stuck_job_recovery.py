"""The scheduler's stuck-job detection now RECOVERS instead of only logging.

Before, a RUNNING job past 2x its estimate was written to the log and left
running forever — holding capacity until a manual operator action. The tick
routes it through the recovery engine (analyze → decide → execute) and
persists; a recovery that itself explodes cannot break the tick.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from autoschedule.models import ExecutionPlan, JobStatus, ScheduledJob
from autoschedule.scheduling.job_queue import JobQueue, JobQueueConfig
from autoschedule.scheduling.scheduler import AutoScheduleScheduler


def _running_job(
    queue: JobQueue, *, minutes_elapsed: int, estimate: int
) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_stuck",
        project_id="project_stuck",
        objective="hang forever",
    )
    job = ScheduledJob.create(
        task_id="task_stuck",
        project_id="project_stuck",
        plan=plan,
        priority=5.0,
        status=JobStatus.RUNNING,
        agent_id="agent_1",
        estimated_duration_minutes=estimate,
        started_at=datetime.now() - timedelta(minutes=minutes_elapsed),
    )
    queue.enqueue(job)
    return job


@pytest.fixture
def queue(tmp_path):
    return JobQueue(JobQueueConfig(db_path=str(tmp_path / "stuck.db")))


def _scheduler_with(queue) -> AutoScheduleScheduler:
    scheduler = AutoScheduleScheduler()
    scheduler.job_queue = queue  # inject the isolated queue
    return scheduler


def test_stuck_job_is_recovered_and_persisted(queue):
    job = _running_job(queue, minutes_elapsed=120, estimate=10)

    scheduler = _scheduler_with(queue)
    scheduler._tick()

    reloaded = queue.get_job(job.job_id)
    assert reloaded is not None
    # No longer RUNNING: the recovery engine moved it and the move is durable.
    assert reloaded.status != JobStatus.RUNNING
    assert reloaded.status in (
        JobStatus.RETRYING,
        JobStatus.FAILED,
    )
    assert "stuck" in (reloaded.error or "")


def test_healthy_running_job_is_left_alone(queue):
    job = _running_job(queue, minutes_elapsed=2, estimate=60)  # 2 << 2*60

    scheduler = _scheduler_with(queue)
    scheduler._tick()

    reloaded = queue.get_job(job.job_id)
    assert reloaded is not None
    assert reloaded.status == JobStatus.RUNNING


def test_recovery_explosion_does_not_break_the_tick(queue, monkeypatch):
    job = _running_job(queue, minutes_elapsed=120, estimate=10)

    class ExplodingRecoveryEngine:
        def __init__(self):
            pass

        def analyze_failure(self, job, error):
            raise RuntimeError("recovery engine exploded")

    # Patch where the scheduler looks the engine up, not the defining module.
    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.RecoveryEngine", ExplodingRecoveryEngine
    )

    scheduler = _scheduler_with(queue)
    scheduler._tick()  # must not raise

    # Untouched, but the tick survived to keep processing the rest.
    reloaded = queue.get_job(job.job_id)
    assert reloaded is not None
    assert reloaded.status == JobStatus.RUNNING


def test_recovered_failed_job_fires_on_job_fail(queue, monkeypatch):
    job = _running_job(queue, minutes_elapsed=120, estimate=10)

    class FakeAction:
        strategy = type("S", (), {"value": "retry"})()
        description = "fake"

    class RecoveryFake:
        def analyze_failure(self, job, error):
            self.job = job  # the scheduler's job object, not the test's
            return object()

        def determine_recovery(self, context):
            return FakeAction()

        def execute_recovery(self, context, action):
            self.job.status = JobStatus.FAILED

    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.RecoveryEngine", RecoveryFake
    )

    failed = []
    scheduler = _scheduler_with(queue)
    scheduler.set_callbacks(on_job_fail=lambda j, err: failed.append((j, err)))
    scheduler._tick()

    assert [j.job_id for j, _err in failed] == [job.job_id]
    assert queue.get_job(job.job_id).status == JobStatus.FAILED
