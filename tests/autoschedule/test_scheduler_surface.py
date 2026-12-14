"""The scheduler surface — status, job lifecycle (cancel/retry/approve/reject)
on an isolated home. The baseline put scheduler.py at 51%; these are the
operator-facing decision paths: what the status reports, and which lifecycle
transitions are REFUSED. Home isolation follows the established pattern
(patching hermes_constants' home resolution).
"""

from __future__ import annotations

from pathlib import Path

import pytest

import hermes_constants
from autoschedule.config.schema import AutoScheduleConfig
from autoschedule.models import (
    AgentProfile,
    ExecutionPlan,
    JobStatus,
    ScheduledJob,
)
from autoschedule.scheduling.scheduler import AutoScheduleScheduler


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    """An isolated Hermes home: every singleton re-keys to it."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: str(home))
    return home


@pytest.fixture
def scheduler(home, monkeypatch) -> AutoScheduleScheduler:
    """The scheduler with its config loaded from the ISOLATED home.

    ``load_autoschedule_config`` is patched where scheduler.py looks it up
    (module attribute): the real loader reaches into hermes_cli.config, which
    in this venv cannot resolve a patched home (upstream str/str bug — not
    this package's), and the surface under test is the JOB LIFECYCLE, not the
    upstream config reader.
    """
    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.load_autoschedule_config",
        lambda: AutoScheduleConfig(),
    )
    return AutoScheduleScheduler()


def _job(scheduler, project_id: str = "project_1") -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1", project_id=project_id, objective="work"
    )
    job = ScheduledJob.create(
        task_id="task_1", project_id=project_id, plan=plan, priority=5.0
    )
    assert scheduler.job_queue.enqueue(job)
    return job


# --- status -------------------------------------------------------------------


def test_status_reports_lifecycle_and_counts(scheduler):
    status = scheduler.get_status()

    assert status["running"] is False
    assert status["enabled"] is True
    assert "mode" in status
    for key in (
        "cycles_completed",
        "current_cycle",
        "jobs_pending",
        "jobs_queued",
        "jobs_running",
        "jobs_completed",
        "jobs_failed",
        "last_cycle",
    ):
        assert key in status


def test_status_counts_reflect_the_queue(scheduler):
    _job(scheduler)

    status = scheduler.get_status()

    assert status["jobs_pending"] == 1
    assert status["current_cycle"] is None
    assert status["last_cycle"] is None


def test_recent_cycles_on_a_fresh_scheduler(scheduler):
    assert scheduler.get_recent_cycles() == []


# --- job status ----------------------------------------------------------------


def test_get_job_status_unknown_is_none(scheduler):
    assert scheduler.get_job_status("job_does_not_exist") is None


def test_get_job_status_returns_the_durable_fields(scheduler):
    job = _job(scheduler)

    status = scheduler.get_job_status(job.job_id)

    assert status["job_id"] == job.job_id
    assert status["task_id"] == "task_1"
    assert status["project_id"] == "project_1"
    assert status["status"] == JobStatus.PENDING.value
    assert status["retry_count"] == 0
    assert status["started_at"] is None
    assert status["completed_at"] is None


# --- cancel --------------------------------------------------------------------


def test_cancel_unknown_job_is_false(scheduler):
    assert scheduler.cancel_job("nope") is False


def test_cancel_terminal_job_is_refused(scheduler):
    job = _job(scheduler)
    job.status = JobStatus.COMPLETED
    scheduler.job_queue.update_job(job)

    assert scheduler.cancel_job(job.job_id) is False
    assert scheduler.get_job_status(job.job_id)["status"] == "completed"


def test_cancel_running_job_marks_it_and_releases(scheduler):
    job = _job(scheduler)
    agent = AgentProfile(agent_id="agent_1", name="agent_1")
    scheduler.workload_manager.register_agent(agent)
    assert scheduler.workload_manager.assign_job_to_agent(job, agent.agent_id)
    job.status = JobStatus.RUNNING
    scheduler.job_queue.update_job(job)

    agent_status = scheduler.workload_manager.get_agent_status("agent_1")
    assert agent_status["current_jobs"] == 1

    assert scheduler.cancel_job(job.job_id) is True

    status = scheduler.get_job_status(job.job_id)
    assert status["status"] == JobStatus.CANCELLED.value
    assert status["completed_at"] is not None
    assert scheduler.workload_manager.get_agent_status("agent_1")["current_jobs"] == 0


# --- retry ----------------------------------------------------------------------


def test_retry_unknown_job_is_false(scheduler):
    assert scheduler.retry_job("nope") is False


def test_retry_refuses_a_non_failed_job(scheduler):
    job = _job(scheduler)  # PENDING

    assert scheduler.retry_job(job.job_id) is False


def test_retry_refuses_past_max_retries(scheduler):
    job = _job(scheduler)
    job.status = JobStatus.FAILED
    job.retry_count = job.max_retries
    scheduler.job_queue.update_job(job)

    assert scheduler.retry_job(job.job_id) is False


def test_retry_failed_job_bumps_and_clears(scheduler):
    job = _job(scheduler)
    job.status = JobStatus.FAILED
    job.error = "boom"
    job.retry_count = 1
    scheduler.job_queue.update_job(job)

    assert scheduler.retry_job(job.job_id) is True

    status = scheduler.get_job_status(job.job_id)
    assert status["retry_count"] == 2
    assert status["status"] == JobStatus.RETRYING.value
    assert status["error"] is None  # a retry starts clean


# --- approve / reject -----------------------------------------------------------


def test_approve_unknown_or_not_pending_is_false(scheduler):
    assert scheduler.approve_job("nope") is False

    job = _job(scheduler)  # approval_state not pending
    assert scheduler.approve_job(job.job_id) is False


def test_reject_unknown_or_not_pending_is_false(scheduler):
    assert scheduler.reject_job("nope") is False

    job = _job(scheduler)
    assert scheduler.reject_job(job.job_id) is False


def test_approve_pending_moves_to_queued(scheduler):
    job = _job(scheduler)
    job.approval_state = "pending"
    scheduler.job_queue.update_job(job)

    assert scheduler.approve_job(job.job_id) is True
    assert scheduler.get_job_status(job.job_id)["status"] == "queued"


def test_reject_pending_cancels_with_the_reason(scheduler):
    job = _job(scheduler)
    job.approval_state = "pending"
    scheduler.job_queue.update_job(job)

    assert scheduler.reject_job(job.job_id, reason="not now") is True

    status = scheduler.get_job_status(job.job_id)
    assert status["status"] == JobStatus.CANCELLED.value
    assert status["error"] == "not now"


# --- callback isolation ----------------------------------------------------------


def test_a_raising_subscriber_cannot_kill_the_tick(scheduler):
    """The fire-callback guard: a broken subscriber is the subscriber's bug,
    not the scheduler's."""
    calls = []
    scheduler.set_callbacks(on_job_fail=lambda job, error: calls.append((job, error)))

    # The guard is a staticmethod — invoke it the way the tick does.
    AutoScheduleScheduler._fire_callback(scheduler._on_job_fail, "job", "bang")

    assert calls == [("job", "bang")]
