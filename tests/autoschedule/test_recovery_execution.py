"""The write path of recovery — execute_recovery changes job state, so it is
the one place a wrong verdict becomes durable. Iteration 33 covered the
decision (determine_recovery); this covers the WRITE: what a refusal leaves
behind, what a retry records, and which fields each strategy rewrites.
"""

from __future__ import annotations

from autoschedule.models import ExecutionPlan, JobStatus, ScheduledJob
from autoschedule.recovery.recovery_engine import (
    RecoveryAction,
    RecoveryEngine,
    RecoveryStrategy,
)


def _job() -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1",
        project_id="project_1",
        objective="work",
    )
    plan.required_skills = ["coding"]
    return ScheduledJob.create(
        task_id="task_1", project_id="project_1", plan=plan, priority=5.0
    )


def _action(strategy: RecoveryStrategy, **kwargs) -> RecoveryAction:
    kwargs.setdefault("description", f"recover via {strategy.value}")
    kwargs.setdefault("should_retry", True)
    return RecoveryAction(strategy=strategy, **kwargs)


def test_refusal_marks_failed_with_the_error_kept():
    """A human escalation is durable: the operator must see WHY in job.error."""
    engine = RecoveryEngine()
    job = _job()

    ok = engine.execute_recovery(
        engine.analyze_failure(job, "timeout"),
        _action(RecoveryStrategy.ESCALATE_HUMAN, should_retry=False),
    )

    assert ok is False
    assert job.status == JobStatus.FAILED
    assert job.error  # the refusal reason survives as the durable error
    assert job.retry_count == 0  # no attempt was burned by a refusal


def test_retry_sets_status_and_bumps_the_counter_once():
    """Retry accounting has one owner — this increment is that owner."""
    engine = RecoveryEngine()
    job = _job()

    ok = engine.execute_recovery(
        engine.analyze_failure(job, "timeout"), _action(RecoveryStrategy.RETRY_SAME)
    )

    assert ok is True
    assert job.status == JobStatus.RETRYING
    assert job.retry_count == 1


def test_different_model_rewrites_the_model():
    engine = RecoveryEngine()
    job = _job()

    engine.execute_recovery(
        engine.analyze_failure(job, "model failure"),
        _action(RecoveryStrategy.RETRY_DIFFERENT_MODEL),
    )

    assert job.model_id == "fallback"


def test_different_harness_rewrites_the_harness():
    engine = RecoveryEngine()
    job = _job()

    engine.execute_recovery(
        engine.analyze_failure(job, "harness crash"),
        _action(RecoveryStrategy.RETRY_DIFFERENT_HARNESS),
    )

    assert job.harness_id == "fallback"


def test_reassign_agent_clears_the_assignment():
    engine = RecoveryEngine()
    job = _job()
    job.agent_id = "agent_1"

    engine.execute_recovery(
        engine.analyze_failure(job, "agent crashed"),
        _action(RecoveryStrategy.REASSIGN_AGENT),
    )

    assert job.agent_id is None


def test_add_debug_skill_appends_once():
    engine = RecoveryEngine()
    job = _job()

    engine.execute_recovery(
        engine.analyze_failure(job, "agent crashed"),
        _action(RecoveryStrategy.ADD_DEBUG_SKILL),
    )
    engine.execute_recovery(
        engine.analyze_failure(job, "agent crashed"),
        _action(RecoveryStrategy.ADD_DEBUG_SKILL),
    )

    assert job.plan.required_skills.count("debugging") == 1


def test_recovery_stats_count_failures_by_category():
    engine = RecoveryEngine()
    job = _job()
    engine.analyze_failure(job, "timeout")
    engine.analyze_failure(job, "timeout")
    engine.analyze_failure(job, "model inference crash")

    stats = engine.get_recovery_stats()

    assert stats["total_failures"] == 3
    assert stats["jobs_with_failures"] == 1
    assert stats["by_category"]["transient"] == 2
    assert stats["by_category"]["model_failure"] == 1


def test_reset_circuit_breaker_reports_existence():
    engine = RecoveryEngine()
    from autoschedule.models import FailureCategory

    engine.analyze_failure(_job(), "provider 503")

    assert (
        engine.reset_circuit_breaker("project_1", FailureCategory.PROVIDER_FAILURE)
        is True
    )
    assert engine.reset_circuit_breaker("project_1", FailureCategory.TRANSIENT) is False
    assert (
        engine.is_circuit_open("project_1", FailureCategory.PROVIDER_FAILURE) is False
    )


def test_failure_history_roundtrips():
    engine = RecoveryEngine()
    job = _job()
    engine.analyze_failure(job, "timeout")

    history = engine.get_failure_history(job.job_id)

    assert len(history) == 1
    assert "timeout" in history[0].error
