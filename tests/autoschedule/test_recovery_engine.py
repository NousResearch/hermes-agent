"""Failure recovery — the decision that turns a red job into a retry, a
fallback, or a human escalation. The line-coverage baseline put this module at
46%: every guard that stops ENDLESS retrying is pure logic, and it is the exact
guard the live queue depends on when a job keeps failing.
"""

from __future__ import annotations

import time

from autoschedule.models import (
    ExecutionPlan,
    FailureCategory,
    ScheduledJob,
)
from autoschedule.recovery.recovery_engine import (
    RecoveryConfig,
    RecoveryEngine,
    RecoveryStrategy,
)


def _job(*, max_retries: int = 3, retry_count: int = 0) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1",
        project_id="project_1",
        objective="work",
    )
    job = ScheduledJob.create(
        task_id="task_1", project_id="project_1", plan=plan, priority=5.0
    )
    job.max_retries = max_retries
    job.retry_count = retry_count
    return job


def _context(engine, job, error: str):
    return engine.analyze_failure(job, error)


def test_timeout_categorizes_as_transient():
    engine = RecoveryEngine()
    job = _job()

    ctx = _context(engine, job, "Connection timed out after 30s")

    assert ctx.category == FailureCategory.TRANSIENT


def test_rate_limit_categorization_beats_model_keyword():
    """Order matters: a 'model rate limit' is a RATE_LIMIT, not a model failure."""
    engine = RecoveryEngine()

    ctx = _context(engine, _job(), "HTTP 429: model rate limit exceeded")

    assert ctx.category == FailureCategory.RATE_LIMIT


def test_model_and_harness_categorization():
    engine = RecoveryEngine()

    assert (
        _context(engine, _job(), "inference generation failed").category
        == FailureCategory.MODEL_FAILURE
    )
    assert (
        _context(engine, _job(), "docker harness crashed").category
        == FailureCategory.HARNESS_FAILURE
    )


def test_unknown_error_is_categorized_not_crashed():
    engine = RecoveryEngine()

    ctx = _context(engine, _job(), "something entirely opaque happened")

    assert ctx.category is not None


def test_transient_retries_same_with_backoff():
    engine = RecoveryEngine()
    job = _job(retry_count=1)
    ctx = _context(engine, job, "connection reset by peer")

    action = engine.determine_recovery(ctx)

    assert action.strategy == RecoveryStrategy.RETRY_SAME
    assert action.estimated_delay_seconds > 0
    assert action.should_retry is not False


def test_rate_limit_waits_at_least_120_seconds():
    engine = RecoveryEngine()
    ctx = _context(engine, _job(), "429 too many requests")

    action = engine.determine_recovery(ctx)

    assert action.estimated_delay_seconds >= 120


def test_model_failure_falls_back_to_another_model_when_enabled():
    engine = RecoveryEngine()  # enable_fallback_model default True
    ctx = _context(engine, _job(retry_count=1), "model inference crashed")

    action = engine.determine_recovery(ctx)

    assert action.strategy == RecoveryStrategy.RETRY_DIFFERENT_MODEL
    assert action.parameters.get("fallback_model") is True


def test_model_failure_fallback_disabled_retries_same():
    engine = RecoveryEngine(RecoveryConfig(enable_fallback_model=False))
    ctx = _context(engine, _job(retry_count=1), "model inference crashed")

    action = engine.determine_recovery(ctx)

    assert action.strategy == RecoveryStrategy.RETRY_SAME


def test_harness_failure_falls_back_when_enabled_and_early():
    engine = RecoveryEngine()
    ctx = _context(engine, _job(retry_count=1), "executor runtime died")

    action = engine.determine_recovery(ctx)

    assert action.strategy == RecoveryStrategy.RETRY_DIFFERENT_HARNESS


def test_max_retries_exceeded_escalates_and_does_not_retry():
    """Fail closed: no endless retrying past the operator's limit."""
    engine = RecoveryEngine()
    ctx = _context(engine, _job(max_retries=3, retry_count=3), "timeout")

    action = engine.determine_recovery(ctx)

    assert action.strategy == RecoveryStrategy.ESCALATE_HUMAN
    assert action.should_retry is False


def test_circuit_breaker_opens_after_threshold_failures():
    engine = RecoveryEngine(RecoveryConfig(circuit_breaker_threshold=3))

    for _ in range(3):
        _context(engine, _job(), "provider 503 unavailable")

    from autoschedule.models import FailureCategory as FC

    assert engine.is_circuit_open("project_1", FC.PROVIDER_FAILURE) is True


def test_open_circuit_breaker_escalates_human():
    """Same category again while the breaker is open: escalate, never retry."""
    engine = RecoveryEngine(RecoveryConfig(circuit_breaker_threshold=2))
    for _ in range(2):
        _context(engine, _job(), "provider 503 unavailable")
    ctx = _context(engine, _job(retry_count=0), "provider 503 unavailable")

    action = engine.determine_recovery(ctx)

    assert action.strategy == RecoveryStrategy.ESCALATE_HUMAN
    assert action.should_retry is False


def test_breaker_is_per_category_not_global():
    """An open provider breaker must not block a transient retry."""
    engine = RecoveryEngine(RecoveryConfig(circuit_breaker_threshold=2))
    for _ in range(2):
        _context(engine, _job(), "provider 503 unavailable")
    ctx = _context(engine, _job(retry_count=0), "connection reset")

    action = engine.determine_recovery(ctx)

    assert action.strategy == RecoveryStrategy.RETRY_SAME


def test_open_circuit_breaker_closes_after_timeout():
    engine = RecoveryEngine(
        RecoveryConfig(circuit_breaker_threshold=2, circuit_breaker_timeout_seconds=300)
    )
    from autoschedule.models import FailureCategory as FC

    for _ in range(2):
        _context(engine, _job(), "provider 503 unavailable")
    assert engine.is_circuit_open("project_1", FC.PROVIDER_FAILURE) is True

    # Simulate the timeout having passed by rewinding the recorded failure.
    # MEASURED: last_failure is a monotonic READING — an internal interval
    # base read back only by is_circuit_open's elapsed check, never a display
    # stamp — so the rewind rewinds that base. A wall-clock datetime here no
    # longer composes with the elapsed computation.
    key = "project_1:provider_failure"
    engine._circuit_breakers[key]["last_failure"] = time.monotonic() - 301

    assert engine.is_circuit_open("project_1", FC.PROVIDER_FAILURE) is False


def test_other_project_circuit_stays_closed():
    """A breaker is per project+category, never global."""
    engine = RecoveryEngine(RecoveryConfig(circuit_breaker_threshold=2))
    from autoschedule.models import FailureCategory as FC

    for _ in range(2):
        _context(engine, _job(), "provider 503 unavailable")

    assert engine.is_circuit_open("other_project", FC.PROVIDER_FAILURE) is False


def test_backoff_is_exponential_and_capped():
    engine = RecoveryEngine(
        RecoveryConfig(base_backoff_seconds=10, max_backoff_seconds=100)
    )

    first = engine._calculate_backoff(0)
    second = engine._calculate_backoff(1)
    capped = engine._calculate_backoff(20)

    assert 0 < first < second
    assert capped <= 100
