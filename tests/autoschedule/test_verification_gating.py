"""The verification GATE, not its runners — config-gating, blocking semantics,
stop-on-first-blocking-failure and the fail-closed empty plan.

The line-coverage baseline put this module at 18%: the subprocess runners
(unit tests, lint, type-check) are environment-bound and covered elsewhere in
the pipeline, but the ORCHESTRATION was not — an empty or disabled plan used
to read as a pass. Runners are monkeypatched here so the pure logic is the thing
under test, exactly like the tick-runner tests inject the executor.
"""

from __future__ import annotations

from autoschedule.config.schema import VerificationConfig
from autoschedule.models import ExecutionPlan, Project, ScheduledJob
from autoschedule.verification.verification_engine import (
    VerificationEngine,
    VerificationResult,
)


def _project(tmp_path) -> Project:
    return Project.create("p", str(tmp_path))


def _job(*, plan_checks) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1",
        project_id="project_1",
        objective="verify",
        verification_plan=list(plan_checks),
    )
    return ScheduledJob.create(
        task_id="task_1", project_id="project_1", plan=plan, priority=5.0
    )


def _engine(monkeypatch, results_by_type, config=None) -> VerificationEngine:
    """An engine whose runners return canned results — no subprocess anywhere."""
    engine = VerificationEngine(config or VerificationConfig())

    def fake_run(vr_type, job, project):
        return results_by_type.get(
            vr_type, VerificationResult(verification_type=vr_type, success=True)
        )

    monkeypatch.setattr(engine, "_run_verification", fake_run)
    return engine


def test_empty_plan_is_not_a_pass(monkeypatch, tmp_path):
    """Fail closed: a job with no runnable checks did NOT verify."""
    engine = _engine(monkeypatch, {})

    report = engine.verify_job(_job(plan_checks=[]), _project(tmp_path))

    assert report.overall_success is False
    assert report.results == []


def test_disabled_checks_are_skipped_not_faked(monkeypatch, tmp_path):
    from autoschedule.models import VerificationType

    engine = _engine(
        monkeypatch,
        {},
        config=VerificationConfig(require_lint=False, require_tests=False),
    )

    report = engine.verify_job(
        _job(plan_checks=[VerificationType.LINT, VerificationType.UNIT_TESTS]),
        _project(tmp_path),
    )

    # Both checks are disabled by config: nothing ran, and that is NOT a pass.
    assert report.results == []
    assert report.overall_success is False


def test_stops_on_the_first_blocking_failure(monkeypatch, tmp_path):
    from autoschedule.models import VerificationType

    engine = _engine(
        monkeypatch,
        {
            VerificationType.UNIT_TESTS: VerificationResult(
                verification_type=VerificationType.UNIT_TESTS,
                success=False,
                error="red suite",
            ),
        },
    )

    report = engine.verify_job(
        _job(
            plan_checks=[
                VerificationType.UNIT_TESTS,
                VerificationType.LINT,  # must NOT run: the first failure blocks
            ]
        ),
        _project(tmp_path),
    )

    assert not report.overall_success
    assert len(report.results) == 1
    assert report.results[0].error == "red suite"


def test_disabled_optional_check_is_skipped_not_faked_green(monkeypatch, tmp_path):
    """A disabled check neither runs nor votes — it is skipped, not greened."""
    from autoschedule.models import VerificationType

    engine = _engine(
        monkeypatch,
        {
            VerificationType.SECURITY_CHECK: VerificationResult(
                verification_type=VerificationType.SECURITY_CHECK,
                success=False,
            ),
        },
        config=VerificationConfig(require_security_check=False),
    )

    report = engine.verify_job(
        _job(
            plan_checks=[
                VerificationType.SECURITY_CHECK,  # disabled: must NOT run
                VerificationType.UNIT_TESTS,  # required: runs and votes
            ]
        ),
        _project(tmp_path),
    )

    # Only the check the operator requires voted; the disabled one is absent
    # (not a fake pass, not a fake fail).
    assert [r.verification_type for r in report.results] == [
        VerificationType.UNIT_TESTS
    ]
    assert report.overall_success is True


def test_type_check_and_build_block_even_when_optional(monkeypatch, tmp_path):
    from autoschedule.models import VerificationType

    engine = _engine(
        monkeypatch,
        {
            VerificationType.TYPE_CHECK: VerificationResult(
                verification_type=VerificationType.TYPE_CHECK,
                success=False,
            ),
        },
    )

    report = engine.verify_job(
        _job(plan_checks=[VerificationType.LINT, VerificationType.TYPE_CHECK]),
        _project(tmp_path),
    )

    # LINT first (runs), TYPE_CHECK second fails and BLOCKS: run stops there.
    assert not report.overall_success
    assert len(report.results) == 2


def test_all_green_reads_as_verified(monkeypatch, tmp_path):
    from autoschedule.models import VerificationType

    engine = _engine(monkeypatch, {})

    report = engine.verify_job(
        _job(plan_checks=[VerificationType.UNIT_TESTS, VerificationType.LINT]),
        _project(tmp_path),
    )

    assert report.overall_success is True
    assert len(report.results) == 2


def test_string_spellings_from_json_still_gate(monkeypatch, tmp_path):
    """A plan reconstructed from JSON holds strings; the gates must not break."""
    engine = _engine(monkeypatch, {})

    report = engine.verify_job(
        _job(plan_checks=["unit_tests", "lint"]), _project(tmp_path)
    )

    assert report.overall_success is True
    assert len(report.results) == 2


def test_is_blocking_semantics_directly():
    from autoschedule.models import VerificationType

    engine = VerificationEngine()

    # Required checks block; structural ones block even when optional.
    assert engine._is_blocking_verification(VerificationType.UNIT_TESTS)
    assert engine._is_blocking_verification(VerificationType.TYPE_CHECK)
    assert engine._is_blocking_verification(VerificationType.BUILD)
    # Optional, non-structural NEVER blocks.
    assert not engine._is_blocking_verification(VerificationType.SECURITY_CHECK)
