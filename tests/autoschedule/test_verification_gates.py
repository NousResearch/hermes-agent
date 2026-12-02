"""The verification engine's gates — _should_run_verification,
_is_blocking_verification, and verify_job's orchestration. The rest of this
module (the runners and checkers) is covered elsewhere; the baseline put
verification_engine at 47% and these three methods are the part that decides
WHICH checks run, WHEN a failure blocks, and what the report says — i.e. the
whole fail-closed contract the module already promises.
"""

from __future__ import annotations

from pathlib import Path

from autoschedule.config.schema import VerificationConfig
from autoschedule.models import ExecutionPlan, Project, ScheduledJob, verification_key
from autoschedule.models import VerificationType
from autoschedule.verification.verification_engine import (
    VerificationEngine,
    VerificationReport,
    VerificationResult,
)


def _project(root: Path) -> Project:
    return Project.create("P", str(root))


def _job(plan_types=(), **plan_ov) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1",
        project_id="project_1",
        objective="work",
        verification_plan=list(plan_types),
        **plan_ov,
    )
    return ScheduledJob.create(
        task_id="task_1", project_id="project_1", plan=plan, priority=5.0
    )


def _engine(cfg: VerificationConfig | None = None) -> VerificationEngine:
    return VerificationEngine(cfg)


# --- _should_run_verification ------------------------------------------------------


def test_the_required_types_read_the_config():
    engine = _engine(
        VerificationConfig(
            require_tests=False,
            require_build=False,
            require_typecheck=False,
            require_lint=False,
            require_security_check=False,
        )
    )

    for vr in (
        VerificationType.UNIT_TESTS,
        VerificationType.BUILD,
        VerificationType.TYPE_CHECK,
        VerificationType.LINT,
        VerificationType.SECURITY_CHECK,
    ):
        assert engine._should_run_verification(vr) is False


def test_the_required_types_run_when_the_config_enables_them():
    engine = _engine(
        VerificationConfig(
            require_tests=True,
            require_build=True,
            require_typecheck=True,
            require_lint=True,
            require_security_check=True,
        )
    )

    for vr in (
        VerificationType.UNIT_TESTS,
        VerificationType.BUILD,
        VerificationType.TYPE_CHECK,
        VerificationType.LINT,
        VerificationType.SECURITY_CHECK,
    ):
        assert engine._should_run_verification(vr) is True


def test_types_without_a_config_gate_always_run():
    """MEASURED, REPORTED: integration, e2e, static analysis, regression,
    dependency check, acceptance criteria and the git-diff review have NO
    config key, so they run unconditionally — the config cannot turn them off.
    An operator who wants integration tests OFF has no lever."""
    engine = _engine(
        VerificationConfig(
            require_tests=False,
            require_build=False,
            require_typecheck=False,
            require_lint=False,
            require_security_check=False,
        )
    )

    for vr in (
        VerificationType.INTEGRATION_TESTS,
        VerificationType.E2E_TESTS,
        VerificationType.STATIC_ANALYSIS,
        VerificationType.DEPENDENCY_CHECK,
        VerificationType.ACCEPTANCE_CRITERIA,
        VerificationType.GIT_DIFF_REVIEW,
        VerificationType.REGRESSION_CHECK,
    ):
        assert engine._should_run_verification(vr) is True


def test_the_canonical_string_spelling_respects_the_config():
    """The union is the JSON-persistence truth: the enum VALUE is 'unit_tests'
    (snake_case), and that string equals the member, so a plan deserialised back
    to its raw string spelling still reads the config."""
    engine = _engine(VerificationConfig(require_tests=False))

    assert engine._should_run_verification("unit_tests") is False


def test_the_hyphen_spelling_does_NOT_equal_the_member():
    """MEASURED, REPORTED: discovery stores 'unit-tests' with a HYPHEN, but the
    enum value is 'unit_tests' with an UNDERSCORE, so `"unit-tests" ==
    VerificationType.UNIT_TESTS` is FALSE and the gate falls through to its
    unconditional True — the require_* config is bypassed for that spelling.

    In practice a plan cannot carry the hyphen form: ExecutionPlan.__post_init__
    coerces it to the member (verified). So the hole is real but only reachable
    for a caller that bypasses the coercion and compares raw strings itself."""
    engine = _engine(VerificationConfig(require_tests=False))

    assert "unit-tests" != VerificationType.UNIT_TESTS
    assert engine._should_run_verification("unit-tests") is True

    coerced = ExecutionPlan.create(
        task_id="t",
        project_id="p",
        objective="o",
        verification_plan=["unit-tests"],
    ).verification_plan
    assert coerced == [VerificationType.UNIT_TESTS]  # the coercion covers it


def test_an_unknown_spelling_still_runs():
    """An unrecognised verification string falls through to True — it RUNS and
    then hits the not-implemented path rather than being silently skipped."""
    engine = _engine(VerificationConfig(require_tests=False))

    assert engine._should_run_verification("some-future-check") is True


# --- _is_blocking_verification --------------------------------------------------------


def test_a_disabled_required_check_is_not_blocking():
    """If the operator turned the check OFF, its failure cannot block — there
    is no failure to honour, because it never ran."""
    engine = _engine(VerificationConfig(require_tests=False))

    assert engine._is_blocking_verification(VerificationType.UNIT_TESTS) is False


def test_an_enabled_required_check_is_blocking():
    engine = _engine(VerificationConfig(require_tests=True))

    assert engine._is_blocking_verification(VerificationType.UNIT_TESTS) is True


def test_type_check_and_build_block_even_when_optional():
    """MEASURED, REPORTED: structural correctness is blocking REGARDLESS of the
    config — a red typecheck fails the job even with require_typecheck: false.
    That is deliberate, and it is the one place the config's word is not final."""
    engine = _engine(
        VerificationConfig(
            require_typecheck=False,
            require_build=False,
            require_tests=False,
            require_lint=False,
            require_security_check=False,
        )
    )

    assert engine._is_blocking_verification(VerificationType.TYPE_CHECK) is True
    assert engine._is_blocking_verification(VerificationType.BUILD) is True


def test_an_optional_check_never_blocks():
    """require_security_check: false must never block — an optional check that
    blocks is just a required check in disguise."""
    engine = _engine(VerificationConfig(require_security_check=False))

    assert engine._is_blocking_verification(VerificationType.SECURITY_CHECK) is False


def test_every_check_that_runs_is_also_blocking():
    """MEASURED, REPORTED — a structural consequence that inverts the docstring's
    'stop on first failure if configured'. A check is blocking iff it RUNS
    (`_should_run_verification`) or it is TYPE_CHECK/BUILD. The ungated types
    have no config key so `_should_run_verification` returns True for them
    unconditionally — therefore EVERY check that runs is also blocking, and the
    loop breaks on the first failing check that ran. Only the five `require_*`
    types can be non-blocking, and only when disabled — in which case they are
    skipped entirely and never reach the break at all."""
    engine = _engine(
        VerificationConfig(
            require_tests=False,
            require_build=False,
            require_typecheck=False,
            require_lint=False,
            require_security_check=False,
        )
    )

    for vr in (
        VerificationType.INTEGRATION_TESTS,
        VerificationType.E2E_TESTS,
        VerificationType.REGRESSION_CHECK,
        VerificationType.ACCEPTANCE_CRITERIA,
        VerificationType.GIT_DIFF_REVIEW,
    ):
        assert engine._should_run_verification(vr) is True
        assert engine._is_blocking_verification(vr) is True


def test_only_a_disabled_check_is_non_blocking():
    """The one way to be non-blocking is to be disabled — which also means the
    check never runs, so `verify_job` cannot encounter a non-blocking failure."""
    engine = _engine(VerificationConfig(require_tests=False))

    assert engine._is_blocking_verification(VerificationType.UNIT_TESTS) is False
    assert engine._should_run_verification(VerificationType.UNIT_TESTS) is False


# --- verify_job: the orchestration ---------------------------------------------------------


def test_verify_job_runs_only_the_checks_the_plan_names(monkeypatch):
    engine = _engine(VerificationConfig(require_tests=True, require_build=True))
    ran = []

    def fake(self, vr_type, job, project):
        ran.append(verification_key(vr_type))
        return VerificationResult(verification_type=vr_type, success=True)

    monkeypatch.setattr(VerificationEngine, "_run_verification", fake)

    report = engine.verify_job(
        _job([VerificationType.UNIT_TESTS]), _project(Path("/tmp"))
    )

    assert ran == ["unit_tests"]
    assert report.overall_success is True
    assert len(report.results) == 1


def test_a_disabled_check_is_skipped_by_verify_job(monkeypatch):
    """MEASURED, REPORTED: `_should_run_verification` returning False means the
    check is SKIPPED — not run and not failed. Combined with the empty-plan
    rule, a plan of two checks with both disabled yields NO results, and the
    job is reported as FAILED (unverified), which is the fail-closed reading."""
    engine = _engine(VerificationConfig(require_tests=False, require_build=False))
    ran = []
    monkeypatch.setattr(
        VerificationEngine,
        "_run_verification",
        lambda self, vr, job, project: (
            ran.append(verification_key(vr))
            or VerificationResult(verification_type=vr, success=True)
        ),
    )

    report = engine.verify_job(
        _job([VerificationType.UNIT_TESTS, VerificationType.BUILD]),
        _project(Path("/tmp")),
    )

    assert ran == []
    assert report.results == []
    assert report.overall_success is False


def test_an_empty_plan_is_failed_not_vacuously_passed():
    """The module's own fail-closed rule, held: `all([])` used to return True,
    so a job with no configured verification completed "verified" without a
    single check."""
    engine = _engine()

    report = engine.verify_job(_job([]), _project(Path("/tmp")))

    assert report.results == []
    assert report.overall_success is False


def test_a_blocking_failure_stops_the_remaining_checks(monkeypatch):
    """The first blocking failure BREAKS the loop, so later checks (even
    enabled, even passing) never run."""
    engine = _engine(
        VerificationConfig(require_tests=True, require_build=True, require_lint=True)
    )
    ran = []

    def fake(self, vr_type, job, project):
        ran.append(verification_key(vr_type))
        if vr_type == VerificationType.UNIT_TESTS:
            return VerificationResult(
                verification_type=vr_type, success=False, error="red"
            )
        return VerificationResult(verification_type=vr_type, success=True)

    monkeypatch.setattr(VerificationEngine, "_run_verification", fake)

    report = engine.verify_job(
        _job(
            [VerificationType.UNIT_TESTS, VerificationType.BUILD, VerificationType.LINT]
        ),
        _project(Path("/tmp")),
    )

    assert ran == ["unit_tests"]  # stopped at the first blocking failure
    assert report.overall_success is False
    assert len(report.results) == 1


def test_a_disabled_check_is_skipped_and_the_rest_still_run(monkeypatch):
    """MEASURED, REPORTED: a disabled check is SKIPPED entirely — it neither runs
    nor blocks — so the loop continues past it. Combined with the fact that
    every check that DOES run is blocking, the only thing that can spare a later
    check is being disabled, not being non-blocking."""
    engine = _engine(VerificationConfig(require_tests=True, require_lint=False))
    ran = []

    def fake(self, vr_type, job, project):
        ran.append(verification_key(vr_type))
        return VerificationResult(verification_type=vr_type, success=True)

    monkeypatch.setattr(VerificationEngine, "_run_verification", fake)

    report = engine.verify_job(
        _job([VerificationType.LINT, VerificationType.UNIT_TESTS]),
        _project(Path("/tmp")),
    )

    assert ran == ["unit_tests"]  # lint was skipped, unit tests still ran
    assert report.overall_success is True


def test_all_checks_passing_is_a_pass(monkeypatch):
    engine = _engine(
        VerificationConfig(
            require_tests=True, require_build=True, require_typecheck=True
        )
    )
    monkeypatch.setattr(
        VerificationEngine,
        "_run_verification",
        lambda self, vr, job, project: VerificationResult(
            verification_type=vr, success=True
        ),
    )

    report = engine.verify_job(
        _job(
            [
                VerificationType.UNIT_TESTS,
                VerificationType.BUILD,
                VerificationType.TYPE_CHECK,
            ]
        ),
        _project(Path("/tmp")),
    )

    assert report.overall_success is True
    assert len(report.results) == 3


def test_the_report_carries_the_job_identity_and_timing(monkeypatch):
    engine = _engine(VerificationConfig(require_tests=True))
    monkeypatch.setattr(
        VerificationEngine,
        "_run_verification",
        lambda self, vr, job, project: VerificationResult(
            verification_type=vr, success=True, duration_seconds=0.0
        ),
    )
    job = _job([VerificationType.UNIT_TESTS])

    report = engine.verify_job(job, _project(Path("/tmp")))

    assert isinstance(report, VerificationReport)
    assert report.job_id == job.job_id
    assert report.task_id == job.task_id
    assert report.project_id == job.project_id
    assert report.completed_at >= report.started_at
    assert report.total_duration_seconds >= 0.0


def test_a_checker_that_raises_becomes_a_failed_result(tmp_path, monkeypatch):
    """The exception guard lives INSIDE _run_verification, so patching that
    method would bypass it — this patches a real checker one level down and lets
    the real guard convert the exception into a failed result. A crashing
    checker must fail the job, never silently pass it."""
    engine = _engine(VerificationConfig(require_tests=True))
    (tmp_path / "pyproject.toml").write_text("[project]\nname='p'\n")

    def boom(self, root, test_type="unit"):
        raise RuntimeError("checker exploded")

    monkeypatch.setattr(VerificationEngine, "_run_python_tests", boom)

    report = engine.verify_job(_job([VerificationType.UNIT_TESTS]), _project(tmp_path))

    assert len(report.results) == 1
    assert report.results[0].success is False
    assert "checker exploded" in report.results[0].error
    assert report.overall_success is False
