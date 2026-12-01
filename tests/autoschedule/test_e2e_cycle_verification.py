"""E2E: a real planning cycle through the durable queue into real verification.

The last unproven link of CRON_INTEGRATION.md phase 1: a fixture project on
disk → cycle → queued job → the verification engine actually running pytest on
the fixture (green and red) → the recovery engine's decision on a failure.
Fixtures are real trees under tmp_path; no mocks in the pipeline under test.
"""

from __future__ import annotations

import pytest

from autoschedule.models import JobStatus, VerificationType
from autoschedule.run_cycle import run_once


def _fixture_project(tmp_path, *, passing: bool) -> object:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "e2e"\ndependencies = ["pytest"]\n', encoding="utf-8"
    )
    (root / "TODO.md").write_text("- [ ] Ship the thing\n", encoding="utf-8")
    tests_dir = root / "tests"
    tests_dir.mkdir()
    body = (
        "def test_ok():\n    assert True\n"
        if passing
        else "def test_bad():\n    assert False, 'red suite'\n"
    )
    (tests_dir / "test_fixture.py").write_text(body, encoding="utf-8")
    return root


def _patch_config(monkeypatch, root) -> None:
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {
            "autoschedule": {
                "enabled": True,
                "mode": "planning_only",
                "projects": [{"path": str(root), "enabled": True, "priority": 5}],
            }
        },
    )


def _first_queued_job():
    from autoschedule.scheduling.job_queue import get_job_queue

    queue = get_job_queue()
    jobs = queue.get_jobs_by_status(JobStatus.DISCOVERED) + queue.get_jobs_by_status(
        JobStatus.BLOCKED
    )
    assert jobs, "the cycle queued no job"
    return jobs[0]


def _fixture_project_object(root):
    from autoschedule.discovery.project_discovery import ProjectDiscoveryEngine

    projects = ProjectDiscoveryEngine().discover_projects()
    assert projects, "fixture project not discovered"
    return projects[0]


@pytest.mark.parametrize("passing", [True, False])
def test_cycle_to_real_verification(monkeypatch, tmp_path, passing):
    """cycle → queue → verification runs pytest on the fixture tree.

    A red suite must FAIL verification (the iter-2 blocking fix, end to end);
    a green one passes with the unit-test result named.
    """
    root = _fixture_project(tmp_path, passing=passing)
    _patch_config(monkeypatch, root)

    cycle = run_once(dry_run=False)
    assert cycle.jobs_scheduled >= 1

    job = _first_queued_job()
    # Drive the engine's real check: discovery tasks may carry no explicit
    # verification requirements, so pin UNIT_TESTS on the plan under test.
    job.plan.verification_plan = [VerificationType.UNIT_TESTS]

    from autoschedule.verification.verification_engine import VerificationEngine

    report = VerificationEngine().verify_job(job, _fixture_project_object(root))

    assert report.overall_success is passing
    unit_results = [
        r for r in report.results if r.verification_type == VerificationType.UNIT_TESTS
    ]
    assert len(unit_results) == 1
    assert unit_results[0].success is passing
    if not passing:
        assert "test_bad" in (unit_results[0].output + unit_results[0].error)


def test_verification_with_an_empty_plan_fails_closed():
    """A job with no checks must not pass vacuously (all([]) is True)."""
    from autoschedule.models import ExecutionPlan, ScheduledJob
    from autoschedule.verification.verification_engine import VerificationEngine

    plan = ExecutionPlan.create(task_id="t", project_id="p", objective="no checks")
    job = ScheduledJob.create(task_id="t", project_id="p", plan=plan, priority=50)
    assert job.plan.verification_plan == []

    from autoschedule.models import Project

    report = VerificationEngine().verify_job(job, Project.create("P", "/tmp"))
    assert report.overall_success is False


def test_recovery_decisions_after_a_verified_failure(monkeypatch, tmp_path):
    """The recovery leg: categorize, decide, keep the circuit closed."""
    root = _fixture_project(tmp_path, passing=False)
    _patch_config(monkeypatch, root)

    run_once(dry_run=False)
    job = _first_queued_job()

    from autoschedule.models import FailureCategory, VerificationType
    from autoschedule.recovery.recovery_engine import RecoveryEngine

    engine = RecoveryEngine()

    transient = engine.analyze_failure(job, "Connection timeout while calling the API")
    assert transient.category == FailureCategory.TRANSIENT
    action = engine.determine_recovery(transient)
    assert action.should_retry is True

    permanent = engine.analyze_failure(job, "permission denied writing the repo")
    assert permanent.category != FailureCategory.TRANSIENT
    assert engine.determine_recovery(permanent).should_retry is False

    # One failure does not open the breaker for the project.
    assert engine.is_circuit_open(job.project_id, FailureCategory.TRANSIENT) is False
