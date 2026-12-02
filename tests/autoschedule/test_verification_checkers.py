"""The remaining verification checkers — type check (mypy/cargo paths), lint,
dependency check, static analysis, the git-diff review, and the acceptance-
criteria count. Runner injected, so the DISPATCH and the result SHAPE are
under test. The baseline put verification_engine at 38%; iteration 41 covered
the unit-test runners, this covers the rest.
"""

from __future__ import annotations

import sys
from pathlib import Path

from autoschedule.models import ExecutionPlan, Project, ScheduledJob
from autoschedule.models import VerificationType
from autoschedule.verification.verification_engine import (
    VerificationEngine,
    VerificationResult,
)


class _Result:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _dispatch(rules: dict[tuple, _Result]):
    def run(cmd, **kwargs):
        for prefix, result in rules.items():
            if tuple(cmd[: len(prefix)]) == tuple(prefix):
                return result
        return _Result(0)

    return run


def _inject(monkeypatch, rules):
    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run",
        _dispatch(rules),
    )


def _project(root: Path) -> Project:
    return Project.create("P", str(root))


def _python_project(root: Path) -> None:
    (root / "pyproject.toml").write_text("[project]\nname='p'\n")


def _npm_project(root: Path) -> None:
    (root / "package.json").write_text('{"scripts": {}}')


def _job_with_criteria(criteria: list[str]) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1",
        project_id="project_1",
        objective="work",
        acceptance_criteria=list(criteria),
    )
    return ScheduledJob.create(
        task_id="task_1", project_id="project_1", plan=plan, priority=5.0
    )


# --- type check -----------------------------------------------------------------


def test_type_check_python_uses_mypy(tmp_path, monkeypatch):
    _python_project(tmp_path)
    _inject(
        monkeypatch, {("python", "-m", "mypy"): _Result(1, "2 errors", "traceback")}
    )

    result = VerificationEngine()._run_type_check(_project(tmp_path))

    assert result.verification_type is VerificationType.TYPE_CHECK
    assert result.success is False
    assert result.output == "2 errors"
    assert result.error == "traceback"


def test_type_check_rust_uses_cargo_check(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\nname='p'\n")
    _inject(monkeypatch, {("cargo", "check"): _Result(1, "error[E0308]")})

    result = VerificationEngine()._run_type_check(_project(tmp_path))

    assert result.success is False
    assert "E0308" in result.output


def test_type_check_nothing_configured_reads_green():
    """MEASURED, REPORTED: 'No type checker configured' reports success=True —
    absence of a checker reads green, the same family as 'no test framework
    detected'. Documented, not silently changed."""
    engine = VerificationEngine()
    result = engine._run_type_check(_project(Path("/definitely/not/here")))

    assert result.success is True
    assert "No type checker configured" in result.output


# --- lint ----------------------------------------------------------------------


def test_lint_python_uses_ruff_and_reports_red(tmp_path, monkeypatch):
    _python_project(tmp_path)
    _inject(monkeypatch, {("python", "-m", "ruff"): _Result(1, "unused import")})

    result = VerificationEngine()._run_lint(_project(tmp_path))

    assert result.success is False
    assert "unused import" in result.output


def test_lint_green_is_success(tmp_path, monkeypatch):
    _python_project(tmp_path)
    _inject(monkeypatch, {("python", "-m", "ruff"): _Result(0, "All checks passed!")})

    result = VerificationEngine()._run_lint(_project(tmp_path))

    assert result.success is True


# --- dependency check ------------------------------------------------------------


def test_dependency_check_flags_outdated_dependencies(tmp_path, monkeypatch):
    _npm_project(tmp_path)
    _inject(monkeypatch, {("npm", "outdated"): _Result(1, "lodash  4.17.20")})

    result = VerificationEngine()._run_dependency_check(_project(tmp_path))

    assert result.success is False
    assert result.error == "Outdated dependencies found"


def test_dependency_check_quiet_stdout_is_not_a_failure(tmp_path, monkeypatch):
    """npm outdated with a non-zero exit but EMPTY stdout: nothing to report,
    so it stays green — the stdout guard is real."""
    _npm_project(tmp_path)
    _inject(monkeypatch, {("npm", "outdated"): _Result(1, "  ")})

    result = VerificationEngine()._run_dependency_check(_project(tmp_path))

    assert result.success is True
    assert "up to date" in result.output


# --- static analysis ---------------------------------------------------------------


def test_static_analysis_is_not_configured_and_says_so():
    engine = VerificationEngine()

    result = engine._run_static_analysis(_project(Path("/definitely/not/here")))

    # It names its own absence instead of pretending to have run something.
    assert result.success is True
    assert "not configured" in result.output


# --- git diff review ----------------------------------------------------------------


def test_git_diff_review_returns_the_stat_output(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").parent.mkdir(parents=True, exist_ok=True)
    _inject(monkeypatch, {("git", "diff"): _Result(0, " a.py | 2 +-\n")})

    result = VerificationEngine()._review_git_diff(
        _job_with_criteria([]), _project(tmp_path)
    )

    assert result.verification_type is VerificationType.GIT_DIFF_REVIEW
    assert result.success is True
    assert result.details["files_changed"] == "a.py | 2 +-"


# --- acceptance criteria ------------------------------------------------------------


def test_no_acceptance_criteria_is_a_pass_with_the_reason():
    engine = VerificationEngine()

    result = engine._check_acceptance_criteria(
        _job_with_criteria([]), _project(Path("/tmp"))
    )

    assert result.success is True
    assert "No acceptance criteria defined" in result.output


def test_acceptance_criteria_count_reports_every_criterion_met():
    engine = VerificationEngine()
    job = _job_with_criteria(["All tests pass", "Build succeeds"])

    result = engine._check_acceptance_criteria(job, _project(Path("/tmp")))

    assert result.output == "2/2 acceptance criteria met"


def test_acceptance_criteria_can_never_fail():
    """MEASURED, REPORTED — a fail-open hole in the vacuous-pass family: the
    loop increments `passed` in EVERY branch (the else is literally 'Assume
    passed for now'), so passed == len(criteria) is ALWAYS true and the check
    reports success for criteria that were never verified. Pinned here so the
    hole is visible; the recommendation (report what was actually verified, or
    fail closed when nothing was) is an operator decision about completion
    semantics, not a silent behavior change."""
    engine = VerificationEngine()
    job = _job_with_criteria(["A criterion nobody checks", "Another one"])

    result = engine._check_acceptance_criteria(job, _project(Path("/tmp")))

    assert result.success is True  # the hole: it cannot fail
    assert result.output == "2/2 acceptance criteria met"


def test_every_checker_result_carries_its_own_type():
    """The runner-attribution fix from iteration 41, held across all checkers:
    no result may claim a type it did not run as."""
    engine = VerificationEngine()
    root = Path("/tmp")

    assert (
        engine._run_type_check(_project(root)).verification_type
        is VerificationType.TYPE_CHECK
    )
    assert engine._run_lint(_project(root)).verification_type is VerificationType.LINT
    assert (
        engine._run_dependency_check(_project(root)).verification_type.name
        == "DEPENDENCY_CHECK"
    )
    assert (
        engine._run_static_analysis(_project(root)).verification_type.name
        == "STATIC_ANALYSIS"
    )
