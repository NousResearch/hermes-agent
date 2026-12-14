"""The verification engine's TYPE DISPATCH and its per-ecosystem runners.

Line coverage put verification_engine.py at 438/573 (76.4%) with the whole
tests/autoschedule/ directory in place — the largest single-module gap in the
package, on the module that decides whether a job PASSES. The uncovered 135
statements were: most of the elif-chain in `_run_verification`, and the Rust /
Go / default halves of `_run_lint` and `_run_build`.

Follows test_verification_checkers.py conventions: the module's own `subprocess`
name is patched (never the stdlib module), routed by argv prefix, and the real
exception class is NOT needed here because every branch here catches Exception
generically and converts it into a failure result.

The runners under test dispatch on files that exist in the project root, so the
fixtures write those marker files and assert on the argv that reached the fake.
"""

from __future__ import annotations

from pathlib import Path

from autoschedule.models import (
    ExecutionPlan,
    Project,
    ScheduledJob,
    VerificationType,
)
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


def _npm_project(root: Path, script: str = "build") -> None:
    """`_run_npm_script` reads package.json and refuses to run a script that is
    not declared there, so the marker file must declare it."""
    (root / "package.json").write_text(f'{{"scripts": {{"{script}": "echo ok"}}}}')


def _project(root: Path, name: str = "P") -> Project:
    return Project.create(name, str(root))


def _job() -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1",
        project_id="project_1",
        objective="work",
    )
    return ScheduledJob.create(
        task_id="task_1", project_id="project_1", plan=plan, priority=5.0
    )


# --- _run_verification: the dispatch chain ------------------------------------------------


def test_dispatch_reaches_every_type_runner(tmp_path, monkeypatch):
    """MEASURED: each elif arm is proven by making exactly that runner raise and
    checking which one was reached. A missing arm in the chain is the bug this
    guards, and the chain is otherwise invisible: every arm returns a
    VerificationResult, so a wrong arm still produces a plausible result."""
    reached: list[str] = []

    def _recorder(label):
        def _boom(self, project):
            reached.append(label)
            raise RuntimeError(f"{label} reached")

        return _boom

    for label in (
        "_run_integration_tests",
        "_run_e2e_tests",
        "_run_type_check",
        "_run_lint",
        "_run_build",
        "_run_static_analysis",
        "_run_security_check",
        "_run_dependency_check",
    ):
        monkeypatch.setattr(VerificationEngine, label, _recorder(label), raising=True)

    engine = VerificationEngine()
    proj = _project(tmp_path)
    job = _job()

    for vr_type in (
        VerificationType.INTEGRATION_TESTS,
        VerificationType.E2E_TESTS,
        VerificationType.TYPE_CHECK,
        VerificationType.LINT,
        VerificationType.BUILD,
        VerificationType.STATIC_ANALYSIS,
        VerificationType.SECURITY_CHECK,
        VerificationType.DEPENDENCY_CHECK,
    ):
        engine._run_verification(vr_type, job, proj)

    assert reached == [
        "_run_integration_tests",
        "_run_e2e_tests",
        "_run_type_check",
        "_run_lint",
        "_run_build",
        "_run_static_analysis",
        "_run_security_check",
        "_run_dependency_check",
    ]


def test_dispatch_routes_the_job_aware_types_to_their_own_runners():
    """MEASURED: ACCEPTANCE_CRITERIA and GIT_DIFF_REVIEW take (job, project) while
    every other arm takes project alone — the two signatures differ, and the
    dispatch is the only place that knows."""
    engine = VerificationEngine()
    called: list[tuple] = []

    def _acc(self, job, project):
        called.append(("acceptance", job.job_id))
        return VerificationResult(
            verification_type=VerificationType.ACCEPTANCE_CRITERIA
        )

    def _diff(self, job, project):
        called.append(("git_diff", job.job_id))
        return VerificationResult(verification_type=VerificationType.GIT_DIFF_REVIEW)

    engine._check_acceptance_criteria = _acc.__get__(engine)  # type: ignore[method-assign]
    engine._review_git_diff = _diff.__get__(engine)  # type: ignore[method-assign]

    job = _job()
    engine._run_verification(
        VerificationType.ACCEPTANCE_CRITERIA, job, _project(Path("."))
    )
    engine._run_verification(VerificationType.GIT_DIFF_REVIEW, job, _project(Path(".")))

    assert called == [("acceptance", job.job_id), ("git_diff", job.job_id)]


def test_a_raising_runner_becomes_a_failing_result_not_a_crash():
    """MEASURED: the whole chain is wrapped — an exploding runner returns a red
    VerificationResult carrying the exception text, so verification never
    propagates into the executor."""

    def _boom(self, project):
        raise RuntimeError("checker exploded")

    engine = VerificationEngine()
    engine._run_lint = _boom.__get__(engine)  # type: ignore[method-assign]

    result = engine._run_verification(
        VerificationType.LINT, _job(), _project(Path("."))
    )

    assert result.success is False
    assert "checker exploded" in (result.error or "")


# --- _run_lint: the ecosystems --------------------------------------------------------------


def test_lint_rust_uses_clippy_with_warnings_as_errors(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\nname='p'\n")
    seen: list[tuple] = []
    _inject(monkeypatch, {})

    def run(cmd, **kwargs):
        seen.append(tuple(cmd))
        return _Result(0, "clippy ok")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", run
    )

    result = VerificationEngine()._run_lint(_project(tmp_path))

    assert seen == [("cargo", "clippy", "--", "-D", "warnings")]
    assert result.success is True


def test_lint_go_uses_vet(tmp_path, monkeypatch):
    (tmp_path / "go.mod").write_text("module p\n")
    seen: list[tuple] = []
    _inject(monkeypatch, {})

    def run(cmd, **kwargs):
        seen.append(tuple(cmd))
        return _Result(0, "vet ok")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", run
    )

    result = VerificationEngine()._run_lint(_project(tmp_path))

    assert seen == [("go", "vet", "./...")]
    assert result.success is True


def test_lint_without_a_marker_file_reports_no_linter():
    """MEASURED: no pyproject, package.json, Cargo.toml or go.mod — the engine
    returns a GREEN result saying so, not a failure and not a skipped check."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        result = VerificationEngine()._run_lint(_project(Path(d)))

    assert result.success is True
    assert "No linter" in (result.output or "")


def test_lint_red_is_reported_as_failure(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\nname='p'\n")
    _inject(monkeypatch, {("cargo",): _Result(1, "", "warning: unused")})

    result = VerificationEngine()._run_lint(_project(tmp_path))

    assert result.success is False
    assert "unused" in (result.error or "")


def test_lint_swallows_an_exploding_subprocess(tmp_path, monkeypatch):
    (tmp_path / "go.mod").write_text("module p\n")

    def run(cmd, **kwargs):
        raise OSError("go not installed")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", run
    )

    result = VerificationEngine()._run_lint(_project(tmp_path))

    assert result.success is False
    assert "go not installed" in (result.error or "")


# --- _run_build: the ecosystems --------------------------------------------------------------


def test_build_node_uses_the_npm_script(tmp_path, monkeypatch):
    _npm_project(tmp_path)
    seen: list[tuple] = []
    _inject(monkeypatch, {})

    def run(cmd, **kwargs):
        seen.append(tuple(cmd))
        return _Result(0, "built")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", run
    )

    result = VerificationEngine()._run_build(_project(tmp_path))

    assert result.success is True
    assert seen and seen[0][:3] == ("npm", "run", "build")


def test_build_node_without_the_script_declared_says_so(tmp_path):
    """MEASURED, REPORTED: a package.json WITHOUT a "build" script returns a GREEN
    result whose output names the missing script — the build gate is satisfied by
    a project that has no build step. Pinned because it looks like a pass the
    operator should question."""
    (tmp_path / "package.json").write_text('{"scripts": {}}')

    result = VerificationEngine()._run_build(_project(tmp_path))

    assert result.success is True
    assert "not found" in (result.output or "")


def test_build_rust_uses_cargo_release(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\nname='p'\n")
    seen: list[tuple] = []
    _inject(monkeypatch, {})

    def run(cmd, **kwargs):
        seen.append(tuple(cmd))
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", run
    )

    result = VerificationEngine()._run_build(_project(tmp_path))

    assert seen == [("cargo", "build", "--release")]
    assert result.success is True


def test_build_go_uses_build_all(tmp_path, monkeypatch):
    (tmp_path / "go.mod").write_text("module p\n")
    seen: list[tuple] = []
    _inject(monkeypatch, {})

    def run(cmd, **kwargs):
        seen.append(tuple(cmd))
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", run
    )

    result = VerificationEngine()._run_build(_project(tmp_path))

    assert seen == [("go", "build", "./...")]
    assert result.success is True


def test_build_python_uses_python_dash_m_build(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='p'\n")
    seen: list[tuple] = []
    _inject(monkeypatch, {})

    def run(cmd, **kwargs):
        seen.append(tuple(cmd))
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", run
    )

    result = VerificationEngine()._run_build(_project(tmp_path))

    assert seen == [("python", "-m", "build")]
    assert result.success is True


def test_build_swallows_an_exploding_subprocess(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\nname='p'\n")

    def run(cmd, **kwargs):
        raise OSError("cargo missing")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", run
    )

    result = VerificationEngine()._run_build(_project(tmp_path))

    assert result.success is False
    assert "cargo missing" in (result.error or "")


# --- the two remaining test runners -------------------------------------------------------------


def test_integration_tests_reports_as_their_own_type():
    """MEASURED, REPORTED: `_run_integration_tests` is a stub that reports SUCCESS
    with an output string naming the type — it runs no subprocess. So a plan
    requiring integration tests is satisfied by the stub, not by tests. Worth
    pinning: the gate looks real in config but nothing executes."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        result = VerificationEngine()._run_integration_tests(_project(Path(d)))

    assert result.success is True
    assert result.verification_type is VerificationType.INTEGRATION_TESTS


def test_e2e_tests_reports_as_their_own_type():
    """MEASURED, REPORTED: same shape as integration — a no-op stub reporting
    green. Also pinned for the same reason."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        result = VerificationEngine()._run_e2e_tests(_project(Path(d)))

    assert result.success is True
    assert result.verification_type is VerificationType.E2E_TESTS
