"""The verification RUNNERS — the subprocess half of verification_engine
(baseline: 18%, the lowest module in the package). Runners are injected, so
the DISPATCH (which tool for which project shape) and the result SHAPE
(success/output/error/verification_type) are what is under test.
"""

from __future__ import annotations

import sys
from pathlib import Path

from autoschedule.models import Project, VerificationType
from autoschedule.verification.verification_engine import (
    VerificationConfig,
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


# --- unit-test dispatch -----------------------------------------------------


def test_unit_tests_dispatch_python(tmp_path, monkeypatch):
    _python_project(tmp_path)
    _inject(monkeypatch, {(sys.executable, "-m"): _Result(0, "12 passed")})

    result = VerificationEngine()._run_unit_tests(_project(tmp_path))

    assert result.verification_type is VerificationType.UNIT_TESTS
    assert result.success is True


def test_unit_tests_red_suite_is_a_failure_with_output(tmp_path, monkeypatch):
    _python_project(tmp_path)
    _inject(
        monkeypatch, {(sys.executable, "-m"): _Result(1, "1 failed", "traceback here")}
    )

    result = VerificationEngine()._run_unit_tests(_project(tmp_path))

    assert result.success is False
    assert result.output == "1 failed"
    assert result.error == "traceback here"


def test_unit_tests_no_framework_detects_nothing_to_run(tmp_path, monkeypatch):
    # A bare directory: no package.json, no python markers, no Cargo, no go.mod.
    _inject(monkeypatch, {})

    result = VerificationEngine()._run_unit_tests(_project(tmp_path))

    # DOCUMENTED BEHAVIOR — and the finding it raises: absence reads as green.
    assert result.success is True
    assert "No test framework detected" in result.output


def test_unit_tests_npm_script_dispatch(tmp_path, monkeypatch):
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
    _inject(monkeypatch, {("npm", "run"): _Result(1, "FAIL src/app.test.js")})

    result = VerificationEngine()._run_unit_tests(_project(tmp_path))

    assert result.success is False
    assert "FAIL" in result.output


def test_unit_tests_cargo_dispatch(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\nname='p'\n")
    _inject(monkeypatch, {("cargo", "test"): _Result(1, "test failed")})

    result = VerificationEngine()._run_unit_tests(_project(tmp_path))

    assert result.success is False


def test_unit_tests_go_dispatch(tmp_path, monkeypatch):
    (tmp_path / "go.mod").write_text("module p\n")
    _inject(monkeypatch, {("go", "test"): _Result(0, "ok")})

    result = VerificationEngine()._run_unit_tests(_project(tmp_path))

    assert result.success is True


def test_unit_tests_integration_marker_variant(tmp_path, monkeypatch):
    _python_project(tmp_path)
    seen = []

    def recording_run(cmd, **kwargs):
        seen.append(cmd)
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", recording_run
    )

    VerificationEngine()._run_python_tests(tmp_path, "integration")

    assert "-m" in seen[0]
    assert "integration" in seen[0]


# --- the other runners' dispatch --------------------------------------------


def test_type_check_uses_npm_when_package_json_exists(tmp_path, monkeypatch):
    (tmp_path / "package.json").write_text('{"scripts": {"typecheck": "tsc"}}')
    _inject(monkeypatch, {("npm", "run"): _Result(1, "error TS1")})

    result = VerificationEngine()._run_type_check(_project(tmp_path))

    assert result.success is False
    assert "TS1" in result.output


def test_npm_script_results_carry_the_callers_own_type(tmp_path, monkeypatch):
    """REGRESSION PIN: every npm result used to read UNIT_TESTS regardless of
    the script — a red typecheck surfaced as 'unit tests failed'. The runner
    takes the caller's type now."""
    _inject(monkeypatch, {("npm", "run"): _Result(1, "bons")})
    engine = VerificationEngine()
    project = _project(tmp_path)

    type_result = engine._run_type_check(project)
    lint_result = engine._run_lint(project)
    build_result = engine._run_build(project)

    assert type_result.verification_type is VerificationType.TYPE_CHECK
    assert lint_result.verification_type is VerificationType.LINT
    assert build_result.verification_type is VerificationType.BUILD


def test_npm_result_type_of_integration_and_e2e(tmp_path, monkeypatch):
    _inject(monkeypatch, {("npm", "run"): _Result(0)})

    integration = VerificationEngine()._run_integration_tests(_project(tmp_path))
    e2e = VerificationEngine()._run_e2e_tests(_project(tmp_path))

    assert integration.verification_type is VerificationType.INTEGRATION_TESTS
    assert e2e.verification_type is VerificationType.E2E_TESTS


def test_type_check_python_runner_reports_type_check(tmp_path, monkeypatch):
    _python_project(tmp_path)
    seen = []

    def recording_run(cmd, **kwargs):
        seen.append(cmd)
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", recording_run
    )

    VerificationEngine()._run_type_check(_project(tmp_path))

    assert seen, "type check never ran a tool"
    assert "mypy" in seen[0]


def test_lint_python_uses_ruff(tmp_path, monkeypatch):
    _python_project(tmp_path)
    seen = []

    def recording_run(cmd, **kwargs):
        seen.append(cmd)
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", recording_run
    )

    VerificationEngine()._run_lint(_project(tmp_path))

    assert "ruff" in seen[0]


def test_lint_red_is_a_failure(tmp_path, monkeypatch):
    _python_project(tmp_path)
    _inject(monkeypatch, {(str(Path(sys.executable)),): _Result(0)})
    # The python lint runner calls "python -m ruff" (PATH), so also answer it:
    _inject(monkeypatch, {("python", "-m"): _Result(1, "unused import")})

    result = VerificationEngine()._run_lint(_project(tmp_path))

    assert result.success is False


def test_build_cargo_release(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\nname='p'\n")
    seen = []

    def recording_run(cmd, **kwargs):
        seen.append(cmd)
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", recording_run
    )

    result = VerificationEngine()._run_build(_project(tmp_path))

    assert "--release" in seen[0]
    assert result.verification_type is VerificationType.BUILD


# --- the repo convention at the runner boundary -----------------------------


def test_python_runners_use_sys_executable_with_timeout(tmp_path, monkeypatch):
    """PATH `python` turns verification into an interpreter coin-flip."""
    _python_project(tmp_path)
    seen = []

    def recording_run(cmd, **kwargs):
        seen.append((cmd, kwargs.get("timeout")))
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", recording_run
    )

    VerificationEngine()._run_python_tests(tmp_path)

    cmd, timeout = seen[0]
    assert cmd[0] == sys.executable
    assert timeout is not None and timeout > 0


# --- the security audit ladder ----------------------------------------------------


def _npm_scripts(root: Path, scripts: dict | None = None) -> Path:
    import json

    (root / "package.json").write_text(json.dumps({"scripts": scripts or {}}))
    return root


def test_security_check_red_npm_audit_is_a_failure(tmp_path, monkeypatch):
    _npm_scripts(tmp_path)
    _inject(monkeypatch, {("npm", "audit"): _Result(1, stdout="", stderr="3 high")})

    result = VerificationEngine()._run_security_check(_project(tmp_path))

    assert result.success is False
    assert result.error == "3 high"
    assert result.verification_type is VerificationType.SECURITY_CHECK


def test_security_check_runs_every_audit_the_project_shape_needs(tmp_path, monkeypatch):
    """MEASURED: a project that is BOTH node and python runs BOTH audits — the
    npm branch only returns on a NON-ZERO exit, so a clean audit continues into
    the pip-audit branch."""
    _npm_scripts(tmp_path)
    (tmp_path / "requirements.txt").write_text("x\n")
    seen = []

    def recording_run(cmd, **kwargs):
        seen.append(cmd)
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", recording_run
    )

    result = VerificationEngine()._run_security_check(_project(tmp_path))

    assert seen == [
        ["npm", "audit", "--audit-level=high"],
        ["python", "-m", "pip-audit"],
    ]
    assert result.success is True


def test_security_check_red_pip_audit_is_a_failure(tmp_path, monkeypatch):
    (tmp_path / "requirements.txt").write_text("x\n")
    _inject(monkeypatch, {("python", "-m", "pip-audit"): _Result(1, stderr="CVE-2024")})

    result = VerificationEngine()._run_security_check(_project(tmp_path))

    assert result.success is False
    assert result.error == "CVE-2024"


def test_security_check_red_cargo_audit_is_a_failure(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\nname='p'\n")
    _inject(monkeypatch, {("cargo", "audit"): _Result(1, stderr="RUSTSEC-1")})

    result = VerificationEngine()._run_security_check(_project(tmp_path))

    assert result.success is False
    assert result.error == "RUSTSEC-1"


def test_security_check_is_green_with_nothing_to_audit(tmp_path):
    result = VerificationEngine()._run_security_check(_project(tmp_path))

    assert (result.success, result.output) == (
        True,
        "No security vulnerabilities found",
    )


def test_security_check_an_audit_tool_that_cannot_launch_reads_green(
    tmp_path, monkeypatch
):
    """MEASURED, REPORTED: every audit branch has `except Exception: pass`, so an
    audit tool that cannot even be launched reads as 'no vulnerabilities found'.
    The security check cannot distinguish 'audited and clean' from 'never
    audited' — the same fail-open family as a canned success=True."""
    _npm_scripts(tmp_path)

    def boom(cmd, **kwargs):
        raise OSError("npm not installed")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", boom
    )

    result = VerificationEngine()._run_security_check(_project(tmp_path))

    assert (result.success, result.output) == (
        True,
        "No security vulnerabilities found",
    )


# --- the runners' failure paths ---------------------------------------------------


def test_a_missing_npm_script_is_green_not_failed(tmp_path):
    """MEASURED, REPORTED: a script the package.json does not declare reads
    success=True with an explanatory message. The runner cannot distinguish
    'this project has no build step' from 'the build step exists and passed'."""
    _npm_scripts(tmp_path, {"test": "jest"})

    result = VerificationEngine()._run_npm_script(
        tmp_path, "build", "Build", VerificationType.BUILD
    )

    assert result.success is True
    assert result.output == "Script 'build' not found in package.json"
    assert result.verification_type is VerificationType.BUILD


def test_a_corrupt_package_json_fails_closed(tmp_path):
    """MEASURED: the whole method is inside a try/except, so unreadable JSON
    becomes a FAILED result rather than crashing the verification cycle."""
    _npm_scripts(tmp_path)
    (tmp_path / "package.json").write_text("not json at all {")

    result = VerificationEngine()._run_npm_script(
        tmp_path, "build", "Build", VerificationType.BUILD
    )

    assert result.success is False
    assert result.verification_type is VerificationType.BUILD


def test_python_tests_fail_closed_on_a_subprocess_exception(tmp_path, monkeypatch):
    def boom(cmd, **kwargs):
        raise OSError("no such runner")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", boom
    )

    result = VerificationEngine()._run_python_tests(tmp_path)

    assert result.success is False
    assert "no such runner" in result.error
    assert result.verification_type is VerificationType.UNIT_TESTS


def test_the_language_runners_fail_closed_on_an_exception(tmp_path, monkeypatch):
    def boom(cmd, **kwargs):
        raise OSError("toolchain missing")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", boom
    )
    engine = VerificationEngine()

    for runner in (engine._run_cargo_tests, engine._run_go_tests):
        result = runner(tmp_path)
        assert result.success is False
        assert "toolchain missing" in result.error


def test_a_python_build_that_cannot_launch_reads_GREEN(tmp_path, monkeypatch):
    """MEASURED, REPORTED — a real fail-open. Every other branch of _run_build
    returns a FAILED result in its `except`; the python branch's `except` is
    `pass`, so an EXCEPTION (not merely a non-zero exit) falls through every
    later branch to the final 'No build configured' — success=True. A build
    that cannot even be launched reads as GREEN."""
    _python_project(tmp_path)

    def boom(cmd, **kwargs):
        raise OSError("python not on PATH")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", boom
    )

    result = VerificationEngine()._run_build(_project(tmp_path))

    assert result.success is True
    assert result.output == "No build configured"


def test_a_red_python_build_is_reported_red(tmp_path, monkeypatch):
    _python_project(tmp_path)
    _inject(monkeypatch, {("python", "-m", "build"): _Result(1, stderr="bad sdist")})

    result = VerificationEngine()._run_build(_project(tmp_path))

    assert result.success is False
    assert result.error == "bad sdist"


def test_a_green_python_build_is_a_build_result_not_the_fallback(tmp_path, monkeypatch):
    _python_project(tmp_path)
    _inject(monkeypatch, {("python", "-m", "build"): _Result(0, stdout="built")})

    result = VerificationEngine()._run_build(_project(tmp_path))

    assert result.success is True
    assert result.output == "built"  # NOT "No build configured"


# --- delegation ---------------------------------------------------------------------


def test_regression_check_delegates_to_the_unit_tests(tmp_path, monkeypatch):
    """MEASURED: the regression check is literally the unit-test run, so it
    reports UNIT_TESTS even when dispatched as REGRESSION_CHECK."""
    _python_project(tmp_path)
    seen = []

    def recording_run(cmd, **kwargs):
        seen.append(cmd)
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", recording_run
    )

    result = VerificationEngine()._run_regression_check(_project(tmp_path))

    assert seen == [[sys.executable, "-m", "pytest", "-v"]]
    assert result.verification_type is VerificationType.UNIT_TESTS
