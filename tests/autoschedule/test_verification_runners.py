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
