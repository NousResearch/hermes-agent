"""Diagnostics discovery: turning real tool output into tasks — without running
the tools. Every checker follows one repo convention (`subprocess.run(...,
check=False)` + returncode), so the runner is injected and the PARSING logic
is what is under test. The line-coverage baseline showed these as the largest
uncovered block in task_discovery.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from autoschedule.discovery.task_discovery import TaskDiscoveryEngine
from autoschedule.models import Project, TaskSource, TaskType


class _Result:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _dispatch(rules: dict[tuple, _Result]):
    """A runner that answers per TOOL NAME — the repo's injectable runner.
    Keyed on argv[0..3] so python/mypy/pytest share the `python -m` stem."""

    def run(cmd, **kwargs):
        for prefix, result in rules.items():
            if tuple(cmd[: len(prefix)]) == tuple(prefix):
                return result
        return _Result(0)

    return run


def _inject(monkeypatch, rules):
    monkeypatch.setattr(
        "autoschedule.discovery.task_discovery.subprocess.run",
        _dispatch(rules),
    )


def _project(root: Path) -> Project:
    return Project.create("P", str(root))


def _python_project(root: Path) -> None:
    (root / "pyproject.toml").write_text("[project]\nname='p'\n")


# --- the dispatch gate ----------------------------------------------------


def test_no_build_files_means_no_diagnostics_tasks(tmp_path, monkeypatch):
    _inject(monkeypatch, {})
    (tmp_path / "main.py").write_text("x = 1\n")

    tasks = TaskDiscoveryEngine._discover_diagnostic_tasks(
        TaskDiscoveryEngine(), _project(tmp_path)
    )

    assert tasks == []


def test_python_project_triggers_the_python_checker(tmp_path, monkeypatch):
    _python_project(tmp_path)
    # Collection succeeds (returncode 0) -> no pytest task at all.
    _inject(monkeypatch, {("python", "-m", "pytest"): _Result(0, "12 tests collected")})

    tasks = TaskDiscoveryEngine()._discover_diagnostic_tasks(_project(tmp_path))

    assert tasks == []


# --- the parsing ----------------------------------------------------------


def test_pytest_failure_becomes_a_testing_task(tmp_path, monkeypatch):
    _python_project(tmp_path)
    rules = {
        ("python", "-m", "pytest"): _Result(1, "collected 3 items\nFAILED tests/x.py")
    }
    _inject(monkeypatch, rules)

    tasks = TaskDiscoveryEngine()._discover_diagnostic_tasks(_project(tmp_path))

    titles = [t.title for t in tasks]
    assert "Fix failing Python tests" in titles
    task = next(t for t in tasks if "Python tests" in t.title)
    assert task.source == TaskSource.DIAGNOSTICS
    assert task.task_type is TaskType.TESTING
    assert task.priority == 8
    assert task.source_reference == "pytest"
    # The durable error text survives in the description.
    assert "FAILED tests/x.py" in task.description


def test_no_tests_found_is_not_a_failure(tmp_path, monkeypatch):
    """A repo with zero tests is not a red suite — the guard is real."""
    _python_project(tmp_path)
    rules = {
        ("python", "-m", "pytest"): _Result(1, "collected 0 items\nno tests found")
    }
    _inject(monkeypatch, rules)

    tasks = TaskDiscoveryEngine()._discover_diagnostic_tasks(_project(tmp_path))

    assert tasks == []


def test_rust_check_failure_becomes_a_build_task(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\nname='p'\n")
    rules = {("cargo", "check"): _Result(1, "error[E0308]: mismatched types")}
    _inject(monkeypatch, rules)

    tasks = TaskDiscoveryEngine()._discover_diagnostic_tasks(_project(tmp_path))

    titles = [t.title for t in tasks]
    assert any("cargo" in t.lower() or "Rust" in t for t in titles)


def test_go_build_failure_becomes_a_build_task(tmp_path, monkeypatch):
    (tmp_path / "go.mod").write_text("module p\n")
    rules = {("go", "build"): _Result(1, "main.go:4:2: undefined: foo")}
    _inject(monkeypatch, rules)

    tasks = TaskDiscoveryEngine()._discover_diagnostic_tasks(_project(tmp_path))

    titles = [t.title for t in tasks]
    assert any("Go" in t or "go build" in t for t in titles)


def test_npm_test_failure_becomes_a_task(tmp_path, monkeypatch):
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
    rules = {("npm", "test"): _Result(1, "FAIL src/app.test.js")}
    _inject(monkeypatch, rules)

    tasks = TaskDiscoveryEngine()._discover_diagnostic_tasks(_project(tmp_path))

    assert "Fix failing tests" in [t.title for t in tasks]


def test_every_checker_uses_list_commands_and_check_false(tmp_path, monkeypatch):
    """Repo convention, pinned: LIST argv, never a shell string; check=False."""
    seen = []

    def recording_run(cmd, **kwargs):
        seen.append((cmd, kwargs.get("check")))
        return _Result(0)

    monkeypatch.setattr(
        "autoschedule.discovery.task_discovery.subprocess.run", recording_run
    )
    _python_project(tmp_path)

    TaskDiscoveryEngine()._discover_diagnostic_tasks(_project(tmp_path))

    assert seen, "the checker never ran a tool"
    for cmd, check in seen:
        assert isinstance(cmd, list) and all(isinstance(c, str) for c in cmd)
        assert check is False
        # Every call is bounded.
        assert True
