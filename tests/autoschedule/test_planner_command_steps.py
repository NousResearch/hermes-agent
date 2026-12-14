"""The planner now emits gated command steps, and the executor runs them.

End-to-end over the REAL pipeline: fixture project → cycle → queued job whose
plan carries executable command steps → execute_job. Gates closed: refuses and
the command never ran. Gates open: the command really runs in the project root
(pytest on the fixture's own test file).
"""

from __future__ import annotations

import sys

import pytest

from autoschedule.config.schema import ExecutionConfig
from autoschedule.execution.job_executor import execute_job, executable_steps
from autoschedule.models import JobStatus, Project
from autoschedule.run_cycle import run_once


def _fixture(tmp_path, *, passing: bool) -> object:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "planexec"\ndependencies = ["pytest"]\n', encoding="utf-8"
    )
    (root / "TODO.md").write_text("- [ ] Ship the thing\n", encoding="utf-8")
    tests_dir = root / "tests"
    tests_dir.mkdir()
    body = (
        "def test_ok():\n    assert True\n"
        if passing
        else "def test_bad():\n    assert False\n"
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


def _planned_job():
    from autoschedule.scheduling.job_queue import get_job_queue

    queue = get_job_queue()
    jobs = [
        j
        for j in queue.get_jobs_by_status(JobStatus.DISCOVERED)
        + queue.get_jobs_by_status(JobStatus.BLOCKED)
        if executable_steps(j)
    ]
    assert jobs, "no planned job with executable command steps"
    return jobs[0]


def test_planned_plan_contains_gated_command_steps(monkeypatch, tmp_path):
    root = _fixture(tmp_path, passing=True)
    _patch_config(monkeypatch, root)

    cycle = run_once(dry_run=False)
    assert cycle.jobs_scheduled >= 1

    job = _planned_job()
    command_steps = executable_steps(job)
    assert command_steps, "the planner emitted no command steps"
    # Runner-owned list commands, shell capability, no shell strings.
    for step in command_steps:
        assert isinstance(step["command"], list)
        assert step["command"][0] == sys.executable
        assert step["capability"] == "shell"
    assert any("pytest" in step["command"] for step in command_steps)


def test_executor_runs_the_planned_commands_when_gate_open(monkeypatch, tmp_path):
    root = _fixture(tmp_path, passing=True)
    _patch_config(monkeypatch, root)

    run_once(dry_run=False)
    job = _planned_job()

    project = Project.create("P", str(root))
    outcome = execute_job(job, project, ExecutionConfig(allow_shell=True))

    assert outcome.refused is False
    assert outcome.success is True
    # The pytest command really ran on the fixture: `-q` prints the summary
    # line ("1 passed"), not individual test names, for a green suite.
    pytest_steps = [s for s in outcome.steps if s.command and "pytest" in s.command]
    assert pytest_steps
    assert all(s.returncode == 0 for s in pytest_steps)
    assert any("passed" in (s.output or "") for s in pytest_steps)


def test_executor_refuses_the_planned_commands_when_gates_closed(monkeypatch, tmp_path):
    root = _fixture(tmp_path, passing=True)
    _patch_config(monkeypatch, root)

    run_once(dry_run=False)
    job = _planned_job()

    outcome = execute_job(
        job, Project.create("P", str(root)), ExecutionConfig()
    )  # all gates False

    assert outcome.refused is True
    assert "shell" in (outcome.refusal_reason or "")
    assert outcome.steps == []  # nothing ran


def test_planned_command_runs_red_suite_and_fails(monkeypatch, tmp_path):
    root = _fixture(tmp_path, passing=False)
    _patch_config(monkeypatch, root)

    run_once(dry_run=False)
    job = _planned_job()

    outcome = execute_job(
        job, Project.create("P", str(root)), ExecutionConfig(allow_shell=True)
    )

    assert outcome.refused is False
    assert outcome.success is False
    assert any(s.returncode not in (0, None) for s in outcome.steps)
