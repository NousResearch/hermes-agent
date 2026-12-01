"""Gated execution: refuses when the gates are closed, really runs when open.

The proof is a real side effect: the executed command creates a marker file in
the fixture project. When the capability is not granted, the file must NOT
exist — refusal means nothing ran, not "ran and reported failure".
"""

from __future__ import annotations

import sys

import pytest

from autoschedule.config.schema import ExecutionConfig
from autoschedule.execution.job_executor import execute_job, run_job
from autoschedule.models import (
    ExecutionPlan,
    JobStatus,
    Project,
    ScheduledJob,
)


def _command_job(root, marker: str, command: list[str]) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="t",
        project_id="p",
        objective="run the marker command",
        steps=[
            {
                "step_id": "step_1",
                "name": "create marker",
                "description": "touch a marker file",
                "type": "command",
                "command": command,
                "capability": "shell",
                "estimated_minutes": 1,
                "dependencies": [],
            }
        ],
    )
    job = ScheduledJob.create(
        task_id="t",
        project_id="p",
        plan=plan,
        priority=50,
    )
    return job


def _touch_command(root, marker: str) -> list[str]:
    if sys.platform == "win32":
        return ["cmd", "/c", f"type nul > {marker}"]
    return [sys.executable, "-c", f"open({str(root / marker)!r}, 'w').write('ran')"]


def _project(root) -> Project:
    project = Project.create("P", str(root))
    project.languages = ["python"]
    return project


def test_refuses_without_executable_steps(tmp_path):
    """A descriptive-only plan refuses: nothing to execute, no fake success."""
    plan = ExecutionPlan.create(task_id="t", project_id="p", objective="x", steps=[])
    job = ScheduledJob.create(task_id="t", project_id="p", plan=plan, priority=50)

    outcome = execute_job(job, _project(tmp_path), ExecutionConfig(allow_shell=True))

    assert outcome.refused is True
    assert outcome.refusal_reason is not None
    assert "no executable steps" in outcome.refusal_reason
    assert outcome.success is False


def test_refuses_when_capability_not_granted(tmp_path):
    """Closed gates refuse BEFORE anything runs: the marker never appears."""
    marker = "marker.txt"
    job = _command_job(tmp_path, marker, _touch_command(tmp_path, marker))

    outcome = execute_job(job, _project(tmp_path), ExecutionConfig())  # all False

    assert outcome.refused is True
    assert outcome.refusal_reason is not None
    assert "shell" in outcome.refusal_reason
    assert not (tmp_path / marker).exists()  # nothing ran


def test_refuses_shell_string_commands(tmp_path):
    """A shell-string command is refused even with allow_shell: list only."""
    marker = "marker.txt"
    plan = ExecutionPlan.create(
        task_id="t",
        project_id="p",
        objective="x",
        steps=[
            {
                "step_id": "step_1",
                "name": "bad",
                "type": "command",
                "command": f"touch {marker}",  # a STRING: shell shape
                "capability": "shell",
            }
        ],
    )
    job = ScheduledJob.create(task_id="t", project_id="p", plan=plan, priority=50)

    outcome = execute_job(job, _project(tmp_path), ExecutionConfig(allow_shell=True))

    assert outcome.refused is False  # gates open, so the step runs…
    assert outcome.success is False  # …and fails on the command shape
    assert outcome.steps[0].error and "list of strings" in outcome.steps[0].error
    assert not (tmp_path / marker).exists()


def test_executes_when_gate_open_and_reports_failure(tmp_path):
    """Gate open: the marker EXISTS (real execution); a red command fails."""
    marker = "marker.txt"
    job = _command_job(tmp_path, marker, _touch_command(tmp_path, marker))

    outcome = execute_job(job, _project(tmp_path), ExecutionConfig(allow_shell=True))

    assert outcome.refused is False
    assert outcome.success is True
    assert outcome.steps[0].returncode == 0
    assert (tmp_path / marker).exists()  # the real side effect

    # A red command: executed (gates open) and reported as failure.
    failing = _command_job(
        tmp_path, "marker2.txt", [sys.executable, "-c", "import sys; sys.exit(3)"]
    )
    outcome = execute_job(
        failing, _project(tmp_path), ExecutionConfig(allow_shell=True)
    )
    assert outcome.success is False
    assert outcome.steps[0].returncode == 3


def test_run_job_persists_status_transitions(tmp_path):
    """The pipeline link: BLOCKED when refused, COMPLETED when it ran."""
    from autoschedule.scheduling.job_queue import get_job_queue

    queue = get_job_queue()

    refused_job = _command_job(
        tmp_path, "refused.txt", _touch_command(tmp_path, "refused.txt")
    )
    queue.enqueue(refused_job)
    outcome = run_job(refused_job, _project(tmp_path), ExecutionConfig(), queue)

    assert outcome.refused is True
    stored = queue.get_job(refused_job.job_id)
    assert stored is not None
    assert stored.status == JobStatus.BLOCKED
    assert stored.error and "shell" in stored.error
    assert not (tmp_path / "refused.txt").exists()

    ran_job = _command_job(tmp_path, "ran.txt", _touch_command(tmp_path, "ran.txt"))
    queue.enqueue(ran_job)
    outcome = run_job(
        ran_job, _project(tmp_path), ExecutionConfig(allow_shell=True), queue
    )

    assert outcome.success is True
    stored = queue.get_job(ran_job.job_id)
    assert stored is not None
    assert stored.status == JobStatus.COMPLETED
    assert (tmp_path / "ran.txt").exists()  # really executed
    assert stored.logs and "step_1" in stored.logs[-1]
