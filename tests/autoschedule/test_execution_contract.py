"""Execution contracts must fail CLOSED.

Two fail-open defects found while building the execution seam:
1. Every harness's ``execute`` was a canned ``success=True`` stub — a job
   routed to an unimplemented harness would record "executed" without running
   anything. The base default raises; no adapter claims success.
2. ExecutionConfig defaulted ``allow_shell``/``allow_git_write`` to True,
   contradicting the fail-closed premise the cron wiring documents.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from autoschedule.config.schema import ExecutionConfig
from autoschedule.intelligence.harness_resolver import (
    ClaudeCodeHarness,
    CodexHarness,
    DockerIsolatedHarness,
    ExecutionContext,
    ExecutionHarness,
    ExecutionPlan,
    HermesNativeHarness,
    JobStatus,
    OpenCodeHarness,
    ProjectContext,
    ScheduledTask,
)


def _dummy_context() -> ExecutionContext:
    return ExecutionContext(
        project_root="/tmp",
        working_dir="/tmp",
        environment_vars={},
        credentials={},
        permissions={},
    )


def _dummy_task() -> ScheduledTask:
    return ScheduledTask(
        job_id="job_x",
        task_id="task_x",
        project_id="project_x",
        plan=ExecutionPlan(
            plan_id="plan_x", objective="x", steps=[], verification_plan=[]
        ),
        required_skills=[],
        agent_id="",
        model_id="",
    )


@pytest.mark.parametrize(
    "harness_cls",
    [
        HermesNativeHarness,
        OpenCodeHarness,
        CodexHarness,
        ClaudeCodeHarness,
        DockerIsolatedHarness,
    ],
)
@pytest.mark.asyncio
async def test_harness_execute_refuses_instead_of_faking_success(harness_cls):
    harness = harness_cls()
    with pytest.raises(NotImplementedError, match="cannot execute"):
        await harness.execute(_dummy_task(), _dummy_context())


@pytest.mark.asyncio
async def test_base_harness_refuses_execution(tmp_path):
    """A minimal subclass inherits the refusing default (no fake success)."""

    class _Bare(ExecutionHarness):
        @property
        def harness_id(self) -> str:
            return "bare"

        @property
        def name(self) -> str:
            return "Bare"

        async def is_available(self) -> bool:
            return True

        async def get_capabilities(self):
            raise NotImplementedError

        async def estimate_cost(self, task) -> float:
            return 0.0

        async def cancel(self, job_id: str) -> None:
            pass

        async def get_status(self, job_id: str) -> JobStatus:
            return JobStatus(status="unknown")

    with pytest.raises(NotImplementedError, match="Bare cannot execute"):
        await _Bare().execute(_dummy_task(), _dummy_context())

    project = ProjectContext(
        project_id="p", root_path=str(tmp_path), languages=[], frameworks=[]
    )
    valid = await _Bare().validate_environment(project)
    assert valid.valid
    assert valid.issues == []

    project.root_path = str(tmp_path / "missing")
    missing_root = await _Bare().validate_environment(project)
    assert not missing_root.valid
    assert any("project root does not exist" in issue for issue in missing_root.issues)

    class _Unavailable(_Bare):
        async def is_available(self) -> bool:
            return False

    project.root_path = str(tmp_path)
    unavailable = await _Unavailable().validate_environment(project)
    assert not unavailable.valid
    assert "harness bare is not available" in unavailable.issues


@pytest.mark.asyncio
async def test_docker_environment_rejects_missing_project_root(tmp_path, monkeypatch):
    async def healthy_docker_info(_command):
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        "autoschedule.intelligence.harness_resolver._probe", healthy_docker_info
    )
    project = ProjectContext(
        project_id="p",
        root_path=str(tmp_path / "missing"),
        languages=[],
        frameworks=[],
    )

    result = await DockerIsolatedHarness().validate_environment(project)

    assert not result.valid
    assert any("project root does not exist" in issue for issue in result.issues)


def test_execution_config_defaults_are_fail_closed():
    config = ExecutionConfig()
    # Every boundary gate defaults off: execution capabilities widen only on
    # explicit operator opt-in.
    assert config.allow_shell is False
    assert config.allow_git_write is False
    assert config.allow_network is False
    assert config.allow_git_commit is False
    assert config.allow_git_push is False
    assert config.allow_deployment is False
    assert config.allow_destructive is False
