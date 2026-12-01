"""The scheduler tick: one job, behind capacity and gates, verified, recovered.

End-to-end over the REAL pipeline (fixture project → cycle → queued job →
run_tick). Every branch proven by real effects: gates closed leaves the job
BLOCKED with nothing executed; gates open really runs the planned command and
verifies the project; a red fixture fails and the recovery engine decides.
"""

from __future__ import annotations

import sys

import pytest

from autoschedule.config.schema import ExecutionConfig
from autoschedule.execution.tick_runner import run_tick
from autoschedule.models import JobStatus, Project
from autoschedule.run_cycle import run_once


def _fixture(tmp_path, *, passing: bool) -> object:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "tickrunner"\ndependencies = ["pytest"]\n', encoding="utf-8"
    )
    (root / "TODO.md").write_text("- [ ] Ship the thing\n", encoding="utf-8")
    tests_dir = root / "tests"
    tests_dir.mkdir()
    body = (
        "def test_ok():\n    assert True\n"
        if passing
        else "def test_red():\n    assert False\n"
    )
    (tests_dir / "test_fixture.py").write_text(body, encoding="utf-8")
    return root


def _patch_config(monkeypatch, root) -> None:
    # Verification narrowed to unit tests as an operator would: the fixture
    # project has no type checker installed, and a missing checker failing is
    # fail-closed behaviour, not a defect under test here.
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {
            "autoschedule": {
                "enabled": True,
                "mode": "planning_only",
                "projects": [{"path": str(root), "enabled": True, "priority": 5}],
                "verification": {
                    "require_tests": True,
                    "require_build": False,
                    "require_typecheck": False,
                    "require_lint": False,
                },
            }
        },
    )


def _lookup(root):
    def _find(job):
        discovered = Project.create(job.project_id, str(root))
        return discovered

    return _find


@pytest.fixture
def permissive_capacity(monkeypatch):
    """Explicit capacity stub for the e2e pipeline under test.

    Capacity policy has its own coverage; these tests exercise execution ->
    verification -> recovery through the tick. Without an agent registered,
    the planning cycle would mark every job BLOCKED and get_next_job (PENDING/
    QUEUED/RETRYING) would never see it.
    """
    from autoschedule.intelligence.workload_manager import WorkloadManager

    monkeypatch.setattr(
        WorkloadManager,
        "can_schedule_job",
        lambda self, job: (True, "test capacity granted"),
    )


def test_tick_with_empty_queue_is_idle():
    from autoschedule.scheduling.job_queue import get_job_queue

    assert get_job_queue().get_next_job() is None
    outcome = run_tick(ExecutionConfig())
    assert outcome.ran is False
    assert "no runnable jobs" in (outcome.reason or "")


def test_tick_gates_closed_blocks_without_executing(
    monkeypatch, tmp_path, permissive_capacity
):
    root = _fixture(tmp_path, passing=True)
    _patch_config(monkeypatch, root)

    run_once(dry_run=False)
    outcome = run_tick(ExecutionConfig(), project_lookup=_lookup(root))

    assert outcome.ran is True
    assert outcome.status == JobStatus.BLOCKED.value
    assert outcome.verified is None  # nothing ran, nothing to verify
    assert "shell" in (outcome.details.get("refusal_reason") or "")


def test_tick_gates_open_executes_and_verifies(
    monkeypatch, tmp_path, permissive_capacity
):
    root = _fixture(tmp_path, passing=True)
    _patch_config(monkeypatch, root)

    run_once(dry_run=False)
    outcome = run_tick(ExecutionConfig(allow_shell=True), project_lookup=_lookup(root))

    assert outcome.ran is True
    assert outcome.status == JobStatus.COMPLETED.value
    # Verification really ran on the fixture project and passed.
    assert outcome.verified is True

    from autoschedule.scheduling.job_queue import get_job_queue

    # The job that ran is COMPLETED, not runnable again (a second queued job
    # may legitimately remain — one tick runs exactly one job).
    assert outcome.job_id is not None
    stored = get_job_queue().get_job(outcome.job_id)
    assert stored is not None
    assert stored.status == JobStatus.COMPLETED


def test_tick_red_fixture_fails_and_recovers(
    monkeypatch, tmp_path, permissive_capacity
):
    root = _fixture(tmp_path, passing=False)
    _patch_config(monkeypatch, root)

    run_once(dry_run=False)
    outcome = run_tick(ExecutionConfig(allow_shell=True), project_lookup=_lookup(root))

    assert outcome.ran is True
    assert outcome.status in (
        JobStatus.FAILED.value,
        JobStatus.RETRYING.value,
    )
    # The recovery engine decided (retry or escalate), and its decision is recorded.
    assert outcome.recovery is not None
    assert outcome.details.get("recovery_description")

    from autoschedule.scheduling.job_queue import get_job_queue

    stored = get_job_queue().get_job(outcome.job_id)
    assert stored is not None
    assert stored.status in (JobStatus.FAILED, JobStatus.RETRYING)
