"""The scheduler's tick now executes one queued job behind all gates.

Wiring tests over the real pipeline: fixture → cycle → AutoScheduleScheduler →
_tick. The mode gate is the fail-closed operator switch (planning_only never
executes), and job outcomes reach the scheduler's existing callbacks.
"""

from __future__ import annotations

import pytest

from autoschedule.config.schema import ExecutionConfig
from autoschedule.models import JobStatus, Project
from autoschedule.run_cycle import run_once
from autoschedule.scheduling.scheduler import AutoScheduleScheduler


def _fixture(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "tickwiring"\ndependencies = ["pytest"]\n',
        encoding="utf-8",
    )
    (root / "TODO.md").write_text("- [ ] Ship the thing\n", encoding="utf-8")
    tests_dir = root / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_fixture.py").write_text(
        "def test_ok():\n    assert True\n", encoding="utf-8"
    )
    return root


def _patch_config(monkeypatch, root, *, mode: str) -> None:
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {
            "autoschedule": {
                "enabled": True,
                "mode": mode,
                "projects": [{"path": str(root), "enabled": True, "priority": 5}],
                "execution": {"allow_shell": True},
                "verification": {
                    "require_tests": True,
                    "require_build": False,
                    "require_typecheck": False,
                    "require_lint": False,
                },
            }
        },
    )


@pytest.fixture
def permissive_capacity(monkeypatch):
    from autoschedule.intelligence.workload_manager import WorkloadManager

    monkeypatch.setattr(
        WorkloadManager,
        "can_schedule_job",
        lambda self, job: (True, "test capacity granted"),
    )


def _scheduler() -> AutoScheduleScheduler:
    return AutoScheduleScheduler()


def test_tick_executes_queued_job_in_execution_mode(
    monkeypatch, tmp_path, permissive_capacity
):
    root = _fixture(tmp_path)
    _patch_config(monkeypatch, root, mode="autonomous_with_approval")

    run_once(dry_run=False)
    from autoschedule.scheduling.job_queue import get_job_queue

    before = get_job_queue().get_next_job()
    assert before is not None  # the cycle really queued work

    completed: list = []
    scheduler = _scheduler()
    scheduler.set_callbacks(on_job_complete=completed.append)

    scheduler._tick()  # one tick: the queued job should run behind the gates

    after = get_job_queue().get_job(before.job_id)
    assert after is not None
    assert after.status == JobStatus.COMPLETED
    # The existing completion callback fired for the completed job.
    assert [j.job_id for j in completed] == [before.job_id]


def test_planning_only_never_executes(monkeypatch, tmp_path, permissive_capacity):
    root = _fixture(tmp_path)
    _patch_config(monkeypatch, root, mode="planning_only")

    run_once(dry_run=False)
    from autoschedule.scheduling.job_queue import get_job_queue

    before = get_job_queue().get_next_job()
    assert before is not None

    scheduler = _scheduler()
    scheduler._tick()

    after = get_job_queue().get_job(before.job_id)
    assert after is not None
    # Untouched: planning_only is the fail-closed switch — nothing executed,
    # not even a BLOCKED transition (no gates were consulted at all).
    assert after.status == before.status
    assert after.status == JobStatus.PENDING
    assert scheduler._execute_one_job() is None


def test_callback_failure_does_not_break_the_tick(
    monkeypatch, tmp_path, permissive_capacity
):
    root = _fixture(tmp_path)
    _patch_config(monkeypatch, root, mode="autonomous_with_approval")

    run_once(dry_run=False)
    from autoschedule.scheduling.job_queue import get_job_queue

    before = get_job_queue().get_next_job()
    assert before is not None

    def boom(_job):
        raise RuntimeError("callback exploded")

    scheduler = _scheduler()
    scheduler.set_callbacks(on_job_complete=boom)

    scheduler._tick()  # must not raise

    after = get_job_queue().get_job(before.job_id)
    assert after is not None
    assert after.status == JobStatus.COMPLETED
