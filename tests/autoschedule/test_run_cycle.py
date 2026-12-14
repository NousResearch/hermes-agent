"""One-shot cycle entry point (autoschedule.run_cycle) — the cron seam.

Covers the properties a scheduled script job relies on: a disabled config is a
silent no-op, --dry-run plans without writing to the durable queue, and a real
run queues exactly what the dry run would have.
"""

from __future__ import annotations

import pytest

from autoschedule.models import JobStatus, SchedulerCycle
from autoschedule.run_cycle import format_report, main, run_once


def _config(projects: list, *, enabled: bool = True) -> dict:
    return {
        "autoschedule": {
            "enabled": enabled,
            "mode": "planning_only",
            "projects": [
                {"path": str(p), "enabled": True, "priority": 5} for p in projects
            ],
        }
    }


@pytest.fixture
def project_tree(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "p"\ndependencies = ["fastapi"]\n', encoding="utf-8"
    )
    (root / "TODO.md").write_text("- [ ] Ship the thing\n", encoding="utf-8")
    return root


def _patch_config(monkeypatch, data: dict) -> None:
    # Single chokepoint: the scheduler and the discovery engine both load the
    # autoschedule section through hermes_cli.config.load_config_readonly.
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: data)


def test_disabled_config_is_a_silent_no_op(monkeypatch, capsys, project_tree):
    _patch_config(monkeypatch, _config([project_tree], enabled=False))
    assert run_once(dry_run=False) is None
    assert "disabled by config" in capsys.readouterr().out
    assert run_once(dry_run=True) is None


def test_dry_run_plans_without_touching_the_queue(monkeypatch, project_tree):
    _patch_config(monkeypatch, _config([project_tree]))

    cycle = run_once(dry_run=True)

    assert cycle is not None
    assert cycle.projects_scanned == 1
    assert cycle.tasks_discovered >= 1
    assert cycle.jobs_planned >= 1
    # The whole point: planned, never queued.
    assert cycle.jobs_scheduled == 0

    from autoschedule.scheduling.job_queue import get_job_queue

    queue = get_job_queue()
    assert queue.get_jobs_by_status(JobStatus.DISCOVERED) == []
    assert queue.get_jobs_by_status(JobStatus.BLOCKED) == []
    assert queue.count_jobs() == 0

    report = format_report(cycle)
    assert f"cycle {cycle.cycle_id}" in report
    assert "jobs queued      : 0" in report
    assert f"jobs planned     : {cycle.jobs_planned} (dry run, not queued)" in report


def test_real_run_queues_what_the_dry_run_would_have(monkeypatch, project_tree):
    """Same tree, no dry run first: the enqueue path writes and counts.

    A second pass over the same tasks must not re-queue them (the queue's
    already-scheduled check keeps the cycle idempotent).
    """
    _patch_config(monkeypatch, _config([project_tree]))

    cycle = run_once(dry_run=False)

    assert cycle is not None
    assert cycle.jobs_planned == 0  # the dry-run counter, unused when enqueueing
    assert cycle.jobs_scheduled >= 1

    from autoschedule.scheduling.job_queue import get_job_queue

    queue = get_job_queue()
    queued = queue.get_jobs_by_status(JobStatus.DISCOVERED) + queue.get_jobs_by_status(
        JobStatus.BLOCKED
    )
    assert len(queued) == cycle.jobs_scheduled

    repeat = run_once(dry_run=False)
    assert repeat is not None
    assert repeat.jobs_scheduled == 0  # idempotent: already queued


def test_cli_reports_and_failed_cycles_exit_nonzero(monkeypatch, project_tree):
    _patch_config(monkeypatch, _config([project_tree]))

    assert main(["--dry-run"]) == 0
    assert main([]) == 0

    # status == "failed" must surface (exit 1), not pass silently: the cycle's
    # finally block used to overwrite "failed" with "completed".
    import datetime as _dt

    failed_cycle = SchedulerCycle(
        cycle_id="cycle_deadbeef00",
        started_at=_dt.datetime.now(),
        status="failed",
        errors=["boom"],
    )

    import autoschedule.run_cycle as run_cycle_mod

    monkeypatch.setattr(run_cycle_mod, "run_once", lambda dry_run=False: failed_cycle)
    assert main([]) == 1
