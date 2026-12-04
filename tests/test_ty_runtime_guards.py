"""Regression tests for runtime TypeErrors uncovered by ty static analysis."""

from __future__ import annotations

import batch_runner
from gateway.run_shutdown import GatewayShutdownMixin
from hermes_cli.kanban_db import Task, task_age
from hermes_cli.local_runtime.estimator import HardwareBudget
from hermes_cli.local_runtime.hardware import usable_beside_prompt_cache


def test_batch_runner_list_distributions_does_not_call_bool(capsys) -> None:
    """`--list_distributions` previously called the bool flag instead of the imported helper."""
    batch_runner.main(list_distributions=True)
    out = capsys.readouterr().out
    assert "Available Toolset Distributions" in out


def test_kanban_task_age_handles_missing_start_and_created_timestamps() -> None:
    """`task_age` must return None rather than raising TypeError when only completed_at is set."""
    task = Task(
        id="t1",
        title="done",
        body=None,
        assignee=None,
        status="done",
        priority=0,
        created_by=None,
        created_at=None,
        started_at=None,
        completed_at=1_700_000_000,
        workspace_kind="none",
        workspace_path=None,
        claim_lock=None,
        claim_expires=None,
        tenant=None,
    )
    ages = task_age(task)
    assert ages == {
        "created_age_seconds": None,
        "started_age_seconds": None,
        "time_to_complete_seconds": None,
    }


def test_stop_context_elapsed_returns_zero_before_start() -> None:
    """`_StopContext.elapsed()` returns 0.0 when `started_at` has not been stamped yet."""
    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    assert ctx.elapsed() == 0.0


def test_usable_beside_prompt_cache_handles_unknown_commit_room() -> None:
    """`usable_beside_prompt_cache` falls back to usable_vram_bytes when commit_room_bytes is None."""
    budget = HardwareBudget(
        usable_vram_bytes=8 * 1024**3,
        total_device_bytes=16 * 1024**3,
        ram_available_bytes=32 * 1024**3,
        commit_room_bytes=None,
    )
    assert usable_beside_prompt_cache(budget) == 8 * 1024**3
