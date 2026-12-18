"""A successful pre-run gate is not a successful agent execution."""

import json
from queue import Queue
from unittest.mock import patch

import pytest

from agent.completion_notices.rendering import format_process_notification
from cron import scheduler
from cron.executions import latest_execution
from cron.jobs import create_job, get_cron_output_dir, mark_job_run
from hermes_cli.cron import _run_outcome
from hermes_constants import get_hermes_home
from terminal_backends.process_registry import process_registry
from tools.cronjob_tools import cronjob


@pytest.mark.parametrize(
    ("script", "reason"),
    [
        ("", "empty_prerun_output"),
        ("print('{\"wakeAgent\": false}')\n", "prerun_wake_gate"),
    ],
)
def test_manual_run_reports_prerun_skip_without_starting_agent(
    cron_owner, script, reason
):
    scripts = get_hermes_home() / "scripts"
    scripts.mkdir(exist_ok=True)
    (scripts / "check.py").write_text(script, encoding="utf-8")
    job = create_job(
        "Write a report",
        "every 5m",
        name="gate check",
        deliver="local",
        script="check.py",
    )

    with (
        patch("run_agent.AIAgent") as agent,
        patch("gateway.session_context.async_delivery_supported", return_value=False),
    ):
        result = json.loads(
            cronjob(action="run", job_id=job["id"], prompt="Include yesterday")
        )
    agent.assert_not_called()
    assert result["success"]
    assert result["job"]["executed"]
    assert result["job"]["agent_skip_reason"] == reason
    assert "Agent skipped:" in _run_outcome(result["job"])
    execution = latest_execution(job["id"])
    assert execution["status"] == "completed"
    assert execution["agent_skip_reason"] == reason
    assert execution["delivery_outcome"] == "suppressed"


@pytest.mark.parametrize(
    ("script", "reason", "deliver"),
    [
        ("", "empty_prerun_output", "local"),
        ("print('{\"wakeAgent\": false}')\n", "prerun_wake_gate", "telegram:123"),
    ],
)
def test_background_skip_reaches_parent_without_stale_output(
    cron_owner, monkeypatch, script, reason, deliver
):
    scripts = get_hermes_home() / "scripts"
    scripts.mkdir(exist_ok=True)
    (scripts / "check.py").write_text(script, encoding="utf-8")
    job = create_job(
        "Write a report",
        "every 5m",
        name="gate check",
        deliver=deliver,
        script="check.py",
    )
    output = get_cron_output_dir() / job["id"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "previous.md").write_text("OLD REPORT", encoding="utf-8")

    if deliver == "local":
        release = scheduler.release_running_job

        def release_then_update(job_id, **kwargs):
            release(job_id, **kwargs)
            # Simulate another fire moving the job view just after our run released its slot.
            assert mark_job_run(job_id, False, "later run failed")

        monkeypatch.setattr(scheduler, "release_running_job", release_then_update)

    queue = Queue()
    monkeypatch.setattr(process_registry, "completion_queue", queue)
    monkeypatch.setattr(
        "gateway.session_context.async_delivery_supported", lambda: True
    )
    with patch("run_agent.AIAgent") as agent:
        handle = json.loads(
            cronjob(
                action="run",
                job_id=job["id"],
                prompt="Include yesterday",
                session_id="parent",
            )
        )
        event = queue.get(timeout=10)
        agent.assert_not_called()

    assert event["delegation_id"] == handle["job"]["delegation_id"]
    assert event["parent_session_id"] == "parent"
    assert event["status"] == "completed"
    assert event["agent_skip_reason"] == reason
    assert "additional instructions were not processed" in event["summary"]
    assert "delivered there" not in event["summary"]
    assert "OLD REPORT" not in event["summary"]
    rendered = format_process_notification(event)
    assert rendered and f"Agent skip reason: {reason}" in rendered
    assert "executed in its own fresh cron session" not in rendered
