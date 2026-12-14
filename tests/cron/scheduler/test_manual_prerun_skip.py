"""A successful pre-run gate is not a successful agent execution."""

import json
from unittest.mock import patch

import pytest

from cron.executions import latest_execution
from cron.jobs import create_job
from hermes_cli.cron import _run_outcome
from hermes_constants import get_hermes_home
from tools.cronjob_tools import _manual_run_completion, cronjob


@pytest.mark.parametrize(("script", "reason"), [
    ("", "empty_prerun_output"),
    ('print(\'{"wakeAgent": false}\')\n', "prerun_wake_gate"),
])
def test_manual_run_reports_prerun_skip_without_starting_agent(cron_owner, script, reason):
    scripts = get_hermes_home() / "scripts"
    scripts.mkdir(exist_ok=True)
    (scripts / "check.py").write_text(script, encoding="utf-8")
    job = create_job(
        "Write a report", "every 5m", name="gate check", deliver="local", script="check.py"
    )

    with patch("run_agent.AIAgent") as agent, patch(
        "gateway.session_context.async_delivery_supported", return_value=False
    ):
        result = json.loads(cronjob(action="run", job_id=job["id"], prompt="Include yesterday"))
    agent.assert_not_called()
    assert result["success"]
    assert result["job"]["executed"]
    assert result["job"]["agent_skip_reason"] == reason
    assert "Agent skipped:" in _run_outcome(result["job"])
    execution = latest_execution(job["id"])
    assert execution["status"] == "completed"
    assert execution["agent_skip_reason"] == reason
    assert execution["delivery_outcome"] == "suppressed"


def test_background_completion_describes_skipped_agent_not_delivered_output():
    with patch("tools.cronjob_tools.get_job", return_value={}), patch(
        "tools.cronjob_tools._latest_job_output_excerpt", return_value="OLD REPORT"
    ):
        completion = _manual_run_completion(
            {"success": True, "agent_skip_reason": "empty_prerun_output"},
            "job-1", "report", "telegram:123", 0,
        )
    assert completion["agent_skip_reason"] == "empty_prerun_output"
    assert "additional instructions were not processed" in completion["summary"]
    assert "delivered there" not in completion["summary"]
    assert "OLD REPORT" not in completion["summary"]
