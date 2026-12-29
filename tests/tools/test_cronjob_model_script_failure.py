"""What the model reads about a failed cron script or monitor.

A job listing and a manual-run result reach the model, and through its reply a chat. A failed
script's stored error is its captured stderr and stdout, so those two places carry the runner's
fixed line and a pointer to the run log instead (#123264). The job record, ``hermes cron list``,
Desktop and the API (direct ``cronjob`` callers) keep the full text.
"""

import json
from unittest.mock import patch

import pytest

import model_tools  # discovery registers cronjob_manage
from agent.completion_notices.rendering import format_process_notification
from approval.context import _approval_session_key
from cron import jobs, scheduler
from cron.scheduler_failure_copy import source_failure_for_model
from hermes_constants import get_hermes_home
from terminal_backends.process_registry import process_registry
from tests.waiting import wait_until
from tools.cronjob_tools import _latest_job_output_excerpt, _manual_run_completion, cronjob
from tools.registry import registry

CAPTURED = ("/srv/private/app.py", "zq-internal-TEST-0000", "partial rows 91c2", "Traceback")
_CRASH = (
    "import sys\n"
    "print('partial rows 91c2')\n"
    "sys.stderr.write('Traceback (most recent call last):\\n  File \"/srv/private/app.py\"\\n'\n"
    "                 'RuntimeError: key zq-internal-TEST-0000 refused\\n')\n"
    "sys.exit(3)\n")


def _script(name: str, body: str = _CRASH) -> str:
    scripts = get_hermes_home() / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / name).write_text(body, encoding="utf-8")
    return name


def _background_run(job_id: str) -> str:
    """Start a manual run from a chat session's turn; the id of its completion."""
    token = _approval_session_key.set("agent:main:telegram:dm:4242")
    try:
        reply = _model({"action": "run", "job_id": job_id})
    finally:
        _approval_session_key.reset(token)
    assert reply["job"].get("execution_mode") == "background", reply
    return reply["job"]["delegation_id"]


def _completion_text(delegation_id: str) -> str:
    """The finished run's block as the model reads it."""
    def ours():
        try:
            evt = process_registry.completion_queue.get_nowait()
        except Exception:
            return None
        if evt.get("delegation_id") == delegation_id:
            return evt
        process_registry.completion_queue.put(evt)
        return None
    return format_process_notification(wait_until(ours, timeout=30, what="manual run completion"))


def _model(args: dict) -> dict:
    return json.loads(registry.dispatch("cronjob_manage", args))


def _row(payload: dict, job_id: str) -> dict:
    return next(j for j in payload["jobs"] if j["job_id"] == job_id)


def _assert_trimmed(text: str, job_id: str, head: str) -> None:
    assert not [part for part in CAPTURED if part in text], text
    assert head in text and f"`hermes cron runs {job_id}`" in text, text


def test_a_failed_script_run_and_its_listing_reach_the_model_without_the_captured_output():
    job = jobs.create_job(prompt="watch", schedule="every 1h", script=_script("boom.py"),
                          no_agent=True, deliver="local")
    job_id = job["id"]

    ran = _model({"action": "run", "job_id": job_id})["job"]
    assert ran["executed"] is True and ran["execution_success"] is False, ran
    _assert_trimmed(ran["execution_error"], job_id, "Script exited with code 3.")
    _assert_trimmed(ran["last_error"], job_id, "Script exited with code 3.")
    _assert_trimmed(_row(_model({"action": "list"}), job_id)["last_error"], job_id, "Script exited with code 3.")
    paused = _model({"action": "pause", "job_id": job_id})["job"]
    _assert_trimmed(paused["last_error"], job_id, "Script exited with code 3.")

    # The operator's surfaces keep the reason: the stored record and a direct ``cronjob`` call.
    stored = jobs.get_job(job_id)["last_error"]
    assert all(part in stored for part in CAPTURED), stored
    assert _row(json.loads(cronjob(action="list", include_disabled=True)), job_id)["last_error"] == stored


def test_a_finished_manual_run_reports_a_failed_script_without_its_output_file():
    job = jobs.create_job(prompt="watch", schedule="every 1h", script=_script("boom.py"),
                          no_agent=True, deliver="local")
    job_id = job["id"]
    claimed = jobs.claim_job_for_fire(job_id, manual=True, return_job=True)
    scheduler.run_one_job(claimed)
    stored = jobs.get_job(job_id)["last_error"]
    assert all(part in (_latest_job_output_excerpt(job_id) or "") for part in CAPTURED)

    done = _manual_run_completion({"success": False, "error": stored}, job_id, "watch", "local", 0.0)
    assert done["status"] == "error" and "JOB OUTPUT" not in done["summary"], done
    _assert_trimmed(done["summary"], job_id, "FAILED — Script exited with code 3.")
    _assert_trimmed(done["error"], job_id, "Script exited with code 3.")


def test_a_background_run_cancelled_after_a_failed_one_does_not_quote_the_failed_runs_file():
    """A cancelled run saves no file, so the newest one is the earlier failed run's."""
    job = jobs.create_job(prompt="watch", schedule="every 1h", script=_script("boom.py"),
                          no_agent=True, deliver="local")
    job_id = job["id"]
    assert _model({"action": "run", "job_id": job_id})["job"]["execution_success"] is False
    started = get_hermes_home() / "started.flag"
    _script("boom.py", f"import threading\nopen({str(started)!r}, 'w').close()\nthreading.Event().wait(60)\n")
    delegation_id = _background_run(job_id)
    wait_until(started.exists, timeout=30, what="script started")
    assert _model({"action": "cancel", "job_id": job_id})["cancelled"] is True
    text = _completion_text(delegation_id)
    assert "FAILED" in text and not [part for part in CAPTURED if part in text], text


def test_a_crashed_monitor_script_is_trimmed_the_same_way():
    _script("mon.py")
    job = jobs.create_job(prompt="summarise changes", schedule="every 1h", monitor_script="mon.py", deliver="local")
    early, _, _ = scheduler._apply_monitor_gate(job, job["id"], job["name"], None)
    assert early[0] is False and "zq-internal-TEST-0000" in early[3], early
    jobs.mark_job_run(job["id"], False, error=early[3])
    jobs.save_job_output(job["id"], early[1])
    _assert_trimmed(_row(_model({"action": "list"}), job["id"])["last_error"], job["id"], "Script exited with code 3.")
    done = _manual_run_completion({"success": False, "error": "cancelled on request"}, job["id"], "m", "local", 0.0)
    assert "JOB OUTPUT" not in done["summary"] and "zq-internal-TEST-0000" not in done["summary"], done


def test_an_agents_own_failure_report_keeps_its_text_and_its_output():
    """Only script and monitor runner failures are trimmed. An agent that reports its own failure
    has its prose stored in the same field; it stays whole even when it opens like the runner's
    line, and the model still gets the run's output (``last_error`` in listings is deliberate)."""
    job = jobs.create_job(prompt="run the nightly backup and report", schedule="every 1h", deliver="local")
    reason = ("Script exited with code 2 in the backup subagent: the target volume is full. "
              "3 of 9 databases were not copied; free 40 GB on /backup and re-run.")
    final = f"[CRON_FAILURE]\n{reason}"
    with patch("cron.scheduler.run_job", return_value=(True, f"# Cron Job\n\n## Response\n\n{final}\n", final, None)):
        ran = _model({"action": "run", "job_id": job["id"]})["job"]
        text = _completion_text(_background_run(job["id"]))
    assert jobs.get_job(job["id"])["last_error"] == reason
    assert ran["last_error"] == reason and ran["execution_error"] == reason, ran
    assert _row(_model({"action": "list"}), job["id"])["last_error"] == reason
    assert f"FAILED — {reason}" in text and "--- JOB OUTPUT ---" in text, text


@pytest.mark.parametrize("stored, head", [
    ("Script timed out after 30s: /h/.hermes/scripts/a b --token zq-internal-TEST-0000", "Script timed out after 30s."),
    ("Script execution failed: [Errno 8] Exec format error: 'zq-internal-TEST-0000'", "did not finish successfully."),
    ("monitor_url fetch failed: 403 for https://u:zq-internal-TEST-0000@example.test/x", "did not finish successfully."),
    ("Script not found: /h/.hermes/scripts/x.py. Cron scripts are looked up only here.", "Script not found: /h/.hermes/scripts/x.py."),
    ("Interpreter not found: zq-internal-TEST-0000", "Interpreter not found."),
])
def test_every_runner_shape_keeps_only_its_vetted_line(stored, head):
    short = source_failure_for_model("ab12cd34", stored)
    assert short is not None and head in short, short
    assert "zq-internal-TEST-0000" not in short and "`hermes cron runs ab12cd34`" in short, short
