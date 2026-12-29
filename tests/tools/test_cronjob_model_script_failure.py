"""What the model reads about a failed cron script or monitor.

A job listing and a manual-run result reach the model, and through its reply a chat. A failed
script's stored error is its captured stderr and stdout, so those two places carry the runner's
fixed line and a pointer to the run log instead (#123264). The job record, ``hermes cron list``,
Desktop and the API (direct ``cronjob`` callers) keep the full text.
"""

import json

import pytest

import model_tools  # discovery registers cronjob_manage
from cron import jobs, scheduler
from cron.scheduler_failure_copy import source_failure_for_model
from hermes_constants import get_hermes_home
from tools.cronjob_tools import _latest_job_output_excerpt, _manual_run_completion, cronjob
from tools.registry import registry

CAPTURED = ("/srv/private/app.py", "zq-internal-TEST-0000", "partial rows 91c2", "Traceback")


def _script(name: str) -> str:
    scripts = get_hermes_home() / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / name).write_text(
        "import sys\n"
        "print('partial rows 91c2')\n"
        "sys.stderr.write('Traceback (most recent call last):\\n  File \"/srv/private/app.py\"\\n'\n"
        "                 'RuntimeError: key zq-internal-TEST-0000 refused\\n')\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    return name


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


def test_a_crashed_monitor_script_is_trimmed_the_same_way():
    _script("mon.py")
    job = jobs.create_job(prompt="summarise changes", schedule="every 1h", monitor_script="mon.py", deliver="local")
    early, _, _ = scheduler._apply_monitor_gate(job, job["id"], job["name"], None)
    assert early[0] is False and "zq-internal-TEST-0000" in early[3], early
    jobs.mark_job_run(job["id"], False, error=early[3])
    _assert_trimmed(_row(_model({"action": "list"}), job["id"])["last_error"], job["id"], "Script exited with code 3.")


def test_an_agent_failure_keeps_its_reason_and_a_local_run_keeps_its_output():
    """Only script and monitor runner failures are trimmed: the model still explains why an agent
    run failed (``last_error`` in listings is deliberate), and still relays a local job's output."""
    job = jobs.create_job(prompt="report", schedule="every 1h", deliver="local")
    reason = "RuntimeError: Connection error. Script exited with code 1 was mentioned by the model"
    jobs.mark_job_run(job["id"], False, error=reason)
    jobs.save_job_output(job["id"], "THE REPORT")
    assert _row(_model({"action": "list"}), job["id"])["last_error"] == reason
    done = _manual_run_completion({"success": False, "error": reason}, job["id"], "report", "local", 0.0)
    assert done["error"] == reason and f"FAILED — {reason}" in done["summary"], done
    assert "--- JOB OUTPUT ---\nTHE REPORT" in done["summary"], done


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
