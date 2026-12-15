"""A manual job has no clock: it runs only when asked, as often as asked, and pause still
gates its event route. The runs go through the real claim + ``run_one_job`` body that webhook
``cron_job`` routes use (``execute_job_for_event``), with a ``no_agent`` script as the payload."""

import pytest

from cron import jobs
from tools.cronjob_tools import execute_job_for_event


@pytest.fixture
def manual_job(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "scripts").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    marker = tmp_path / "runs.log"
    (home / "scripts" / "count.sh").write_text(f"echo ran >> '{marker}'\necho ran\n", encoding="utf-8")
    job = jobs.create_job(None, "manual", name="on-demand", script="count.sh", no_agent=True)
    return job["id"], marker


def _due(job_id):
    return job_id in {j["id"] for j in jobs.get_due_jobs()}


def test_manual_job_runs_each_time_it_is_asked_and_never_by_clock(manual_job):
    job_id, marker = manual_job
    stored = jobs.get_job(job_id)
    assert stored["enabled"] and stored["next_run_at"] is None and not _due(job_id)

    for n in (1, 2):
        result = execute_job_for_event(job_id, "event context")
        assert result["claimed"] and result["success"], result
        assert marker.read_text().count("ran") == n
        after = jobs.get_job(job_id)
        assert after["enabled"] and after["state"] == "scheduled" and after["next_run_at"] is None
        assert not _due(job_id)  # no scheduled fire follows a manual run


def test_doctor_accepts_a_healthy_manual_job_and_a_spent_one_promises_no_run(manual_job):
    from hermes_cli.cron import _cron_doctor_issues_for_job, _next_run_row

    job_id, _marker = manual_job
    stored = jobs.get_job(job_id)
    assert not [i for i in _cron_doctor_issues_for_job(stored) if "next_run_at" in i]
    assert _next_run_row(stored) == ("Next run", "only when you run it (no clock)")

    jobs.update_job(job_id, {"repeat": {"times": 1, "completed": 0}})
    assert execute_job_for_event(job_id, "event context")["success"]
    spent = jobs.get_job(job_id)
    assert spent["state"] == "completed"
    assert _next_run_row(spent) == ("Next run", "none (run limit reached)")


def test_pause_blocks_the_event_route_and_resume_invents_no_due_run(manual_job):
    job_id, marker = manual_job
    jobs.pause_job(job_id)
    refused = execute_job_for_event(job_id, "event context")
    assert not refused["claimed"] and not marker.exists()

    resumed = jobs.resume_job(job_id)
    assert resumed["enabled"] and resumed["next_run_at"] is None and not _due(job_id)
    assert execute_job_for_event(job_id, "event context")["success"]
    assert marker.read_text().count("ran") == 1
