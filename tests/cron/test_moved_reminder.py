"""A one-time reminder given another time is a new occurrence: whatever the old one did must not use it up."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

from cron import jobs, scheduler


@pytest.fixture()
def clock(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    state = {"now": datetime.fromisoformat("2026-10-28T09:00:00-07:00")}
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: state["now"])
    return state


def _due_reminder(clock, schedule="in 10m"):
    job_id = jobs.create_job("remind me", schedule, name="reminder")["id"]
    clock["now"] += timedelta(minutes=10, seconds=5)
    assert [job["id"] for job in jobs.get_due_jobs()] == [job_id]
    return job_id


def _run(job_id, during=lambda: None):
    claimed = jobs.claim_job_for_fire(job_id, return_job=True)
    assert isinstance(claimed, dict) and jobs.claim_dispatch(job_id)
    during()
    assert jobs.mark_job_run(job_id, True, expected_fire_owner=claimed["fire_claim"]["by"])


def _fires_once_after(clock, job_id, **wait):
    assert jobs.get_due_jobs() == []
    clock["now"] += timedelta(**wait)
    assert [job["id"] for job in jobs.get_due_jobs()] == [job_id]
    _run(job_id)
    assert jobs.get_job(job_id)["state"] == "completed"
    assert jobs.get_due_jobs() == []


@pytest.mark.parametrize("ends", [True, False], ids=["run ends", "process dies mid-run"])
def test_reminder_moved_while_running_fires_at_the_new_time(clock, ends):
    job_id = _due_reminder(clock)
    if ends:
        _run(job_id, during=lambda: jobs.update_job(job_id, {"schedule": "in 3h"}))
    else:
        jobs.claim_job_for_fire(job_id)
        jobs.claim_dispatch(job_id)
        jobs.update_job(job_id, {"schedule": "in 3h"})
    _fires_once_after(clock, job_id, hours=3, seconds=5)


def test_reminder_paused_then_moved_while_running_fires_after_resume(clock):
    job_id = _due_reminder(clock)

    def pause_and_move():
        jobs.pause_job(job_id)
        jobs.update_job(job_id, {"schedule": "in 6h"})

    _run(job_id, during=pause_and_move)
    assert jobs.get_job(job_id)["state"] == "paused"
    jobs.resume_job(job_id)
    _fires_once_after(clock, job_id, hours=6, seconds=5)


def test_saving_the_same_time_while_running_does_not_run_it_again(clock):
    job_id = _due_reminder(clock)
    same = jobs.get_job(job_id)["schedule"]["run_at"]
    _run(job_id, during=lambda: jobs.update_job(job_id, {"schedule": same, "prompt": "new words"}))
    assert jobs.get_job(job_id)["state"] == "completed"
    assert jobs.get_due_jobs() == []


def test_run_now_while_the_reminder_runs_does_not_deliver_it_twice(clock):
    job_id = _due_reminder(clock)
    _run(job_id, during=lambda: jobs.trigger_job(job_id))
    assert jobs.get_job(job_id)["state"] == "completed" and jobs.get_due_jobs() == []


def test_saving_the_same_time_during_an_overdue_run_now_does_not_run_it_again(clock):
    job_id = _due_reminder(clock)
    same = jobs.get_job(job_id)["schedule"]["run_at"]
    jobs.trigger_job(job_id)
    _run(job_id, during=lambda: jobs.update_job(job_id, {"schedule": same}))
    assert jobs.get_job(job_id)["state"] == "completed" and jobs.get_due_jobs() == []


def test_reminder_moved_while_waiting_for_a_worker_does_not_start_early(clock, monkeypatch):
    job_id = _due_reminder(clock)
    due = dict(jobs.get_job(job_id), _scheduled_instant=jobs.get_job(job_id)["next_run_at"], execution_id="x")
    jobs.update_job(job_id, {"schedule": "in 3h"})
    ran = []
    monkeypatch.setattr(scheduler, "run_one_job", lambda job, **kw: ran.append(job["id"]))
    with ThreadPoolExecutor(1) as pool:
        pool.submit(scheduler._process_due_job, due, None, None, False).result(timeout=20)
    assert ran == []
    _fires_once_after(clock, job_id, hours=3, seconds=5)


def test_recurring_job_turned_into_a_reminder_fires(clock):
    job_id = _due_reminder(clock, "every 10m")
    _run(job_id)
    jobs.update_job(job_id, {"schedule": "in 3h"})
    _fires_once_after(clock, job_id, hours=3, seconds=5)
