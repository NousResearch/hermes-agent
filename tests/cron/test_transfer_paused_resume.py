"""A job paused by a transfer (``pause_job(skip_missed=True)``) resumes at its next future run.

Its overdue occurrences belong to the computer it came from; an ordinary pause and resume keep an
overdue slot (``test_jobs.py::test_resume_keeps_slot_that_elapsed_while_paused_due``).
"""

from datetime import UTC, datetime, timedelta

import pytest

from cron.jobs import create_job, get_due_jobs, get_job, load_jobs, pause_job, resume_job, save_jobs


def test_a_copy_paused_by_a_transfer_resumes_at_its_next_future_run(hermes_home, fake_clock):
    """The occurrences a transferred copy missed while paused belong to the computer it came
    from: its first resume starts at the next future slot, and after that it is an ordinary job
    again (a later ordinary pause/resume keeps an overdue slot)."""
    hermes_home.set_timezone("UTC")
    now = fake_clock.freeze(datetime(2026, 9, 16, 17, 0, 0, tzinfo=UTC))
    job = create_job(prompt="daily pipeline", schedule="30 1 * * *", deliver="local")
    stored = load_jobs()
    slot = datetime(2026, 9, 16, 1, 30, 0, tzinfo=UTC).isoformat()
    next(r for r in stored if r["id"] == job["id"])["next_run_at"] = slot
    save_jobs(stored)
    pause_job(job["id"], reason="transfer", skip_missed=True)

    resumed = resume_job(job["id"])

    assert datetime.fromisoformat(resumed["next_run_at"]) > now
    assert job["id"] not in {j["id"] for j in get_due_jobs()}
    assert not get_job(job["id"]).get("skip_missed_on_resume")
    pause_job(job["id"])
    stored = load_jobs()
    next(r for r in stored if r["id"] == job["id"])["next_run_at"] = slot
    save_jobs(stored)
    assert resume_job(job["id"])["next_run_at"] == slot


def test_a_one_shot_paused_by_a_transfer_stays_paused_once_its_time_passed(hermes_home, fake_clock):
    """Even inside the one-shot grace window that an ordinary resume still fires in."""
    hermes_home.set_timezone("UTC")
    now = fake_clock.freeze(datetime(2026, 9, 16, 17, 0, 0, tzinfo=UTC))
    run_at = (now + timedelta(hours=1)).isoformat()
    copy = create_job(prompt="once", schedule=run_at, deliver="local", name="copy")
    own = create_job(prompt="once", schedule=run_at, deliver="local", name="own")
    pause_job(copy["id"], reason="transfer", skip_missed=True)
    pause_job(own["id"])
    fake_clock.freeze(now + timedelta(hours=1, seconds=30))

    with pytest.raises(ValueError, match="in the past"):
        resume_job(copy["id"])

    assert get_job(copy["id"])["state"] == "paused" and get_job(copy["id"])["paused_reason"] == "transfer"
    assert resume_job(own["id"])["next_run_at"] == run_at
