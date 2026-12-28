"""A job paused by a transfer (``pause_job(skip_missed=True)``) resumes at its next future run.

Its overdue occurrences belong to the computer it came from; an ordinary pause and resume keep an
overdue slot (``test_jobs.py::test_resume_keeps_slot_that_elapsed_while_paused_due``).
"""

from datetime import UTC, datetime, timedelta

import pytest

from cron.jobs import (
    claim_job_for_fire, create_job, get_due_jobs, get_job, load_jobs, pause_job, resume_job, save_jobs,
    trigger_job,
)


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


def _failed_long_ago(hermes_home, witness):
    """A script-only interval routine whose last run, 30 hours ago, failed."""
    (hermes_home / "scripts").mkdir(exist_ok=True)
    (hermes_home / "scripts/probe.sh").write_text(f"printf 'fired\\n' >> '{witness}'\n")
    job = create_job("Watch.", "every 1h", name="Watch", no_agent=True, script="probe.sh")
    rows = load_jobs()
    next(r for r in rows if r["id"] == job["id"]).update(
        last_status="error", last_error="boom", last_run_at=(datetime.now(UTC) - timedelta(hours=30)).isoformat())
    save_jobs(rows)
    return job


def _fired(witness) -> int:
    return len(witness.read_text().splitlines()) if witness.exists() else 0


@pytest.mark.usefixtures("cleanup_cron_pools")
def test_a_transfer_paused_copy_with_an_old_failed_run_waits_for_its_next_run(hermes_home, tmp_path):
    """The old failure happened on the other computer: the stale-error re-arm counts from the
    resume, so the first tick does not run the copy, and its error history stays visible."""
    from cron.scheduler import tick
    witness = tmp_path / "fired.txt"
    job = _failed_long_ago(hermes_home, witness)
    pause_job(job["id"], reason="transfer", skip_missed=True)
    resumed = resume_job(job["id"])

    tick(verbose=False, headless=True)

    assert _fired(witness) == 0
    stored = get_job(job["id"])
    assert stored["next_run_at"] == resumed["next_run_at"]
    assert datetime.fromisoformat(stored["next_run_at"]) > datetime.now(UTC)
    assert stored["last_status"] == "error"


@pytest.mark.usefixtures("cleanup_cron_pools")
def test_a_later_stale_error_on_the_resumed_copy_is_still_re_armed(hermes_home, tmp_path):
    """The recovery keeps working: a run after the resume that failed and then sat for longer than
    its cadence is re-armed and runs, as for any job."""
    from cron.scheduler import tick
    witness = tmp_path / "fired.txt"
    job = _failed_long_ago(hermes_home, witness)
    pause_job(job["id"], reason="transfer", skip_missed=True)
    resume_job(job["id"])
    now = datetime.now(UTC)
    rows = load_jobs()
    next(r for r in rows if r["id"] == job["id"]).update(
        skip_missed_resumed_at=(now - timedelta(hours=6)).isoformat(),
        last_run_at=(now - timedelta(hours=5)).isoformat(), last_status="error",
        next_run_at=(now + timedelta(hours=20)).isoformat())
    save_jobs(rows)

    tick(verbose=False, headless=True)

    assert _fired(witness) == 1


@pytest.mark.usefixtures("cleanup_cron_pools")
def test_a_fresh_error_long_after_the_resume_waits_for_its_next_run(hermes_home, tmp_path):
    """Staleness counts from the LATER of the resume and the last run: a copy resumed long ago
    whose own run just failed is retrying on schedule, not stuck, so it is not re-armed early."""
    from cron.scheduler import tick
    witness = tmp_path / "fired.txt"
    job = _failed_long_ago(hermes_home, witness)
    pause_job(job["id"], reason="transfer", skip_missed=True)
    resume_job(job["id"])
    now = datetime.now(UTC)
    rows = load_jobs()
    next(r for r in rows if r["id"] == job["id"]).update(
        skip_missed_resumed_at=(now - timedelta(hours=30)).isoformat(),
        last_run_at=(now - timedelta(minutes=10)).isoformat(), last_status="error",
        next_run_at=(now + timedelta(minutes=50)).isoformat())
    save_jobs(rows)

    tick(verbose=False, headless=True)

    assert _fired(witness) == 0


@pytest.mark.parametrize("run_now", [
    lambda job_id: trigger_job(job_id),
    lambda job_id: claim_job_for_fire(job_id, force=True),
], ids=["trigger", "forced-claim"])
def test_running_a_transfer_paused_copy_makes_its_later_resume_ordinary(hermes_home, fake_clock, run_now):
    """Run now (or a forced fire) makes the copy runnable and clears the transfer's marker, so a
    later ordinary pause and resume keeps an overdue slot instead of skipping it."""
    hermes_home.set_timezone("UTC")
    fake_clock.freeze(datetime(2026, 9, 16, 17, 0, 0, tzinfo=UTC))
    job = create_job(prompt="daily pipeline", schedule="30 1 * * *", deliver="local")
    pause_job(job["id"], reason="transfer", skip_missed=True)
    assert run_now(job["id"])
    pause_job(job["id"])
    slot = datetime(2026, 9, 16, 1, 30, 0, tzinfo=UTC).isoformat()
    stored = load_jobs()
    next(r for r in stored if r["id"] == job["id"])["next_run_at"] = slot
    save_jobs(stored)

    assert resume_job(job["id"])["next_run_at"] == slot
