"""Pause must discard unclaimed run-now intent without losing its schedule."""
from datetime import UTC, datetime, timedelta

from cron.jobs import create_job, get_due_jobs, get_job, pause_job, resume_job, trigger_job


def test_pause_cancels_queued_manual_and_restores_recurring_slot(hermes_home, fake_clock):
    hermes_home.set_timezone("UTC")
    now = fake_clock.freeze(datetime(2026, 12, 12, 12, 0, tzinfo=UTC))
    job = create_job(prompt="test", schedule="every 1h", deliver="local")
    original_slot = job["next_run_at"]
    trigger_job(job["id"], extra_prompt="stale")
    pause_job(job["id"])
    paused = get_job(job["id"])
    assert paused["next_run_at"] == original_slot
    assert not paused.get("manual_run_at")
    assert not paused.get("manual_run_restore_at")
    assert not paused.get("manual_run_prompt")
    fake_clock.freeze(now + timedelta(minutes=5))
    resume_job(job["id"])
    assert get_due_jobs() == []


def test_pause_cancels_queued_manual_and_preserves_oneshot(hermes_home, fake_clock):
    hermes_home.set_timezone("UTC")
    now = fake_clock.freeze(datetime(2026, 12, 12, 12, 0, tzinfo=UTC))
    job = create_job(prompt="test", schedule="in 30m", deliver="local")
    original_slot = job["next_run_at"]
    trigger_job(job["id"], extra_prompt="stale")
    pause_job(job["id"])
    paused = get_job(job["id"])
    assert paused["next_run_at"] == original_slot
    assert not paused.get("manual_run_at")
    assert not paused.get("manual_run_restore_at")
    assert not paused.get("manual_run_prompt")
    fake_clock.freeze(now + timedelta(minutes=5))
    resume_job(job["id"])
    assert get_due_jobs() == []
