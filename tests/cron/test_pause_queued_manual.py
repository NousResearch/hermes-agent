"""Pause must discard unclaimed run-now intent without losing its schedule."""
from datetime import UTC, datetime, timedelta

from cron.jobs import (
    claim_job_for_fire,
    create_job,
    get_due_jobs,
    get_job,
    pause_job,
    resume_job,
    trigger_job,
)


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


def test_scheduler_auto_pause_also_discards_a_queued_run_now(hermes_home, fake_clock):
    """scheduler_prompt._block_and_pause_job (unrunnable job) pauses through pause_job with a
    reason; pin that this auto-pause discards the unclaimed run-now too — an unrunnable job
    cannot execute it, and preserving the "now" stamp would fire it stale on resume."""
    hermes_home.set_timezone("UTC")
    now = fake_clock.freeze(datetime(2026, 12, 13, 12, 0, tzinfo=UTC))
    job = create_job(prompt="test", schedule="every 1h", deliver="local")
    original_slot = job["next_run_at"]
    trigger_job(job["id"], extra_prompt="queued")
    pause_job(job["id"], "Auto-paused by scheduler: unrunnable job")
    paused = get_job(job["id"])
    assert paused["paused_reason"] == "Auto-paused by scheduler: unrunnable job"
    assert paused["next_run_at"] == original_slot
    assert not paused.get("manual_run_at")
    assert not paused.get("manual_run_prompt")
    fake_clock.freeze(now + timedelta(minutes=5))
    resume_job(job["id"])
    assert get_due_jobs() == []


def test_scheduled_claim_consumes_residue_of_a_crashed_manual_fire(hermes_home, fake_clock):
    """A claimed extra fire whose process died before mark_job_run leaves manual_run_at and
    manual_run_prompt on the record — pause cannot clear them because it cannot tell a crash
    from an in-flight run. The next SCHEDULED claim must consume the residue instead of
    injecting the stale prompt; the hole predates the pause fix and survives pause/resume."""
    hermes_home.set_timezone("UTC")
    now = fake_clock.freeze(datetime(2026, 12, 13, 12, 0, tzinfo=UTC))
    job = create_job(prompt="test", schedule="every 1h", deliver="local")
    slot = job["next_run_at"]
    trigger_job(job["id"], extra_prompt="stale prompt")
    claimed = claim_job_for_fire(job["id"], return_job=True)  # the ticker claims the run-now
    assert isinstance(claimed, dict)
    residue = get_job(job["id"])
    assert residue["next_run_at"] == slot  # the claim restored the slot before the run
    assert residue["manual_run_prompt"] == "stale prompt"
    # Crash window: pause + resume across it, then the elapsed slot fires as scheduled.
    pause_job(job["id"])
    fake_clock.freeze(now + timedelta(hours=2, minutes=5))
    resume_job(job["id"])
    assert [d["id"] for d in get_due_jobs()] == [job["id"]]
    fired = claim_job_for_fire(job["id"], return_job=True)
    assert isinstance(fired, dict)
    assert "manual_run_at" not in fired
    assert "manual_run_prompt" not in fired
    assert get_job(job["id"]).get("manual_run_prompt") is None


def test_scheduled_claim_consumes_residue_without_any_pause(hermes_home, fake_clock):
    """Same residue with no pause involved: crash after claim, the restored slot passes, the
    ticker fires the scheduled occurrence — the stale prompt must not ride along."""
    hermes_home.set_timezone("UTC")
    now = fake_clock.freeze(datetime(2026, 12, 13, 12, 0, tzinfo=UTC))
    job = create_job(prompt="test", schedule="every 1h", deliver="local")
    trigger_job(job["id"], extra_prompt="stale prompt")
    assert isinstance(claim_job_for_fire(job["id"], return_job=True), dict)  # claimed, then crash
    fake_clock.freeze(now + timedelta(hours=1, minutes=5))  # the restored slot is now past
    assert [d["id"] for d in get_due_jobs()] == [job["id"]]
    fired = claim_job_for_fire(job["id"], return_job=True)
    assert isinstance(fired, dict)
    assert "manual_run_prompt" not in fired
    assert "manual_run_at" not in fired
