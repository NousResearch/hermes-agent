"""Adaptive monitor observations and authored occurrences in an isolated cron store."""
from datetime import UTC, datetime
import subprocess
import sys

import pytest

from cron import executions, jobs, monitor, scheduler
from cron.scheduler_provider import InProcessCronScheduler
from tests.fixtures.child_env import hermes_child_env


@pytest.fixture
def clock(monkeypatch):
    def set_time(value):
        now = datetime.fromisoformat(value).replace(tzinfo=UTC)
        monkeypatch.setattr(jobs, "_hermes_now", lambda: now)

    set_time("2026-06-01T12:00")
    return set_time


def create(**kwargs):
    return jobs.create_job(
        prompt="Report changes",
        **({"schedule": "every 5m", "monitor_script": "observe.py",
            "monitor_backoff_max_minutes": 25, "repeat": 20} | kwargs),
    )


def observe(job_id, monkeypatch, output="baseline", *, ok=True, **claim_options):
    monkeypatch.setattr(monitor, "_run_monitor_source", lambda job: (ok, output))
    claimed = jobs.claim_job_for_fire(job_id, return_job=True, **claim_options)
    assert isinstance(claimed, dict)
    outcome = monitor.check_monitor(claimed)
    assert jobs.mark_job_run(job_id, outcome.ok, outcome.error)
    return outcome


def seed_hold(clock, monkeypatch, **kwargs):
    job_id = create(**kwargs)["id"]
    clock("2026-06-01T12:05")
    assert observe(job_id, monkeypatch).changed
    clock("2026-06-01T12:10")
    assert not observe(job_id, monkeypatch).changed
    return job_id


def test_doubling_and_cap_skip_slots_without_attempts(clock, monkeypatch):
    job_id = seed_hold(clock, monkeypatch)
    for skipped, eligible, interval in [
        ("12:15", "12:20", 10),
        ("12:25", "12:40", 20),
        ("12:45", "13:05", 25),
        ("13:10", "13:30", 25),
    ]:
        before = jobs.get_job(job_id)
        assert before["monitor_state"]["backoff_minutes"] == interval
        clock(f"2026-06-01T{skipped}")
        assert not jobs.get_due_jobs()
        after = jobs.get_job(job_id)
        assert not after.get("pending_slot")
        assert not after.get("fire_claim")
        assert after["repeat"] == before["repeat"]
        assert after["schedule"] == before["schedule"]
        assert executions.latest_execution(job_id) is None
        clock(f"2026-06-01T{eligible}")
        assert [job["id"] for job in jobs.get_due_jobs()] == [job_id]
        assert not observe(job_id, monkeypatch).changed


def test_hold_ends_at_pinned_local_midnight_and_ladder_restarts(clock, monkeypatch):
    clock("2026-06-02T03:30")
    job_id = create(timezone="America/New_York", schedule="*/5 * * * *")["id"]
    for instant in ("03:35", "03:40", "03:50"):
        clock(f"2026-06-02T{instant}")
        assert [job["id"] for job in jobs.get_due_jobs()] == [job_id]
        observe(job_id, monkeypatch)
    state = jobs.get_job(job_id)["monitor_state"]
    assert state["backoff_minutes"] == 20
    assert state["hold_until"] == "2026-06-02T00:00:00-04:00"

    clock("2026-06-02T04:00")
    assert [job["id"] for job in jobs.get_due_jobs()] == [job_id]
    observe(job_id, monkeypatch)
    assert jobs.get_job(job_id)["monitor_state"]["backoff_minutes"] == 10


@pytest.mark.parametrize("source_ok", [True, False])
def test_change_and_source_error_reset_backoff(clock, monkeypatch, source_ok):
    job_id = seed_hold(clock, monkeypatch)
    initial = jobs.get_job(job_id)["monitor_state"]["last_output_hash"]
    clock("2026-06-01T12:20")
    assert [job["id"] for job in jobs.get_due_jobs()] == [job_id]
    outcome = observe(job_id, monkeypatch, output="different", ok=source_ok)
    assert outcome.changed == source_ok
    state = jobs.get_job(job_id)["monitor_state"]
    assert "hold_until" not in state
    assert (state["last_output_hash"] != initial) == source_ok
    clock("2026-06-01T12:25")
    assert [job["id"] for job in jobs.get_due_jobs()] == [job_id]


@pytest.mark.parametrize("claim_options", [{"manual": True}, {"force": True}, {"queued": True}])
def test_manual_fire_bypasses_hold_without_consuming_due_slot(clock, monkeypatch, claim_options):
    job_id = seed_hold(clock, monkeypatch)
    before = jobs.get_job(job_id)
    clock("2026-06-01T12:15")
    if claim_options.get("queued"):
        jobs.trigger_job(job_id)
        claim_options = {}
    assert not observe(job_id, monkeypatch, **claim_options).changed
    after = jobs.get_job(job_id)
    assert after["next_run_at"] == before["next_run_at"]
    assert after["repeat"] == before["repeat"]
    assert after["monitor_state"] == before["monitor_state"]


def test_force_run_of_paused_monitor_does_not_consume_repeat(clock, monkeypatch):
    job_id = create(paused=True, repeat=1)["id"]
    before = jobs.get_job(job_id)
    assert before is not None
    assert before["next_run_at"] is None

    assert observe(job_id, monkeypatch, force=True).changed

    after = jobs.get_job(job_id)
    assert after is not None
    assert after["enabled"] is True
    assert after["repeat"]["completed"] == 0
    assert after["next_run_at"] == "2026-06-01T12:05:00+00:00"


def test_provider_claim_skips_held_occurrence_without_ledger_row(clock, monkeypatch):
    job_id = seed_hold(clock, monkeypatch)
    before = jobs.get_job(job_id)
    clock("2026-06-01T12:15")
    assert InProcessCronScheduler().claim_fire(job_id, occurrence=before["next_run_at"]) is None
    after = jobs.get_job(job_id)
    assert after["next_run_at"] == "2026-06-01T12:20:00+00:00"
    assert not after.get("pending_slot")
    assert not after.get("fire_claim")
    assert after["repeat"] == before["repeat"]
    assert executions.latest_execution(job_id) is None

    # The next authored slot is outside the hold, but an early callback is still held.
    clock("2026-06-01T12:16")
    assert InProcessCronScheduler().claim_fire(job_id) is None
    assert InProcessCronScheduler().claim_fire(job_id, occurrence=after["next_run_at"]) is None
    assert executions.latest_execution(job_id) is None
    assert jobs.get_job(job_id)["next_run_at"] == after["next_run_at"]


@pytest.mark.parametrize("kwargs", [
    {"monitor_script": None},
    {"schedule": "in 5m"},
    {"monitor_backoff_max_minutes": 4},
    {"monitor_backoff_max_minutes": 0},
    {"monitor_backoff_max_minutes": True},
    {"monitor_backoff_max_minutes": 5.0},
])
def test_invalid_backoff_create_is_atomic(clock, kwargs):
    with pytest.raises(ValueError, match="monitor_backoff_max_minutes"):
        create(**kwargs)
    assert jobs.list_jobs(include_disabled=True) == []


def test_invalid_edit_checks_effective_job(clock):
    job = create()
    with pytest.raises(ValueError, match="monitor_backoff_max_minutes"):
        jobs.update_job(job["id"], {"schedule": "every 30m"})
    assert jobs.get_job(job["id"])["schedule"] == job["schedule"]
    updated = jobs.update_job(job["id"], {"schedule": "in 5m", "monitor_backoff_max_minutes": None})
    assert updated["schedule"]["kind"] == "once"
    assert "monitor_backoff_max_minutes" not in updated


def test_hold_survives_a_fresh_scheduler_process(clock, monkeypatch):
    job_id = seed_hold(clock, monkeypatch)
    child = """
from datetime import datetime
from cron import jobs, executions
import sys

jobs._hermes_now = lambda: datetime.fromisoformat("2026-06-01T12:15:00+00:00")
assert jobs.get_due_jobs() == []
job = jobs.get_job(sys.argv[1])
assert job["next_run_at"] == "2026-06-01T12:20:00+00:00"
assert job["repeat"]["completed"] == 2
assert executions.latest_execution(job["id"]) is None
"""
    env = hermes_child_env(("PATH", "HOME", "HERMES_HOME", "TZ"))
    result = subprocess.run([sys.executable, "-c", child, job_id], env=env,
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr


def test_builtin_rechecks_hold_before_creating_execution(clock, monkeypatch):
    job_id = seed_hold(clock, monkeypatch)
    hold = jobs.get_job(job_id)["monitor_state"]
    base = {key: hold[key] for key in ("last_output_hash", "last_changed_at")}
    jobs.update_job(job_id, {"monitor_state": base})
    clock("2026-06-01T12:15")

    advance = scheduler.advance_next_runs

    def publish_hold_after_scan(job_ids):
        count = advance(job_ids)
        assert jobs.get_job(job_id)["pending_slot"]
        jobs.update_job(job_id, {"monitor_state": hold})
        return count

    with monkeypatch.context() as patch:
        patch.setattr(scheduler, "advance_next_runs", publish_hold_after_scan)
        assert scheduler.tick(verbose=False) == 0

    after = jobs.get_job(job_id)
    assert after["next_run_at"] == "2026-06-01T12:20:00+00:00"
    assert not after.get("pending_slot")
    assert not after.get("fire_claim")
    assert after["repeat"]["completed"] == 2
    assert executions.latest_execution(job_id) is None

    def run(job, **kwargs):
        assert job["_scheduled_instant"] == "2026-06-01T12:20:00+00:00"
        assert jobs.claim_job_for_fire(job_id) is False
        assert monitor.check_monitor(job).ok
        jobs.mark_job_run(job_id, True)
        executions.finish_execution(job["execution_id"], success=True)
        return True

    clock("2026-06-01T12:20")
    monkeypatch.setattr(scheduler, "run_one_job", run)
    assert scheduler.tick(verbose=False) == 1
    assert executions.latest_execution(job_id)["status"] == "completed"


@pytest.mark.parametrize("manual", [False, True])
def test_state_write_error_leaves_base_polling(clock, monkeypatch, manual):
    job_id = seed_hold(clock, monkeypatch)
    clock("2026-06-01T12:15" if manual else "2026-06-01T12:20")
    if not manual:
        assert [job["id"] for job in jobs.get_due_jobs()] == [job_id]
    claimed = jobs.claim_job_for_fire(job_id, manual=manual, return_job=True)
    assert isinstance(claimed, dict)

    def fail(_records):
        raise OSError("monitor state write failed")

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "save_jobs", fail)
        result = monitor.check_monitor(claimed)
    assert result.ok and not result.changed
    assert jobs.mark_job_run(job_id, True)

    clock("2026-06-01T12:15" if manual else "2026-06-01T12:25")
    assert [job["id"] for job in jobs.get_due_jobs()] == [job_id]


def test_distribution_preserves_cap_and_local_state(clock, monkeypatch):
    from cron.job_definition import import_job_definitions

    job_id = seed_hold(clock, monkeypatch)
    local = jobs.get_job(job_id)
    authored = {**local, "monitor_state": {"hold_until": "foreign"}, "next_run_at": "foreign"}
    import_job_definitions({job_id: authored}, paused_reason="Distributed")
    stored = jobs.get_job(job_id)
    assert stored["monitor_state"] == local["monitor_state"]
    assert stored["next_run_at"] == local["next_run_at"]
    assert stored["monitor_backoff_max_minutes"] == 25

    authored["monitor_backoff_max_minutes"] = 30
    import_job_definitions({job_id: authored}, paused_reason="Distributed")
    stored = jobs.get_job(job_id)
    assert stored["monitor_backoff_max_minutes"] == 30
    assert not stored["monitor_state"].get("hold_until")
    assert stored["next_run_at"] == local["next_run_at"]
