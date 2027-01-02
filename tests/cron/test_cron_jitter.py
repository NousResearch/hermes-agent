"""Per-job ``jitter_seconds``: a cron slot starts a fixed 0..N seconds late, deterministically."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from cron import jobs_time


@pytest.fixture
def hermes_env(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "cron").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    import importlib

    import cron.jobs
    importlib.reload(cron.jobs)
    import cron.scheduler
    importlib.reload(cron.scheduler)
    return home


# -- validation ----------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [None, "", "  ", 0, "0"])
def test_empty_or_zero_means_no_jitter(value):
    assert jobs_time.normalize_jitter_seconds(value) is None


@pytest.mark.parametrize("value, expected", [(1, 1), ("120", 120), (3600, 3600), (300.0, 300)])
def test_whole_seconds_are_accepted(value, expected):
    assert jobs_time.normalize_jitter_seconds(value) == expected


@pytest.mark.parametrize("value", [3601, -1, "-5", "5m", 1.5, True, [], "abc"])
def test_invalid_values_are_rejected(value):
    with pytest.raises(ValueError, match="jitter_seconds"):
        jobs_time.normalize_jitter_seconds(value)


# -- storage -------------------------------------------------------------------------------------

def test_create_stores_jitter_and_omits_it_when_unset(hermes_env):
    from cron.jobs import create_job, get_job

    with_jitter = create_job(prompt="digest", schedule="0 9 * * *", jitter_seconds=300)
    without = create_job(prompt="digest", schedule="0 9 * * *")

    assert get_job(with_jitter["id"])["jitter_seconds"] == 300
    assert "jitter_seconds" not in get_job(without["id"])


def test_create_rejects_an_invalid_jitter(hermes_env):
    from cron.jobs import create_job, load_jobs

    with pytest.raises(ValueError, match="jitter_seconds"):
        create_job(prompt="digest", schedule="0 9 * * *", jitter_seconds=7200)
    assert load_jobs() == []


def test_update_sets_and_clears_jitter(hermes_env):
    from cron.jobs import create_job, get_job, update_job

    job = create_job(prompt="digest", schedule="0 9 * * *")
    update_job(job["id"], {"jitter_seconds": "90"})
    assert get_job(job["id"])["jitter_seconds"] == 90

    update_job(job["id"], {"jitter_seconds": 0})
    assert "jitter_seconds" not in get_job(job["id"])


def test_cronjob_tool_create_and_update(hermes_env):
    import json

    from cron.jobs import get_job
    from tools.cronjob_tools import cronjob

    created = json.loads(cronjob(action="create", prompt="digest", schedule="0 9 * * *", jitter_seconds=120))
    job_id = created["job_id"]
    assert get_job(job_id)["jitter_seconds"] == 120

    json.loads(cronjob(action="update", job_id=job_id, jitter_seconds=0))
    assert "jitter_seconds" not in get_job(job_id)


# -- the spread ----------------------------------------------------------------------------------

SLOT = datetime(2026, 12, 17, 9, 0, tzinfo=UTC)


def _clock(monkeypatch, start):
    import cron.jobs

    clock = {"now": start}
    monkeypatch.setattr(cron.jobs, "_hermes_now", lambda: clock["now"])
    return clock


def _restart():
    """Fresh module state over the same store, as after a gateway restart."""
    import importlib

    import cron.jobs
    import cron.occurrences
    importlib.reload(cron.occurrences)
    return importlib.reload(cron.jobs)


def test_a_synchronized_slot_spreads_late_only_with_offsets_stable_across_restart(hermes_env, monkeypatch):
    from cron import jobs
    from cron.occurrences import spread_offset_seconds

    clock = _clock(monkeypatch, SLOT - timedelta(minutes=2))
    fleet = [jobs.create_job(prompt=f"digest {i}", schedule="0 9 * * *", timezone="UTC", jitter_seconds=300)
             for i in range(8)]
    offsets = {j["id"]: spread_offset_seconds(jobs.get_job(j["id"]), SLOT.isoformat()) for j in fleet}
    assert all(0 <= o <= 300 for o in offsets.values()) and len(set(offsets.values())) > 1

    jobs = _restart()
    monkeypatch.setattr(jobs, "_hermes_now", lambda: clock["now"])
    from cron.occurrences import spread_offset_seconds as after_restart
    assert {jid: after_restart(jobs.get_job(jid), SLOT.isoformat()) for jid in offsets} == offsets

    fired: dict[str, list[int]] = {}
    for step in range(-15, 331, 15):
        clock["now"] = SLOT + timedelta(seconds=step)
        for job in jobs.get_due_jobs():
            fired.setdefault(job["id"], []).append(step)
            assert job["_scheduled_instant"] == SLOT.isoformat()  # nominal identity kept
            assert job["last_dispatch"]["kind"] == "on_time"
            assert jobs.claim_job_for_fire(job["id"])
            jobs.mark_job_run(job["id"], True)
    # One claim per nominal slot, never early, at most one tick after its own offset.
    assert set(fired) == set(offsets)
    for jid, steps in fired.items():
        assert len(steps) == 1 and offsets[jid] <= steps[0] < offsets[jid] + 15


def test_one_shots_manual_runs_and_provider_fires_are_never_spread(hermes_env, monkeypatch):
    from cron import jobs
    from cron.scheduler_provider import InProcessCronScheduler

    clock = _clock(monkeypatch, SLOT - timedelta(minutes=2))
    once = jobs.create_job(prompt="remind", schedule=SLOT.isoformat(), jitter_seconds=300)
    manual = jobs.create_job(prompt="digest", schedule="0 9 * * *", timezone="UTC", jitter_seconds=300)
    provider = jobs.create_job(prompt="digest", schedule="0 9 * * *", timezone="UTC", jitter_seconds=300)

    jobs.trigger_job(manual["id"])
    assert {j["id"] for j in jobs.get_due_jobs()} == {manual["id"]}  # a manual fire starts now

    clock["now"] = SLOT
    jobs.update_job(provider["id"], {"enabled": False})  # only an external fire reaches it
    due = {j["id"] for j in jobs.get_due_jobs()}
    assert once["id"] in due  # a one-shot reminder stays exact

    jobs.update_job(provider["id"], {"enabled": True})
    claimed = InProcessCronScheduler().claim_fire(provider["id"])
    assert claimed is not None and claimed["_scheduled_instant"] == SLOT.isoformat()


def test_spread_holds_uses_elapsed_utc_across_dst_rollback(hermes_env):
    from zoneinfo import ZoneInfo
    from cron.occurrences import spread_holds, spread_offset_seconds

    ny = ZoneInfo("America/New_York")
    # 2026-11-01 fall-back: 01:59 EDT (UTC-4) -> 01:00:30 EST (UTC-5) is +90s real elapsed time.
    due_at = datetime(2026, 11, 1, 1, 59, 0, tzinfo=ny, fold=0)
    now = datetime(2026, 11, 1, 1, 0, 30, tzinfo=ny, fold=1)
    job = {
        "id": "dst-job",
        "schedule": {"kind": "cron", "expr": "0 2 * * *"},
        "next_run_at": due_at.isoformat(),
        "jitter_seconds": 60,
    }
    offset = spread_offset_seconds(job, due_at.isoformat())
    assert 0 <= offset <= 60
    # 90 real seconds have elapsed (> 60s max jitter), so the job must NOT be held across DST rollback.
    assert spread_holds(job, due_at, now) is False


@pytest.mark.parametrize("expr, grace, gap", [
    ("*/5 * * * *", 60, 300),
    ("*/2 * * * *", 60, 120),
    ("* * * * *", None, 60),
])
def test_jitter_cannot_hold_a_job_until_the_next_slot(hermes_env, monkeypatch, expr, grace, gap):
    from cron import occurrences

    slot = "2026-12-20T12:00:00+00:00"
    job = {
        "id": "abc123def456",
        "schedule": {"kind": "cron", "expr": expr},
        "next_run_at": slot,
        "grace_minutes": grace,
        "jitter_seconds": 3600,
    }
    monkeypatch.setattr(occurrences, "_spread_salt", lambda: "0123456789abcdef" * 2)
    offset = occurrences.spread_offset_seconds(job, slot)
    assert 0 <= offset <= max(0, gap - occurrences._SPREAD_TICK_SLACK_SECONDS - 1)


def test_spread_offset_is_stable_across_restarts_for_irregular_cron(hermes_env, monkeypatch):
    from cron import jobs
    from cron.occurrences import spread_offset_seconds

    slot = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
    job = {
        "id": "irregular-job",
        "schedule": {"kind": "cron", "expr": "0,5 * * * *"},
        "next_run_at": slot.isoformat(),
        "jitter_seconds": 1800,
    }
    jobs._cron_cadence_cache.clear()
    _clock(monkeypatch, datetime(2026, 12, 18, 8, 59, tzinfo=UTC))
    first = spread_offset_seconds(job, slot.isoformat())

    # Simulate a restart at a different wall-clock minute (where the next gap in 0,5 * * * * is 55m, not 5m).
    jobs._cron_cadence_cache.clear()
    _clock(monkeypatch, datetime(2026, 12, 18, 9, 2, tzinfo=UTC))
    second = spread_offset_seconds(job, slot.isoformat())
    assert first == second


def test_held_jittered_job_is_not_flagged_overdue_in_list_or_doctor(hermes_env, monkeypatch):
    from cron.occurrences import spread_offset_seconds
    from hermes_cli.cron import _next_run_overdue_issue, _next_run_row

    slot = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
    job = {
        "id": "daily-jitter-job",
        "enabled": True,
        "schedule": {"kind": "cron", "expr": "0 9 * * *"},
        "next_run_at": slot.isoformat(),
        "jitter_seconds": 3600,
    }
    offset = spread_offset_seconds(job, slot.isoformat())
    # Ensure we test a job whose offset exceeds the 15-minute overdue grace (try ids if needed).
    for idx in range(50):
        candidate = dict(job, id=f"daily-jitter-{idx}")
        offset = spread_offset_seconds(candidate, slot.isoformat())
        if offset > 1800:
            job = candidate
            break
    assert offset > 1800

    # Inside the spread window (nominal slot > 15m ago, but still before nominal + offset): NOT overdue.
    import hermes_time

    monkeypatch.setattr(hermes_time, "now", lambda: slot + timedelta(seconds=offset - 60))
    label, _ = _next_run_row(job)
    assert label == "Next run"
    assert _next_run_overdue_issue(job["next_run_at"], job=job) is None

    # Past nominal + offset + 15m grace: genuinely overdue.
    monkeypatch.setattr(hermes_time, "now", lambda: slot + timedelta(seconds=offset + 16 * 60))
    label, _ = _next_run_row(job)
    assert label == "Overdue"
    assert _next_run_overdue_issue(job["next_run_at"], job=job) is not None
