"""Recurring jobs keep running after the machine's clock was far ahead and then set back, and a
machine that boots with its clock behind keeps every schedule while it waits for time sync."""
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from cron import clock_correction, incidents, jobs, quota_hold, scheduler, unreachable_retry
from cron.executions import create_execution, finish_execution, mark_execution_running

TZ = ZoneInfo("America/New_York")
NOW = datetime(2026, 6, 10, 12, 0, tzinfo=TZ)
AHEAD = datetime(2037, 3, 4, 5, 6, 7, tzinfo=TZ)
RECURRING = ("every 10m", "0 9 * * *", "0 0 1 1 *")


class Clock:
    """The wall clock every cron module reads, and the real elapsed time beside it."""

    def __init__(self, monkeypatch):
        self.wall, self.real = NOW, 1000.0
        for name in ("hermes_time.now", "cron.jobs._hermes_now", "cron.executions._hermes_now",
                     "cron.scheduler._hermes_now", "cron.incidents._hermes_now",
                     "cron.quota_hold._hermes_now", "cron.unreachable_retry._hermes_now"):
            monkeypatch.setattr(name, lambda: self.wall)
        monkeypatch.setattr("cron.jobs.get_timezone", lambda: TZ)
        monkeypatch.setattr(clock_correction, "monotonic", lambda: self.real)

    def set(self, wall):
        self.wall = wall

    def tick(self, minutes):
        """Let real time pass one scan a minute; returns every job id that came due."""
        due = []
        for _ in range(minutes):
            self.wall += timedelta(minutes=1)
            self.real += 60
            due += _scan()
        return due


@pytest.fixture()
def clock(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock_correction._suspects.clear()
    yield Clock(monkeypatch)
    clock_correction._suspects.clear()


def _scan():
    return [job["id"] for job in jobs.get_due_jobs()]


def _next(job):
    return jobs.get_job(job["id"])["next_run_at"]


def _stored():
    return json.loads(Path(jobs._current_cron_store().jobs_file).read_text(encoding="utf-8"))["jobs"]


@pytest.mark.parametrize("schedule", RECURRING)
@pytest.mark.parametrize("touched", ["created", "ran", "edited"])
def test_job_returns_to_its_schedule_once_the_correction_is_confirmed(clock, caplog, schedule, touched):
    job = None if touched == "created" else jobs.create_job(prompt="x", schedule=schedule)
    clock.set(AHEAD)
    if touched == "created":
        job = jobs.create_job(prompt="x", schedule=schedule)
    elif touched == "ran":
        jobs.mark_job_run(job["id"], True)
    else:
        jobs.update_job(job["id"], {"schedule": schedule})

    clock.set(NOW)
    parked = _stored()
    assert _scan() == [] and clock.tick(14) == []
    assert _stored() == parked  # untouched until confirmed

    with caplog.at_level(logging.WARNING, logger="cron.jobs"):
        assert clock.tick(1) == []  # repaired, not fired
        expected = jobs.compute_next_run(job["schedule"], clock.wall.isoformat())
        assert _next(job) == expected
        assert clock.tick(5) == [] and _next(job) == expected
    assert sum("clock was set back" in r.message for r in caplog.records) == 1

    clock.set(datetime.fromisoformat(expected) + timedelta(seconds=5))
    assert _scan() == [job["id"]]
    assert jobs.claim_job_for_fire(job["id"]) and jobs.mark_job_run(job["id"], True)
    assert _scan() == []


def _boot_behind(clock, boot):
    """Boot at *boot* with the wall clock behind, scan for five minutes, then sync to 12:05."""
    due = []
    clock.set(boot)
    due += _scan() + clock.tick(5)
    clock.set(NOW + timedelta(minutes=5))
    return due + _scan()


@pytest.mark.parametrize("schedule,boot", [
    ("every 30m", NOW - timedelta(minutes=28)),
    ("every 1h", NOW - timedelta(minutes=20)),
    ("0 9 * * *", NOW - timedelta(days=2000)),
    ("every 30m", NOW - timedelta(days=2000)),
])
def test_boot_behind_then_sync_changes_nothing(clock, schedule, boot):
    jobs.create_job(prompt="x", schedule=schedule)
    before = _stored()
    assert _boot_behind(clock, boot) == []
    assert _stored() == before
    assert clock.tick(20) == []  # the wait does not carry over past the sync
    assert _stored() == before


def test_boot_behind_does_not_use_up_a_repeat(clock):
    job = jobs.create_job(prompt="x", schedule="every 10m", repeat=2)
    clock.set(datetime(2020, 1, 1, tzinfo=TZ))
    assert _scan() == [] and clock.tick(14) == []
    assert jobs.get_job(job["id"])["repeat"]["completed"] == 0


@pytest.mark.parametrize("parked_by", ["quota hold", "unreachable retry", "run now"])
def test_boot_behind_keeps_holds_retries_and_a_queued_run(clock, parked_by):
    job = jobs.create_job(prompt="x", schedule="every 30m")
    if parked_by == "run now":
        jobs.trigger_job(job["id"], "only this once")
    else:
        flags = ({"quota_hold_seconds": 3600.0} if parked_by == "quota hold"
                 else {"model_unreachable": True})
        jobs.mark_job_run(job["id"], False, "down", **flags)
        marker = quota_hold.STATE_KEY if parked_by == "quota hold" else unreachable_retry.STATE_KEY
        assert _stored()[0][marker]
    before = _stored()
    clock.set(NOW - timedelta(minutes=28))
    assert _scan() == [] and clock.tick(5) == []
    assert _stored() == before
    clock.set(NOW + timedelta(minutes=1))
    assert _scan() == ([job["id"]] if parked_by == "run now" else [])


def test_other_jobs_are_never_repaired(clock):
    yearly = jobs.create_job(prompt="x", schedule="0 0 1 1 *")
    clock.set(AHEAD)
    once = jobs.create_job(prompt="x", schedule=(AHEAD + timedelta(days=30)).isoformat())
    paused = jobs.create_job(prompt="x", schedule="every 10m")
    jobs.pause_job(paused["id"])
    clock.set(NOW)
    kept = [_next(job) for job in (yearly, once, paused)]
    assert clock.tick(20) == []
    assert [_next(job) for job in (yearly, once, paused)] == kept


def test_clock_wait_follows_last_ticked_owner_of_store(clock, monkeypatch, tmp_path):
    from cron import scheduler_ownership as ownership

    monkeypatch.setattr(ownership, "_ticked_homes", {})
    monkeypatch.setattr(ownership, "_ticked_stores", {})
    home, sibling = tmp_path / "home", tmp_path / "sibling"
    monkeypatch.setenv("HERMES_HOME", str(home))
    clock.set(AHEAD)
    job = jobs.create_job(prompt="x", schedule="every 10m")
    sibling.mkdir()
    (sibling / "cron").symlink_to(home / "cron", target_is_directory=True)
    ownership.register_ticked_homes([home, sibling])
    clock.set(NOW)
    monkeypatch.setenv("HERMES_HOME", str(sibling))
    _scan()
    assert len(clock_correction._suspects) == 1
    monkeypatch.setenv("HERMES_HOME", str(home))
    (sibling / "cron").unlink()
    ownership.register_ticked_homes([home])
    clock.real += clock_correction.CONFIRM_SECONDS
    _scan()
    assert _next(job).startswith("2026")  # remaining owner kept the wait
    ownership.register_ticked_homes([])
    assert not clock_correction._suspects


def test_departed_store_must_wait_again_on_return(clock, monkeypatch, tmp_path):
    from cron import scheduler_ownership as ownership

    monkeypatch.setattr(ownership, "_ticked_homes", {})
    monkeypatch.setattr(ownership, "_ticked_stores", {})
    ownership.register_ticked_homes([tmp_path])
    clock.set(AHEAD)
    job = jobs.create_job(prompt="x", schedule="every 10m")
    clock.set(NOW)
    _scan()
    ownership.register_ticked_homes([])
    assert not clock_correction._suspects
    clock.real += clock_correction.CONFIRM_SECONDS
    ownership.register_ticked_homes([tmp_path])
    _scan()
    assert _next(job).startswith("2037")  # time away is not confirmation
    assert not clock.tick(15)
    assert _next(job).startswith("2026")


def test_profile_stores_wait_separately(clock, monkeypatch, tmp_path):
    clock.set(AHEAD)
    parked = {}
    for name in ("a", "b"):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / name))
        parked[name] = jobs.create_job(prompt="x", schedule="every 10m")
        raw = _stored()
        raw[0]["id"] = "same"
        jobs.save_jobs(raw, removed_ids={parked[name]["id"]})
    clock.set(NOW)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "a"))
    _scan(), clock.tick(14)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "b"))
    clock.tick(1)
    assert jobs.get_job("same")["next_run_at"].startswith("2037")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "a"))
    _scan()
    assert jobs.get_job("same")["next_run_at"].startswith("2026")


def test_repair_gives_back_the_real_slot_and_unmutes_the_alert(clock):
    job = jobs.create_job(prompt="x", schedule="0 9 * * *")
    slot = _next(job)
    clock.set(AHEAD)
    run = create_execution(job["id"], source="builtin", scheduled_instant=slot)
    mark_execution_running(run["id"])
    finish_execution(run["id"], success=True)
    jobs.mark_job_run(job["id"], True)
    incident, _ = incidents.upsert_incident(job["id"], "boom")
    incidents.set_incident_state(incident, "alerted")

    clock.set(NOW)
    _scan(), clock.tick(14)
    assert scheduler._repeat_alert_withheld(incidents.get_incident(incident))
    clock.tick(1)
    assert _next(job) == slot
    assert not scheduler._repeat_alert_withheld(incidents.get_incident(incident))
    clock.set(datetime.fromisoformat(slot) + timedelta(seconds=5))
    assert _scan() == [job["id"]]


def _run_due(clock, minutes):
    """Scan, claim, run and book like the ticker; returns (time, prompt) of every run."""
    ran = []
    for _ in range(minutes):
        for job_id in clock.tick(1):
            job = jobs.get_job(job_id)
            run = create_execution(job_id, source="builtin", scheduled_instant=job["next_run_at"])
            assert jobs.claim_job_for_fire(job_id)
            mark_execution_running(run["id"])
            finish_execution(run["id"], success=True)
            jobs.mark_job_run(job_id, True)
            ran.append((clock.wall, job.get("manual_run_prompt")))
    return ran


@pytest.mark.parametrize("schedule", ["every 10m", "*/10 * * * *"])
@pytest.mark.parametrize("created_ahead", [False, True])
@pytest.mark.parametrize("prompt", [None, "only this once"])
def test_quota_hold_made_on_the_true_clock_survives(clock, schedule, created_ahead, prompt):
    clock.set(NOW + timedelta(hours=2 if created_ahead else 0))
    job = jobs.create_job(prompt="x", schedule=schedule)
    clock.set(NOW)
    if prompt:  # a run-now queued while an earlier manual run is still going
        assert jobs.claim_job_for_fire(job["id"], manual=True)
        jobs.trigger_job(job["id"], prompt)
    jobs.mark_job_run(job["id"], False, "down", quota_hold_seconds=5 * 3600.0)
    held = _stored()
    until = datetime.fromisoformat(held[0][quota_hold.STATE_KEY])
    assert _run_due(clock, 300) == [] and _stored() == held
    ran = _run_due(clock, 10)
    assert ran[0] == (until, prompt)


@pytest.mark.parametrize("parked_by", ["quota hold", "run now"])
def test_hold_or_run_now_made_on_the_wrong_clock_is_repaired(clock, parked_by):
    job = jobs.create_job(prompt="x", schedule="every 10m")
    clock.set(AHEAD)
    if parked_by == "run now":
        jobs.trigger_job(job["id"], "only this once")
    else:
        jobs.mark_job_run(job["id"], False, "down", quota_hold_seconds=5 * 3600.0)
    clock.set(NOW)
    assert _scan() == [] and clock.tick(15) == []
    assert _next(job) == (clock.wall + timedelta(minutes=10)).isoformat()


def test_every_slot_run_ahead_of_time_runs_again_when_it_really_arrives(clock):
    jobs.create_job(prompt="x", schedule="* * * * *")
    clock.set(NOW + timedelta(minutes=58))
    ahead = [at for at, _ in _run_due(clock, 6)]
    assert len(ahead) >= 3
    clock.set(NOW)
    ran = [at for at, _ in _run_due(clock, 70)]
    assert set(ahead) <= set(ran)
    assert len(ran) == len(set(ran))


def test_repair_keeps_a_slot_that_ran_at_its_true_time(clock):
    """A fire a few seconds early (scheduler clock skew) has completed a slot still to come."""
    job = jobs.create_job(prompt="x", schedule="* * * * *")
    clock.set(AHEAD)
    jobs.mark_job_run(job["id"], True)
    clock.set(NOW)
    assert _scan() == [] and clock.tick(14) == []
    clock.set(NOW + timedelta(minutes=14, seconds=55))
    clock.real += 60
    early = (NOW + timedelta(minutes=15)).isoformat()
    run = create_execution(job["id"], source="external", scheduled_instant=early)
    mark_execution_running(run["id"])
    finish_execution(run["id"], success=True)
    assert _scan() == [] and _next(job) == early  # repaired
    clock.set(NOW + timedelta(minutes=15, seconds=2))
    assert _scan() == []


def _run_now(clock, job, how):
    """Press Run Now and let it finish; returns how often it ran."""
    if how == "queued":  # the gateway's tick picks it up
        jobs.trigger_job(job["id"], "only this once")
        ran = _run_due(clock, 1)
        assert {prompt for _, prompt in ran} == {"only this once"}
        return len(ran)
    assert jobs.claim_job_for_fire(job["id"], manual=True) and jobs.mark_job_run(job["id"], True)
    return 1 + len(_run_due(clock, 1))


def _run_off_tick_ahead(clock, schedule, left_by="finished run"):
    """An off-tick run on the wrong clock leaves only its own stamp: no ``last_dispatch``."""
    job = jobs.create_job(prompt="x", schedule=schedule)
    clock.set(AHEAD)
    assert jobs.claim_job_for_fire(job["id"])
    if left_by == "finished run":
        jobs.mark_job_run(job["id"], True)
    clock.set(NOW)
    return job


@pytest.mark.parametrize("schedule", RECURRING)
@pytest.mark.parametrize("left_by", ["finished run", "crashed run"])
@pytest.mark.parametrize("how", ["queued", "direct"])
def test_run_now_before_the_repair_keeps_the_proof(clock, schedule, left_by, how):
    job = _run_off_tick_ahead(clock, schedule, left_by)
    assert _scan() == [] and clock.tick(5) == []
    assert _run_now(clock, job, how) == 1
    assert clock.tick(8) == [] and int(_next(job)[:4]) >= 2037  # the wait goes on, it is not skipped
    assert clock.tick(1) == []  # repaired, not fired
    expected = jobs.compute_next_run(job["schedule"], clock.wall.isoformat())
    assert _next(job) == expected

    clock.set(datetime.fromisoformat(expected) - timedelta(seconds=55))
    assert [at for at, _ in _run_due(clock, 2)] == [datetime.fromisoformat(expected) + timedelta(seconds=5)]


@pytest.mark.parametrize("how", ["queued", "direct"])
def test_pressing_run_now_again_and_again_does_not_put_the_repair_off(clock, how):
    job = _run_off_tick_ahead(clock, "0 9 * * *")
    _scan()
    assert [_run_now(clock, job, how) for _ in range(16)] == [1] * 16
    assert clock.tick(1) == [] and _next(job).startswith("2026-06-11T09:00")


@pytest.mark.parametrize("queue_another", [False, True])
def test_run_now_that_spans_the_correction_keeps_the_proof(clock, queue_another):
    job = jobs.create_job(prompt="x", schedule="every 10m")
    clock.set(AHEAD)
    assert jobs.claim_job_for_fire(job["id"]) and jobs.mark_job_run(job["id"], True)
    assert jobs.claim_job_for_fire(job["id"], manual=True)
    clock.set(NOW)
    if queue_another:  # the far slot now waits in the run-now's marker, not in next_run_at
        jobs.trigger_job(job["id"], "only this once")
    jobs.mark_job_run(job["id"], True)
    assert [prompt for _, prompt in _run_due(clock, 15)] == ["only this once"] * queue_another
    clock.tick(1)
    assert _next(job) == (clock.wall + timedelta(minutes=10)).isoformat()


@pytest.mark.parametrize("how", ["queued", "direct"])
def test_run_now_on_a_clock_that_is_behind_keeps_the_schedule(clock, how):
    job = jobs.create_job(prompt="x", schedule="every 1h")
    jobs.mark_job_run(job["id"], True)
    slot = _next(job)
    clock.set(NOW - timedelta(days=2000))
    _scan()
    assert _run_now(clock, job, how) == 1 and clock.tick(8) == []
    clock.set(NOW + timedelta(minutes=5))
    assert clock.tick(20) == [] and _next(job) == slot


@pytest.mark.parametrize("how", ["queued", "direct"])
@pytest.mark.parametrize("schedule", ["0 0 1 1 *", (NOW + timedelta(days=4000)).isoformat()])
def test_run_now_keeps_a_far_slot_that_is_meant(clock, schedule, how):
    job = jobs.create_job(prompt="x", schedule=schedule)
    assert _run_now(clock, job, how) == 1 and clock.tick(20) == []
    assert _next(job) == job["next_run_at"]
    assert clock_correction.SET_AT_KEY not in _stored()[0]
