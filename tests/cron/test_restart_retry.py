"""Automatic re-run of a scheduled cron fire that a gateway stop/restart interrupted.

Contract (cron/restart_retry.py): when the gateway's shutdown sweep (``mark_running_jobs_interrupted``)
books a scheduled occurrence it cut short, a recurring job's ``next_run_at`` is pulled to a short
bounded ladder (1/5/15 min) instead of losing the occurrence. The re-run does not spend another
``repeat`` slot, a normal completion resets the ladder, a re-run interrupted again climbs one rung,
and nothing else (cancel, timeout, run-now, one-shot, paused, disabled, ``cron.retry_interrupted:
false``) is re-run. A later booking of the same attempt (canonical journal recovery) can neither
book it twice nor clobber the pending re-run; a recovered success drops it.
"""

from datetime import UTC, datetime, timedelta

import pytest

import cron.scheduler as sched
from cron import restart_retry as rr
from cron import unreachable_retry as ur
from cron.jobs import create_job, get_due_jobs, get_job, load_jobs, mark_job_run, save_jobs, trigger_job

SHUTDOWN_REASON = "Gateway shutdown (post-interrupt) killed the job's tool subprocess before the run finished."


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    sched._running_job_ids.clear()
    sched._running_fire_owners.clear()
    sched._running_fire_bookings.clear()
    sched._interrupted_job_ids.clear()
    yield home
    sched._running_job_ids.clear()
    sched._running_fire_owners.clear()
    sched._running_fire_bookings.clear()
    sched._interrupted_job_ids.clear()


@pytest.fixture
def clock(monkeypatch):
    now = [datetime.now(UTC).replace(microsecond=0)]
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: now[0])
    monkeypatch.setattr(rr, "_hermes_now", lambda: now[0])
    monkeypatch.setattr(ur, "_hermes_now", lambda: now[0])
    monkeypatch.setattr(sched, "finish_execution", lambda *_a, **_kw: None)
    return now


def _fire(monkeypatch, clock, job_id, execution_id, *, shutdown_sweeps=1):
    """Dispatch the job's due occurrence through the tick's claim hand-off; while it runs, the
    gateway stops and its shutdown sweep books the run interrupted ``shutdown_sweeps`` times
    (post-interrupt, then final-cleanup). Returns the run's dispatch snapshot and sweep results."""
    clock[0] = datetime.fromisoformat(get_job(job_id)["next_run_at"]) + timedelta(seconds=1)
    due = next(d for d in get_due_jobs() if d["id"] == job_id)
    seen = {}

    def run_while_gateway_stops(job, _run):
        seen["job"] = job
        seen["marked"] = [sched.mark_running_jobs_interrupted(SHUTDOWN_REASON) for _ in range(shutdown_sweeps)]
        return True

    monkeypatch.setattr(sched, "_run_with_fire_claim_heartbeat", run_while_gateway_stops)
    assert sched._process_due_job(dict(due, execution_id=execution_id), None, None, False)
    return seen


def _complete(run, execution_id, *, success=True, **extra):
    """The run's own bookkeeping tail (``finish_completed_run``'s ``mark_job_run``)."""
    from cron.scheduler_bookkeeping import finish_completed_run
    run.update(extra)
    assert finish_completed_run(sched._RunDelivery(job=run, success=success, error=None if success else "boom"),
                                run["fire_claim"]["by"], execution_id)


def test_interrupted_occurrence_reruns_once_after_restart_without_spending_repeat(home, clock, monkeypatch):
    job_id = create_job("nightly report", "every 24h", repeat=3)["id"]

    seen = _fire(monkeypatch, clock, job_id, "exec-1", shutdown_sweeps=2)
    assert seen["marked"] == [[job_id], []], "the final-cleanup sweep books nothing a second time"
    job = get_job(job_id)
    assert job["last_status"] == "error" and job["fire_claim"] is None
    assert job["repeat"]["completed"] == 1, "the interrupted occurrence counts once"
    state = job[rr.STATE_KEY]
    assert state["attempt"] == 1 and state["execution_id"] == "exec-1"
    assert job["next_run_at"] == state["at"]
    assert datetime.fromisoformat(job["next_run_at"]) - clock[0] == timedelta(seconds=rr.RETRY_DELAYS_SECONDS[0])

    # The gateway is back: the re-run is due on the first tick past its instant and completes.
    monkeypatch.setattr(sched, "run_one_job", lambda job, **_kw: seen.update(rerun=job) or True)
    clock[0] = datetime.fromisoformat(job["next_run_at"]) + timedelta(seconds=1)
    due = next(d for d in get_due_jobs() if d["id"] == job_id)
    assert sched._process_due_job(dict(due, execution_id="exec-2"), None, None, False)
    rerun = seen["rerun"]
    assert rr.is_retry_run(rerun) and ur.is_retry_run(rerun)
    _complete(rerun, "exec-2")

    job = get_job(job_id)
    assert job["last_status"] == "ok" and job.get(rr.STATE_KEY) is None
    assert job["repeat"]["completed"] == 1, "the re-run repeats an occurrence that already counted"
    assert datetime.fromisoformat(job["next_run_at"]) - clock[0] > timedelta(hours=23)


def test_rerun_interrupted_again_climbs_the_ladder_then_waits_for_the_schedule(home, clock, monkeypatch):
    job_id = create_job("digest", "every 24h", repeat=10)["id"]
    for rung in range(len(rr.RETRY_DELAYS_SECONDS)):
        _fire(monkeypatch, clock, job_id, f"exec-{rung}")
        job = get_job(job_id)
        assert job[rr.STATE_KEY]["attempt"] == rung + 1
        assert (datetime.fromisoformat(job["next_run_at"]) - clock[0]
                == timedelta(seconds=rr.RETRY_DELAYS_SECONDS[rung]))
    # The last re-run is interrupted too: a crash loop stops here and the occurrence waits.
    _fire(monkeypatch, clock, job_id, "exec-last")
    job = get_job(job_id)
    assert job.get(rr.STATE_KEY) is None
    assert datetime.fromisoformat(job["next_run_at"]) - clock[0] > timedelta(hours=23)
    assert job["repeat"]["completed"] == 1, "no re-run spent a repeat slot"


def test_cron_expression_rerun_is_due_off_its_lattice(home, clock, monkeypatch):
    """The re-run instant is off the cron lattice yet must fire, not be re-anchored as a stale edit."""
    clock[0] = datetime(2026, 9, 18, 11, 59, tzinfo=UTC)
    job_id = create_job("weekly", "0 12 * * 5", timezone="UTC")["id"]
    _fire(monkeypatch, clock, job_id, "exec-1")
    retry_at = datetime.fromisoformat(get_job(job_id)["next_run_at"])
    assert retry_at == clock[0] + timedelta(seconds=rr.RETRY_DELAYS_SECONDS[0])
    clock[0] = retry_at + timedelta(seconds=1)
    assert job_id in {d["id"] for d in get_due_jobs()}

    # A direct schedule edit while the re-run is parked re-anchors without firing.
    _fire(monkeypatch, clock, job_id, "exec-2")
    retry_at = datetime.fromisoformat(get_job(job_id)["next_run_at"])
    jobs = load_jobs()
    next(j for j in jobs if j["id"] == job_id)["schedule"]["expr"] = "0 9 * * 1"
    save_jobs(jobs)
    clock[0] = retry_at + timedelta(seconds=1)
    assert job_id not in {d["id"] for d in get_due_jobs()}


def test_recovered_booking_of_the_same_attempt_keeps_the_rerun_or_drops_it_on_success(home, clock, monkeypatch):
    job_id = create_job("report", "every 24h", repeat=5)["id"]
    _fire(monkeypatch, clock, job_id, "exec-1")
    before = get_job(job_id)

    # Journal recovery of the interrupted result books the same attempt: a no-op.
    assert mark_job_run(job_id, False, "interrupted", execution_id="exec-1")
    after = get_job(job_id)
    assert after[rr.STATE_KEY] == before[rr.STATE_KEY] and after["next_run_at"] == before["next_run_at"]
    assert after["failure_streak"] == before["failure_streak"]
    assert after["repeat"]["completed"] == before["repeat"]["completed"]
    assert sched._interrupted_run_rerun_pending({"id": job_id, "execution_id": "exec-1"}, None)
    assert not sched._interrupted_run_rerun_pending({"id": job_id, "execution_id": "other"}, None)

    # The run had actually finished: its recovered success must not be run a second time.
    assert mark_job_run(job_id, True, execution_id="exec-1")
    job = get_job(job_id)
    assert job.get(rr.STATE_KEY) is None
    assert datetime.fromisoformat(job["next_run_at"]) - clock[0] > timedelta(hours=23)
    assert not sched._interrupted_run_rerun_pending({"id": job_id, "execution_id": "exec-1"}, None)


def test_rerun_failing_model_unreachable_hands_over_to_that_ladder(home, clock, monkeypatch):
    job_id = create_job("sync", "every 24h", repeat=4)["id"]
    _fire(monkeypatch, clock, job_id, "exec-1")
    seen = {}
    monkeypatch.setattr(sched, "run_one_job", lambda job, **_kw: seen.update(rerun=job) or True)
    clock[0] = datetime.fromisoformat(get_job(job_id)["next_run_at"]) + timedelta(seconds=1)
    due = next(d for d in get_due_jobs() if d["id"] == job_id)
    assert sched._process_due_job(dict(due, execution_id="exec-2"), None, None, False)
    _complete(seen["rerun"], "exec-2", success=False, _model_unreachable=True)
    job = get_job(job_id)
    assert job.get(rr.STATE_KEY) is None and job[ur.STATE_KEY]["attempt"] == 1
    assert job["repeat"]["completed"] == 1


@pytest.mark.parametrize("case", ["cancelled", "plain_failure", "fast_schedule", "oneshot", "paused",
                                  "disabled", "config_off", "removed"])
def test_not_rerun(home, clock, monkeypatch, case):
    schedule = {"fast_schedule": "every 1m",
                "oneshot": (clock[0] + timedelta(minutes=5)).isoformat()}.get(case, "every 24h")
    job_id = create_job("job", schedule)["id"]
    if case == "config_off":
        (home / "config.yaml").write_text("cron:\n  retry_interrupted: false\n", encoding="utf-8")
    jobs = load_jobs()
    record = next(j for j in jobs if j["id"] == job_id)
    if case == "paused":
        record["state"] = "paused"
    if case == "disabled":
        record["enabled"] = False
    save_jobs(jobs)
    if case == "removed":
        from cron.jobs import remove_job
        assert remove_job(job_id)
        assert mark_job_run(job_id, False, SHUTDOWN_REASON, restart_interrupted=True) is False
        return
    if case == "cancelled":
        assert mark_job_run(job_id, False, "Cancelled: stop", status="cancelled")
    elif case == "plain_failure":
        assert mark_job_run(job_id, False, "Inactivity timeout")
    else:
        assert mark_job_run(job_id, False, SHUTDOWN_REASON, restart_interrupted=True)
    job = get_job(job_id)
    assert job is None or job.get(rr.STATE_KEY) is None


def test_only_a_scheduled_occurrence_is_booked_for_a_rerun(home, clock):
    """The booking comes from the run's dispatch snapshot: a run-now (``trigger_job`` extra fire, a
    one-fire prompt, or any fire without an occurrence identity) is never re-run."""
    job_id = create_job("job", "every 24h")["id"]
    scheduled = dict(get_job(job_id), _scheduled_instant="2026-09-18T12:00:00+00:00", execution_id="e1")
    assert sched._interrupt_booking(scheduled) == {"execution_id": "e1", "restart_interrupted": True}
    assert "restart_interrupted" not in sched._interrupt_booking(dict(scheduled, _scheduled_instant=None))
    assert "restart_interrupted" not in sched._interrupt_booking(dict(scheduled, manual_run_prompt="x"))
    assert "execution_id" not in sched._interrupt_booking(dict(scheduled, no_agent=True))
    trigger_job(job_id)
    from cron.jobs import claim_job_for_fire
    claimed = claim_job_for_fire(job_id, return_job=True)
    assert "restart_interrupted" not in sched._interrupt_booking(dict(claimed, execution_id="e2"))


def test_per_profile_switch_reads_the_store_owners_config(home, tmp_path):
    from cron.jobs import use_cron_store
    other = tmp_path / "profiles" / "work"
    other.mkdir(parents=True)
    (other / "config.yaml").write_text("cron:\n  retry_interrupted: false\n", encoding="utf-8")
    assert rr.retry_enabled() is True
    with use_cron_store(other):
        assert rr.retry_enabled() is False
    (home / "config.yaml").write_text("cron:\n  retry_interrupted: false\n", encoding="utf-8")
    (other / "config.yaml").write_text("model: x\n", encoding="utf-8")
    with use_cron_store(other):
        assert rr.retry_enabled() is False, "unset in the profile: the launch profile's value"
    (other / "config.yaml").write_text("cron: [retry_interrupted\n", encoding="utf-8")
    with use_cron_store(other):
        assert rr.retry_enabled() is True, "unreadable config keeps the default"
