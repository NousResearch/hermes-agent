"""Routines that run when the user comes back ("on return after 30m")."""
import time
from types import SimpleNamespace

from cron import jobs, return_trigger
from gateway.session_presence import ClientPresence
from hermes_cli.cron import _cron_doctor_issues_for_job
from tools.cronjob_consent import schedule_key


def _runner_with(*presences):
    authority = SimpleNamespace(events={n: SimpleNamespace(client_presence=p) for n, p in enumerate(presences)})
    authority.runner = SimpleNamespace(session_authority=authority)
    return authority.runner


def test_a_return_schedule_never_comes_due_on_the_clock_and_round_trips(tmp_path):
    with jobs.use_cron_store(tmp_path):
        job = jobs.create_job(prompt="catch me up", schedule="When I come back after 2h away")
        assert job["schedule"] == {"kind": "return", "away_minutes": 120, "display": "on return after 2h"}
        assert job["next_run_at"] is None and jobs.get_due_jobs() == []
        # An editor that saves the shown text back keeps the same schedule.
        assert jobs.parse_schedule(job["schedule"]["display"]) == job["schedule"]
        # Another away time is a real edit, not the same schedule re-sent, and waiting is no doctor issue.
        assert schedule_key(jobs.parse_schedule("on return after 30m")) != schedule_key(job["schedule"])
        assert _cron_doctor_issues_for_job(job) == []


def test_a_reported_return_queues_each_runnable_return_job_once_even_across_a_failed_pass(tmp_path, monkeypatch):
    window = ClientPresence()
    runner = _runner_with(window)
    with jobs.use_cron_store(tmp_path):
        short = jobs.create_job(prompt="short", schedule="on return after 10m")
        long = jobs.create_job(prompt="long", schedule="on return after 2h")
        paused = jobs.create_job(prompt="paused", schedule="on return after 10m", paused=True)
        hourly = jobs.create_job(prompt="clock", schedule="every 1h")
    passes = []
    real_fire = return_trigger.fire_return_jobs

    def fire_then_fail_once(*returned):
        passes.append(real_fire(*returned))
        if len(passes) == 1:
            raise OSError("second store unreadable")

    monkeypatch.setattr(return_trigger, "fire_return_jobs", fire_then_fail_once)
    chore = return_trigger.housekeeping_chore(runner, lambda: [tmp_path])

    # First report ever (last input 40 minutes ago): a baseline, not a return.
    window.reported([], time.monotonic() - 2400, "system", True, connection_active=True)
    chore()
    # Input the gateway only saw (a scripted prompt.submit) is no evidence that a person is there.
    window.seen("p", "s", time.monotonic())
    chore()
    assert passes == []
    # Fresh input from a window that cannot alert (notifications off) still says the user is back.
    window.reported([], time.monotonic(), "system", False)
    chore()  # queues, then the pass fails: the record stays, so the next tick retries
    chore()  # retry: the job already answered this absence and is not queued twice
    chore()  # the record moved after the clean pass: nothing new
    assert passes == [[short["id"]], []]
    with jobs.use_cron_store(tmp_path):
        fired = jobs.get_job(short["id"])
        assert fired["next_run_at"] and "40 minutes away" in fired["manual_run_prompt"]
        assert [jobs.get_job(j["id"])["next_run_at"] for j in (long, paused)] == [None, None]
        assert jobs.get_job(paused["id"])["enabled"] is False
        assert jobs.get_job(hourly["id"])["next_run_at"] == hourly["next_run_at"]
        # A finished run waits for the next return instead of retiring as a one-shot.
        jobs.mark_job_run(short["id"], True)
        assert jobs.get_job(short["id"])["state"] == "scheduled"
