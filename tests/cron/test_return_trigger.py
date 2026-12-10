"""Routines that run when the user comes back ("on return after 30m")."""
import time
from types import SimpleNamespace

from cron import jobs, return_trigger
from gateway.session_presence import ClientPresence


def _runner_with(*presences):
    authority = SimpleNamespace(events={n: SimpleNamespace(client_presence=p, client_identity={"kind": "desktop"})
                                        for n, p in enumerate(presences)})
    authority.runner = SimpleNamespace(session_authority=authority)
    return authority.runner


def test_a_return_schedule_never_comes_due_on_the_clock_and_round_trips(tmp_path):
    with jobs.use_cron_store(tmp_path / "cron"):
        job = jobs.create_job(prompt="catch me up", schedule="When I come back after 2h away")
        assert job["schedule"] == {"kind": "return", "away_minutes": 120, "display": "on return after 2h"}
        assert job["next_run_at"] is None and jobs.get_due_jobs() == []
        # An editor that saves the shown text back keeps the same schedule.
        assert jobs.parse_schedule(job["schedule"]["display"]) == job["schedule"]


def test_only_a_reported_return_after_the_threshold_fires_runnable_return_jobs(tmp_path):
    state = tmp_path / "presence.json"
    window = ClientPresence()
    runner = _runner_with(window)
    with jobs.use_cron_store(tmp_path / "cron"):
        short = jobs.create_job(prompt="short", schedule="on return after 10m")
        long = jobs.create_job(prompt="long", schedule="on return after 2h")
        paused = jobs.create_job(prompt="paused", schedule="on return after 10m", paused=True)
        hourly = jobs.create_job(prompt="clock", schedule="every 1h")

        # First sample ever (last input 40 minutes ago): a baseline, not a return.
        window.reported([], time.monotonic() - 2400, "system", True, connection_active=True)
        assert return_trigger.observe(runner, state) is None
        # Input the gateway only saw (a scripted prompt.submit) is no evidence that a person is there.
        window.seen("p", "s", time.monotonic())
        assert return_trigger.observe(runner, state) is None
        # The window's own report of fresh input reads as a return, from the record a restart keeps.
        window.reported([], time.monotonic(), "system", True, connection_active=True)
        returned = return_trigger.observe(_runner_with(window), state)
        assert returned is not None and 2390 < returned[0] < 2410
        assert return_trigger.fire_return_jobs(*returned) == [short["id"]]
        fired = jobs.get_job(short["id"])
        assert fired["next_run_at"] and "40 minutes away" in fired["manual_run_prompt"]
        assert [jobs.get_job(j["id"])["next_run_at"] for j in (long, paused)] == [None, None]
        assert jobs.get_job(hourly["id"])["next_run_at"] == hourly["next_run_at"]
        # The same return is never seen twice, and a finished run waits for the next return.
        assert return_trigger.observe(runner, state) is None
        jobs.mark_job_run(short["id"], True)
        assert jobs.get_job(short["id"])["state"] == "scheduled"
        assert return_trigger.fire_return_jobs(*returned) == [short["id"]]
