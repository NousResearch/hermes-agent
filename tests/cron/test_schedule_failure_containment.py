"""A schedule that cannot be computed stays the problem of its own job (PR #8290)."""

from datetime import datetime, timedelta

from cron.jobs import (
    advance_next_runs,
    create_job,
    get_due_jobs,
    get_job,
    load_jobs,
    mark_job_run,
    save_jobs,
    update_job,
)


def test_compute_next_run_raise_is_contained_and_persists(hermes_home, monkeypatch):
    """Regression for the scheduler-resilience fix (PR #8290).

    A *raised* compute_next_run() (not just a None return) while advancing a
    recurring job must be contained: mark_job_run() does not propagate,
    save_jobs() still runs, and the job keeps its previous next_run_at
    rather than being wiped to null and picked up on every tick.
    """
    job = create_job(prompt="Recurring", schedule="every 1h")
    prev_next_run = get_job(job["id"])["next_run_at"]
    assert prev_next_run is not None

    def _boom(*a, **kw):
        raise RuntimeError("schedule computation blew up")

    monkeypatch.setattr("cron.jobs.compute_next_run", _boom)

    # Must not raise even though compute_next_run() explodes.
    mark_job_run(job["id"], success=True)

    updated = get_job(job["id"])
    assert updated is not None, "job was lost when compute_next_run raised"
    # State was persisted despite the exception ...
    assert updated["last_status"] == "ok"
    # ... next_run_at preserved rather than nulled ...
    assert updated["next_run_at"] == prev_next_run
    # ... and the recurring job stays live (not disabled/completed).
    assert updated["enabled"] is True
    assert updated["state"] == "scheduled"


def test_unparseable_schedule_does_not_stop_the_other_due_jobs(hermes_home):
    """A stored cron expression croniter refuses is skipped; the healthy due job still advances."""
    bad = create_job(prompt="Bad", schedule="every 1h")
    good = create_job(prompt="Good", schedule="every 1h")
    due = (datetime.now().astimezone() - timedelta(minutes=5)).isoformat()
    jobs = load_jobs()
    for job in jobs:
        job["next_run_at"] = due
        if job["id"] == bad["id"]:
            job["schedule"] = {"kind": "cron", "expr": "not a cron"}
    save_jobs(jobs)

    assert advance_next_runs([bad["id"], good["id"]]) == 1

    assert get_job(good["id"])["next_run_at"] != due
    assert get_job(bad["id"])["next_run_at"] == due


def test_unreadable_schedule_is_reported_until_it_is_fixed(hermes_home):
    """The job says why it stopped, and both ways of fixing it (edit, hand edit) put it back."""
    job_id = create_job(prompt="Bad", schedule="0 9 * * *")["id"]

    def set_expr(expr):
        jobs = load_jobs()
        jobs[0]["schedule"]["expr"] = expr
        save_jobs(jobs)
        assert get_due_jobs() == []
        return get_job(job_id)

    broken = set_expr("not a cron")
    assert (broken["state"], broken["enabled"], broken["next_run_at"]) == ("error", True, None)
    assert "'not a cron'" in broken["last_error"]

    for fixed in (set_expr("0 9 * * *"), set_expr("still bad") and update_job(job_id, {"schedule": "0 7 * * *"})):
        assert (fixed["state"], fixed["last_error"]) == ("scheduled", None)
        assert fixed["next_run_at"]
