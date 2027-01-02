"""A one-time job whose AI provider was down when it fired (cron/oneshot_retry.py)."""
from datetime import UTC, datetime, timedelta

import pytest

from cron import unreachable_retry
from cron.jobs import claim_dispatch, create_job, get_due_jobs, get_job, mark_job_run, update_job


@pytest.fixture
def clock(monkeypatch):
    now = [datetime.now(UTC)]
    for module in ("cron.jobs", "cron.unreachable_retry"):
        monkeypatch.setattr(f"{module}._hermes_now", lambda: now[0])
    return now


def _fire(job_id, **outcome):
    """One dispatch of a due job as the scheduler does it. Returns whether its failure notice was held."""
    assert [j["id"] for j in get_due_jobs()] == [job_id]
    assert claim_dispatch(job_id)
    held = unreachable_retry.will_retry({**get_job(job_id), "_model_unreachable": outcome.get("model_unreachable")})
    assert mark_job_run(job_id, **outcome)
    return held


DOWN = {"success": False, "error": "HTTP 503", "model_unreachable": True}


def test_job_that_may_run_late_reruns_until_the_provider_answers_then_never_again(clock):
    job_id = create_job("remind me", (clock[0] + timedelta(seconds=30)).isoformat(), catch_up=True)["id"]
    clock[0] += timedelta(seconds=31)
    for delay in unreachable_retry.RETRY_DELAYS_SECONDS:
        assert _fire(job_id, **DOWN), "the notice waits while a re-run is planned"
        assert get_due_jobs() == []
        clock[0] += timedelta(seconds=delay + 1)
    assert not _fire(job_id, **DOWN), "the last failure alerts"
    assert get_job(job_id)["state"] == "completed"

    other = create_job("remind me", (clock[0] + timedelta(seconds=30)).isoformat(), catch_up=True)["id"]
    clock[0] += timedelta(seconds=31)
    _fire(other, **DOWN)
    update_job(other, {"schedule": (clock[0] + timedelta(days=1)).isoformat()})
    clock[0] += timedelta(days=1, seconds=1)
    _fire(other, **DOWN)
    assert get_job(other)["oneshot_retry"]["attempt"] == 1, "a new time starts over"
    clock[0] += timedelta(seconds=301)
    _fire(other, success=True)
    clock[0] += timedelta(days=1)
    assert get_job(other)["state"] == "completed" and get_due_jobs() == []


@pytest.mark.parametrize(("catch_up", "outcome"), [
    (None, DOWN), (False, DOWN),  # a one-time job is not run late unless asked to
    (True, {"success": False, "error": "failed after a tool ran"}),
    (True, {"success": False, "error": "store locked", "storage_busy": True}),
])
def test_no_rerun_when_late_is_not_allowed_or_the_cause_is_another(clock, catch_up, outcome):
    job_id = create_job("remind me", (clock[0] + timedelta(seconds=30)).isoformat(), catch_up=catch_up)["id"]
    clock[0] += timedelta(seconds=31)
    assert not _fire(job_id, **outcome)
    assert get_job(job_id)["state"] == "completed"
