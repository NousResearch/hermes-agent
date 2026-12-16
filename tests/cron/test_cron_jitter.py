"""Per-job ``jitter_seconds``: a scheduled run starts after a random 0..N second delay."""

from __future__ import annotations

import threading
import time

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


class _Flag:
    def __init__(self) -> None:
        self._set = False

    def is_set(self) -> bool:
        return self._set

    def set(self) -> None:
        self._set = True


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


# -- the wait ------------------------------------------------------------------------------------

def _scheduled(jitter):
    return {"id": "j1", "name": "digest", "jitter_seconds": jitter,
            "_scheduled_instant": "2026-12-16T09:00:00+00:00"}


def test_no_jitter_starts_immediately(monkeypatch):
    from cron import scheduler

    monkeypatch.setattr(scheduler.random, "uniform", lambda *a: pytest.fail("no draw without jitter"))
    assert scheduler._wait_for_jitter(_scheduled(None), None) is True


def test_manual_run_never_waits(monkeypatch):
    from cron import scheduler

    monkeypatch.setattr(scheduler.random, "uniform", lambda *a: pytest.fail("manual runs must not wait"))
    manual = dict(_scheduled(300), _scheduled_instant=None)
    assert scheduler._wait_for_jitter(manual, None) is True


def test_scheduled_run_waits_the_drawn_delay(monkeypatch):
    from cron import scheduler

    draws = []
    monkeypatch.setattr(scheduler.random, "uniform", lambda lo, hi: draws.append((lo, hi)) or 0.2)
    monkeypatch.setattr(scheduler, "_JITTER_POLL_SECONDS", 0.01)
    started = time.monotonic()
    assert scheduler._wait_for_jitter(_scheduled(300), _Flag()) is True
    assert time.monotonic() - started >= 0.2
    assert draws == [(0, 300)]


def test_cancel_during_the_wait_stops_the_run(monkeypatch):
    from cron import scheduler

    monkeypatch.setattr(scheduler.random, "uniform", lambda lo, hi: 30.0)
    monkeypatch.setattr(scheduler, "_JITTER_POLL_SECONDS", 0.01)
    cancel = _Flag()
    threading.Timer(0.1, cancel.set).start()
    started = time.monotonic()
    assert scheduler._wait_for_jitter(_scheduled(300), cancel) is False
    assert time.monotonic() - started < 5


# -- end to end through the run body -------------------------------------------------------------

def _fire(hermes_env, monkeypatch, *, cancel_before=False):
    from cron import scheduler
    from cron.cancellation import request_cancel
    from cron.executions import create_execution, get_execution
    from cron.jobs import claim_job_for_fire, create_job

    job = create_job(prompt="digest", schedule="every 5m", jitter_seconds=60)
    claimed = claim_job_for_fire(job["id"], return_job=True, force=True)
    execution = create_execution(job["id"], source="test")
    claimed = dict(claimed, execution_id=execution["id"], _scheduled_instant="2026-12-16T09:00:00+00:00")

    calls = []
    monkeypatch.setattr(scheduler, "run_job", lambda j, **kw: calls.append(j["id"]) or (True, "doc", "ok", None))
    monkeypatch.setattr(scheduler.random, "uniform", lambda lo, hi: 0.3 if not cancel_before else 30.0)
    monkeypatch.setattr(scheduler, "_JITTER_POLL_SECONDS", 0.01)
    if cancel_before:
        threading.Timer(0.1, lambda: request_cancel(execution["id"], reason="operator")).start()
    started = time.monotonic()
    scheduler._run_one_job_body(claimed)
    return calls, time.monotonic() - started, get_execution(execution["id"])


def test_a_scheduled_run_waits_then_runs(hermes_env, monkeypatch, tmp_path):
    from cron import cancellation

    monkeypatch.setattr(cancellation, "_cancels_dir", lambda: tmp_path / "cancels")
    calls, elapsed, _execution = _fire(hermes_env, monkeypatch)
    assert len(calls) == 1
    assert elapsed >= 0.3


def test_a_cancel_during_the_wait_means_the_job_never_runs(hermes_env, monkeypatch, tmp_path):
    from cron import cancellation

    monkeypatch.setattr(cancellation, "_cancels_dir", lambda: tmp_path / "cancels")
    calls, elapsed, execution = _fire(hermes_env, monkeypatch, cancel_before=True)
    assert calls == []
    assert elapsed < 5
    assert execution["status"] == "cancelled"
