"""The opt-in notice a catch-up run sends as it starts (``cron.announce_catch_up``).

Real store, real due scan and execution ledger under a temp HERMES_HOME; only the transport
(``_deliver_result``) and the restart-safe worker launch are replaced, so no agent runs.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from cron import jobs, scheduler


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    sent: list[tuple[dict, str]] = []
    monkeypatch.setattr(scheduler, "_deliver_result",
                        lambda job, text, adapters=None, loop=None: sent.append((job, text)))
    monkeypatch.setattr(scheduler, "_launch_external_cron_worker", lambda job: True)
    import cron.scheduler_worker_failure as worker_failure
    monkeypatch.setattr(worker_failure, "record_unknown_worker_outcome", lambda *a, **k: None)
    with jobs.use_cron_store(tmp_path / "cron"):
        yield tmp_path, sent


def _six_missed_mornings(**create) -> dict:
    job = jobs.create_job(prompt="brief", schedule="0 7 * * *", deliver="origin", **create)
    stored = jobs.load_jobs()
    row = next(r for r in stored if r["id"] == job["id"])
    first = jobs._hermes_now().replace(hour=7, minute=0, second=0, microsecond=0) - timedelta(days=5)
    if first + timedelta(days=5) > jobs._hermes_now():
        first -= timedelta(days=1)
    row["next_run_at"] = first.isoformat()
    jobs.save_jobs(stored)
    return job


def _fire_due(job_id: str) -> list[dict]:
    """Dispatch exactly as the ticker does: due scan, then the persisted claim record."""
    due = [j for j in jobs.get_due_jobs() if j["id"] == job_id]
    for job in due:
        claimed = dict(jobs.get_job(job_id), _scheduled_instant=job["_scheduled_instant"])
        scheduler.run_one_job(claimed)
    return due


def test_opted_in_catch_up_announces_once_for_its_slot(home):
    tmp, sent = home
    (tmp / "config.yaml").write_text("cron:\n  announce_catch_up: true\n", encoding="utf-8")
    job = _six_missed_mornings(name="Morning brief")

    [dispatched] = _fire_due(job["id"])
    # A replay of the same dispatch (restart, second window) must not announce again.
    replay = dict(jobs.get_job(job["id"]) or {}, _scheduled_instant=dispatched["_scheduled_instant"])
    scheduler.run_one_job(replay)

    assert len(sent) == 1
    target_job, text = sent[0]
    assert "Morning brief" in text and "missed 6 scheduled runs" in text
    assert f"hermes cron cancel {job['id']}" in text
    assert target_job["wrap_response"] is False


@pytest.mark.parametrize("config, create", [
    ("cron:\n  announce_catch_up: false\n", {}),               # default: off
    ("cron:\n  announce_catch_up: true\n", {"catch_up": False}),  # skip policy stays quiet
])
def test_quiet_when_not_opted_in_or_the_miss_is_skipped(home, config, create):
    tmp, sent = home
    (tmp / "config.yaml").write_text(config, encoding="utf-8")
    job = _six_missed_mornings(**create)

    _fire_due(job["id"])

    assert sent == []
