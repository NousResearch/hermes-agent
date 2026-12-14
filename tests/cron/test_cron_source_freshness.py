"""Source freshness for opted-in digest jobs.

A run's freshness is judged from the source time its script declares, never from when the run
executed: yesterday's source is stale under a same-day rule however fresh the run, an undated
source is unknown, and a later re-run over the same source keeps the source's own date.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest


@pytest.fixture
def hermes_env(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "scripts").mkdir(parents=True)
    (home / "cron").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    import importlib

    import cron.jobs
    import cron.scheduler
    importlib.reload(cron.jobs)
    importlib.reload(cron.scheduler)
    return home


def _script(home, name, gate):
    lines = ["echo 'Headline: council approves the bike lane'"]
    if gate is not None:
        lines.append(f"echo '{json.dumps(gate)}'")
    (home / "scripts" / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run(job):
    from cron.executions import create_execution, get_execution
    from cron.scheduler import run_job

    execution = create_execution(job["id"], source="test")
    result = run_job(dict(job, execution_id=execution["id"]), execution_id=execution["id"])
    return result, get_execution(execution["id"])


def test_a_fresh_run_over_yesterdays_source_is_stale_and_undated_is_unknown(hermes_env):
    from cron.jobs import create_job
    from hermes_time import now

    yesterday = (now() - timedelta(days=1)).replace(hour=7, minute=0, second=0, microsecond=0)
    _script(hermes_env, "dated.sh", {"sourceTime": yesterday.isoformat()})
    _script(hermes_env, "undated.sh", None)
    dated = create_job(prompt=None, schedule="every 1d", script="dated.sh", no_agent=True,
                       deliver="local", freshness={"cutoff": "same_day", "action": "warn"})
    undated = create_job(prompt=None, schedule="every 1d", script="undated.sh", no_agent=True,
                         deliver="local", freshness={"cutoff": "same_day", "action": "warn"})

    (ok, _doc, delivered, _err), row = _run(dated)
    assert ok
    assert row["freshness"]["verdict"] == "stale"
    assert row["freshness"]["source_time"] == yesterday.isoformat()
    assert delivered.startswith("⚠️ Stale source")
    assert "bike lane" in delivered

    # Replay: a later run over the same source keeps the source's date, never the run's.
    (_ok, _doc, _delivered, _err), again = _run(dated)
    assert again["freshness"]["verdict"] == "stale"
    assert again["freshness"]["source_time"] == yesterday.isoformat()

    (ok, _doc, delivered, _err), row = _run(undated)
    assert ok
    assert row["freshness"]["verdict"] == "unknown"
    assert row["freshness"]["source_time"] is None
    assert delivered.startswith("⚠️ Source date unknown")


def test_hold_withholds_a_stale_briefing_but_delivers_a_fresh_one(hermes_env, cron_owner):
    from cron.jobs import create_job
    from cron.scheduler import SILENT_MARKER
    from hermes_time import now

    old = now() - timedelta(hours=30)
    _script(hermes_env, "old.sh", {"sourceTime": old.isoformat()})
    _script(hermes_env, "new.sh", {"coverage": {"from": (now() - timedelta(hours=3)).isoformat(),
                                                "to": now().isoformat()}})
    rule = {"cutoff": "24h", "action": "hold"}
    # An agent job: hold withholds it before the agent runs, so nothing is spent or delivered.
    held = create_job(prompt="Summarize the headlines.", schedule="every 1d", script="old.sh",
                      deliver="local", freshness=rule)
    fresh = create_job(prompt=None, schedule="every 1d", script="new.sh", no_agent=True,
                       deliver="local", freshness=rule)

    (ok, doc, delivered, _err), row = _run(held)
    assert ok and delivered == SILENT_MARKER
    assert "held" in doc.lower()
    assert row["freshness"]["verdict"] == "stale" and row["freshness"]["held"] is True

    (ok, _doc, delivered, _err), row = _run(fresh)
    assert ok and "bike lane" in delivered and not delivered.startswith("⚠️")
    assert row["freshness"]["verdict"] == "fresh" and row["freshness"]["held"] is False
