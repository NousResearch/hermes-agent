"""Run a test copy: the routine's saved setup runs once, its output stays in Runs, and the
original routine (its audience, schedule and pause) is left exactly as it was.

Drives the real dashboard routes against a temp ``HERMES_HOME`` with a no-agent script job whose
saved delivery names a team chat (nothing leaves the machine: no adapter is connected).
"""

from __future__ import annotations

import asyncio

from cron import jobs
from hermes_cli.web_routers import cron as routes


def test_test_copy_runs_once_without_delivery_and_leaves_the_original_untouched(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    marker = home / "ran.log"
    (home / "scripts").mkdir(parents=True)
    (home / "scripts" / "mailer.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).open('a').write('RAN\\n')\nprint('hello team')\n",
        encoding="utf-8",
    )
    with jobs.use_cron_store(home):
        job = jobs.create_job(prompt="", schedule="0 9 * * 1", name="weekly team mail",
                              script="mailer.py", no_agent=True, deliver="telegram:-1001234")
        jobs.pause_job(job["id"])
        original = jobs.get_job(job["id"])
        assert asyncio.run(routes.preview_cron_job_run(job["id"], None))["manifest"]["delivery"]

        ran = asyncio.run(routes.run_cron_job_test_copy(job["id"], None, None))

        assert marker.read_text(encoding="utf-8").count("RAN") == 1
        assert ran["id"] != job["id"]
        copy = jobs.get_job(ran["id"])
        assert copy is not None
        assert (copy["deliver"], copy["origin"], copy["test_copy_of"]) == ("local", None, job["id"])
        assert (copy["enabled"], copy["state"]) == (False, "paused")  # never runs on its own
        assert copy["last_run_at"] and not copy.get("last_delivery_error")
        assert asyncio.run(routes.preview_cron_job_run(copy["id"], None))["manifest"]["delivery"] == []
        assert jobs.get_job(job["id"]) == original
