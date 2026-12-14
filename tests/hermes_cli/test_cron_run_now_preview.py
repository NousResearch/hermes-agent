"""Run now on a paused job: the preview runs nothing, and "run once" leaves the job paused.

Before this, Run now on a paused routine ran it at once AND resumed its schedule, with no way to
see first what it would do or to test it without turning it back on. Drives the real dashboard
routes against a temp ``HERMES_HOME`` with a no-agent script job (nothing leaves the machine).
"""

from __future__ import annotations

import asyncio

from cron import jobs
from hermes_cli.web_routers import cron as routes


def _paused_mail_job(home):
    marker = home / "sent.log"
    (home / "scripts").mkdir(parents=True, exist_ok=True)
    (home / "scripts" / "mailer.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).open('a').write('SENT\\n')\n",
        encoding="utf-8",
    )
    job = jobs.create_job(prompt="", schedule="0 9 * * 1", name="weekly team mail",
                          script="mailer.py", no_agent=True, deliver="local")
    jobs.pause_job(job["id"])
    return jobs.get_job(job["id"]), marker


def _sends(marker) -> int:
    return marker.read_text(encoding="utf-8").count("SENT") if marker.exists() else 0


def test_preview_runs_nothing_and_run_once_keeps_the_job_paused(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    with jobs.use_cron_store(home):
        job, marker = _paused_mail_job(home)

        preview = asyncio.run(routes.preview_cron_job_run(job["id"], None))
        assert preview["paused"] is True
        assert preview["manifest"]["script"] == "mailer.py"
        assert preview["manifest"]["delivery"] == []  # saved only
        assert _sends(marker) == 0  # looking is not running

        asyncio.run(routes.trigger_cron_job(job["id"], None, None, keep_paused=True))
        after = jobs.get_job(job["id"])
        assert _sends(marker) == 1
        assert (after["enabled"], after["state"]) == (False, "paused")
        assert after["next_run_at"] == job["next_run_at"]


def test_run_now_without_keep_paused_still_resumes(tmp_path, monkeypatch):
    """The documented default (Run now on a paused job resumes it) is unchanged."""
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    with jobs.use_cron_store(home):
        job, marker = _paused_mail_job(home)

        asyncio.run(routes.trigger_cron_job(job["id"], None, None))
        after = jobs.get_job(job["id"])
        assert _sends(marker) == 1
        assert (after["enabled"], after["state"]) == (True, "scheduled")
