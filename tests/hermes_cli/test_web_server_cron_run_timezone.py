"""Dashboard output history uses the job owner's clock, not the dashboard's."""

from datetime import datetime

import hermes_time
from cron.jobs import create_job, save_job_output
from hermes_cli import profiles
from hermes_cli.web_routers.cron import _list_cron_job_runs_sync
from persistence_assembly import open_persistence, profile_scope


def test_output_history_does_not_inherit_the_launch_profiles_timezone(tmp_path, monkeypatch, fake_clock):
    owner = tmp_path / "default"
    profiles_root = owner / "profiles"
    launch = profiles_root / "desk"
    launch.mkdir(parents=True)
    (owner / "config.yaml").write_text("timezone: Asia/Tokyo\n", encoding="utf-8")
    (launch / "config.yaml").write_text("timezone: UTC\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: owner)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)

    instant = datetime.fromisoformat("2026-07-09T16:14:10+00:00")
    fake_clock.freeze(instant.isoformat())
    with monkeypatch.context() as standalone:
        standalone.setenv("HERMES_HOME", str(owner))
        standalone.delenv("HERMES_TIMEZONE", raising=False)
        job_id = create_job(name="daily report", prompt="x", schedule="0 9 * * *")["id"]
        doc = save_job_output(job_id, "report")
        assert doc.name == "2026-07-10_01-14-10.md"
        open_persistence(profile_scope(home=owner), eager=True).close()

    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("HERMES_TIMEZONE", "Asia/Taipei")
    assert hermes_time.get_timezone_name() == "Asia/Taipei"

    runs = _list_cron_job_runs_sync(job_id, profile="default")["runs"]

    assert hermes_time.get_timezone_name() == "Asia/Taipei"
    assert [(run["source"], run["started_at"]) for run in runs] == [
        ("cron_output", instant.timestamp()),
    ]
