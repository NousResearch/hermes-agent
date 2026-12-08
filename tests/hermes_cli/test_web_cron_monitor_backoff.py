"""Dashboard cron create/edit applies a monitor cap to the owning profile."""
import pytest
from fastapi import HTTPException

from hermes_cli import profiles, web_models, web_server_cron
from hermes_cli.web_routers import cron


def test_dashboard_monitor_backoff_create_update_and_clear(tmp_path, monkeypatch):
    profile = "worker_alpha"
    profile_home = tmp_path / "profiles" / profile
    profile_home.mkdir(parents=True)
    (profile_home / "config.yaml").write_text("model: test-model\n")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: tmp_path / "profiles")

    body = web_models.CronJobCreate(
        schedule="every 5m", prompt="Report changes", monitor_url=" https://example.org ",
        monitor_backoff_max_minutes=25, paused=True,
    )
    job = web_server_cron._create_cron_job_sync(body, profile)
    assert job["monitor_backoff_max_minutes"] == 25
    assert job["monitor_url"] == "https://example.org"

    for cap, expected in [("40", 40), (None, None)]:
        updated = cron._update_cron_job_sync(
            job["id"], web_models.CronJobUpdate(updates={"monitor_backoff_max_minutes": cap}), profile)
        assert updated.get("monitor_backoff_max_minutes") == expected

    with pytest.raises(HTTPException) as exc:
        cron._update_cron_job_sync(
            job["id"], web_models.CronJobUpdate(updates={"monitor_backoff_max_minutes": 4}), profile)
    assert exc.value.status_code == 400
    assert "monitor_backoff_max_minutes" in exc.value.detail
