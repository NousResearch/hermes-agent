"""Dashboard create keeps the fields a Desktop copy to another machine carries (#171639)."""

import uuid

import pytest

import hermes_cli.web_models as _web_models
import hermes_cli.web_routers.cron as _rt_cron


@pytest.fixture()
def isolated_profiles(tmp_path, monkeypatch):
    from hermes_cli import profiles

    default_home = tmp_path / ".hermes"
    worker_home = default_home / "profiles" / "worker_alpha"
    for home in (default_home, worker_home):
        (home / "cron").mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("model: test-model\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: default_home / "profiles")
    return worker_home


@pytest.mark.asyncio
async def test_paused_copy_stores_failure_route_and_effort_and_lists_monitors(isolated_profiles, monkeypatch):
    monkeypatch.setattr(_rt_cron, "_paused_route", lambda profile: {"install_id": "x", "profile": profile})
    body = _web_models.CronJobCreate(
        schedule="2027-03-01T09:30:45+09:00", prompt="brief", deliver="local",
        failure_deliver="local", reasoning_effort="high", wrap_response=False,
        timezone="Asia/Tokyo", paused=True)
    created = await _rt_cron.create_paused_cron_job(uuid.uuid4(), body, profile="worker_alpha")
    listed = {job["id"]: job for job in await _rt_cron.list_cron_jobs(profile="worker_alpha")}
    job = listed[created["id"]]
    assert job["failure_deliver"] == "local"
    assert job["reasoning_effort"] == "high"
    assert job["enabled"] is False and job["state"] == "paused"
    # The list response is what Desktop reads to refuse copying a monitor routine.
    assert "monitor_script" in job and "monitor_url" in job


@pytest.mark.asyncio
async def test_create_without_optional_fields_stores_none_of_them(isolated_profiles):
    created = await _rt_cron.create_cron_job(
        _web_models.CronJobCreate(schedule="every 1h", prompt="brief"), profile="worker_alpha")
    assert "failure_deliver" not in created and "reasoning_effort" not in created
