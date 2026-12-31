"""The Inbox as a delivery target the Desktop/Web cron pickers can select (#166753).

``deliver: inbox`` (cron/inbox.py) files a finished run's own session into the profile's Inbox. The
pickers read ``GET /api/cron/delivery-targets``, so the route must list it. A script-only (no_agent)
fire writes no run session, so every fire would fail delivery: the agent tool refuses that pair
(``cron.inbox.script_job_error``) and the dashboard routes the pickers save through must refuse it too.
"""

import asyncio

import pytest
from fastapi import HTTPException

import hermes_cli.web_models as _web_models
import hermes_cli.web_routers.cron as _rt_cron


@pytest.fixture()
def isolated_profiles(tmp_path, monkeypatch):
    """Give profile discovery an isolated default home with one named profile."""
    from hermes_cli import profiles

    default_home = tmp_path / ".hermes"
    profiles_root = default_home / "profiles"
    worker_home = profiles_root / "worker_alpha"

    for home in (default_home, worker_home):
        (home / "cron").mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("model: test-model\n", encoding="utf-8")

    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    return {"default": default_home, "worker_alpha": worker_home}


def _profile_script(isolated_profiles):
    scripts_dir = isolated_profiles["worker_alpha"] / "scripts"
    scripts_dir.mkdir(exist_ok=True)
    (scripts_dir / "collect.py").write_text("print('ok')\n", encoding="utf-8")
    return str(scripts_dir / "collect.py")


def test_delivery_targets_route_offers_the_inbox(monkeypatch):
    from cron import scheduler_delivery

    monkeypatch.setattr(scheduler_delivery, "cron_delivery_targets", list)

    targets = asyncio.run(_rt_cron.get_cron_delivery_targets())["targets"]

    assert [t["id"] for t in targets[:2]] == ["local", "inbox"]
    assert targets[1]["home_target_set"] is True


@pytest.mark.asyncio
async def test_create_cron_job_rejects_inbox_for_script_only_job(isolated_profiles):
    with pytest.raises(HTTPException) as exc:
        await _rt_cron.create_cron_job(
            _web_models.CronJobCreate(
                schedule="every 1h", script=_profile_script(isolated_profiles), no_agent=True,
                deliver="local,inbox"),
            profile="worker_alpha",
        )

    assert exc.value.status_code == 400
    assert "inbox" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_create_cron_job_accepts_inbox_for_agent_job(isolated_profiles):
    job = await _rt_cron.create_cron_job(
        _web_models.CronJobCreate(schedule="every 1h", prompt="summarize", deliver="inbox"),
        profile="worker_alpha",
    )

    assert job["deliver"] == "inbox"


@pytest.mark.asyncio
async def test_update_cron_job_rejects_inbox_for_script_only_job(isolated_profiles):
    job = await _rt_cron.create_cron_job(
        _web_models.CronJobCreate(
            schedule="every 1h", script=_profile_script(isolated_profiles), no_agent=True),
        profile="worker_alpha",
    )

    with pytest.raises(HTTPException) as exc:
        await _rt_cron.update_cron_job(
            job["id"], _web_models.CronJobUpdate(updates={"deliver": "inbox"}), profile="worker_alpha")

    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_update_cron_job_rejects_script_only_switch_while_delivering_to_inbox(isolated_profiles):
    script = _profile_script(isolated_profiles)
    job = await _rt_cron.create_cron_job(
        _web_models.CronJobCreate(schedule="every 1h", prompt="summarize", deliver="inbox"),
        profile="worker_alpha",
    )

    with pytest.raises(HTTPException) as exc:
        await _rt_cron.update_cron_job(
            job["id"], _web_models.CronJobUpdate(updates={"no_agent": True, "script": script}),
            profile="worker_alpha")

    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_script_only_job_already_on_the_inbox_can_still_be_renamed(isolated_profiles):
    from hermes_cli.web_server_cron import _call_cron_for_profile

    job = _call_cron_for_profile(
        "worker_alpha", "create_job", prompt="", schedule="every 1h", name="Sweep", script="collect.py",
        no_agent=True, deliver="inbox")
    assert _profile_script(isolated_profiles)

    # The Desktop editor sends the delivery with every save, changed or not.
    saved = await _rt_cron.update_cron_job(
        job["id"], _web_models.CronJobUpdate(updates={"name": "Disk sweep", "deliver": "inbox"}),
        profile="worker_alpha")

    assert (saved["name"], saved["deliver"]) == ("Disk sweep", "inbox")
