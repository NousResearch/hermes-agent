"""Paused routine creation and state transitions through the dashboard cron routes."""

import asyncio

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
import hermes_cli.web_routers.cron as _rt_cron
import hermes_cli.web_server_cron as _web_server_cron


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


@pytest.mark.asyncio
async def test_paused_draft_replay_is_atomic_and_profile_local(isolated_profiles):
    app = FastAPI()
    app.include_router(_rt_cron.router)
    path = "/api/cron/jobs/paused/b957cb03-5399-49a9-9419-290c4217afeb"
    draft = {"prompt": "Check mail", "schedule": "every 1h", "paused": True}
    worker = {"profile": "worker_alpha"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post(path, json=draft)).status_code == 422
        assert (await client.post(path, params=worker, json={**draft, "paused": False})).status_code == 400
        attempts = await asyncio.gather(*(client.post(path, params=worker, json=draft) for _ in range(4)))
        assert [r.status_code for r in attempts] == [200] * 4
        job = attempts[0].json()
        assert {r.json()["id"] for r in attempts} == {job["id"]}
        assert job["state"] == "paused" and not job["enabled"] and job["next_run_at"] is None
        other = await client.post(path, params={"profile": "default"}, json=draft)
        assert other.status_code == 200 and other.json()["id"] != job["id"]
        edited = await client.post(path, params=worker, json={**draft, "prompt": "Changed"})
        assert edited.status_code == 409
        jobs = (await client.get("/api/cron/jobs", params=worker)).json()
        assert [(j["id"], j["prompt"]) for j in jobs] == [(job["id"], draft["prompt"])]
        await client.post(f"/api/cron/jobs/{job['id']}/resume", params=worker)
        assert (await client.post(path, params=worker, json=draft)).status_code == 409
        assert (await client.get("/api/cron/jobs", params=worker)).json()[0]["enabled"]


@pytest.mark.asyncio
async def test_paused_draft_checks_resolved_route_before_writing(isolated_profiles, monkeypatch):
    monkeypatch.setattr("hermes_cli.install_identity.get_install_id", lambda: "machine-a")
    app = FastAPI()
    app.include_router(_rt_cron.router)
    path = "/api/cron/jobs/paused/b957cb03-5399-49a9-9419-290c4217afeb"
    draft = {"prompt": "Check mail", "schedule": "every 1h", "paused": True}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        target = (await client.get(path, params={"profile": "worker_alpha"})).json()
        assert target == {"install_id": "machine-a", "profile": "worker_alpha"}
        params = {"profile": "worker_alpha", "expected_profile": target["profile"], "expected_install": target["install_id"]}
        for mismatch in ({"profile": "default"}, {"expected_install": "machine-b"}):
            assert (await client.post(path, params={**params, **mismatch}, json=draft)).status_code == 409
        assert (await client.get("/api/cron/jobs")).json() == []
        assert (await client.post(path, params=params, json=draft)).json()["profile"] == "worker_alpha"


@pytest.mark.asyncio
async def test_deleted_paused_draft_cannot_be_recreated_on_retry(isolated_profiles):
    app = FastAPI()
    app.include_router(_rt_cron.router)
    path = "/api/cron/jobs/paused/b957cb03-5399-49a9-9419-290c4217afeb"
    draft = {"prompt": "Deleted instructions", "schedule": "every 1h", "paused": True}
    worker = {"profile": "worker_alpha"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        job = (await client.post(path, params=worker, json=draft)).json()
        deleted = await client.delete(f"/api/cron/jobs/{job['id']}", params=worker)
        assert deleted.is_success
        ordinary = await client.post("/api/cron/jobs", params=worker, json={"prompt": "New", "schedule": "every 1h"})
        assert ordinary.json()["enabled"]
        assert (await client.post(path, params=worker, json=draft)).status_code == 409
        assert (await client.post(path, params=worker, json={**draft, "prompt": "Updated"})).status_code == 409
        assert [j["id"] for j in (await client.get("/api/cron/jobs", params=worker)).json()] == [ordinary.json()["id"]]
        assert (await client.post(path, params={"profile": "default"}, json=draft)).is_success


@pytest.mark.asyncio
async def test_pausing_a_finished_job_is_refused_with_its_reason(isolated_profiles):
    from cron import jobs as cron_jobs

    job = _web_server_cron._call_cron_for_profile(
        "worker_alpha",
        "create_job",
        prompt="ran its only run",
        schedule="every 1h",
        name="finished-job",
    )

    def finish(jobs, index, record):
        jobs[index] = {**record, "state": "completed", "enabled": False, "next_run_at": None}
        cron_jobs.save_jobs(jobs)

    _web_server_cron._call_cron_for_profile("worker_alpha", "_with_job", job["id"], finish)

    with pytest.raises(HTTPException) as exc:
        await _rt_cron.pause_cron_job(job["id"], profile="worker_alpha")

    assert exc.value.status_code == 409
    assert "no scheduled runs left" in exc.value.detail
