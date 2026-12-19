"""A routine's required computer (``requires_device``) over the dashboard cron routes Desktop uses."""

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

import hermes_cli.web_routers.cron as _rt_cron


@pytest.fixture()
def profile_home(tmp_path, monkeypatch):
    from hermes_cli import profiles

    default_home = tmp_path / ".hermes"
    (default_home / "cron").mkdir(parents=True)
    (default_home / "config.yaml").write_text("model: test-model\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: default_home / "profiles")
    return default_home


@pytest.mark.asyncio
async def test_requires_device_is_created_listed_cleared_and_validated(profile_home):
    app = FastAPI()
    app.include_router(_rt_cron.router)
    scope = {"profile": "default"}
    body = {"prompt": "Tidy ~/Downloads", "schedule": "every 1h"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        bad = await client.post("/api/cron/jobs", params=scope, json={**body, "requires_device": "../etc"})
        assert bad.status_code == 400
        assert (await client.get("/api/cron/jobs", params=scope)).json() == []

        made = await client.post("/api/cron/jobs", params=scope, json={**body, "requires_device": "laptop-7f3a9c21"})
        assert made.status_code == 200 and made.json()["requires_device"] == "laptop-7f3a9c21"
        job_id = made.json()["id"]
        listed = (await client.get("/api/cron/jobs", params=scope)).json()
        assert [(j["id"], j["requires_device"]) for j in listed] == [(job_id, "laptop-7f3a9c21")]

        server_only = await client.post("/api/cron/jobs", params=scope, json=body)
        assert server_only.json().get("requires_device") is None

        cleared = await client.put(f"/api/cron/jobs/{job_id}", params=scope, json={"updates": {"requires_device": ""}})
        assert cleared.status_code == 200 and cleared.json().get("requires_device") is None
        refused = await client.put(f"/api/cron/jobs/{job_id}", params=scope, json={"updates": {"requires_device": "x"}})
        assert refused.status_code == 400
