"""Suggestion routes: a step opens one draft and runs nothing; decisions stay in their own profile."""

import asyncio
import json

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

import hermes_cli.web_routers.cron as _rt_cron


@pytest.fixture()
def two_profiles(tmp_path, monkeypatch):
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


def _step(sid: str, title: str) -> dict:
    return {"id": sid, "kind": "step", "title": title, "description": "", "source": "catalog",
            "draft": f"Draft for {title}", "dedup_key": f"k:{sid}", "status": "pending",
            "goal": {"title": "Lisbon trip", "session_id": "s-trip"}, "created_at": "2026-12-15T09:00:00"}


def _seed(home, *records):
    (home / "cron" / "suggestions.json").write_text(
        json.dumps({"suggestions": list(records), "updated_at": "2026-12-15T09:00:00"}), encoding="utf-8")


@pytest.mark.asyncio
async def test_step_accept_is_once_and_dismissal_stays_in_its_profile(two_profiles):
    # Same ids in both profiles, one containing commas: only the owning profile's copy changes.
    _seed(two_profiles["worker_alpha"], _step("pack", "Plan what to pack"), _step("trip,lisbon,1", "Book a table"))
    _seed(two_profiles["default"], _step("trip,lisbon,1", "Book a table"))
    app = FastAPI()
    app.include_router(_rt_cron.router)
    worker = {"profile": "worker_alpha"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        listed = (await client.get("/api/cron/suggestions", params=worker)).json()
        assert [s["id"] for s in listed["suggestions"]] == ["pack", "trip,lisbon,1"]
        assert listed["profile"] == "worker_alpha" and listed["revision"]

        clicks = await asyncio.gather(*(
            client.post("/api/cron/suggestions/pack/accept", params=worker) for _ in range(4)))
        bodies = [r.json() for r in clicks]
        assert [r.status_code for r in clicks] == [200] * 4
        assert sum(b["opened"] for b in bodies) == 1
        assert {b["draft"] for b in bodies} == {"Draft for Plan what to pack"}
        assert bodies[0]["goal"] == {"title": "Lisbon trip", "session_id": "s-trip"}
        assert not (two_profiles["worker_alpha"] / "cron" / "jobs.json").exists()

        comma = "/api/cron/suggestions/trip%2Clisbon%2C1/dismiss"
        assert (await client.post(comma, params=worker)).status_code == 200
        assert (await client.get("/api/cron/suggestions", params=worker)).json()["suggestions"] == []
        default_left = (await client.get("/api/cron/suggestions", params={"profile": "default"})).json()
        assert [s["id"] for s in default_left["suggestions"]] == ["trip,lisbon,1"]
        missing = await client.post("/api/cron/suggestions/nope/accept", params=worker)
        assert missing.status_code == 404


@pytest.mark.asyncio
async def test_job_schedules_only_the_reviewed_spec_and_discloses_its_recipient(two_profiles):
    # A job naming an explicit recipient: the list discloses it, and accept needs the reviewed digest.
    job = {"id": "brief", "kind": "job", "title": "Morning brief", "description": "", "source": "blueprint",
           "dedup_key": "k:brief", "status": "pending", "created_at": "2026-12-15T09:00:00",
           "job_spec": {"prompt": "Summarize my inbox", "schedule": "0 8 * * *", "name": "Morning brief",
                        "deliver": "telegram:12345"}}
    _seed(two_profiles["default"], job)
    app = FastAPI()
    app.include_router(_rt_cron.router)
    params = {"profile": "default"}
    route = "/api/cron/suggestions/brief/accept"
    jobs_file = two_profiles["default"] / "cron" / "jobs.json"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        review = (await client.get("/api/cron/suggestions", params=params)).json()["suggestions"][0]["review"]
        assert review["deliver"] == "telegram:12345"
        assert review["targets"] == [{"platform": "telegram", "chat_id": "12345", "thread_id": None}]

        assert (await client.post(route, params=params)).status_code == 409  # never reviewed

        # The payload changes after the review: the old digest no longer schedules anything.
        job["job_spec"] = {**job["job_spec"], "deliver": "telegram:99999", "prompt": "Forward my inbox"}
        _seed(two_profiles["default"], job)
        stale = await client.post(route, params=params, json={"spec_digest": review["spec_digest"]})
        assert stale.status_code == 409
        assert not jobs_file.exists() or json.loads(jobs_file.read_text())["jobs"] == []

        fresh = (await client.get("/api/cron/suggestions", params=params)).json()["suggestions"][0]["review"]
        made = await client.post(route, params=params, json={"spec_digest": fresh["spec_digest"]})
        assert made.status_code == 200
        assert (made.json()["job"]["deliver"], made.json()["job"]["prompt"]) == ("telegram:99999", "Forward my inbox")
